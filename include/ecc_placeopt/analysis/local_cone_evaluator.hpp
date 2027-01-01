// SPDX-License-Identifier: MIT
// Native transactional local cone evaluator replacing OpenROAD/OpenDB-coupled
// LocalConeEvaluator. Coordinates:
//   - ieco::EcoTransaction (nested O(1) rollback)
//   - legalizer::IncrementalAbacus (nested O(touched cluster) legalization rollback)
//   - ieco::TimingView::TrialScope (2-hop FrozenConeBoundary <0.4ms eval)
//   - ieco::ScopedCallbackPause (zero FastRoute/EventBus hysteresis during trials)
//   - ParasiticEstimator local net Steiner RC refresh + exact RC restoration
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/legalizer/incremental_abacus.hpp"
#include "ieco/eco_session.hpp"
#include "ieco/eco_transaction.hpp"
#include "ieco/event_bus.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::analysis {

struct EvaluationValidity {
  bool setup_valid = false;
  bool hold_valid = false;
  bool requireds_complete = false;
  bool drv_complete = false;
  uint32_t measured_setup_endpoints = 0;
  uint32_t measured_hold_endpoints = 0;
  uint32_t expected_watched_pins = 0;
  uint32_t measured_watched_pins = 0;
  bool full_incremental = false;

  bool ok(bool require_hold = false) const {
    return setup_valid && (!require_hold || hold_valid) &&
           (expected_watched_pins == measured_watched_pins);
  }

  /// P0.6: Ensure post-trial endpoint coverage never silently drops relative to baseline.
  bool matchesBaselineEndpoints(const EvaluationValidity& base, bool require_hold = false) const {
    if (base.measured_setup_endpoints > 0 &&
        measured_setup_endpoints < base.measured_setup_endpoints) {
      return false;
    }
    if (require_hold && base.measured_hold_endpoints > 0 &&
        measured_hold_endpoints < base.measured_hold_endpoints) {
      return false;
    }
    return true;
  }
};

struct LocalConeMetrics {
  float global_wns = 0.0f;
  float global_tns = 0.0f;
  float global_hold_wns = 0.0f;
  float global_hold_tns = 0.0f;
  float raw_setup_wns = std::numeric_limits<float>::infinity();
  float raw_hold_wns = std::numeric_limits<float>::infinity();
  float cone_worst_slack = std::numeric_limits<float>::infinity();
  float cone_worst_hold_slack = std::numeric_limits<float>::infinity();
  float cone_tns = 0.0f;
  uint32_t local_slew_vios = 0;
  uint32_t local_cap_vios = 0;
  uint32_t local_fanout_vios = 0;
  uint32_t global_slew_vios = 0;
  uint32_t global_cap_vios = 0;
  uint32_t global_fanout_vios = 0;
  float worst_slew_ratio = 0.0f;
  float worst_cap_ratio = 0.0f;
  float worst_fanout_ratio = 0.0f;
  EvaluationValidity validity;

  bool validFullHoldTrial() const {
    return validity.full_incremental && validity.ok(/*require_hold=*/true) &&
           validity.requireds_complete && validity.drv_complete &&
           std::isfinite(raw_setup_wns) && std::isfinite(raw_hold_wns) &&
           std::isfinite(global_tns) && std::isfinite(global_hold_tns);
  }

  uint32_t totalLocalDrv() const {
    return local_slew_vios + local_cap_vios + local_fanout_vios;
  }
  uint32_t totalGlobalDrv() const {
    return global_slew_vios + global_cap_vios + global_fanout_vios;
  }
};

struct LocalTrialStats {
  uint64_t total_trials = 0;
  uint64_t local_trials = 0;
  uint64_t explicit_full_trials = 0;
  uint64_t fallback_full_trials = 0;
  uint64_t blocked_explicit_full_trials = 0;
};

class LocalConeEvaluator {
 public:
  class TrialScope;
  class ScopedForbidExplicitFullTrials;

  LocalConeEvaluator(ieco::EcoSession& session, ParasiticEstimator& parasitics,
                     legalizer::IncrementalAbacus* abacus = nullptr);

  /// Refresh placement Steiner RC ONLY on the given live nets.
  void refreshLocalNets(std::span<const ieco::NetId> nets, bool update_timing = false) const;

  /// Measure local cone timing & DRV ratios over watched pins and local nets.
  /// When `trial_metrics` is supplied (from TimingView::TrialScope::evaluateTrial),
  /// populates global setup/hold WNS/TNS from it without full-chip recomputation.
  LocalConeMetrics measureCone(std::span<const ieco::PinId> watched_pins,
                               std::span<const ieco::NetId> local_nets,
                               const ieco::TimingMetrics* trial_metrics = nullptr,
                               const ieco::TrialTimingResult* detailed_result = nullptr) const;
  /// Authoritative full-chip baseline measurement (ensures requireds + full DRV sets + raw WNS).
  LocalConeMetrics measureAuthoritativeBaseline(std::span<const ieco::PinId> watched_pins,
                                                std::span<const ieco::NetId> local_nets) const;

  /// Measure an apples-to-apples 2D-Steiner baseline for `local_nets` inside a
  /// read-only transactional TrialScope when 3D GR is attached (rolls back and
  /// restores exact 3D GR parasitics bit-for-bit before returning).
  LocalConeMetrics measureSteinerBaseline(std::span<const ieco::InstId> seed_insts,
                                          std::span<const ieco::PinId> watched_pins,
                                          std::span<const ieco::NetId> local_nets);

  // Actual calls into a reversible STA evaluation, including reference trials.
  uint64_t trialEvaluations() const { return trial_evaluations_; }
  uint64_t localTrialEvaluations() const { return local_trial_evaluations_; }
  uint64_t explicitFullTrialEvaluations() const { return explicit_full_trial_evaluations_; }
  uint64_t fallbackFullTrialEvaluations() const { return fallback_full_trial_evaluations_; }
  uint64_t blockedExplicitFullTrialEvaluations() const {
    return blocked_explicit_full_trials_;
  }
  LocalTrialStats trialStats() const {
    return {trial_evaluations_, local_trial_evaluations_, explicit_full_trial_evaluations_,
            fallback_full_trial_evaluations_, blocked_explicit_full_trials_};
  }
  void resetTrialStats() {
    trial_evaluations_ = 0;
    local_trial_evaluations_ = 0;
    explicit_full_trial_evaluations_ = 0;
    fallback_full_trial_evaluations_ = 0;
    blocked_explicit_full_trials_ = 0;
  }
  bool explicitFullTrialsForbidden() const { return forbid_explicit_full_trials_depth_ > 0; }

  ieco::EcoSession& session() { return session_; }
  ieco::DesignView& design() { return session_.design(); }
  // Use the timing context that owns the estimator's RC, which may be an
  // additional setup corner on the same live design and router.
  ieco::TimingView& timing() const { return parasitics_.timing(); }
  ieco::RoutingView& routing() { return session_.routing(); }
  ParasiticEstimator& parasitics() { return parasitics_; }
  legalizer::IncrementalAbacus* abacus() { return abacus_; }

 private:
  uint64_t trial_evaluations_ = 0;
  uint64_t local_trial_evaluations_ = 0;
  uint64_t explicit_full_trial_evaluations_ = 0;
  uint64_t fallback_full_trial_evaluations_ = 0;
  uint64_t blocked_explicit_full_trials_ = 0;
  uint32_t forbid_explicit_full_trials_depth_ = 0;
  ieco::EcoSession& session_;
  ParasiticEstimator& parasitics_;
  legalizer::IncrementalAbacus* abacus_ = nullptr;
};

/// RAII guard forbidding explicit full-incremental STA trials inside inner screening loops.
/// Any accidental `evaluateFullIncremental()` call while active increments
/// `blockedExplicitFullTrialEvaluations()` and falls back to fast local projection.
class LocalConeEvaluator::ScopedForbidExplicitFullTrials {
 public:
  explicit ScopedForbidExplicitFullTrials(LocalConeEvaluator& eval) : eval_(eval) {
    ++eval_.forbid_explicit_full_trials_depth_;
  }
  ~ScopedForbidExplicitFullTrials() {
    if (eval_.forbid_explicit_full_trials_depth_ > 0) {
      --eval_.forbid_explicit_full_trials_depth_;
    }
  }
  ScopedForbidExplicitFullTrials(const ScopedForbidExplicitFullTrials&) = delete;
  ScopedForbidExplicitFullTrials& operator=(const ScopedForbidExplicitFullTrials&) = delete;

 private:
  LocalConeEvaluator& eval_;
};

/// RAII transactional trial sandbox. Rolls back DesignView, IncrementalAbacus,
/// TimingView (FrozenConeBoundary), and exact net parasitics unless commit() is called.
class LocalConeEvaluator::TrialScope {
 public:
  enum class NetMutation {
    kUnchanged,
    kGeometryOnly,
    kEquivalentPinSwap,
    kStructural,
  };

  TrialScope(LocalConeEvaluator& eval, std::span<const ieco::InstId> seed_insts,
             std::span<const ieco::NetId> initial_orig_nets = {},
             bool pause_event_observers = true);
  ~TrialScope();

  TrialScope(const TrialScope&) = delete;
  TrialScope& operator=(const TrialScope&) = delete;

  /// Record a pre-existing net before mutating it so rollback restores its exact
  /// original RC (GR / SPEF / Steiner) and commit marks it dirty for GR.
  void trackOriginalNet(ieco::NetId net);
  void trackOriginalNets(std::span<const ieco::NetId> nets);
  void trackIncidentOriginalNets(ieco::InstId inst, bool include_high_fanout_inputs = false);
  /// Record EVERY pre-existing incident signal net (including >128-pin inputs) before
  /// structural mutations such as cloning or pin-swapping so high-fanout nets are always
  /// snapshotted as original nets and never misclassified as created nets.
  void trackAllIncidentOriginalNets(ieco::InstId inst) {
    trackIncidentOriginalNets(inst, /*include_high_fanout_inputs=*/true);
  }

  /// Explicitly register a net mutated by `DesignView::swapEquivalentPins()` so Post-GR
  /// trial and commit both safely reuse its cached 3D GR RouteTree3D (never misclassifying
  /// same-count buffer insert / unbuffer topology edits as equivalent pin swaps).
  void markEquivalentPinSwapNet(ieco::NetId net);

  /// Record a newly created net during this trial so rollback deletes its RC
  /// before EcoTransaction destroys it, and commit marks it dirty for GR.
  void trackCreatedNet(ieco::NetId net);

  /// Refresh local placement Steiner RC on `nets` INSIDE this trial while recording
  /// every pre-existing net in `mutated_rc_nets_` so rollback restores exact original RC
  /// with zero drift even if rollback occurs before evaluateFullIncremental().
  void refreshLocalNets(std::span<const ieco::NetId> nets);

  /// Classify how a tracked net was mutated relative to its pre-trial snapshot.
  NetMutation classifyNetMutation(
      ieco::NetId net, std::vector<std::pair<ieco::PinId, int64_t>>* out_moved_pins = nullptr,
      int64_t* out_max_pin_disp = nullptr) const;

  /// Flush IncrementalAbacus pending moves into DesignView inside this trial,
  /// automatically tracking moved instances' incident nets (including >128-pin inputs)
  /// and cumulative Manhattan displacement from frozen pre-trial locations.
  /// When `custom_max_disp_dbu > 0`, enforces that displacement ceiling instead of default.
  bool flushAbacusMoves(std::vector<ieco::InstId>* moved_insts = nullptr,
                        int64_t custom_max_disp_dbu = 0);

  /// Maximum cumulative Manhattan displacement (DBU) of any existing cell moved by Abacus.
  int64_t maxAbacusDisplacementDbu() const { return max_abacus_disp_dbu_; }
  /// Total summed Manhattan displacement (DBU) across unique existing cells moved by Abacus.
  int64_t totalAbacusDisplacementDbu() const { return total_abacus_disp_dbu_; }
  /// Number of unique existing instances moved by Abacus inside this trial.
  uint32_t movedAbacusInstCount() const { return moved_abacus_insts_; }

  /// Re-estimate local Steiner RC on tracked + extra nets and evaluate the
  /// 2-hop FrozenConeBoundary trial (<0.4 ms screening).
  LocalConeMetrics evaluateTrial(std::span<const ieco::PinId> watched_pins = {},
                                 std::span<const ieco::NetId> extra_local_nets = {});

  /// Authoritative reversible full-incremental evaluation (P0-D / Contract S4):
  /// Refreshes EVERY genuinely structurally/geometrically modified net (no 2-site or >64-pin
  /// exemptions), runs full incremental OpenSTA + findRequireds() + full rebuildAllDrvSets()
  /// WHILE the ECO and Abacus transactions remain reversible!
  LocalConeMetrics evaluateFullIncremental(std::span<const ieco::PinId> watched_pins = {},
                                           std::span<const ieco::NetId> extra_local_nets = {});

  /// Force-refresh `local_nets` with 2D Steiner RC inside this read-only trial
  /// to compute an apples-to-apples baseline against structural 2D-Steiner candidates.
  LocalConeMetrics evaluateSteinerBaseline(std::span<const ieco::PinId> watched_pins,
                                           std::span<const ieco::NetId> local_nets);

  /// Commit the trial (DesignView + Abacus + mark touched nets dirty in Timing/Routing).
  void commit();

  /// Explicitly roll back (also triggered automatically by destructor if uncommitted).
  void rollback();

  bool committed() const { return committed_; }
  bool rolledBack() const { return rolled_back_; }

 private:
  LocalConeEvaluator& eval_;
  std::unique_ptr<ieco::ScopedCallbackPause> pause_guard_;
  ieco::EcoTransaction eco_tx_;
  bool abacus_tx_active_ = false;
  bool any_cell_moved_ = false;
  int64_t max_abacus_disp_dbu_ = 0;
  int64_t total_abacus_disp_dbu_ = 0;
  uint32_t moved_abacus_insts_ = 0;
  std::unique_ptr<ieco::TimingView::TrialScope> timing_scope_;

  std::vector<ieco::InstId> seed_insts_;
  uint32_t orig_inst_slots_ = 0;
  uint32_t orig_net_slots_ = 0;
  std::unordered_map<ieco::InstId, ieco::PointDbu> orig_inst_loc_;
  std::unordered_set<ieco::InstId> unique_moved_old_insts_;
  std::unordered_map<ieco::NetId, SavedNetRc> saved_orig_rc_;
  std::unordered_map<ieco::NetId, size_t> orig_net_pin_count_;
  std::unordered_map<ieco::NetId, uint64_t> orig_net_pin_sig_;
  std::unordered_map<ieco::NetId, ieco::PinId> orig_net_driver_;
  std::unordered_map<ieco::NetId, int64_t> orig_net_hpwl_;
  std::unordered_map<ieco::PinId, ieco::PointDbu> orig_pin_loc_;
  std::unordered_set<ieco::NetId> equiv_pin_swap_nets_;
  std::unordered_set<ieco::NetId> geom_displaced_nets_;
  std::unordered_set<ieco::NetId> mutated_rc_nets_;
  std::unordered_set<ieco::NetId> created_nets_;
  bool committed_ = false;
  bool rolled_back_ = false;
};

}  // namespace ecc_placeopt::analysis
