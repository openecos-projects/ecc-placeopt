// SPDX-License-Identifier: MIT
// Atomic and compound setup optimization operators built on LocalConeEvaluator,
// CellCandidates, DelayPenaltyTable, DualPolarityVg, and PhysicalFieldPort.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ecc_placeopt/opt/repair/setup_search.hpp"
#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/physical_field_port.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/candidates/delay_penalty.hpp"
#include "ecc_placeopt/opt/repair/analytical_sizer.hpp"
#include "ieco/eco_transaction.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::opt {

namespace detail {

// Use the same electrical thresholds before spending a probe and in the
// standalone VG operator. The latter may also be called outside ConeOpt.
bool vgLoadEligible(const ieco::DesignView& design, const ieco::TimingView& timing,
                    ieco::NetId net, ieco::PinId driver, float fo4_s);

/// Physics-based sheddable wire-RC delay score (`R_drv * C_wire`) for unifying Launch-FF Q
/// (`DFF*/Q`) and medium-fanout (`FO=1..8`, `10-35 fF`) heavy-wire logic isolation priority.
inline double computeSheddableWireDelayScore(float net_total_cap_f, float sum_pin_cap_f,
                                             float drv_res_ohm, bool is_seq) {
  if (!std::isfinite(net_total_cap_f) || net_total_cap_f <= 0.0f) return 0.0;
  const double c_pin =
      (std::isfinite(sum_pin_cap_f) && sum_pin_cap_f > 0.0f) ? static_cast<double>(sum_pin_cap_f) : 0.0;
  const double c_wire = std::max(0.0, static_cast<double>(net_total_cap_f) - c_pin);
  const double r_drv = (std::isfinite(drv_res_ohm) && drv_res_ohm > 0.0f)
                           ? static_cast<double>(drv_res_ohm)
                           : (is_seq ? 450.0 : 250.0);
  // Sequential Launch-FF Q pins have higher marginal delay sensitivity per fF of wire load
  // (no upstream stage to share drive, and direct launch-to-first-gate slew amplification).
  return (is_seq ? 1.25 : 1.0) * r_drv * c_wire;
}

/// True when a net carries enough sheddable wire capacitance / wire-RC delay to justify
/// Launch-FF Q or medium-fanout (`FO=1..8`) isolation probing (zero arbitrary FO cutoffs!).
inline bool isHeavyWireIsolationCandidate(float net_total_cap_f, float sum_pin_cap_f,
                                          float drv_res_ohm, float d_fo4_s, float c_buf_typ_f,
                                          bool is_seq) {
  if (!std::isfinite(net_total_cap_f) || net_total_cap_f <= 0.0f) return false;
  const double c_pin =
      (std::isfinite(sum_pin_cap_f) && sum_pin_cap_f > 0.0f) ? static_cast<double>(sum_pin_cap_f) : 0.0;
  const double c_wire = std::max(0.0, static_cast<double>(net_total_cap_f) - c_pin);
  const double c_buf = std::max(1e-15, static_cast<double>(c_buf_typ_f));
  const double fo4 = std::max(20e-12, static_cast<double>(d_fo4_s));
  const double score = computeSheddableWireDelayScore(net_total_cap_f, sum_pin_cap_f, drv_res_ohm, is_seq);
  return (c_wire >= (is_seq ? 2.5 : 3.0) * c_buf) || (score >= 0.25 * fo4);
}

// Compare generated bottom-up trees without modifying their replay order.
bool sameVgTopology(const ieco::BufferTreePlan& a, const ieco::BufferTreePlan& b);

// Isolating an external load only helps the internal arc if the new input
// is materially smaller and the buffer can safely drive the old load.
inline bool canUnloadOutput(float load, float input, float max_cap, float typical_cap) {
  return std::isfinite(load) && std::isfinite(input) && input > 0.0f &&
         load >= std::max(1.35f * input, input + 0.5f * typical_cap) &&
         load <= 0.94f * max_cap;
}

// A branch can be deep without being a serial chain. Retain direct loads
// on the original driver, and add at most one level to the selected branch.
inline bool validBranchSplit(size_t fanout, size_t moved, uint32_t depth) {
  return fanout >= 3 && moved > 0 && moved < fanout && depth <= 8;
}

// Probe and live replay must agree. A local pin can improve while other
// endpoints on the same tree lose much more slack.
inline bool branchSplitImprovesSetup(float cone_gain, float wns_gain, float tns_gain,
                                     float gain_floor, float wns_tolerance) {
  return std::isfinite(cone_gain) && std::isfinite(wns_gain) && std::isfinite(tns_gain) &&
         wns_gain >= -wns_tolerance && tns_gain >= -1e-12f && cone_gain > 1e-13f &&
         (cone_gain > gain_floor || wns_gain > gain_floor || tns_gain > gain_floor);
}

/// Conservative analytical pre-filter before opening a TrialScope for `tryUpsizeInst`.
/// Returns true ONLY when a wider/same-width candidate has strictly worse self-delay (> 2 ps),
/// no meaningful output slew improvement (<= 2 ps), non-decreasing input capacitance, and zero
/// local DRV — guaranteeing zero QoR loss while pruning clearly dominated oversized masters.
inline bool isAnalyticallyDominatedUpsize(uint32_t base_local_drv, float base_delay_s,
                                          float base_slew_s, float cand_delay_s, float cand_slew_s,
                                          float cur_in_cap_f, float cand_in_cap_f,
                                          int32_t cur_width_dbu, int32_t cand_width_dbu) {
  if (base_local_drv > 0u) return false;
  if (!std::isfinite(base_delay_s) || !std::isfinite(cand_delay_s) ||
      base_delay_s <= 0.0f || cand_delay_s <= 0.0f) {
    return false;
  }
  if (cand_width_dbu < cur_width_dbu) return false;
  if (std::isfinite(cur_in_cap_f) && std::isfinite(cand_in_cap_f) &&
      cand_in_cap_f < cur_in_cap_f - 1e-18f) {
    return false;
  }
  const bool strictly_slower = (cand_delay_s > base_delay_s + 2.0e-12f);
  const bool no_slew_help =
      (!std::isfinite(base_slew_s) || !std::isfinite(cand_slew_s) ||
       cand_slew_s >= base_slew_s - 2.0e-12f);
  return strictly_slower && no_slew_help;
}

/// Cross-pass rejected (inst, master) trial cache with exact incident-net neighborhood
/// invalidation. Caches ONLY theta-independent electrical/physical hard rejections so
/// relaxing shadow prices never skips a viable candidate, and bumps per-instance epochs on
/// any commit touching an incident signal net.
struct RejectedTrialCache {
  std::unordered_map<ieco::InstId, uint32_t> inst_epoch;
  std::unordered_map<uint64_t, uint32_t> rejected_epoch;
  uint64_t hits = 0;
  uint64_t stores = 0;

  static uint64_t makeKey(ieco::InstId inst, ieco::MasterId master) {
    return (static_cast<uint64_t>(inst) << 32) | static_cast<uint64_t>(master);
  }

  uint32_t currentEpoch(ieco::InstId inst) const {
    auto it = inst_epoch.find(inst);
    return (it != inst_epoch.end()) ? it->second : 0u;
  }

  bool isRejected(ieco::InstId inst, ieco::MasterId master) {
    auto it = rejected_epoch.find(makeKey(inst, master));
    if (it != rejected_epoch.end() && it->second == currentEpoch(inst)) {
      ++hits;
      return true;
    }
    return false;
  }

  void markRejected(ieco::InstId inst, ieco::MasterId master) {
    rejected_epoch[makeKey(inst, master)] = currentEpoch(inst);
    ++stores;
  }

  void invalidateInst(ieco::InstId inst) {
    if (inst != ieco::kInvalidId) ++inst_epoch[inst];
  }

  void invalidateNeighborhood(const ieco::DesignView& design,
                              const std::unordered_set<ieco::InstId>& committed_insts) {
    if (committed_insts.empty() || rejected_epoch.empty()) return;
    std::unordered_set<ieco::NetId> dirty_nets;
    for (ieco::InstId ci : committed_insts) {
      invalidateInst(ci);
      if (ci == ieco::kInvalidId || !design.isInstAlive(ci)) continue;
      for (ieco::PinId p : design.instPins(ci)) {
        const ieco::NetId n = design.pinNet(p);
        if (n != ieco::kInvalidId && design.isNetAlive(n) && !design.isClockNet(n)) {
          dirty_nets.insert(n);
        }
      }
    }
    for (ieco::NetId nid : dirty_nets) {
      for (ieco::PinId p : design.netPins(nid)) {
        if (!design.isPinAlive(p) || design.pinIsIoPort(p)) continue;
        invalidateInst(design.pinInst(p));
      }
    }
  }

  void clear() {
    inst_epoch.clear();
    rejected_epoch.clear();
  }
};

struct PinPermutation {
  std::array<std::pair<ieco::PinId, ieco::PinId>, 2> pairs{
      {{ieco::kInvalidId, ieco::kInvalidId}, {ieco::kInvalidId, ieco::kInvalidId}}};
  uint8_t pair_count = 0;

  bool empty() const { return pair_count == 0u; }
  void clear() {
    pairs[0] = {ieco::kInvalidId, ieco::kInvalidId};
    pairs[1] = {ieco::kInvalidId, ieco::kInvalidId};
    pair_count = 0u;
  }
  void setSingle(ieco::PinId a, ieco::PinId b) {
    pairs[0] = {a, b};
    pairs[1] = {ieco::kInvalidId, ieco::kInvalidId};
    pair_count = 1u;
  }
  void setDouble(ieco::PinId a1, ieco::PinId b1, ieco::PinId a2, ieco::PinId b2) {
    pairs[0] = {a1, b1};
    pairs[1] = {a2, b2};
    pair_count = 2u;
  }
};

/// Atomically apply a 1-pair or 2-pair symmetric pin permutation to `inst` inside a single
/// `EcoTransaction`, verifying pin liveness, ownership, pairwise distinctness, and rolling back
/// the entire permutation if any pair swap fails (atomic compound pin-swap replay).
bool applyPinPermutationAtomic(ieco::DesignView& design, ieco::InstId inst,
                               const PinPermutation& perm,
                               std::vector<ieco::NetId>* swapped_nets_out = nullptr);

}  // namespace detail

// A side load is safe to shrink only if all timed arcs through the
// single-output cell have slack, including arrivals from other inputs.
std::optional<float> singleOutputLoadSlack(const ieco::DesignView& design,
                                           const ieco::TimingView& timing, ieco::InstId inst);

struct VgSearchStats {
  uint32_t plans = 0;
  uint32_t arc_scored = 0;
  uint32_t single_trials = 0;
  uint32_t resize_trials = 0;
  uint32_t steiner_trials = 0;
  uint32_t single_commits = 0;
  uint32_t resize_commits = 0;
  uint32_t steiner_commits = 0;
  uint32_t parallel_trials = 0, parallel_commits = 0;
  uint32_t driver_alternatives = 0, driver_commits = 0;
  uint32_t branch_resize_trials = 0, branch_resize_commits = 0;
  uint32_t backups = 0, backup_commits = 0;
  uint32_t reordered_duplicates = 0;
};

struct SetupOpOptions {
  bool zero_displacement_only = false;
  bool check_hold = true;
  bool enforce_local_hold_floor = false;
  float hold_margin_s = 0.0f;
  float min_gain_s = 1e-13f;
  float wns_tolerance_s = 0.5e-12f;
  double dap_area_weight_ps_per_um2 = 0.65;
  bool use_gr_routes = true;
  bool include_inverters = true;
  bool use_centroid_inverter_pair_sites = false;
  // Structural placement-RC edits can cross frozen STA boundaries.
  bool full_incremental_buffer_trial = false;
  bool dense_clone_bottlenecks_only = false;
  double max_utilization = 0.972;
  bool dry_run = false;
  const analysis::PhysicalFieldPort* field_port = nullptr;
  // Unified Bonn-ROI scoring context (active when bonn_cost_model != nullptr).
  const BonnRoiCostModel* bonn_cost_model = nullptr;
  const OpGainCalibrator* gain_calibrator = nullptr;
  double cone_weight = 1.0;
  double roi_shadow_price_s = 0.0;
  double target_slack_s = 0.0;
  float active_orig_slack_s = 0.0f;
  bool allow_branch_split = false;
  bool vg_output_arcs = false;
  SetupSearch search;
  bool vg_joint = false;
  VgSearchStats* vg_stats = nullptr;
  // Also consider moving all loads of a weak combinational output.
  bool allow_logic_isolation = false;
  // Unlock multi-stage forward-slew ChainResize DP, FO>=2 multi-partition CloneGate,
  // and Elmore/2-pin symmetric PinSwap on whitespace-rich uncongested violating dies.
  bool unlock_aggressive_ops = false;
  // Optional cross-pass cache of theta-independent hard-rejected (inst, master) trials.
  detail::RejectedTrialCache* rejected_trial_cache = nullptr;
};

struct SetupOpOutcome {
  bool committed = false;
  float wns_gain_s = 0.0f;
  float tns_gain_s = 0.0f;
  float cone_slack_gain_s = 0.0f;
  uint32_t inserted_buffers = 0;
  uint32_t removed_cells = 0;
  ieco::MasterId chosen_master = ieco::kInvalidId;
  ieco::InstId co_resized_inst = ieco::kInvalidId;
  ieco::PinId swap_pin_a = ieco::kInvalidId;
  ieco::PinId swap_pin_b = ieco::kInvalidId;
  detail::PinPermutation pin_perm;
  double area_delta_um2 = 0.0;
  double leak_delta_w = 0.0;
  double total_disp_um = 0.0;
  double sib_tns_delta_s = 0.0;
  double timing_value_s = 0.0;
  double roi = 0.0;
  bool is_tier0 = false;
};

enum class StructuralProposalKind : uint8_t {
  kPairResize = 0,
  kChainResize = 1,
  kCloneGate = 2,
  kGateMove = 3,
  kVgRebuffer = 4,
  kLoadIsolation = 5,
  kInverterPair = 6,
};

/// Immutable, side-effect-free Phase B structural edit proposal enabling unified
/// cross-operator Bonn-ROI ranking and exact single-pass commit revalidation.
struct StructuralProposal {
  StructuralProposalKind kind = StructuralProposalKind::kPairResize;
  SetupOpClass op_class = SetupOpClass::kPairResize;

  ieco::InstId primary_inst = ieco::kInvalidId;
  ieco::NetId primary_net = ieco::kInvalidId;
  std::vector<ieco::InstId> touched_insts;
  std::vector<ieco::NetId> touched_nets;
  std::vector<std::pair<ieco::NetId, float>> upstream_cap_deltas;

  // Immutable operator payload
  std::vector<std::pair<ieco::InstId, ieco::MasterId>> resize_pairs;
  ieco::PinId pair_pin_swap_a = ieco::kInvalidId;
  ieco::PinId pair_pin_swap_b = ieco::kInvalidId;
  ieco::MasterId clone_orig_master = ieco::kInvalidId;  // kInvalidId => use clone_pair_master
  ieco::MasterId clone_pair_master = ieco::kInvalidId;
  std::vector<ieco::PinId> clone_moved_sinks;
  ieco::PointDbu target_loc{};
  ieco::BufferTreePlan vg_plan{};
  ieco::MasterId vg_driver_master = ieco::kInvalidId;
  // Extra 1-hop coordinate polish master overrides discovered by polishFrozenConeInTrial.
  std::vector<std::pair<ieco::InstId, ieco::MasterId>> polish_resizes;
  // Coupled outputs must still be present when this plan is replayed.
  std::vector<ieco::PinId> vg_siblings;
  bool vg_unload_output = false;
  bool vg_single_alternative = false;
  bool vg_driver_alternative = false;
  bool vg_backup = false;
  bool vg_steiner_alternative = false;
  ieco::MasterId vg_original_master = ieco::kInvalidId;
  ieco::PinId vg_driver_pin = ieco::kInvalidId;
  std::vector<ieco::PinId> vg_original_pins;
  bool branch_split = false;
  bool logic_isolation = false;

  float wns_gain_s = 0.0f;
  float tns_gain_s = 0.0f;
  float out_gain_s = 0.0f;
  double sib_tns_delta_s = 0.0;
  double area_delta_um2 = 0.0;
  double leak_delta_w = 0.0;
  double total_disp_um = 0.0;
  uint32_t inserted_buffers = 0;
  bool drv_win = false;
  bool is_tier0 = false;
  double timing_value_s = 0.0;
  double roi = 0.0;
};

/// Try upsizing or VT-swapping `inst` using CellCandidates + optional DAP scoring.
/// When `opts.zero_displacement_only` is true, ONLY evaluates same-footprint
/// (`width_dbu == cur.width_dbu`) VT/drive swaps and never invokes Abacus moves.
SetupOpOutcome tryUpsizeInst(ieco::InstId inst, analysis::LocalConeEvaluator& eval,
                             const CellCandidates& candidates,
                             const DelayPenaltyTable* dap_table = nullptr,
                             const SetupOpOptions& opts = {});

/// Compound 2-gate driver+sink upsize (breaks X0P5 -> X0P7 chain deadlocks where
/// upsizing the sink alone overloads the tiny driver!).
SetupOpOutcome tryUpsizePair(ieco::InstId drv_inst, ieco::InstId snk_inst,
                             analysis::LocalConeEvaluator& eval,
                             const CellCandidates& candidates,
                             const DelayPenaltyTable* dap_table = nullptr,
                             const SetupOpOptions& opts = {});

/// Try swapping Boolean-symmetric equivalent input pins on `inst` to move the
/// latest-arriving signal onto the fastest (lowest-delay / lowest-cap) input pin.
SetupOpOutcome trySwapEquivalentPins(ieco::InstId inst, analysis::LocalConeEvaluator& eval,
                                     const SetupOpOptions& opts = {},
                                     const CellCandidates* candidates = nullptr);

/// Try cloning high-fanout combinational driver `inst` to split critical vs
/// non-critical loads (`DesignView::cloneInst`), legalized via IncrementalAbacus.
SetupOpOutcome tryCloneInst(ieco::InstId inst, analysis::LocalConeEvaluator& eval,
                            const SetupOpOptions& opts = {},
                            const CellCandidates* candidates = nullptr);

/// Try moving combinational `inst` toward the slack-weighted barycenter of its
/// driving and critical sink pins, legalized via IncrementalAbacus.
SetupOpOutcome tryMoveInstTowardCriticalCenter(ieco::InstId inst,
                                               analysis::LocalConeEvaluator& eval,
                                               const SetupOpOptions& opts = {});

/// Try Dual-Polarity (BUF+INV) Van Ginneken rebuffering on `net`, optionally
/// co-sizing the root driver, verified inside LocalConeEvaluator::TrialScope.
SetupOpOutcome tryRebufferNetVg(ieco::NetId net, analysis::LocalConeEvaluator& eval,
                                const analysis::TechDesignScale& scale,
                                const CellCandidates& candidates,
                                const SetupOpOptions& opts = {});

/// Try swapping capture/endpoint sequential FF `ff_inst` (watching `endpoint_pin` D-cap
/// + setup margin AND outgoing Q paths!) to a faster-VT or lower-D-cap equivalent FF.
SetupOpOutcome tryEndpointFFMove(ieco::InstId ff_inst, ieco::PinId endpoint_pin,
                                 analysis::LocalConeEvaluator& eval,
                                 const CellCandidates& candidates,
                                 const DelayPenaltyTable* dap_table = nullptr,
                                 const SetupOpOptions& opts = {});

/// Try downsizing non-critical off-path sibling loads on critical net `crit_net`
/// to reduce capacitive load on the critical branch while protecting sibling slack >= `side_slack_floor_s`.
SetupOpOutcome tryLoadDownsizeOnNet(ieco::NetId crit_net, float side_slack_floor_s,
                                    analysis::LocalConeEvaluator& eval,
                                    const analysis::TechDesignScale& scale,
                                    const CellCandidates& candidates,
                                    const SetupOpOptions& opts = {});

/// Side-effect-free dry-run prober returning winning `(sibling_inst, target_master)`
/// downsizes on `crit_net` for batched wave commitment (zero per-edit STA syncs).
std::vector<std::pair<ieco::InstId, ieco::MasterId>> probeLoadDownsizeOnNet(
    ieco::NetId crit_net, float side_slack_floor_s, analysis::LocalConeEvaluator& eval,
    const analysis::TechDesignScale& scale, const CellCandidates& candidates,
    const SetupOpOptions& opts = {});

/// Try joint 2-to-3 gate chain resizing along a critical path when single/pair upsizing stalls.
SetupOpOutcome tryChainResize(std::span<const ieco::InstId> chain_insts,
                              analysis::LocalConeEvaluator& eval,
                              const CellCandidates& candidates,
                              const DelayPenaltyTable* dap_table = nullptr,
                              const SetupOpOptions& opts = {});

/// Try formally-equivalent local logic restructuring on adjacent critical gates `(prev_inst -> inst)`:
///   1) InvPairBypass: INV -> INV bypass & delete
///   2) AssociativePinPush: (AND/OR/XOR) late-input push 1 stage closer to output
///   3) GateInvFusion: G -> INV fused to exact Boolean-complement library cell (e.g. NAND2+INV -> AND2)
SetupOpOutcome tryLogicRestructure(ieco::InstId prev_inst, ieco::InstId inst,
                                   analysis::LocalConeEvaluator& eval,
                                   const CellCandidates& candidates,
                                   const SetupOpOptions& opts = {});

enum class LogicRestructureKind : uint8_t {
  kInvPairBypass = 0,
  kGateInvFusion = 1,
  kAssocPinPush = 2,
};

struct PendingLogicRestructure {
  LogicRestructureKind kind = LogicRestructureKind::kInvPairBypass;
  ieco::InstId prev_inst = ieco::kInvalidId;
  ieco::InstId inst = ieco::kInvalidId;
  ieco::MasterId fused_master = ieco::kInvalidId;
  std::vector<std::pair<std::string, std::string>> pin_map;
  ieco::PinId pin_late = ieco::kInvalidId;
  ieco::PinId pin_early = ieco::kInvalidId;
  std::vector<ieco::NetId> write_nets;
  std::vector<ieco::NetId> read_nets;
};

/// Read-only local-projection probe for formally-equivalent local logic restructuring.
std::optional<PendingLogicRestructure> probeLogicRestructure(
    ieco::InstId prev_inst, ieco::InstId inst, analysis::LocalConeEvaluator& eval,
    const CellCandidates& candidates, const SetupOpOptions& opts = {});

/// Commit a batch of strictly disjoint Phase 0b logic restructures with a single incremental
/// timing update, pinpoint DRV culprit pruning, and bounded binary-split fallback.
uint32_t applyLogicRestructureBatch(std::span<const PendingLogicRestructure> batch,
                                    analysis::LocalConeEvaluator& eval, const SetupOpOptions& opts,
                                    const CellCandidates& candidates,
                                    std::vector<bool>* committed_flags_out = nullptr);

/// Fast in-cone single buffer dissolve (unbuf) on a critical path buffer `buf_inst`.
/// When `candidates != nullptr` and `opts.search.ops` is enabled, also tries atomic
/// upstream driver LVT co-upsizing (comb/buf/seq) matching ECC-Sizer `probeUnbufferMoves`.
SetupOpOutcome tryUnbufferInst(ieco::InstId buf_inst, analysis::LocalConeEvaluator& eval,
                               const SetupOpOptions& opts = {},
                               const CellCandidates* candidates = nullptr);

/// In-sandbox 1-hop coordinate sizing polish (port of ECC-Sizer `TrialScope::polishFrozenCone`).
/// Mutates `polish_insts` in-place inside an active `TrialScope` (using nested EcoTx/AbacusTx
/// rollback per candidate) and returns the final improved metrics and master map.
analysis::LocalConeMetrics polishFrozenConeInTrial(
    analysis::LocalConeEvaluator& eval, analysis::LocalConeEvaluator::TrialScope& trial,
    std::span<const ieco::InstId> polish_insts, std::span<const ieco::PinId> watched,
    std::span<const ieco::NetId> eval_nets, const analysis::LocalConeMetrics& eval_base,
    const analysis::LocalConeMetrics& cur_metrics, const CellCandidates& candidates,
    const SetupOpOptions& opts, uint32_t max_passes = 2);

// --- Side-effect-free Phase B Structural Probers & Exact Single-Pass Apply ---
std::optional<StructuralProposal> probeUpsizePair(ieco::InstId drv_inst, ieco::InstId snk_inst,
                                                  analysis::LocalConeEvaluator& eval,
                                                  const CellCandidates& candidates,
                                                  const DelayPenaltyTable* dap_table = nullptr,
                                                  const SetupOpOptions& opts = {});

std::optional<StructuralProposal> probeChainResize(std::span<const ieco::InstId> chain_insts,
                                                   analysis::LocalConeEvaluator& eval,
                                                   const CellCandidates& candidates,
                                                   const DelayPenaltyTable* dap_table = nullptr,
                                                   const SetupOpOptions& opts = {});

std::optional<StructuralProposal> probeCloneInst(ieco::InstId inst,
                                                 analysis::LocalConeEvaluator& eval,
                                                 const SetupOpOptions& opts = {},
                                                 const CellCandidates* candidates = nullptr);

std::optional<StructuralProposal> probeMoveInstTowardCriticalCenter(
    ieco::InstId inst, analysis::LocalConeEvaluator& eval, const SetupOpOptions& opts = {});

std::optional<StructuralProposal> probeRebufferNetVg(ieco::NetId net,
                                                     analysis::LocalConeEvaluator& eval,
                                                     const analysis::TechDesignScale& scale,
                                                     const CellCandidates& candidates,
                                                     const SetupOpOptions& opts = {},
                                                     std::optional<StructuralProposal>* backup = nullptr);

/// Side-effect-free probe isolating non-critical / remote off-path loads behind
/// 1 strong fastest-VT buffer placed near the driver (port of ecc-sizer-refactor
/// probeLoadIsolationMoves), unloading heavy nets without adding stages to critical sinks.
std::optional<StructuralProposal> probeLoadIsolation(ieco::NetId net,
                                                     analysis::LocalConeEvaluator& eval,
                                                     const analysis::TechDesignScale& scale,
                                                     const CellCandidates& candidates,
                                                     const SetupOpOptions& opts = {});

/// Side-effect-free probe inserting a tapered fastest-VT inverter pair (INV_1 -> INV_2)
/// on long or heavy-capacitance nets (port of ecc-sizer-refactor probeInverterPairMoves).
std::optional<StructuralProposal> probeInverterPair(ieco::NetId net,
                                                    analysis::LocalConeEvaluator& eval,
                                                    const analysis::TechDesignScale& scale,
                                                    const CellCandidates& candidates,
                                                    const SetupOpOptions& opts = {});

/// Apply an immutable StructuralProposal inside a fresh TrialScope, re-verifying
/// Abacus legality, hold, DRV, and timing on live state before committing.
SetupOpOutcome applyStructuralProposal(const StructuralProposal& prop,
                                       analysis::LocalConeEvaluator& eval,
                                       const analysis::TechDesignScale& scale,
                                       const SetupOpOptions& opts = {});

/// Batched non-overlapping Phase 0 unbuffer edit (buffer removal + optional upstream resize).
struct PendingUnbufferEdit {
  ieco::InstId buf_inst = ieco::kInvalidId;
  ieco::InstId up_drv_inst = ieco::kInvalidId;
  ieco::MasterId up_master = ieco::kInvalidId;  // kInvalidId => remove buffer only
};

/// Commit a batch of strictly disjoint Phase 0 unbuffer edits with a single incremental
/// timing update, falling back via binary-split to exact singleton `tryUnbufferInst` on
/// any legality/DRV/hold/timing rollback.
uint32_t applyUnbufferBatch(std::span<const PendingUnbufferEdit> batch,
                            analysis::LocalConeEvaluator& eval, const SetupOpOptions& opts,
                            const CellCandidates* candidates,
                            std::vector<bool>* committed_flags_out = nullptr);

struct BatchedProposalItem {
  const StructuralProposal* prop = nullptr;
  SetupOpOptions opts;
};

struct BatchedProposalResult {
  std::vector<SetupOpOutcome> outcomes;  // 1:1 with input items
  uint32_t committed_count = 0;
  uint32_t batch_rollbacks = 0;
  uint32_t batch_splits = 0;
};

/// Commit a batch of strictly disjoint Phase B structural proposals with a single
/// incremental timing update, falling back via binary-split to exact singleton
/// `applyStructuralProposal` on any legality/DRV/hold/timing rollback.
BatchedProposalResult applyStructuralProposalsBatched(
    std::span<const BatchedProposalItem> items, analysis::LocalConeEvaluator& eval,
    const analysis::TechDesignScale& scale, bool check_hold, float hold_margin_s,
    float wns_tol_s, double max_utilization);

/// Compute per-upstream-net input capacitance deltas (net, delta_cap_f) when
/// replacing `inst` from its current master to `next_master`.
std::vector<std::pair<ieco::NetId, float>> computeInstUpstreamCapDeltas(
    const ieco::DesignView& design, const ieco::TimingView& timing, ieco::InstId inst,
    ieco::MasterId next_master);

/// Aggregate the signed load change of all resized sinks on each external input
/// net. A net whose driver also changes master is left to the live trial.
std::vector<std::pair<ieco::NetId, float>> computeCompoundExternalCapDeltas(
    const ieco::DesignView& design, const ieco::TimingView& timing,
    std::span<const std::pair<ieco::InstId, ieco::MasterId>> replacements);

}  // namespace ecc_placeopt::opt
