// SPDX-License-Identifier: MIT
// Native RepairSetup + Post-GR Stage 3s strict zero-displacement same-footprint
// VT/sizing polish (runZeroDispSameFootprintPolish).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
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
#include "ecc_placeopt/opt/repair/vg_probe_policy.hpp"

namespace ecc_placeopt::opt {

// Passed only between consecutive committed setup checkpoints. A new
// outer attempt must start with empty history and the full budget.
struct SetupProgress {
  std::unordered_set<ieco::NetId> iso, inv2, vg;
  uint32_t low_gain_passes = 0;
  uint32_t passes = 0;
  uint32_t commits = 0;
  bool reduce_vg = false;
  bool plateau = false;

  uint32_t quota(uint32_t limit) const {
    return reduce_vg ? limit - limit / 2u : limit;
  }
  void observe(double relative_gain, uint32_t probes, uint32_t accepted) {
    low_gain_passes = relative_gain < 0.01 ? low_gain_passes + 1 : 0;
    reduce_vg = probes > 0 && 10ull * accepted < probes;
    plateau = low_gain_passes >= 2;
  }
};

struct RepairSetupOptions {
  float cone_band_s = std::numeric_limits<float>::infinity();
  float cone_slack_loss_budget_s = std::numeric_limits<float>::infinity();
  bool zero_displacement_only = false;
  bool allow_pin_swap = true;
  bool allow_clone = true;
  bool allow_gate_move = true;
  bool allow_vg_rebuffer = true;
  // Unset keeps the legacy VG policy for both structural operators.
  std::optional<bool> allow_load_isolation;
  std::optional<bool> allow_inverter_pair;
  bool allow_endpoint_ff = true;
  bool allow_load_downsize = true;
  bool allow_chain_resize = true;
  bool allow_logic_restructure = true;
  bool allow_unbuffer = true;
  bool check_hold = true;
  bool enforce_local_hold_floor = false;
  float hold_margin_s = 0.0f;
  float slack_margin_s = 0.0f;
  float side_slack_floor_s = 0.0f;
  double dap_area_weight_ps_per_um2 = 0.65;
  uint32_t max_passes = 3;
  uint32_t max_paths_per_pass = 24;
  uint32_t max_commits = 200;
  bool use_area_budget = false;
  double max_area_growth_um2 = 0.0;
  double phase_a_area_share = 0.60;
  bool use_gr_routes = true;
  bool dense_clone_bottlenecks_only = false;
  double max_utilization = 0.972;
  const analysis::PhysicalFieldPort* field_port = nullptr;
  // Bonn-ROI + CriticalConeGraph + VirtualSlackGraph unified engine controls.
  bool enable_bonn_roi = true;
  double wns_weight = 1.0;
  double tns_weight = 1.0;
  double roi_start_mult = 1.0;
  double roi_eps_cost = 0.25;
  uint32_t max_analytical_drivers = 1024;
  uint32_t max_trial_verify_per_wave = 40;
  uint32_t max_phase_b_vg_probes = 20;
  SetupSearch search;
  SetupProgress* progress = nullptr;
  VgProbePolicy vg_policy = VgProbePolicy::kLegacy;
  uint32_t max_phase_b_iso_probes = 32;
  uint32_t max_phase_b_inv2_probes = 12;
  uint32_t max_phase_b_clone_probes = 16;
  uint32_t max_phase_b_pair_probes = 14;
  uint32_t max_phase_b_chain_probes = 8;
  uint32_t max_phase_b_move_probes = 16;
  bool independent_topology_waves = false;
  bool per_group_band = false;
  bool flow_ranking = false;
  // Late setup repair: spend compound probes on viable gates in descending
  // order of the negative endpoint mass reachable through them.
  bool prioritize_shared_resizes = false;
  bool allow_branch_split = false;
  bool allow_logic_isolation = false;
  // Unlock multi-stage forward-slew ChainResize DP, FO>=2 multi-partition CloneGate,
  // and Elmore/2-pin symmetric PinSwap on whitespace-rich uncongested violating dies.
  bool unlock_aggressive_ops = false;
  // Optional wall-clock budget in seconds (<= 0 => unlimited).
  double max_wall_s = 0.0;
};

namespace detail {

// A driver is one output pin, not the sum of all flows on its cell.
// A change on an output-to-output timing arc can benefit both outputs.
struct VgDriver {
  ieco::NetId net;
  uint32_t node;
  float slack_s;
  double bucket;
  double priority;
  bool internal_arc;

  bool operator<(const VgDriver& other) const {
    if (bucket != other.bucket) return bucket < other.bucket;
    if (priority != other.priority) return priority > other.priority;
    if (slack_s != other.slack_s) return slack_s < other.slack_s;
    return net < other.net;
  }
};

inline double vgDriverPriority(float slew, float cap, const analysis::TechDesignScale& scale,
                               double pin_flow, bool internal_arc) {
  double overload = internal_arc ? 3.0 : 0.0;
  if (std::isfinite(slew) && scale.slew_typ > 0.0f && slew > 1.5f * scale.slew_typ)
    overload += slew / scale.slew_typ - 1.5;
  if (std::isfinite(cap) && scale.c_buf_typ > 0.0f && cap > 2.0f * scale.c_buf_typ)
    overload += 0.35 * (cap / scale.c_buf_typ - 2.0);
  return (1.0 + overload) * (1.0 + std::log2(std::max(1.0, 1.0 + pin_flow)));
}

// One structural wave. Cache eligibility by master, since an instance may
// have changed drive or VT since the previous wave. The probe still performs
// all placement, timing, electrical and utilization checks.
class ResizeProbeBudget {
 public:
  ResizeProbeBudget(uint32_t limit, bool protect_r2r, const CellCandidates* candidates)
      : limit_(limit),
        other_limit_(protect_r2r ? std::max(1u, static_cast<uint32_t>(limit * 35ull / 100u))
                                 : limit),
        candidates_(candidates) {}

  bool available(bool reg2reg) const {
    return used_ < limit_ && (reg2reg || other_used_ < other_limit_);
  }

  bool claim(bool reg2reg, std::initializer_list<ieco::MasterId> masters) {
    if (!available(reg2reg) || masters.size() == 0) return false;
    if (candidates_) {
      for (auto master : masters) {
        auto [it, inserted] = eligible_.try_emplace(master, false);
        if (inserted) {
          it->second = !candidates_->upsizeCandidates(master, false, 1).empty();
        }
        if (!it->second) {
          ++skipped_;
          return false;
        }
      }
    }
    ++used_;
    if (!reg2reg) ++other_used_;
    return true;
  }

  uint32_t used() const { return used_; }
  uint32_t skipped() const { return skipped_; }

 private:
  uint32_t limit_, other_limit_;
  const CellCandidates* candidates_;
  uint32_t used_ = 0, other_used_ = 0, skipped_ = 0;
  std::unordered_map<ieco::MasterId, bool> eligible_;
};

// Each buffer operator keeps a separate history across passes of one setup phase.
// Admit high priority retries first, then prefer untested nets. A backfill scan
// reuses any remaining slots without lifting the per-wave or path-group caps.
class TopologyProbeBudget {
 public:
  explicit TopologyProbeBudget(uint32_t limit, bool diversify)
      : limit_(limit), diversify_(diversify) {}
  void exchangeHistory(std::unordered_set<ieco::NetId>& history) { history_.swap(history); }
  void setLimit(uint32_t limit) { limit_ = limit; }
  void beginWave(bool protect_reg2reg) {
    current_.clear();
    other_used_ = 0;
    other_limit_ = protect_reg2reg ? std::max(1u, static_cast<uint32_t>(limit_ * 35ull / 100u))
                                  : limit_;
    deferred_ = false;
  }

  bool claim(ieco::NetId net, bool reg2reg, bool backfill) {
    if (full() || (!reg2reg && other_used_ >= other_limit_) || current_.count(net)) return false;
    // Keep the first half (rounded up) of each quota in criticality order. In
    // particular a singleton quota always probes the most critical eligible net.
    if (diversify_ && !backfill && history_.count(net) &&
        (current_.size() >= limit_ - limit_ / 2u ||
         (!reg2reg && other_used_ >= other_limit_ - other_limit_ / 2u))) {
      deferred_ = true;
      return false;
    }
    current_.insert(net);
    if (!reg2reg) ++other_used_;
    if (diversify_) history_.insert(net);
    return true;
  }
  bool full() const { return current_.size() >= limit_; }
  bool needsBackfill() const { return deferred_ && !full(); }
  std::size_t uniqueNets() const { return history_.size(); }

 private:
  uint32_t limit_;
  bool diversify_;
  uint32_t other_limit_ = 0, other_used_ = 0;
  bool deferred_ = false;
  std::unordered_set<ieco::NetId> current_, history_;
};

}  // namespace detail

struct RepairSetupResult {
  uint32_t upsized_cells = 0;
  uint32_t endpoint_ff_swaps = 0;
  uint32_t load_downsizes = 0;
  uint32_t chain_resizes = 0;
  uint32_t restructures = 0;
  uint32_t unbuffered_cells = 0;
  uint32_t pin_swaps = 0;
  uint32_t cloned_cells = 0;
  uint32_t moved_cells = 0;
  uint32_t rebuffered_nets = 0;
  uint32_t branch_splits = 0;
  uint32_t logic_isolations = 0;
  uint32_t inserted_buffers = 0;
  uint32_t analytical_probes = 0;
  uint32_t trial_probes = 0;
  uint32_t phase_b_proposals = 0;
  uint32_t load_isolation_probes = 0, load_isolation_proposals = 0, load_isolation_commits = 0;
  uint32_t inverter_pair_probes = 0, inverter_pair_proposals = 0, inverter_pair_commits = 0;
  uint32_t wave_rollbacks = 0;
  uint32_t wave_bisections = 0;
  uint64_t sta_trials = 0;
  uint64_t local_trials = 0;
  uint64_t explicit_full_trials = 0;
  uint64_t fallback_full_trials = 0;
  uint64_t blocked_explicit_full_trials = 0;
  uint64_t full_sync_updates = 0;
  uint64_t begin_scope_syncs = 0;
  uint64_t drv_full_rebuilds = 0;
  uint64_t dcalc_level_resizes = 0;
  uint64_t sync_p0a = 0;
  uint64_t sync_p0b_ld = 0;
  uint64_t sync_p0b_lr = 0;
  uint64_t sync_pa = 0;
  uint64_t sync_pb_buf = 0;
  uint64_t sync_pb_oth = 0;
  uint64_t sync_cone = 0;
  float wns_before_s = 0.0f;
  float wns_after_s = 0.0f;
  float tns_before_s = 0.0f;
  float tns_after_s = 0.0f;
  float hold_wns_before_s = 0.0f;
  float hold_wns_after_s = 0.0f;
  double area_delta_um2 = 0.0;
};

namespace detail {

/// Divide a remaining binary-split budget across left and right sub-waves after consuming
/// one split, preventing both exponential 2^k blow-up and left-half starvation.
inline std::pair<uint32_t, uint32_t> splitBalancedBudget(uint32_t& split_budget) {
  if (split_budget == 0u) return {0u, 0u};
  --split_budget;
  const uint32_t left_budget = split_budget / 2u;
  const uint32_t right_budget = split_budget - left_budget;
  return {left_budget, right_budget};
}

/// Detect pathological full-STA fallback thrashing: when a pass incurs a storm of
/// fallback full-chip STA trials (`pass_fb_full >= 256`, or `pass_fb_full >= 64` and at
/// least half of total trials) while delivering negligible WNS AND TNS progress over
/// best-so-far, trigger an immediate plateau exit instead of burning additional passes.
inline bool shouldStopOnFallbackFullExplosion(uint64_t pass_fb_full,
                                              uint64_t pass_total_trials,
                                              float best_wns_gain_s,
                                              double best_rho_tns,
                                              float d_fo4_s) {
  const bool fb_storm =
      (pass_fb_full >= 256u) ||
      (pass_fb_full >= 64u && pass_total_trials > 0u &&
       pass_fb_full * 2u >= pass_total_trials);
  if (!fb_storm) return false;
  const float eff_fo4 = std::max(d_fo4_s, 20e-12f);
  const float min_wns_gain_s = std::max(0.10f * eff_fo4, 2.0e-12f);
  return (best_wns_gain_s < min_wns_gain_s) && (best_rho_tns < 0.005);
}

/// Zero-loss diminishing-return pass detector: true when a Setup pass yields negligible
/// progress (< 0.1 ps WNS gain AND < 0.2% relative TNS gain). Two consecutive diminishing
/// passes trigger an immediate plateau exit without discarding meaningful improvements.
inline bool isDiminishingReturnPass(float pass_wns_gain_s, double pass_rho_tns) {
  return (pass_wns_gain_s < 0.1e-12f) && (pass_rho_tns < 0.002);
}

/// Monotonic best-so-far diminishing-return tracker across Setup passes.
/// Anchors `< 0.1 ps` WNS and `< 0.2%` TNS progress strictly against best-so-far
/// `(best_wns_s, best_tns_s)` so pass-to-pass TNS noise oscillations NEVER reset the counter.
struct MonotonicDiminishingTracker {
  float best_wns_s = -std::numeric_limits<float>::infinity();
  float best_tns_s = -std::numeric_limits<float>::infinity();
  uint32_t consecutive_diminishing = 0;
  bool initialized = false;

  void init(float wns_s, float tns_s) {
    best_wns_s = wns_s;
    best_tns_s = tns_s;
    consecutive_diminishing = 0;
    initialized = true;
  }

  bool observe(float wns_s, float tns_s, float eff_fo4_s) {
    if (!initialized) {
      init(wns_s, tns_s);
      return false;
    }
    const float best_wns_gain = wns_s - best_wns_s;
    const double denom = std::max(std::abs(static_cast<double>(best_tns_s)),
                                  static_cast<double>(std::max(eff_fo4_s, 10e-12f)));
    const double best_rho_tns = static_cast<double>(tns_s - best_tns_s) / denom;
    if (wns_s > best_wns_s) best_wns_s = wns_s;
    if (tns_s > best_tns_s) best_tns_s = tns_s;
    if (isDiminishingReturnPass(best_wns_gain, best_rho_tns)) {
      ++consecutive_diminishing;
      return true;
    }
    consecutive_diminishing = 0;
    return false;
  }
};

/// O(1)-amortized exact incremental tracker for movable standard-cell area (um^2).
/// Matches `analysis::computeMovableStdCellAreaUm2(design)` bit-for-bit across resizes,
/// deletions, and monotonic slot creations without scanning all instances on every proposal!
struct IncrementalMovableAreaTracker {
  double area_um2 = 0.0;
  double base_area_um2 = 0.0;
  int64_t area_dbu2 = 0;
  int64_t base_area_dbu2 = 0;
  double dbu2 = 1e6;

  static int64_t instAreaDbu2(const ieco::DesignView& design, ieco::InstId iid) {
    if (iid == ieco::kInvalidId || !design.isInstAlive(iid) || design.isInstFixed(iid)) return 0;
    const ieco::MasterId mid = design.instMaster(iid);
    if (!design.isMasterCore(mid) || design.isMasterFiller(mid) ||
        design.isMasterEndcap(mid) || design.isMasterWelltap(mid)) {
      return 0;
    }
    return design.masterSize(mid).area();
  }

  void init(const ieco::DesignView& design) {
    const double dbu = static_cast<double>(std::max(1, design.dbuPerMicron()));
    dbu2 = dbu * dbu;
    int64_t total = 0;
    const uint32_t nslots = design.numInstSlots();
    for (ieco::InstId iid = 0; iid < nslots; ++iid) {
      total += instAreaDbu2(design, iid);
    }
    area_dbu2 = total;
    base_area_dbu2 = total;
    area_um2 = static_cast<double>(area_dbu2) / dbu2;
    base_area_um2 = area_um2;
  }

  struct EditGuard {
    uint32_t old_slots = 0;
    int64_t before_dbu2 = 0;
    std::vector<ieco::InstId> touched;
  };

  EditGuard beginEdit(const ieco::DesignView& design,
                      std::span<const ieco::InstId> touched_insts) const {
    EditGuard g;
    g.old_slots = design.numInstSlots();
    g.touched.reserve(touched_insts.size());
    for (ieco::InstId id : touched_insts) {
      if (id == ieco::kInvalidId || id >= g.old_slots) continue;
      if (std::find(g.touched.begin(), g.touched.end(), id) != g.touched.end()) continue;
      g.touched.push_back(id);
      g.before_dbu2 += instAreaDbu2(design, id);
    }
    return g;
  }

  void commitEdit(const ieco::DesignView& design, const EditGuard& g) {
    int64_t after_dbu2 = 0;
    for (ieco::InstId id : g.touched) {
      after_dbu2 += instAreaDbu2(design, id);
    }
    const uint32_t new_slots = design.numInstSlots();
    for (uint32_t id = g.old_slots; id < new_slots; ++id) {
      after_dbu2 += instAreaDbu2(design, id);
    }
    area_dbu2 = std::max<int64_t>(0, area_dbu2 + (after_dbu2 - g.before_dbu2));
    area_um2 = static_cast<double>(area_dbu2) / dbu2;
  }

  double growthUm2() const { return static_cast<double>(area_dbu2 - base_area_dbu2) / dbu2; }
};

}  // namespace detail

/// Iterative critical-path setup repair combining upsizing/VT-swap, pin-swap,
/// cloning, timing-driven cell move, and Dual-Polarity VG rebuffering.
RepairSetupResult runRepairSetup(analysis::LocalConeEvaluator& eval,
                                 const analysis::TechDesignScale& scale,
                                 const CellCandidates& candidates,
                                 const DelayPenaltyTable* dap_table = nullptr,
                                 const RepairSetupOptions& opts = {});

/// Read-only candidates for a single post-GR, equal-drive VT batch.
/// The caller must verify the whole batch under a rollback transaction.
std::vector<std::pair<ieco::InstId, ieco::MasterId>> criticalVtSwaps(
    const ieco::DesignView& design, const ieco::TimingView& timing,
    const CellCandidates& candidates, float slack_cutoff_s, float hold_floor_s);

struct ZeroDispPolishResult {
  uint32_t swapped = 0;
  uint32_t pin_swapped = 0;
  uint32_t drv_fixed = 0;
  float setup_wns_before_s = 0.0f;
  float setup_wns_after_s = 0.0f;
  float setup_tns_before_s = 0.0f;
  float setup_tns_after_s = 0.0f;
  float hold_wns_before_s = 0.0f;
  float hold_wns_after_s = 0.0f;
  uint32_t slew_before = 0;
  uint32_t cap_before = 0;
  uint32_t slew_after = 0;
  uint32_t cap_after = 0;
  double elapsed_s = 0.0;
};

/// Strictly zero-displacement (same/smaller width, same height, zero buffers,
/// zero cell moves, zero GR reroutes) dual-corner VT + drive + pin-swap polish
/// executed on fresh Post-GR parasitics before UsefulSkew and RepairHold
/// (Plan Section 6 item 7). When `vt_only_pin_identical` is true, ONLY swaps
/// strictly same-drive different-VT masters (LEF-pin-identical, safe post-DR!).
ZeroDispPolishResult runZeroDispSameFootprintPolish(
    analysis::LocalConeEvaluator& eval, const CellCandidates& candidates,
    float hold_margin_s = 0.0f, uint32_t max_swaps = 200,
    float slack_cutoff_s = 0.0f, bool vt_only_pin_identical = false,
    bool enforce_local_hold_floor = false);

struct ForwardSlewOptions {
  bool zero_displacement_only = false;
  bool check_hold = true;
  float hold_margin_s = 0.0f;
  float slew_ratio_thresh = 0.85f;
  float cap_ratio_thresh = 0.75f;
  float crit_slew_mult = 1.55f;
  float crit_cap_ratio = 0.70f;
  float side_slack_floor_s = 0.0f;
  double max_utilization = 0.965;
  uint32_t max_passes = 2;
  uint32_t wave_batch_size = 48;
  uint32_t max_edits = 512;
  const analysis::PhysicalFieldPort* field_port = nullptr;
};

struct ForwardSlewResult {
  uint32_t load_downsizes = 0;
  uint32_t driver_upsizes = 0;
  uint32_t waves_committed = 0;
  float wns_before_s = 0.0f;
  float wns_after_s = 0.0f;
};

/// Forward topological (source -> sink) zero-buffer slew & load-cap cleanup pass
/// (port of ecc-sizer-refactor Stage::FwdSlew). Shrinks slack-rich side-loads first,
/// then upsizes/VT-swaps overloaded drivers in-place before RepairDesign and ConeOpt.
ForwardSlewResult runForwardSlewPass(analysis::LocalConeEvaluator& eval,
                                     const analysis::TechDesignScale& scale,
                                     const CellCandidates& candidates,
                                     const ForwardSlewOptions& opts = {});

}  // namespace ecc_placeopt::opt
