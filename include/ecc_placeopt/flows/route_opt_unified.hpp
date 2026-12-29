// SPDX-License-Identifier: MIT
// Unified single-process Post-GR / RouteOpt flow + Full End-to-End Orchestrator:
//   Attach resident RoutingView (irt_inc) -> 3D GR & RC extraction
//   -> Post-GR Stage 3s strict zero-displacement same-footprint VT/sizing polish
//   -> Post-GR RepairDesign + ConeOpt + UsefulSkew + 2-pass RepairHold (updating
//      RoutingView dirty nets each pass!) -> AreaRecovery
//   -> fresh iRT from Post-GR DEF (optional resident handoff) -> telemetry.
#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/physical_field_port.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/flows/unified_flow_types.hpp"
#include "ieco/eco_session.hpp"

namespace ecc_placeopt::flows {

struct GrWaveGuardMetrics {
  double wns_ps = 0.0;
  double tns_ps = 0.0;
  double hold_wns_ps = 0.0;
  double gr_overflow = 0.0;
  uint32_t drv_slew = 0;
  uint32_t drv_cap = 0;
  double raw_hold_wns_ps = std::numeric_limits<double>::quiet_NaN();
};

struct GrWaveGuardConfig {
  double max_wns_drop_ps = 15.0;
  double max_wns_drop_with_tns_gain_ps = 25.0;
  double tns_gain_relax_threshold_ps = 500.0;
  double max_hold_wns_drop_ps = 40.0;
  double max_ovf_increase = 60.0;
  double max_ovf_ratio = 1.50;
  uint32_t max_new_drv = 8;
  // OPEN-01: Allow small transient GR slew spikes (cleaned by co2/PreDR) ONLY when WNS
  // improves substantially (>40 ps, e.g. os__cga co1 +89 ps), while keeping cap DRV strictly <= 8!
  uint32_t max_new_slew_with_wns_gain = 24;
  double wns_gain_slew_relax_ps = 40.0;
  // Many endpoints can share a slow input without changing the worst path.
  double tns_noise_ps = 100.0;
  double max_tns_drop_fraction = 0.015;
  // Unified Hold-vs-Setup Pareto acceptance for Phase-B tradeoff hold waves:
  // when hold WNS improves substantially (>5ps), allow bounded setup WNS/TNS tradeoff
  // strictly aligned with RepairHold's internal Zone-2/3 cost model.
  bool allow_hold_pareto = false;
  double max_hold_pareto_wns_drop_ps = 30.0;
  // Bounded Setup-vs-Hold Pareto acceptance for joint UsefulSkew+Hold waves:
  // when setup WNS improves substantially (>10ps) and hold stays shallow (>= -10ps),
  // allow up to min(max_setup_hold_pareto_drop_ps, 0.05 * wns_gain_ps) hold drift
  // rather than discarding a >100ps setup breakthrough over ~2ps legalization jitter.
  bool allow_setup_hold_pareto = false;
  double max_setup_hold_pareto_drop_ps = 5.0;
  // Bounded incidental DRV ripple allowance on substantial hold-closure waves before
  // Stage 7.7 final DRV cleanup runs (prevents discarding -70ps hold closure over 2..10 DRVs).
  uint32_t max_new_drv_with_hold_win = 0;
};

struct GrWaveGuardDecision {
  bool accept = true;
  bool wns_regressed = false;
  bool hold_regressed = false;
  bool ovf_exploded = false;
  bool drv_exploded = false;
  bool tns_regressed = false;
  bool invalid_metrics = false;
};

/// Evaluate whether a Post-GR optimization wave should be committed or rolled back.
GrWaveGuardDecision evaluateGrWaveGuard(const GrWaveGuardMetrics& before,
                                        const GrWaveGuardMetrics& after,
                                        const GrWaveGuardConfig& cfg = {});

/// Feasibility-first pre-hold GR wave guard: when Setup is already met (`setup_wns_s >= 0`)
/// and active negative Hold exists (`hold_wns_s < 0`), speculative positive-slack setup
/// waves must NOT degrade negative hold by the default 40 ps slack — clamp the allowed
/// hold WNS drop to 2.0 ps (pure STA/reroute noise floor).
inline double computePreHoldMaxHoldDropPs(double base_max_hold_drop_ps, float setup_wns_s,
                                          bool has_dual_corner, float hold_wns_s) {
  if (has_dual_corner && std::isfinite(setup_wns_s) && setup_wns_s >= 0.0f &&
      std::isfinite(hold_wns_s) && hold_wns_s < 0.0f) {
    return std::min(base_max_hold_drop_ps, 2.0);
  }
  return base_max_hold_drop_ps;
}

/// Effective utilization cap enforced by Post-GR guarded waves.
/// An explicit `util_cap_override > 0` (e.g. final DRV cleanup waves like `forward_slew_77`)
/// takes precedence over `opt_limit` so real DRV/overflow fixes on dense dies are not rolled back.
inline double computePostGrWaveUtilCap(double opt_limit, double util_before, bool is_hold_tag,
                                       double hold_wns_ps, double util_cap_override = -1.0) {
  if (util_cap_override > 0.0) return util_cap_override;
  if (is_hold_tag && hold_wns_ps < -1.0) {
    return std::min(0.992, std::max(opt_limit, util_before + 0.025));
  }
  return opt_limit;
}

/// Post-7.7 hold re-repair trigger: fires unconditionally whenever hold is still negative
/// (`cur_hold_wns_s < 0`) OR committed Stage-7.5 hold cushion has eroded by > 2 ps below
/// `min(post_75_raw_hold_s, hold_margin_s)` across Stage 7.6 / 7.7.
inline bool needsPost77HoldRecovery(float cur_hold_wns_s, float cur_raw_hold_s,
                                    float post_75_raw_hold_s, float hold_margin_s) {
  if (std::isfinite(cur_hold_wns_s) && cur_hold_wns_s < 0.0f) return true;
  if (hold_margin_s > 0.0f && std::isfinite(cur_raw_hold_s) &&
      std::isfinite(post_75_raw_hold_s)) {
    const float target_floor = std::min(post_75_raw_hold_s, hold_margin_s);
    if (cur_raw_hold_s < target_floor - 2.0e-12f) return true;
  }
  return false;
}

struct PostGrIcgSlewGuardMetrics {
  bool legal = true;
  double util_before = 0.0;
  double util_after = 0.0;
  double util_cap = 0.985;
  double ovf_before = 0.0;
  double ovf_after = 0.0;
  double setup_wns_before_ps = 0.0;
  double setup_wns_after_ps = 0.0;
  double raw_r2r_before_ps = std::numeric_limits<double>::infinity();
  double raw_r2r_after_ps = std::numeric_limits<double>::infinity();
  double hold_wns_before_ps = 0.0;
  double hold_wns_after_ps = 0.0;
  uint32_t drv_before = 0;
  uint32_t drv_after = 0;
};

struct PostGrIcgSlewGuardDecision {
  bool accept = true;
  bool illegal = false;
  bool util_exceeded = false;
  bool ovf_exploded = false;
  bool setup_regressed = false;
  bool r2r_regressed = false;
  bool hold_regressed = false;
  bool drv_exploded = false;
};

/// Route-verified acceptance guard for Stage 7.7d Post-GR `repairClockGateSlews()`:
/// requires legal placement, bounded utilization, bounded GR overflow growth, and non-regression
/// on setup WNS, guarded `reg2reg` WNS, hold WNS, and data DRVs.
PostGrIcgSlewGuardDecision evaluatePostGrIcgSlewGuard(const PostGrIcgSlewGuardMetrics& m);

/// Bounded recursive wave culprit bisection for transactional RepairDesign waves:
/// given a failed monolithic wave that edited `edited_nets`, partition into initial chunks
/// of size `min(max_initial_chunk, ceil(N / 4))` and recursively bisect failing chunks down
/// to `min_chunk` so clean DRV fixes commit while only offending culprit net(s) are skipped.
/// Returns `{committed_net_count, skipped_net_count}`.
template <typename TryCommitSubsetFn>
inline std::pair<uint32_t, uint32_t> bisectTransactionalNetWave(
    const std::vector<ieco::NetId>& edited_nets, TryCommitSubsetFn&& try_commit_subset,
    uint32_t max_trials = 24u, size_t max_initial_chunk = 32u, size_t min_chunk = 1u) {
  const size_t n = edited_nets.size();
  if (n <= 1u || max_trials == 0u) {
    return {0u, static_cast<uint32_t>(n)};
  }
  const size_t eff_min_chunk = std::max<size_t>(1u, min_chunk);
  // Scale initial chunk size with population so large waves (e.g. N > 2,000) cover the full
  // population in <= ~8 initial chunks while retaining budget to recursively isolate culprits.
  const size_t target_init_chunks = std::max<size_t>(1u, std::min<size_t>(8u, max_trials / 3u));
  const size_t pop_chunk = std::max<size_t>(1u, (n + target_init_chunks - 1u) / target_init_chunks);
  const size_t init_chunk =
      (n > max_initial_chunk * target_init_chunks)
          ? std::max(eff_min_chunk, pop_chunk)
          : std::max(eff_min_chunk,
                     std::min(max_initial_chunk, std::max<size_t>(1u, (n + 3u) / 4u)));
  uint32_t committed = 0u;
  uint32_t skipped = 0u;
  uint32_t trials = 0u;

  std::function<void(size_t, size_t)> bisect = [&](size_t lo, size_t hi) {
    if (lo >= hi) return;
    const size_t len = hi - lo;
    if (trials >= max_trials) {
      skipped += static_cast<uint32_t>(len);
      return;
    }
    ++trials;
    std::vector<ieco::NetId> subset(edited_nets.begin() + static_cast<std::ptrdiff_t>(lo),
                                    edited_nets.begin() + static_cast<std::ptrdiff_t>(hi));
    if (try_commit_subset(subset)) {
      committed += static_cast<uint32_t>(len);
      return;
    }
    if (len <= eff_min_chunk) {
      skipped += static_cast<uint32_t>(len);
      return;
    }
    const size_t mid = lo + len / 2u;
    bisect(lo, mid);
    bisect(mid, hi);
  };

  for (size_t start = 0; start < n; start += init_chunk) {
    const size_t end = std::min(n, start + init_chunk);
    bisect(start, end);
  }
  return {committed, skipped};
}

struct RouteOptUnifiedResult {
  bool ok = false;
  bool stopped_early = false;
  uint32_t zero_disp_swaps = 0;
  uint32_t post_gr_drv_buffers = 0;
  uint32_t post_gr_setup_commits = 0;
  uint32_t useful_skew_ffs = 0;
  uint32_t hold_buffers_inserted = 0;
  uint32_t area_recovery_edits = 0;
  bool handed_off_to_dr = false;
  double final_gr_overflow = 0.0;
  bool dr_summary_available = false;
  uint64_t dr_within_net_violations = 0;
  uint64_t dr_among_net_violations = 0;
  uint64_t dr_total_violations = 0;
  uint64_t dr_via_count = 0;
  uint64_t dr_patch_count = 0;
  double dr_wirelength_um = 0.0;
};

RouteOptUnifiedResult runRouteOptUnified(ieco::EcoSession& session,
                                         analysis::ParasiticEstimator& parasitics,
                                         analysis::TechDesignScale& scale,
                                         analysis::PhysicalFieldPort& field_port,
                                         const UnifiedFlowConfig& cfg,
                                         UnifiedFlowTelemetry& telemetry);

/// Single-process full unified flow orchestrating:
///   place_opt_unified -> ccopt_unified -> route_opt_unified
/// honoring `--resume-from`, `--stop-after`, stage checkpointing, GPU memory
/// release between stages, and final JSON telemetry export.
UnifiedFlowTelemetry runFullUnifiedFlow(ieco::EcoSession& session,
                                        const UnifiedFlowConfig& cfg = {});

}  // namespace ecc_placeopt::flows
