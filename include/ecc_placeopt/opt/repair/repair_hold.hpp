// SPDX-License-Identifier: MIT
// Native Multi-Tier & Hold3 v2 RepairHold engine:
//   - Same-width strong-drive multi-tier hold buffer selection (prevents weak
//     0.5x hold buffers from beating strong 1.4x buffers at identical footprint)
//   - Dedicated narrow strong-drive buffer selector (`selectNarrowStrongHoldBuffer`)
//   - 3-Zone priority closure:
//       1) Zone-1 zero-harm multi-load spatially clustered endpoint buffering
//       2) 1..3-hop Upstream Short-Branch Isolation through single-output merge gates
//          with sibling-cap protection (0.000 ps Setup damage to converging long paths)
//       3) Zone-2/3 scoring-guided narrow-buffer tradeoff layer with cumulative
//          Setup WNS firewall anchored to initial Setup WNS
//   - Liberty/SDC max-slew rollback guard + bounded Abacus displacement & quarantining
//   - Multi-pass outer loop refreshing RoutingView::updateDirtyNets() / Parasitics
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/legalizer/incremental_abacus.hpp"
#include "ieco/eco_session.hpp"

namespace ecc_placeopt::opt {

struct RepairHoldOptions {
  float hold_margin_s = 0.0f;    // target hold slack >= hold_margin_s (seconds)
  float setup_margin_s = 0.0f;   // do not regress late setup below setup_margin_s
  bool allow_setup_violations = false;
  bool enable_shared_upstream_cut = true;
  bool enable_upstream_isolation = true;
  bool enable_zone23_tradeoff = true;
  double max_buffer_percent = 0.20;  // max hold buffers as fraction of alive insts
  double max_utilization = 0.968;
  // Positive-margin cushion buffering (`hold >= 0`) must never push utilization
  // past this ceiling (prevents dense-die hold cushion bloat like axi_ad7606x).
  double positive_margin_max_utilization = 0.960;
  uint32_t max_passes = 3;
  uint32_t max_buffers_per_pass = 600;  // refresh 3D GR RC every <=600 buffers!
  uint32_t max_iters_per_pass = 200;
  uint32_t max_upstream_hops = 3;
  float max_disp_rows = 12.0f;       // reject hold moves exceeding this Abacus displacement
  float zone23_tns_stop_s = 0.25e-9f;
  float max_tradeoff_wns_drop_s = 25e-12f;
  bool shared_fanin_buffering = true;
  bool zero_area_first = true;       // exhaust 0-area/shrinking VT+downsize (comb+launch FF) first
  uint32_t max_zero_area_swaps = 1024;
  // Deterministic count-based guards for runZeroAreaHoldClosure() (0 = unlimited).
  uint32_t max_zero_area_full_evals = 3072;
  uint32_t max_zero_area_rejected_full_evals = 256;
  uint32_t max_zero_area_consecutive_rejected_full_evals = 32;
  uint32_t max_zero_area_chunk_rollbacks = 6;
  uint32_t max_zero_area_gr_chunk_rollbacks = 2;
  bool respect_dont_use = true;
  bool respect_dont_touch = true;
  // More delay per insertion can avoid long chains on short scan paths.
  bool include_wider_hold_buffers = false;
  // Optional search for a free site farther from the sink for a *new*
  // buffer. The displacement limit for existing neighbors is unchanged.
  uint32_t extra_site_radius_rows = 0;
};

struct ZeroAreaHoldResult {
  uint32_t swaps = 0;
  uint32_t ff_swaps = 0;
  uint32_t tradeoff_swaps = 0;
  uint32_t culprits_skipped = 0;
  uint32_t full_evals = 0;
  uint32_t rejected_full_evals = 0;
  uint32_t chunk_rollbacks = 0;
  uint32_t gr_chunk_rollbacks = 0;
  bool converged = false;
  bool aborted = false;
  float hold_wns_before_s = 0.0f;
  float hold_wns_after_s = 0.0f;
};

struct RepairHoldResult {
  uint32_t inserted_buffers = 0;
  uint32_t zero_area_swaps = 0;
  uint32_t zero_area_ff_swaps = 0;
  uint32_t tier_fallbacks = 0;
  uint32_t slew_rollbacks = 0;
  uint32_t setup_rollbacks = 0;
  uint32_t hold_reg_rollbacks = 0;
  uint32_t hold_no_gain_rollbacks = 0;
  uint32_t disp_rollbacks = 0;
  uint32_t shared_insertions = 0;
  uint32_t upstream_isolated = 0;
  uint32_t tradeoff_insertions = 0;
  float hold_wns_before_s = 0.0f;
  float hold_wns_after_s = 0.0f;
  float hold_tns_before_s = 0.0f;
  float hold_tns_after_s = 0.0f;
  float setup_wns_before_s = 0.0f;
  float setup_wns_after_s = 0.0f;
  ieco::MasterId narrow_strong_buf = ieco::kInvalidId;
  std::vector<ieco::MasterId> hold_tiers;
};

/// Select the strongest-drive, lowest loaded-delay non-delay buffer among the
/// narrowest physical cell widths (e.g. BUFX1P4 over weak BUFX0P5 at identical
/// site width). Used for Zone-2/3 tight-setup hold buffering and finest tier.
ieco::MasterId selectNarrowStrongHoldBuffer(const ieco::DesignView& design,
                                            const ieco::TimingView& timing,
                                            const analysis::TechDesignScale& scale,
                                            bool respect_dont_use = true);

/// Build multi-tier hold buffer candidates ordered from largest delay/area
/// hold buffer down to fast narrow strong-drive standard buffers (with >=15%
/// distinct delay steps and same-width strong-drive tie-breaking).
std::vector<ieco::MasterId> buildMultiTierHoldBuffers(const ieco::DesignView& design,
                                                      const ieco::TimingView& timing,
                                                      const analysis::TechDesignScale& scale,
                                                      bool respect_dont_use = true,
                                                      bool include_wider = false);

namespace detail {

inline float initialHoldCushionGuard(float initial_raw_setup_wns, float setup_margin_s) {
  return std::isfinite(initial_raw_setup_wns) && initial_raw_setup_wns > setup_margin_s
             ? std::min(15.0e-12f, initial_raw_setup_wns - setup_margin_s)
             : 0.0f;
}

inline bool isHoldSiblingSetupSafe(float ss, float d_sib, float cur_setup_wns,
                                   float setup_margin_s, float post_gr_setup_guard_s) {
  if (post_gr_setup_guard_s > 0.0f && ss > setup_margin_s + post_gr_setup_guard_s) {
    return ss - d_sib > 2.0e-12f + post_gr_setup_guard_s;
  }
  if (ss > 0.0f) return ss - d_sib > 2.0e-12f;
  return d_sib <= 1.5e-12f && ss - d_sib > cur_setup_wns + 10.0e-12f;
}

// A rollback retries the same logical pass. Only the learned setup guard persists
// after a commit, so the next pass starts with its full buffer and retry budgets.
struct HoldPassState {
  static constexpr uint32_t kMaxPostGrSetupRetries = 3u;

  uint32_t retry_buf_cap;
  uint32_t committed_passes = 0u;
  uint32_t post_gr_setup_retries = 0u;
  float post_gr_setup_guard_s = 0.0f;

  bool canAttempt(uint32_t attempt, uint32_t max_passes) const {
    const uint32_t max_total_attempts = max_passes + 6u;
    return committed_passes < max_passes && attempt < max_total_attempts;
  }

  bool canRetrySetup(uint32_t attempt, uint32_t max_passes) const {
    return post_gr_setup_retries < kMaxPostGrSetupRetries && canAttempt(attempt + 1u, max_passes);
  }

  HoldPassState afterSetupRollback(float setup_overshoot_s, uint32_t rolled_bufs,
                                   uint32_t max_buffers_per_pass) const {
    const float step_s =
        std::clamp(setup_overshoot_s * 1.5f + 10.0e-12f, 20.0e-12f, 80.0e-12f);
    const uint32_t floor_cap =
        max_buffers_per_pass > 0u ? std::min(64u, max_buffers_per_pass) : 64u;
    return {std::max(floor_cap, rolled_bufs / 2u), committed_passes, post_gr_setup_retries + 1u,
            post_gr_setup_guard_s + step_s};
  }

  HoldPassState afterCommit(uint32_t max_buffers_per_pass) const {
    return {max_buffers_per_pass, committed_passes + 1u, 0u, post_gr_setup_guard_s};
  }
};

struct EffectiveHoldBudget {
  bool emergency_dense = false;
  double eff_max_utilization = 0.968;
  uint32_t eff_max_bufs = 0;
};

inline EffectiveHoldBudget computeEffectiveHoldBudget(uint32_t alive_insts, double start_util,
                                                      float hold_wns_s, double opt_max_util,
                                                      uint32_t max_bufs) {
  EffectiveHoldBudget b;
  b.emergency_dense = (alive_insts >= 256u) && (opt_max_util >= 0.95) && (start_util >= 0.95) &&
                      (hold_wns_s < -1.0e-12f) && (start_util >= opt_max_util - 1e-4) &&
                      (start_util < 0.991);
  b.eff_max_utilization = b.emergency_dense ? std::min(0.992, start_util + 0.006) : opt_max_util;
  b.eff_max_bufs = b.emergency_dense ? std::min<uint32_t>(max_bufs, 64u) : max_bufs;
  return b;
}

/// Preserve any already-achieved positive hold cushion up to `requested_hold_margin_s`
/// without demanding more than `before_raw_hold_s` (and clamping to <= 0 when
/// `requested_hold_margin_s <= 0`).
inline float computeAchievedHoldFloor(float before_raw_hold_s, float requested_hold_margin_s) {
  if (!std::isfinite(before_raw_hold_s) || !std::isfinite(requested_hold_margin_s)) return 0.0f;
  return std::min(before_raw_hold_s, std::max(0.0f, requested_hold_margin_s));
}

/// Density-dependent portion of a positive hold target that warrants spending setup slack.
inline float computeMandatoryHoldSafetyFloor(float requested_hold_margin_s, double cur_util) {
  if (!std::isfinite(requested_hold_margin_s) || requested_hold_margin_s <= 0.0f ||
      !std::isfinite(cur_util)) {
    return 0.0f;
  }
  const float cap = cur_util >= 0.935 ? 15.0e-12f : (cur_util >= 0.90 ? 25.0e-12f : 45.0e-12f);
  return std::min(requested_hold_margin_s, cap);
}

inline float holdSafetyFloorSetupAllowance(float raw_setup_wns_s, float setup_margin_s,
                                           bool below_safety_floor) {
  if (!below_safety_floor || !std::isfinite(raw_setup_wns_s) || raw_setup_wns_s <= 0.0f ||
      !std::isfinite(setup_margin_s)) {
    return 0.0f;
  }
  const float base_margin = std::max(0.0f, setup_margin_s);
  const float floor_s = std::max(base_margin, 0.5f * raw_setup_wns_s);
  const float avail = std::max(0.0f, raw_setup_wns_s - floor_s);
  return std::min({avail, 0.10f * raw_setup_wns_s, 30.0e-12f});
}

/// Compute effective hold target for the current iteration:
//   - While active (non-quarantined) negative-hold endpoints (< -1ps) remain, focus strictly on
//     closing negative hold (target = 0.0s) before spending sites on positive-margin cushion.
//   - Once all active negative-hold endpoints are closed (or quarantined), step up to the
//     density-capped positive margin target so 1 quarantined pin NEVER starves OCV/SPEF cushion
//     across the rest of the chip!
inline float computeEffectiveHoldTarget(bool has_active_neg_hold, bool emergency_dense,
                                        double cur_util, float hold_margin_s) {
  if (emergency_dense || has_active_neg_hold) return 0.0f;
  float t = std::max(0.0f, hold_margin_s);
  if (cur_util >= 0.935 && t > 15e-12f) {
    t = 15e-12f;
  } else if (cur_util >= 0.90 && t > 25e-12f) {
    t = 25e-12f;
  }
  return t;
}

struct HoldBatchTnsGuards {
  float safe_batch_tol_s = 12e-12f;
  float safe_cum_budget_s = 350e-12f;
  float tradeoff_cum_budget_s = 1200e-12f;
};

// Keep internal RepairHold batch/cumulative setup-TNS spend strictly inside route_opt_unified's
// outer GrWaveGuard tolerances (hold_gcfg: max(600ps, 5% |TNS|), hold_pareto: max(2000ps, 40%))
// so multi-hundred-buffer waves isolate offending pins instead of triggering 100% outer rollback!
inline HoldBatchTnsGuards computeHoldBatchTnsGuards(float initial_setup_tns_s) {
  const float abs_tns = std::isfinite(initial_setup_tns_s) ? std::abs(initial_setup_tns_s) : 0.0f;
  HoldBatchTnsGuards g;
  g.safe_batch_tol_s = std::max(12e-12f, 0.004f * abs_tns);
  g.safe_cum_budget_s = std::max(350e-12f, 0.035f * abs_tns);
  g.tradeoff_cum_budget_s = std::max(1200e-12f, 0.28f * abs_tns);
  return g;
}

/// Minimum positive setup slack floor preserved during hold cushion & zero-area VT swaps:
/// when a design has excess positive setup headroom above `setup_margin_s`, allow spending
/// surplus positive headroom down to `min(raw_setup_wns_s, max(setup_margin_s, 15ps))` so
/// hold closure can meet requested `--hold-margin` without violating setup timing or
/// eroding tight chips below `setup_margin_s`.
inline float holdCushionProtectedSetupFloor(float setup_margin_s, float raw_setup_wns_s,
                                            float min_positive_reserve_s = 15.0e-12f) {
  const float base = std::max(setup_margin_s, 0.0f);
  if (!std::isfinite(raw_setup_wns_s) || raw_setup_wns_s <= 0.0f) return base;
  const float reserve = std::max(base, std::max(0.0f, min_positive_reserve_s));
  return std::min(raw_setup_wns_s, reserve);
}

/// Compute positive-reserve raw-setup protection floor for hold closure:
/// In cushion-only mode (`is_cushion_only == true`, i.e. endpoint hold >= 0) on a setup-met
/// chip or positive `reg2reg` group (`raw_setup_wns_s > 0`), preserves a positive setup reserve
/// (`min(raw_setup_wns_s, 15ps) + extra_margin_s`) while allowing excess positive setup slack
/// above `setup_margin_s` to be spent to meet `--hold-margin`. An explicit nonnegative
/// allowance instead limits the drop from raw WNS. Negative hold keeps the base floor.
float holdCushionRawSetupFloor(float base_floor_s, float raw_setup_wns_s,
                               bool is_cushion_only, float extra_margin_s = 2.0e-12f,
                               float setup_allowance_s = -1.0f);

/// Per-pin raw-setup protection floor for hold cushion buffering:
/// Preserves positive setup reserve on BOTH global (`initial_raw_setup_wns_s`) AND `reg2reg`
/// (`initial_raw_r2r_wns_s`) path groups while allowing surplus positive headroom above
/// `max(setup_margin_s, 15ps)` to be spent toward `--hold-margin`.
inline float holdCushionPinSetupFloor(float base_floor_s, float pin_setup_s,
                                      float initial_raw_setup_wns_s,
                                      float initial_raw_r2r_wns_s,
                                      bool is_cushion_only,
                                      float extra_margin_s = 2.0e-12f,
                                      float setup_allowance_s = -1.0f,
                                      float r2r_setup_allowance_s = -1.0f) {
  if (!is_cushion_only) return base_floor_s;
  float floor_s = holdCushionRawSetupFloor(base_floor_s, initial_raw_setup_wns_s, true,
                                           extra_margin_s, setup_allowance_s);
  if (std::isfinite(initial_raw_r2r_wns_s) && initial_raw_r2r_wns_s > 0.0f &&
      (!std::isfinite(pin_setup_s) || pin_setup_s >= initial_raw_r2r_wns_s - 1.0e-12f)) {
    const float r2r_allow =
        r2r_setup_allowance_s >= 0.0f ? r2r_setup_allowance_s : setup_allowance_s;
    const float r2r_floor = holdCushionRawSetupFloor(
        base_floor_s, initial_raw_r2r_wns_s, true, extra_margin_s, r2r_allow);
    floor_s = std::max(floor_s, r2r_floor);
  }
  return floor_s;
}

/// Compute the unclamped worst late slack across all constrained non-ICG sequential (`reg2reg`)
/// endpoints. Prefers authoritative O(1) path-group metrics (`timing.groupMetrics().reg2reg`)
/// so `in2reg` paths never pollute `reg2reg`, falling back to endpoint scan only on backends
/// without path-group classification.
inline float computeRawReg2RegSetupWns(const ieco::DesignView& design,
                                       const ieco::TimingView& timing) {
  const auto gm = timing.groupMetrics();
  if (gm.valid) {
    return std::isfinite(gm.reg2reg.raw_setup_wns)
               ? gm.reg2reg.raw_setup_wns
               : std::numeric_limits<float>::infinity();
  }
  float worst_r2r = std::numeric_limits<float>::infinity();
  for (ieco::PinId ep : timing.allEndpointPins()) {
    if (!design.isPinAlive(ep) || design.pinIsIoPort(ep)) continue;
    const ieco::InstId inst = design.pinInst(ep);
    if (inst == ieco::kInvalidId || !design.isInstAlive(inst)) continue;
    if (!design.isInstSequential(inst)) continue;
    if (timing.isMasterClockGating(design.instMaster(inst))) continue;
    const float slk = timing.endpointWorstSlack(ep, ieco::CornerMode::kLate);
    if (std::isfinite(slk)) worst_r2r = std::min(worst_r2r, slk);
  }
  return worst_r2r;
}

// Mandatory swaps share a cumulative setup floor. Optional swaps must also
// preserve both live WNS values, including any improvement since the last swap.
struct HoldCushionSetupFloor {
  float global;
  float r2r;

  HoldCushionSetupFloor withLiveBaseline(float live_global, float live_r2r) const {
    auto stricter = [](float floor, float live) {
      if (!std::isfinite(live)) return floor;
      return std::isfinite(floor) ? std::max(floor, live) : live;
    };
    return {stricter(global, live_global), stricter(r2r, live_r2r)};
  }

  bool preserved(float after_global, float after_r2r, float global_noise = 1.0e-12f) const {
    return (!std::isfinite(global) ||
            (std::isfinite(after_global) && after_global >= global - global_noise)) &&
           (!std::isfinite(r2r) ||
            (std::isfinite(after_r2r) && after_r2r >= r2r - 1.5e-12f));
  }
};

/// Effective raw setup WNS for cushion-only hold/VT and AreaRecovery Fmax protection:
/// takes `max(global_raw_setup_wns, raw_reg2reg_setup_wns)` when finite so positive `reg2reg`
/// frequency headroom is NEVER cannibalized just because a `reg2icg` or I/O path is negative.
inline float effectiveRawSetupProtectionWns(float global_raw_setup_wns_s,
                                            float raw_reg2reg_setup_wns_s) {
  const bool has_g = std::isfinite(global_raw_setup_wns_s);
  const bool has_r = std::isfinite(raw_reg2reg_setup_wns_s);
  if (has_g && has_r) return std::max(global_raw_setup_wns_s, raw_reg2reg_setup_wns_s);
  if (has_r) return raw_reg2reg_setup_wns_s;
  return has_g ? global_raw_setup_wns_s : 0.0f;
}

/// True when non-ICG `reg2reg` setup WNS requires explicit protection independent of global WNS
/// (either positive `reg2reg` Fmax headroom, or negative `reg2reg` masked by a worse `reg2icg`/I/O
/// global WNS).
inline bool hasReg2RegSetupGuard(float raw_r2r_wns_s, float global_wns_s) {
  if (!std::isfinite(raw_r2r_wns_s)) return false;
  return (raw_r2r_wns_s > 0.0f) ||
         (std::isfinite(global_wns_s) && raw_r2r_wns_s > global_wns_s + 2.0e-12f);
}

/// Per-pin setup-slack protection floor for zero-area hold VT/downsize swaps (`za` & zero-disp
/// VT polish) so `reg2icg`/I/O-masked global WNS NEVER allows an FF or combinational VT downgrade
/// to turn a positive-slack `reg2reg` pin below `max(setup_margin_s, 15ps)` (or erode masked
/// negative `reg2reg` WNS), while allowing surplus positive setup slack to close hold margin.
inline float zaReg2RegLocalSetupFloor(float orig_pin_slack_s, float raw_r2r_wns_s,
                                      float global_wns_s, float tol_s = 1.5e-12f,
                                      float setup_margin_s = 0.0f) {
  if (!std::isfinite(orig_pin_slack_s) || !std::isfinite(raw_r2r_wns_s)) {
    return -std::numeric_limits<float>::infinity();
  }
  const float eff_tol = std::max(tol_s, 1.0e-12f);
  if (raw_r2r_wns_s > 0.0f) {
    if (orig_pin_slack_s >= 0.0f) {
      const float protected_r2r =
          holdCushionProtectedSetupFloor(setup_margin_s, raw_r2r_wns_s);
      const float target = std::min(orig_pin_slack_s, protected_r2r);
      return std::max(0.0f, target - eff_tol);
    }
    return -std::numeric_limits<float>::infinity();
  }
  if (std::isfinite(global_wns_s) && (raw_r2r_wns_s > global_wns_s + 2.0e-12f)) {
    if (orig_pin_slack_s >= 0.0f) {
      return 0.0f;
    }
    if (orig_pin_slack_s >= raw_r2r_wns_s - eff_tol) {
      return raw_r2r_wns_s - eff_tol;
    }
  }
  return -std::numeric_limits<float>::infinity();
}

/// Physical hold-buffering `reg2reg` floor check for batch & pass firewalls:
/// prevents `reg2icg`/I/O-masked global WNS from letting physical hold buffers cannibalize
/// non-ICG `reg2reg` setup WNS below `max(setup_margin_s, 15ps)` in cushion mode (or below
/// `setup_margin_s` / masked negative `reg2reg` WNS during negative-hold closure), while
/// permitting surplus positive setup headroom to be spent toward `--hold-margin`.
inline bool physHoldReg2RegViolated(float initial_raw_r2r_wns_s, float initial_global_wns_s,
                                    float cur_raw_r2r_wns_s, float setup_margin_s,
                                    bool is_tradeoff, bool is_cushion_only,
                                    float allowed_tradeoff_drop_s, float tol_s = 1.5e-12f,
                                    float setup_allowance_s = -1.0f) {
  const float eff_tol = std::max(tol_s, 1.0e-12f);
  // Explicit cushion budgets also protect an already-negative, unmasked group.
  if (is_cushion_only && setup_allowance_s >= 0.0f && std::isfinite(initial_raw_r2r_wns_s)) {
    const float cushion_floor = initial_raw_r2r_wns_s > 0.0f
                                    ? std::max(0.0f, initial_raw_r2r_wns_s - setup_allowance_s)
                                    : initial_raw_r2r_wns_s;
    return !std::isfinite(cur_raw_r2r_wns_s) || cur_raw_r2r_wns_s < cushion_floor - eff_tol;
  }
  if (!hasReg2RegSetupGuard(initial_raw_r2r_wns_s, initial_global_wns_s)) return false;
  if (!std::isfinite(cur_raw_r2r_wns_s)) return true;
  if (initial_raw_r2r_wns_s > 0.0f) {
    if (is_cushion_only) {
      const float cushion_floor =
          holdCushionProtectedSetupFloor(setup_margin_s, initial_raw_r2r_wns_s) - eff_tol;
      return cur_raw_r2r_wns_s < cushion_floor;
    }
    const float pos_floor = std::max(0.0f, std::min(initial_raw_r2r_wns_s, setup_margin_s)) - eff_tol;
    return cur_raw_r2r_wns_s < pos_floor;
  }
  const float drop = is_tradeoff ? std::max(allowed_tradeoff_drop_s, eff_tol) : eff_tol;
  const float masked_floor = std::min(initial_raw_r2r_wns_s, setup_margin_s) - drop;
  return cur_raw_r2r_wns_s < masked_floor;
}

/// Tolerance for pass-level post-GR refresh `reg2reg` setup guard:
/// stays strict (`base_tol_s`, >= 1.5 ps) on tight/negative setup chips to protect Fmax, while
/// scaling modestly up to 15 ps on chips with wide positive setup headroom (e.g. +6.8 ns) so
/// ~2 ps 3D GR wire-detour noise never rolls back an entire `--hold-margin` cushion pass.
inline float computePostGrPassR2rTol(float initial_raw_r2r_wns_s, float base_tol_s = 1.5e-12f) {
  const float base = std::max(base_tol_s, 1.5e-12f);
  if (!std::isfinite(initial_raw_r2r_wns_s) || initial_raw_r2r_wns_s <= 0.0f) {
    return base;
  }
  return std::max(base, std::min(15.0e-12f, 0.02f * initial_raw_r2r_wns_s));
}

/// Authoritative physical sign classification for hold slack (astra_report_8 §7.5):
/// S_h < 0 => kViolating, S_h >= 0 => kMet, non-finite => kUnresolved / kUnconstrained.
/// Shared across zero-area repair, buffer insertion, tradeoff, admission, rollback & reporting.
enum class HoldState : uint8_t {
  kViolating = 0,
  kMet,
  kUnresolved,
  kUnconstrained,
};

inline HoldState classifyHoldSlack(float hold_slack_s, bool is_constrained = true) {
  if (!is_constrained) return HoldState::kUnconstrained;
  if (!std::isfinite(hold_slack_s)) return HoldState::kUnresolved;
  return (hold_slack_s < 0.0f) ? HoldState::kViolating : HoldState::kMet;
}

inline bool isHoldViolating(float hold_slack_s) {
  return classifyHoldSlack(hold_slack_s) == HoldState::kViolating;
}

/// Retry inline swaps only when the standalone wave committed and left
/// active violations with unexplored candidates.
inline bool zeroAreaHoldExhausted(bool committed, const ZeroAreaHoldResult& wave,
                                  float post_hold_wns) {
  return !committed || wave.converged || wave.aborted || !isHoldViolating(post_hold_wns);
}

enum class SwapTier { kViolation, kMandatory, kOptional };

inline SwapTier holdSwapTier(float endpoint_hold, float global_hold, float safety_floor) {
  if (isHoldViolating(endpoint_hold)) return SwapTier::kViolation;
  return endpoint_hold < safety_floor && global_hold < safety_floor
             ? SwapTier::kMandatory : SwapTier::kOptional;
}

struct HoldReplayBaseline {
  float endpoint_hold;
  float global_hold;
  float setup;
  float r2r;
};

inline bool holdReplayEditAccepted(const HoldReplayBaseline& live,
                                   float after_endpoint_hold, float after_global_hold,
                                   float tol_s = 1e-12f) {
  if (!std::isfinite(live.global_hold) || !std::isfinite(after_global_hold)) return false;
  if (after_global_hold < live.global_hold - tol_s) return false;
  const bool endpoint_gain =
      std::isfinite(live.endpoint_hold) && std::isfinite(after_endpoint_hold) &&
      after_endpoint_hold > live.endpoint_hold + tol_s;
  const bool global_gain = after_global_hold > live.global_hold + tol_s;
  return endpoint_gain || global_gain;
}

/// Each attempt must finish its commit or rollback before reading the next baseline.
template <typename Edit, typename Measure, typename TryEdit>
uint32_t replayHoldEdits(const std::vector<Edit>& edits, SwapTier original_tier,
                         float target, float safety_floor, HoldCushionSetupFloor mandatory,
                         HoldCushionSetupFloor optional, Measure measure, TryEdit try_edit) {
  uint32_t committed = 0;
  for (const auto& edit : edits) {
    const auto live = measure(edit);
    if (!std::isfinite(live.endpoint_hold) || live.endpoint_hold >= target) continue;
    const auto tier = holdSwapTier(live.endpoint_hold, live.global_hold, safety_floor);
    if (original_tier == SwapTier::kOptional && tier != SwapTier::kOptional) continue;
    const auto floor = tier == SwapTier::kOptional
                           ? optional.withLiveBaseline(live.setup, live.r2r) : mandatory;
    if (try_edit(edit, live, tier, floor)) ++committed;
  }
  return committed;
}

struct HoldBisectReplayBudget {
  uint32_t max_failed_attempts = 8u;
  uint32_t max_failed_gr_attempts = 4u;
  uint32_t failed_attempts = 0u;
  uint32_t failed_gr_attempts = 0u;
  uint32_t attempts = 0u;

  bool exhausted() const {
    return (max_failed_attempts > 0u && failed_attempts >= max_failed_attempts) ||
           (max_failed_gr_attempts > 0u && failed_gr_attempts >= max_failed_gr_attempts);
  }
};

enum class HoldBisectAttemptResult : uint8_t {
  kCommitted = 0,
  kFailedSta,
  kFailedGr,
};

/// Deterministic binary-bisect chunk replay over `[lo, hi)`.
/// When `skip_full_range` is true and `hi - lo > 1`, immediately splits `[lo, hi)` instead of
/// retrying the exact range that just rolled back at chunk flush.
template <typename TryRange>
uint32_t bisectReplayHoldRange(size_t lo, size_t hi, bool skip_full_range,
                               HoldBisectReplayBudget& budget, TryRange& try_range) {
  if (lo >= hi || budget.exhausted()) return 0u;
  if (!skip_full_range || (hi - lo) == 1u) {
    ++budget.attempts;
    uint32_t committed = 0u;
    const HoldBisectAttemptResult r = try_range(lo, hi, committed);
    if (r == HoldBisectAttemptResult::kCommitted) return committed;
    ++budget.failed_attempts;
    if (r == HoldBisectAttemptResult::kFailedGr) ++budget.failed_gr_attempts;
    if ((hi - lo) == 1u || budget.exhausted()) return 0u;
  }
  const size_t mid = lo + (hi - lo) / 2u;
  uint32_t total = bisectReplayHoldRange(lo, mid, /*skip_full_range=*/false, budget, try_range);
  if (!budget.exhausted()) {
    total += bisectReplayHoldRange(mid, hi, /*skip_full_range=*/false, budget, try_range);
  }
  return total;
}

/// Strict upstream-edge violation filter shared between upstream cut discovery and execution.
/// Never admit pins with `pin_hold_s >= eff_hold_target_s` (e.g. a +1.9 ps already-met control
/// input), because execution skips plans with `load_hold_before >= eff_hold_target_s` and a
/// looser discovery threshold allows a met upstream net to shadow violating endpoints forever.
inline bool isHoldUpstreamEdgeViolating(float pin_hold_s, float eff_hold_target_s) {
  return std::isfinite(pin_hold_s) && (pin_hold_s < eff_hold_target_s);
}

/// Physical sign boundary (0.0s): any finite slack < 0.0s is HoldState::kViolating.
inline constexpr float kActiveNegHoldEpsS = 0.0f;

/// Positive hold repairs require a free site with no local overflow. Below
/// the mandatory safety floor, allow a wider search and more neighbor movement.
inline bool holdCushionLocalSiteAllowed(bool is_neg_hold_plan, bool has_abacus_site,
                                        double local_density, float local_gr_ovf,
                                        int64_t buf_disp_dbu, int64_t max_neighbor_disp_dbu,
                                        int64_t row_h_dbu, double max_free_local_dens = 0.92,
                                        bool is_mandatory_safety_plan = false) {
  if (is_neg_hold_plan) return true;
  if (!has_abacus_site) return false;
  const int64_t rh = std::max<int64_t>(1, row_h_dbu);
  if (is_mandatory_safety_plan) {
    return local_density <= max_free_local_dens && local_gr_ovf <= 0.0f &&
           buf_disp_dbu <= 16 * rh && max_neighbor_disp_dbu <= 4 * rh;
  }
  if (local_density > max_free_local_dens) return false;
  if (std::isfinite(local_gr_ovf) && local_gr_ovf > 0.0f) return false;
  if (buf_disp_dbu > 4 * rh) return false;
  if (max_neighbor_disp_dbu > 2 * rh) return false;
  return true;
}

/// Effective maximum placement displacement (in DBU) from `desired_loc` for a newly inserted
/// hold buffer. Endpoints on fixed/macro/IO-pad instances may have recessed pins separated from
/// the nearest legal standard-cell row by a wide macro halo (> 4..16 rows) in BOTH negative-hold
/// and positive-margin cushion regimes; honor fixed-load halo clearance BEFORE applying the
/// 4-row standard-cell cushion clamp (for cushion on fixed loads, allow `halo_anchor_dist + 4*rh`
/// capped at `96*rh`).
inline int64_t computeEffectiveHoldBufDispDbu(bool is_neg_hold_plan, bool has_fixed_load,
                                              double cur_util, int64_t max_buf_disp_dbu,
                                              int64_t row_h_dbu,
                                              int64_t halo_anchor_dist_dbu = 0,
                                              bool is_mandatory_safety_plan = false) {
  const int64_t rh = std::max<int64_t>(1, row_h_dbu);
  if (has_fixed_load) {
    const int64_t fixed_cap = std::max<int64_t>(max_buf_disp_dbu, static_cast<int64_t>(96) * rh);
    if (is_neg_hold_plan) {
      return fixed_cap;
    }
    if (halo_anchor_dist_dbu > 0) {
      return std::min<int64_t>(fixed_cap, halo_anchor_dist_dbu + static_cast<int64_t>(4) * rh);
    }
    return std::min<int64_t>(fixed_cap,
                             std::max<int64_t>(max_buf_disp_dbu, static_cast<int64_t>(48) * rh));
  }
  if (!is_neg_hold_plan) {
    // Match the outer mandatory search tier regardless of the optional cushion budget.
    if (is_mandatory_safety_plan) return 16 * rh;
    return std::min<int64_t>(max_buf_disp_dbu, static_cast<int64_t>(4) * rh);
  }
  if (cur_util >= 0.90) {
    return std::max<int64_t>(max_buf_disp_dbu, static_cast<int64_t>(44) * rh);
  }
  return max_buf_disp_dbu;
}

/// Active non-quarantined hold-cushion progress aggregate used by plateau detection so a single
/// quarantined endpoint or wide tied-slack bus never aborts productive multi-pass cushion closure.
struct HoldCushionProgress {
  double cushion_tns_s = 0.0;
  uint32_t deficient_eps = 0u;
};

inline bool isHoldCushionPlateau(uint32_t pass_idx, float pass_pre_hold_wns_s,
                                 uint32_t pass_bufs,
                                 const HoldCushionProgress& pre_progress,
                                 const HoldCushionProgress& post_progress) {
  if (pass_idx < 1u || pass_pre_hold_wns_s < -1e-12f || pass_bufs < 350u) return false;
  if (post_progress.deficient_eps == 0u || post_progress.cushion_tns_s <= 1e-15) return false;
  if (pre_progress.cushion_tns_s <= 1e-15) return false;
  const double tns_gain = pre_progress.cushion_tns_s - post_progress.cushion_tns_s;
  const bool tns_stalled = (tns_gain < 0.01 * pre_progress.cushion_tns_s);
  const bool count_stalled =
      (post_progress.deficient_eps >= pre_progress.deficient_eps) ||
      (static_cast<double>(pre_progress.deficient_eps - post_progress.deficient_eps) <
       0.01 * static_cast<double>(pre_progress.deficient_eps));
  return tns_stalled && count_stalled;
}

/// Physics-based cross-corner clock-skew uncertainty margin boost (seconds):
/// Under a single early RC extraction corner, asymmetric positive clock skew
/// (`cap_clk - launch_clk > 0`) stretches under higher interconnect C/RC corners while short
/// abutting data paths stay RC-invariant. Returns a bounded per-endpoint boost proportional to
/// asymmetric positive clock skew and late-vs-early skew spread (corner- and PDK-agnostic).
inline float computeClockSkewHoldBoostS(float launch_clk_early_s, float cap_clk_early_s,
                                        float launch_clk_late_s, float cap_clk_late_s,
                                        float max_boost_s = 35.0e-12f) {
  if (!std::isfinite(launch_clk_early_s) || !std::isfinite(cap_clk_early_s)) return 0.0f;
  const float pos_skew_early = std::max(0.0f, cap_clk_early_s - launch_clk_early_s);
  float extra_late_skew = 0.0f;
  if (std::isfinite(launch_clk_late_s) && std::isfinite(cap_clk_late_s)) {
    const float pos_skew_late = std::max(0.0f, cap_clk_late_s - launch_clk_late_s);
    extra_late_skew = std::max(0.0f, pos_skew_late - 1.5f * pos_skew_early);
  }
  constexpr float kRcCornerSpreadFactor = 0.25f;
  const float boost = kRcCornerSpreadFactor * pos_skew_early + 0.35f * extra_late_skew;
  if (!(boost > 0.0f) || !std::isfinite(boost)) return 0.0f;
  return std::min(boost, std::max(0.0f, max_boost_s));
}

/// Binary-search chunk bisection for zero-area hold closure: given `count` edits [0, count)
/// whose combined batch failed a global timing/DRV guard, recursively split failing sub-ranges
/// down to individual culprits, committing every valid sub-range via `try_commit_range(lo, hi)`
/// and skipping ONLY offending culprit(s) (bounded by `max_evals` guard checks per chunk).
/// Returns {committed_edits, skipped_culprits}.
template <typename TryCommitRangeFn>
inline std::pair<uint32_t, uint32_t> bisectValidChunkEdits(size_t count,
                                                           TryCommitRangeFn&& try_commit_range,
                                                           uint32_t max_evals = 28u) {
  uint32_t committed = 0u;
  uint32_t culprits = 0u;
  uint32_t evals = 0u;
  std::function<void(size_t, size_t, bool)> bisect =
      [&](size_t lo, size_t hi, bool already_failed) {
        if (lo >= hi || evals >= max_evals) return;
        const size_t len = hi - lo;
        if (!already_failed) {
          ++evals;
          if (try_commit_range(lo, hi)) {
            committed += static_cast<uint32_t>(len);
            return;
          }
        }
        if (len == 1u) {
          ++culprits;
          return;
        }
        const size_t mid = lo + len / 2u;
        bisect(lo, mid, /*already_failed=*/false);
        bisect(mid, hi, /*already_failed=*/false);
      };
  bisect(0u, count, /*already_failed=*/true);
  return {committed, culprits};
}

}  // namespace detail

/// Exhaust strictly non-widening slower-VT (LVT->RVT->HVT) and area-shrinking drive downsizes
/// across both combinational gates and sequential launch FFs on hold-violating paths with zero
/// buffer insertion and zero overlap risk.
ZeroAreaHoldResult runZeroAreaHoldClosure(ieco::EcoSession& session,
                                          analysis::ParasiticEstimator& parasitics,
                                          const analysis::TechDesignScale& scale,
                                          legalizer::IncrementalAbacus* abacus = nullptr,
                                          const RepairHoldOptions& opts = {});

RepairHoldResult runRepairHold(ieco::EcoSession& session,
                               analysis::ParasiticEstimator& parasitics,
                               const analysis::TechDesignScale& scale,
                               legalizer::IncrementalAbacus* abacus = nullptr,
                               const RepairHoldOptions& opts = {});

}  // namespace ecc_placeopt::opt
