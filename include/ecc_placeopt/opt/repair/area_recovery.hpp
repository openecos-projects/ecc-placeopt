// SPDX-License-Identifier: MIT
// AreaRecovery: three non-expanding / net-reducing recovery passes synchronized
// with IncrementalAbacus & LocalConeEvaluator:
//   1. OverdriveTrim : trim oversized gates where smaller cell improves 2-stage delay
//   2. AreaDownsize  : positive-slack downsizing + VT leakage recovery with DRV cushion
//   3. BufferPrune   : positive-slack redundant buffer removal with setup/hold/DRV guard
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_set>
#include <vector>

#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/physical_field_port.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"

namespace ecc_placeopt::opt {

struct AreaRecoveryOptions {
  bool run_overdrive_trim = true;
  bool run_positive_resize = true;
  bool run_delete_buffer = true;
  bool zero_displacement_only = false;
  bool enable_wns_relative_downsize = true;
  float slack_floor_s = 150e-12f;
  float protect_vt_below_slack_s = 0.0f;  // >0 => forbid VT downgrades on pins with slack < threshold
  float clk_period_s = 0.0f;  // <= 0 => query timing.primaryClockPeriod()
  float d_fo4_s = 0.0f;       // <= 0 => derived from clk_period / 25 (clamped to [20ps, 80ps])
  float hold_margin_s = 0.0f;
  float drv_cushion = 0.70f;
  double max_resize_hpwl_um = 80.0;
  double max_unbuffer_hpwl_um = 60.0;
  float wns_tolerance_s = 0.5e-12f;
  float tns_tolerance_s = 5e-12f;
  uint32_t max_edits = 256;
  uint32_t max_overdrive_candidates = 0;  // 0 => deterministic default max(2 * max_edits, 2048)
  uint32_t max_downsize_candidates = 0;   // 0 => deterministic default max(3 * max_edits, 2048)
  uint32_t max_buffer_candidates = 0;     // 0 => deterministic default max(max_edits, 1024)
  const analysis::PhysicalFieldPort* field_port = nullptr;
};

struct AreaRecoveryResult {
  uint32_t overdrive_resized = 0;
  uint32_t area_resized = 0;
  uint32_t deleted_buffers = 0;
  double area_before_um2 = 0.0;
  double area_after_um2 = 0.0;
  float wns_before_s = 0.0f;
  float wns_after_s = 0.0f;
  float hold_wns_before_s = 0.0f;
  float hold_wns_after_s = 0.0f;
  double elapsed_ms = 0.0;
};

namespace detail {

/// Continuous scale-invariant cold-corner VT reserve (`WCL_m40` / `-40C` HVT temperature
/// inversion protection): forbids downgrading VT (e.g. RVT/LVT -> HVT) on paths with less
/// than `min(5% * clk_period, 500 ps)` of hot-corner slack headroom, even on setup-clean
/// designs (`WNS >= 0`) where `failing_design == false`.
inline float computeAreaRecoveryColdVtReserveS(float eff_clk_period_s) {
  if (!std::isfinite(eff_clk_period_s) || eff_clk_period_s <= 0.0f) return 0.0f;
  return std::min(0.05f * eff_clk_period_s, 500.0e-12f);
}

/// Align AreaRecovery's slack floor to live unclamped `raw_setup_wns` (and non-ICG `reg2reg`
/// raw setup WNS!) so AreaRecovery never downsizes critical positive-slack frequency headroom
/// even when another path group (e.g. `reg2icg` or I/O) is negative.
inline float computeAreaRecoverySlackFloor(
    float opt_slack_floor_s, float period_floor_s, bool setup_clean, float raw_setup_wns_s,
    float d_fo4_s, float raw_reg2reg_wns_s = -std::numeric_limits<float>::infinity()) {
  float floor_s = std::max(opt_slack_floor_s, period_floor_s);
  const float margin =
      (std::isfinite(d_fo4_s) && d_fo4_s > 0.0f) ? (2.0f * d_fo4_s) : 60e-12f;
  if (setup_clean && std::isfinite(raw_setup_wns_s) && raw_setup_wns_s > 0.0f) {
    floor_s = std::max(floor_s, raw_setup_wns_s + margin);
  }
  if (std::isfinite(raw_reg2reg_wns_s) && raw_reg2reg_wns_s > 0.0f) {
    floor_s = std::max(floor_s, raw_reg2reg_wns_s + margin);
  }
  return floor_s;
}

/// Congestion/detour-aware output-cap safety check for AreaRecovery downsize candidates:
/// rejects candidates whose derated `cand_max_cap_f * drv_cushion` cannot safely cover the
/// congestion-detour-adjusted output load `eff_out_cap_f` before detailed routing.
inline bool areaRecoveryDownsizeCapSafe(double eff_out_cap_f, float cand_max_cap_f,
                                        float drv_cushion) {
  if (!(eff_out_cap_f > 0.0) || !std::isfinite(cand_max_cap_f) || cand_max_cap_f <= 0.0f) {
    return true;
  }
  const double eff_limit = static_cast<double>(cand_max_cap_f) *
                           std::clamp(static_cast<double>(drv_cushion), 0.1, 1.0);
  return eff_out_cap_f <= eff_limit;
}

/// Shared electrical-risk non-worsening invariant for AreaRecovery edits:
/// clean cones must stay within `drv_cushion`; already-marginal cones must NEVER worsen
/// beyond their baseline ratio (within FP rounding epsilon).
inline bool areaRecoveryDrvRiskNonWorsening(uint32_t base_drv, uint32_t after_drv,
                                            float base_slew_ratio, float after_slew_ratio,
                                            float base_cap_ratio, float after_cap_ratio,
                                            float drv_cushion) {
  if (after_drv > base_drv) return false;
  const float slew_lim = (base_drv == 0u && base_slew_ratio <= drv_cushion)
                             ? drv_cushion
                             : std::max(drv_cushion, base_slew_ratio + 1e-5f);
  const float cap_lim = (base_drv == 0u && base_cap_ratio <= drv_cushion)
                            ? drv_cushion
                            : std::max(drv_cushion, base_cap_ratio + 1e-5f);
  return after_slew_ratio <= slew_lim && after_cap_ratio <= cap_lim;
}

/// Compute unclamped hold floor preserved by AreaRecovery:
/// protects committed positive hold cushion up to `hold_margin_s` and never worsens
/// pre-existing negative hold.
inline float computeAreaRecoveryHoldFloor(float raw_hold_before_s, float hold_margin_s) {
  const float target_m = std::isfinite(hold_margin_s) ? std::max(0.0f, hold_margin_s) : 0.0f;
  if (!std::isfinite(raw_hold_before_s)) return 0.0f;
  return std::min(raw_hold_before_s, target_m);
}

}  // namespace detail

enum class AreaDonorKind : uint8_t {
  kSameVtDownsize = 0,
  kVtAndWidthDownsize = 1,
  kRedundantBufferRemove = 2,
};

struct AreaDonor {
  ieco::InstId inst = ieco::kInvalidId;
  AreaDonorKind kind = AreaDonorKind::kSameVtDownsize;
  ieco::MasterId replacement = ieco::kInvalidId;  // kInvalidId for kRedundantBufferRemove
  double released_area_um2 = 0.0;
  int64_t released_width_dbu = 0;
  int32_t row_y_dbu = 0;
  ieco::PointDbu loc{};
  float slack_s = 0.0f;
  double estimated_delay_inc_s = 0.0;
  double score = 0.0;
  bool on_touched_subrow = false;
};

struct AreaDonorQuery {
  ieco::BoxDbu search_box{};           // Spatial search window around receiver
  ieco::PointDbu focal_pt{};           // Receiver centroid / hot spot
  std::vector<int32_t> touched_row_ys; // Receiver/hot subrow Y coordinates
  double target_area_um2 = 0.0;        // Area needed so delta_A_receiver + sum(delta_A_donors) <= 0
  float drv_cushion = 0.72f;
  float hold_margin_s = 0.0f;
  bool check_hold = false;
  bool respect_dont_use = true;
  bool allow_buffer_removal = true;
  bool allow_wns_relative_donors = true;
  uint32_t max_donors = 32;
  const std::unordered_set<ieco::InstId>* excluded_insts = nullptr;
  const std::unordered_set<ieco::NetId>* protected_nets = nullptr;
};

/// On-demand structural area donor provider for atomic local donor-receiver area exchange.
/// Prioritizes same-subrow same-VT width reductions (including WNS-relative off-critical gates),
/// then safe VT/width downsizes, then structurally redundant non-inverting buffer removals
/// (with zero name-prefix exclusions and strict raw reg2reg + DRV + hold protection).
std::vector<AreaDonor> enumerateAreaDonors(
    const ieco::DesignView& design,
    const ieco::TimingView& timing,
    const CellCandidates& candidates,
    const AreaDonorQuery& query);

AreaRecoveryResult runAreaRecovery(analysis::LocalConeEvaluator& eval,
                                   const CellCandidates& candidates,
                                   const AreaRecoveryOptions& opts = {});

}  // namespace ecc_placeopt::opt
