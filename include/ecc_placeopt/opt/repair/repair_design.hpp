// SPDX-License-Identifier: MIT
// Native RepairDesign (DRV repair: max_slew, max_cap, max_fanout, long-wire
// buffering) replacing OpenROAD rsz::RepairDesign:
//   - Supports pre_placement / post_placement / post_gr modes
//   - Calibrates repeater selection from TechDesignScale & Liberty NLDM
//   - Macro-crossing guard (OpenROAD 90cbef34f9 port): prevents inserting
//     buffers inside macros/blockages or across unbuffered macro voids
//   - Legalizes via IncrementalAbacus and reconnects VDD/VSS supplies
#pragma once

#include <cmath>
#include <cstdint>
#include <unordered_set>
#include <vector>

#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/legalizer/incremental_abacus.hpp"
#include "ieco/eco_session.hpp"

namespace ecc_placeopt::opt {

struct RepairDesignOptions {
  bool pre_placement = false;
  float slew_margin = 0.0f;  // fraction [0..0.5), e.g. 0.15 => tighten limit by 15%
  float cap_margin = 0.0f;   // fraction [0..0.5)
  float max_fanout_override = 0.0f;  // > 0 further limits SDC/Liberty max_fanout
  double max_wire_length_m = 0.0;    // > 0 breaks wires exceeding this length (meters)
  double max_utilization = 0.95;
  bool respect_dont_use = true;
  bool respect_dont_touch = true;
  bool enable_macro_crossing_guard = true;
  bool enable_driver_after_buffer = true;
  bool use_gr_routes = true;
  bool allow_buffering = true;
  bool check_hold = false;
  float hold_floor_s = 0.0f;  // Skip speculative (!allow_buffering) upsizes when driver early slack < hold_floor_s
  uint32_t max_passes = 3;
  uint32_t max_buffers = 0;  // 0 => auto (25% of alive instances)
  // Wire-fraction structural risk buffering: proactively buffer wire-dominated GR-clean
  // nets (`wire_cap / total_cap >= min_wire_fraction`) whose GR cap exceeds
  // `raw_max_cap * computeWireFractionCapTargetScale(pin_cap, wire_cap, wire_risk_k)`.
  bool enable_wire_fraction_risk = false;
  float wire_risk_k = 1.45f;
  float min_wire_fraction = 0.50f;
  // Optional transactional wave filtering / reporting for culprit bisection.
  const std::unordered_set<ieco::NetId>* allowed_nets = nullptr;
  uint32_t max_nets_to_edit = 0;  // 0 => unlimited
  std::vector<ieco::NetId>* edited_nets_out = nullptr;
  // Additional load slew trigger for wire-fraction risk mode only. Values outside (0, 1) disable it.
  float wire_slew_risk_ratio = 0.72f;
};

struct RepairDesignResult {
  uint32_t resized_drivers = 0;
  uint32_t inserted_buffers = 0;
  uint32_t macro_guard_relocations = 0;
  uint32_t macro_guard_skips = 0;
  uint32_t congestion_relocations = 0;
  uint32_t detour_corridor_nets = 0;
  uint32_t slew_vios_before = 0;
  uint32_t slew_vios_after = 0;
  uint32_t cap_vios_before = 0;
  uint32_t cap_vios_after = 0;
  uint32_t fanout_vios_before = 0;
  uint32_t fanout_vios_after = 0;
};

namespace detail {

inline bool isWireDominatedSlewRisk(float wire_frac, float min_wire_fraction,
                                    float worst_load_slew_ratio, float wire_slew_risk_ratio) {
  return wire_slew_risk_ratio > 0.0f && wire_slew_risk_ratio < 1.0f &&
         std::isfinite(wire_frac) && wire_frac >= min_wire_fraction &&
         std::isfinite(worst_load_slew_ratio) && worst_load_slew_ratio > wire_slew_risk_ratio;
}

/// Congestion-coupled GR->DR wire-cap detour uncertainty multiplier:
/// - Legacy Tech LEF (`has_captbl_model == false`): `1.0 + min(0.85, 0.25 * max(0, max_net_ovf))`
/// - 3D CapTable (`has_captbl_model == true`): lateral coupling is already modeled, so apply
///   attenuated DR-detour-only uncertainty `1.0 + min(0.40, 0.12 * max(0, max_net_ovf))`.
float computeCongestionDetourCapMultiplier(float max_net_ovf, bool has_captbl_model = false);

/// Strictly separated raw (unmargined) vs margined/detour-derated DRV violation flags so
/// speculative hold prefiltering (`shouldSkipSpeculativeUpsizeForHold`) never mistakes a
/// margined risk trigger for a genuine raw Liberty/SDC violation.
struct DrvViolationFlags {
  bool raw_cap = false;
  bool raw_drv_slew = false;
  bool raw_load_slew = false;
  bool margined_cap = false;
  bool margined_drv_slew = false;
  bool margined_load_slew = false;

  bool isHardRaw() const { return raw_cap || raw_drv_slew || raw_load_slew; }
  bool isAny() const {
    return isHardRaw() || margined_cap || margined_drv_slew || margined_load_slew;
  }
};

DrvViolationFlags classifyDrvViolation(float raw_cap_f, float eff_cap_f, float raw_max_cap_f,
                                       float cap_scale, float drv_slew_s, float raw_drv_max_slew_s,
                                       float worst_load_slew_ratio_raw, float slew_scale);

/// Per-driver early-hold filter for speculative Post-GR DRV headroom upsizes (`!allow_buffering`):
/// skips upsizing drivers whose early hold slack is below `hold_floor_s` unless the net has a
/// genuine raw slew/cap violation, preventing a handful of tight-hold nets from rolling back an
/// entire Stage 7.7a headroom wave.
bool shouldSkipSpeculativeUpsizeForHold(bool is_hard_raw_violation, float drv_early_slack_s,
                                        float hold_floor_s);

/// Pre-CTS ICG effective load forecast: before CTS builds the buffered clock subtree
/// (`!is_propagated_clock && sink_cnt > 4`), forecast the first-level buffered load
/// `min(raw_net_cap_f, max(2 * c_buf_typ_f + c_wire_base_f, 1e-15f))` so pre-CTS RepairDesign
/// does not bulk-upsize ICGs to X4 against raw unbuffered FF fanout.
float forecastPreCtsIcgLoadCapF(bool is_icg_net, bool is_propagated_clock, size_t sink_cnt,
                                float raw_net_cap_f, float c_buf_typ_f, float c_wire_base_f);

/// Post-snap segment distance & load recomputation after macro/congestion site snapping
/// moves a planned repeater from `desired_loc` to `safe_loc`.
struct SnappedSegmentMetrics {
  double actual_down_m = 0.0;
  double actual_up_m = 0.0;
  float actual_load_cap_f = 0.0f;
};

SnappedSegmentMetrics recomputeSnappedSegmentLoad(ieco::PointDbu from_loc, ieco::PointDbu to_loc,
                                                  ieco::PointDbu safe_loc, double dbu_per_m,
                                                  double wire_cap_per_m,
                                                  double downstream_ref_cap_f);

/// Monotonic high-water-mark progress guard for bottom-up wire repeater insertion after
/// macro-boundary or congestion site snapping. Prevents period-2 snap oscillations, backward
/// snaps, and sub-row boundary crawls from stamping runaway series buffer chains on a single
/// segment, while remaining bit-identical on unobstructed wire-splitting segments.
struct WireRepeaterProgressGuard {
  double orig_seg_len_m = 0.0;
  double best_seg_len_m = 0.0;
  double best_ref_cap_f = 0.0;
  double min_len_step_m = 0.0;
  double zero_adv_snap_slack_m = 0.0;
  uint32_t max_seg_buffers = 128u;
  uint32_t seg_buffers = 0u;
  uint32_t zero_advance_buffers = 0u;

  static WireRepeaterProgressGuard make(double orig_seg_len_m, double init_ref_cap_f,
                                        double row_height_m, uint32_t max_seg_buffers = 128u);

  /// Return true (and advance high-water marks) if placing a repeater of input capacitance
  /// `buf_in_cap_f` at snapped upstream distance `next_seg_len_m` makes strictly well-founded
  /// progress; otherwise return false so the caller stops BEFORE inserting a stalled buffer.
  bool tryAcceptStep(bool zero_advance, double next_seg_len_m, double buf_in_cap_f);
};

/// Wire-fraction structural cap-target scale for GR->DR wire uncertainty:
/// `1 / (1 + f_w * (k_wire - 1))` where `f_w = wire_cap / (pin_cap + wire_cap)`.
/// Pin-dominated nets (`f_w ~ 0`) keep scale ~1.0 (zero bloat), while long wire-dominated
/// nets (`f_w -> 1`) tighten their cap target smoothly to `1 / k_wire`.
float computeWireFractionCapTargetScale(float pin_cap_f, float wire_cap_f, float k_wire);

}  // namespace detail

RepairDesignResult runRepairDesign(ieco::EcoSession& session,
                                   analysis::ParasiticEstimator& parasitics,
                                   const analysis::TechDesignScale& scale,
                                   legalizer::IncrementalAbacus* abacus = nullptr,
                                   const RepairDesignOptions& opts = {});

}  // namespace ecc_placeopt::opt
