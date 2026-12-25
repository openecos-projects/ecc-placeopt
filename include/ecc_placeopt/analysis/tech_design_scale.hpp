// SPDX-License-Identifier: Apache-2.0
// Process- and design-derived physical scale anchors (1:1 port of ecc-sizer
// TechDesignScale + LefLayerRC) natively calibrated from ieco::DesignView and
// ieco::TimingView without any PDK-hardcoded thresholds or OpenROAD headers.
#pragma once

#include <algorithm>
#include <cmath>
#include <optional>
#include <string_view>
#include <utility>

#include "ieco/design_view.hpp"
#include "ieco/timing_view.hpp"

namespace ecc_placeopt::analysis {

struct LefLayerRc {
  double resistance_per_meter = 0.0;
  double capacitance_per_meter = 0.0;
};

/// Convert LEF layer default width (um), resistance (Ohm/sq), area capacitance
/// (pF/um^2), and edge capacitance (pF/um) into SI Ohm/m and F/m.
std::optional<LefLayerRc> lefLayerRc(double width_microns, double resistance_per_square,
                                     double area_cap_pf_per_square_micron,
                                     double edge_cap_pf_per_micron);

/// Fill zero-valued configured layer RC entries from LEF fallback values.
LefLayerRc fillMissingLayerRc(LefLayerRc configured, LefLayerRc lef);

/// Heuristic filter matching delay cells (DLY / DELAY / DEL_) excluded from FO4
/// calibration and standard buffer selection.
bool isDelayCellName(std::string_view name);

struct TechDesignScale {
  // Timing anchors (seconds), self-consistently calibrated from FO4 repeaters.
  float d_fo4 = 0.0f;     // Median converged non-delay repeater FO4 delay (s)
  float slew_typ = 0.0f;  // Median converged FO4 output slew (s)

  // Electrical anchors (SI: Farads, Ohms).
  float c_typ = 0.0f;        // Median standard-cell non-clock input cap (F)
  float c_buf_typ = 0.0f;    // Median repeater input pin cap (F)
  float r_typ = 0.0f;        // Median repeater / cell output drive res (Ohm)
  float max_cap_typ = 0.0f;  // Median repeater max capacitance limit (F)
  float c_wire_base = 0.0f;  // Reference wire cap of 20 * row_h interconnect (F)
  float r_wire_base = 0.0f;  // Reference wire res of 20 * row_h interconnect (Ohm)

  // Geometry, area, and leakage anchors.
  int dbu_per_micron = 1000;
  int row_h_dbu = 1000;
  double a_typ_dbu2 = 1.0;  // Median movable core cell area (DBU^2)
  double l_typ_w = 1e-9;    // Median movable core cell leakage (W)

  // Design constraint anchor (seconds); 0 when unconstrained.
  float clk_period = 0.0f;

  float noiseFloor() const {
    const float fo4_eps = d_fo4 / 60.0f;
    const float clk_eps = (clk_period > 0.0f) ? (1.0e-4f * clk_period) : 0.0f;
    return std::max(fo4_eps, clk_eps);
  }

  /// Slew linearity ceiling (5 * d_fo4): beyond this transition time NLDM
  /// delay/slew tables enter steep nonlinear degradation.
  float slewLinearCeil() const { return 5.0f * d_fo4; }

  /// Minimum downstream load capacitance required to justify inserting a
  /// repeater of input capacitance buf_in_cap.
  float minBufferLoadCap(float buf_in_cap, float min_factor = 1.20f) const {
    const float wire_ref = (c_wire_base > 0.0f) ? (0.25f * c_wire_base) : (1.25f * c_typ);
    const float add_floor = std::max(0.50f * c_typ, wire_ref);
    return std::max(buf_in_cap + add_floor, min_factor * buf_in_cap);
  }

  /// Physical stage-overload predicate identifying unbuffered/lightly buffered
  /// nets whose RC load or transition significantly degrades stage delay.
  bool isElectricallyOverloaded(float drv_res, float load_cap, float out_slew) const {
    if (d_fo4 > 0.0f && drv_res > 0.0f && load_cap > 0.0f &&
        drv_res * load_cap >= 1.10f * d_fo4) {
      return true;
    }
    if (slew_typ > 0.0f && out_slew >= 1.80f * slew_typ) {
      return true;
    }
    const float ref_load = c_buf_typ + std::max(c_wire_base, 2.50f * c_typ);
    return ref_load > 0.0f && load_cap >= 3.20f * ref_load;
  }

  /// Utilization-adaptive minimum gain multiplier (tightens above 70% util).
  float utilizationScaledGain(double chip_util, float base_mult = 0.75f,
                              float dense_mult = 1.00f) const {
    const double u_excess = std::clamp((chip_util - 0.70) / 0.30, 0.0, 1.0);
    const float mult = base_mult + static_cast<float>(u_excess) * (dense_mult - base_mult);
    return mult * d_fo4;
  }

  /// Calibrate starting and floor ROI cutoffs (seconds per normalized cost).
  std::pair<double, double> syntheticRoiBounds(double area_weight, double leak_weight) const {
    const double unit_cost = std::max(1e-3, area_weight + leak_weight);
    const double start_probe_gain = 0.25 * double(d_fo4);
    const double floor_probe_gain = 0.036 * double(d_fo4);
    const double roi_start = start_probe_gain / (1.0 + 0.85 * unit_cost);
    const double roi_floor = floor_probe_gain / (1.0 + 3.20 * unit_cost);
    return {roi_start, std::min(roi_floor, 0.25 * roi_start)};
  }

  /// Progressive repeater-tree depth bound (+1 level beyond current depth).
  static unsigned targetTreeDepth(unsigned cur_crit_depth, unsigned max_depth = 8u) {
    return std::min(max_depth, std::max(2u, cur_crit_depth) + 1u);
  }

  /// Power-law depth envelope g(d) = 10 / (1 + sqrt(max(d - 3, 0))).
  static float depthBandEnvelope(unsigned depth) {
    const float excess = (depth > 3u) ? static_cast<float>(depth - 3u) : 0.0f;
    return 10.0f / (1.0f + std::sqrt(excess));
  }

  /// Calibrate all anchors directly from an attached DesignView + TimingView.
  static TechDesignScale calibrate(const ieco::DesignView& design,
                                   const ieco::TimingView& timing);
};

}  // namespace ecc_placeopt::analysis
