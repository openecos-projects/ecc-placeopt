// SPDX-License-Identifier: MIT
// Unit tests for standalone flow-wide CapTable3DModel + ParasiticEstimator integration.
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "ecc_placeopt/parasitics/captbl_3d_model.hpp"

namespace {

using namespace ecc_placeopt::parasitics;

void check(bool cond, const char* msg) {
  if (!cond) {
    throw std::runtime_error(std::string("FAIL: ") + msg);
  }
}

bool approx(double a, double b, double tol) { return std::abs(a - b) <= tol; }

// Self-contained synthetic 5-layer CapTable matching standard CapTable syntax
// (zero external filesystem dependency so CTest passes in any isolated environment).
constexpr const char* kSyntheticCapTbl = R"(
# Synthetic 5-layer CapTable for unit testing 3D electrostatics
VersionNumber 1.1
NominalTemperature 25

PROCESS_VARIATION ...
LAYER M1
   MinWidth    0.08100
   MinSpace    0.08100
#  Height      0.56700
   Thickness   0.19800
   Resistance  0.08270
END
LAYER M2
   MinWidth    0.09000
   MinSpace    0.09000
#  Height      0.83100
   Thickness   0.23100
   Resistance  0.06530
END
LAYER M3
   MinWidth    0.09000
   MinSpace    0.09000
#  Height      1.12800
   Thickness   0.23100
   Resistance  0.06530
END
LAYER M4
   MinWidth    0.09000
   MinSpace    0.09000
#  Height      1.42500
   Thickness   0.23100
   Resistance  0.06530
END
LAYER M5
   MinWidth    0.09000
   MinSpace    0.09000
#  Height      1.72200
   Thickness   0.23100
   Resistance  0.06530
END
VIA V1
   TopLayer    M2
   BottomLayer M1
   Resistance  2.00000
END
VIA V2
   TopLayer    M3
   BottomLayer M2
   Resistance  2.00000
END
VIA V3
   TopLayer    M4
   BottomLayer M3
   Resistance  2.00000
END
VIA V4
   TopLayer    M5
   BottomLayer M4
   Resistance  2.00000
END
END_PROCESS_VARIATION

BASIC_CAP_TABLE ...
M1
width(um) space(um) Ctot(Ff/um) Cc(Ff/um) Carea(Ff/um) Cfrg(Ff/um)
0.081 0.065 0.3151 0.1059 0.0618 0.0207
0.081 0.081 0.2979 0.0902 0.0618 0.0278
0.081 0.243 0.2028 0.0185 0.0618 0.0520
0.081 0.405 0.1978 0.0052 0.0618 0.0628
0.081 0.567 0.2060 0.0016 0.0618 0.0704
0.081 0.729 0.2059 0.0005 0.0618 0.0716
0.081 0.891 0.1974 0.0001 0.0618 0.0677
0.081 1.053 0.1974 0.0000 0.0618 0.0678

M2
width(um) space(um) Ctot(Ff/um) Cc(Ff/um) Carea(Ff/um) Cfrg(Ff/um)
0.090 0.072 0.3713 0.1011 0.0996 0.0348
0.090 0.090 0.3161 0.0722 0.0996 0.0361
0.090 0.270 0.2698 0.0110 0.0996 0.0740
0.090 0.450 0.2559 0.0019 0.0996 0.0763
0.090 0.630 0.2559 0.0003 0.0996 0.0778
0.090 0.810 0.2680 0.0001 0.0996 0.0841
0.090 0.990 0.2559 0.0000 0.0996 0.0781
0.090 1.170 0.2559 0.0000 0.0996 0.0781

M3
width(um) space(um) Ctot(Ff/um) Cc(Ff/um) Carea(Ff/um) Cfrg(Ff/um)
0.090 0.072 0.3771 0.1000 0.0996 0.0387
0.090 0.090 0.3218 0.0712 0.0996 0.0399
0.090 0.270 0.2774 0.0106 0.0996 0.0783
0.090 0.450 0.2631 0.0018 0.0996 0.0800
0.090 0.630 0.2630 0.0003 0.0996 0.0814
0.090 0.810 0.2757 0.0001 0.0996 0.0880
0.090 0.990 0.2630 0.0000 0.0996 0.0817
0.090 1.170 0.2630 0.0000 0.0996 0.0817

M4
width(um) space(um) Ctot(Ff/um) Cc(Ff/um) Carea(Ff/um) Cfrg(Ff/um)
0.090 0.072 0.3771 0.1000 0.0996 0.0387
0.090 0.090 0.3218 0.0712 0.0996 0.0399
0.090 0.270 0.2774 0.0106 0.0996 0.0783
0.090 0.450 0.2631 0.0018 0.0996 0.0800
0.090 0.630 0.2630 0.0003 0.0996 0.0814
0.090 0.810 0.2757 0.0001 0.0996 0.0880
0.090 0.990 0.2630 0.0000 0.0996 0.0817
0.090 1.170 0.2630 0.0000 0.0996 0.0817

M5
width(um) space(um) Ctot(Ff/um) Cc(Ff/um) Carea(Ff/um) Cfrg(Ff/um)
0.090 0.072 0.3514 0.1209 0.0563 0.0261
0.090 0.090 0.2941 0.0919 0.0563 0.0267
0.090 0.270 0.2165 0.0276 0.0563 0.0522
0.090 0.450 0.1981 0.0120 0.0563 0.0588
0.090 0.630 0.1961 0.0058 0.0563 0.0639
0.090 0.810 0.2035 0.0032 0.0563 0.0704
0.090 0.990 0.1955 0.0016 0.0563 0.0680
0.090 1.170 0.1955 0.0008 0.0563 0.0687
END_BASIC_CAP_TABLE
)";

void testParseAndShieldDerivation() {
  CapTable3DModel model;
  std::string err;
  check(model.parseFromString(kSyntheticCapTbl, &err), "parseFromString must succeed");
  check(model.isLoaded(), "model must report loaded");
  check(model.numCapTableLayers() == 5u, "must parse all 5 layers");
  check(model.capTableVias().size() == 4u, "must parse all 4 VIAs");

  // Verify H_gap parsed directly from commented `# Height` + `Thickness`: 0.831 - (0.567 + 0.198) = 0.066um
  check(approx(model.capTableLayers()[0].h_gap_above_um, 0.066, 1e-6),
        "M1->M2 H_gap must be parsed as 0.066 um");
  check(approx(model.capTableLayers()[2].h_gap_above_um, 0.066, 1e-6),
        "M3->M4 H_gap must be parsed as 0.066 um");

  // Verify open-plate vs dual-plate shielding floors derived directly from M5/M4 ratio (zero hardcodes)
  check(approx(model.dualAreaFloor(), 0.1305, 0.01),
        "dual_area_floor derived from M5/M4 Carea ratio must be ~0.13");
  check(approx(model.openAreaFloor(), 0.2309, 0.02),
        "open_area_floor derived from M5/M4 Carea ratio must be ~0.22-0.23");
  check(model.dualFrgFloor() >= 0.65 && model.dualFrgFloor() <= 0.75,
        "dual_frg_floor derived from M5/M4 Cfrg ratio must be ~0.69-0.70");
  check(model.openFrgFloor() >= 0.78 && model.openFrgFloor() <= 0.88,
        "open_frg_floor derived from M5/M4 Cfrg ratio must be ~0.82-0.84");

  // Bind design layers with MET1..MET5 naming and nominal widths (0.09 / 0.10 um) + 0.20 um pitch
  std::vector<LayerGeometry> geom = {
      {"MET1", 0.09, 0.20, true},
      {"MET2", 0.10, 0.20, false},
      {"MET3", 0.10, 0.20, true},
      {"MET4", 0.10, 0.20, false},
      {"MET5", 0.10, 0.20, true},
  };
  model.bindLayerGeometry(geom);
  check(model.numBoundLayers() == 5u, "must bind 5 design layers via numeric metal match");
  check(approx(model.viaResOhm(0, 2), 4.0, 1e-6), "VIA1+VIA2 resistance must sum to 4.0 Ohm");
  check(approx(model.viaCapF(1, 3, 1), 0.0, 1e-18),
        "Uncharacterized viaCapF must default to 0.0 fF (astra_rc_m3 §4.4 & §9.3)");
  {
    auto p = model.params();
    p.via_cut_cap_ff = 0.02;
    model.setParams(p);
    check(approx(model.viaCapF(1, 3, 1), 0.04e-15, 1e-18),
          "Explicitly characterized via_cut_cap_ff=0.02 must yield 2 * 0.02 fF = 0.04 fF");
    p.via_cut_cap_ff = 0.0;
    model.setParams(p);
  }
  check(approx(model.layerResOhmPerM(2), 0.0653 / 0.10 * 1e6, 1.0),
        "layerResOhmPerM must match sheet_res / nom_width");
  std::cout << "[PASS] CapTable3DModel parse, H_gap, open/dual shield derivation & layer binding\n";
}

void testElectrostaticPhysicsAndGridIntegration() {
  CapTable3DModel model;
  check(model.parseFromString(kSyntheticCapTbl), "parse failed");
  std::vector<LayerGeometry> geom = {
      {"MET1", 0.09, 0.20, true},
      {"MET2", 0.10, 0.20, false},
      {"MET3", 0.10, 0.20, true},
      {"MET4", 0.10, 0.20, false},
      {"MET5", 0.10, 0.20, true},
  };
  model.bindLayerGeometry(geom);

  // Sparse vs Moderate vs Congested on M3 (layer 2) and M5 (layer 4)
  const double m3_sparse_sig = model.capPerMicronForUtilFf(2, 0.05, 0.05, 0.05, false);
  const double m3_mid_sig = model.capPerMicronForUtilFf(2, 0.45, 0.45, 0.45, false);
  const double m3_dense_sig = model.capPerMicronForUtilFf(2, 0.90, 0.90, 0.90, false);
  check(m3_sparse_sig < m3_mid_sig && m3_mid_sig < m3_dense_sig,
        "M3 signal cap/um must increase strictly from sparse -> moderate -> congested");
  check(m3_sparse_sig > 0.12 && m3_sparse_sig < 0.20,
        "Sparse M3 signal cap/um must reflect open-plate reduction (~0.15-0.18 fF/um)");
  check(m3_dense_sig > 0.27 && m3_dense_sig < 0.34,
        "Congested M3 signal cap/um must capture dual-plate + minSp coupling (~0.29-0.32 fF/um)");

  // Clock net (u_clk = u^2) vs Signal net (u_sig = u^0.90) at moderate occupancy u=0.5
  const double m3_mid_clk = model.capPerMicronForUtilFf(2, 0.50, 0.50, 0.50, true);
  const double m3_mid_sig50 = model.capPerMicronForUtilFf(2, 0.50, 0.50, 0.50, false);
  check(m3_mid_clk < m3_mid_sig50 - 0.01,
        "Clock net (u^2 clearance) must have strictly lower lateral coupling cap than signal net (u^0.90)");

  const auto defaults = model.params();
  auto changed = defaults;
  constexpr CapTable3DParams positional{0.85, 0.75, 0.12};
  static_assert(positional.signal_cluster_gamma == 0.85 && positional.bottom_layer_shield == 0.75 &&
                positional.via_cut_cap_ff == 0.12 && positional.open_signal_cluster_gamma == 0.70 &&
                positional.signal_local_cluster_floor == 0.20 && positional.open_bg_shield_below == 0.50 &&
                positional.open_bg_shield_above == 0.25);
  changed.open_signal_cluster_gamma = 0.35;
  changed.signal_local_cluster_floor = 0.65;
  changed.open_bg_shield_below = 0.10;
  changed.open_bg_shield_above = 0.95;
  model.setParams(changed);
  check(defaults.signal_cluster_gamma == 0.90 &&
            model.capPerMicronForUtilFf(2, 0.05, 0.05, 0.05, false) == m3_sparse_sig &&
            model.capPerMicronForUtilFf(2, 0.45, 0.45, 0.45, false) == m3_mid_sig &&
            model.capPerMicronForUtilFf(2, 0.90, 0.90, 0.90, false) == m3_dense_sig,
        "OPEN_CAPTAB parameters must leave legacy M3 capacitance unchanged");
  changed = defaults;
  changed.signal_cluster_gamma = 0.35;
  model.setParams(changed);
  check(model.capPerMicronForUtilFf(2, 0.45, 0.45, 0.45, false) > m3_mid_sig,
        "Reducing legacy signal_cluster_gamma must increase legacy signal coupling");
  model.setParams(defaults);

  // Top open-plate layer M5 must stay lower than interior dual-plate M4 at equal utilization
  const double m4_mid = model.capPerMicronForUtilFf(3, 0.50, 0.50, 0.50, false);
  const double m5_mid = model.capPerMicronForUtilFf(4, 0.50, 0.50, 0.00, false);
  check(m5_mid < m4_mid, "Open-top M5 cap/um must be lower than dual-plate M4 at equal utilization");

  // 3D GCell Grid heterogeneity + multi-GCell segment integration
  // 2x1 grid spanning x=[0, 20000] DBU (dbu_per_um=1000 => 20 um), y=[0, 10000] DBU:
  //   left GCell (gx=0): sparse (u=0.05)
  //   right GCell (gx=1): congested (u=0.95)
  auto grid = Grid3DUtil::makeUniform(5, 0, 0, 20000, 10000, 2, 1, 0.05f);
  for (int32_t l = 0; l < 5; ++l) {
    grid.at(l, 0, 1) = 0.95f;
  }
  model.updateUtilizationGrid(grid);
  check(model.hasUtilizationGrid(), "model must report active utilization grid");

  const double c_left = model.capPerMicronFf(2, 0, 0, false);
  const double c_right = model.capPerMicronFf(2, 0, 1, false);
  check(c_right > c_left * 1.45,
        "Congested GCell cap/um must exceed sparse GCell cap/um by >1.45x");

  // Segment from x=5000 (5 um inside left GCell) to x=15000 (5 um inside right GCell):
  // exact integral = 5 um * c_left + 5 um * c_right
  const double seg_cap_f = model.segmentCapF(2, 5000, 5000, 15000, 5000, 1000.0, false);
  const double expected_f = (5.0 * c_left + 5.0 * c_right) * 1e-15;
  check(approx(seg_cap_f, expected_f, 1e-18),
        "segmentCapF must integrate exact GCell-by-GCell path lengths across GCell boundaries");

  // Clock segment across the same heterogeneous corridor must be strictly lower than signal
  const double clk_seg_f = model.segmentCapF(2, 5000, 5000, 15000, 5000, 1000.0, true);
  check(clk_seg_f < seg_cap_f, "Clock segment cap must be strictly lower than signal segment cap");

  // Fallback check: invalid file returns false without crashing and leaves isLoaded() == false
  CapTable3DModel bad;
  std::string bad_err;
  check(!bad.loadFromFile("/nonexistent/does_not_exist.captbl", &bad_err) && !bad.isLoaded() &&
            !bad_err.empty(),
        "Missing captbl file must cleanly fail and leave model unloaded for LEF fallback");

  // Sub-layer spacing interpolation & directional horizontal gap verification:
  // 1) Exact neighbor-track edge-to-edge spacing s_j = j*P - W: wider track pitch P=0.22um
  //    must yield strictly lower lateral coupling cap than tighter P=0.18um at equal width W=0.09um!
  CapTable3DModel tight_pitch, wide_pitch;
  check(tight_pitch.parseFromString(kSyntheticCapTbl), "tight parse failed");
  check(wide_pitch.parseFromString(kSyntheticCapTbl), "wide parse failed");
  std::vector<LayerGeometry> g_tight = {
      {"MET1", 0.081, 0.18, true}, {"MET2", 0.09, 0.18, false}, {"MET3", 0.09, 0.18, true},
      {"MET4", 0.09, 0.18, false}, {"MET5", 0.09, 0.18, true},
  };
  std::vector<LayerGeometry> g_wide = {
      {"MET1", 0.081, 0.22, true}, {"MET2", 0.09, 0.22, false}, {"MET3", 0.09, 0.22, true},
      {"MET4", 0.09, 0.22, false}, {"MET5", 0.09, 0.22, true},
  };
  tight_pitch.bindLayerGeometry(g_tight);
  wide_pitch.bindLayerGeometry(g_wide);
  const double c_tight = tight_pitch.capPerMicronForUtilFf(2, 0.80, 0.50, 0.50, false);
  const double c_wide = wide_pitch.capPerMicronForUtilFf(2, 0.80, 0.50, 0.50, false);
  check(c_wide < c_tight - 0.005,
        "Exact s_j = j*P - W interpolation must reduce lateral coupling when track pitch widens");

  // 2) Directional vertical dielectric gap H_{l,l-1} vs H_{l,l+1}: verify an asymmetric thick
  //    dielectric gap above M3 (0.50um vs 0.066um below) produces weaker upward shielding than
  //    equal-utilization downward shielding!
  std::string asym_tbl = std::string(kSyntheticCapTbl);
  const std::string needle = "#  Height      1.42500";
  const auto pos = asym_tbl.find(needle);
  check(pos != std::string::npos, "needle not found");
  asym_tbl.replace(pos, needle.size(), "#  Height      1.85900");  // M3->M4 gap = 0.500um (vs 0.066um M2->M3)
  CapTable3DModel asym;
  check(asym.parseFromString(asym_tbl), "asym parse failed");
  asym.bindLayerGeometry(geom);
  check(approx(asym.capTableLayers()[2].h_gap_below_um, 0.066, 1e-6) &&
            approx(asym.capTableLayers()[2].h_gap_above_um, 0.500, 1e-6),
        "Directional vertical gaps H_{l,l-1} and H_{l,l+1} must be parsed independently");
  const double c_shield_below = asym.capPerMicronForUtilFf(2, 0.50, 0.80, 0.00, false);
  const double c_shield_above = asym.capPerMicronForUtilFf(2, 0.50, 0.00, 0.80, false);
  check(c_shield_below > c_shield_above + 0.005,
        "Closer lower layer (0.066um) must provide stronger vertical shielding than distant upper layer (0.500um)");

  std::cout << "[PASS] CapTable3DModel 3D electrostatics, signal vs clock, GCell integration, s_j & directional H_gap\n";
}

void testDrawnWidthTemperatureResistance() {
  // Verify temperature-dependent sheet resistance parsing + drawn-width R_sq(T) / W_drawn
  // formula vs technology-effective width (R_sq(T) / MinWidth).
  constexpr const char* kThermalCapTbl = R"(
VersionNumber 1.1
NominalTemperature 25.0

PROCESS_VARIATION ...
LAYER M1
   MinWidth    0.08100
   MinSpace    0.08100
#  Height      0.56700
   Thickness   0.19800
   Resistance  0.08270
   ThermalC1   3.100e-3
   ThermalC2   2.100e-6
END
LAYER M2
   MinWidth    0.09000
   MinSpace    0.09000
#  Height      0.83100
   Thickness   0.23100
   Resistance  0.11750
   ThermalC1   3.126e-3
   ThermalC2   2.349e-6
END
VIA V1
   TopLayer    M2
   BottomLayer M1
   Resistance  2.00000
END
END_PROCESS_VARIATION

BASIC_CAP_TABLE ...
M1
width(um) space(um) Ctot(Ff/um) Cc(Ff/um) Carea(Ff/um) Cfrg(Ff/um)
0.081 0.081 0.2800 0.0800 0.0600 0.0250
M2
width(um) space(um) Ctot(Ff/um) Cc(Ff/um) Carea(Ff/um) Cfrg(Ff/um)
0.090 0.090 0.2900 0.0900 0.0550 0.0260
END_BASIC_CAP_TABLE
)";
  CapTable3DModel model;
  std::string err;
  check(model.parseFromString(kThermalCapTbl, &err), "thermal captbl parse failed");
  std::vector<LayerGeometry> geom = {
      {"MET1", 0.090, 0.20, true},
      {"MET2", 0.100, 0.20, false},  // drawn width 0.10um vs tech MinWidth 0.09um
  };
  model.bindLayerGeometry(geom);
  const auto& m2 = model.capTableLayers()[1];
  check(approx(m2.sheet_res.nominal_temperature_c, 25.0, 1e-9),
        "NominalTemperature must parse from CapTable header");
  check(approx(m2.sheet_res.thermal_c1_per_c, 3.126e-3, 1e-9) &&
            approx(m2.sheet_res.thermal_c2_per_c2, 2.349e-6, 1e-12),
        "Per-layer ThermalC1 and ThermalC2 must parse cleanly");

  const double extreme = std::numeric_limits<double>::max();
  CapTableViaData via;
  via.resistance_ohm = 4.0;
  via.thermal_c2_per_c2 = 1e-6;
  check(m2.sheet_res.atTemperature(extreme) == 0.0 && via.resistanceAtTemperature(extreme) == 0.0 &&
            std::isfinite(model.layerResOhmPerM(1, extreme)) &&
            std::isfinite(model.viaResOhm(0, 1, extreme)), "thermal overflow must not propagate");

  // At T = 25 C: drawn width 0.10um => 0.1175 / 0.10 = 1.175 Ohm/um = 1.175e6 Ohm/m
  const double r_drawn_25 = model.layerResOhmPerM(1, 25.0, ResistanceWidthConvention::kDrawnWidth);
  check(approx(r_drawn_25, 1.175e6, 1.0),
        "25C drawn-width layerResOhmPerM must equal R_sq / W_drawn * 1e6");
  // At T = -40 C (dT = -65 C):
  //   R_sq(-40) = 0.1175 * (1 - 65*3.126e-3 + 4225*2.349e-6) = 0.0947913066875 Ohm/sq
  //   R_drawn(-40) = R_sq(-40) / 0.10 um = 0.947913066875 Ohm/um = 947913.066875 Ohm/m
  const double expected_m40_drawn =
      0.1175 * (1.0 + (-65.0) * 3.126e-3 + 4225.0 * 2.349e-6) / 0.10 * 1e6;
  const double r_drawn_m40 =
      model.layerResOhmPerM(1, -40.0, ResistanceWidthConvention::kDrawnWidth);
  check(approx(r_drawn_m40, expected_m40_drawn, 1.0),
        "-40C drawn-width layerResOhmPerM must match exact quadratic TCR formula");
  // Technology-effective width (0.09um) must be strictly higher (10/9x) than drawn width (0.10um)
  const double r_tech_m40 =
      model.layerResOhmPerM(1, -40.0, ResistanceWidthConvention::kTechnologyEffectiveWidth);
  check(approx(r_tech_m40 / r_drawn_m40, 0.10 / 0.09, 1e-6),
        "Technology-effective width resistance must scale by W_drawn / W_min over drawn width");

  // Solid fixed PG-stripe metal coverage (`fixed_area_frac`) must strengthen vertical shielding
  // on adjacent routing layers over signal-only wire duty (W_nom / P) at equal total utilization.
  CapTable3DModel pg_m;
  check(pg_m.parseFromString(kSyntheticCapTbl), "pg parse failed");
  std::vector<LayerGeometry> pg_geom = {
      {"MET1", 0.09, 0.20, true}, {"MET2", 0.10, 0.20, false}, {"MET3", 0.10, 0.20, true},
      {"MET4", 0.10, 0.20, false}, {"MET5", 0.10, 0.20, true},
  };
  pg_m.bindLayerGeometry(pg_geom);
  auto g_sig = Grid3DUtil::makeUniform(5, 0, 0, 20000, 10000, 2, 1, 0.35f);
  pg_m.updateUtilizationGrid(g_sig);
  const double c_m3_sig_only = pg_m.capPerMicronFf(2, 0, 0, false);
  auto g_pg = g_sig;
  g_pg.fixed_area_frac.assign(g_pg.util.size(), 0.0f);
  // Put 25% solid PG stripes on M2 and M4 (adjacent below & above M3) at equal total u=0.35
  g_pg.fixed_area_frac[1 * 2 + 0] = 0.25f;
  g_pg.fixed_area_frac[3 * 2 + 0] = 0.25f;
  pg_m.updateUtilizationGrid(g_pg);
  const double c_m3_with_pg = pg_m.capPerMicronFf(2, 0, 0, false);
  check(c_m3_with_pg > c_m3_sig_only + 0.002,
        "Solid PG-stripe vertical shielding (fixed_area_frac) must increase adjacent-layer cap over signal-only grating");

  std::cout << "[PASS] CapTable3DModel drawn-width temperature-dependent resistance & PG vertical shielding\n";
}

// Self-contained synthetic 4-layer OPEN_CAPTAB 1.0 fixture covering:
//   - METAL LAYER_RC (min_w, min_s, gap_below, gap_above including `open` top, r_sheet, crt1, crt2)
//   - VIA LAYER_RC (r_via, c_via, crt1, crt2)
//   - PREROUTE_CAP_TABLE (open/below/above/both plates, multi-width rows, finite + `inf` spacings)
constexpr const char* kSyntheticOpenCapTab = R"(
# OpenCapTab 1.0 | Units: um, fF/um, fF/cut, ohm/sq, ohm, C
FORMAT   OPEN_CAPTAB 1.0
PROCESS  SYNTHETIC_4M_WORST
TEMP_C   25.0

BEGIN LAYER_RC
  # METAL name   min_w  min_s  gap_below  gap_above   r_sheet         crt1         crt2
  METAL M1      0.090  0.090    0.16000    0.07000   0.08500   3.2000e-03   6.0000e-06
  METAL M2      0.100  0.100    0.07000    0.07000   0.06500   3.1000e-03   2.5000e-06
  METAL M3      0.100  0.100    0.07000    0.45000   0.06500   3.1000e-03   2.5000e-06
  METAL TOP     0.400  0.400    0.45000       open   0.01800   3.7000e-03   4.0000e-06

  # VIA name    from   to        r_via    c_via         crt1         crt2
  VIA   V1      M1     M2      2.00000  0.01800   1.0000e-03   0.0000e+00
  VIA   V2      M2     M3      2.00000  0.01800   1.0000e-03   0.0000e+00
  VIA   VT      M3     TOP     0.30000  0.15000   0.0000e+00   0.0000e+00
END LAYER_RC

BEGIN PREROUTE_CAP_TABLE
  LAYER M1
    open      0.090    0.090   0.018000   0.000000   0.000000   0.120000
    open      0.090    0.180   0.023000   0.000000   0.000000   0.064000
    open      0.090    0.450   0.035000   0.000000   0.000000   0.028000
    open      0.090      inf   0.068000   0.000000   0.000000   0.000000
    open      0.180    0.090   0.023000   0.000000   0.000000   0.126000
    open      0.180      inf   0.076000   0.000000   0.000000   0.000000
    below     0.090    0.090   0.000030   0.038000   0.000000   0.114000
    below     0.090    0.180   0.000040   0.051000   0.000000   0.055000
    below     0.090    0.450   0.000060   0.076000   0.000000   0.019000
    below     0.090      inf   0.000090   0.106000   0.000000   0.000000
    below     0.180    0.090   0.000040   0.054000   0.000000   0.118000
    below     0.180      inf   0.000100   0.128000   0.000000   0.000000
    above     0.090    0.090   0.011000   0.000000   0.078000   0.104000
    above     0.090    0.180   0.015000   0.000000   0.099000   0.046000
    above     0.090    0.450   0.023000   0.000000   0.126000   0.012000
    above     0.090      inf   0.029000   0.000000   0.141000   0.000000
    both      0.090    0.090   0.000000   0.030000   0.076000   0.099000
    both      0.090    0.180   0.000000   0.042000   0.097000   0.039000
    both      0.090    0.450   0.000000   0.061000   0.122000   0.006000
    both      0.090      inf   0.000000   0.067000   0.127000   0.000000
    both      0.180    0.090   0.000000   0.045000   0.116000   0.100000
    both      0.180      inf   0.000000   0.090000   0.175000   0.000000
  END LAYER

  LAYER M2
    open      0.100    0.100   0.015000   0.000000   0.000000   0.116000
    open      0.100    0.200   0.019000   0.000000   0.000000   0.061000
    open      0.100    0.300   0.022000   0.000000   0.000000   0.043000
    open      0.100    0.500   0.028000   0.000000   0.000000   0.028000
    open      0.100    0.800   0.035000   0.000000   0.000000   0.018000
    open      0.100      inf   0.060000   0.000000   0.000000   0.000000
    open      0.200    0.100   0.018000   0.000000   0.000000   0.122000
    open      0.200    0.300   0.026000   0.000000   0.000000   0.047000
    open      0.200      inf   0.068000   0.000000   0.000000   0.000000
    below     0.100    0.100   0.000030   0.089000   0.000000   0.099000
    below     0.100    0.200   0.000040   0.111000   0.000000   0.044000
    below     0.100    0.300   0.000050   0.124000   0.000000   0.027000
    below     0.100    0.500   0.000060   0.139000   0.000000   0.014000
    below     0.100    0.800   0.000070   0.150000   0.000000   0.007000
    below     0.100      inf   0.000080   0.162000   0.000000   0.000000
    below     0.200    0.100   0.000040   0.135000   0.000000   0.102000
    below     0.200    0.300   0.000060   0.172000   0.000000   0.029000
    below     0.200      inf   0.000100   0.215000   0.000000   0.000000
    above     0.100    0.100   0.008000   0.000000   0.086000   0.098000
    above     0.100    0.200   0.011000   0.000000   0.108000   0.043000
    above     0.100    0.300   0.013000   0.000000   0.121000   0.025000
    above     0.100    0.500   0.017000   0.000000   0.135000   0.011000
    above     0.100    0.800   0.019000   0.000000   0.144000   0.004000
    above     0.100      inf   0.021000   0.000000   0.151000   0.000000
    above     0.200    0.100   0.011000   0.000000   0.130000   0.101000
    above     0.200    0.300   0.017000   0.000000   0.168000   0.027000
    above     0.200      inf   0.026000   0.000000   0.205000   0.000000
    both      0.100    0.100   0.000000   0.082000   0.083000   0.083000
    both      0.100    0.200   0.000000   0.102000   0.105000   0.027000
    both      0.100    0.300   0.000000   0.113000   0.117000   0.011000
    both      0.100    0.500   0.000000   0.121000   0.126000   0.002000
    both      0.100    0.800   0.000000   0.123000   0.128000   0.000200
    both      0.100      inf   0.000000   0.123000   0.128000   0.000000
    both      0.200    0.100   0.000000   0.127000   0.128000   0.083000
    both      0.200    0.300   0.000000   0.160000   0.162000   0.011000
    both      0.200      inf   0.000000   0.172000   0.175000   0.000000
  END LAYER

  LAYER M3
    open      0.100    0.100   0.013000   0.000000   0.000000   0.118000
    open      0.100    0.300   0.019000   0.000000   0.000000   0.045000
    open      0.100    0.800   0.030000   0.000000   0.000000   0.019000
    open      0.100      inf   0.055000   0.000000   0.000000   0.000000
    below     0.100    0.100   0.000030   0.091000   0.000000   0.109000
    below     0.100    0.300   0.000050   0.126000   0.000000   0.033000
    below     0.100    0.800   0.000070   0.153000   0.000000   0.010000
    below     0.100      inf   0.000090   0.170000   0.000000   0.000000
    above     0.100    0.100   0.010000   0.000000   0.018000   0.115000
    above     0.100    0.300   0.016000   0.000000   0.028000   0.040000
    above     0.100    0.800   0.024000   0.000000   0.041000   0.012000
    above     0.100      inf   0.032000   0.000000   0.050000   0.000000
    both      0.100    0.100   0.000000   0.084000   0.014000   0.107000
    both      0.100    0.300   0.000000   0.116000   0.023000   0.029000
    both      0.100    0.800   0.000000   0.138000   0.034000   0.005000
    both      0.100      inf   0.000000   0.144000   0.037000   0.000000
    both      0.200    0.100   0.000000   0.128000   0.019000   0.110000
    both      0.200      inf   0.000000   0.194000   0.046000   0.000000
  END LAYER

  LAYER TOP
    open      0.400    0.400   0.022000   0.000000   0.000000   0.145000
    open      0.400    0.800   0.030000   0.000000   0.000000   0.070000
    open      0.400    2.000   0.045000   0.000000   0.000000   0.026000
    open      0.400      inf   0.072000   0.000000   0.000000   0.000000
    below     0.400    0.400   0.000100   0.052000   0.000000   0.138000
    below     0.400    0.800   0.000150   0.072000   0.000000   0.062000
    below     0.400    2.000   0.000220   0.100000   0.000000   0.020000
    below     0.400      inf   0.000300   0.128000   0.000000   0.000000
    below     0.800    0.400   0.000150   0.082000   0.000000   0.142000
    below     0.800      inf   0.000400   0.190000   0.000000   0.000000
  END LAYER
END PREROUTE_CAP_TABLE
)";

void testOpenCapTab10ParsingAndPhysics() {
  CapTable3DModel model;
  std::string err;
  check(model.parseFromString(kSyntheticOpenCapTab, &err),
        "OPEN_CAPTAB 1.0 parseFromString must succeed");
  check(model.isLoaded(), "OPEN_CAPTAB 1.0 model must report loaded");
  check(model.format() == CapTableFormat::kOpenCapTab,
        "OPEN_CAPTAB 1.0 format must be auto-detected");
  check(!model.isVersionlessNineColOpenCapTab(),
        "legacy 8-column OPEN_CAPTAB 1.0 must NOT report isVersionlessNineColOpenCapTab()");
  check(approx(model.nominalTemperatureC(), 25.0, 1e-9),
        "OPEN_CAPTAB 1.0 TEMP_C must parse as 25.0 C");
  check(model.numCapTableLayers() == 4u, "OPEN_CAPTAB 1.0 must parse all 4 METAL layers");
  check(model.capTableVias().size() == 3u, "OPEN_CAPTAB 1.0 must parse all 3 VIA definitions");

  // Verify LAYER_RC geometry, directional gaps, open-top flag, and thermal coefficients.
  const auto& m1 = model.capTableLayers()[0];
  const auto& m2 = model.capTableLayers()[1];
  const auto& m3 = model.capTableLayers()[2];
  const auto& top = model.capTableLayers()[3];
  check(approx(m1.min_width_um, 0.090, 1e-9) && approx(m1.min_space_um, 0.090, 1e-9),
        "OPEN_CAPTAB M1 min_w/min_s must parse accurately");
  check(approx(m1.h_gap_below_um, 0.160, 1e-9) && approx(m1.h_gap_above_um, 0.070, 1e-9),
        "OPEN_CAPTAB M1 directional gaps must parse accurately");
  check(approx(m3.h_gap_below_um, 0.070, 1e-9) && approx(m3.h_gap_above_um, 0.450, 1e-9),
        "OPEN_CAPTAB M3 asymmetric gaps must parse accurately");
  check(top.is_top_open_plate && approx(top.h_gap_above_um, 0.0, 1e-9),
        "OPEN_CAPTAB `open` gap_above must mark top layer as open-top");
  check(approx(m2.sheet_res.resistance_ohm_per_sq, 0.065, 1e-9) &&
            approx(m2.sheet_res.thermal_c1_per_c, 3.1e-3, 1e-12) &&
            approx(m2.sheet_res.thermal_c2_per_c2, 2.5e-6, 1e-12),
        "OPEN_CAPTAB metal r_sheet, crt1, crt2 must parse accurately");
  check(m2.has_plate_tables && m2.plate_rows[static_cast<size_t>(PlateConfig::kOpen)].size() == 9u &&
            m2.plate_rows[static_cast<size_t>(PlateConfig::kBoth)].size() == 9u,
        "OPEN_CAPTAB M2 must populate all 4 plate tables");
  check(top.has_plate_tables && top.plate_rows[static_cast<size_t>(PlateConfig::kAbove)].empty() &&
            top.plate_rows[static_cast<size_t>(PlateConfig::kBoth)].empty(),
        "OPEN_CAPTAB TOP open-top layer must have only open/below plates");

  // Bind a 4-layer stack (matching M1..M3 via numeric match and TOP via exact name).
  std::vector<LayerGeometry> geom = {
      {"MET1", 0.090, 0.200, true},
      {"MET2", 0.100, 0.200, false},
      {"MET3", 0.100, 0.200, true},
      {"TOP", 0.400, 0.800, false},
  };
  model.bindLayerGeometry(geom);
  check(model.numBoundLayers() == 4u, "OPEN_CAPTAB must bind all 4 design layers");

  // Neighbor utilization is converted to grating coverage. Force full shielding
  // directly to evaluate the both-plate table at the same lateral occupancy.
  auto both = model;
  auto both_params = model.params();
  both_params.open_bg_shield_below = 1.0;
  both_params.open_bg_shield_above = 1.0;
  both.setParams(both_params);

  auto early = model;
  auto early_params = model.params();
  early_params.open_signal_cluster_gamma = 0.90;
  early_params.signal_local_cluster_floor = 0.0;
  early_params.open_bg_shield_below = 0.0;
  early_params.open_bg_shield_above = 0.0;
  early.setParams(early_params);
  for (int32_t layer : {1, 2}) {
    const double c_both = both.capPerMicronForUtilFf(layer, 0.10, 0.10, 0.10, false);
    check(model.capPerMicronForUtilFf(layer, 0.10, 0.10, 0.10, false) >= 0.75 * c_both,
          "Sparse OPEN_CAPTAB signals must retain at least 75% of full dual-plate cap");
    double previous = 0.0;
    for (int percent = 0; percent <= 100; ++percent) {
      const double u = percent / 100.0;
      const double late_cap = model.capPerMicronForUtilFf(layer, u, u, u, false);
      const double early_cap = early.capPerMicronForUtilFf(layer, u, u, u, false);
      check(late_cap > previous, "OPEN_CAPTAB interior signal cap must increase strictly");
      check(early_cap <= late_cap, "Early cap must stay bounded by late cap");
      if (percent >= 10 && percent <= 40) {
        check(early_cap < late_cap, "Sparse early cap must be strictly below late cap");
      }
      previous = late_cap;
    }
  }

  // Per-via R_via, C_via, and thermal via resistance scaling.
  check(approx(model.viaResOhm(0, 2), 4.0, 1e-9), "V1+V2 resistance must sum to 4.0 Ohm");
  check(approx(model.viaResOhm(0, 3), 4.3, 1e-9), "V1+V2+VT resistance must sum to 4.3 Ohm");
  check(approx(model.viaCapF(0, 2, 1), 0.036e-15, 1e-19),
        "OPEN_CAPTAB viaCapF(M1->M3, 1 cut) must sum V1+V2 c_via = 0.036 fF");
  check(approx(model.viaCapF(2, 3, 2), 0.300e-15, 1e-19),
        "OPEN_CAPTAB viaCapF(M3->TOP, 2 cuts) must scale VT c_via by cuts");
  check(approx(model.viaResOhm(0, 2, 125.0), 4.0 * (1.0 + 1e-3 * 100.0), 1e-9),
        "OPEN_CAPTAB viaResOhm(T=125C) must apply via crt1 thermal scaling");

  // Thermal sheet resistance scaling: T_nom = 25C -> 125C (hot) and -40C (cold).
  const double r_m2_25 = model.layerResOhmPerM(1, 25.0);
  const double r_m2_125 = model.layerResOhmPerM(1, 125.0);
  const double r_m2_m40 = model.layerResOhmPerM(1, -40.0);
  const double exp_m2_25 = (0.065 / 0.100) * 1e6;
  const double exp_m2_125 =
      (0.065 * (1.0 + 3.1e-3 * 100.0 + 2.5e-6 * 10000.0) / 0.100) * 1e6;
  const double exp_m2_m40 =
      (0.065 * (1.0 + 3.1e-3 * (-65.0) + 2.5e-6 * 4225.0) / 0.100) * 1e6;
  check(approx(r_m2_25, exp_m2_25, 1.0), "OPEN_CAPTAB 25C R/m must equal r_sheet / W * 1e6");
  check(approx(r_m2_125, exp_m2_125, 1.0), "OPEN_CAPTAB 125C R/m must match quadratic TCR");
  check(approx(r_m2_m40, exp_m2_m40, 1.0), "OPEN_CAPTAB -40C R/m must match quadratic TCR");
  check(r_m2_m40 < r_m2_25 && r_m2_25 < r_m2_125,
        "Metal resistance must increase monotonically from -40C -> 25C -> 125C");

  // Monotonic 3D utilization scaling & clock vs signal separation on interior M2 and open-top TOP.
  const double m2_sparse = model.capPerMicronForUtilFf(1, 0.05, 0.05, 0.05, false);
  const double m2_mid = model.capPerMicronForUtilFf(1, 0.50, 0.50, 0.50, false);
  const double m2_dense = model.capPerMicronForUtilFf(1, 0.95, 0.95, 0.95, false);
  check(m2_sparse < m2_mid && m2_mid < m2_dense,
        "OPEN_CAPTAB M2 signal cap/um must strictly increase from sparse -> mid -> dense");
  const double m2_mid_clk = model.capPerMicronForUtilFf(1, 0.50, 0.50, 0.50, true);
  check(m2_mid_clk < m2_mid - 0.005,
        "OPEN_CAPTAB clock net (u^2) must have strictly lower cap than clustered signal net");

  // Exact open-top TOP layer shielding: u_above has no effect, u_below strictly increases cap.
  const double top_u0_lo = model.capPerMicronForUtilFf(3, 0.20, 0.00, 0.00, false);
  const double top_u0_hi = model.capPerMicronForUtilFf(3, 0.20, 0.90, 0.00, false);
  const double top_u1_hi = model.capPerMicronForUtilFf(3, 0.90, 0.90, 0.00, false);
  check(top_u0_lo < top_u0_hi && top_u0_hi < top_u1_hi,
        "OPEN_CAPTAB open-top layer cap must increase monotonically with u_below and u_self");

  // Asymmetric vertical shielding on M3 (gap_below=0.070um vs gap_above=0.450um):
  // equal utilization below must add strictly more shielding capacitance than above.
  const double m3_below = model.capPerMicronForUtilFf(2, 0.40, 0.85, 0.00, false);
  const double m3_above = model.capPerMicronForUtilFf(2, 0.40, 0.00, 0.85, false);
  check(m3_below > m3_above + 0.01,
        "OPEN_CAPTAB M3 closer lower plate (0.07um) must shield more strongly than upper (0.45um)");

  // Multi-width interpolation: wider drawn M2 (0.20um) must yield strictly higher cap than 0.10um.
  CapTable3DModel wide_model;
  check(wide_model.parseFromString(kSyntheticOpenCapTab), "wide OPEN_CAPTAB parse failed");
  std::vector<LayerGeometry> wide_geom = {
      {"MET1", 0.090, 0.200, true},
      {"MET2", 0.200, 0.300, false},
      {"MET3", 0.100, 0.200, true},
      {"TOP", 0.400, 0.800, false},
  };
  wide_model.bindLayerGeometry(wide_geom);
  const double m2_narrow_iso = model.capPerMicronForUtilFf(1, 0.0, 0.80, 0.80, false);
  const double m2_wide_iso = wide_model.capPerMicronForUtilFf(1, 0.0, 0.80, 0.80, false);
  check(m2_wide_iso > m2_narrow_iso + 0.03,
        "OPEN_CAPTAB wider drawn width (0.20um vs 0.10um) must increase isolated capacitance");

  // 3D GCell grid heterogeneity & exact segmentCapF integration on OPEN_CAPTAB.
  auto grid = Grid3DUtil::makeUniform(4, 0, 0, 20000, 10000, 2, 1, 0.05f);
  for (int32_t l = 0; l < 4; ++l) grid.at(l, 0, 1) = 0.90f;
  model.updateUtilizationGrid(grid);
  const double c_l = model.capPerMicronFf(1, 0, 0, false);
  const double c_r = model.capPerMicronFf(1, 0, 1, false);
  check(c_r > c_l * 1.25, "OPEN_CAPTAB congested GCell cap must exceed sparse GCell cap");
  const double seg_f = model.segmentCapF(1, 5000, 5000, 15000, 5000, 1000.0, false);
  check(approx(seg_f, (5.0 * c_l + 5.0 * c_r) * 1e-15, 1e-18),
        "OPEN_CAPTAB segmentCapF must integrate exact GCell lengths");

  // Reject unsupported major version cleanly.
  CapTable3DModel bad_ver;
  std::string bad_err;
  check(!bad_ver.parseFromString("FORMAT OPEN_CAPTAB 2.0\nBEGIN LAYER_RC\nEND LAYER_RC\n",
                                 &bad_err) &&
            !bad_ver.isLoaded() && !bad_err.empty(),
        "Unsupported OPEN_CAPTAB major version must fail cleanly with error message");

  std::cout << "[PASS] CapTable3DModel OPEN_CAPTAB 1.0 parsing, 4-plate shielding, thermal TCR & via R/C\n";
}

const char* kSyntheticNineColOpenCapTab = R"(
# Versionless 9-column OPEN_CAPTAB with per-sidewall r_etch_um
FORMAT   OPEN_CAPTAB
PROCESS  SYNTH_9COL_TEST
TEMP_C   25.0

BEGIN LAYER_RC
  METAL M1      0.100  0.100    0.16000    0.07000   0.08000   3.0000e-03   5.0000e-06   0.01000
  METAL M2      0.100  0.100    0.07000       open   0.06000   2.0000e-03   1.0000e-06  -0.00500
  VIA   V1      M1     M2       2.00000    0.02000   1.0000e-03   0.0000e+00
END LAYER_RC

BEGIN PREROUTE_CAP_TABLE
  LAYER M1
    OPEN   0.100  0.100   0.020   0.000   0.000   0.050
    OPEN   0.100    inf   0.060   0.000   0.000   0.000
    BOTH   0.100  0.100   0.000   0.030   0.030   0.035
    BOTH   0.100    inf   0.000   0.055   0.055   0.000
  END LAYER
  LAYER M2
    OPEN   0.100  0.100   0.015   0.000   0.000   0.045
    OPEN   0.100    inf   0.050   0.000   0.000   0.000
    BELOW  0.100  0.100   0.000   0.035   0.000   0.030
    BELOW  0.100    inf   0.000   0.060   0.000   0.000
  END LAYER
END PREROUTE_CAP_TABLE
)";

void testVersionlessNineColOpenCapTabEtchParity() {
  CapTable3DModel model;
  std::string err;
  check(model.parseFromString(kSyntheticNineColOpenCapTab, &err),
        ("versionless 9-col OPEN_CAPTAB parseFromString must succeed: " + err).c_str());
  check(model.isVersionlessNineColOpenCapTab(),
        "versionless 9-col OPEN_CAPTAB must report isVersionlessNineColOpenCapTab() == true");
  check(model.numCapTableLayers() == 2u, "9-col fixture must parse 2 metal layers");
  check(approx(model.capTableLayers()[0].r_etch_um, 0.010, 1e-12),
        "M1 positive r_etch_um must parse accurately");
  check(approx(model.capTableLayers()[1].r_etch_um, -0.005, 1e-12),
        "M2 negative r_etch_um must parse accurately");

  std::vector<LayerGeometry> geom = {
      {"M1", 0.100, 0.200, true},
      {"M2", 0.100, 0.200, false},
  };
  model.bindLayerGeometry(geom);
  // M1: W_eff = 0.100 - 2*0.010 = 0.080 um -> R = 0.080 / 0.080 * 1e6 = 1.0e6 Ohm/m at 25C
  check(approx(model.layerResOhmPerM(0), (0.080 / 0.080) * 1e6, 1.0),
        "M1 default layerResOhmPerM must honor positive r_etch_um");
  const double exp_m1_125 =
      (0.080 * (1.0 + 3.0e-3 * 100.0 + 5.0e-6 * 10000.0) / 0.080) * 1e6;
  check(approx(model.layerResOhmPerM(0, 125.0), exp_m1_125, 1.0),
        "M1 125C layerResOhmPerM must match R_sq(T) / (W - 2*r_etch)");
  // M2: W_eff = 0.100 - 2*(-0.005) = 0.110 um -> R = 0.060 / 0.110 * 1e6 Ohm/m at 25C
  check(approx(model.layerResOhmPerM(1, 25.0), (0.060 / 0.110) * 1e6, 1.0),
        "M2 layerResOhmPerM must honor negative r_etch_um (wider effective width)");

  // Out-of-range r_etch_um (min_w - 2*r_etch <= 0) must fail cleanly.
  const char* kBadEtch = R"(
FORMAT   OPEN_CAPTAB
PROCESS  BAD_ETCH
TEMP_C   25.0
BEGIN LAYER_RC
  METAL M1 0.100 0.100 0.160 0.070 0.080 3.0e-3 5.0e-6 0.050
END LAYER_RC
BEGIN PREROUTE_CAP_TABLE
  LAYER M1
    OPEN 0.100 inf 0.050 0.0 0.0 0.0
  END LAYER
END PREROUTE_CAP_TABLE
)";
  CapTable3DModel bad;
  std::string bad_err;
  check(!bad.parseFromString(kBadEtch, &bad_err) && !bad.isLoaded() && !bad_err.empty(),
        "out-of-range r_etch_um (2*r_etch >= min_w) must be rejected cleanly");

  std::cout << "[PASS] CapTable3DModel versionless 9-col OPEN_CAPTAB r_etch_um parity\n";
}

}  // namespace

int main() {
  try {
    testParseAndShieldDerivation();
    testElectrostaticPhysicsAndGridIntegration();
    testDrawnWidthTemperatureResistance();
    testOpenCapTab10ParsingAndPhysics();
    testVersionlessNineColOpenCapTabEtchParity();
    std::cout << "ALL test_captbl_3d_model PASSED\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
