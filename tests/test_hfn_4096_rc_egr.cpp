// SPDX-License-Identifier: MIT
// Regression & Scaling Suite for 3-Layer Ultra-High-Fanout (> 4096) Handling:
//   1. Depth-2 bounded star RC on a 50,000-pin signal net (< 10 ms build, max depth == 2,
//      exact HPWL total wire capacitance, positive trunk/branch resistance, and faithful
//      cap/slew/fanout DRV reporting under live OpenSTA).
//   2. Bit-identical zero-perturbation check on <= 4096-pin nets (FO=4 and FO=32) comparing
//      default max_detailed_rc_fanout=4096 vs disabled max_detailed_rc_fanout=0.
//   3. End-to-end EarlyExactEgrScope + ExactEgr > 4096 exclusion + post-split <= 32-pin
//      subnet automatic 3D global routing and RC extraction.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "PlaceoptSession.h"
#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/flows/unified_flow_types.hpp"
#include "ieco/eco_session.hpp"

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("test_hfn_4096_rc_egr failed: " + msg);
}

double elapsedMs(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void writeText(const fs::path& p, const std::string& content) {
  std::ofstream out(p);
  check(static_cast<bool>(out), "failed to write " + p.string());
  out << content;
}

const char* kTechLef4Layer = R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
SITE core
  CLASS CORE ;
  SYMMETRY Y ;
  SIZE 0.200 BY 1.000 ;
END core
LAYER M1
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 0.200 ;
  WIDTH 0.100 ;
  SPACING 0.100 ;
  RESISTANCE RPERSQ 0.5 ;
  CAPACITANCE CPERSQDIST 0.0002 ;
  EDGECAPACITANCE 0.00005 ;
END M1
LAYER V1
  TYPE CUT ;
  RESISTANCE 5.0 ;
END V1
LAYER M2
  TYPE ROUTING ;
  DIRECTION VERTICAL ;
  PITCH 0.200 ;
  WIDTH 0.100 ;
  SPACING 0.100 ;
  RESISTANCE RPERSQ 0.4 ;
  CAPACITANCE CPERSQDIST 0.00018 ;
  EDGECAPACITANCE 0.00004 ;
END M2
LAYER V2
  TYPE CUT ;
  RESISTANCE 5.0 ;
END V2
LAYER M3
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 0.200 ;
  WIDTH 0.100 ;
  SPACING 0.100 ;
  RESISTANCE RPERSQ 0.35 ;
  CAPACITANCE CPERSQDIST 0.00016 ;
  EDGECAPACITANCE 0.00004 ;
END M3
LAYER V3
  TYPE CUT ;
  RESISTANCE 4.0 ;
END V3
LAYER M4
  TYPE ROUTING ;
  DIRECTION VERTICAL ;
  PITCH 0.400 ;
  WIDTH 0.200 ;
  SPACING 0.200 ;
  RESISTANCE RPERSQ 0.25 ;
  CAPACITANCE CPERSQDIST 0.00014 ;
  EDGECAPACITANCE 0.00003 ;
END M4
END LIBRARY
)LEF";

const char* kCellLef = R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;

MACRO BUFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END END Y
END BUFX1

MACRO DFFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END D
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.40 0.4 0.50 0.6 ; END END CK
  PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.40 0.4 1.50 0.6 ; END END Q
END DFFX1

END LIBRARY
)LEF";

const char* kSimpleLib = R"LIB(library (hfn4096_lib) {
  delay_model : table_lookup;
  time_unit : "1ps";
  voltage_unit : "1V";
  current_unit : "1mA";
  capacitive_load_unit (1, pf);
  pulling_resistance_unit : "1kohm";
  slew_derate_from_library : 1.0;
  slew_lower_threshold_pct_rise : 20.0;
  slew_upper_threshold_pct_rise : 80.0;
  slew_lower_threshold_pct_fall : 20.0;
  slew_upper_threshold_pct_fall : 80.0;
  input_threshold_pct_rise : 50.0;
  input_threshold_pct_fall : 50.0;
  output_threshold_pct_rise : 50.0;
  output_threshold_pct_fall : 50.0;
  default_fanout_load : 1.0;
  default_max_fanout : 32.0;
  default_max_transition : 200.0;
  lu_table_template (lut_2x2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("10.0, 200.0");
    index_2 ("0.001, 0.050");
  }
  lu_table_template (chk_2x2) {
    variable_1 : constrained_pin_transition;
    variable_2 : related_pin_transition;
    index_1 ("10.0, 200.0");
    index_2 ("10.0, 200.0");
  }
  cell (BUFX1) {
    area : 0.4;
    cell_leakage_power : 1.0;
    pin (A) { direction : input; capacitance : 0.002; max_transition : 200.0; }
    pin (Y) {
      direction : output;
      function : "A";
      max_capacitance : 0.100;
      max_fanout : 32.0;
      max_transition : 200.0;
      timing () {
        related_pin : "A";
        timing_sense : positive_unate;
        timing_type : combinational;
        cell_rise (lut_2x2) { values ("20.0, 120.0", "35.0, 150.0"); }
        cell_fall (lut_2x2) { values ("18.0, 110.0", "32.0, 140.0"); }
        rise_transition (lut_2x2) { values ("12.0, 90.0", "22.0, 115.0"); }
        fall_transition (lut_2x2) { values ("11.0, 85.0", "20.0, 110.0"); }
      }
    }
  }
  cell (DFFX1) {
    area : 1.6;
    cell_leakage_power : 2.0;
    ff (IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin (CK) { direction : input; clock : true; capacitance : 0.002; }
    pin (D) {
      direction : input;
      capacitance : 0.002;
      timing () {
        related_pin : "CK";
        timing_type : setup_rising;
        rise_constraint (chk_2x2) { values ("10.0, 10.0", "10.0, 10.0"); }
        fall_constraint (chk_2x2) { values ("10.0, 10.0", "10.0, 10.0"); }
      }
      timing () {
        related_pin : "CK";
        timing_type : hold_rising;
        rise_constraint (chk_2x2) { values ("2.0, 2.0", "2.0, 2.0"); }
        fall_constraint (chk_2x2) { values ("2.0, 2.0", "2.0, 2.0"); }
      }
    }
    pin (Q) {
      direction : output;
      function : "IQ";
      max_capacitance : 0.100;
      timing () {
        related_pin : "CK";
        timing_type : rising_edge;
        cell_rise (lut_2x2) { values ("30.0, 130.0", "40.0, 150.0"); }
        cell_fall (lut_2x2) { values ("28.0, 125.0", "38.0, 145.0"); }
        rise_transition (lut_2x2) { values ("14.0, 80.0", "22.0, 100.0"); }
        fall_transition (lut_2x2) { values ("13.0, 75.0", "20.0, 95.0"); }
      }
    }
  }
}
)LIB";

int maxTreeDepth(const ieco::NetRcTree& tree) {
  const size_t n = tree.node_pins.size();
  if (n == 0) return -1;
  std::vector<std::vector<uint32_t>> adj(n);
  for (const auto& seg : tree.segments) {
    if (seg.u < n && seg.v < n) {
      adj[seg.u].push_back(seg.v);
      adj[seg.v].push_back(seg.u);
    }
  }
  std::vector<int> depth(n, -1);
  std::queue<uint32_t> q;
  depth[0] = 0;
  q.push(0);
  int max_d = 0;
  while (!q.empty()) {
    const uint32_t u = q.front();
    q.pop();
    max_d = std::max(max_d, depth[u]);
    for (uint32_t v : adj[u]) {
      if (depth[v] < 0) {
        depth[v] = depth[u] + 1;
        q.push(v);
      }
    }
  }
  for (size_t i = 0; i < n; ++i) {
    check(depth[i] >= 0, "depth-2 star RC tree must be fully connected");
  }
  return max_d;
}

bool rcTreesBitIdentical(const ieco::NetRcTree& a, const ieco::NetRcTree& b) {
  if (a.net != b.net || a.node_pins != b.node_pins || a.node_cap_f != b.node_cap_f ||
      a.segments.size() != b.segments.size()) {
    return false;
  }
  for (size_t i = 0; i < a.segments.size(); ++i) {
    const auto& sa = a.segments[i];
    const auto& sb = b.segments[i];
    if (sa.u != sb.u || sa.v != sb.v || sa.resistance_ohm != sb.resistance_ohm ||
        sa.capacitance_f != sb.capacitance_f) {
      return false;
    }
  }
  return true;
}

void runTest() {
  constexpr int kMegaSinks = 50000;
  constexpr int kNorm4Sinks = 4;
  constexpr int kNorm32Sinks = 32;

  const fs::path tmp =
      fs::temp_directory_path() / ("ecc_hfn_4096_rc_egr_" + std::to_string(::getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);
  writeText(tmp / "tech.lef", kTechLef4Layer);
  writeText(tmp / "cell.lef", kCellLef);
  writeText(tmp / "lib.lib", kSimpleLib);

  // Core die: 520um x 280um, 250 rows of 2500 sites (200 dbu step, 1000 dbu row height).
  const int total_comps = 3 + kMegaSinks + 1 + kNorm4Sinks + 1 + kNorm32Sinks + 1;
  std::string def;
  def.reserve(static_cast<size_t>(total_comps) * 72u);
  def += "VERSION 5.8 ;\nDIVIDERCHAR \"/\" ;\nBUSBITCHARS \"[]\" ;\n"
         "DESIGN hfn4096_test ;\nUNITS DISTANCE MICRONS 1000 ;\n"
         "DIEAREA ( 0 0 ) ( 520000 280000 ) ;\n";
  for (int r = 0; r < 250; ++r) {
    def += "ROW ROW_" + std::to_string(r) + " core 4000 " + std::to_string(4000 + r * 1000) +
           " N DO 2500 BY 1 STEP 200 0 ;\n";
  }
  def += "TRACKS X 100 DO 2599 STEP 200 LAYER M2 ;\n"
         "TRACKS Y 100 DO 1399 STEP 200 LAYER M1 ;\n"
         "TRACKS Y 100 DO 1399 STEP 200 LAYER M3 ;\n"
         "TRACKS X 200 DO 1299 STEP 400 LAYER M4 ;\n";
  def += "COMPONENTS " + std::to_string(total_comps) + " ;\n";
  def += "  - ff_src DFFX1 + PLACED ( 4000 4000 ) N ;\n"
         "  - u_mega_drv BUFX1 + PLACED ( 8000 4000 ) N ;\n"
         "  - ff_cap DFFX1 + PLACED ( 20000 4000 ) N ;\n"
         "  - u_norm4_drv BUFX1 + PLACED ( 12000 6000 ) N ;\n"
         "  - u_norm32_drv BUFX1 + PLACED ( 12000 10000 ) N ;\n"
         "  - u_split_drv BUFX1 + PLACED ( 16000 6000 ) N ;\n";

  // 4 sinks for normal FO=4 net
  for (int i = 0; i < kNorm4Sinks; ++i) {
    def += "  - u_n4_" + std::to_string(i) + " BUFX1 + PLACED ( " +
           std::to_string(24000 + i * 16000) + " " + std::to_string(6000 + i * 2000) + " ) N ;\n";
  }
  // 32 sinks for normal FO=32 net
  for (int i = 0; i < kNorm32Sinks; ++i) {
    def += "  - u_n32_" + std::to_string(i) + " BUFX1 + PLACED ( " +
           std::to_string(24000 + (i % 8) * 14000) + " " +
           std::to_string(12000 + (i / 8) * 3000) + " ) N ;\n";
  }
  // 50,000 sinks for mega-broadcast net across rows 24..223 (250 per row, 1800 dbu spacing)
  for (int i = 0; i < kMegaSinks; ++i) {
    const int row = 24 + (i / 250);
    const int col = i % 250;
    const int x = 8000 + col * 1800;
    const int y = 4000 + row * 1000;
    def += "  - u_ms_" + std::to_string(i) + " BUFX1 + PLACED ( " + std::to_string(x) + " " +
           std::to_string(y) + " ) N ;\n";
  }
  def += "END COMPONENTS\nPINS 1 ;\n"
         "  - clk + NET clk + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 4000 ) N ;\n"
         "END PINS\n";

  def += "NETS 7 ;\n"
         "  - clk ( PIN clk ) ( ff_src CK ) ( ff_cap CK ) + USE CLOCK ;\n"
         "  - q_src ( ff_src Q ) ( u_mega_drv A ) ( u_norm4_drv A ) ( u_norm32_drv A ) ( u_split_drv A ) ;\n"
         "  - n_mega_out0 ( u_ms_0 Y ) ( ff_cap D ) ;\n"
         "  - n_norm_4 ( u_norm4_drv Y )";
  for (int i = 0; i < kNorm4Sinks; ++i) def += " ( u_n4_" + std::to_string(i) + " A )";
  def += " ;\n  - n_norm_32 ( u_norm32_drv Y )";
  for (int i = 0; i < kNorm32Sinks; ++i) def += " ( u_n32_" + std::to_string(i) + " A )";
  def += " ;\n  - n_split_seed ( u_split_drv Y ) ;\n"
         "  - n_mega_50k ( u_mega_drv Y )";
  for (int i = 0; i < kMegaSinks; ++i) def += " ( u_ms_" + std::to_string(i) + " A )";
  def += " ;\nEND NETS\nEND DESIGN\n";

  writeText(tmp / "design.def", def);
  writeText(tmp / "design.sdc", "create_clock -name clk -period 1000 [get_ports clk]\n");

  check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
  check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
  check(ecc_placeopt_native::readDef(tmp / "design.def"), "readDef failed");

  ieco::EcoSession sess;
  check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
  ieco::OpenStaAttachConfig ocfg;
  ocfg.max_lib_paths = {(tmp / "lib.lib").string()};
  ocfg.sdc_path = (tmp / "design.sdc").string();
  ocfg.thread_count = 1;
  check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

  auto& dv = sess.design();
  auto& tv = sess.timing();

  const ieco::NetId n_mega = dv.findNet("n_mega_50k");
  const ieco::NetId n_norm4 = dv.findNet("n_norm_4");
  const ieco::NetId n_norm32 = dv.findNet("n_norm_32");
  check(n_mega != ieco::kInvalidId && n_norm4 != ieco::kInvalidId && n_norm32 != ieco::kInvalidId,
        "net lookup failed");

  // 1) Bit-identical check on <= 4096 nets: default (4096) vs disabled (0).
  ecc_placeopt::analysis::ParasiticEstimatorOptions opts_default;
  check(opts_default.max_detailed_rc_fanout == 4096u,
        "ParasiticEstimatorOptions::max_detailed_rc_fanout must default to 4096");
  ecc_placeopt::analysis::ParasiticEstimatorOptions opts_disabled;
  opts_disabled.max_detailed_rc_fanout = 0u;

  ecc_placeopt::analysis::ParasiticEstimator est_default(dv, tv, nullptr, opts_default);
  ecc_placeopt::analysis::ParasiticEstimator est_disabled(dv, tv, nullptr, opts_disabled);

  check(est_disabled.estimateNetPlacementRc(n_norm4), "disabled estimate n_norm4 failed");
  check(est_disabled.estimateNetPlacementRc(n_norm32), "disabled estimate n_norm32 failed");
  const auto ref_n4 = est_disabled.snapshotNetRc(n_norm4).tree;
  const auto ref_n32 = est_disabled.snapshotNetRc(n_norm32).tree;

  check(est_default.estimateNetPlacementRc(n_norm4), "default estimate n_norm4 failed");
  check(est_default.estimateNetPlacementRc(n_norm32), "default estimate n_norm32 failed");
  const auto got_n4 = est_default.snapshotNetRc(n_norm4).tree;
  const auto got_n32 = est_default.snapshotNetRc(n_norm32).tree;

  check(rcTreesBitIdentical(ref_n4, got_n4), "FO=4 net RC must be bit-identical");
  check(rcTreesBitIdentical(ref_n32, got_n32), "FO=32 net RC must be bit-identical");

  // 2) 50,000-pin net depth-2 star RC: < 10 ms build, max depth == 2, exact HPWL wire C,
  //    positive R, and faithful cap/slew/fanout DRV reporting in OpenSTA!
  const auto t_rc0 = Clock::now();
  check(est_default.estimateNetPlacementRc(n_mega), "50k-pin estimateNetPlacementRc failed");
  const double build_ms = elapsedMs(t_rc0);
  check(build_ms < 10.0,
        "50k-pin depth-2 star RC took " + std::to_string(build_ms) + " ms (budget < 10 ms)");

  const auto mega_snap = est_default.snapshotNetRc(n_mega);
  check(mega_snap.had_rc, "50k-pin net must have cached RC");
  check(mega_snap.tree.node_pins.size() == static_cast<size_t>(kMegaSinks) + 2u,
        "50k-pin depth-2 star expected 50002 nodes (driver + hub + 50000 sinks)");
  check(mega_snap.tree.segments.size() == static_cast<size_t>(kMegaSinks) + 1u,
        "50k-pin depth-2 star expected 50001 segments");
  check(maxTreeDepth(mega_snap.tree) == 2, "50k-pin bounded star RC must have max depth == 2");

  // Verify exact total wire capacitance equals HPWL * effectiveSignalCapFPerM().
  int32_t min_x = std::numeric_limits<int32_t>::max();
  int32_t min_y = std::numeric_limits<int32_t>::max();
  int32_t max_x = std::numeric_limits<int32_t>::min();
  int32_t max_y = std::numeric_limits<int32_t>::min();
  for (ieco::PinId pid : dv.netPins(n_mega)) {
    const auto p = dv.pinLocation(pid);
    min_x = std::min(min_x, p.x);
    min_y = std::min(min_y, p.y);
    max_x = std::max(max_x, p.x);
    max_y = std::max(max_y, p.y);
  }
  const double dbu_to_m = 1e-6 / static_cast<double>(dv.dbuPerMicron());
  const double dx_m = static_cast<double>(max_x - min_x) * dbu_to_m;
  const double dy_m = static_cast<double>(max_y - min_y) * dbu_to_m;
  const double hpwl_m = dx_m + dy_m;
  const double steiner_len_m =
      hpwl_m + 0.76 * std::sqrt(static_cast<double>(kMegaSinks) * dx_m * dy_m);
  const double expected_wire_c = steiner_len_m * est_default.effectiveSignalCapFPerM();
  double actual_wire_c = 0.0;
  for (const auto& seg : mega_snap.tree.segments) {
    check(seg.resistance_ohm > 0.0, "bounded star segment must have positive resistance");
    actual_wire_c += seg.capacitance_f;
  }
  for (double nc : mega_snap.tree.node_cap_f) actual_wire_c += nc;
  check(actual_wire_c >= hpwl_m * est_default.effectiveSignalCapFPerM() &&
            std::abs(actual_wire_c - expected_wire_c) <= expected_wire_c * 1e-9 + 1e-24,
        "50k-pin depth-2 star total wire cap must match 2D Steiner wirelength * C_per_m");

  const auto t_sta0 = Clock::now();
  tv.updateIncremental();
  const double sta_ms = elapsedMs(t_sta0);
  const ieco::PinId mega_drv = dv.netDriverPin(n_mega);
  check(mega_drv != ieco::kInvalidId, "n_mega_50k driver pin lookup failed");
  const float tot_cap = tv.netTotalCap(n_mega, ieco::CornerMode::kLate);
  // 50,000 sinks * 2 fF = 100 pF pin cap + wire cap >> 0.1 pF max_capacitance.
  check(tot_cap > static_cast<float>(expected_wire_c + 50000.0 * 1.5e-15),
        "OpenSTA netTotalCap on 50k-pin net must include wire + sink pin cap");
  const float max_cap_lim = tv.pinMaxCapLimit(mega_drv);
  const float max_fo_lim = tv.pinMaxFanoutLimit(mega_drv);
  const auto gm = tv.globalMetrics();
  check(max_cap_lim > 0.0f && tot_cap > max_cap_lim && gm.cap_violations > 0u,
        "50k-pin net must trigger max_capacitance violation for HFN synthesis");
  check(max_fo_lim > 0.0f && static_cast<float>(kMegaSinks) > max_fo_lim &&
            gm.fanout_violations > 0u,
        "50k-pin net must trigger max_fanout violation for HFN synthesis");
  check(gm.slew_violations > 0u,
        "50k-pin net must trigger max_transition/slew violation for HFN synthesis");

  // 3) End-to-end EarlyExactEgrScope + ExactEgr >4096 exclusion + GR depth-2 star RC
  //    + post-split <=32-pin subnet automatic 3D routing!
  ecc_placeopt::flows::UnifiedFlowConfig flow_cfg;
  flow_cfg.use_exact_egr = true;
  flow_cfg.enable_early_exact_egr = true;
  flow_cfg.min_route_layer = 1;
  flow_cfg.max_route_layer = 3;
  flow_cfg.opensta_config.thread_count = 2;

  const auto t_egr0 = Clock::now();
  {
    ecc_placeopt::flows::EarlyExactEgrScope egr_scope(
        sess, est_default, flow_cfg, /*route_clock_nets=*/false, "test_pre_hfn");
    const double egr_attach_ms = elapsedMs(t_egr0);
    check(egr_scope.active() && sess.routing().isAttached() && sess.routing().isUsingExactEgr(),
          "EarlyExactEgrScope must attach ExactEgr on 4-layer design");
    check(!sess.routing().netRouteTree(n_mega).valid(),
          "ExactEgr must exclude 50k-pin signal net instead of routing a 50k L1-MST");
    check(sess.routing().netRouteTree(n_norm4).valid() &&
              sess.routing().netRouteTree(n_norm32).valid(),
          "ExactEgr must route <= 4096 signal nets normally in 3D");

    // Even though ExactEgr excluded n_mega, ParasiticEstimator must still give it depth-2 star RC!
    const auto t_gr_rc0 = Clock::now();
    check(est_default.estimateNetGlobalRouteRc(n_mega),
          "estimateNetGlobalRouteRc must build depth-2 star RC for excluded 50k-pin net");
    const double gr_rc_ms = elapsedMs(t_gr_rc0);
    check(gr_rc_ms < 10.0, "50k-pin GR depth-2 star RC must run in < 10 ms");
    check(maxTreeDepth(est_default.snapshotNetRc(n_mega).tree) == 2,
          "50k-pin GR RC must stay depth == 2");

    const auto t_trial0 = Clock::now();
    check(est_default.estimateNetTrialGlobalRouteRc(n_mega),
          "estimateNetTrialGlobalRouteRc must build depth-2 star RC for 50k-pin net");
    const double trial_ms = elapsedMs(t_trial0);
    check(trial_ms < 10.0, "50k-pin trial GR RC must run in < 10 ms");

    // Simulate HFN splitting a 16-sink subnet out of the broadcast domain and verify
    // ExactEgr automatically routes the new <=32-pin subnet cleanly in 3D!
    const ieco::MasterId buf_m = dv.findMaster("BUFX1");
    check(buf_m != ieco::kInvalidId, "BUFX1 master lookup failed");
    const ieco::NetId n_sub = dv.createNet("n_hfn_post_split_sub16");
    check(n_sub != ieco::kInvalidId, "post-split createNet failed");
    const ieco::InstId sub_drv = dv.createInst("u_hfn_sub_drv", buf_m, {20000, 18000});
    check(sub_drv != ieco::kInvalidId, "post-split driver createInst failed");
    check(dv.connectPin(dv.findInstPin(sub_drv, "Y"), n_sub), "post-split drv connect failed");
    for (int k = 0; k < 16; ++k) {
      const ieco::InstId si = dv.createInst("u_hfn_sub_s" + std::to_string(k), buf_m,
                                            {24000 + k * 4000, 18000 + (k % 4) * 2000});
      check(si != ieco::kInvalidId, "post-split sink createInst failed");
      check(dv.connectPin(dv.findInstPin(si, "A"), n_sub), "post-split sink connect failed");
    }
    sess.routing().markDirtyNet(n_sub);
    check(sess.routing().updateDirtyNets(/*max_overflow_iters=*/2) >= 1u,
          "ExactEgr updateDirtyNets on post-split 16-sink subnet failed");
    check(sess.routing().netRouteTree(n_sub).valid(),
          "ExactEgr must automatically 3D-route post-split <= 32-pin subnet");
    check(est_default.estimateNetGlobalRouteRc(n_sub),
          "ParasiticEstimator must extract 3D GR RC on post-split subnet");

    std::cout << "[PASS] test_hfn_4096_rc_egr: 50k-pin star_rc=" << build_ms << " ms"
              << ", gr_rc=" << gr_rc_ms << " ms, trial_rc=" << trial_ms << " ms"
              << ", opensta_inc=" << sta_ms << " ms, early_egr_attach=" << egr_attach_ms
              << " ms, total_cap=" << (tot_cap * 1e12f) << " pF\n";
  }

  sess.flushAllAndDetach();
  std::error_code ec;
  fs::remove_all(tmp, ec);
}

}  // namespace

int main() {
  runTest();
  return 0;
}
