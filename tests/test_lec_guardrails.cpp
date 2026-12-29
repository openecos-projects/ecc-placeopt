// SPDX-License-Identifier: MIT
// Regression test suite for LEC equivalence safety guardrails:
//   - PO-PHYSYN-01: STA clock (timing.isClockNet/isClockPin), bidirectional kInout,
//                   and dont_touch guards across resynthesis & buffering passes.
//   - PO-PHYSYN-02: Multi-output ABC cone extraction convexity default + post-splice CEC.
//   - PO-PHYSYN-03: Boundary-safe post-splice buffer stripping in runWholeConeParetoResyn.
//   - PO-PHYSYN-05: Full RPN input-pin coverage check in cone extractors & PhyMap AIG.
//   - PO-T04:       Mixed-polarity parity verification & infeasible rejection in
//                   buildCompactHfnBufferPlan.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "PlaceoptSession.h"
#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/db/abc_bridge/abc_liberty_builder.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_extractor.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_splicer.hpp"
#include "ecc_placeopt/opt/buffering/gobi.hpp"
#include "ecc_placeopt/opt/buffering/van_ginneken.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/phymap/phymap_aig.hpp"
#include "ecc_placeopt/opt/repair/repeater_tree_opt.hpp"
#include "ecc_placeopt/opt/resyn/abc_resyn.hpp"
#include "ecc_placeopt/opt/resyn/and_or_path_restructurer.hpp"
#include "ecc_placeopt/opt/resyn/local_window_resyn.hpp"
#include "ecc_placeopt/opt/resyn/lowstack_cone_resyn.hpp"
#include "ieco/eco_session.hpp"

namespace {

namespace fs = std::filesystem;

void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("test_lec_guardrails failed: " + msg);
}

void writeText(const fs::path& p, const std::string& content) {
  std::ofstream out(p);
  check(static_cast<bool>(out), "failed to write " + p.string());
  out << content;
}

const char* kTechLef = R"LEF(VERSION 5.8 ;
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
  RESISTANCE RPERSQ 0.5 ;
  CAPACITANCE CPERSQDIST 0.0002 ;
  EDGECAPACITANCE 0.00005 ;
END M1
LAYER M2
  TYPE ROUTING ;
  DIRECTION VERTICAL ;
  PITCH 0.200 ;
  WIDTH 0.100 ;
  RESISTANCE RPERSQ 0.4 ;
  CAPACITANCE CPERSQDIST 0.00018 ;
  EDGECAPACITANCE 0.00004 ;
END M2
END LIBRARY
)LEF";

const char* kCellLef = R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;

MACRO BUFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.4 0.35 0.6 ; END END Y
END BUFX1

MACRO BUFX4
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.000 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.85 0.4 0.95 0.6 ; END END Y
END BUFX4

MACRO INVX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.4 0.35 0.6 ; END END Y
END INVX1

MACRO NAND2X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN B DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.20 0.4 0.30 0.6 ; END END B
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.45 0.4 0.55 0.6 ; END END Y
END NAND2X1

MACRO AND2X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN B DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.20 0.4 0.30 0.6 ; END END B
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.45 0.4 0.55 0.6 ; END END Y
END AND2X1

MACRO ISO_AND2X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN B DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.20 0.4 0.30 0.6 ; END END B
  PIN EN DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.35 0.4 0.45 0.6 ; END END EN
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.65 0.4 0.75 0.6 ; END END Y
END ISO_AND2X1

MACRO DFFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END D
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.40 0.4 0.50 0.6 ; END END CK
  PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.40 0.4 1.50 0.6 ; END END Q
END DFFX1

END LIBRARY
)LEF";

std::string makeLiberty(bool include_inv) {
  auto twoInCell = [](const std::string& name, const std::string& func, const std::string& sense,
                      const std::string& extra_pin) {
    auto pinTiming = [&](const std::string& rp) {
      return "      timing () { related_pin : \"" + rp + "\"; timing_sense : " + sense +
             "; timing_type : combinational;\n"
             "        cell_rise (lut_2x2) { values (\"35.0, 75.0\", \"45.0, 90.0\"); }\n"
             "        cell_fall (lut_2x2) { values (\"34.0, 72.0\", \"44.0, 86.0\"); }\n"
             "        rise_transition (lut_2x2) { values (\"18.0, 70.0\", \"28.0, 90.0\"); }\n"
             "        fall_transition (lut_2x2) { values (\"17.0, 66.0\", \"26.0, 86.0\"); }\n"
             "      }\n";
    };
    return "  cell (" + name + ") {\n"
           "    area : 0.60; cell_leakage_power : 12.0;\n"
           "    pin (A) { direction : input; capacitance : 0.004; max_transition : 300.0; }\n"
           "    pin (B) { direction : input; capacitance : 0.004; max_transition : 300.0; }\n" +
           extra_pin +
           "    pin (Y) { direction : output; function : \"" + func +
           "\"; max_capacitance : 0.250; max_transition : 300.0;\n" +
           pinTiming("A") + pinTiming("B") + "    }\n  }\n";
  };

  std::string lib =
      "library (lec_guard_lib) {\n"
      "  delay_model : table_lookup;\n"
      "  time_unit : \"1ps\";\n"
      "  voltage_unit : \"1V\";\n"
      "  current_unit : \"1mA\";\n"
      "  pulling_resistance_unit : \"1kohm\";\n"
      "  capacitive_load_unit (1, pf);\n"
      "  leakage_power_unit : \"1nW\";\n"
      "  nom_process : 1.0; nom_temperature : 25.0; nom_voltage : 1.2;\n"
      "  slew_lower_threshold_pct_rise : 20.0; slew_upper_threshold_pct_rise : 80.0;\n"
      "  slew_lower_threshold_pct_fall : 20.0; slew_upper_threshold_pct_fall : 80.0;\n"
      "  input_threshold_pct_rise : 50.0; input_threshold_pct_fall : 50.0;\n"
      "  output_threshold_pct_rise : 50.0; output_threshold_pct_fall : 50.0;\n"
      "  lu_table_template (lut_2x2) {\n"
      "    variable_1 : input_net_transition; variable_2 : total_output_net_capacitance;\n"
      "    index_1 (\"10.0, 100.0\"); index_2 (\"0.001, 0.050\");\n"
      "  }\n"
      "  lu_table_template (chk_2x2) {\n"
      "    variable_1 : related_pin_transition; variable_2 : constrained_pin_transition;\n"
      "    index_1 (\"10.0, 100.0\"); index_2 (\"10.0, 100.0\");\n"
      "  }\n"
      "  cell (BUFX1) {\n"
      "    area : 0.40; cell_leakage_power : 10.0;\n"
      "    pin (A) { direction : input; capacitance : 0.004; max_transition : 300.0; }\n"
      "    pin (Y) { direction : output; function : \"A\"; max_capacitance : 0.250; max_transition : 300.0;\n"
      "      timing () { related_pin : \"A\"; timing_sense : positive_unate; timing_type : combinational;\n"
      "        cell_rise (lut_2x2) { values (\"80.0, 160.0\", \"100.0, 190.0\"); }\n"
      "        cell_fall (lut_2x2) { values (\"78.0, 156.0\", \"98.0, 186.0\"); }\n"
      "        rise_transition (lut_2x2) { values (\"20.0, 80.0\", \"30.0, 100.0\"); }\n"
      "        fall_transition (lut_2x2) { values (\"19.0, 76.0\", \"28.0, 96.0\"); }\n"
      "      }\n"
      "    }\n"
      "  }\n"
      "  cell (BUFX4) {\n"
      "    area : 1.00; cell_leakage_power : 30.0;\n"
      "    pin (A) { direction : input; capacitance : 0.008; max_transition : 300.0; }\n"
      "    pin (Y) { direction : output; function : \"A\"; max_capacitance : 0.500; max_transition : 300.0;\n"
      "      timing () { related_pin : \"A\"; timing_sense : positive_unate; timing_type : combinational;\n"
      "        cell_rise (lut_2x2) { values (\"24.0, 48.0\", \"30.0, 62.0\"); }\n"
      "        cell_fall (lut_2x2) { values (\"23.0, 46.0\", \"29.0, 60.0\"); }\n"
      "        rise_transition (lut_2x2) { values (\"12.0, 35.0\", \"18.0, 48.0\"); }\n"
      "        fall_transition (lut_2x2) { values (\"11.0, 33.0\", \"17.0, 46.0\"); }\n"
      "      }\n"
      "    }\n"
      "  }\n";
  if (include_inv) {
    lib +=
        "  cell (INVX1) {\n"
        "    area : 0.40; cell_leakage_power : 8.0;\n"
        "    pin (A) { direction : input; capacitance : 0.003; max_transition : 300.0; }\n"
        "    pin (Y) { direction : output; function : \"!A\"; max_capacitance : 0.250; max_transition : 300.0;\n"
        "      timing () { related_pin : \"A\"; timing_sense : negative_unate; timing_type : combinational;\n"
        "        cell_rise (lut_2x2) { values (\"26.0, 64.0\", \"36.0, 82.0\"); }\n"
        "        cell_fall (lut_2x2) { values (\"25.0, 62.0\", \"34.0, 78.0\"); }\n"
        "        rise_transition (lut_2x2) { values (\"16.0, 60.0\", \"24.0, 80.0\"); }\n"
        "        fall_transition (lut_2x2) { values (\"15.0, 58.0\", \"22.0, 76.0\"); }\n"
        "      }\n"
        "    }\n"
        "  }\n";
  }
  lib += twoInCell("NAND2X1", "!(A & B)", "negative_unate", "");
  lib += twoInCell("AND2X1", "(A & B)", "positive_unate", "");
  // Partial-RPN master: connected signal input EN is intentionally absent from Y's function "(A & B)".
  lib += twoInCell(
      "ISO_AND2X1", "(A & B)", "positive_unate",
      "    pin (EN) { direction : input; capacitance : 0.004; max_transition : 300.0; }\n");
  lib +=
      "  cell (DFFX1) {\n"
      "    area : 1.60; cell_leakage_power : 40.0;\n"
      "    ff (IQ, IQN) { clocked_on : \"CK\"; next_state : \"D\"; }\n"
      "    pin (CK) { direction : input; clock : true; capacitance : 0.006; max_transition : 300.0; }\n"
      "    pin (D) { direction : input; capacitance : 0.004; max_transition : 300.0;\n"
      "      timing () { related_pin : \"CK\"; timing_type : setup_rising;\n"
      "        rise_constraint (chk_2x2) { values (\"20.0, 25.0\", \"25.0, 30.0\"); }\n"
      "        fall_constraint (chk_2x2) { values (\"20.0, 25.0\", \"25.0, 30.0\"); }\n"
      "      }\n"
      "      timing () { related_pin : \"CK\"; timing_type : hold_rising;\n"
      "        rise_constraint (chk_2x2) { values (\"10.0, 12.0\", \"12.0, 14.0\"); }\n"
      "        fall_constraint (chk_2x2) { values (\"10.0, 12.0\", \"12.0, 14.0\"); }\n"
      "      }\n"
      "    }\n"
      "    pin (Q) { direction : output; function : \"IQ\"; max_capacitance : 0.250; max_transition : 300.0;\n"
      "      timing () { related_pin : \"CK\"; timing_type : rising_edge;\n"
      "        cell_rise (lut_2x2) { values (\"50.0, 90.0\", \"60.0, 110.0\"); }\n"
      "        cell_fall (lut_2x2) { values (\"48.0, 86.0\", \"58.0, 106.0\"); }\n"
      "        rise_transition (lut_2x2) { values (\"18.0, 55.0\", \"25.0, 70.0\"); }\n"
      "        fall_transition (lut_2x2) { values (\"17.0, 52.0\", \"24.0, 68.0\"); }\n"
      "      }\n"
      "    }\n"
      "  }\n"
      "}\n";
  return lib;
}

const char* kMainDef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 40000 20000 ) ;
ROW ROW_0 core 0 0 N DO 200 BY 1 STEP 200 0 ;
ROW ROW_1 core 0 1000 FS DO 200 BY 1 STEP 200 0 ;
ROW ROW_2 core 0 2000 N DO 200 BY 1 STEP 200 0 ;
ROW ROW_3 core 0 3000 FS DO 200 BY 1 STEP 200 0 ;
ROW ROW_4 core 0 4000 N DO 200 BY 1 STEP 200 0 ;
ROW ROW_5 core 0 5000 FS DO 200 BY 1 STEP 200 0 ;
ROW ROW_6 core 0 6000 N DO 200 BY 1 STEP 200 0 ;
ROW ROW_7 core 0 7000 FS DO 200 BY 1 STEP 200 0 ;
PINS 10 ;
  - clk + NET clk + DIRECTION INPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 500 ) N ;
  - din0 + NET din0 + DIRECTION INPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 1500 ) N ;
  - din1 + NET din1 + DIRECTION INPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2500 ) N ;
  - iso_en + NET iso_en + DIRECTION INPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 3500 ) N ;
  - bidir_io + NET bidir_io + DIRECTION INOUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 4500 ) N ;
  - dout_data + NET dout_data + DIRECTION OUTPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 39800 500 ) N ;
  - dout_nc + NET dout_nc + DIRECTION OUTPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 39800 1500 ) N ;
  - dout_iso + NET dout_iso + DIRECTION OUTPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 39800 2500 ) N ;
  - dout_pass + NET dout_pass + DIRECTION OUTPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 39800 3500 ) N ;
  - dout_dt + NET dout_dt + DIRECTION OUTPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 39800 4500 ) N ;
END PINS
COMPONENTS 19 ;
  - u_clk_buf BUFX1 + PLACED ( 2000 0 ) N ;
  - u_ff0 DFFX1 + PLACED ( 4000 0 ) N ;
  - u_ff1 DFFX1 + PLACED ( 4000 2000 ) N ;
  - u_d1 NAND2X1 + PLACED ( 8000 1000 ) N ;
  - u_d2 AND2X1 + PLACED ( 12000 1000 ) N ;
  - u_ff_data DFFX1 + PLACED ( 32000 1000 ) N ;
  - u_ra AND2X1 + PLACED ( 8000 3000 ) N ;
  - u_ext_fixed BUFX1 + FIXED ( 14000 3000 ) N ;
  - u_rb AND2X1 + PLACED ( 20000 3000 ) N ;
  - u_ff_nc DFFX1 + PLACED ( 32000 3000 ) N ;
  - u_iso ISO_AND2X1 + PLACED ( 10000 4000 ) N ;
  - u_ff_iso DFFX1 + PLACED ( 32000 4000 ) N ;
  - u_pass1 BUFX1 + PLACED ( 10000 5000 ) N ;
  - u_pass2 BUFX1 + PLACED ( 16000 5000 ) N ;
  - u_ff_pass DFFX1 + PLACED ( 32000 5000 ) N ;
  - u_dt1 AND2X1 + PLACED ( 10000 6000 ) N ;
  - u_dt2 BUFX1 + PLACED ( 16000 6000 ) N ;
  - u_ff_dt DFFX1 + PLACED ( 32000 6000 ) N ;
  - u_bidir_drv BUFX1 + PLACED ( 10000 7000 ) N ;
END COMPONENTS
NETS 24 ;
  - clk ( PIN clk ) ( u_clk_buf A ) + USE SIGNAL ;
  - clk_div ( u_clk_buf Y ) ( u_ff0 CK ) ( u_ff1 CK ) ( u_ff_data CK ) ( u_ff_nc CK ) ( u_ff_iso CK ) ( u_ff_pass CK ) ( u_ff_dt CK ) + USE SIGNAL ;
  - din0 ( PIN din0 ) ( u_ff0 D ) + USE SIGNAL ;
  - din1 ( PIN din1 ) ( u_ff1 D ) + USE SIGNAL ;
  - iso_en ( PIN iso_en ) ( u_iso EN ) + USE SIGNAL ;
  - bidir_io ( PIN bidir_io ) ( u_bidir_drv A ) + USE SIGNAL ;
  - n_io_buf ( u_bidir_drv Y ) + USE SIGNAL ;
  - q0 ( u_ff0 Q ) ( u_d1 A ) ( u_d2 B ) ( u_ra A ) ( u_iso A ) ( u_pass1 A ) ( u_dt1 A ) + USE SIGNAL ;
  - q1 ( u_ff1 Q ) ( u_d1 B ) ( u_ra B ) ( u_rb B ) ( u_iso B ) ( u_dt1 B ) + USE SIGNAL ;
  - n_d1 ( u_d1 Y ) ( u_d2 A ) + USE SIGNAL ;
  - n_d2 ( u_d2 Y ) ( u_ff_data D ) + USE SIGNAL ;
  - dout_data ( u_ff_data Q ) ( PIN dout_data ) + USE SIGNAL ;
  - n_ra ( u_ra Y ) ( u_ext_fixed A ) + USE SIGNAL ;
  - n_ext_f ( u_ext_fixed Y ) ( u_rb A ) + USE SIGNAL ;
  - n_rb ( u_rb Y ) ( u_ff_nc D ) + USE SIGNAL ;
  - dout_nc ( u_ff_nc Q ) ( PIN dout_nc ) + USE SIGNAL ;
  - n_iso_out ( u_iso Y ) ( u_ff_iso D ) + USE SIGNAL ;
  - dout_iso ( u_ff_iso Q ) ( PIN dout_iso ) + USE SIGNAL ;
  - n_p1 ( u_pass1 Y ) ( u_pass2 A ) + USE SIGNAL ;
  - n_p2 ( u_pass2 Y ) ( u_ff_pass D ) + USE SIGNAL ;
  - dout_pass ( u_ff_pass Q ) ( PIN dout_pass ) + USE SIGNAL ;
  - n_dt1 ( u_dt1 Y ) ( u_dt2 A ) + USE SIGNAL ;
  - n_dt2 ( u_dt2 Y ) ( u_ff_dt D ) + USE SIGNAL ;
  - dout_dt ( u_ff_dt Q ) ( PIN dout_dt ) + USE SIGNAL ;
END NETS
END DESIGN
)DEF";

const char* kSdc = R"SDC(create_clock -name clk -period 500 [get_ports clk]
set_input_delay 20 -clock clk [get_ports {din0 din1 iso_en bidir_io}]
set_output_delay 20 -clock clk [get_ports {dout_data dout_nc dout_iso dout_pass dout_dt}]
)SDC";

void verifyBufferTreePlanParity(const ieco::TimingView& tv,
                                const ieco::BufferTreePlan& plan,
                                const std::vector<ecc_placeopt::opt::ExtractedRepeaterTree::Leaf>& leaves) {
  std::unordered_map<ieco::PinId, bool> expected;
  for (const auto& lf : leaves) expected[lf.pin] = lf.inverted;

  std::vector<uint8_t> has_parent(plan.nodes.size(), 0u);
  for (const auto& n : plan.nodes) {
    for (size_t cid : n.children) {
      check(cid < plan.nodes.size() && !has_parent[cid], "invalid or multi-parent tree edge");
      has_parent[cid] = 1u;
    }
  }
  std::unordered_map<ieco::PinId, bool> actual;
  std::function<void(size_t, bool)> dfs = [&](size_t idx, bool parity) {
    const auto& n = plan.nodes[idx];
    const bool is_inv = tv.isMasterInverter(n.master);
    const bool is_buf = tv.isMasterBuffer(n.master);
    check(is_inv || is_buf, "tree node must be a verified buffer or inverter");
    const bool out_parity = is_inv ? !parity : parity;
    for (ieco::PinId lp : n.loads) {
      check(actual.emplace(lp, out_parity).second, "duplicate leaf in BufferTreePlan");
    }
    for (size_t cid : n.children) dfs(cid, out_parity);
  };
  for (size_t i = 0; i < plan.nodes.size(); ++i) {
    if (!has_parent[i]) dfs(i, false);
  }
  check(actual.size() == expected.size(),
        "BufferTreePlan must cover every leaf (got " + std::to_string(actual.size()) +
            ", expected " + std::to_string(expected.size()) + ")");
  for (const auto& [lp, want] : expected) {
    const auto it = actual.find(lp);
    check(it != actual.end() && it->second == want,
          "leaf inversion parity mismatch in BufferTreePlan");
  }
}

}  // namespace

int main() {
  try {
    const fs::path tmp =
        fs::temp_directory_path() / ("test_lec_guardrails_" + std::to_string(::getpid()));
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    const fs::path tech_lef = tmp / "tech.lef";
    const fs::path cell_lef = tmp / "cells.lef";
    const fs::path lib_full = tmp / "lib_full.lib";
    const fs::path lib_noinv = tmp / "lib_noinv.lib";
    const fs::path def_p = tmp / "top.def";
    const fs::path sdc_p = tmp / "top.sdc";

    writeText(tech_lef, kTechLef);
    writeText(cell_lef, kCellLef);
    writeText(lib_full, makeLiberty(/*include_inv=*/true));
    writeText(lib_noinv, makeLiberty(/*include_inv=*/false));
    writeText(def_p, kMainDef);
    writeText(sdc_p, kSdc);

    check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
    check(ecc_placeopt_native::initTechLef(tech_lef), "initTechLef failed");
    check(ecc_placeopt_native::initLef({cell_lef}), "initLef failed");
    check(ecc_placeopt_native::readDef(def_p), "readDef failed");

    // -------------------------------------------------------------------------
    // Main circuit session (full library including INVX1)
    // -------------------------------------------------------------------------
    {
      ieco::EcoSession sess;
      check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
      ieco::OpenStaAttachConfig ocfg;
      ocfg.max_lib_paths = {lib_full.string()};
      ocfg.min_lib_paths = {lib_full.string()};
      ocfg.sdc_path = sdc_p.string();
      ocfg.thread_count = 1;
      check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

      auto& dv = sess.design();
      auto& tv = sess.timing();

      ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
      parasitics.estimateAllPlacementRc();
      tv.updateIncremental();

      const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
      ecc_placeopt::opt::CellCandidates candidates;
      candidates.build(dv, tv);

      const ieco::NetId n_clk = dv.findNet("clk");
      const ieco::NetId n_clk_div = dv.findNet("clk_div");
      const ieco::NetId n_bidir = dv.findNet("bidir_io");
      const ieco::NetId n_dt1 = dv.findNet("n_dt1");
      const ieco::NetId n_d1 = dv.findNet("n_d1");
      check(n_clk != ieco::kInvalidId && n_clk_div != ieco::kInvalidId &&
                n_bidir != ieco::kInvalidId && n_dt1 != ieco::kInvalidId &&
                n_d1 != ieco::kInvalidId,
            "missing required nets");
      dv.setDontTouchNet(n_dt1, true);

      // -----------------------------------------------------------------------
      // Test 1 (PO-PHYSYN-01): STA clock, kInout, and dont_touch guards
      // -----------------------------------------------------------------------
      {
        using namespace ecc_placeopt::abc_bridge;
        // clk_div has DEF + USE SIGNAL (isClockNet(DEF) == false), yet OpenSTA knows it's a clock!
        check(!dv.isClockNet(n_clk_div), "DEF clk_div fixture must have + USE SIGNAL");
        check(tv.isClockNet(n_clk_div), "OpenSTA must classify clk_div as a clock net");
        check(isProtectedOrClockOrTristateNet(dv, tv, n_clk_div),
              "PO-PHYSYN-01: STA-only clock net clk_div must be protected");
        check(isProtectedOrClockOrTristateNet(dv, tv, n_bidir),
              "PO-PHYSYN-01: bidirectional kInout net bidir_io must be protected");
        check(isProtectedOrClockOrTristateNet(dv, tv, n_dt1),
              "PO-PHYSYN-01: dont_touch net n_dt1 must be protected");
        check(!isProtectedOrClockOrTristateNet(dv, tv, n_d1),
              "normal combinational net n_d1 must remain eligible");

        const ieco::InstId u_clk_buf = dv.findInst("u_clk_buf");
        const ieco::InstId u_bidir_drv = dv.findInst("u_bidir_drv");
        const ieco::InstId u_dt1 = dv.findInst("u_dt1");
        const ieco::InstId u_d2 = dv.findInst("u_d2");
        check(!collectCombinationalCone(dv, tv, {&u_clk_buf, 1}).valid(),
              "PO-PHYSYN-01: STA clock buffer u_clk_buf must be rejected by cone extractor");
        check(!collectCombinationalCone(dv, tv, {&u_bidir_drv, 1}).valid(),
              "PO-PHYSYN-01: kInout-connected gate u_bidir_drv must be rejected");
        check(!collectCombinationalCone(dv, tv, {&u_dt1, 1}).valid(),
              "PO-PHYSYN-01: dont_touch gate u_dt1 must be rejected");
        check(collectCombinationalCone(dv, tv, {&u_d2, 1}).valid(),
              "normal data cone u_d2 must remain extractable");

        // Buffering engines (VG / GOBI) must refuse STA-only clock, kInout, and dont_touch nets.
        const std::vector<ieco::NetId> guarded_nets = {n_clk, n_clk_div, n_bidir, n_dt1};
        for (ieco::NetId gn : guarded_nets) {
          const auto vg = ecc_placeopt::opt::solveDualPolarityVgForNet(
              gn, dv, tv, parasitics, scale, candidates);
          check(!vg.valid && vg.plan.nodes.empty(),
                "PO-PHYSYN-01: solveDualPolarityVgForNet must reject guarded net");
        }
        ecc_placeopt::opt::VgForestOptions vg_fopts;
        vg_fopts.prefer_cuda = false;
        const auto vgf = ecc_placeopt::opt::solveVgForest(
            guarded_nets, dv, tv, parasitics, scale, candidates, nullptr, vg_fopts);
        check(vgf.nets_collected == 0u,
              "PO-PHYSYN-01: solveVgForest must reject STA clock, kInout, and dont_touch nets");

        ecc_placeopt::opt::GobiOptions gobi_opts;
        gobi_opts.prefer_cuda = false;
        const auto gf = ecc_placeopt::opt::solveGobiForest(
            guarded_nets, dv, tv, parasitics, scale, candidates, nullptr, gobi_opts);
        check(gf.nets_collected == 0u && gf.plans.empty(),
              "PO-PHYSYN-01: solveGobiForest must reject STA clock, kInout, and dont_touch nets");
        std::cout << "[PASS] Test 1 (PO-PHYSYN-01): STA clock, kInout, and dont_touch guards\n";
      }

      // -----------------------------------------------------------------------
      // Test 2 (PO-PHYSYN-02): Default convexity enforcement prevents feedback loops
      // -----------------------------------------------------------------------
      {
        using namespace ecc_placeopt::abc_bridge;
        ConeExtractOptions default_opts;
        check(default_opts.require_convex_boundary,
              "PO-PHYSYN-02: ConeExtractOptions::require_convex_boundary must default to true");

        const ieco::InstId ra = dv.findInst("u_ra");
        const ieco::InstId rb = dv.findInst("u_rb");
        const std::vector<ieco::InstId> nc_seeds = {ra, rb};
        const ExtractedCone nc_cone = collectCombinationalCone(dv, tv, nc_seeds, default_opts);
        check(!nc_cone.valid(),
              "PO-PHYSYN-02: non-convex multi-output cone (u_ra -> u_ext_fixed -> u_rb) must be "
              "rejected by default");
        std::cout << "[PASS] Test 2 (PO-PHYSYN-02): multi-output convexity enforcement\n";
      }

      // -----------------------------------------------------------------------
      // Test 3 (PO-PHYSYN-03): Boundary PO buffer stripping contract
      // -----------------------------------------------------------------------
      {
        using namespace ecc_placeopt::abc_bridge;
        check(!stripInternalBuffer(/*interface_input=*/true, /*interface_output=*/false, 1u),
              "PO-PHYSYN-03: PI interface buffer must not be stripped");
        check(!stripInternalBuffer(/*interface_input=*/false, /*interface_output=*/true, 1u),
              "PO-PHYSYN-03: PO interface buffer must not be stripped");
        check(!stripInternalBuffer(/*interface_input=*/false, /*interface_output=*/false, 4u),
              "PO-PHYSYN-03: fanout>=4 buffer tree must not be stripped");
        check(stripInternalBuffer(/*interface_input=*/false, /*interface_output=*/false, 2u),
              "internal low-fanout identity buffer may be stripped");

        // Verify boundary PO net `n_p2` (driven by pass-through buffer chain u_pass1 -> u_pass2)
        // survives intact if resynthesized by runWholeConeParetoResyn or spliceConeIntoDesign.
        const ieco::NetId n_p2 = dv.findNet("n_p2");
        const ieco::InstId u_pass2 = dv.findInst("u_pass2");
        const auto pass_cone = collectCombinationalCone(dv, tv, {&u_pass2, 1});
        check(pass_cone.valid() &&
                  std::find(pass_cone.po_nets.begin(), pass_cone.po_nets.end(), n_p2) !=
                      pass_cone.po_nets.end(),
              "pass-through cone must have n_p2 as PO net");
        const auto genlib = buildGenlibFromIeco(dv, tv);
        ConeResynOptions ropts;
        ropts.verify_cec = true;
        ropts.max_area_ratio = 4.0;
        const auto rr = resynthesizeCone(dv, tv, genlib, pass_cone, ropts);
        check(rr.success && rr.cec_passed, "pass-through cone resynthesis must pass CEC");
        {
          ieco::EcoTransaction tx(dv);
          const auto edit = spliceConeIntoDesign(dv, pass_cone, rr.mapped_cone);
          check(edit.ok && dv.isNetAlive(n_p2) && dv.netDriverPin(n_p2) != ieco::kInvalidId,
                "PO-PHYSYN-03: boundary PO net n_p2 must remain alive and driven after splice");
          tx.rollback();
        }
        std::cout << "[PASS] Test 3 (PO-PHYSYN-03): boundary PO buffer preservation\n";
      }

      // -----------------------------------------------------------------------
      // Test 4 (PO-PHYSYN-05): Partial-RPN pin coverage check in extractors & PhyMap AIG
      // -----------------------------------------------------------------------
      {
        using namespace ecc_placeopt::abc_bridge;
        const ieco::InstId u_iso = dv.findInst("u_iso");
        const ieco::InstId u_d2 = dv.findInst("u_d2");
        const auto iso_rpn = tv.masterOutputFunction(dv.instMaster(u_iso), "Y");
        const auto d2_rpn = tv.masterOutputFunction(dv.instMaster(u_d2), "Y");
        check(!iso_rpn.empty(), "ISO_AND2X1 must expose non-empty output RPN '(A & B)'");
        check(!allConnectedInputsCoveredByRpn(dv, u_iso, iso_rpn),
              "PO-PHYSYN-05: ISO_AND2X1 with connected unreferenced EN pin must fail RPN coverage");
        check(allConnectedInputsCoveredByRpn(dv, u_d2, d2_rpn),
              "AND2X1 with all inputs in RPN must pass RPN coverage");

        check(!collectCombinationalCone(dv, tv, {&u_iso, 1}).valid(),
              "PO-PHYSYN-05: collectCombinationalCone must exclude partial-RPN cell u_iso");

        // Defense in depth: manually craft an ExtractedCone containing u_iso and verify BOTH
        // extractConeToAbcAigLocked AND buildPhyAigFromCone fail closed!
        ExtractedCone manual;
        manual.cone_insts = {u_iso};
        manual.pi_nets = {dv.findNet("q0"), dv.findNet("q1"), dv.findNet("iso_en")};
        manual.po_nets = {dv.findNet("n_iso_out")};
        for (size_t i = 0; i < manual.pi_nets.size(); ++i) {
          manual.pi_net_to_idx[manual.pi_nets[i]] = static_cast<uint32_t>(i);
        }
        manual.po_net_to_idx[manual.po_nets[0]] = 0u;

        {
          std::lock_guard<std::mutex> lk(abcGlobalMutex());
          ensureAbcStarted();
          abc::Abc_Ntk_t* ntk = extractConeToAbcAigLocked(dv, tv, manual);
          check(ntk == nullptr,
                "PO-PHYSYN-05: extractConeToAbcAigLocked must fail closed on partial-RPN gate");
        }
        {
          ecc_placeopt::phymap::PhyAig aig;
          std::string err;
          const bool ok = ecc_placeopt::phymap::buildPhyAigFromCone(dv, tv, manual, aig, &err);
          check(!ok, "PO-PHYSYN-05: buildPhyAigFromCone must fail closed on partial-RPN gate");
        }
        std::cout << "[PASS] Test 4 (PO-PHYSYN-05): partial-RPN input coverage guard\n";
      }

      // -----------------------------------------------------------------------
      // Test 5 (PO-T04): Mixed-polarity parity verification in buildCompactHfnBufferPlan
      // -----------------------------------------------------------------------
      {
        using ecc_placeopt::opt::ExtractedRepeaterTree;
        const ieco::NetId root_net = dv.findNet("q0");
        // Create 10 distinct synthetic leaf pin IDs (6 positive, 4 inverted).
        std::vector<ExtractedRepeaterTree::Leaf> mixed_leaves;
        for (uint32_t i = 0; i < 10u; ++i) {
          ExtractedRepeaterTree::Leaf lf;
          lf.pin = static_cast<ieco::PinId>(1000u + i);
          lf.loc = {static_cast<int32_t>(4000 + i * 2000), 2000};
          lf.cap_f = 4e-15f;
          lf.slack_s = -10e-12f;
          lf.inverted = (i >= 6u);
          mixed_leaves.push_back(lf);
        }

        const auto plan = ecc_placeopt::opt::buildCompactHfnBufferPlan(
            root_net, mixed_leaves, dv, tv, parasitics, scale, candidates,
            /*max_fanout_per_leaf_buf=*/4u);
        check(!plan.nodes.empty(),
              "PO-T04: mixed-polarity tree with inverters available must produce a valid plan");
        verifyBufferTreePlanParity(tv, plan, mixed_leaves);
        std::cout << "[PASS] Test 5a (PO-T04): mixed-polarity HFN plan preserves exact sink parity\n";
      }

    }

    // -------------------------------------------------------------------------
    // Test 5b (PO-T04): Inverter-free library must REJECT mixed-polarity HFN plan
    // -------------------------------------------------------------------------
    {
      ieco::EcoSession sess2;
      check(sess2.design().attachFromCurrentIdm(), "DesignView attach failed (noinv)");
      ieco::OpenStaAttachConfig ocfg2;
      ocfg2.max_lib_paths = {lib_noinv.string()};
      ocfg2.min_lib_paths = {lib_noinv.string()};
      ocfg2.sdc_path = sdc_p.string();
      ocfg2.thread_count = 1;
      check(sess2.timing().attachFromOpenSta(ocfg2), "OpenSTA attach failed (noinv)");

      auto& dv = sess2.design();
      auto& tv = sess2.timing();
      ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
      parasitics.estimateAllPlacementRc();
      tv.updateIncremental();

      const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
      ecc_placeopt::opt::CellCandidates candidates;
      candidates.build(dv, tv);
      bool any_inv = false;
      for (const auto& rep : candidates.repeaterCandidates(/*include_inverters=*/true)) {
        if (rep.is_inverter) any_inv = true;
      }
      check(!any_inv, "inverter-free library must have zero inverter candidates");

      const ieco::NetId root_net = dv.findNet("q0");
      std::vector<ecc_placeopt::opt::ExtractedRepeaterTree::Leaf> mixed_leaves;
      for (uint32_t i = 0; i < 10u; ++i) {
        ecc_placeopt::opt::ExtractedRepeaterTree::Leaf lf;
        lf.pin = static_cast<ieco::PinId>(2000u + i);
        lf.loc = {static_cast<int32_t>(4000 + i * 2000), 2000};
        lf.cap_f = 4e-15f;
        lf.slack_s = -10e-12f;
        lf.inverted = (i >= 6u);
        mixed_leaves.push_back(lf);
      }

      const auto plan = ecc_placeopt::opt::buildCompactHfnBufferPlan(
          root_net, mixed_leaves, dv, tv, parasitics, scale, candidates,
          /*max_fanout_per_leaf_buf=*/4u);
      check(plan.nodes.empty(),
            "PO-T04: mixed-polarity tree with NO inverter masters must return empty plan instead "
            "of dropping inverted leaves");
      std::cout << "[PASS] Test 5b (PO-T04): inverter-free mixed-polarity HFN rejects cleanly\n";
    }

    fs::remove_all(tmp);
    std::cout << "ALL LEC GUARDRAIL TESTS PASSED\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FATAL: " << e.what() << "\n";
    return 1;
  }
}
