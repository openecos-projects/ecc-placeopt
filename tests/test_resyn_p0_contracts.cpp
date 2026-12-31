// SPDX-License-Identifier: MIT
// Phase 0 P0-Contract & Independent Fresh-Backend Rollback Oracle Verification Suite:
//   Test 1 (P0-A): Unresolved functional input fails closed (zero fabricated 0),
//                  multi-driver rejection, explicit self-loop rejection
//   Test 2 (P0-A): External combinational reentry convexity check (including FIXED gates)
//   Test 3 (P0-A): 12-PI fixed-width BoundaryManifest (pi_000010 vs pi_000002),
//                  disposable-duplicate CEC, and post-splice live-DesignView CEC (+ negative mutant)
//   Test 4 (P0-B): ScopedSpeculativeNoPublish blocks raw iDB flush & reconnectSupplies
//   Test 5 (P0-C): Deleted original net RC restoration, SPEF scale preservation, coincident-pin
//                  early+late cache clear, eraseNetsFrom & reconcileReclaimedSlots 20-cycle stress
//   Test 6 (P0-D): evaluateFullIncremental detects true global WNS win (unlike local projection),
//                  and post-rollback state agrees with an independent Fresh OpenSTA oracle (<1 ps)
//   Test 7 (P0-E): findSetupDataPaths returns synchronous setup-only ordered transition-consistent arcs
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_set>
#include <vector>

#include "PlaceoptSession.h"
#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/db/abc_bridge/abc_liberty_builder.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_extractor.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_splicer.hpp"
#include "ecc_placeopt/legalizer/incremental_abacus.hpp"
#include "ecc_placeopt/opt/phymap/phymap_resyn.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/repair/area_recovery.hpp"
#include "ecc_placeopt/opt/repair/repeater_tree_opt.hpp"
#include "ecc_placeopt/opt/resyn/and_or_path_restructurer.hpp"
#include "ecc_placeopt/opt/resyn/lowstack_cone_resyn.hpp"
#include "ecc_placeopt/opt/resyn/phase2_resyn.hpp"
#include "ecc_placeopt/opt/repair/remove_buffers.hpp"
#include "ieco/eco_session.hpp"

namespace {

namespace fs = std::filesystem;

void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("test_resyn_p0_contracts failed: " + msg);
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

MACRO NOR2X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN B DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.20 0.4 0.30 0.6 ; END END B
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.45 0.4 0.55 0.6 ; END END Y
END NOR2X1

MACRO AND2X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN B DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.20 0.4 0.30 0.6 ; END END B
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.45 0.4 0.55 0.6 ; END END Y
END AND2X1

MACRO OR2X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN B DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.20 0.4 0.30 0.6 ; END END B
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.45 0.4 0.55 0.6 ; END END Y
END OR2X1

MACRO DFFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END D
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.40 0.4 0.50 0.6 ; END END CK
  PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.40 0.4 1.50 0.6 ; END END Q
END DFFX1

END LIBRARY
)LEF";

std::string makeLiberty(const std::string& lib_name, double voltage, double temp, double scale) {
  auto d = [&](double v) { return std::to_string(v * scale); };
  auto twoInCell = [&](const std::string& name, const std::string& func, const std::string& sense,
                       double base_d) {
    auto pinTiming = [&](const std::string& rp) {
      return "      timing () { related_pin : \"" + rp + "\"; timing_sense : " + sense +
             "; timing_type : combinational;\n"
             "        cell_rise (lut_2x2) { values (\"" +
             d(base_d) + ", " + d(base_d * 2.2) + "\", \"" + d(base_d * 1.3) + ", " +
             d(base_d * 2.6) + "\"); }\n"
             "        cell_fall (lut_2x2) { values (\"" +
             d(base_d * 0.96) + ", " + d(base_d * 2.1) + "\", \"" + d(base_d * 1.25) + ", " +
             d(base_d * 2.5) + "\"); }\n"
             "        rise_transition (lut_2x2) { values (\"" +
             d(18) + ", " + d(70) + "\", \"" + d(28) + ", " + d(90) + "\"); }\n"
             "        fall_transition (lut_2x2) { values (\"" +
             d(17) + ", " + d(66) + "\", \"" + d(26) + ", " + d(86) + "\"); }\n"
             "      }\n";
    };
    return "  cell (" + name + ") {\n"
           "    area : 0.60; cell_leakage_power : 12.0;\n"
           "    pin (A) { direction : input; capacitance : 0.004; max_transition : 300.0; }\n"
           "    pin (B) { direction : input; capacitance : 0.004; max_transition : 300.0; }\n"
           "    pin (Y) { direction : output; function : \"" + func +
           "\"; max_capacitance : 0.150; max_transition : 300.0;\n" +
           pinTiming("A") + pinTiming("B") + "    }\n  }\n";
  };
  return "library (" + lib_name + ") {\n"
      "  delay_model : table_lookup;\n"
      "  time_unit : \"1ps\";\n"
      "  voltage_unit : \"1V\";\n"
      "  current_unit : \"1mA\";\n"
      "  pulling_resistance_unit : \"1kohm\";\n"
      "  capacitive_load_unit (1, pf);\n"
      "  leakage_power_unit : \"1nW\";\n"
      "  nom_process : 1.0;\n"
      "  nom_temperature : " + std::to_string(temp) + ";\n"
      "  nom_voltage : " + std::to_string(voltage) + ";\n"
      "  slew_lower_threshold_pct_rise : 20.0;\n"
      "  slew_upper_threshold_pct_rise : 80.0;\n"
      "  slew_lower_threshold_pct_fall : 20.0;\n"
      "  slew_upper_threshold_pct_fall : 80.0;\n"
      "  input_threshold_pct_rise : 50.0;\n"
      "  input_threshold_pct_fall : 50.0;\n"
      "  output_threshold_pct_rise : 50.0;\n"
      "  output_threshold_pct_fall : 50.0;\n"
      "  lu_table_template (lut_2x2) {\n"
      "    variable_1 : input_net_transition;\n"
      "    variable_2 : total_output_net_capacitance;\n"
      "    index_1 (\"10.0, 100.0\");\n"
      "    index_2 (\"0.001, 0.050\");\n"
      "  }\n"
      "  lu_table_template (chk_2x2) {\n"
      "    variable_1 : related_pin_transition;\n"
      "    variable_2 : constrained_pin_transition;\n"
      "    index_1 (\"10.0, 100.0\");\n"
      "    index_2 (\"10.0, 100.0\");\n"
      "  }\n"
      "  cell (BUFX1) {\n"
      "    area : 0.40; cell_leakage_power : 10.0;\n"
      "    pin (A) { direction : input; capacitance : 0.004; max_transition : 300.0; }\n"
      "    pin (Y) { direction : output; function : \"A\"; max_capacitance : 0.150; max_transition : 300.0;\n"
      "      timing () { related_pin : \"A\"; timing_sense : positive_unate; timing_type : combinational;\n"
      "        cell_rise (lut_2x2) { values (\"" + d(90) + ", " + d(180) + "\", \"" + d(110) + ", " + d(210) + "\"); }\n"
      "        cell_fall (lut_2x2) { values (\"" + d(88) + ", " + d(176) + "\", \"" + d(108) + ", " + d(206) + "\"); }\n"
      "        rise_transition (lut_2x2) { values (\"" + d(22) + ", " + d(90) + "\", \"" + d(32) + ", " + d(110) + "\"); }\n"
      "        fall_transition (lut_2x2) { values (\"" + d(20) + ", " + d(86) + "\", \"" + d(30) + ", " + d(106) + "\"); }\n"
      "      }\n"
      "    }\n"
      "  }\n"
      "  cell (BUFX4) {\n"
      "    area : 1.00; cell_leakage_power : 35.0;\n"
      "    pin (A) { direction : input; capacitance : 0.008; max_transition : 300.0; }\n"
      "    pin (Y) { direction : output; function : \"A\"; max_capacitance : 0.400; max_transition : 300.0;\n"
      "      timing () { related_pin : \"A\"; timing_sense : positive_unate; timing_type : combinational;\n"
      "        cell_rise (lut_2x2) { values (\"" + d(25) + ", " + d(50) + "\", \"" + d(32) + ", " + d(65) + "\"); }\n"
      "        cell_fall (lut_2x2) { values (\"" + d(24) + ", " + d(48) + "\", \"" + d(31) + ", " + d(62) + "\"); }\n"
      "        rise_transition (lut_2x2) { values (\"" + d(12) + ", " + d(35) + "\", \"" + d(18) + ", " + d(48) + "\"); }\n"
      "        fall_transition (lut_2x2) { values (\"" + d(11) + ", " + d(33) + "\", \"" + d(17) + ", " + d(46) + "\"); }\n"
      "      }\n"
      "    }\n"
      "  }\n"
      "  cell (INVX1) {\n"
      "    area : 0.40; cell_leakage_power : 8.0;\n"
      "    pin (A) { direction : input; capacitance : 0.003; max_transition : 300.0; }\n"
      "    pin (Y) { direction : output; function : \"!A\"; max_capacitance : 0.150; max_transition : 300.0;\n"
      "      timing () { related_pin : \"A\"; timing_sense : negative_unate; timing_type : combinational;\n"
      "        cell_rise (lut_2x2) { values (\"" + d(28) + ", " + d(70) + "\", \"" + d(38) + ", " + d(90) + "\"); }\n"
      "        cell_fall (lut_2x2) { values (\"" + d(26) + ", " + d(66) + "\", \"" + d(36) + ", " + d(86) + "\"); }\n"
      "        rise_transition (lut_2x2) { values (\"" + d(16) + ", " + d(60) + "\", \"" + d(24) + ", " + d(80) + "\"); }\n"
      "        fall_transition (lut_2x2) { values (\"" + d(15) + ", " + d(58) + "\", \"" + d(22) + ", " + d(76) + "\"); }\n"
      "      }\n"
      "    }\n"
      "  }\n" +
      twoInCell("NAND2X1", "!(A & B)", "negative_unate", 36.0) +
      twoInCell("NOR2X1", "!(A | B)", "negative_unate", 38.0) +
      twoInCell("AND2X1", "(A & B)", "positive_unate", 52.0) +
      twoInCell("OR2X1", "(A | B)", "positive_unate", 54.0) +
      "  cell (DFFX1) {\n"
      "    area : 1.60; cell_leakage_power : 40.0;\n"
      "    ff (IQ, IQN) { clocked_on : \"CK\"; next_state : \"D\"; }\n"
      "    pin (CK) { direction : input; clock : true; capacitance : 0.006; max_transition : 300.0; }\n"
      "    pin (D) { direction : input; capacitance : 0.004; max_transition : 300.0;\n"
      "      timing () { related_pin : \"CK\"; timing_type : setup_rising;\n"
      "        rise_constraint (chk_2x2) { values (\"25.0, 30.0\", \"30.0, 35.0\"); }\n"
      "        fall_constraint (chk_2x2) { values (\"25.0, 30.0\", \"30.0, 35.0\"); }\n"
      "      }\n"
      "      timing () { related_pin : \"CK\"; timing_type : hold_rising;\n"
      "        rise_constraint (chk_2x2) { values (\"10.0, 12.0\", \"12.0, 14.0\"); }\n"
      "        fall_constraint (chk_2x2) { values (\"10.0, 12.0\", \"12.0, 14.0\"); }\n"
      "      }\n"
      "    }\n"
      "    pin (Q) { direction : output; function : \"IQ\"; max_capacitance : 0.250; max_transition : 300.0;\n"
      "      timing () { related_pin : \"CK\"; timing_type : rising_edge; timing_sense : non_unate;\n"
      "        cell_rise (lut_2x2) { values (\"" + d(45) + ", " + d(90) + "\", \"" + d(55) + ", " + d(105) + "\"); }\n"
      "        cell_fall (lut_2x2) { values (\"" + d(44) + ", " + d(88) + "\", \"" + d(54) + ", " + d(102) + "\"); }\n"
      "        rise_transition (lut_2x2) { values (\"" + d(18) + ", " + d(60) + "\", \"" + d(25) + ", " + d(75) + "\"); }\n"
      "        fall_transition (lut_2x2) { values (\"" + d(17) + ", " + d(58) + "\", \"" + d(24) + ", " + d(72) + "\"); }\n"
      "      }\n"
      "    }\n"
      "  }\n"
      "}\n";
}

// Build a 12-launch-FF + 2-capture-FF test circuit:
//  - Path 1 (worst WNS): 12-input combinational tree (in0..in11 -> u_g0..u_g10) -> u_slow_buf1 -> u_slow_buf2 -> ff_cap1/D
//  - Path 2 (2nd worst): ff_s0/Q -> u_p2_b1 -> u_p2_b2 -> ff_cap2/D
//  - External reentry subgraph: u_ra -> n_po1 -> u_ext_fixed (FIXED) -> n_pi2 -> u_rb -> n_po2
std::string makeDef() {
  std::string s =
      "VERSION 5.8 ;\n"
      "DIVIDERCHAR \"/\" ;\n"
      "BUSBITCHARS \"[]\" ;\n"
      "DESIGN p0_top ;\n"
      "UNITS DISTANCE MICRONS 1000 ;\n"
      "DIEAREA ( 0 0 ) ( 40000 20000 ) ;\n";
  for (int r = 0; r < 16; ++r) {
    s += "ROW row_" + std::to_string(r) + " core 1000 " + std::to_string(1000 + r * 1000) +
         " N DO 180 BY 1 STEP 200 0 ;\n";
  }
  s += "PINS 3 ;\n"
       "  - clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 5000 ) N ;\n"
       "  - din + NET din + DIRECTION INPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 7000 ) N ;\n"
       "  - dout + NET dout + DIRECTION OUTPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 40000 7000 ) N ;\n"
       "END PINS\n"
       "COMPONENTS 32 ;\n";
  // 12 launch FFs
  for (int i = 0; i < 12; ++i) {
    s += "  - u_ff_s" + std::to_string(i) + " DFFX1 + PLACED ( " +
         std::to_string(2000 + (i % 4) * 2000) + " " + std::to_string(1000 + (i / 4) * 2000) +
         " ) N ;\n";
  }
  // 2 capture FFs
  s += "  - u_ff_cap1 DFFX1 + PLACED ( 32000 3000 ) N ;\n"
       "  - u_ff_cap2 DFFX1 + PLACED ( 32000 8000 ) N ;\n";
  // 11-gate 12-input combinational tree (6 level-1 + 3 level-2 + 1 level-3 + 1 level-4)
  s += "  - u_g0 NAND2X1 + PLACED ( 10000 1000 ) N ;\n"
       "  - u_g1 NAND2X1 + PLACED ( 10000 2000 ) N ;\n"
       "  - u_g2 NAND2X1 + PLACED ( 10000 3000 ) N ;\n"
       "  - u_g3 NAND2X1 + PLACED ( 10000 4000 ) N ;\n"
       "  - u_g4 NAND2X1 + PLACED ( 10000 5000 ) N ;\n"
       "  - u_g5 NAND2X1 + PLACED ( 10000 6000 ) N ;\n"
       "  - u_g6 NOR2X1 + PLACED ( 14000 2000 ) N ;\n"
       "  - u_g7 NOR2X1 + PLACED ( 14000 4000 ) N ;\n"
       "  - u_g8 NOR2X1 + PLACED ( 14000 6000 ) N ;\n"
       "  - u_g9 AND2X1 + PLACED ( 18000 3000 ) N ;\n"
       "  - u_g10 OR2X1 + PLACED ( 22000 4000 ) N ;\n"
       "  - u_slow_b1 BUFX1 + PLACED ( 25000 4000 ) N ;\n"
       "  - u_slow_b2 BUFX1 + PLACED ( 28000 4000 ) N ;\n"
       "  - u_p2_b1 BUFX1 + PLACED ( 14000 8000 ) N ;\n"
       "  - u_p2_b2 BUFX1 + PLACED ( 22000 8000 ) N ;\n"
       "  - u_ra INVX1 + PLACED ( 10000 12000 ) N ;\n"
       "  - u_ext_fixed INVX1 + FIXED ( 14000 12000 ) N ;\n"
       "  - u_rb NAND2X1 + PLACED ( 18000 12000 ) N ;\n"
       "END COMPONENTS\n";

  s += "NETS 32 ;\n"
       "  - clk ( PIN clk )";
  for (int i = 0; i < 12; ++i) s += " ( u_ff_s" + std::to_string(i) + " CK )";
  s += " ( u_ff_cap1 CK ) ( u_ff_cap2 CK ) + USE CLOCK ;\n"
       "  - din ( PIN din )";
  for (int i = 0; i < 12; ++i) s += " ( u_ff_s" + std::to_string(i) + " D )";
  s += " ;\n";

  // Launch Q nets q0..q11
  const char* g_pins[12][2] = {
      {"u_g0", "A"}, {"u_g0", "B"}, {"u_g1", "A"}, {"u_g1", "B"},
      {"u_g2", "A"}, {"u_g2", "B"}, {"u_g3", "A"}, {"u_g3", "B"},
      {"u_g4", "A"}, {"u_g4", "B"}, {"u_g5", "A"}, {"u_g5", "B"}};
  for (int i = 0; i < 12; ++i) {
    s += "  - q" + std::to_string(i) + " ( u_ff_s" + std::to_string(i) + " Q ) ( " +
         g_pins[i][0] + " " + g_pins[i][1] + " )";
    if (i == 0) s += " ( u_p2_b1 A ) ( u_ra A )";
    s += " ;\n";
  }
  s += "  - n_g0 ( u_g0 Y ) ( u_g6 A ) ;\n"
       "  - n_g1 ( u_g1 Y ) ( u_g6 B ) ;\n"
       "  - n_g2 ( u_g2 Y ) ( u_g7 A ) ;\n"
       "  - n_g3 ( u_g3 Y ) ( u_g7 B ) ;\n"
       "  - n_g4 ( u_g4 Y ) ( u_g8 A ) ;\n"
       "  - n_g5 ( u_g5 Y ) ( u_g8 B ) ;\n"
       "  - n_g6 ( u_g6 Y ) ( u_g9 A ) ;\n"
       "  - n_g7 ( u_g7 Y ) ( u_g9 B ) ;\n"
       "  - n_g8 ( u_g8 Y ) ( u_g10 B ) ;\n"
       "  - n_g9 ( u_g9 Y ) ( u_g10 A ) ;\n"
       "  - n_g10 ( u_g10 Y ) ( u_slow_b1 A ) ;\n"
       "  - n_sb1 ( u_slow_b1 Y ) ( u_slow_b2 A ) ;\n"
       "  - n_sb2 ( u_slow_b2 Y ) ( u_ff_cap1 D ) ;\n"
       "  - n_p2_1 ( u_p2_b1 Y ) ( u_p2_b2 A ) ;\n"
       "  - n_p2_2 ( u_p2_b2 Y ) ( u_ff_cap2 D ) ;\n"
       "  - n_ra_out ( u_ra Y ) ( u_ext_fixed A ) ( u_rb A ) ;\n"
       "  - n_ext_out ( u_ext_fixed Y ) ( u_rb B ) ;\n"
       "  - dout ( u_rb Y ) ( u_ff_cap1 Q ) ( PIN dout ) ;\n";
  // Wait: avoid multi-driver on dout! Connect u_ff_cap1 Q to its own net or keep dout driven by u_rb only.
  return s;
}

std::string makeCleanDef() {
  std::string s = makeDef();
  const std::string bad = "  - dout ( u_rb Y ) ( u_ff_cap1 Q ) ( PIN dout ) ;\n";
  const std::string good = "  - dout ( u_rb Y ) ( PIN dout ) ;\nEND NETS\nEND DESIGN\n";
  const auto pos = s.find(bad);
  check(pos != std::string::npos, "internal test DEF patch failed");
  s.replace(pos, bad.size(), good);
  return s;
}

}  // namespace

int main() {
  try {
    if (!ieco::TimingView::isOpenStaAvailable()) {
      std::cout << "[SKIP] OpenSTA backend not built (IECO_ENABLE_OPENSTA=OFF)\n";
      return 77;
    }
    const fs::path tmp = fs::temp_directory_path() /
                         ("ecc_resyn_p0_test_" + std::to_string(static_cast<long>(::getpid())));
    fs::create_directories(tmp);
    const fs::path tech_lef = tmp / "tech.lef";
    const fs::path cell_lef = tmp / "cell.lef";
    const fs::path max_lib = tmp / "max.lib";
    const fs::path min_lib = tmp / "min.lib";
    const fs::path def_path = tmp / "p0_top.def";
    const fs::path sdc_path = tmp / "p0_top.sdc";

    writeText(tech_lef, kTechLef);
    writeText(cell_lef, kCellLef);
    writeText(max_lib, makeLiberty("max_lib", 0.9, 125.0, 1.0));
    writeText(min_lib, makeLiberty("min_lib", 1.1, -40.0, 0.55));
    writeText(def_path, makeCleanDef());
    // Clock period 350 ps so Path 1 (~530 ps) is worst WNS and Path 2 (~340 ps) is milder/2nd.
    writeText(sdc_path,
              "create_clock -name clk -period 350 [get_ports clk]\n"
              "set_input_delay 20 -clock clk [get_ports din]\n"
              "set_output_delay 20 -clock clk [get_ports dout]\n");

    check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
    check(ecc_placeopt_native::initTechLef(tech_lef), "initTechLef failed");
    check(ecc_placeopt_native::initLef({cell_lef}), "initLef failed");
    check(ecc_placeopt_native::readDef(def_path), "readDef failed");

    ieco::EcoSession sess;
    check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
    ieco::OpenStaAttachConfig ocfg;
    ocfg.max_lib_paths = {max_lib.string()};
    ocfg.min_lib_paths = {min_lib.string()};
    ocfg.sdc_path = sdc_path.string();
    ocfg.thread_count = 1;
    check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

    auto& dv = sess.design();
    auto& tv = sess.timing();

    ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();

    ecc_placeopt::legalizer::IncrementalAbacus abacus;
    check(abacus.init(dv), "IncrementalAbacus::init failed");
    abacus.applyPendingToDb();
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();
    ecc_placeopt::analysis::LocalConeEvaluator eval(sess, parasitics, &abacus);

    // Two disjoint cones with the same frozen timing. A deliberately tiny chip
    // cap forces both mapping engines to restore the original design.
    {
      using namespace ecc_placeopt::opt;
      std::unordered_set<ieco::InstId> region;
      for (int g : {0, 1, 2, 3, 6, 7}) region.insert(dv.findInst("u_g" + std::to_string(g)));
      std::unordered_set<ieco::NetId> nets;
      for (ieco::NetId n = 0; n < dv.numNetSlots(); ++n)
        if (dv.isNetAlive(n) && !dv.isClockNet(n)) nets.insert(n);
      auto lens = captureLowStackPhysicalLens(sess, region, nets, "full", true, true);
      check(lens.selected_insts == region, "unexpected physical selection");
      const auto hash = dv.computeStructureHash();
      const auto before = tv.globalMetrics();
      const auto names = dv.uniqueNameCounter();
      auto run = [&](const char* engine, unsigned limit) {
        auto s = runPhase2Resyn(sess, parasitics, lens, {parsePhase2Engine(engine), limit},
                               0.001, true);
        check(!s.committed && s.utilization_before == s.utilization_after &&
                  dv.computeStructureHash() == hash && dv.uniqueNameCounter() == names &&
                  std::abs(tv.globalMetrics().setup_wns - before.setup_wns) < 1e-12,
              "Phase 2 changed state after skip or rejected trial");
        return s;
      };
      const auto skip = run("skip", 0);
      check(skip.windows == 2 && !skip.candidates && !skip.hit_limit && !skip.missing_boundary,
            "skip must still extract the shared windows");
      const auto limited = run("skip", 1);
      check(limited.hit_limit && limited.windows == 1, "Phase 2 limit ignored");
      for (auto engine : {"abc", "physyn"}) {
        const auto trial = run(engine, 0);
        check(trial.manifest == skip.manifest && trial.windows == skip.windows &&
                  trial.candidates && trial.cec_passed == trial.candidates,
              std::string("shared window, generation or CEC failed for ") + engine);
      }
      lens.pi_arrivals_ps.clear();
      lens.pi_slews_ps.clear();
      const auto live = run("skip", 0);
      check(live.manifest == skip.manifest && live.windows == 2,
            "temporary buffer timing leaked into the live mapping snapshot");
      const auto shadow = runPhase2Resyn(sess, parasitics, lens, {Phase2Engine::kPhySyn, 0, true},
                                         0.96, true);
      check(!shadow.committed && !shadow.refreshed && shadow.manifest == skip.manifest &&
                shadow.candidates && dv.computeStructureHash() == hash &&
                dv.uniqueNameCounter() == names && std::abs(tv.globalMetrics().setup_wns -
                                                          before.setup_wns) < 1e-12,
            "independent trial changed the next baseline");
      {
        ieco::EcoTransaction cleanup(dv);
        std::unordered_set<ieco::InstId> allow;
        RemoveBuffersOptions rb;
        rb.allowed_insts = &allow;
        check(!removeRedundantBuffers(sess, nullptr, rb).removed_count,
              "empty HFN allow-list removed buffers");
        const auto victim = dv.findInst("u_p2_b1");
        const auto keep = dv.findInst("u_p2_b2");
        allow.insert(victim);
        check(removeRedundantBuffers(sess, nullptr, rb).removed_count == 1 &&
                  !dv.isInstAlive(victim) && dv.isInstAlive(keep) && dv.isInstAlive(dv.findInst("u_slow_b2")),
              "cleanup must only remove designated HFN cells");
        cleanup.rollback();
        tv.reconcileReclaimedSlots();
        parasitics.estimateAllPlacementRc();
        tv.updateIncremental();
        check(dv.computeStructureHash() == hash, "buffer cleanup test failed to restore design");
      }
      bool rejected = false;
      try {
        parsePhase2Engine("mixed");
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      check(rejected, "unknown Phase 2 engine silently accepted");
      std::cout << "[PASS] Phase 2 shared selection, engine parity, CEC, rollback and limit\n";
    }

    // -------------------------------------------------------------------------
    // Test 1 (P0-A): Unresolved functional input fails closed + self-loop + multi-driver
    // -------------------------------------------------------------------------
    {
      using namespace ecc_placeopt::abc_bridge;
      const ieco::InstId g0 = dv.findInst("u_g0");
      check(g0 != ieco::kInvalidId, "missing u_g0");

      // Omit one of u_g0's two inputs from cone.pi_nets -> MUST fail closed (nullptr, NOT const 0).
      ExtractedCone malformed;
      malformed.cone_insts = {g0};
      malformed.pi_nets = {dv.findNet("q0")};  // intentionally omits q1!
      malformed.po_nets = {dv.findNet("n_g0")};
      {
        std::lock_guard<std::mutex> lk(abcGlobalMutex());
        ensureAbcStarted();
        abc::Abc_Ntk_t* bad_aig = extractConeToAbcAigLocked(dv, tv, malformed);
        check(bad_aig == nullptr,
              "P0-A violation: unresolved functional input must return nullptr, not fabricate 0");
      }

      // Self-loop rejection inside a rolled-back EcoTransaction
      {
        ieco::EcoTransaction tx(dv);
        const ieco::NetId n_self = dv.createNet("n_self_loop");
        const ieco::InstId u_self = dv.createInst("u_self_loop", dv.findMaster("INVX1"), {2000, 14000});
        check(dv.connectPin(dv.findInstPin(u_self, "A"), n_self), "connect self A");
        check(dv.connectPin(dv.findInstPin(u_self, "Y"), n_self), "connect self Y");
        ConeExtractOptions eopts;
        eopts.max_fanin_hops = 3;
        eopts.max_cone_insts = 8;
        const auto bad_cone = collectCombinationalCone(dv, tv, {&u_self, 1}, eopts);
        check(!bad_cone.valid(), "P0-A violation: self-loop must fail closed");
        tx.rollback();
      }

      // Multi-driver detection
      {
        ieco::EcoTransaction tx(dv);
        const ieco::NetId n_g0 = dv.findNet("n_g0");
        const ieco::InstId u_dup = dv.createInst("u_mdrv", dv.findMaster("INVX1"), {4000, 14000});
        check(dv.connectPin(dv.findInstPin(u_dup, "A"), dv.findNet("q0")), "connect mdrv A");
        check(dv.connectPin(dv.findInstPin(u_dup, "Y"), n_g0), "connect mdrv Y");
        check(countNetDrivers(dv, n_g0) == 2u, "countNetDrivers must detect 2 drivers");
        ExtractedCone md_cone;
        md_cone.cone_insts = {g0};
        md_cone.pi_nets = {dv.findNet("q0"), dv.findNet("q1")};
        md_cone.po_nets = {n_g0};
        {
          std::lock_guard<std::mutex> lk(abcGlobalMutex());
          ensureAbcStarted();
          check(extractConeToAbcAigLocked(dv, tv, md_cone) == nullptr,
                "P0-A violation: multi-driver cone output must fail closed");
        }
        tx.rollback();
      }
      std::cout << "[PASS] Test 1 (P0-A): unresolved input / self-loop / multi-driver fail-closed\n";
    }

    // -------------------------------------------------------------------------
    // Test 2 (P0-A): External combinational reentry convexity check (incl. FIXED gate)
    // -------------------------------------------------------------------------
    {
      using namespace ecc_placeopt::abc_bridge;
      const ieco::InstId ra = dv.findInst("u_ra");
      const ieco::InstId ext_f = dv.findInst("u_ext_fixed");
      const ieco::InstId rb = dv.findInst("u_rb");
      check(ra != ieco::kInvalidId && ext_f != ieco::kInvalidId && rb != ieco::kInvalidId,
            "missing reentry test gates");
      const std::unordered_set<ieco::InstId> non_convex = {ra, rb};
      const std::vector<ieco::NetId> pi_nc = {dv.findNet("q0"), dv.findNet("n_ext_out")};
      const std::vector<ieco::NetId> po_nc = {dv.findNet("n_ra_out"), dv.findNet("dout")};
      check(hasExternalCombinationalReentry(dv, tv, non_convex, pi_nc, po_nc),
            "P0-A violation: external FIXED combinational path u_ra->u_ext_fixed->u_rb must be detected as reentry");

      const std::unordered_set<ieco::InstId> convex = {ra, ext_f, rb};
      const std::vector<ieco::NetId> pi_cvx = {dv.findNet("q0")};
      const std::vector<ieco::NetId> po_cvx = {dv.findNet("dout")};
      check(!hasExternalCombinationalReentry(dv, tv, convex, pi_cvx, po_cvx),
            "P0-A violation: closed convex region must report no external reentry");
      std::cout << "[PASS] Test 2 (P0-A): external combinational reentry convexity check\n";
    }

    // -------------------------------------------------------------------------
    // Test 3 (P0-A): 12-PI fixed-width BoundaryManifest + post-splice live CEC (+ negative mutant)
    // -------------------------------------------------------------------------
    {
      using namespace ecc_placeopt::abc_bridge;
      const ieco::InstId g10 = dv.findInst("u_g10");
      ConeExtractOptions eopts;
      eopts.max_fanin_hops = 8;
      eopts.max_cone_insts = 32;
      eopts.max_pi_count = 16;
      eopts.require_convex_boundary = true;
      const ExtractedCone cone = collectCombinationalCone(dv, tv, {&g10, 1}, eopts);
      check(cone.valid() && cone.pi_nets.size() == 12u && cone.po_nets.size() == 1u,
            "expected 12-PI 1-PO combinational tree cone");

      const BoundaryManifest mf = buildBoundaryManifest(cone);
      check(mf.pi_names[2] == "pi_000002" && mf.pi_names[10] == "pi_000010",
            "BoundaryManifest must use fixed-width lexical-safe names");
      check(mf.pi_names[2] < mf.pi_names[10], "fixed-width names must preserve index order under strcmp");

      AbcLibraryOptions lopts;
      lopts.forbid_complex_gates = false;
      const BuiltGenlib genlib = buildGenlibFromIeco(dv, tv, lopts);
      check(genlib.gate_count >= 5u, "genlib must contain our standard cells");

      abc::Abc_Ntk_t* golden = nullptr;
      {
        std::lock_guard<std::mutex> lk(abcGlobalMutex());
        ensureAbcStarted();
        golden = extractConeToAbcAigLocked(dv, tv, cone);
      }
      check(golden != nullptr, "golden AIG extraction failed");

      ConeResynOptions ropts;
      ropts.verify_cec = true;
      ropts.max_area_ratio = 3.0;
      const ConeResynResult rr = resynthesizeCone(dv, tv, genlib, cone, ropts);
      check(rr.success && rr.cec_passed, "12-PI ABC resyn/CEC failed: " + rr.message);

      {
        ieco::EcoTransaction tx(dv);
        const ieco::ConeEdit edit = spliceConeIntoDesign(dv, cone, rr.mapped_cone);
        check(edit.ok && !edit.created_insts.empty(), "spliceConeIntoDesign failed");

        std::string err;
        bool post_ok = false;
        {
          std::lock_guard<std::mutex> lk(abcGlobalMutex());
          post_ok = verifyLiveSubcircuitEquivalenceLocked(
              dv, tv, cone.pi_nets, cone.po_nets, edit.created_insts, golden, &err);
        }
        check(post_ok, "post-splice live CEC must pass on valid replacement: " + err);

        // Negative mutant: swap a created NAND2/NOR2/AND2/OR2 gate to its complement or insert an INV
        // on the PO net -> post-splice live CEC MUST fail!
        const ieco::NetId po_net = cone.po_nets[0];
        const ieco::PinId po_drv = dv.netDriverPin(po_net);
        check(po_drv != ieco::kInvalidId, "missing PO driver");
        const ieco::InstId po_inst = dv.pinInst(po_drv);
        const ieco::NetId inv_in = dv.createNet("n_bad_mut");
        const ieco::InstId u_bad = dv.createInst("u_bad_inv", dv.findMaster("INVX1"), {22000, 4000});
        check(dv.disconnectPin(po_drv), "disconnect po_drv");
        check(dv.connectPin(po_drv, inv_in), "connect po_drv to inv_in");
        check(dv.connectPin(dv.findInstPin(u_bad, "A"), inv_in), "connect bad inv A");
        check(dv.connectPin(dv.findInstPin(u_bad, "Y"), po_net), "connect bad inv Y");
        std::vector<ieco::InstId> mutated_insts = edit.created_insts;
        mutated_insts.push_back(u_bad);
        bool mutant_ok = true;
        {
          std::lock_guard<std::mutex> lk(abcGlobalMutex());
          mutant_ok = verifyLiveSubcircuitEquivalenceLocked(
              dv, tv, cone.pi_nets, cone.po_nets, mutated_insts, golden, &err);
        }
        check(!mutant_ok, "P0-A violation: inverted post-splice mutant MUST fail live CEC");
        tx.rollback();
      }
      {
        std::lock_guard<std::mutex> lk(abcGlobalMutex());
        deleteAbcNtkLocked(golden);
      }
      std::cout << "[PASS] Test 3 (P0-A): 12-PI fixed-width manifest + post-splice live CEC (pos+neg)\n";
    }

    // -------------------------------------------------------------------------
    // Test 4 (P0-B): ScopedSpeculativeNoPublish blocks raw iDB flush & reconnectSupplies
    // -------------------------------------------------------------------------
    {
      const uint64_t epoch_before = dv.idbWriteEpoch();
      const int32_t raw_cnt_before = ecc_placeopt_native::buildPlaceDB({}).num_nodes;
      {
        ieco::DesignView::ScopedSpeculativeNoPublish spec_guard(dv);
        check(dv.isSpeculativeNoPublish(), "speculative mode must be active");
        ieco::EcoTransaction tx(dv);
        const ieco::InstId u_tmp = dv.createInst("u_spec_tmp", dv.findMaster("BUFX1"), {6000, 14000});
        check(u_tmp != ieco::kInvalidId, "createInst in speculative mode");
        bool mutated = true;
        check(!dv.flushDirtyToIdb(nullptr, &mutated) && !mutated,
              "P0-B violation: flushDirtyToIdb must be blocked in speculative mode");
        check(!dv.flushToIdb(), "P0-B violation: flushToIdb must be blocked in speculative mode");
        check(dv.reconnectSupplies() == 0u,
              "P0-B violation: reconnectSupplies must return 0 in speculative mode");
        check(dv.idbWriteEpoch() == epoch_before, "idbWriteEpoch must not change in speculative mode");
        check(ecc_placeopt_native::buildPlaceDB({}).num_nodes == raw_cnt_before,
              "raw iDB instance count must not change in speculative mode");
        tx.rollback();
      }
      check(!dv.isSpeculativeNoPublish(), "speculative mode must exit on RAII destruction");
      std::cout << "[PASS] Test 4 (P0-B): ScopedSpeculativeNoPublish blocks raw iDB & PG edits\n";
    }

    // -------------------------------------------------------------------------
    // Test 5 (P0-C): Deleted original net RC + SPEF scale + coincident-pin early/late + 20-cycle stress
    // -------------------------------------------------------------------------
    {
      const ieco::NetId n_sb1 = dv.findNet("n_sb1");
      const ieco::InstId sb1 = dv.findInst("u_slow_b1");
      const ieco::InstId sb2 = dv.findInst("u_slow_b2");
      check(n_sb1 != ieco::kInvalidId && sb1 != ieco::kInvalidId && sb2 != ieco::kInvalidId,
            "missing slow buffer chain");

      // Import synthetic SPEF RC on n_sb1 so spef_scales_ has an explicit non-trivial entry!
      ieco::NetRcTree spef_tree;
      spef_tree.net = n_sb1;
      spef_tree.node_pins = {dv.findInstPin(sb1, "Y"), dv.findInstPin(sb2, "A")};
      spef_tree.node_cap_f = {0.0, 20e-15};
      spef_tree.segments = {{0, 1, 800.0, 12e-15}};
      parasitics.importSpefNetRc(n_sb1, spef_tree);
      const auto scale_before = parasitics.spefScaleForNet(n_sb1);
      check(scale_before.valid, "importSpefNetRc must populate spef_scales_");
      tv.updateIncremental();

      const uint64_t hash_before = dv.computeStructureHash();
      const uint32_t orig_net_slots = dv.numNetSlots();
      const uint32_t orig_inst_slots = dv.numInstSlots();
      const float wns_before = tv.globalMetrics().setup_wns;

      // 20-cycle repeated structural splice (deleting n_sb1 + creating new trailing nets + moving
      // coincident pins to hit !rt.valid()) followed by rollback!
      for (int iter = 0; iter < 20; ++iter) {
        std::vector<ieco::InstId> seeds = {sb1, sb2};
        std::vector<ieco::NetId> orig_nets = {dv.findNet("n_g10"), n_sb1, dv.findNet("n_sb2")};
        ecc_placeopt::analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, orig_nets);
        check(dv.removeBuffer(sb1), "removeBuffer(sb1) failed");  // deletes n_sb1!
        check(!dv.isNetAlive(n_sb1), "n_sb1 must be dead during trial");
        const ieco::NetId tmp_net = dv.createNet("n_trial_tail");
        trial.trackCreatedNet(tmp_net);
        const ieco::InstId tmp_i = dv.createInst("u_trial_tail", dv.findMaster("BUFX1"), {25000, 4000});
        check(dv.connectPin(dv.findInstPin(tmp_i, "A"), tmp_net), "connect tmp A");
        check(dv.connectPin(dv.findInstPin(tmp_i, "Y"), tmp_net), "coincident pin route");
        // Trigger !rt.valid() path on coincident-pin net
        (void)parasitics.estimateNetPlacementRc(tmp_net);
        (void)trial.evaluateFullIncremental({}, {});
        trial.rollback();
      }
      tv.reconcileReclaimedSlots();
      tv.updateIncremental();

      check(dv.computeStructureHash() == hash_before,
            "P0-C violation: structure hash diverged after 20 trial/rollback cycles");
      check(dv.numNetSlots() == orig_net_slots && dv.numInstSlots() == orig_inst_slots,
            "P0-C violation: trailing slots not reclaimed after rollback");
      check(dv.isNetAlive(n_sb1) && tv.hasNetRcTree(n_sb1),
            "P0-C violation: deleted original net n_sb1 must recover its RC tree after rollback");
      const auto scale_after = parasitics.spefScaleForNet(n_sb1);
      check(scale_after.valid && std::abs(scale_after.r_scale - scale_before.r_scale) < 1e-9 &&
                std::abs(scale_after.c_scale - scale_before.c_scale) < 1e-9,
            "P0-C violation: spef_scales_ entry lost across rollback");
      check(std::abs(tv.globalMetrics().setup_wns - wns_before) < 1e-12f,
            "P0-C violation: WNS drifted after 20 structural rollback cycles");

      // Verify eraseNetsFrom purges trailing caches cleanly
      {
        ieco::EcoTransaction tx(dv);
        const uint32_t hw = dv.numNetSlots();
        const ieco::NetId n_extra = dv.createNet("n_hw_test");
        const ieco::InstId u_a = dv.createInst("u_hw_a", dv.findMaster("BUFX1"), {2000, 15000});
        const ieco::InstId u_b = dv.createInst("u_hw_b", dv.findMaster("BUFX1"), {12000, 15000});
        dv.connectPin(dv.findInstPin(u_a, "Y"), n_extra);
        dv.connectPin(dv.findInstPin(u_b, "A"), n_extra);
        check(parasitics.estimateNetPlacementRc(n_extra), "estimateNetPlacementRc on n_extra");
        check(tv.hasNetRcTree(n_extra), "n_extra should have RC tree");
        parasitics.eraseNetsFrom(hw);
        check(!tv.hasNetRcTree(n_extra), "eraseNetsFrom must clear RC on net >= high_water");
        tx.rollback();
        tv.reconcileReclaimedSlots();
        tv.updateIncremental();
      }
      std::cout << "[PASS] Test 5 (P0-C): deleted-net RC + SPEF scale + 20-cycle slot-reclaim stress\n";
    }

    // -------------------------------------------------------------------------
    // Test 6 (P0-D): evaluateFullIncremental sees global WNS win + Fresh-Backend Oracle (< 1 ps)
    // -------------------------------------------------------------------------
    {
      const ieco::InstId sb1 = dv.findInst("u_slow_b1");
      const ieco::InstId sb2 = dv.findInst("u_slow_b2");
      const ieco::PinId cap1_d = dv.findInstPin(dv.findInst("u_ff_cap1"), "D");
      const ieco::PinId cap2_d = dv.findInstPin(dv.findInst("u_ff_cap2"), "D");
      const std::vector<ieco::PinId> watched = {cap1_d, cap2_d};
      const std::vector<ieco::NetId> orig_nets = {dv.findNet("n_g10"), dv.findNet("n_sb1"),
                                                  dv.findNet("n_sb2")};

      const auto base = eval.measureAuthoritativeBaseline(watched, orig_nets);
      check(base.validity.ok(/*require_hold=*/true) && base.validity.requireds_complete &&
                base.validity.drv_complete,
            "authoritative baseline must be valid with complete requireds & DRVs");
      check(base.global_wns < -100e-12f, "expected Path 1 to violate setup at 350 ps clock");

      // Speed up Path 1 by deleting both slow buffers u_slow_b1 and u_slow_b2 inside TrialScope!
      const std::vector<ieco::InstId> slow_seeds = {sb1, sb2};
      {
        ecc_placeopt::analysis::LocalConeEvaluator::TrialScope trial(eval, slow_seeds, orig_nets);
        check(dv.removeBuffer(sb2) && dv.removeBuffer(sb1), "remove slow buffers failed");
        const auto local_m = trial.evaluateTrial(watched, {});
        // Local projection initializes proj = saved_metrics and only takes min -> cannot improve WNS!
        check(local_m.global_wns <= base.global_wns + 1e-13f,
              "sanity check: local projection does not raise global WNS");
        trial.rollback();
      }
      tv.updateIncremental();

      {
        ecc_placeopt::analysis::LocalConeEvaluator::TrialScope trial(eval, slow_seeds, orig_nets);
        check(dv.removeBuffer(sb2) && dv.removeBuffer(sb1), "remove slow buffers failed (full)");
        const auto full_m = trial.evaluateFullIncremental(watched, {});
        check(full_m.validity.ok(/*require_hold=*/true) && full_m.validity.requireds_complete &&
                  full_m.validity.drv_complete,
              "evaluateFullIncremental must report complete requireds, complete DRV, and valid status");
        check(full_m.global_wns > base.global_wns + 100e-12f,
              "P0-D violation: evaluateFullIncremental MUST see real global WNS improvement (>100 ps)");
        trial.rollback();
      }
      tv.updateIncremental();

      // Independent Fresh-Backend Oracle comparison after rollback (< 1 ps agreement!)
      const auto restored = eval.measureAuthoritativeBaseline(watched, orig_nets);
      ieco::EventBus oracle_bus;
      ieco::TimingView oracle_tv(dv, oracle_bus);
      check(oracle_tv.attachFromOpenSta(ocfg), "fresh oracle OpenSTA attach failed");
      ecc_placeopt::analysis::ParasiticEstimator oracle_par(dv, oracle_tv, nullptr);
      oracle_par.estimateAllPlacementRc();
      // Mirror the SPEF RC on n_sb1 onto the fresh oracle as well
      {
        const ieco::NetId n_sb1 = dv.findNet("n_sb1");
        const auto snap = parasitics.snapshotNetRc(n_sb1);
        check(snap.had_rc, "restored n_sb1 must have cached RC");
        oracle_tv.setNetRcTree(snap.tree);
      }
      oracle_tv.updateIncremental();
      const auto oracle_m = oracle_tv.globalMetricsDetailed();
      check(std::abs(restored.global_wns - oracle_m.metrics.setup_wns) < 1e-12f,
            "Fresh-Backend Oracle WNS mismatch > 1 ps after rollback");
      check(std::abs(restored.global_tns - oracle_m.metrics.setup_tns) < 1e-12f,
            "Fresh-Backend Oracle TNS mismatch > 1 ps after rollback");
      check(std::abs(restored.global_hold_wns - oracle_m.metrics.hold_wns) < 1e-12f,
            "Fresh-Backend Oracle Hold WNS mismatch > 1 ps after rollback");
      check(restored.global_slew_vios == oracle_m.metrics.slew_violations &&
                restored.global_cap_vios == oracle_m.metrics.cap_violations &&
                restored.global_fanout_vios == oracle_m.metrics.fanout_violations,
            "Fresh-Backend Oracle DRV counts mismatch after rollback");
      oracle_tv.detach();
      std::cout << "[PASS] Test 6 (P0-D): evaluateFullIncremental WNS visibility + Fresh-Backend Oracle (<1ps)\n";
    }

    // -------------------------------------------------------------------------
    // Test 7 (P0-E): findSetupDataPaths ordered transition-consistent synchronous arcs
    // -------------------------------------------------------------------------
    {
      const auto paths = tv.findSetupDataPaths(16, /*include_non_violating=*/true);
      check(paths.size() >= 2u, "expected at least 2 synchronous reg-to-reg setup paths");
      const auto& p0 = paths[0];
      check(p0.is_synchronous && p0.is_setup_data_check && !p0.cross_clock_domain,
            "top path must be same-domain synchronous setup data check");
      check(p0.capture_data_pin == dv.findInstPin(dv.findInst("u_ff_cap1"), "D"),
            "worst setup data path must end at u_ff_cap1/D");
      check(p0.arcs.size() >= 6u, "expected multi-stage arcs on worst path");
      double sum_arc_d = 0.0;
      for (size_t i = 0; i < p0.arcs.size(); ++i) {
        check(p0.arcs[i].from != ieco::kInvalidId && p0.arcs[i].to != ieco::kInvalidId,
              "arc pins must be valid");
        check(p0.arcs[i].derated_delay_s >= -1e-13, "arc delay must be non-negative");
        sum_arc_d += p0.arcs[i].derated_delay_s;
        if (i + 1 < p0.arcs.size()) {
          check(p0.arcs[i].to == p0.arcs[i + 1].from, "arcs must be pin-contiguous");
          check(p0.arcs[i].to_rf == p0.arcs[i + 1].from_rf,
                "arcs must be transition-consistent");
        }
      }
      check(p0.arcs.back().to == p0.capture_data_pin, "last arc must terminate at capture_data_pin");
      check(sum_arc_d > 200e-12, "summed path arc delays must reflect real combinational stages");
      std::cout << "[PASS] Test 7 (P0-E): findSetupDataPaths (" << paths.size()
                << " sync paths, top arcs=" << p0.arcs.size()
                << ", slack=" << (p0.slack_s * 1e12) << "ps)\n";
    }

    {
      using namespace ecc_placeopt::phymap;
      using namespace ecc_placeopt::abc_bridge;
      const auto lib = buildPhyMapLibraryFromIeco(dv, tv);
      check(lib.valid(), "PhyMap Liberty import failed");
      PhyMapConeResynOptions opts;
      opts.parasitics = &parasitics;
      check(opts.max_area_ratio <= 0 && opts.max_utilization == 0.96,
            "PhyMap must default to a chip budget without a cone ratio limit");
      opts.verbose = true;
      opts.shadow = true;
      const ieco::InstId root = dv.findInst("u_slow_b2");
      ConeExtractOptions extract;
      extract.max_fanin_hops = 1;
      const auto cone = collectCombinationalCone(dv, tv, {&root, 1}, extract);
      check(cone.valid() && cone.cone_insts.size() == 2, "expected two serial buffers");
      const auto internal = dv.findNet("n_sb1");
      {
        ieco::MappedCone mapped;
        PhyMapConeResynOutcome diag;
        check(generatePhyMapCandidate(sess, lib, cone, opts, mapped, diag) && !mapped.nodes.empty(),
              "failed to build a candidate for common guard tests");
        auto stale = mapped;
        stale.output_nets.front() = internal;
        check(evaluateMappedCandidate(sess, cone, stale, opts).reject_reason == "mapped_boundary_mismatch",
              "mismatched mapped output was not rejected");
        mapped.nodes.front().input_connections.front().second = mapped.input_nets.size();
        check(evaluateMappedCandidate(sess, cone, mapped, opts).reject_reason == "invalid_mapped_node",
              "self-referential candidate was not rejected");
      }
      const auto snap = parasitics.snapshotNetRc(internal);
      const auto hash = dv.computeStructureHash();
      const auto base = tv.globalMetrics();
      const auto nslots = dv.numNetSlots();
      const auto islots = dv.numInstSlots();
      auto verify_restored = [&] {
        check(dv.computeStructureHash() == hash && dv.numNetSlots() == nslots &&
                  dv.numInstSlots() == islots,
              "PhyMap rollback changed topology");
        auto after = parasitics.snapshotNetRc(internal);
        check(after.had_rc && after.was_spef_net && tv.hasNetRcTree(internal) &&
                  after.tree.node_cap_f == snap.tree.node_cap_f &&
                  after.tree.node_pins == snap.tree.node_pins &&
                  after.saved_spef_scale.r_scale == snap.saved_spef_scale.r_scale &&
                  after.saved_spef_scale.c_scale == snap.saved_spef_scale.c_scale,
              "PhyMap rollback lost original RC or scale");
        check(std::abs(tv.globalMetrics().setup_wns - base.setup_wns) < 1e-12 &&
                  std::abs(tv.globalMetrics().setup_tns - base.setup_tns) < 1e-12,
              "PhyMap rollback changed STA");
      };
      {
        // A previously internal signal now has a second, external receiver.
        ieco::EcoTransaction side(dv);
        const auto load = dv.createInst("external_load", dv.findMaster("BUFX1"), {8000, 13000});
        const auto pin = dv.findInstPin(load, "A");
        check(dv.connectPin(pin, internal), "attach side branch");
        tv.updateIncremental();
        check(resynthesizeConeWithPhyMap(sess, lib, cone, opts).reject_reason ==
                  "invalid_live_boundary",
              "omitted side output was accepted");
        const auto fresh = collectCombinationalCone(dv, tv, {&root, 1}, extract);
        PhyAig graph;
        check(fresh.po_nets.size() == 2 && buildPhyAigFromCone(dv, tv, fresh, graph),
              "re-extract side branch");
        const auto& po = graph.pos.at(fresh.po_net_to_idx.at(internal));
        check(po.sinks.size() == 1 && std::abs(po.ext_cap_ff - 4.0f) < 1e-4f &&
                  tv.netTotalCap(internal) * 1e15f > po.ext_cap_ff + 3.9f,
              "external cap must exclude both internal receivers and old wire");
        side.rollback();
        tv.reconcileReclaimedSlots();
        tv.updateIncremental();
        verify_restored();
      }
      auto broken = lib;
      for (auto& c : broken.cells) c.out_term = "missing_pin";
      auto bypass = opts;
      bypass.verify_cec = false;
      const auto failed = resynthesizeConeWithPhyMap(sess, broken, cone, bypass);
      check(!failed.accepted && failed.reject_reason.starts_with("splice_failed:"),
            "failed splice must not be accepted: " + failed.reject_reason);
      verify_restored();
      for (int i = 0; i < 3; ++i) {
        auto trial = opts;
        if (i == 1) trial.max_wns_regression_ps = -10000;
        const auto result = resynthesizeConeWithPhyMap(sess, lib, cone, trial);
        check(!result.accepted && result.cec_passed && result.mapped_gates > 0 &&
                  result.mapped_area_um2 > 0,
              "expected live CEC and materialized PO driver: " + result.reject_reason);
        check(i == 1 ? result.reject_reason == "opensta_wns_regressed" : result.passed_guards,
              "unexpected PhyMap verdict: " + result.reject_reason);
        verify_restored();
      }
      {
        ecc_placeopt::opt::CellCandidates cands;
        cands.build(dv, tv, true);
        auto sym_opts = opts;
        sym_opts.local_sizing_rounds = 2;
        sym_opts.sizing_candidates = &cands;
        const auto osz = evaluateOriginalConeWithLocalSizing(sess, cone, sym_opts);
        check(osz.cec_passed && osz.passed_guards && osz.orig_gates == 2,
              "symmetric original cone local sizing failed: " + osz.reject_reason);
        verify_restored();
      }
      opts.shadow = false;
      const auto commit = resynthesizeConeWithPhyMap(sess, lib, cone, opts);
      double live_area = 0;
      for (auto i : commit.created_insts)
        live_area +=
            double(dv.masterSize(dv.instMaster(i)).area()) / std::pow(dv.dbuPerMicron(), 2);
      check(commit.mapped_gates == commit.created_insts.size() &&
                std::abs(commit.mapped_area_um2 - live_area) < 1e-6,
            "helper gate area missing");
      check(commit.accepted && commit.cec_passed && !dv.isNetAlive(internal) &&
                !parasitics.isSpefNet(internal) && tv.hasNetRcTree(cone.po_nets.front()),
            "PhyMap commit failed: " + commit.reject_reason);
      std::cout << "[PASS] PhyMap splice, live CEC, rejected and accepted OpenSTA edits\n";

      // Each BUFX1 (0.4 um^2) can be replaced by two INVX1 (0.8 um^2).
      // The global cap has room for exactly one of these edits.
      using ecc_placeopt::analysis::computePlaceableUtilization;
      auto inv_only = lib;
      inv_only.buf_cells.clear();
      extract.max_fanin_hops = 0;
      auto map_buffer = [&](const char* name) {
        const auto inst = dv.findInst(name);
        const auto single = collectCombinationalCone(dv, tv, {&inst, 1}, extract);
        check(single.valid() && single.cone_insts.size() == 1, "expected single buffer");
        return resynthesizeConeWithPhyMap(sess, inv_only, single, opts);
      };
      const double start_util = computePlaceableUtilization(dv);
      const auto start_hash = dv.computeStructureHash();
      opts.shadow = true;
      const auto alone = map_buffer("u_p2_b2");
      check(alone.passed_guards && alone.trial_utilization > start_util &&
                computePlaceableUtilization(dv) == start_util && dv.computeStructureHash() == start_hash,
            "shadow must release the trial's area: " + alone.reject_reason);
      opts.shadow = false;
      opts.max_utilization = alone.trial_utilization;
      const auto first = map_buffer("u_p2_b1");
      check(first.accepted && first.mapped_area_um2 > 1.15 * first.orig_area_um2 &&
                first.trial_utilization == opts.max_utilization &&
                computePlaceableUtilization(dv) == opts.max_utilization,
            "first growth to the exact chip cap must be allowed: " + first.reject_reason);
      const auto first_hash = dv.computeStructureHash();
      const auto second = map_buffer("u_p2_b2");
      check(!second.accepted && second.cec_passed &&
                second.reject_reason == "utilization_cap_exceeded" &&
                second.trial_utilization > opts.max_utilization &&
                computePlaceableUtilization(dv) == opts.max_utilization &&
                dv.computeStructureHash() == first_hash,
            "second growth must roll back without undoing the first: " + second.reject_reason);
      for (double invalid : {0.0, -1.0, 96.0}) {
        opts.max_utilization = invalid;
        check(map_buffer("u_p2_b2").reject_reason == "invalid_guard_limits",
              "invalid fractions must not disable the chip budget");
      }
      std::cout << "[PASS] PhyMap cumulative chip utilization and area rollback\n";

      // Test A: Branch-aware repeater admission & explicit side-load PO preservation.
      {
        ieco::EcoTransaction branch_tx(dv);
        const auto m_buf4 = dv.findMaster("BUFX4");
        const auto m_buf1 = dv.findMaster("BUFX1");
        const auto m_inv1 = dv.findMaster("INVX1");
        const auto m_dff = dv.findMaster("DFFX1");
        check(m_buf4 != ieco::kInvalidId && m_buf1 != ieco::kInvalidId &&
                  m_inv1 != ieco::kInvalidId && m_dff != ieco::kInvalidId,
              "branch test requires BUFX4/BUFX1/INVX1/DFFX1");
        const auto clk_net = dv.findNet("clk");
        const auto launch_ff = dv.createInst("v13_launch", m_dff, {2000, 2000});
        check(dv.connectPin(dv.findInstPin(launch_ff, "CK"), clk_net), "connect launch CK");
        const auto n_src = dv.createNet("v13_src");
        check(dv.connectPin(dv.findInstPin(launch_ff, "Q"), n_src), "connect launch Q");

        const auto shared_rep = dv.createInst("midhfn_shared_0", m_buf4, {4000, 2000});
        check(dv.connectPin(dv.findInstPin(shared_rep, "A"), n_src), "connect rep A");
        const auto n_shared = dv.createNet("v13_shared");
        check(dv.connectPin(dv.findInstPin(shared_rep, "Y"), n_shared), "connect rep Y");

        // 1 critical branch (2 inverters -> capture FF) + 5 external side-load receivers.
        const auto crit_inv = dv.createInst("v13_crit_inv", m_inv1, {5000, 2000});
        check(dv.connectPin(dv.findInstPin(crit_inv, "A"), n_shared), "connect crit A");
        const auto n_crit = dv.createNet("v13_crit");
        check(dv.connectPin(dv.findInstPin(crit_inv, "Y"), n_crit), "connect crit Y");
        const auto cap_ff = dv.createInst("v13_cap", m_dff, {6000, 2000});
        check(dv.connectPin(dv.findInstPin(cap_ff, "CK"), clk_net), "connect cap CK");
        check(dv.connectPin(dv.findInstPin(cap_ff, "D"), n_crit), "connect cap D");

        for (int s = 0; s < 5; ++s) {
          const auto side =
              dv.createInst("v13_side_" + std::to_string(s), m_buf1, {8000 + s * 600, 4000});
          check(dv.connectPin(dv.findInstPin(side, "A"), n_shared), "connect side A");
          const auto sn = dv.createNet("v13_side_n_" + std::to_string(s));
          check(dv.connectPin(dv.findInstPin(side, "Y"), sn), "connect side Y");
        }
        for (ieco::NetId nn : {n_src, n_shared, n_crit}) {
          parasitics.estimateNetPlacementRc(nn, true);
          tv.markDirtyNet(nn);
        }
        tv.updateIncremental();

        // Legacy mode rejects `midhfn_shared_0` by name prefix & FO>=4; branch-aware admits it!
        check(!ecc_placeopt::opt::isLowStackWindowGate(dv, tv, shared_rep, 16u,
                                                       /*allow_branch_aware_repeaters=*/false),
              "legacy isLowStackWindowGate must protect midhfn_shared_0");
        check(ecc_placeopt::opt::isLowStackWindowGate(dv, tv, shared_rep, 16u,
                                                      /*allow_branch_aware_repeaters=*/true),
              "branch-aware isLowStackWindowGate must admit bounded-FO midhfn_shared_0");
        const auto binfo =
            ecc_placeopt::opt::classifyRepeaterBranch(dv, tv, shared_rep, 16u, 10e-9f);
        check(binfo.is_repeater && binfo.total_fanout == 6u && binfo.admissible_branch_aware,
              "classifyRepeaterBranch must report total_fanout=6 & admissible_branch_aware");

        // Multi-output cone {shared_rep, crit_inv} preserves n_shared as explicit PO for 5 side loads!
        std::unordered_set<ieco::InstId> allowed{shared_rep, crit_inv};
        ecc_placeopt::abc_bridge::ConeExtractOptions bext;
        bext.allowed_insts = &allowed;
        bext.max_fanin_hops = 4;
        bext.allow_multi_output_cone = true;
        bext.exclude_hfn_buf_trees = false;
        bext.exclude_hfn_inv_trees = false;
        const auto bcone = collectCombinationalCone(dv, tv, {&crit_inv, 1}, bext);
        check(bcone.valid() && bcone.cone_insts.size() == 2u && bcone.po_nets.size() == 2u,
              "branch-aware cone must include shared_rep + crit_inv and expose n_shared as PO");

        PhyMapConeResynOptions bopts = opts;
        bopts.shadow = true;
        bopts.max_utilization = 0.99;
        bopts.max_wns_regression_ps = 1000.0f;
        bopts.max_tns_regression_ps = 10000.0f;
        bopts.protect_hfn_repeaters = true;
        bopts.allow_branch_aware_repeaters = false;
        check(resynthesizeConeWithPhyMap(sess, lib, bcone, bopts).reject_reason ==
                  "invalid_live_boundary",
              "legacy protect_hfn_repeaters must still reject midhfn_shared_0 cone");
        bopts.allow_branch_aware_repeaters = true;
        const auto bres = resynthesizeConeWithPhyMap(sess, lib, bcone, bopts);
        check(bres.cec_passed && bres.passed_guards,
              "branch-aware PhyMap must pass live SAT CEC & preserve side-load PO: " +
                  bres.reject_reason);

        branch_tx.rollback();
        tv.reconcileReclaimedSlots();
        tv.updateIncremental();
        std::cout << "[PASS] branch-aware repeater admission & side-load PO preservation\n";
      }

      // Test B: Structural AreaRecovery (no rd_buf prefix block) + enumerateAreaDonors.
      {
        ieco::EcoTransaction donor_tx(dv);
        const auto m_buf4 = dv.findMaster("BUFX4");
        const auto m_buf1 = dv.findMaster("BUFX1");
        const auto m_dff = dv.findMaster("DFFX1");
        const auto clk_net = dv.findNet("clk");

        auto makeSlackRichChain = [&](const std::string& pfx, const char* mid_name,
                                      ieco::MasterId mid_m, ieco::PointDbu loc) {
          const auto f0 = dv.createInst(pfx + "_f0", m_dff, {loc.x - 1200, loc.y});
          const auto f1 = dv.createInst(pfx + "_f1", m_dff, {loc.x + 1200, loc.y});
          check(dv.connectPin(dv.findInstPin(f0, "CK"), clk_net), "connect f0 CK");
          check(dv.connectPin(dv.findInstPin(f1, "CK"), clk_net), "connect f1 CK");
          const auto n0 = dv.createNet(pfx + "_n0");
          const auto n1 = dv.createNet(pfx + "_n1");
          const auto g = dv.createInst(mid_name, mid_m, loc);
          check(dv.connectPin(dv.findInstPin(f0, "Q"), n0), "connect f0 Q");
          check(dv.connectPin(dv.findInstPin(g, "A"), n0), "connect g A");
          check(dv.connectPin(dv.findInstPin(g, "Y"), n1), "connect g Y");
          check(dv.connectPin(dv.findInstPin(f1, "D"), n1), "connect f1 D");
          parasitics.estimateNetPlacementRc(n0, true);
          parasitics.estimateNetPlacementRc(n1, true);
          tv.markDirtyNet(n0);
          tv.markDirtyNet(n1);
          return g;
        };

        const auto rd_buf = makeSlackRichChain("v13_rd", "rd_buf_v13_test", m_buf1, {4000, 2000});
        const auto subrow_wide =
            makeSlackRichChain("v13_sr", "v13_wide_subrow", m_buf4, {8000, 2000});
        const auto far_wide =
            makeSlackRichChain("v13_far", "v13_wide_far", m_buf4, {8000, 8000});
        tv.updateIncremental();

        ecc_placeopt::opt::CellCandidates cands;
        cands.build(dv, tv, true);

        ecc_placeopt::opt::AreaDonorQuery dq;
        dq.search_box = {0, 0, 20000, 12000};
        dq.focal_pt = {6000, 2000};
        dq.touched_row_ys = {2000};
        dq.target_area_um2 = 1.0;
        dq.drv_cushion = 0.85f;
        dq.allow_buffer_removal = true;
        dq.allow_wns_relative_donors = true;
        const auto donors = ecc_placeopt::opt::enumerateAreaDonors(dv, tv, cands, dq);
        bool saw_rd_buf = false;
        bool saw_subrow_wide = false;
        size_t idx_subrow = donors.size();
        size_t idx_far = donors.size();
        for (size_t di = 0; di < donors.size(); ++di) {
          if (donors[di].inst == rd_buf &&
              donors[di].kind == ecc_placeopt::opt::AreaDonorKind::kRedundantBufferRemove) {
            saw_rd_buf = true;
          }
          if (donors[di].inst == subrow_wide && donors[di].on_touched_subrow) {
            saw_subrow_wide = true;
            idx_subrow = di;
          }
          if (donors[di].inst == far_wide) idx_far = di;
        }
        check(saw_rd_buf, "enumerateAreaDonors must structurally admit rd_buf_v13_test (no prefix skip)");
        check(saw_subrow_wide && idx_subrow < idx_far,
              "enumerateAreaDonors must prioritize touched-subrow donors ahead of distant rows");

        ecc_placeopt::analysis::LocalConeEvaluator ar_eval(sess, parasitics);
        ecc_placeopt::opt::AreaRecoveryOptions ar_opts;
        ar_opts.run_overdrive_trim = false;
        ar_opts.run_positive_resize = false;
        ar_opts.run_delete_buffer = true;
        ar_opts.slack_floor_s = 0.0f;
        ar_opts.drv_cushion = 0.85f;
        const auto ar_res = ecc_placeopt::opt::runAreaRecovery(ar_eval, cands, ar_opts);
        check(ar_res.deleted_buffers >= 1u && !dv.isInstAlive(rd_buf),
              "AreaRecovery Pass 3 must structurally prune redundant rd_buf without name-prefix block");

        donor_tx.rollback();
        tv.reconcileReclaimedSlots();
        tv.updateIncremental();
        std::cout << "[PASS] structural AreaRecovery & subrow-prioritized enumerateAreaDonors\n";
      }

      // Test C: Depth-0 unbuffered shared-net critical-branch side-load isolation.
      {
        ieco::EcoTransaction iso_tx(dv);
        const auto m_buf4 = dv.findMaster("BUFX4");
        const auto m_nand2 = dv.findMaster("NAND2X1");
        const auto m_dff = dv.findMaster("DFFX1");
        const auto clk_net = dv.findNet("clk");
        const auto launch_ff = dv.createInst("v13_iso_lff", m_dff, {1000, 1000});
        check(dv.connectPin(dv.findInstPin(launch_ff, "CK"), clk_net), "connect iso lff CK");
        const auto n_l = dv.createNet("v13_iso_nl");
        check(dv.connectPin(dv.findInstPin(launch_ff, "Q"), n_l), "connect iso lff Q");

        // Logic gate NAND2X1 directly driving 1 critical NAND2 chain (negative slack) + 4 distant
        // slack-rich BUFX4 side loads (so Phase 0A cannot bypass, exercising Phase 0B directly!).
        const auto drv_g = dv.createInst("v13_iso_drv", m_nand2, {2000, 1000});
        check(dv.connectPin(dv.findInstPin(drv_g, "A"), n_l), "connect iso drv A");
        check(dv.connectPin(dv.findInstPin(drv_g, "B"), n_l), "connect iso drv B");
        const auto n_sh = dv.createNet("v13_iso_shared");
        check(dv.connectPin(dv.findInstPin(drv_g, "Y"), n_sh), "connect iso drv Y");

        // Critical branch: 14 NAND2X1 logic stages -> capture FF (slack < 0 on 1ns clock).
        ieco::NetId cur_n = n_sh;
        ieco::PinId crit_pin = ieco::kInvalidId;
        for (int st = 0; st < 14; ++st) {
          const auto cg =
              dv.createInst("v13_iso_c" + std::to_string(st), m_nand2, {3000 + st * 600, 1000});
          const auto ap = dv.findInstPin(cg, "A");
          const auto bp = dv.findInstPin(cg, "B");
          check(dv.connectPin(ap, cur_n), "connect iso crit A");
          check(dv.connectPin(bp, cur_n), "connect iso crit B");
          if (st == 0) crit_pin = ap;
          const auto nn = dv.createNet("v13_iso_cn" + std::to_string(st));
          check(dv.connectPin(dv.findInstPin(cg, "Y"), nn), "connect iso crit Y");
          parasitics.estimateNetPlacementRc(nn, true);
          tv.markDirtyNet(nn);
          cur_n = nn;
        }
        const auto cff = dv.createInst("v13_iso_cff", m_dff, {12000, 1000});
        check(dv.connectPin(dv.findInstPin(cff, "CK"), clk_net), "connect iso cff CK");
        check(dv.connectPin(dv.findInstPin(cff, "D"), cur_n), "connect iso cff D");

        // 4 distant slack-rich side-load sinks (far away => heavy wire+pin cap on n_sh, positive slack).
        for (int s = 0; s < 4; ++s) {
          const auto sg =
              dv.createInst("v13_iso_s" + std::to_string(s), m_buf4, {30000 + s * 2000, 14000});
          check(dv.connectPin(dv.findInstPin(sg, "A"), n_sh), "connect iso side A");
          const auto sn = dv.createNet("v13_iso_sn" + std::to_string(s));
          check(dv.connectPin(dv.findInstPin(sg, "Y"), sn), "connect iso side Y");
          const auto sff =
              dv.createInst("v13_iso_sff" + std::to_string(s), m_dff, {31000 + s * 2000, 14000});
          check(dv.connectPin(dv.findInstPin(sff, "CK"), clk_net), "connect iso sff CK");
          check(dv.connectPin(dv.findInstPin(sff, "D"), sn), "connect iso sff D");
          parasitics.estimateNetPlacementRc(sn, true);
          tv.markDirtyNet(sn);
        }
        parasitics.estimateNetPlacementRc(n_l, true);
        parasitics.estimateNetPlacementRc(n_sh, true);
        tv.markDirtyNet(n_l);
        tv.markDirtyNet(n_sh);
        tv.updateIncremental();

        const float crit_before = tv.pinWorstSlack(crit_pin, ieco::CornerMode::kLate);
        check(std::isfinite(crit_before) && crit_before < 0.0f,
              "iso test expects critical pin to have negative baseline slack");

        ecc_placeopt::opt::CellCandidates cands;
        cands.build(dv, tv, true);
        ecc_placeopt::analysis::LocalConeEvaluator iso_eval(sess, parasitics);
        const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
        ecc_placeopt::opt::RepeaterTreeOptOptions rto_opts;
        rto_opts.enable_critical_branch_bypass = true;
        rto_opts.enable_dissolve = false;
        rto_opts.enable_parallel_single = false;
        rto_opts.enable_balanced_inv_tree = false;
        rto_opts.enable_balanced_buf_tree = false;
        rto_opts.enable_super_sink_dp = false;
        rto_opts.enable_compact_hfn_tree = false;
        rto_opts.enable_dual_polarity_vg = false;
        rto_opts.check_hold = false;
        rto_opts.use_gr_routes = false;
        rto_opts.max_utilization = 1.0;
        const auto rto_res =
            ecc_placeopt::opt::runRepeaterTreeOpt(iso_eval, scale, cands, rto_opts);
        const float crit_after = tv.pinWorstSlack(crit_pin, ieco::CornerMode::kLate);
        check(rto_res.critical_bypass_wins >= 1u && dv.pinNet(crit_pin) == n_sh &&
                  std::isfinite(crit_after) && crit_after > crit_before + 10e-12f,
              "Depth-0 shared-net side-load isolation must keep critical pin direct and gain >10ps");

        iso_tx.rollback();
        tv.reconcileReclaimedSlots();
        tv.updateIncremental();
        std::cout << "[PASS] Depth-0 shared-net critical-branch side-load isolation (+"
                  << (crit_after - crit_before) * 1e12f << " ps)\n";
      }

      // Test D: AreaRecovery Pass 2 (>64 gates) & Pass 3 (>32 buffers)
      // batch flush must NOT nest inside a speculative TrialScope that rolls back the flush!
      {
        ieco::EcoTransaction ar_batch_tx(dv);
        const auto m_buf1 = dv.findMaster("BUFX1");
        const auto m_buf4 = dv.findMaster("BUFX4");
        const auto m_dff = dv.findMaster("DFFX1");
        const auto clk_net = dv.findNet("clk");

        std::vector<ieco::InstId> batch_bufs;
        std::vector<ieco::NetId> batch_nets;
        // 68 net-disjoint positive-slack BUFX4 single-stage paths -> Pass 2 downsizes all 68
        // (crossing kPass2Batch = 64!), then Pass 3 deletes all 68 (crossing kPass3Batch = 32!).
        for (int i = 0; i < 68; ++i) {
          const int32_t x = 1000 + (i % 17) * 2000;
          const int32_t y = 2000 + (i / 17) * 2000;
          const auto lff = dv.createInst("p0_b02_lff_" + std::to_string(i), m_dff, {x, y});
          const auto cff = dv.createInst("p0_b02_cff_" + std::to_string(i), m_dff, {x + 1200, y});
          const auto b = dv.createInst("p0_b02_buf_" + std::to_string(i), m_buf4, {x + 600, y});
          check(dv.connectPin(dv.findInstPin(lff, "CK"), clk_net), "b02 lff CK");
          check(dv.connectPin(dv.findInstPin(cff, "CK"), clk_net), "b02 cff CK");
          const auto n_in = dv.createNet("p0_b02_nin_" + std::to_string(i));
          const auto n_out = dv.createNet("p0_b02_nout_" + std::to_string(i));
          check(dv.connectPin(dv.findInstPin(lff, "Q"), n_in), "b02 lff Q");
          check(dv.connectPin(dv.findInstPin(b, "A"), n_in), "b02 buf A");
          check(dv.connectPin(dv.findInstPin(b, "Y"), n_out), "b02 buf Y");
          check(dv.connectPin(dv.findInstPin(cff, "D"), n_out), "b02 cff D");
          batch_bufs.push_back(b);
          batch_nets.push_back(n_in);
          batch_nets.push_back(n_out);
        }
        for (auto n : batch_nets) {
          parasitics.estimateNetPlacementRc(n, true);
          tv.markDirtyNet(n);
        }
        tv.updateIncremental();

        ecc_placeopt::opt::CellCandidates cands;
        cands.build(dv, tv, true);
        ecc_placeopt::analysis::LocalConeEvaluator ar_eval(sess, parasitics);

        // Pass 2 batch-boundary persistence check (>= 64 committed AND persisted in DesignView!).
        ecc_placeopt::opt::AreaRecoveryOptions p2_opts;
        p2_opts.run_overdrive_trim = false;
        p2_opts.run_positive_resize = true;
        p2_opts.run_delete_buffer = false;
        p2_opts.zero_displacement_only = false;
        p2_opts.slack_floor_s = 0.0f;
        p2_opts.max_edits = 200;
        p2_opts.drv_cushion = 0.85f;
        const auto p2_res = ecc_placeopt::opt::runAreaRecovery(ar_eval, cands, p2_opts);
        uint32_t persisted_p2 = 0;
        for (auto b : batch_bufs) {
          if (dv.isInstAlive(b) && dv.instMaster(b) == m_buf1) ++persisted_p2;
        }
        check(p2_res.area_resized >= 64u && persisted_p2 >= 64u,
              "AreaRecovery Pass 2: flushed 64-gate batch must persist in DesignView (reported=" +
                  std::to_string(p2_res.area_resized) + ", persisted=" +
                  std::to_string(persisted_p2) + ")");

        // Pass 3 batch-boundary persistence check (>= 32 deleted AND dead in DesignView!).
        ecc_placeopt::opt::AreaRecoveryOptions p3_opts;
        p3_opts.run_overdrive_trim = false;
        p3_opts.run_positive_resize = false;
        p3_opts.run_delete_buffer = true;
        p3_opts.zero_displacement_only = false;
        p3_opts.slack_floor_s = 0.0f;
        p3_opts.max_edits = 200;
        p3_opts.drv_cushion = 0.85f;
        const auto p3_res = ecc_placeopt::opt::runAreaRecovery(ar_eval, cands, p3_opts);
        uint32_t persisted_p3 = 0;
        for (auto b : batch_bufs) {
          if (!dv.isInstAlive(b)) ++persisted_p3;
        }
        check(p3_res.deleted_buffers >= 32u && persisted_p3 >= 32u,
              "AreaRecovery Pass 3: flushed 32-buffer batch must persist in DesignView (reported=" +
                  std::to_string(p3_res.deleted_buffers) + ", persisted=" +
                  std::to_string(persisted_p3) + ")");

        ar_batch_tx.rollback();
        tv.reconcileReclaimedSlots();
        tv.updateIncremental();
        std::cout << "[PASS] AreaRecovery Pass 2 (" << persisted_p2 << ") & Pass 3 ("
                  << persisted_p3 << ") batch flush persistence\n";
      }

      // Test E: RTO must NEVER dissolve an odd-polarity inverter or flip
      // live Boolean polarity across overlapping repeater trees!
      {
        ieco::EcoTransaction rto_pol_tx(dv);
        const auto m_inv1 = dv.findMaster("INVX1");
        const auto m_buf1 = dv.findMaster("BUFX1");
        const auto m_dff = dv.findMaster("DFFX1");
        const auto clk_net = dv.findNet("clk");

        const auto lff = dv.createInst("p0_b03_lff", m_dff, {1000, 1000});
        const auto inv1 = dv.createInst("p0_b03_inv1", m_inv1, {2000, 1000});
        const auto buf2 = dv.createInst("p0_b03_buf2", m_buf1, {3000, 1000});
        const auto cff = dv.createInst("p0_b03_cff", m_dff, {4000, 1000});
        check(dv.connectPin(dv.findInstPin(lff, "CK"), clk_net), "b03 lff CK");
        check(dv.connectPin(dv.findInstPin(cff, "CK"), clk_net), "b03 cff CK");
        const auto n0 = dv.createNet("p0_b03_n0");
        const auto n1 = dv.createNet("p0_b03_n1");
        const auto n2 = dv.createNet("p0_b03_n2");
        check(dv.connectPin(dv.findInstPin(lff, "Q"), n0), "b03 Q");
        check(dv.connectPin(dv.findInstPin(inv1, "A"), n0), "b03 inv1 A");
        check(dv.connectPin(dv.findInstPin(inv1, "Y"), n1), "b03 inv1 Y");
        check(dv.connectPin(dv.findInstPin(buf2, "A"), n1), "b03 buf2 A");
        check(dv.connectPin(dv.findInstPin(buf2, "Y"), n2), "b03 buf2 Y");
        check(dv.connectPin(dv.findInstPin(cff, "D"), n2), "b03 cff D");
        for (auto n : {n0, n1, n2}) {
          parasitics.estimateNetPlacementRc(n, true);
          tv.markDirtyNet(n);
        }
        tv.updateIncremental();

        ecc_placeopt::opt::CellCandidates cands;
        cands.build(dv, tv, true);
        ecc_placeopt::analysis::LocalConeEvaluator rto_eval(sess, parasitics);
        const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
        ecc_placeopt::opt::RepeaterTreeOptOptions rto_opts;
        rto_opts.slack_cutoff_s = 10.0e-9f;
        rto_opts.enable_dissolve = true;
        rto_opts.enable_in_place_polarity_swap = true;
        rto_opts.enable_parallel_single = false;
        rto_opts.enable_balanced_inv_tree = false;
        rto_opts.enable_balanced_buf_tree = false;
        rto_opts.enable_super_sink_dp = false;
        rto_opts.enable_compact_hfn_tree = false;
        rto_opts.enable_dual_polarity_vg = false;
        rto_opts.check_hold = false;
        rto_opts.use_gr_routes = false;
        rto_opts.max_utilization = 1.0;
        (void)ecc_placeopt::opt::runRepeaterTreeOpt(rto_eval, scale, cands, rto_opts);

        // Trace live inversion parity from n0 to cff/D — MUST remain ODD (1 mod 2)!
        uint32_t inv_cnt = 0;
        ieco::NetId cur = dv.pinNet(dv.findInstPin(cff, "D"));
        uint32_t hops = 0;
        while (cur != n0 && hops < 16u) {
          const auto dp = dv.netDriverPin(cur);
          check(dp != ieco::kInvalidId && !dv.pinIsIoPort(dp), "b03 valid driver");
          const auto di = dv.pinInst(dp);
          const auto dm = dv.instMaster(di);
          if (tv.isMasterInverter(dm)) ++inv_cnt;
          else check(tv.isMasterBuffer(dm), "b03 expected repeater");
          ieco::NetId prev = ieco::kInvalidId;
          for (auto p : dv.instPins(di)) {
            if (dv.isPinAlive(p) && dv.pinDir(p) == ieco::PinDir::kInput) prev = dv.pinNet(p);
          }
          cur = prev;
          ++hops;
        }
        check(cur == n0 && (inv_cnt % 2u) == 1u,
              "RTO must preserve exact odd inversion parity on INV->BUF chain!");

        rto_pol_tx.rollback();
        tv.reconcileReclaimedSlots();
        tv.updateIncremental();
        std::cout << "[PASS] RTO odd-polarity dissolve protection\n";
      }

      // Test F: BatchedLowStack fast-screen no-op rejection & large-SoC deterministic schedule
      {
        // 1. Fast screen MUST reject zero-gain and negative trials (no false full-chip escalation)
        check(!ecc_placeopt::opt::batchedLowStackFastScreenWin(1u, 0.0f, 0.0f),
              "singleton zero-gain must not escalate to full incremental");
        check(!ecc_placeopt::opt::batchedLowStackFastScreenWin(16u, 0.0f, 0.0f),
              "batch zero-gain must not escalate to full incremental");
        check(!ecc_placeopt::opt::batchedLowStackFastScreenWin(1u, -0.5e-12f, -10e-12f),
              "singleton negative-gain must not escalate");
        check(!ecc_placeopt::opt::batchedLowStackFastScreenWin(8u, -0.5e-12f, -10e-12f),
              "batch negative-gain must not escalate");
        // Genuine WNS or TNS wins MUST still escalate with wide margin below 2ps/15ps commit gate
        check(ecc_placeopt::opt::batchedLowStackFastScreenWin(1u, 0.5e-12f, 0.0f),
              "singleton +0.5ps WNS win must pass fast screen");
        check(ecc_placeopt::opt::batchedLowStackFastScreenWin(16u, 0.5e-12f, -10e-12f),
              "batch +0.5ps WNS win must pass fast screen");
        check(ecc_placeopt::opt::batchedLowStackFastScreenWin(1u, 0.0f, 5e-12f),
              "singleton +5ps TNS win must pass fast screen");
        check(ecc_placeopt::opt::batchedLowStackFastScreenWin(16u, -3e-12f, 5e-12f),
              "batch +5ps TNS win must pass fast screen");
        // Local watched-cone slack win (>4 hops upstream of capture FF where kLocalProjection
        // reports fd_wns == 0 && fd_tns == 0) MUST still escalate!
        check(ecc_placeopt::opt::batchedLowStackFastScreenWin(1u, 0.0f, 0.0f, 1.0e-12f, 0.0f),
              "singleton local watched-cone WNS win must pass fast screen");
        check(ecc_placeopt::opt::batchedLowStackFastScreenWin(8u, 0.0f, 0.0f, 0.0f, 5.0e-12f),
              "batch local watched-cone TNS win must pass fast screen");
        check(!ecc_placeopt::opt::batchedLowStackFastScreenWin(8u, 0.0f, 0.0f, -1.0e-12f, -2.0e-12f),
              "negative watched-cone slack must not escalate");

        // 2. Complexity-gated schedule: bit-for-bit unchanged below 100k, bounded at >=100k
        ecc_placeopt::opt::BatchedLowStackOptions post_cts_opts;
        post_cts_opts.max_waves = 0u;
        post_cts_opts.max_gates_per_wave = 32u;
        post_cts_opts.convergence_driven = true;
        post_cts_opts.max_wall_seconds = 0.0;

        const auto normal_pol =
            ecc_placeopt::opt::computeBatchedLowStackScalePolicy(50000u, post_cts_opts);
        check(!normal_pol.large_soc && normal_pol.max_gates_per_wave == 32u &&
                  normal_pol.max_split_depth == 6 && normal_pol.max_splits_per_wave == 48u &&
                  normal_pol.max_waves == std::numeric_limits<uint32_t>::max() &&
                  normal_pol.multigate_max_waves == 0u &&
                  normal_pol.multigate_max_cones_per_wave == 0u,
              "<100k scale policy must remain unchanged");

        const auto large_pol =
            ecc_placeopt::opt::computeBatchedLowStackScalePolicy(301595u, post_cts_opts);
        check(large_pol.large_soc && large_pol.max_gates_per_wave == 16u &&
                  large_pol.max_split_depth == 3 && large_pol.max_splits_per_wave == 8u &&
                  large_pol.max_waves == 8u && large_pol.multigate_max_waves == 2u &&
                  large_pol.multigate_max_cones_per_wave == 12u,
              ">=100k scale policy must deterministically bound waves, bisection, and multigate");

        // 3. Relative marginal-gain convergence floor on large SoCs
        const double d_fo4 = 30e-12;
        const double wns = -3.3e-9;
        const double tns = -23.8e-6;
        // +20ps TNS out of -23,800ns is negligible (0.00008%): low-gain on large SoC, not on <100k
        check(!ecc_placeopt::opt::batchedLowStackWaveIsLowGain(0.0, 20e-12, wns, tns, d_fo4, false),
              "<100k absolute FO4 floor must stay unchanged");
        check(ecc_placeopt::opt::batchedLowStackWaveIsLowGain(0.0, 20e-12, wns, tns, d_fo4, true),
              ">=100k relative floor must treat tiny 20ps/23.8us TNS delta as low-gain");
        // Meaningful >=0.3% WNS (+10ps) or >=0.6% TNS (+150ns) MUST continue on large SoC
        check(!ecc_placeopt::opt::batchedLowStackWaveIsLowGain(10e-12, 0.0, wns, tns, d_fo4, true),
              ">=100k relative floor must continue on >=0.3% WNS gain");
        check(!ecc_placeopt::opt::batchedLowStackWaveIsLowGain(0.0, 150e-9, wns, tns, d_fo4, true),
              ">=100k relative floor must continue on >=0.6% TNS gain");
        std::cout << "[PASS] BatchedLowStack fast-screen and large-SoC complexity schedule\n";
      }
    }

    sess.flushAllAndDetach();
    fs::remove_all(tmp);
    std::cout << "ALL P0, PHASE 2 AND ORACLE TESTS PASSED\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FATAL: " << e.what() << "\n";
    return 1;
  }
}
