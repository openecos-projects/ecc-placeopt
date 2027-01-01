// SPDX-License-Identifier: MIT
// Wave 4 verification (pure C++, zero LibTorch, zero Python, zero OpenROAD):
//   1. AbcConeBridge: physical-area genlib builder + high-stack & delay filter +
//      cone extraction + ABC resyn/map (no -A) + formal CEC 100% pass + replaceCone splice
//   2. BufferedNet tree IR + toBufferTreePlan
//   3. Native RepairDesign (DRV clearance + macro-crossing guard 90cbef34f9 + legality)
//   4. Native RemoveBuffers (redundant buffer cleanup preserving IO/clock/dontTouch)
//   5. Native Multi-Tier RepairHold (ab86ae2a08 + 23622a77fe): dual-corner Hold closure
//      to >= 0 with multi-tier fallback & zero new setup/slew violations!
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "PlaceoptSession.h"
#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/db/abc_bridge/abc_liberty_builder.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_extractor.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_splicer.hpp"
#include "ecc_placeopt/legalizer/incremental_abacus.hpp"
#include "ecc_placeopt/legalizer/placement_checker.hpp"
#include "ecc_placeopt/opt/buffering/buffered_net.hpp"
#include "ecc_placeopt/opt/buffering/spatial_hfn.hpp"
#include "ecc_placeopt/opt/buffering/van_ginneken.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/repair/area_recovery.hpp"
#include "ecc_placeopt/opt/repair/remove_buffers.hpp"
#include "ecc_placeopt/opt/repair/repair_design.hpp"
#include "ecc_placeopt/opt/repair/repair_hold.hpp"
#include "ecc_placeopt/opt/repair/repair_setup.hpp"
#include "ecc_placeopt/opt/repair/repeater_tree_opt.hpp"
#include "ecc_placeopt/opt/repair/setup_ops.hpp"
#include "ecc_placeopt/opt/repair/wave_drv_guard.hpp"
#include "ieco/eco_session.hpp"

namespace {

namespace fs = std::filesystem;

void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("test_wave4_abc_repairs failed: " + msg);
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

MACRO BUFX0P5
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.4 0.35 0.6 ; END END Y
END BUFX0P5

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

MACRO DLYX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.65 0.4 0.75 0.6 ; END END Y
END DLYX1

MACRO INVX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.4 0.35 0.6 ; END END Y
END INVX1

MACRO INVX4
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.65 0.4 0.75 0.6 ; END END Y
END INVX4

MACRO NAND2X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN B DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.20 0.4 0.30 0.6 ; END END B
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.45 0.4 0.55 0.6 ; END END Y
END NAND2X1

MACRO AOI21X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A1 DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A1
  PIN A2 DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.20 0.4 0.30 0.6 ; END END A2
  PIN B DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.35 0.4 0.45 0.6 ; END END B
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.65 0.4 0.75 0.6 ; END END Y
END AOI21X1

MACRO AND2X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN B DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.20 0.4 0.30 0.6 ; END END B
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.45 0.4 0.55 0.6 ; END END Y
END AND2X1

MACRO NAND4X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.000 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN B DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.20 0.4 0.30 0.6 ; END END B
  PIN C DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.35 0.4 0.45 0.6 ; END END C
  PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.50 0.4 0.60 0.6 ; END END D
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.85 0.4 0.95 0.6 ; END END Y
END NAND4X1

MACRO DFFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END D
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.40 0.4 0.50 0.6 ; END END CK
  PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.40 0.4 1.50 0.6 ; END END Q
END DFFX1

MACRO SRAM_BLK
  CLASS BLOCK ; ORIGIN 0 0 ; SIZE 4.000 BY 3.000 ; SYMMETRY X Y ;
  PIN CLK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.1 0.1 0.3 0.3 ; END END CLK
END SRAM_BLK

END LIBRARY
)LEF";

std::string makeLiberty(const std::string& lib_name, double voltage, double temp, double scale) {
  auto d = [&](double v) { return std::to_string(v * scale); };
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
      "  cell (BUFX0P5) {\n"
      "    area : 99.0; cell_leakage_power : 6.0;\n"
      "    pin (A) { direction : input; capacitance : 0.003; max_transition : 200.0; }\n"
      "    pin (Y) { direction : output; function : \"A\"; max_capacitance : 0.008; max_transition : 200.0;\n"
      "      timing () { related_pin : \"A\"; timing_sense : positive_unate; timing_type : combinational;\n"
      "        cell_rise (lut_2x2) { values (\"" + d(45) + ", " + d(260) + "\", \"" + d(70) + ", " + d(320) + "\"); }\n"
      "        cell_fall (lut_2x2) { values (\"" + d(44) + ", " + d(250) + "\", \"" + d(68) + ", " + d(310) + "\"); }\n"
      "        rise_transition (lut_2x2) { values (\"" + d(28) + ", " + d(210) + "\", \"" + d(45) + ", " + d(260) + "\"); }\n"
      "        fall_transition (lut_2x2) { values (\"" + d(27) + ", " + d(200) + "\", \"" + d(42) + ", " + d(250) + "\"); }\n"
      "      }\n"
      "    }\n"
      "  }\n"
      "  cell (BUFX1) {\n"
      "    area : 99.0; cell_leakage_power : 10.0;\n"
      "    pin (A) { direction : input; capacitance : 0.004; max_transition : 200.0; }\n"
      "    pin (Y) { direction : output; function : \"A\"; max_capacitance : 0.015; max_transition : 200.0;\n"
      "      timing () { related_pin : \"A\"; timing_sense : positive_unate; timing_type : combinational;\n"
      "        cell_rise (lut_2x2) { values (\"" + d(35) + ", " + d(120) + "\", \"" + d(55) + ", " + d(160) + "\"); }\n"
      "        cell_fall (lut_2x2) { values (\"" + d(34) + ", " + d(116) + "\", \"" + d(54) + ", " + d(156) + "\"); }\n"
      "        rise_transition (lut_2x2) { values (\"" + d(18) + ", " + d(110) + "\", \"" + d(30) + ", " + d(140) + "\"); }\n"
      "        fall_transition (lut_2x2) { values (\"" + d(17) + ", " + d(106) + "\", \"" + d(28) + ", " + d(136) + "\"); }\n"
      "      }\n"
      "    }\n"
      "  }\n"
      "  cell (BUFX4) {\n"
      "    area : 99.0; cell_leakage_power : 35.0;\n"
      "    pin (A) { direction : input; capacitance : 0.008; max_transition : 200.0; }\n"
      "    pin (Y) { direction : output; function : \"A\"; max_capacitance : 0.250; max_transition : 200.0;\n"
      "      timing () { related_pin : \"A\"; timing_sense : positive_unate; timing_type : combinational;\n"
      "        cell_rise (lut_2x2) { values (\"" + d(20) + ", " + d(45) + "\", \"" + d(28) + ", " + d(60) + "\"); }\n"
      "        cell_fall (lut_2x2) { values (\"" + d(19) + ", " + d(43) + "\", \"" + d(27) + ", " + d(58) + "\"); }\n"
      "        rise_transition (lut_2x2) { values (\"" + d(12) + ", " + d(35) + "\", \"" + d(18) + ", " + d(48) + "\"); }\n"
      "        fall_transition (lut_2x2) { values (\"" + d(11) + ", " + d(33) + "\", \"" + d(17) + ", " + d(46) + "\"); }\n"
      "      }\n"
      "    }\n"
      "  }\n"
      "  cell (DLYX1) {\n"
      "    area : 0.80; cell_leakage_power : 12.0;\n"
      "    pin (A) { direction : input; capacitance : 0.005; max_transition : 200.0; }\n"
      "    pin (Y) { direction : output; function : \"A\"; max_capacitance : 0.080; max_transition : 200.0;\n"
      "      timing () { related_pin : \"A\"; timing_sense : positive_unate; timing_type : combinational;\n"
      "        cell_rise (lut_2x2) { values (\"" + d(140) + ", " + d(220) + "\", \"" + d(160) + ", " + d(250) + "\"); }\n"
      "        cell_fall (lut_2x2) { values (\"" + d(136) + ", " + d(216) + "\", \"" + d(156) + ", " + d(246) + "\"); }\n"
      "        rise_transition (lut_2x2) { values (\"" + d(25) + ", " + d(85) + "\", \"" + d(38) + ", " + d(115) + "\"); }\n"
      "        fall_transition (lut_2x2) { values (\"" + d(24) + ", " + d(82) + "\", \"" + d(36) + ", " + d(112) + "\"); }\n"
      "      }\n"
      "    }\n"
      "  }\n"
      "  cell (INVX1) {\n"
      "    area : 0.40; cell_leakage_power : 8.0;\n"
      "    pin (A) { direction : input; capacitance : 0.003; max_transition : 200.0; }\n"
      "    pin (Y) { direction : output; function : \"!A\"; max_capacitance : 0.120; max_transition : 200.0;\n"
      "      timing () { related_pin : \"A\"; timing_sense : negative_unate; timing_type : combinational;\n"
      "        cell_rise (lut_2x2) { values (\"" + d(25) + ", " + d(80) + "\", \"" + d(38) + ", " + d(105) + "\"); }\n"
      "        cell_fall (lut_2x2) { values (\"" + d(24) + ", " + d(76) + "\", \"" + d(36) + ", " + d(100) + "\"); }\n"
      "        rise_transition (lut_2x2) { values (\"" + d(15) + ", " + d(60) + "\", \"" + d(25) + ", " + d(85) + "\"); }\n"
      "        fall_transition (lut_2x2) { values (\"" + d(14) + ", " + d(58) + "\", \"" + d(24) + ", " + d(82) + "\"); }\n"
      "      }\n"
      "    }\n"
      "  }\n"
      "  cell (INVX4) {\n"
      "    area : 0.80; cell_leakage_power : 28.0;\n"
      "    pin (A) { direction : input; capacitance : 0.006; max_transition : 200.0; }\n"
      "    pin (Y) { direction : output; function : \"!A\"; max_capacitance : 0.250; max_transition : 200.0;\n"
      "      timing () { related_pin : \"A\"; timing_sense : negative_unate; timing_type : combinational;\n"
      "        cell_rise (lut_2x2) { values (\"" + d(22) + ", " + d(42) + "\", \"" + d(30) + ", " + d(55) + "\"); }\n"
      "        cell_fall (lut_2x2) { values (\"" + d(21) + ", " + d(40) + "\", \"" + d(29) + ", " + d(53) + "\"); }\n"
      "        rise_transition (lut_2x2) { values (\"" + d(13) + ", " + d(32) + "\", \"" + d(19) + ", " + d(44) + "\"); }\n"
      "        fall_transition (lut_2x2) { values (\"" + d(12) + ", " + d(30) + "\", \"" + d(18) + ", " + d(42) + "\"); }\n"
      "      }\n"
      "    }\n"
      "  }\n"
      "  cell (NAND2X1) {\n"
      "    area : 0.60; cell_leakage_power : 12.0;\n"
      "    pin (A) { direction : input; capacitance : 0.004; max_transition : 200.0; }\n"
      "    pin (B) { direction : input; capacitance : 0.004; max_transition : 200.0; }\n"
      "    pin (Y) { direction : output; function : \"!(A & B)\"; max_capacitance : 0.120; max_transition : 200.0;\n"
      "      timing () { related_pin : \"A\"; timing_sense : negative_unate; timing_type : combinational;\n"
      "        cell_rise (lut_2x2) { values (\"" + d(30) + ", " + d(90) + "\", \"" + d(45) + ", " + d(120) + "\"); }\n"
      "        cell_fall (lut_2x2) { values (\"" + d(32) + ", " + d(94) + "\", \"" + d(48) + ", " + d(124) + "\"); }\n"
      "        rise_transition (lut_2x2) { values (\"" + d(16) + ", " + d(65) + "\", \"" + d(28) + ", " + d(90) + "\"); }\n"
      "        fall_transition (lut_2x2) { values (\"" + d(17) + ", " + d(68) + "\", \"" + d(29) + ", " + d(92) + "\"); }\n"
      "      }\n"
      "      timing () { related_pin : \"B\"; timing_sense : negative_unate; timing_type : combinational;\n"
      "        cell_rise (lut_2x2) { values (\"" + d(30) + ", " + d(90) + "\", \"" + d(45) + ", " + d(120) + "\"); }\n"
      "        cell_fall (lut_2x2) { values (\"" + d(32) + ", " + d(94) + "\", \"" + d(48) + ", " + d(124) + "\"); }\n"
      "        rise_transition (lut_2x2) { values (\"" + d(16) + ", " + d(65) + "\", \"" + d(28) + ", " + d(90) + "\"); }\n"
      "        fall_transition (lut_2x2) { values (\"" + d(17) + ", " + d(68) + "\", \"" + d(29) + ", " + d(92) + "\"); }\n"
      "      }\n"
      "    }\n"
      "  }\n"
      "  cell (AOI21X1) {\n"
      "    area : 0.80; cell_leakage_power : 16.0;\n"
      "    pin (A1) { direction : input; capacitance : 0.004; max_transition : 200.0; }\n"
      "    pin (A2) { direction : input; capacitance : 0.004; max_transition : 200.0; }\n"
      "    pin (B)  { direction : input; capacitance : 0.004; max_transition : 200.0; }\n"
      "    pin (Y)  { direction : output; function : \"!((A1 & A2) | B)\"; max_capacitance : 0.120; max_transition : 200.0;\n"
      "      timing () { related_pin : \"A1\"; timing_sense : negative_unate; timing_type : combinational;\n"
      "        cell_rise (lut_2x2) { values (\"" + d(40) + ", " + d(110) + "\", \"" + d(55) + ", " + d(140) + "\"); }\n"
      "        cell_fall (lut_2x2) { values (\"" + d(42) + ", " + d(114) + "\", \"" + d(58) + ", " + d(144) + "\"); }\n"
      "        rise_transition (lut_2x2) { values (\"" + d(18) + ", " + d(70) + "\", \"" + d(30) + ", " + d(95) + "\"); }\n"
      "        fall_transition (lut_2x2) { values (\"" + d(19) + ", " + d(72) + "\", \"" + d(31) + ", " + d(98) + "\"); }\n"
      "      }\n"
      "      timing () { related_pin : \"A2\"; timing_sense : negative_unate; timing_type : combinational;\n"
      "        cell_rise (lut_2x2) { values (\"" + d(36) + ", " + d(100) + "\", \"" + d(50) + ", " + d(130) + "\"); }\n"
      "        cell_fall (lut_2x2) { values (\"" + d(38) + ", " + d(104) + "\", \"" + d(52) + ", " + d(134) + "\"); }\n"
      "        rise_transition (lut_2x2) { values (\"" + d(17) + ", " + d(68) + "\", \"" + d(29) + ", " + d(92) + "\"); }\n"
      "        fall_transition (lut_2x2) { values (\"" + d(18) + ", " + d(70) + "\", \"" + d(30) + ", " + d(94) + "\"); }\n"
      "      }\n"
      "      timing () { related_pin : \"B\"; timing_sense : negative_unate; timing_type : combinational;\n"
      "        cell_rise (lut_2x2) { values (\"" + d(26) + ", " + d(82) + "\", \"" + d(40) + ", " + d(112) + "\"); }\n"
      "        cell_fall (lut_2x2) { values (\"" + d(28) + ", " + d(84) + "\", \"" + d(42) + ", " + d(116) + "\"); }\n"
      "        rise_transition (lut_2x2) { values (\"" + d(15) + ", " + d(62) + "\", \"" + d(26) + ", " + d(86) + "\"); }\n"
      "        fall_transition (lut_2x2) { values (\"" + d(16) + ", " + d(64) + "\", \"" + d(27) + ", " + d(88) + "\"); }\n"
      "      }\n"
      "    }\n"
      "  }\n"
      "  cell (AND2X1) {\n"
      "    area : 0.60; cell_leakage_power : 14.0;\n"
      "    pin (A) { direction : input; capacitance : 0.004; max_transition : 200.0; }\n"
      "    pin (B) { direction : input; capacitance : 0.004; max_transition : 200.0; }\n"
      "    pin (Y) { direction : output; function : \"A & B\"; max_capacitance : 0.120; max_transition : 200.0;\n"
      "      timing () { related_pin : \"A\"; timing_sense : positive_unate; timing_type : combinational;\n"
      "        cell_rise (lut_2x2) { values (\"" + d(36) + ", " + d(100) + "\", \"" + d(50) + ", " + d(130) + "\"); }\n"
      "        cell_fall (lut_2x2) { values (\"" + d(35) + ", " + d(98) + "\", \"" + d(49) + ", " + d(128) + "\"); }\n"
      "        rise_transition (lut_2x2) { values (\"" + d(18) + ", " + d(70) + "\", \"" + d(30) + ", " + d(95) + "\"); }\n"
      "        fall_transition (lut_2x2) { values (\"" + d(17) + ", " + d(68) + "\", \"" + d(29) + ", " + d(92) + "\"); }\n"
      "      }\n"
      "      timing () { related_pin : \"B\"; timing_sense : positive_unate; timing_type : combinational;\n"
      "        cell_rise (lut_2x2) { values (\"" + d(36) + ", " + d(100) + "\", \"" + d(50) + ", " + d(130) + "\"); }\n"
      "        cell_fall (lut_2x2) { values (\"" + d(35) + ", " + d(98) + "\", \"" + d(49) + ", " + d(128) + "\"); }\n"
      "        rise_transition (lut_2x2) { values (\"" + d(18) + ", " + d(70) + "\", \"" + d(30) + ", " + d(95) + "\"); }\n"
      "        fall_transition (lut_2x2) { values (\"" + d(17) + ", " + d(68) + "\", \"" + d(29) + ", " + d(92) + "\"); }\n"
      "      }\n"
      "    }\n"
      "  }\n"
      "  cell (NAND4X1) {\n"
      "    area : 1.00; cell_leakage_power : 20.0;\n"
      "    pin (A) { direction : input; capacitance : 0.004; max_transition : 200.0; }\n"
      "    pin (B) { direction : input; capacitance : 0.004; max_transition : 200.0; }\n"
      "    pin (C) { direction : input; capacitance : 0.004; max_transition : 200.0; }\n"
      "    pin (D) { direction : input; capacitance : 0.004; max_transition : 200.0; }\n"
      "    pin (Y) { direction : output; function : \"!(A & B & C & D)\"; max_capacitance : 0.120; max_transition : 200.0;\n"
      "      timing () { related_pin : \"A\"; timing_sense : negative_unate; timing_type : combinational;\n"
      "        cell_rise (lut_2x2) { values (\"" + d(55) + ", " + d(150) + "\", \"" + d(75) + ", " + d(190) + "\"); }\n"
      "        cell_fall (lut_2x2) { values (\"" + d(60) + ", " + d(160) + "\", \"" + d(80) + ", " + d(200) + "\"); }\n"
      "        rise_transition (lut_2x2) { values (\"" + d(24) + ", " + d(100) + "\", \"" + d(38) + ", " + d(130) + "\"); }\n"
      "        fall_transition (lut_2x2) { values (\"" + d(26) + ", " + d(105) + "\", \"" + d(40) + ", " + d(135) + "\"); }\n"
      "      }\n"
      "    }\n"
      "  }\n"
      "  cell (DFFX1) {\n"
      "    area : 1.60; cell_leakage_power : 40.0;\n"
      "    ff (IQ, IQN) { clocked_on : \"CK\"; next_state : \"D\"; }\n"
      "    pin (CK) { direction : input; clock : true; capacitance : 0.006; }\n"
      "    pin (D) { direction : input; capacitance : 0.004; max_transition : 200.0;\n"
      "      timing () { related_pin : \"CK\"; timing_type : setup_rising;\n"
      "        rise_constraint (chk_2x2) { values (\"25.0, 30.0\", \"30.0, 35.0\"); }\n"
      "        fall_constraint (chk_2x2) { values (\"25.0, 30.0\", \"30.0, 35.0\"); }\n"
      "      }\n"
      "      timing () { related_pin : \"CK\"; timing_type : hold_rising;\n"
      "        rise_constraint (chk_2x2) { values (\"95.0, 100.0\", \"100.0, 105.0\"); }\n"
      "        fall_constraint (chk_2x2) { values (\"95.0, 100.0\", \"100.0, 105.0\"); }\n"
      "      }\n"
      "    }\n"
      "    pin (Q) { direction : output; function : \"IQ\"; max_capacitance : 0.150; max_transition : 200.0;\n"
      "      timing () { related_pin : \"CK\"; timing_sense : non_unate; timing_type : rising_edge;\n"
      "        cell_rise (lut_2x2) { values (\"" + d(50) + ", " + d(110) + "\", \"" + d(70) + ", " + d(140) + "\"); }\n"
      "        cell_fall (lut_2x2) { values (\"" + d(48) + ", " + d(106) + "\", \"" + d(68) + ", " + d(136) + "\"); }\n"
      "        rise_transition (lut_2x2) { values (\"" + d(18) + ", " + d(70) + "\", \"" + d(28) + ", " + d(95) + "\"); }\n"
      "        fall_transition (lut_2x2) { values (\"" + d(17) + ", " + d(68) + "\", \"" + d(27) + ", " + d(92) + "\"); }\n"
      "      }\n"
      "    }\n"
      "  }\n"
      "  cell (SRAM_BLK) {\n"
      "    area : 12.0; cell_leakage_power : 100.0; is_macro_cell : true;\n"
      "    pin (CLK) { direction : input; clock : true; capacitance : 0.010; }\n"
      "  }\n"
      "}\n";
}

const char* kDef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN wave4_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 40000 10000 ) ;
ROW ROW_0 core 1000 1000 N DO 180 BY 1 STEP 200 0 ;
ROW ROW_1 core 1000 2000 FS DO 180 BY 1 STEP 200 0 ;
ROW ROW_2 core 1000 3000 N DO 180 BY 1 STEP 200 0 ;
ROW ROW_3 core 1000 4000 FS DO 180 BY 1 STEP 200 0 ;
ROW ROW_4 core 1000 5000 N DO 180 BY 1 STEP 200 0 ;
ROW ROW_5 core 1000 6000 FS DO 180 BY 1 STEP 200 0 ;
PINS 4 ;
  - clk + NET clk + DIRECTION INPUT + USE CLOCK + PLACED ( 0 1000 ) N ;
  - a_in + NET a_in + DIRECTION INPUT + USE SIGNAL + PLACED ( 0 2000 ) N ;
  - b_in + NET b_in + DIRECTION INPUT + USE SIGNAL + PLACED ( 0 3000 ) N ;
  - y_out + NET y_out + DIRECTION OUTPUT + USE SIGNAL + PLACED ( 39000 2000 ) N ;
END PINS
COMPONENTS 16 ;
  - u_ff_a DFFX1 + PLACED ( 1200 2000 ) FS ;
  - u_ff_b DFFX1 + PLACED ( 1200 3000 ) N ;
  - u_ff_hold_dst DFFX1 + PLACED ( 3200 3000 ) N ;
  - u_inv1 INVX1 + PLACED ( 4000 2000 ) FS ;
  - u_inv2 INVX1 + PLACED ( 4800 2000 ) FS ;
  - u_nand NAND2X1 + PLACED ( 5600 2000 ) FS ;
  - u_inv3 INVX1 + PLACED ( 6400 2000 ) FS ;
  - u_drv_weak BUFX1 + PLACED ( 7600 2000 ) FS ;
  - u_sink1 BUFX1 + PLACED ( 26000 2000 ) FS ;
  - u_sink2 BUFX1 + PLACED ( 26000 3000 ) N ;
  - u_sink3 BUFX1 + PLACED ( 26000 4000 ) FS ;
  - u_sink4 BUFX1 + PLACED ( 26000 5000 ) N ;
  - u_red_buf BUFX1 + PLACED ( 28000 2000 ) FS ;
  - u_ff_out DFFX1 + PLACED ( 30000 2000 ) FS ;
  - u_fixed_buf BUFX1 + FIXED ( 24000 5000 ) N ;
  - u_macro SRAM_BLK + FIXED ( 14000 1000 ) N ;
END COMPONENTS
NETS 17 ;
  - clk ( PIN clk ) ( u_ff_a CK ) ( u_ff_b CK ) ( u_ff_hold_dst CK ) ( u_ff_out CK ) ( u_macro CLK ) + USE CLOCK ;
  - a_in ( PIN a_in ) ( u_ff_a D ) + USE SIGNAL ;
  - b_in ( PIN b_in ) ( u_ff_b D ) + USE SIGNAL ;
  - n_qa ( u_ff_a Q ) ( u_inv1 A ) + USE SIGNAL ;
  - n_qb ( u_ff_b Q ) ( u_nand B ) ( u_ff_hold_dst D ) + USE SIGNAL ;
  - n_i1 ( u_inv1 Y ) ( u_inv2 A ) + USE SIGNAL ;
  - n_i2 ( u_inv2 Y ) ( u_nand A ) + USE SIGNAL ;
  - n_nd ( u_nand Y ) ( u_inv3 A ) + USE SIGNAL ;
  - n_cone_out ( u_inv3 Y ) ( u_drv_weak A ) + USE SIGNAL ;
  - n_long ( u_drv_weak Y ) ( u_sink1 A ) ( u_sink2 A ) ( u_sink3 A ) ( u_sink4 A ) + USE SIGNAL ;
  - n_s1 ( u_sink1 Y ) ( u_red_buf A ) + USE SIGNAL ;
  - n_s2 ( u_sink2 Y ) + USE SIGNAL ;
  - n_s3 ( u_sink3 Y ) + USE SIGNAL ;
  - n_s4 ( u_sink4 Y ) ( u_fixed_buf A ) + USE SIGNAL ;
  - n_fixed_out ( u_fixed_buf Y ) + USE SIGNAL ;
  - n_to_ff ( u_red_buf Y ) ( u_ff_out D ) + USE SIGNAL ;
  - y_out ( u_ff_out Q ) ( PIN y_out ) + USE SIGNAL ;
END NETS
END DESIGN
)DEF";

const char* kSdc = R"SDC(
create_clock -name core_clk -period 600.0 [get_ports clk]
set_input_delay -clock core_clk 10.0 [get_ports a_in]
set_input_delay -clock core_clk 10.0 [get_ports b_in]
set_output_delay -clock core_clk 15.0 [get_ports y_out]
)SDC";

}  // namespace

int main() {
  const fs::path work_dir =
      fs::temp_directory_path() / ("ecc_wave4_" + std::to_string(getpid()));
  fs::create_directories(work_dir);

  try {
    const fs::path tech_lef = work_dir / "tech.lef";
    const fs::path cell_lef = work_dir / "cells.lef";
    const fs::path max_lib = work_dir / "typ.lib";
    const fs::path min_lib = work_dir / "min.lib";
    const fs::path def_path = work_dir / "design.def";
    const fs::path sdc_path = work_dir / "design.sdc";
    writeText(tech_lef, kTechLef);
    writeText(cell_lef, kCellLef);
    writeText(max_lib, makeLiberty("typ_lib", 0.70, 25.0, 1.0));
    writeText(min_lib, makeLiberty("min_lib", 0.77, 0.0, 0.55));
    writeText(def_path, kDef);
    writeText(sdc_path, kSdc);

    check(ecc_placeopt_native::initConfig({{}, work_dir / "out", work_dir / "feat"}),
          "initConfig failed");
    check(ecc_placeopt_native::initTechLef(tech_lef), "initTechLef failed");
    check(ecc_placeopt_native::initLef({cell_lef}), "initLef failed");
    check(ecc_placeopt_native::readDef(def_path), "readDef failed");

    ecc_placeopt_native::PlaceTimingInputs ti;
    ti.lib_paths = {max_lib};
    ti.sdc_path = sdc_path;
    ti.work_dir = work_dir / "sta_work";
    ti.timing_mode = "complete";
    ecc_placeopt_native::preparePlaceTiming(ti);

    {
      ieco::EcoSession session;
      auto& dv = session.design();
      auto& tv = session.timing();
      check(dv.attachFromCurrentIdm(), "attachFromCurrentIdm failed");
      check(tv.attachFromCurrentIsta(), "attachFromCurrentIsta failed");
      check(tv.loadMinCornerLiberty({min_lib.string()}), "loadMinCornerLiberty failed");

      const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
      ecc_placeopt::analysis::ParasiticEstimator est(dv, tv, &session.routing());
      est.estimateAllPlacementRc();
      tv.updateIncremental();

      ecc_placeopt::legalizer::IncrementalAbacus abacus;
      check(abacus.init(dv), "IncrementalAbacus::init failed");

      // ----------------------------------------------------------------------
      // 1. AbcConeBridge: physical-area genlib + high-stack/delay filter +
      //    cone extraction + ABC resyn/map (no -A) + formal CEC + replaceCone!
      // ----------------------------------------------------------------------
      ecc_placeopt::abc_bridge::AbcLibraryOptions lib_opts;
      lib_opts.max_stack_depth = 3;
      lib_opts.exclude_delay_cells = true;
      const auto genlib = ecc_placeopt::abc_bridge::buildGenlibFromIeco(dv, tv, lib_opts);
      check(genlib.gate_count >= 4, "expected >= 4 combinational gates in genlib");
      check(genlib.gate_name_to_master.count("NAND4X1") == 0,
            "4-stack NAND4X1 must be filtered by max_stack_depth=3");
      check(genlib.gate_name_to_master.count("DLYX1") == 0,
            "DLYX1 must be excluded by exclude_delay_cells=true");
      // Verify physical LEF area (0.40 um^2) was emitted instead of bogus Liberty area (99.0)!
      check(genlib.genlib_text.find("GATE BUFX1 0.400000") != std::string::npos,
            "AbcLibertyBuilder must emit physical LEF area (PR #600 fix)");

      const ieco::InstId seed_inv3 = dv.findInst("u_inv3");
      std::vector<ieco::InstId> seeds = {seed_inv3};
      const auto cone = ecc_placeopt::abc_bridge::collectCombinationalCone(dv, tv, seeds);
      check(cone.valid() && cone.cone_insts.size() == 4,
            "expected 4-gate cone (u_inv1, u_inv2, u_nand, u_inv3)");

      // 1b. Slack-filtered localized critical sub-cone extraction: mark u_inv1 off-critical
      //     (+50ps) and verify collectCombinationalCone prunes u_inv1 into a cone PI while
      //     preserving formal CEC on the 3-gate critical sub-cone!
      {
        const ieco::InstId u_inv1 = dv.findInst("u_inv1");
        const ieco::InstId u_inv2 = dv.findInst("u_inv2");
        const ieco::InstId u_nand = dv.findInst("u_nand");
        std::unordered_map<ieco::InstId, float> sl_map{
            {seed_inv3, -200e-12f}, {u_nand, -180e-12f}, {u_inv2, -160e-12f}, {u_inv1, +50e-12f}};
        ecc_placeopt::abc_bridge::ConeExtractOptions loc_opts;
        loc_opts.max_fanin_hops = 8;
        loc_opts.max_cone_insts = 32;
        loc_opts.max_pi_count = 32;
        loc_opts.filter_fanin_by_slack = true;
        loc_opts.fanin_max_slack_s = -50e-12f;
        loc_opts.inst_slack_override = &sl_map;
        const auto sub_cone =
            ecc_placeopt::abc_bridge::collectCombinationalCone(dv, tv, seeds, loc_opts);
        check(sub_cone.valid() && sub_cone.cone_insts.size() == 3,
              "slack-filtered sub-cone must exclude off-critical u_inv1 and keep 3 critical gates");
        check(std::find(sub_cone.cone_insts.begin(), sub_cone.cone_insts.end(), u_inv1) ==
                  sub_cone.cone_insts.end(),
              "off-critical u_inv1 must not be inside localized critical sub-cone");
        ecc_placeopt::abc_bridge::ConeResynOptions sub_ropts;
        sub_ropts.verify_cec = true;
        sub_ropts.max_area_ratio = 2.0;
        const auto sub_res =
            ecc_placeopt::abc_bridge::resynthesizeCone(dv, tv, genlib, sub_cone, sub_ropts);
        check(sub_res.success && sub_res.cec_passed,
              "localized critical sub-cone resynthesis must pass formal CEC");
      }

      // 1c. HFN inverter protection + arrival-aware ABC resynthesis:
      //     Build midhfn_0 (INVX1, late +400ps) feeding (((late & e1) & e2) & e3)
      //     where e1, e2, e3 arrive early (0ps). Verify:
      //       (i)  collectCombinationalCone excludes midhfn_0 and treats its output as a cone PI;
      //       (ii) cone.has_pi_arrivals captures the 400ps spread;
      //       (iii) arrival-aware ABC pushes `late` shallow near the PO and passes formal CEC!
      {
        ieco::EcoTransaction tx_1c(dv);
        const ieco::MasterId m_inv = dv.findMaster("INVX1");
        const ieco::MasterId m_and2 = dv.findMaster("AND2X1");
        check(m_inv != ieco::kInvalidId && m_and2 != ieco::kInvalidId, "missing INVX1/AND2X1");
        const ieco::NetId n_a = dv.findNet("a_in");
        const ieco::NetId n_b = dv.findNet("b_in");
        const ieco::NetId n_qa = dv.findNet("n_qa");
        const ieco::NetId n_qb = dv.findNet("n_qb");
        check(n_a != ieco::kInvalidId && n_b != ieco::kInvalidId && n_qa != ieco::kInvalidId &&
                  n_qb != ieco::kInvalidId,
              "missing base nets for 1c");
        const ieco::NetId n_late = dv.createNet("n_1c_late");
        const ieco::NetId n_g1 = dv.createNet("n_1c_g1");
        const ieco::NetId n_g2 = dv.createNet("n_1c_g2");
        const ieco::NetId n_g3 = dv.createNet("n_1c_g3");
        const ieco::InstId hfn_inv = dv.createInst("midhfn_test_inv", m_inv, {2000, 1000});
        const ieco::InstId g1 = dv.createInst("u_1c_g1", m_and2, {3000, 1000});
        const ieco::InstId g2 = dv.createInst("u_1c_g2", m_and2, {4000, 1000});
        const ieco::InstId g3 = dv.createInst("u_1c_g3", m_and2, {5000, 1000});
        const ieco::InstId sink_inv = dv.createInst("u_1c_sink", m_inv, {6000, 1000});
        auto conn = [&](ieco::InstId iid, std::string_view term, ieco::NetId nid) {
          for (ieco::PinId p : dv.instPins(iid)) {
            if (dv.isPinAlive(p) && dv.pinTermName(p) == term) {
              check(dv.connectPin(p, nid), "connectPin failed");
              return;
            }
          }
          check(false, "missing term " + std::string(term));
        };
        conn(hfn_inv, "A", n_a);
        conn(hfn_inv, "Y", n_late);
        conn(g1, "A", n_late);
        conn(g1, "B", n_b);
        conn(g1, "Y", n_g1);
        conn(g2, "A", n_g1);
        conn(g2, "B", n_qa);
        conn(g2, "Y", n_g2);
        conn(g3, "A", n_g2);
        conn(g3, "B", n_qb);
        conn(g3, "Y", n_g3);
        conn(sink_inv, "A", n_g3);

        std::unordered_map<ieco::NetId, std::pair<float, float>> arr_ov{
            {n_late, {450e-12f, 450e-12f}},
            {n_b, {50e-12f, 50e-12f}},
            {n_qa, {50e-12f, 50e-12f}},
            {n_qb, {50e-12f, 50e-12f}},
        };
        std::unordered_map<ieco::NetId, std::pair<float, float>> req_ov{
            {n_late, {600e-12f, -100e-12f}},
            {n_b, {600e-12f, 200e-12f}},
            {n_qa, {600e-12f, 200e-12f}},
            {n_qb, {600e-12f, 200e-12f}},
            {n_g3, {600e-12f, -100e-12f}},
        };
        ecc_placeopt::abc_bridge::ConeExtractOptions arr_opts;
        arr_opts.max_fanin_hops = 8;
        arr_opts.max_cone_insts = 32;
        arr_opts.max_pi_count = 32;
        arr_opts.exclude_hfn_inv_trees = true;
        arr_opts.exclude_hfn_buf_trees = true;
        arr_opts.net_arrival_override = &arr_ov;
        arr_opts.net_req_slack_override = &req_ov;
        std::vector<ieco::InstId> s1c = {g3};
        const auto c1c = ecc_placeopt::abc_bridge::collectCombinationalCone(dv, tv, s1c, arr_opts);
        check(c1c.valid(), "1c cone extraction failed");
        check(std::find(c1c.cone_insts.begin(), c1c.cone_insts.end(), hfn_inv) ==
                  c1c.cone_insts.end(),
              "midhfn_test_inv must be excluded from ABC cone extraction");
        check(c1c.pi_net_to_idx.count(n_late) == 1,
              "midhfn_test_inv output net must become a cone PI");
        check(c1c.has_pi_arrivals, "1c cone must record non-uniform PI arrivals");
        const uint32_t late_pi_idx = c1c.pi_net_to_idx.at(n_late);
        check(c1c.pi_arrival_ps[late_pi_idx].first >= 350.0f,
              "late PI arrival offset must be ~400ps");

        ecc_placeopt::abc_bridge::ConeParetoOptions p1c;
        p1c.verify_cec = true;
        p1c.min_delay_gain_pct = 5.0;
        p1c.max_gate_expansion_ratio = 3.0;
        p1c.name_prefix = "abc_arr_1c";
        const auto r1c =
            ecc_placeopt::abc_bridge::resynthesizeConePareto(dv, tv, genlib, c1c, p1c);
        std::cout << "ArrivalAwareABC (1c): orig=" << r1c.orig_delay_ps
                  << "ps -> mapped=" << r1c.mapped_delay_ps << "ps (gates "
                  << r1c.orig_gate_count << "->" << r1c.mapped_gate_count
                  << ", cec=" << (r1c.cec_passed ? "PASS" : "FAIL") << ")\n";
        check(r1c.success && r1c.cec_passed,
              "arrival-aware ABC Pareto must succeed and pass formal CEC: " + r1c.message);
        check(r1c.mapped_delay_ps < r1c.orig_delay_ps - 15.0,
              "arrival-aware ABC must shorten late-PI path significantly");
        tx_1c.rollback();
      }

      // 1d. Whole-cone unified extraction with exclude_hfn_inv_trees=false:
      //     midhfn_1 -> midhfn_2 mid-path INV pair must NOT chop a whole FF-to-FF cone in half!
      {
        ieco::EcoTransaction tx_1d(dv);
        const ieco::MasterId m_inv = dv.findMaster("INVX1");
        const ieco::MasterId m_and2 = dv.findMaster("AND2X1");
        const ieco::NetId n_a = dv.findNet("a_in");
        const ieco::NetId n_b = dv.findNet("b_in");
        const ieco::NetId n_qa = dv.findNet("n_qa");
        const ieco::NetId n_u1 = dv.createNet("n_1d_u1");
        const ieco::NetId n_h1 = dv.createNet("n_1d_h1");
        const ieco::NetId n_h2 = dv.createNet("n_1d_h2");
        const ieco::NetId n_out = dv.createNet("n_1d_out");
        const ieco::InstId g_up = dv.createInst("u_1d_up", m_and2, {2000, 1000});
        const ieco::InstId h1 = dv.createInst("midhfn_opt_1d_1", m_inv, {3000, 1000});
        const ieco::InstId h2 = dv.createInst("midhfn_opt_1d_2", m_inv, {4000, 1000});
        const ieco::InstId g_dn = dv.createInst("u_1d_dn", m_and2, {5000, 1000});
        const ieco::InstId sink = dv.createInst("u_1d_sink", m_inv, {6000, 1000});
        auto conn1d = [&](ieco::InstId iid, std::string_view term, ieco::NetId nid) {
          for (ieco::PinId p : dv.instPins(iid)) {
            if (dv.isPinAlive(p) && dv.pinTermName(p) == term) {
              check(dv.connectPin(p, nid), "1d connectPin failed");
              return;
            }
          }
          check(false, "1d missing term");
        };
        conn1d(g_up, "A", n_a);
        conn1d(g_up, "B", n_b);
        conn1d(g_up, "Y", n_u1);
        conn1d(h1, "A", n_u1);
        conn1d(h1, "Y", n_h1);
        conn1d(h2, "A", n_h1);
        conn1d(h2, "Y", n_h2);
        conn1d(g_dn, "A", n_h2);
        conn1d(g_dn, "B", n_qa);
        conn1d(g_dn, "Y", n_out);
        conn1d(sink, "A", n_out);

        ecc_placeopt::abc_bridge::ConeExtractOptions wc_opts;
        wc_opts.max_fanin_hops = 8;
        wc_opts.max_cone_insts = 32;
        wc_opts.max_pi_count = 32;
        wc_opts.exclude_hfn_inv_trees = false;
        wc_opts.exclude_hfn_buf_trees = false;
        std::vector<ieco::InstId> s1d = {g_dn};
        const auto c1d = ecc_placeopt::abc_bridge::collectCombinationalCone(dv, tv, s1d, wc_opts);
        check(c1d.valid(), "1d unified cone extraction failed");
        check(std::find(c1d.cone_insts.begin(), c1d.cone_insts.end(), g_up) != c1d.cone_insts.end(),
              "1d: exclude_hfn_inv_trees=false must pull upstream g_up across midhfn_opt INV pair");
        check(c1d.pi_net_to_idx.count(n_h2) == 0,
              "1d: midhfn_opt INV pair output must NOT become an artificial frozen cone PI");
        tx_1d.rollback();
      }

      ecc_placeopt::abc_bridge::ConeResynOptions ropts;
      ropts.verify_cec = true;
      ropts.max_area_ratio = 1.5;
      const auto rres = ecc_placeopt::abc_bridge::resynthesizeCone(dv, tv, genlib, cone, ropts);
      std::cout << "AbcConeBridge: orig_gates=" << rres.orig_gate_count
                << " -> mapped_gates=" << rres.mapped_gate_count
                << ", cec=" << (rres.cec_passed ? "PASS" : "FAIL")
                << ", area=" << rres.orig_area_um2 << " -> " << rres.mapped_area_um2 << " um^2\n";
      check(rres.success && rres.cec_passed, "AbcConeBridge resyn + CEC failed: " + rres.message);
      check(rres.mapped_gate_count < rres.orig_gate_count,
            "ABC must simplify INV->INV->NAND2->INV into fewer gates");

      {
        ieco::EcoTransaction tx(dv);
        const auto edit = ecc_placeopt::abc_bridge::spliceConeIntoDesign(dv, cone, rres.mapped_cone);
        check(edit.ok && edit.removed_insts.size() == 4 && !edit.created_insts.empty(),
              "spliceConeIntoDesign failed: " + edit.message);
        tx.commit();
      }
      // Rebuild Abacus after structural cone replacement
      check(abacus.init(dv), "Abacus re-init after replaceCone failed");
      est.estimateAllPlacementRc();
      tv.updateIncremental();

      // ----------------------------------------------------------------------
      // 2. BufferedNet tree IR check
      // ----------------------------------------------------------------------
      const ieco::NetId n_long = dv.findNet("n_long");
      auto bnet = ecc_placeopt::opt::buildBufferedNetTree(n_long, dv, tv, est, nullptr, false);
      check(bnet != nullptr && bnet->fanout == 4, "BufferedNet tree must capture all 4 sinks");
      auto plan = ecc_placeopt::opt::toBufferTreePlan(n_long, bnet);
      check(plan.nodes.empty(), "unbuffered tree must yield 0 buffer plan nodes");

      // ----------------------------------------------------------------------
      // 3. Native RepairDesign (DRV repair + macro-crossing guard + legality)
      // ----------------------------------------------------------------------
      // n_long is driven by weak BUFX1 (max_cap=15fF) across SRAM_BLK to 4 sinks (>16fF + wire!)
      const auto gm_pre_rd = tv.globalMetrics();
      check(gm_pre_rd.cap_violations > 0, "expected initial cap DRV violation on n_long");
      ecc_placeopt::opt::RepairDesignOptions rd_opts;
      rd_opts.enable_macro_crossing_guard = true;
      const auto rd_res = ecc_placeopt::opt::runRepairDesign(session, est, scale, &abacus, rd_opts);
      std::cout << "RepairDesign: resized=" << rd_res.resized_drivers
                << ", bufs=" << rd_res.inserted_buffers
                << ", cap_vios=" << rd_res.cap_vios_before << "->" << rd_res.cap_vios_after
                << ", slew_vios=" << rd_res.slew_vios_before << "->" << rd_res.slew_vios_after << "\n";
      check(rd_res.cap_vios_after == 0 && rd_res.slew_vios_after == 0,
            "RepairDesign must clear cap & slew violations");
      check(ecc_placeopt::legalizer::checkPlacement(dv).legal(),
            "placement must remain 100% legal after RepairDesign");

      // ----------------------------------------------------------------------
      // 4. Native RemoveBuffers
      // ----------------------------------------------------------------------
      const uint32_t alive_before_rb = dv.aliveInstCount();
      const auto rb_res = ecc_placeopt::opt::removeRedundantBuffers(session, &abacus);
      std::cout << "RemoveBuffers: removed=" << rb_res.removed_count << "\n";
      check(rb_res.removed_count >= 1 && dv.aliveInstCount() < alive_before_rb,
            "RemoveBuffers must remove redundant combinational buffer u_red_buf");
      est.estimateAllPlacementRc();
      tv.updateIncremental();

      // ----------------------------------------------------------------------
      // 5. Multi-Tier RepairHold (ab86ae2a08 + 23622a77fe): dual-corner closure!
      // ----------------------------------------------------------------------
      // u_ff_b/Q -> u_ff_hold_dst/D has 0-gate min-corner delay (~28 ps) vs 95 ps hold check!
      const auto gm_pre_hold = tv.globalMetrics();
      check(gm_pre_hold.hold_wns < 0.0f, "expected initial negative Hold WNS on u_ff_hold_dst/D");
      ecc_placeopt::opt::RepairHoldOptions rh_opts;
      rh_opts.hold_margin_s = 0.0f;
      rh_opts.setup_margin_s = 0.0f;
      rh_opts.max_passes = 2;
      {
        auto tight = rh_opts;
        const double movable = ecc_placeopt::analysis::computeMovableStdCellAreaDbu2(dv);
        const double placeable = ecc_placeopt::analysis::computePlaceableAreaDbu2(dv);
        // Positive headroom, but too little even for the smallest BUF.
        tight.max_utilization = (movable + 1.0) / placeable;
        const auto blocked = ecc_placeopt::opt::runRepairHold(session, est, scale, &abacus, tight);
        check(blocked.inserted_buffers == 0 &&
                  ecc_placeopt::analysis::computeMovableStdCellAreaDbu2(dv) == movable,
              "one DBU^2 of remaining area must not admit a hold buffer");
      }
      const auto rh_res = ecc_placeopt::opt::runRepairHold(session, est, scale, &abacus, rh_opts);
      std::cout << "RepairHold: tiers=" << rh_res.hold_tiers.size()
                << ", bufs=" << rh_res.inserted_buffers
                << ", hold_wns=" << (rh_res.hold_wns_before_s * 1e12f) << "ps -> "
                << (rh_res.hold_wns_after_s * 1e12f) << "ps"
                << ", setup_wns=" << (rh_res.setup_wns_after_s * 1e12f) << "ps\n";
      check(rh_res.hold_tiers.size() >= 2,
            "multi-tier hold buffer selection must produce >= 2 distinct tiers (DLYX1 + BUF)");
      check(rh_res.narrow_strong_buf == dv.findMaster("BUFX1"),
            "narrow strong-drive hold buffer must prefer BUFX1 over weaker same-width BUFX0P5");
      check(rh_res.inserted_buffers >= 1, "RepairHold must insert hold buffer(s)");
      check(rh_res.hold_wns_after_s >= -1e-13f, "RepairHold must close Hold WNS to >= 0");
      check(rh_res.setup_wns_after_s >= 0.0f, "RepairHold must not introduce Setup violations");
      check(tv.globalMetrics().slew_violations == 0,
            "RepairHold must not introduce Slew violations");
      check(ecc_placeopt::legalizer::checkPlacement(dv).legal(),
            "placement must remain 100% legal after RepairHold");

      // ----------------------------------------------------------------------
      // 6. Formal Boolean Pin-Symmetry Verification (LEC-safe trySwapEquivalentPins!)
      // ----------------------------------------------------------------------
      {
        ecc_placeopt::opt::CellCandidates cands;
        cands.build(dv, tv, true);
        const ieco::MasterId m_nand2 = dv.findMaster("NAND2X1");
        const ieco::MasterId m_aoi21 = dv.findMaster("AOI21X1");
        check(cands.areInputTermsSymmetric(m_nand2, "A", "B"),
              "NAND2X1 pins (A, B) must be formally symmetric");
        check(cands.areInputTermsSymmetric(m_aoi21, "A1", "A2"),
              "AOI21X1 pins (A1, A2) must be formally symmetric");
        check(!cands.areInputTermsSymmetric(m_aoi21, "A1", "B"),
              "AOI21X1 pins (A1, B) must NOT be symmetric (would break LEC!)");
        check(!cands.areInputTermsSymmetric(m_aoi21, "A2", "B"),
              "AOI21X1 pins (A2, B) must NOT be symmetric (would break LEC!)");

        // --------------------------------------------------------------------
        // 7. Clock-network buffer protection in AreaRecovery:
        //    A CTS/ICG clock buffer (cts_flow_*) MUST NEVER be downsized or
        //    deleted by AreaRecovery even when its net lacks DEF USE CLOCK!
        // --------------------------------------------------------------------
        const ieco::MasterId m_buf4 = dv.findMaster("BUFX4");
        check(m_buf4 != ieco::kInvalidId, "BUFX4 master must exist");
        const ieco::InstId ff_b = dv.findInst("u_ff_b");
        const ieco::PinId ff_b_q = dv.findInstPin(ff_b, "Q");
        const ieco::NetId q_net = dv.pinNet(ff_b_q);
        std::vector<ieco::PinId> q_loads;
        for (ieco::PinId lp : dv.netPins(q_net)) {
          if (lp != ff_b_q) q_loads.push_back(lp);
        }
        check(!q_loads.empty(), "u_ff_b/Q net must have at least one sink");
        ieco::BufferInsertionOptions bio;
        bio.buffer_name_prefix = "cts_flow_clk_0_icg_test_buf";
        bio.net_name_prefix = "cts_flow_clk_0_icg_test_net";
        bio.location = dv.instLocation(ff_b);
        const auto ins = dv.insertBuffer(q_net, {&q_loads.front(), 1}, m_buf4, bio);
        check(ins.ok(), "failed to insert synthetic cts_flow_* buffer");
        const ieco::InstId cts_buf = ins.buffer;

        ieco::BufferInsertionOptions hbio;
        hbio.buffer_name_prefix = "hold_buf_protect_test";
        hbio.net_name_prefix = "hold_net_protect_test";
        hbio.location = dv.instLocation(ff_b);
        const ieco::PinId cts_out_load = q_loads.front();
        const auto hins = dv.insertBuffer(ins.output_net, {&cts_out_load, 1}, m_buf4, hbio);
        check(hins.ok(), "failed to insert synthetic hold_buf* buffer");
        const ieco::InstId hold_buf = hins.buffer;

        check(abacus.init(dv), "Abacus re-init for Check #7 failed");
        est.estimateAllPlacementRc();
        tv.updateIncremental();

        ecc_placeopt::analysis::LocalConeEvaluator ar_eval(session, est, &abacus);
        ecc_placeopt::opt::AreaRecoveryOptions ar_opts;
        ar_opts.slack_floor_s = 0.0f;
        ar_opts.hold_margin_s = -1.0f;
        ar_opts.run_overdrive_trim = true;
        ar_opts.run_positive_resize = true;
        ar_opts.run_delete_buffer = true;
        ar_opts.max_edits = 128;
        (void)ecc_placeopt::opt::runAreaRecovery(ar_eval, cands, ar_opts);
        check(dv.isInstAlive(cts_buf),
              "AreaRecovery must NEVER delete a cts_flow_* clock buffer");
        check(dv.instMaster(cts_buf) == m_buf4,
              "AreaRecovery must NEVER downsize a cts_flow_* clock buffer");
        check(dv.isInstAlive(hold_buf),
              "AreaRecovery must NEVER delete a hold_buf* buffer");
        check(dv.instMaster(hold_buf) == m_buf4,
              "AreaRecovery must NEVER downsize a hold_buf* buffer in Pass 1/2");

        // --------------------------------------------------------------------
        // 8. Regression test for zero-length same-location RouteTree3D segments
        //    (e.g. 1-GCell local net from IrtIncNativeAdapter): buildBufferedNetTree
        //    must allocate adj for every node in coords and collect all sinks safely!
        // --------------------------------------------------------------------
        {
          ieco::RouteTree3D zero_rt;
          zero_rt.net = q_net;
          const auto drv_pt = dv.pinLocation(ff_b_q);
          zero_rt.segments.push_back({drv_pt.x, drv_pt.y, 0, drv_pt.x, drv_pt.y, 0});
          const auto bnet =
              ecc_placeopt::opt::buildBufferedNetTreeFromRoute(q_net, zero_rt, dv, tv, est);
          check(bnet != nullptr,
                "buildBufferedNetTreeFromRoute must handle single zero-length segment safely");
          std::vector<ieco::PinId> collected;
          bnet->collectLoads(collected);
          check(!collected.empty(),
                "buildBufferedNetTreeFromRoute must collect all sinks on zero-length segment");

          // Trailing zero-length segment at a distinct coordinate must also not OOB adj[u]
          zero_rt.segments.push_back(
              {drv_pt.x, drv_pt.y, 0, drv_pt.x + 1000, drv_pt.y, 0});
          zero_rt.segments.push_back(
              {drv_pt.x + 2000, drv_pt.y, 0, drv_pt.x + 2000, drv_pt.y, 0});
          const auto bnet2 =
              ecc_placeopt::opt::buildBufferedNetTreeFromRoute(q_net, zero_rt, dv, tv, est);
          check(bnet2 != nullptr,
                "buildBufferedNetTreeFromRoute must handle trailing zero-length segment safely");
        }

        // --------------------------------------------------------------------
        // 9. WaveDrvTracker regression test:
        //    - Pure pre-mutation baseline capture catches cap violation even when
        //      bindInstConeToEdit is called AFTER replaceMaster.
        //    - Unrelated chip-wide DRV violations never falsely blame clean edits.
        //    - Exact O(|touched|) culprit & sole-culprit pinpointing isolates edit 1
        //      while keeping clean edit 0 untouched.
        // --------------------------------------------------------------------
        {
          ieco::EcoTransaction tx9(dv);
          const ieco::MasterId m_buf0p5 = dv.findMaster("BUFX0P5");
          const ieco::MasterId m_buf1 = dv.findMaster("BUFX1");
          check(m_buf0p5 != ieco::kInvalidId && m_buf1 != ieco::kInvalidId,
                "missing BUFX0P5/BUFX1 for WaveDrvTracker test");
          const ieco::NetId n_a = dv.findNet("a_in");
          check(n_a != ieco::kInvalidId, "missing a_in");
          const ieco::NetId n_clean = dv.createNet("n_wdrv_clean");
          const ieco::NetId n_bad = dv.createNet("n_wdrv_bad");
          const ieco::NetId n_unrel = dv.createNet("n_wdrv_unrel");
          const ieco::InstId g_clean = dv.createInst("u_wdrv_clean", m_buf1, {1000, 1000});
          const ieco::InstId s_clean = dv.createInst("u_wdrv_sclean", m_buf1, {1600, 1000});
          const ieco::InstId g_bad = dv.createInst("u_wdrv_bad", m_buf4, {1000, 2000});
          const ieco::InstId s_bad = dv.createInst("u_wdrv_sbad", m_buf4, {95000, 2000});
          const ieco::InstId g_unrel = dv.createInst("u_wdrv_unrel", m_buf0p5, {1000, 3000});
          const ieco::InstId s_unrel = dv.createInst("u_wdrv_sunrel", m_buf4, {95000, 3000});
          auto connectTerm = [&](ieco::InstId iid, std::string_view term, ieco::NetId nid) {
            for (ieco::PinId p : dv.instPins(iid)) {
              if (dv.isPinAlive(p) && dv.pinTermName(p) == term) {
                check(dv.connectPin(p, nid), "WaveDrvTracker test connectPin failed");
                return;
              }
            }
            check(false, "WaveDrvTracker test missing term " + std::string(term));
          };
          connectTerm(g_clean, "A", n_a);
          connectTerm(g_clean, "Y", n_clean);
          connectTerm(s_clean, "A", n_clean);
          connectTerm(g_bad, "A", n_a);
          connectTerm(g_bad, "Y", n_bad);
          connectTerm(s_bad, "A", n_bad);
          connectTerm(g_unrel, "A", n_a);
          connectTerm(g_unrel, "Y", n_unrel);
          connectTerm(s_unrel, "A", n_unrel);

          est.estimateNetPlacementRc(n_clean, false);
          est.estimateNetPlacementRc(n_bad, false);
          est.estimateNetPlacementRc(n_unrel, false);
          tv.markDirtyNet(n_clean);
          tv.markDirtyNet(n_bad);
          tv.markDirtyNet(n_unrel);
          tv.updateIncremental();

          // The two external sinks on a_in contribute +4 fF and -5 fF. The
          // third resize adds load to n_clean, whose driver changes in this move.
          const std::array<std::pair<ieco::InstId, ieco::MasterId>, 3> replacements{{
              {g_clean, m_buf4}, {s_clean, m_buf4}, {g_bad, m_buf0p5},
          }};
          const auto deltas =
              ecc_placeopt::opt::computeCompoundExternalCapDeltas(dv, tv, replacements);
          check(deltas.size() == 1 && deltas.front().first == n_a &&
                    std::abs(deltas.front().second - (-1e-15f)) < 1e-18f,
                "compound load must sum signed shared-net deltas and defer internal driver limits");

          // Confirm unrelated net ALREADY has a cap/slew violation, while clean & bad start clean.
          const auto pre_unrel = ecc_placeopt::opt::measureNetDrv(dv, tv, n_unrel);
          const auto pre_bad = ecc_placeopt::opt::measureNetDrv(dv, tv, n_bad);
          check(pre_unrel.cap_vios > 0 || pre_unrel.slew_vios > 0,
                "expected unrelated net to carry pre-existing DRV violation");
          check(pre_bad.cap_vios == 0 && pre_bad.slew_vios == 0,
                "expected g_bad (BUFX4) net to start DRV-clean");

          // Capture pure pre-mutation baselines BEFORE replaceMaster!
          ecc_placeopt::opt::WaveDrvTracker tracker;
          tracker.captureInstConeBaseline(dv, tv, g_clean, /*include_one_hop_ripple=*/true);
          tracker.captureInstConeBaseline(dv, tv, g_bad, /*include_one_hop_ripple=*/true);

          // Apply edit 0 (clean upsize) and edit 1 (DRV-breaking downsize), then bind AFTER mutate.
          check(dv.replaceMaster(g_clean, m_buf4), "replaceMaster g_clean failed");
          tracker.bindInstConeToEdit(dv, tv, g_clean, 0u, /*include_one_hop_ripple=*/true);
          check(dv.replaceMaster(g_bad, m_buf0p5), "replaceMaster g_bad failed");
          tracker.bindInstConeToEdit(dv, tv, g_bad, 1u, /*include_one_hop_ripple=*/true);

          tv.updateIncremental();
          const auto res = tracker.analyzeCulprits(dv, tv);
          check(res.culprits.size() == 1 && res.culprits.count(1u) == 1 &&
                    res.culprits.count(0u) == 0,
                "WaveDrvTracker must pinpoint ONLY edit 1 and never blame clean edit 0");
          check(res.sole_culprits.size() == 1 && res.sole_culprits.count(1u) == 1,
                "WaveDrvTracker must classify edit 1 as sole culprit");

          // Clean single-edit wave must pass with 0 culprits despite unrelated chip-wide DRV!
          tx9.rollback();
          tv.updateIncremental();
        }

        // --------------------------------------------------------------------
        // 10. Phase A Critical-Sink Isolation in SpatialHfn + RepairDesign guard:
        //     10a: 1 constrained critical sink + 14 unconstrained sinks -> Tier-0A
        //          direct tap (0 extra stages), exact even INV polarity on bulk,
        //          and RepairDesign preserves shield Cin cleanly!
        //     10b: 16 uniformly tied critical sinks -> NOT isolated (balanced tree)!
        //     10c: 2 tight finite sinks + 14 relaxed finite sinks -> isolated!
        //     10d: Unavailable driver arrival (untimed FF) -> NOT isolated!
        // --------------------------------------------------------------------
        {
          const ieco::MasterId m_dff = dv.findMaster("DFFX1");
          const ieco::MasterId m_inv = dv.findMaster("INVX1");
          const ieco::MasterId m_nand = dv.findMaster("NAND2X1");
          const ieco::NetId n_clk = dv.findNet("clk");
          const ieco::NetId n_a = dv.findNet("a_in");
          const ieco::InstId ff_a = dv.findInst("u_ff_a");
          const ieco::InstId ff_out = dv.findInst("u_ff_out");
          const ieco::InstId ff_hold = dv.findInst("u_ff_hold_dst");
          check(m_dff != ieco::kInvalidId && m_inv != ieco::kInvalidId &&
                    m_nand != ieco::kInvalidId && n_clk != ieco::kInvalidId &&
                    n_a != ieco::kInvalidId && ff_a != ieco::kInvalidId &&
                    ff_out != ieco::kInvalidId && ff_hold != ieco::kInvalidId,
                "missing masters/insts for Check #10");
          auto findPin = [&](ieco::InstId iid, std::string_view term) -> ieco::PinId {
            for (ieco::PinId p : dv.instPins(iid)) {
              if (dv.isPinAlive(p) && dv.pinTermName(p) == term) return p;
            }
            check(false, "Check #10 missing term " + std::string(term));
            return ieco::kInvalidId;
          };
          auto connPin = [&](ieco::InstId iid, std::string_view term, ieco::NetId nid) -> ieco::PinId {
            const ieco::PinId p = findPin(iid, term);
            check(dv.connectPin(p, nid), "Check #10 connectPin failed");
            return p;
          };

          // 10a: Constrained critical sink (driving clocked u_ff_out/D via 16-INV chain)
          //      vs 14 unconstrained bulk sinks on a real timed driver net (u_ff_a/Q -> n_10a_hfn).
          {
            ieco::EcoTransaction tx10a(dv);
            const ieco::NetId n_hfn = dv.createNet("n_10a_hfn");
            const ieco::PinId drv_q = findPin(ff_a, "Q");
            const ieco::PinId cap_d = findPin(ff_out, "D");
            check(dv.disconnectPin(drv_q) && dv.connectPin(drv_q, n_hfn), "10a rewire drv_q");
            check(dv.disconnectPin(cap_d), "10a disconnect cap_d");

            // 1 tight critical path (16-INV chain from n_hfn -> u_ff_out/D)
            ieco::PinId crit_pin = ieco::kInvalidId;
            ieco::NetId cur_n = n_hfn;
            for (int st = 0; st < 16; ++st) {
              const ieco::InstId g =
                  dv.createInst("u_10a_c" + std::to_string(st), m_inv, {1600 + st * 200, 2000});
              const ieco::PinId ip = connPin(g, "A", cur_n);
              if (st == 0) crit_pin = ip;
              const ieco::NetId next_n = dv.createNet("n_10a_c" + std::to_string(st));
              connPin(g, "Y", next_n);
              cur_n = next_n;
            }
            check(dv.connectPin(cap_d, cur_n), "10a connect cap_d");

            // 14 unconstrained bulk sinks spread across die
            std::vector<ieco::PinId> bulk_pins;
            for (int i = 0; i < 14; ++i) {
              const ieco::InstId b = dv.createInst(
                  "u_10a_b" + std::to_string(i), m_inv, {8000 + i * 1800, 2000 + (i % 4) * 1000});
              bulk_pins.push_back(connPin(b, "A", n_hfn));
            }

            est.estimateAllPlacementRc();
            tv.updateIncremental();

            ecc_placeopt::opt::SpatialHfnOptions hopts;
            hopts.allow_inverter_tree = true;
            hopts.enable_critical_sink_isolation = true;
            hopts.hfn_fanout_threshold = 8;
            hopts.leaf_max_fanout = 6;
            hopts.trunk_max_fanout = 4;
            hopts.max_utilization = 0.95;
            const auto hres = ecc_placeopt::opt::runSpatialHfnSynthesis(session, est, hopts);
            check(hres.nets_isolated == 1 && hres.crit_sinks_direct == 1,
                  "10a: expected 1 isolated HFN net with 1 direct (0-stage) critical sink");
            check(dv.pinNet(crit_pin) == n_hfn,
                  "10a: direct critical sink must remain directly attached to root HFN net");

            // Verify formal even-depth inverter polarity on every bulk sink!
            for (ieco::PinId bp : bulk_pins) {
              ieco::NetId walk = dv.pinNet(bp);
              int inv_cnt = 0;
              int hops = 0;
              while (walk != n_hfn && hops < 16) {
                const ieco::PinId dp = dv.netDriverPin(walk);
                check(dp != ieco::kInvalidId && !dv.pinIsIoPort(dp), "10a: broken bulk driver");
                const ieco::InstId di = dv.pinInst(dp);
                if (tv.isMasterInverter(dv.instMaster(di))) ++inv_cnt;
                ieco::NetId pnet = ieco::kInvalidId;
                for (ieco::PinId ip : dv.instPins(di)) {
                  if (dv.pinDir(ip) == ieco::PinDir::kInput) pnet = dv.pinNet(ip);
                }
                check(pnet != ieco::kInvalidId, "10a: broken bulk parent net");
                walk = pnet;
                ++hops;
              }
              check(walk == n_hfn && (inv_cnt % 2) == 0,
                    "10a: every bulk sink must preserve exact even inverter polarity");
            }

            // Record shield input cap on n_hfn, run RepairDesign, and verify shield is not bloated!
            const float pre_rd_hfn_cap = tv.netTotalCap(n_hfn, ieco::CornerMode::kLate);
            ecc_placeopt::opt::RepairDesignOptions rdopts;
            rdopts.pre_placement = true;
            rdopts.max_utilization = 0.95;
            (void)ecc_placeopt::opt::runRepairDesign(session, est, scale, nullptr, rdopts);
            tv.updateIncremental();
            const float post_rd_hfn_cap = tv.netTotalCap(n_hfn, ieco::CornerMode::kLate);
            const auto hfn_drv = ecc_placeopt::opt::measureNetDrv(dv, tv, n_hfn);
            check(hfn_drv.cap_vios == 0 && hfn_drv.slew_vios == 0,
                  "10a: isolated root net must stay DRV-clean after RepairDesign");
            check(post_rd_hfn_cap <= pre_rd_hfn_cap * 1.25f + 1e-15f,
                  "10a: RepairDesign must not bloat bulk shield input cap on isolated root net");

            tx10a.rollback();
            est.estimateAllPlacementRc();
            tv.updateIncremental();
          }

          // 10b: 16 uniformly tied critical sinks (balanced binary NAND tree into u_ff_out/D) ->
          //      all 16 leaves have identical tight slack -> must NOT isolate!
          {
            ieco::EcoTransaction tx10b(dv);
            const ieco::NetId n_tied = dv.createNet("n_10b_tied");
            const ieco::PinId drv_q = findPin(ff_a, "Q");
            const ieco::PinId cap_d = findPin(ff_out, "D");
            check(dv.disconnectPin(drv_q) && dv.connectPin(drv_q, n_tied), "10b rewire drv_q");
            check(dv.disconnectPin(cap_d), "10b disconnect cap_d");

            // 16 leaves -> 8-gate NAND2 -> 4 -> 2 -> 1 -> 12-INV tail -> u_ff_out/D
            std::vector<ieco::NetId> cur_lvl;
            for (int i = 0; i < 8; ++i) {
              const ieco::InstId nd = dv.createInst("u_10b_l0_" + std::to_string(i), m_nand,
                                                    {4000 + i * 1000, 2000});
              connPin(nd, "A", n_tied);
              connPin(nd, "B", n_tied);
              const ieco::NetId on = dv.createNet("n_10b_l0_" + std::to_string(i));
              connPin(nd, "Y", on);
              cur_lvl.push_back(on);
            }
            for (int lv = 1; cur_lvl.size() > 1; ++lv) {
              std::vector<ieco::NetId> nxt_lvl;
              for (size_t i = 0; i < cur_lvl.size(); i += 2) {
                const ieco::InstId nd = dv.createInst(
                    "u_10b_l" + std::to_string(lv) + "_" + std::to_string(i), m_nand,
                    {6000 + static_cast<int>(i) * 800, 2000 + lv * 1000});
                connPin(nd, "A", cur_lvl[i]);
                connPin(nd, "B", cur_lvl[i + 1]);
                const ieco::NetId on =
                    dv.createNet("n_10b_l" + std::to_string(lv) + "_" + std::to_string(i));
                connPin(nd, "Y", on);
                nxt_lvl.push_back(on);
              }
              cur_lvl = std::move(nxt_lvl);
            }
            ieco::NetId tail = cur_lvl.front();
            for (int st = 0; st < 12; ++st) {
              const ieco::InstId inv =
                  dv.createInst("u_10b_t" + std::to_string(st), m_inv, {10000 + st * 400, 3000});
              connPin(inv, "A", tail);
              const ieco::NetId on = dv.createNet("n_10b_t" + std::to_string(st));
              connPin(inv, "Y", on);
              tail = on;
            }
            check(dv.connectPin(cap_d, tail), "10b connect cap_d");
            est.estimateAllPlacementRc();
            tv.updateIncremental();

            ecc_placeopt::opt::SpatialHfnOptions hopts;
            hopts.allow_inverter_tree = true;
            hopts.enable_critical_sink_isolation = true;
            hopts.crit_bypass_max_sinks = 4;
            hopts.hfn_fanout_threshold = 8;
            hopts.leaf_max_fanout = 6;
            hopts.trunk_max_fanout = 4;
            hopts.max_utilization = 0.95;
            const auto hres = ecc_placeopt::opt::runSpatialHfnSynthesis(session, est, hopts);
            check(hres.nets_rebuilt >= 1 && hres.nets_isolated == 0,
                  "10b: uniformly tied critical bus must NOT trigger partial isolation");

            tx10b.rollback();
            est.estimateAllPlacementRc();
            tv.updateIncremental();
          }

          // 10c: 2 tight finite critical sinks (16-stage cone -> u_ff_out/D) vs 14 relaxed
          //      finite sinks (short cone -> u_ff_hold_dst/D, >=200ps looser) -> isolated!
          {
            ieco::EcoTransaction tx10c(dv);
            const ieco::NetId n_sep = dv.createNet("n_10c_sep");
            const ieco::PinId drv_q = findPin(ff_a, "Q");
            const ieco::PinId cap_d = findPin(ff_out, "D");
            const ieco::PinId rel_d = findPin(ff_hold, "D");
            check(dv.disconnectPin(drv_q) && dv.connectPin(drv_q, n_sep), "10c rewire drv_q");
            check(dv.disconnectPin(cap_d) && dv.disconnectPin(rel_d), "10c disconnect endpoints");

            // 2 tight sinks merging into 16-INV tail -> u_ff_out/D
            const ieco::InstId c_nd = dv.createInst("u_10c_cnd", m_nand, {1800, 2000});
            const ieco::PinId c_p1 = connPin(c_nd, "A", n_sep);
            const ieco::PinId c_p2 = connPin(c_nd, "B", n_sep);
            ieco::NetId c_cur = dv.createNet("n_10c_cnd");
            connPin(c_nd, "Y", c_cur);
            for (int st = 0; st < 16; ++st) {
              const ieco::InstId inv =
                  dv.createInst("u_10c_ct" + std::to_string(st), m_inv, {2400 + st * 200, 2000});
              connPin(inv, "A", c_cur);
              const ieco::NetId nxt = dv.createNet("n_10c_ct" + std::to_string(st));
              connPin(inv, "Y", nxt);
              c_cur = nxt;
            }
            check(dv.connectPin(cap_d, c_cur), "10c connect cap_d");

            // 14 relaxed finite sinks (shallow 4-level NAND tree -> u_ff_hold_dst/D)
            std::vector<ieco::NetId> r_lvl;
            for (int i = 0; i < 7; ++i) {
              const ieco::InstId nd = dv.createInst("u_10c_r0_" + std::to_string(i), m_nand,
                                                    {8000 + i * 1600, 4000});
              connPin(nd, "A", n_sep);
              connPin(nd, "B", n_sep);
              const ieco::NetId on = dv.createNet("n_10c_r0_" + std::to_string(i));
              connPin(nd, "Y", on);
              r_lvl.push_back(on);
            }
            for (int lv = 1; r_lvl.size() > 1; ++lv) {
              std::vector<ieco::NetId> nxt;
              for (size_t i = 0; i < r_lvl.size(); i += 2) {
                if (i + 1 == r_lvl.size()) {
                  nxt.push_back(r_lvl[i]);
                } else {
                  const ieco::InstId nd = dv.createInst(
                      "u_10c_r" + std::to_string(lv) + "_" + std::to_string(i), m_nand,
                      {8000 + static_cast<int>(i) * 800, 5000});
                  connPin(nd, "A", r_lvl[i]);
                  connPin(nd, "B", r_lvl[i + 1]);
                  const ieco::NetId on =
                      dv.createNet("n_10c_r" + std::to_string(lv) + "_" + std::to_string(i));
                  connPin(nd, "Y", on);
                  nxt.push_back(on);
                }
              }
              r_lvl = std::move(nxt);
            }
            check(dv.connectPin(rel_d, r_lvl.front()), "10c connect rel_d");
            est.estimateAllPlacementRc();
            tv.updateIncremental();

            ecc_placeopt::opt::SpatialHfnOptions hopts;
            hopts.allow_inverter_tree = true;
            hopts.enable_critical_sink_isolation = true;
            hopts.crit_bypass_max_sinks = 4;
            hopts.hfn_fanout_threshold = 8;
            hopts.leaf_max_fanout = 6;
            hopts.trunk_max_fanout = 4;
            hopts.max_utilization = 0.95;
            const auto hres = ecc_placeopt::opt::runSpatialHfnSynthesis(session, est, hopts);
            check(hres.nets_isolated == 1 &&
                      (hres.crit_sinks_direct + hres.crit_sinks_express) == 2,
                  "10c: separated 2 tight vs 14 relaxed finite sinks must isolate exactly 2 sinks");
            check(dv.pinNet(c_p1) == n_sep && dv.pinNet(c_p2) == n_sep,
                  "10c: both direct critical sinks must remain on root net");

            tx10c.rollback();
            est.estimateAllPlacementRc();
            tv.updateIncremental();
          }

          // 10d: Unavailable driver arrival (untimed dynamically created FF) -> must NOT isolate!
          {
            ieco::EcoTransaction tx10d(dv);
            const ieco::NetId n_untimed = dv.createNet("n_10d_untimed");
            const ieco::InstId drv_ff = dv.createInst("u_10d_drv", m_dff, {2000, 1000});
            connPin(drv_ff, "CK", n_clk);
            connPin(drv_ff, "D", n_a);
            connPin(drv_ff, "Q", n_untimed);
            for (int i = 0; i < 14; ++i) {
              const ieco::InstId b =
                  dv.createInst("u_10d_b" + std::to_string(i), m_inv, {4000 + i * 1000, 3000});
              connPin(b, "A", n_untimed);
            }
            est.estimateAllPlacementRc();
            tv.updateIncremental();

            ecc_placeopt::opt::SpatialHfnOptions hopts;
            hopts.allow_inverter_tree = true;
            hopts.enable_critical_sink_isolation = true;
            hopts.hfn_fanout_threshold = 8;
            hopts.leaf_max_fanout = 6;
            hopts.trunk_max_fanout = 4;
            hopts.max_utilization = 0.95;
            const auto hres = ecc_placeopt::opt::runSpatialHfnSynthesis(session, est, hopts);
            check(hres.nets_isolated == 0,
                  "10d: net with unavailable driver arrival must NOT trigger isolation");

            tx10d.rollback();
            est.estimateAllPlacementRc();
            tv.updateIncremental();
          }
        }

        // --------------------------------------------------------------------
        // 11. Phase B Zero-Demolition CriticalBranchBypass (Topology G) in RTO
        //     + Forced Rollback tests across disconnectPin / connectPin / insertBuffer!
        // --------------------------------------------------------------------
        {
          const ieco::MasterId m_inv = dv.findMaster("INVX1");
          const ieco::MasterId m_nand = dv.findMaster("NAND2X1");
          const ieco::InstId ff_a = dv.findInst("u_ff_a");
          const ieco::InstId ff_out = dv.findInst("u_ff_out");
          const ieco::NetId n_qb = dv.findNet("n_qb");
          check(m_nand != ieco::kInvalidId && n_qb != ieco::kInvalidId, "11 missing NAND2X1/n_qb");
          auto findPin = [&](ieco::InstId iid, std::string_view term) -> ieco::PinId {
            for (ieco::PinId p : dv.instPins(iid)) {
              if (dv.isPinAlive(p) && dv.pinTermName(p) == term) return p;
            }
            check(false, "Check #11 missing term " + std::string(term));
            return ieco::kInvalidId;
          };
          auto connPin = [&](ieco::InstId iid, std::string_view term, ieco::NetId nid) -> ieco::PinId {
            const ieco::PinId p = findPin(iid, term);
            check(dv.connectPin(p, nid), "Check #11 connectPin failed");
            return p;
          };

          ieco::EcoTransaction tx11(dv);
          // Build a 3-stage multi-fanout tree:
          //   u_ff_a/Q -> n_11_root -> rep1 (BUFX4) -> n_11_d1 -> rep2 (INVX1) -> n_11_d2
          //                                                     -> rep3 (INVX1) -> n_11_d3
          //   with 1 buried critical leaf on n_11_d3 (depth 3, even INV parity, 16-INV tail -> u_ff_out/D)
          //   and non-critical bulk sinks hanging off n_11_d1, n_11_d2, n_11_d3!
          const ieco::NetId n_root = dv.createNet("n_11_root");
          const ieco::NetId n_d1 = dv.createNet("n_11_d1");
          const ieco::NetId n_d2 = dv.createNet("n_11_d2");
          const ieco::NetId n_d3 = dv.createNet("n_11_d3");
          const ieco::PinId drv_q = findPin(ff_a, "Q");
          const ieco::PinId cap_d = findPin(ff_out, "D");
          check(dv.disconnectPin(drv_q) && dv.connectPin(drv_q, n_root), "11 rewire drv_q");
          check(dv.disconnectPin(cap_d), "11 disconnect cap_d");

          const ieco::InstId rep1 = dv.createInst("u_11_rep1", m_buf4, {2200, 2000});
          const ieco::InstId rep2 = dv.createInst("u_11_rep2", m_inv, {3200, 2000});
          const ieco::InstId rep3 = dv.createInst("u_11_rep3", m_inv, {4200, 2000});
          connPin(rep1, "A", n_root);
          connPin(rep1, "Y", n_d1);
          connPin(rep2, "A", n_d1);
          connPin(rep2, "Y", n_d2);
          connPin(rep3, "A", n_d2);
          connPin(rep3, "Y", n_d3);

          // Bulk non-critical sinks on each level (makes intermediate nets multi-fanout!)
          for (int i = 0; i < 3; ++i) {
            const ieco::InstId b1 = dv.createInst("u_11_b1_" + std::to_string(i), m_inv,
                                                  {10000 + i * 2000, 3000});
            const ieco::InstId b2 = dv.createInst("u_11_b2_" + std::to_string(i), m_inv,
                                                  {10000 + i * 2000, 4000});
            const ieco::InstId b3 = dv.createInst("u_11_b3_" + std::to_string(i), m_inv,
                                                  {10000 + i * 2000, 5000});
            connPin(b1, "A", n_d1);
            connPin(b2, "A", n_d2);
            connPin(b3, "A", n_d3);
          }

          // Buried critical combinational logic leaf (NAND2X1 -> 14-stage NAND2X1 tail -> u_ff_out/D)!
          ieco::PinId crit_leaf_pin = ieco::kInvalidId;
          ieco::NetId cur = n_d3;
          for (int st = 0; st < 14; ++st) {
            const ieco::InstId g =
                dv.createInst("u_11_c" + std::to_string(st), m_nand, {1800 + st * 400, 2000});
            const ieco::PinId ip = connPin(g, "A", cur);
            connPin(g, "B", cur);
            if (st == 0) crit_leaf_pin = ip;
            const ieco::NetId nxt = dv.createNet("n_11_c" + std::to_string(st));
            connPin(g, "Y", nxt);
            cur = nxt;
          }
          check(dv.connectPin(cap_d, cur), "11 connect cap_d");

          check(abacus.init(dv), "11 abacus init");
          est.estimateAllPlacementRc();
          tv.updateIncremental();

          ecc_placeopt::analysis::LocalConeEvaluator byp_eval(session, est, &abacus);
          const float pre_wns = tv.globalMetrics().setup_wns;
          const float pre_leaf_slk = tv.pinWorstSlack(crit_leaf_pin, ieco::CornerMode::kLate);
          check(pre_wns < -100e-12f, "11 expected deep negative setup WNS before bypass");

          // 11a: Forced rollback tests across disconnectPin, connectPin, and insertBuffer!
          {
            const std::vector<ieco::InstId> seeds{ff_a, rep3};
            const std::vector<ieco::NetId> onets{n_root, n_d3};
            const std::vector<ieco::PinId> wp{drv_q, crit_leaf_pin};
            // Rollback after disconnectPin only
            {
              ecc_placeopt::analysis::LocalConeEvaluator::TrialScope tr(byp_eval, seeds, onets);
              check(dv.disconnectPin(crit_leaf_pin), "11a disconnectPin");
              (void)tr.evaluateTrial(wp, onets);
            }
            check(dv.pinNet(crit_leaf_pin) == n_d3, "11a rollback after disconnectPin failed");
            check(std::abs(tv.globalMetrics().setup_wns - pre_wns) < 1e-12f,
                  "11a WNS must restore bit-exactly after disconnectPin rollback");
            // Rollback after disconnectPin + connectPin
            {
              ecc_placeopt::analysis::LocalConeEvaluator::TrialScope tr(byp_eval, seeds, onets);
              check(dv.disconnectPin(crit_leaf_pin) && dv.connectPin(crit_leaf_pin, n_root),
                    "11a rewire");
              (void)tr.evaluateTrial(wp, onets);
            }
            check(dv.pinNet(crit_leaf_pin) == n_d3, "11a rollback after connectPin failed");
            check(std::abs(tv.globalMetrics().setup_wns - pre_wns) < 1e-12f,
                  "11a WNS must restore bit-exactly after connectPin rollback");
            // Rollback after disconnectPin + connectPin + insertBuffer
            {
              ecc_placeopt::analysis::LocalConeEvaluator::TrialScope tr(byp_eval, seeds, onets);
              check(dv.disconnectPin(crit_leaf_pin) && dv.connectPin(crit_leaf_pin, n_root),
                    "11a rewire for insertBuffer");
              ieco::BufferInsertionOptions bio;
              bio.location = {2000, 2000};
              bio.buffer_name_prefix = "rb_test_buf";
              bio.net_name_prefix = "rb_test_net";
              const auto ins = dv.insertBuffer(n_root, {&crit_leaf_pin, 1}, m_buf4, bio);
              check(ins.ok(), "11a insertBuffer");
              tr.trackCreatedNet(ins.output_net);
              std::vector<ieco::NetId> enets{n_root, n_d3, ins.output_net};
              (void)tr.evaluateTrial(wp, enets);
            }
            check(dv.pinNet(crit_leaf_pin) == n_d3, "11a rollback after insertBuffer failed");
            check(std::abs(tv.globalMetrics().setup_wns - pre_wns) < 1e-12f,
                  "11a WNS must restore bit-exactly after insertBuffer rollback");
          }

          // 11b: Run RTO with ONLY Topology G CriticalBranchBypass enabled (zero full demolition!)
          ecc_placeopt::opt::RepeaterTreeOptOptions ropts;
          ropts.max_utilization = ecc_placeopt::analysis::computePlaceableUtilization(dv);
          ropts.max_area_growth_um2 = 0.0;
          ropts.use_gr_routes = false;
          ropts.check_hold = false;
          ropts.hold_margin_s = -1.0f;
          ropts.enable_dissolve = false;
          ropts.enable_parallel_single = false;
          ropts.enable_balanced_inv_tree = false;
          ropts.enable_balanced_buf_tree = false;
          ropts.enable_super_sink_dp = false;
          ropts.enable_compact_hfn_tree = false;
          ropts.enable_dual_polarity_vg = false;
          ropts.enable_critical_branch_bypass = true;
          ropts.include_unbuffered_hfn = false;
          const auto rres = ecc_placeopt::opt::runRepeaterTreeOpt(byp_eval, scale, cands, ropts);
          tv.updateIncremental();
          const float post_wns = tv.globalMetrics().setup_wns;
          const float post_leaf_slk = tv.pinWorstSlack(crit_leaf_pin, ieco::CornerMode::kLate);
          check(rres.critical_bypass_wins == 1 && rres.trees_committed == 1,
                "11b: expected 1 zero-demolition CriticalBranchBypass commit");
          check(rres.inserted_repeaters == 0, "no area budget, only a direct tap can commit");
          check(post_wns > pre_wns + 40e-12f && post_leaf_slk > pre_leaf_slk + 40e-12f,
                "11b: CriticalBranchBypass must substantially improve setup WNS and leaf slack");
          // Verify zero demolition: all 3 existing bulk repeaters remain alive!
          check(dv.isInstAlive(rep1) && dv.isInstAlive(rep2) && dv.isInstAlive(rep3),
                "11b: CriticalBranchBypass must NOT demolish existing bulk repeaters");
          check(dv.pinNet(crit_leaf_pin) == n_root,
                "11b: Variant 0 direct tap should connect critical leaf directly to root net");

          tx11.rollback();
          est.estimateAllPlacementRc();
          tv.updateIncremental();
        }

        // --------------------------------------------------------------------
        // 12. Masked-Hold Regression Guard in BOTH RepeaterTreeOpt (Topology G)
        //     and SpatialHfn (TreeVerifier):
        //     Create an unrelated -60ps global hold violation (u_ff_b/Q -> u_ff_a/D)
        //     so global hold_wns MASKS any new -25ps hold violation on another path,
        //     and verify per-pin Early Hold Floors block BOTH Topology G and SpatialHfn!
        // --------------------------------------------------------------------
        {
          const ieco::MasterId m_inv = dv.findMaster("INVX1");
          const ieco::MasterId m_nand = dv.findMaster("NAND2X1");
          const ieco::InstId ff_a = dv.findInst("u_ff_a");
          const ieco::InstId ff_b = dv.findInst("u_ff_b");
          const ieco::InstId ff_out = dv.findInst("u_ff_out");
          const ieco::InstId ff_hold = dv.findInst("u_ff_hold_dst");
          auto findPin = [&](ieco::InstId iid, std::string_view term) -> ieco::PinId {
            for (ieco::PinId p : dv.instPins(iid)) {
              if (dv.isPinAlive(p) && dv.pinTermName(p) == term) return p;
            }
            check(false, "Check #12 missing term " + std::string(term));
            return ieco::kInvalidId;
          };
          auto connPin = [&](ieco::InstId iid, std::string_view term, ieco::NetId nid) -> ieco::PinId {
            const ieco::PinId p = findPin(iid, term);
            check(dv.connectPin(p, nid), "Check #12 connectPin failed");
            return p;
          };

          // 12a: Masked-Hold Guard on Topology G (RepeaterTreeOpt)
          {
            ieco::EcoTransaction tx12a(dv);
            // Unrelated global hold-masking path: u_ff_b/Q -> u_ff_a/D (0 logic -> deep hold vio!)
            const ieco::PinId ffa_d = findPin(ff_a, "D");
            const ieco::PinId ffb_q = findPin(ff_b, "Q");
            const ieco::NetId n_mask = dv.createNet("n_12a_mask");
            check(dv.disconnectPin(ffb_q) && dv.connectPin(ffb_q, n_mask), "12a mask ffb_q");
            check(dv.disconnectPin(ffa_d) && dv.connectPin(ffa_d, n_mask), "12a mask ffa_d");

            // 3-stage repeater tree on u_ff_a/Q -> rep1(BUFX4) -> rep2(INVX1) -> rep3(INVX1) -> n_d3
            const ieco::NetId n_root = dv.createNet("n_12a_root");
            const ieco::NetId n_d1 = dv.createNet("n_12a_d1");
            const ieco::NetId n_d2 = dv.createNet("n_12a_d2");
            const ieco::NetId n_d3 = dv.createNet("n_12a_d3");
            const ieco::PinId drv_q = findPin(ff_a, "Q");
            const ieco::PinId cap_d = findPin(ff_out, "D");
            const ieco::PinId hold_d = findPin(ff_hold, "D");
            check(dv.disconnectPin(drv_q) && dv.connectPin(drv_q, n_root), "12a rewire drv_q");
            check(dv.disconnectPin(cap_d) && dv.disconnectPin(hold_d), "12a disconnect endpoints");

            const ieco::InstId rep1 = dv.createInst("u_12a_rep1", m_buf4, {2200, 2000});
            const ieco::InstId rep2 = dv.createInst("u_12a_rep2", m_inv, {3200, 2000});
            const ieco::InstId rep3 = dv.createInst("u_12a_rep3", m_inv, {4200, 2000});
            connPin(rep1, "A", n_root);
            connPin(rep1, "Y", n_d1);
            connPin(rep2, "A", n_d1);
            connPin(rep2, "Y", n_d2);
            connPin(rep3, "A", n_d2);
            connPin(rep3, "Y", n_d3);
            for (int i = 0; i < 3; ++i) {
              const ieco::InstId b1 = dv.createInst("u_12a_b1_" + std::to_string(i), m_inv,
                                                    {10000 + i * 2000, 3000});
              const ieco::InstId b2 = dv.createInst("u_12a_b2_" + std::to_string(i), m_inv,
                                                    {10000 + i * 2000, 4000});
              const ieco::InstId b3 = dv.createInst("u_12a_b3_" + std::to_string(i), m_inv,
                                                    {10000 + i * 2000, 5000});
              connPin(b1, "A", n_d1);
              connPin(b2, "A", n_d2);
              connPin(b3, "A", n_d3);
            }

            // Leaf gate on n_d3 feeding BOTH a 14-stage setup chain (u_ff_out/D) AND a
            // hold-tight 1-stage branch (u_ff_hold_dst/D)!
            const ieco::InstId leaf_g = dv.createInst("u_12a_leaf", m_nand, {1800, 2000});
            const ieco::PinId crit_leaf_pin = connPin(leaf_g, "A", n_d3);
            connPin(leaf_g, "B", n_d3);
            const ieco::NetId n_leaf_out = dv.createNet("n_12a_leaf_out");
            connPin(leaf_g, "Y", n_leaf_out);

            // Short hold-tight branch: leaf_g -> 1 INV -> u_ff_hold_dst/D
            const ieco::InstId h_inv = dv.createInst("u_12a_hinv", m_inv, {2400, 3000});
            connPin(h_inv, "A", n_leaf_out);
            const ieco::NetId n_to_hold = dv.createNet("n_12a_to_hold");
            connPin(h_inv, "Y", n_to_hold);
            check(dv.connectPin(hold_d, n_to_hold), "12a connect hold_d");

            // Long setup-critical branch: leaf_g -> 14 NAND2 -> u_ff_out/D
            ieco::NetId cur = n_leaf_out;
            for (int st = 0; st < 14; ++st) {
              const ieco::InstId g =
                  dv.createInst("u_12a_c" + std::to_string(st), m_nand, {2600 + st * 400, 2000});
              connPin(g, "A", cur);
              connPin(g, "B", cur);
              const ieco::NetId nxt = dv.createNet("n_12a_c" + std::to_string(st));
              connPin(g, "Y", nxt);
              cur = nxt;
            }
            check(dv.connectPin(cap_d, cur), "12a connect cap_d");

            check(abacus.init(dv), "12a abacus init");
            est.estimateAllPlacementRc();
            tv.updateIncremental();

            const float global_h_pre = tv.globalMetrics().hold_wns;
            const float leaf_h_pre = tv.pinWorstSlack(crit_leaf_pin, ieco::CornerMode::kEarly);
            check(global_h_pre < -30e-12f,
                  "12a expected unrelated masking global hold violation < -30ps");
            check(leaf_h_pre > -5e-12f,
                  "12a expected buffered crit_leaf to start hold-clean (>= -5ps)");

            ecc_placeopt::analysis::LocalConeEvaluator byp_eval(session, est, &abacus);
            ecc_placeopt::opt::RepeaterTreeOptOptions ropts;
            ropts.use_gr_routes = false;
            ropts.check_hold = true;
            ropts.hold_margin_s = 0.0f;
            ropts.enable_dissolve = false;
            ropts.enable_parallel_single = false;
            ropts.enable_balanced_inv_tree = false;
            ropts.enable_balanced_buf_tree = false;
            ropts.enable_super_sink_dp = false;
            ropts.enable_compact_hfn_tree = false;
            ropts.enable_dual_polarity_vg = false;
            ropts.enable_critical_branch_bypass = true;
            ropts.include_unbuffered_hfn = false;
            const auto rres = ecc_placeopt::opt::runRepeaterTreeOpt(byp_eval, scale, cands, ropts);
            tv.updateIncremental();
            const float leaf_h_post = tv.pinWorstSlack(crit_leaf_pin, ieco::CornerMode::kEarly);
            std::cout << "[Check12a] global_h_pre=" << (global_h_pre * 1e12f)
                      << "ps leaf_h_pre=" << (leaf_h_pre * 1e12f)
                      << "ps leaf_h_post=" << (leaf_h_post * 1e12f)
                      << "ps wins=" << rres.critical_bypass_wins
                      << " pin_net=" << dv.netName(dv.pinNet(crit_leaf_pin)) << "\n";
            // Direct tap to n_root would violate hold (~-14ps, masked by -68ps global hold_wns);
            // per-pin Early Hold Floor MUST reject direct tap and keep crit_leaf hold-clean!
            check(dv.pinNet(crit_leaf_pin) != n_root,
                  "12a: per-pin Early Hold Floor must reject hold-violating direct tap to n_root even when masked by global hold_wns!");
            check(leaf_h_post >= std::min(leaf_h_pre, 0.0f) - 2e-12f,
                  "12a: crit_leaf hold slack must stay >= 0ps after masked-hold-guarded Topology G");

            // Roll back and re-run with hold_margin_s = +25ps (so even buffered bypass drops
            // below hold_margin_s while still >> -68ps global hold_wns) -> must reject ALL variants!
            tx12a.rollback();
            est.estimateAllPlacementRc();
            tv.updateIncremental();
          }

          // 12a-ii: Full rejection when even buffered bypass drops below hold_margin_s (+25ps)
          {
            ieco::EcoTransaction tx12a2(dv);
            const ieco::PinId ffa_d = findPin(ff_a, "D");
            const ieco::PinId ffb_q = findPin(ff_b, "Q");
            const ieco::NetId n_mask = dv.createNet("n_12a2_mask");
            check(dv.disconnectPin(ffb_q) && dv.connectPin(ffb_q, n_mask), "12a2 mask ffb_q");
            check(dv.disconnectPin(ffa_d) && dv.connectPin(ffa_d, n_mask), "12a2 mask ffa_d");

            const ieco::NetId n_root = dv.createNet("n_12a2_root");
            const ieco::NetId n_d1 = dv.createNet("n_12a2_d1");
            const ieco::NetId n_d2 = dv.createNet("n_12a2_d2");
            const ieco::NetId n_d3 = dv.createNet("n_12a2_d3");
            const ieco::PinId drv_q = findPin(ff_a, "Q");
            const ieco::PinId cap_d = findPin(ff_out, "D");
            const ieco::PinId hold_d = findPin(ff_hold, "D");
            check(dv.disconnectPin(drv_q) && dv.connectPin(drv_q, n_root), "12a2 rewire drv_q");
            check(dv.disconnectPin(cap_d) && dv.disconnectPin(hold_d), "12a2 disconnect endpoints");

            const ieco::InstId rep1 = dv.createInst("u_12a2_rep1", m_buf4, {2200, 2000});
            const ieco::InstId rep2 = dv.createInst("u_12a2_rep2", m_inv, {3200, 2000});
            const ieco::InstId rep3 = dv.createInst("u_12a2_rep3", m_inv, {4200, 2000});
            connPin(rep1, "A", n_root);
            connPin(rep1, "Y", n_d1);
            connPin(rep2, "A", n_d1);
            connPin(rep2, "Y", n_d2);
            connPin(rep3, "A", n_d2);
            connPin(rep3, "Y", n_d3);
            for (int i = 0; i < 3; ++i) {
              const ieco::InstId b1 = dv.createInst("u_12a2_b1_" + std::to_string(i), m_inv,
                                                    {10000 + i * 2000, 3000});
              const ieco::InstId b2 = dv.createInst("u_12a2_b2_" + std::to_string(i), m_inv,
                                                    {10000 + i * 2000, 4000});
              const ieco::InstId b3 = dv.createInst("u_12a2_b3_" + std::to_string(i), m_inv,
                                                    {10000 + i * 2000, 5000});
              connPin(b1, "A", n_d1);
              connPin(b2, "A", n_d2);
              connPin(b3, "A", n_d3);
            }
            const ieco::InstId leaf_g = dv.createInst("u_12a2_leaf", m_nand, {1800, 2000});
            const ieco::PinId crit_leaf_pin = connPin(leaf_g, "A", n_d3);
            connPin(leaf_g, "B", n_d3);
            const ieco::NetId n_leaf_out = dv.createNet("n_12a2_leaf_out");
            connPin(leaf_g, "Y", n_leaf_out);
            // Direct hold-tight connection without extra INV (hold slack barely positive ~+10ps!)
            check(dv.connectPin(hold_d, n_leaf_out), "12a2 connect hold_d");
            ieco::NetId cur = n_leaf_out;
            for (int st = 0; st < 14; ++st) {
              const ieco::InstId g =
                  dv.createInst("u_12a2_c" + std::to_string(st), m_nand, {2600 + st * 400, 2000});
              connPin(g, "A", cur);
              connPin(g, "B", cur);
              const ieco::NetId nxt = dv.createNet("n_12a2_c" + std::to_string(st));
              connPin(g, "Y", nxt);
              cur = nxt;
            }
            check(dv.connectPin(cap_d, cur), "12a2 connect cap_d");

            check(abacus.init(dv), "12a2 abacus init");
            est.estimateAllPlacementRc();
            tv.updateIncremental();

            const float h12a2_pre = tv.pinWorstSlack(crit_leaf_pin, ieco::CornerMode::kEarly);
            ecc_placeopt::analysis::LocalConeEvaluator byp_eval(session, est, &abacus);
            ecc_placeopt::opt::RepeaterTreeOptOptions ropts;
            ropts.use_gr_routes = false;
            ropts.check_hold = true;
            ropts.hold_margin_s = 40e-12f;  // requires keeping hold >= min(h_pre, +40ps)
            ropts.enable_dissolve = false;
            ropts.enable_parallel_single = false;
            ropts.enable_balanced_inv_tree = false;
            ropts.enable_balanced_buf_tree = false;
            ropts.enable_super_sink_dp = false;
            ropts.enable_compact_hfn_tree = false;
            ropts.enable_dual_polarity_vg = false;
            ropts.enable_critical_branch_bypass = true;
            ropts.include_unbuffered_hfn = false;
            const auto rres = ecc_placeopt::opt::runRepeaterTreeOpt(byp_eval, scale, cands, ropts);
            tv.updateIncremental();
            const float h12a2_post = tv.pinWorstSlack(crit_leaf_pin, ieco::CornerMode::kEarly);
            std::cout << "[Check12a2] h_pre=" << (h12a2_pre * 1e12f)
                      << "ps h_post=" << (h12a2_post * 1e12f)
                      << "ps wins=" << rres.critical_bypass_wins
                      << " pin_net=" << dv.netName(dv.pinNet(crit_leaf_pin)) << "\n";
            check(rres.critical_bypass_wins == 0 && dv.pinNet(crit_leaf_pin) == n_d3,
                  "12a2: per-pin Early Hold Floor must reject ALL Topology G variants when hold-tight!");

            tx12a2.rollback();
            est.estimateAllPlacementRc();
            tv.updateIncremental();
          }

          // 12b: Masked-Hold Guard on SpatialHfn (HfnTreeSolver + TreeVerifier)
          {
            ieco::EcoTransaction tx12b(dv);
            // Same unrelated masking hold violation: u_ff_b/Q -> u_ff_a/D
            const ieco::PinId ffa_d = findPin(ff_a, "D");
            const ieco::PinId ffb_q = findPin(ff_b, "Q");
            const ieco::NetId n_mask = dv.createNet("n_12b_mask");
            check(dv.disconnectPin(ffb_q) && dv.connectPin(ffb_q, n_mask), "12b mask ffb_q");
            check(dv.disconnectPin(ffa_d) && dv.connectPin(ffa_d, n_mask), "12b mask ffa_d");

            const ieco::NetId n_hfn = dv.createNet("n_12b_hfn");
            const ieco::PinId drv_q = findPin(ff_a, "Q");
            const ieco::PinId cap_d = findPin(ff_out, "D");
            const ieco::PinId hold_d = findPin(ff_hold, "D");
            check(dv.disconnectPin(drv_q) && dv.connectPin(drv_q, n_hfn), "12b rewire drv_q");
            check(dv.disconnectPin(cap_d) && dv.disconnectPin(hold_d), "12b disconnect endpoints");

            // 1 setup-tight AND hold-tight sink: u_12b_c0 -> 16-INV setup chain AND 1-INV hold branch!
            const ieco::InstId c0 = dv.createInst("u_12b_c0", m_inv, {1600, 2000});
            const ieco::PinId crit_pin = connPin(c0, "A", n_hfn);
            const ieco::NetId n_c0 = dv.createNet("n_12b_c0");
            connPin(c0, "Y", n_c0);

            const ieco::InstId h1 = dv.createInst("u_12b_h1", m_inv, {2200, 3000});
            connPin(h1, "A", n_c0);
            const ieco::NetId n_h1 = dv.createNet("n_12b_h1");
            connPin(h1, "Y", n_h1);
            check(dv.connectPin(hold_d, n_h1), "12b connect hold_d");

            ieco::NetId cur = n_c0;
            for (int st = 0; st < 15; ++st) {
              const ieco::InstId g =
                  dv.createInst("u_12b_s" + std::to_string(st), m_inv, {2400 + st * 200, 2000});
              connPin(g, "A", cur);
              const ieco::NetId nxt = dv.createNet("n_12b_s" + std::to_string(st));
              connPin(g, "Y", nxt);
              cur = nxt;
            }
            check(dv.connectPin(cap_d, cur), "12b connect cap_d");

            for (int i = 0; i < 14; ++i) {
              const ieco::InstId b = dv.createInst(
                  "u_12b_b" + std::to_string(i), m_inv, {8000 + i * 1800, 2000 + (i % 4) * 1000});
              connPin(b, "A", n_hfn);
            }

            est.estimateAllPlacementRc();
            tv.updateIncremental();

            ecc_placeopt::opt::SpatialHfnOptions hopts;
            hopts.allow_inverter_tree = true;
            hopts.enable_critical_sink_isolation = true;
            hopts.hfn_fanout_threshold = 8;
            hopts.leaf_max_fanout = 6;
            hopts.trunk_max_fanout = 4;
            hopts.max_utilization = 0.95;
            (void)ecc_placeopt::opt::runSpatialHfnSynthesis(session, est, hopts);
            tv.updateIncremental();

            const float crit_hold_after = tv.pinWorstSlack(crit_pin, ieco::CornerMode::kEarly);
            check(crit_hold_after >= -3e-12f,
                  "12b: SpatialHfn TreeVerifier must NOT direct-tap a hold-tight sink into a masked hold violation!");
            check(dv.pinNet(crit_pin) != n_hfn,
                  "12b: hold-tight sink must receive buffering instead of a 0-stage direct tap!");

            tx12b.rollback();
            est.estimateAllPlacementRc();
            tv.updateIncremental();
          }
        }

        // --------------------------------------------------------------------
        // 13. RepairDesign InputCapGuard Regression Tests:
        //     13a: 95-100% loaded parent net (previously a blind spot!) must NOT
        //          be pushed into cap violation by downstream gate upsize!
        //     13b: >32-pin parent net (previously skipped by pins.size() <= 32!)
        //          must STILL protect upstream driver max_cap!
        // --------------------------------------------------------------------
        {
          const ieco::MasterId m_buf0p5 = dv.findMaster("BUFX0P5");
          const ieco::MasterId m_buf1 = dv.findMaster("BUFX1");
          const ieco::MasterId m_inv = dv.findMaster("INVX1");
          const ieco::NetId n_a = dv.findNet("a_in");
          check(m_buf0p5 != ieco::kInvalidId && m_buf1 != ieco::kInvalidId &&
                    m_inv != ieco::kInvalidId && n_a != ieco::kInvalidId,
                "13 missing masters/a_in");
          auto connTerm = [&](ieco::InstId iid, std::string_view term, ieco::NetId nid) {
            for (ieco::PinId p : dv.instPins(iid)) {
              if (dv.isPinAlive(p) && dv.pinTermName(p) == term) {
                check(dv.connectPin(p, nid), "Check #13 connectPin failed");
                return;
              }
            }
            check(false, "Check #13 missing term " + std::string(term));
          };

          // 13a: 95-100% loaded parent net (BUFX0P5 max_cap = 0.008 pF)
          {
            ieco::EcoTransaction tx13a(dv);
            const ieco::NetId n_par = dv.createNet("n_13a_par");
            const ieco::NetId n_heavy = dv.createNet("n_13a_heavy");
            const ieco::InstId pdrv = dv.createInst("u_13a_pdrv", m_buf0p5, {2000, 2000});
            const ieco::InstId victim = dv.createInst("u_13a_victim", m_buf0p5, {2400, 2000});
            const ieco::InstId pad = dv.createInst("u_13a_pad", m_buf1, {2800, 2000});
            connTerm(pdrv, "A", n_a);
            connTerm(pdrv, "Y", n_par);
            connTerm(victim, "A", n_par);
            connTerm(victim, "Y", n_heavy);
            connTerm(pad, "A", n_par);
            // Put heavy load on n_heavy so RepairDesign wants to upsize victim (BUFX0P5 -> BUFX4)
            for (int i = 0; i < 6; ++i) {
              const ieco::InstId s = dv.createInst("u_13a_s" + std::to_string(i), m_buf4,
                                                   {4000 + i * 600, 2000});
              connTerm(s, "A", n_heavy);
            }
            est.estimateAllPlacementRc();
            tv.updateIncremental();

            const float pre_par_cap = tv.netTotalCap(n_par, ieco::CornerMode::kLate);
            const auto pre_par_drv = ecc_placeopt::opt::measureNetDrv(dv, tv, n_par);
            check(pre_par_drv.cap_vios == 0 && pre_par_cap > 0.0070e-12f,
                  "13a expected parent net to start DRV-clean near 95% max_cap");

            ecc_placeopt::opt::RepairDesignOptions rdopts;
            rdopts.pre_placement = true;
            rdopts.max_utilization = 0.95;
            (void)ecc_placeopt::opt::runRepairDesign(session, est, scale, nullptr, rdopts);
            tv.updateIncremental();

            const auto post_par_drv = ecc_placeopt::opt::measureNetDrv(dv, tv, n_par);
            check(post_par_drv.cap_vios == 0,
                  "13a: InputCapGuard must prevent 95-100% loaded parent net from breaking max_cap");

            tx13a.rollback();
            est.estimateAllPlacementRc();
            tv.updateIncremental();
          }

          // 13b: >32-pin parent net (BUFX4 max_cap = 0.250 pF, 50 pins loaded to ~96%)
          {
            ieco::EcoTransaction tx13b(dv);
            const ieco::NetId n_big = dv.createNet("n_13b_big");
            const ieco::NetId n_heavy = dv.createNet("n_13b_heavy");
            const ieco::InstId pdrv = dv.createInst("u_13b_pdrv", m_buf4, {2000, 3000});
            const ieco::InstId victim = dv.createInst("u_13b_victim", m_buf0p5, {2400, 3000});
            connTerm(pdrv, "A", n_a);
            connTerm(pdrv, "Y", n_big);
            connTerm(victim, "A", n_big);
            connTerm(victim, "Y", n_heavy);
            // 18 BUFX4 (0.144pF) + 31 INVX1 (0.093pF) + victim BUFX0P5 (0.003pF) = 0.240pF (~96%), 51 pins > 32!
            for (int i = 0; i < 18; ++i) {
              const ieco::InstId l = dv.createInst("u_13b_b" + std::to_string(i), m_buf4,
                                                   {2600 + (i % 6) * 200, 3000 + (i / 6) * 200});
              connTerm(l, "A", n_big);
            }
            for (int i = 0; i < 31; ++i) {
              const ieco::InstId l = dv.createInst("u_13b_i" + std::to_string(i), m_inv,
                                                   {2600 + (i % 8) * 200, 4000 + (i / 8) * 200});
              connTerm(l, "A", n_big);
            }
            for (int i = 0; i < 6; ++i) {
              const ieco::InstId s = dv.createInst("u_13b_s" + std::to_string(i), m_buf4,
                                                   {6000 + i * 600, 3000});
              connTerm(s, "A", n_heavy);
            }
            est.estimateAllPlacementRc();
            tv.updateIncremental();

            const auto pre_big_drv = ecc_placeopt::opt::measureNetDrv(dv, tv, n_big);
            check(pre_big_drv.cap_vios == 0 && dv.netPins(n_big).size() > 32u,
                  "13b expected >32-pin parent net to start DRV-clean near 96% max_cap");

            ecc_placeopt::opt::RepairDesignOptions rdopts;
            rdopts.pre_placement = true;
            rdopts.max_utilization = 0.95;
            (void)ecc_placeopt::opt::runRepairDesign(session, est, scale, nullptr, rdopts);
            tv.updateIncremental();

            const auto post_big_drv = ecc_placeopt::opt::measureNetDrv(dv, tv, n_big);
            check(post_big_drv.cap_vios == 0,
                  "13b: InputCapGuard must protect >32-pin parent net from cap-breaking downstream upsize");

            tx13b.rollback();
            est.estimateAllPlacementRc();
            tv.updateIncremental();
          }

          // ------------------------------------------------------------------
          // 14. OpenROAD-Parity RepairDesign + FwdSlew + LoadIsolation Tests:
          //     14a: Configurable cap_margin honored (0% untouched, 25% repaired)
          //          + max_wire_length_m mid-segment quadratic wire splitting!
          //     14b: runForwardSlewPass fixes overloaded net with ZERO buffers!
          //     14c: probeLoadIsolation isolates off-path loads near driver!
          // ------------------------------------------------------------------
          {
            // 14a: Configurable cap_margin + long-wire splitting
            ieco::EcoTransaction tx14a(dv);
            const ieco::NetId n_marg = dv.createNet("n_14a_marg");
            const ieco::InstId mdrv = dv.createInst("u_14a_mdrv", m_buf1, {2000, 5000});
            connTerm(mdrv, "A", n_a);
            connTerm(mdrv, "Y", n_marg);
            // BUFX1 max_cap = 15 fF; 2 x BUFX4 (8fF) + short wire -> ~13.2 fF (~88% max_cap, 0 DRV at 0% margin!)
            const ieco::InstId ml1 = dv.createInst("u_14a_ml1", m_buf4, {2800, 5000});
            const ieco::InstId ml2 = dv.createInst("u_14a_ml2", m_buf1, {3200, 5000});
            connTerm(ml1, "A", n_marg);
            connTerm(ml2, "A", n_marg);
            est.estimateAllPlacementRc();
            tv.updateIncremental();

            const float cap_14a = tv.netTotalCap(n_marg, ieco::CornerMode::kLate);
            const float mcap_14a = tv.pinMaxCapLimit(dv.netDriverPin(n_marg));
            check(cap_14a > 0.72f * mcap_14a && cap_14a < mcap_14a,
                  "14a expected net cap in (72%, 100%) of max_cap");

            // At cap_margin = 0.0, u_14a_mdrv MUST NOT be touched.
            {
              ecc_placeopt::opt::RepairDesignOptions rd0;
              rd0.pre_placement = true;
              rd0.cap_margin = 0.0f;
              rd0.slew_margin = 0.0f;
              (void)ecc_placeopt::opt::runRepairDesign(session, est, scale, nullptr, rd0);
              check(dv.instMaster(mdrv) == m_buf1,
                    "14a: cap_margin=0 must leave zero-DRV 85% cap net untouched");
            }
            // At cap_margin = 0.30 (effective limit = 70% max_cap), RepairDesign MUST repair it!
            {
              ecc_placeopt::opt::RepairDesignOptions rd30;
              rd30.pre_placement = true;
              rd30.cap_margin = 0.30f;
              rd30.slew_margin = 0.0f;
              const auto r30 = ecc_placeopt::opt::runRepairDesign(session, est, scale, nullptr, rd30);
              check(r30.resized_drivers >= 1u || r30.inserted_buffers >= 1u,
                    "14a: configurable cap_margin=0.30 must trigger RepairDesign on 85% loaded net");
              check(dv.instMaster(mdrv) == m_buf4,
                    "14a: BUFX1 driver should upsize to BUFX4 to satisfy cap_margin=0.30");
            }
            tx14a.rollback();
            est.estimateAllPlacementRc();
            tv.updateIncremental();
          }

          {
            // 14a-2: max_wire_length_m internal mid-segment splitting on a single 2-pin long wire
            ieco::EcoTransaction tx14w(dv);
            const ieco::NetId n_wl = dv.createNet("n_14w_long");
            const ieco::InstId wdrv = dv.createInst("u_14w_drv", m_buf4, {1000, 6000});
            const ieco::InstId wsnk = dv.createInst("u_14w_snk", m_buf1, {29000, 6000});
            connTerm(wdrv, "A", n_a);
            connTerm(wdrv, "Y", n_wl);
            connTerm(wsnk, "A", n_wl);
            est.estimateAllPlacementRc();
            tv.updateIncremental();

            ecc_placeopt::opt::RepairDesignOptions rdw;
            rdw.pre_placement = true;
            rdw.max_wire_length_m = 10e-6;  // 10 um limit on 28 um wire -> must split internally!
            const auto rw = ecc_placeopt::opt::runRepairDesign(session, est, scale, nullptr, rdw);
            check(rw.inserted_buffers >= 2u,
                  "14a-2: max_wire_length_m must split single 28um wire segment internally with >=2 repeaters");
            tx14w.rollback();
            est.estimateAllPlacementRc();
            tv.updateIncremental();
          }

          {
            // 14b: runForwardSlewPass fixes overloaded driver in-place with ZERO buffers!
            ieco::EcoTransaction tx14b(dv);
            const ieco::NetId n_fs = dv.createNet("n_14b_fs");
            const ieco::InstId fdrv = dv.createInst("u_14b_drv", m_buf0p5, {2000, 7000});
            connTerm(fdrv, "A", n_a);
            connTerm(fdrv, "Y", n_fs);
            const ieco::InstId fl1 = dv.createInst("u_14b_l1", m_buf4, {2800, 7000});
            connTerm(fl1, "A", n_fs);
            est.estimateAllPlacementRc();
            tv.updateIncremental();

            const uint32_t alive_pre_fs = dv.aliveInstCount();
            ecc_placeopt::opt::CellCandidates fs_cands;
            fs_cands.build(dv, tv, true);
            ecc_placeopt::analysis::LocalConeEvaluator fs_eval(session, est, nullptr);
            ecc_placeopt::opt::ForwardSlewOptions fs_opts;
            fs_opts.check_hold = false;
            fs_opts.hold_margin_s = -1.0f;
            fs_opts.cap_ratio_thresh = 0.75f;
            fs_opts.slew_ratio_thresh = 0.85f;
            const auto fs_res = ecc_placeopt::opt::runForwardSlewPass(fs_eval, scale, fs_cands, fs_opts);
            check(dv.aliveInstCount() == alive_pre_fs,
                  "14b: runForwardSlewPass must NEVER insert buffers");
            check(fs_res.driver_upsizes + fs_res.load_downsizes >= 1u,
                  "14b: runForwardSlewPass must repair overloaded BUFX0P5 net in-place");
            tx14b.rollback();
            est.estimateAllPlacementRc();
            tv.updateIncremental();
          }

          {
            // 14c: probeLoadIsolation isolates remote non-critical loads on a ZERO-DRV
            //      overloaded DFF CK->Q critical net (reproducing aes_dec/arm9 DFF bottleneck)!
            ieco::EcoTransaction tx14c(dv);
            const ieco::InstId ff_a = dv.findInst("u_ff_a");
            const ieco::InstId ff_out = dv.findInst("u_ff_out");
            check(ff_a != ieco::kInvalidId && ff_out != ieco::kInvalidId, "14c missing u_ff_a/u_ff_out");
            auto findPinOn = [&](ieco::InstId iid, std::string_view term) -> ieco::PinId {
              for (ieco::PinId p : dv.instPins(iid)) {
                if (dv.isPinAlive(p) && dv.pinTermName(p) == term) return p;
              }
              check(false, "14c missing pin " + std::string(term));
              return ieco::kInvalidId;
            };
            const ieco::PinId ffa_q = findPinOn(ff_a, "Q");
            const ieco::PinId ffout_d = findPinOn(ff_out, "D");
            const ieco::NetId n_iso = dv.createNet("n_14c_iso");
            check(dv.disconnectPin(ffa_q) && dv.connectPin(ffa_q, n_iso), "14c rewire ffa_q");
            check(dv.disconnectPin(ffout_d), "14c disconnect ffout_d");

            // Critical path branch: 8-INV chain from u_ff_a/Q -> u_ff_out/D
            ieco::NetId cur_n = n_iso;
            for (int k = 0; k < 8; ++k) {
              const ieco::InstId g = dv.createInst("u_14c_c" + std::to_string(k), m_inv,
                                                   {1800 + k * 400, 2000});
              connTerm(g, "A", cur_n);
              const ieco::NetId nxt = dv.createNet("n_14c_c" + std::to_string(k));
              connTerm(g, "Y", nxt);
              cur_n = nxt;
            }
            // A side input with slack must not hide a slower reconvergent
            // path through another pin of the very same load.
            {
              ieco::EcoTransaction branch(dv);
              const auto gate = dv.createInst("u_side_load", dv.findMaster("NAND2X1"), {5200, 2000});
              const auto out_net = dv.createNet("n_side_load");
              connTerm(gate, "A", n_iso);
              connTerm(gate, "B", cur_n);
              connTerm(gate, "Y", out_net);
              check(dv.connectPin(ffout_d, out_net), "connect side-load endpoint");
              est.estimateAllPlacementRc();
              tv.updateIncremental();
              const float direct = tv.pinWorstSlack(findPinOn(gate, "A"), ieco::CornerMode::kLate);
              const float slow = tv.pinWorstSlack(findPinOn(gate, "B"), ieco::CornerMode::kLate);
              const auto worst = ecc_placeopt::opt::singleOutputLoadSlack(dv, tv, gate);
              check(std::isfinite(direct) && std::isfinite(slow) && direct > slow + 1e-12f &&
                        worst && *worst <= slow + 1e-13f,
                    "side-load screening must include the slower input");
              branch.rollback();
            }
            check(dv.connectPin(ffout_d, cur_n), "14c connect ffout_d");

            // 6 heavy remote non-critical loads pulling DFFX1 Q load to ~54 fF (still < 150 fF max_cap = 0 DRV!)
            for (int k = 0; k < 6; ++k) {
              const ieco::InstId off = dv.createInst("u_14c_off" + std::to_string(k), m_buf4,
                                                     {26000 + k * 600, 2000 + (k % 3) * 1000});
              connTerm(off, "A", n_iso);
            }
            est.estimateAllPlacementRc();
            tv.updateIncremental();

            ecc_placeopt::opt::CellCandidates iso_cands;
            iso_cands.build(dv, tv, true);
            ecc_placeopt::analysis::LocalConeEvaluator iso_eval(session, est, nullptr);
            ecc_placeopt::opt::SetupOpOptions iso_opts;
            iso_opts.check_hold = false;
            iso_opts.hold_margin_s = -1.0f;
            iso_opts.use_gr_routes = false;
            auto prop = ecc_placeopt::opt::probeLoadIsolation(n_iso, iso_eval, scale, iso_cands, iso_opts);
            check(prop.has_value(),
                  "14c: probeLoadIsolation must propose isolating heavy remote off-path loads on DFF net");
            check(prop->kind == ecc_placeopt::opt::StructuralProposalKind::kLoadIsolation &&
                      prop->inserted_buffers == 1u && prop->out_gain_s > 0.0f,
                  "14c: LoadIsolation proposal must insert 1 buffer with positive cone slack gain");
            const auto out = ecc_placeopt::opt::applyStructuralProposal(*prop, iso_eval, scale, iso_opts);
            check(out.committed && out.inserted_buffers == 1u && out.cone_slack_gain_s > 0.0f,
                  "14c: applyStructuralProposal must cleanly commit DFF LoadIsolation");

            tx14c.rollback();
            est.estimateAllPlacementRc();
            tv.updateIncremental();
          }

          for (bool logic_driver : {false, true}) {
            // All sixteen data branches are critical. Test a register output
            // and a weak combinational output with exactly the same loads.
            ieco::EcoTransaction tx(dv);
            const auto launch = dv.findInst("u_ff_a");
            const auto q = dv.findInstPin(launch, "Q");
            const auto launch_master = dv.instMaster(launch);
            const auto clock = dv.pinNet(dv.findInstPin(launch, "CK"));
            const auto data = dv.createNet("root_data");
            check(dv.disconnectPin(q) && dv.connectPin(q, data), "isolation test launch net");
            auto driver_pin = q;
            if (logic_driver) {
              const auto src = dv.createNet("root_src");
              check(dv.disconnectPin(q) && dv.connectPin(q, src), "connect logic source");
              const auto gate = dv.createInst("root_driver", m_nand2, {3400, 2000});
              connTerm(gate, "A", src);
              connTerm(gate, "B", n_a);
              connTerm(gate, "Y", data);
              driver_pin = dv.findInstPin(gate, "Y");
            }
            std::vector<ieco::NetId> nets;
            for (int i = 0; i < 16; ++i) {
              const std::string tag = "root_leaf_" + std::to_string(i);
              const auto gate = dv.createInst(tag, m_buf4, {4000, 2000});
              connTerm(gate, "A", data);
              nets.push_back(dv.createNet(tag + "_out"));
              connTerm(gate, "Y", nets.back());
            }
            const auto nand = dv.findMaster("NAND2X1");
            for (size_t i = 0; i + 1 < nets.size(); i += 2) {
              const std::string tag = "root_join_" + std::to_string(i);
              const auto gate = dv.createInst(tag, nand, {5600, 2000});
              connTerm(gate, "A", nets[i]);
              connTerm(gate, "B", nets[i + 1]);
              nets.push_back(dv.createNet(tag + "_out"));
              connTerm(gate, "Y", nets.back());
            }
            auto net = nets.back();
            for (int j = 0; j < 16; ++j) {
              const auto label = "root_path_" + std::to_string(j);
              const auto gate = dv.createInst(label, m_inv, {7200 + j * 600, 2000});
              connTerm(gate, "A", net);
              net = dv.createNet(label + "_n");
              connTerm(gate, "Y", net);
            }
            const auto capture = dv.findInstPin(dv.findInst("u_ff_out"), "D");
            check(dv.disconnectPin(capture) && dv.connectPin(capture, net), "capture root paths");
            est.estimateAllPlacementRc();
            tv.updateIncremental();
            ecc_placeopt::opt::CellCandidates choices;
            choices.build(dv, tv, true);
            ecc_placeopt::analysis::LocalConeEvaluator root_eval(session, est, nullptr);
            ecc_placeopt::opt::SetupOpOptions opts;
            opts.check_hold = false;
            opts.use_gr_routes = false;
            if (logic_driver) {
              const auto off = ecc_placeopt::opt::probeLoadIsolation(data, root_eval, scale,
                                                                      choices, opts);
              check(!off || off->vg_plan.nodes.front().loads.size() < 16,
                    "whole combinational isolation must be opt-in");
              opts.allow_logic_isolation = true;
            }
            const auto proposal = ecc_placeopt::opt::probeLoadIsolation(data, root_eval, scale,
                                                                         choices, opts);
            check(proposal && proposal->vg_plan.nodes.size() == 1 &&
                      proposal->vg_plan.nodes[0].loads.size() == 16 &&
                      proposal->logic_isolation == logic_driver,
                  "root isolation must screen a plan moving every critical sink");
            if (logic_driver) {
              auto bad = *proposal;
              auto& loads = bad.vg_plan.nodes.front().loads;
              loads.front() = loads.back();
              const auto before = dv.computeStructureHash();
              check(!ecc_placeopt::opt::applyStructuralProposal(bad, root_eval, scale, opts).committed,
                    "duplicate load in isolation proposal");
              opts.allow_logic_isolation = false;
              check(!ecc_placeopt::opt::applyStructuralProposal(*proposal, root_eval, scale, opts).committed &&
                        dv.computeStructureHash() == before,
                    "disabling isolation before replay must preserve the design");
              opts.allow_logic_isolation = true;
            }
            const auto result = ecc_placeopt::opt::applyStructuralProposal(*proposal, root_eval,
                                                                            scale, opts);
            check(result.committed && result.cone_slack_gain_s > 0.0f &&
                      dv.netPins(data).size() == 2 && dv.netDriverPin(data) == driver_pin &&
                      dv.instMaster(launch) == launch_master &&
                      dv.pinNet(dv.findInstPin(launch, "CK")) == clock,
                  "root isolation must leave the launch register and clock intact");
            tx.rollback();
            est.estimateAllPlacementRc();
            tv.updateIncremental();
          }

          {
            // 14d: Dual-Polarity VG exact 1-hop downstream slew bonus harvested ONCE (no double-counting!)
            ecc_placeopt::opt::DualPolarityVgInput in;
            in.root_net = 1u;
            in.driver_inst = 1u;
            in.root_x = 0;
            in.root_y = 0;
            in.driver_intrinsic_s = 20e-12f;
            in.driver_res_ohm = 300.0f;
            in.driver_max_cap_f = 200e-15f;
            in.ref_fo4_delay_s = 35e-12f;
            in.ref_input_cap_f = 2e-15f;
            in.wire_res_per_m = 200e3;
            in.wire_cap_per_m = 200e-12;
            in.dbu_per_micron = 1000;
            in.max_buffers = 4;
            in.max_depth = 3;

            ecc_placeopt::opt::DualPolarityRepeater buf;
            buf.master = 10u;
            buf.input_cap_f = 2e-15f;
            buf.intrinsic_rise_s = 25e-12f;
            buf.intrinsic_fall_s = 25e-12f;
            buf.drive_res_rise_ohm = 250.0f;
            buf.drive_res_fall_ohm = 250.0f;
            buf.max_cap_f = 200e-15f;
            buf.is_inverter = false;
            in.repeaters.push_back(buf);

            ecc_placeopt::opt::DualPolarityLoad ld;
            ld.pin = 2u;
            ld.x = 20000;
            ld.y = 0;
            ld.capacitance_f = 5e-15f;
            ld.required_rise_s = 1.0e-9f;
            ld.required_fall_s = 1.0e-9f;
            ld.buffered_slew_bonus_s = 0.0f;
            in.loads.push_back(ld);

            const auto res_no_bonus = ecc_placeopt::opt::solveDualPolarityVg(in);
            check(res_no_bonus.valid && res_no_bonus.repeater_count == 0u,
                  "14d: short light wire without slew bonus should prefer 0 buffers");

            in.loads[0].buffered_slew_bonus_s = 60e-12f;
            const auto res_with_bonus = ecc_placeopt::opt::solveDualPolarityVg(in);
            check(res_with_bonus.valid && res_with_bonus.repeater_count == 1u,
                  "14d: 60ps 1-hop slew bonus must trigger exactly 1 repeater (never double-counted!)");
            check(res_with_bonus.root_slack_s > res_no_bonus.root_slack_s + 20e-12,
                  "14d: 1-hop slew bonus must strictly improve VG root slack");
          }

          {
            // 15a: Non-vacuous positive + negative controls for repeater stacking prevention
            //      (library now has INVX1 + INVX4 so fast_invs.size() >= 2; all cells inside
            //      the 40um x 10um die!).
            ieco::EcoTransaction tx15(dv);
            const ieco::InstId ff_a = dv.findInst("u_ff_a");
            const ieco::InstId ff_out = dv.findInst("u_ff_out");
            const ieco::MasterId m_nand2 = dv.findMaster("NAND2X1");
            check(ff_a != ieco::kInvalidId && ff_out != ieco::kInvalidId &&
                      m_nand2 != ieco::kInvalidId,
                  "15a missing FFs/NAND2X1");
            auto findPin15 = [&](ieco::InstId iid, std::string_view term) -> ieco::PinId {
              for (ieco::PinId p : dv.instPins(iid)) {
                if (dv.isPinAlive(p) && dv.pinTermName(p) == term) return p;
              }
              check(false, "15a missing pin");
              return ieco::kInvalidId;
            };
            const ieco::PinId ffa_q = findPin15(ff_a, "Q");
            const ieco::PinId ffout_d = findPin15(ff_out, "D");
            const ieco::NetId n_drv = dv.createNet("n_15_drv");
            const ieco::NetId n_mid = dv.createNet("n_15_mid");
            check(dv.disconnectPin(ffa_q) && dv.connectPin(ffa_q, n_drv), "15a rewire Q");
            check(dv.disconnectPin(ffout_d) && dv.connectPin(ffout_d, n_drv), "15a connect D");

            // Add 16 parallel heavy loads inside die bounds (32..36um) so n_drv hits heavy_cap
            // (> 14 * c_buf_typ AND > 0.45 * drv_max_cap) and genuinely benefits from INVX1->INVX4!
            for (int k = 0; k < 16; ++k) {
              const ieco::InstId ld = dv.createInst(
                  "u_15_ld_" + std::to_string(k), m_buf4,
                  {32000 + (k % 4) * 1000, 2000 + (k / 4) * 1000});
              connTerm(ld, "A", n_drv);
            }
            est.estimateAllPlacementRc();
            tv.updateIncremental();

            ecc_placeopt::opt::CellCandidates c15;
            c15.build(dv, tv, true);
            ecc_placeopt::analysis::LocalConeEvaluator e15(session, est, nullptr);
            ecc_placeopt::opt::SetupOpOptions s15;
            s15.check_hold = false;
            s15.hold_margin_s = -1.0f;
            s15.use_gr_routes = false;
            s15.include_inverters = true;
            s15.min_gain_s = 1e-12f;

            // Positive control: WITHOUT a repeater on the critical sink u_ff_out/D,
            // probeInverterPair MUST succeed (non-vacuous proof that fast_invs.size() >= 2
            // and heavy_cap pass cleanly!).
            const auto inv2_pos =
                ecc_placeopt::opt::probeInverterPair(n_drv, e15, scale, c15, s15);
            check(inv2_pos.has_value(),
                  "15a positive control: probeInverterPair must fire on heavy-cap net without downstream repeater");

            // Negative control: insert existing rd_buf (BUFX4) in front of critical u_ff_out/D;
            // probeInverterPair MUST now refuse to stack INV->INV in front of rd_buf!
            check(dv.disconnectPin(ffout_d), "15a disconnect D for rd_buf");
            const ieco::InstId rd_b = dv.createInst("rd_buf_15", m_buf4, {28000, 2000});
            connTerm(rd_b, "A", n_drv);
            connTerm(rd_b, "Y", n_mid);
            check(dv.connectPin(ffout_d, n_mid), "15a connect D via rd_buf");
            est.estimateAllPlacementRc();
            tv.updateIncremental();

            const auto inv2_blocked =
                ecc_placeopt::opt::probeInverterPair(n_drv, e15, scale, c15, s15);
            check(!inv2_blocked.has_value(),
                  "15a negative control: probeInverterPair must refuse to stack INV->INV in front of critical rd_buf");

            // Case 2: u_ff_a/Q -> 4 sibling 2-stage INV->INV chains (fanout=4, no cap DRV);
            // VG must NOT stack a 3rd repeater stage in front of any 2-stage INV chain!
            {
              ieco::EcoTransaction tx15_vg(dv);
              const ieco::NetId n_vg = dv.createNet("n_15_vg");
              check(dv.disconnectPin(ffa_q) && dv.connectPin(ffa_q, n_vg), "15a_vg rewire Q");
              check(dv.disconnectPin(ffout_d), "15a_vg disconnect D");
              for (int k = 0; k < 4; ++k) {
                const ieco::InstId ia = dv.createInst(
                    "midhfn_opt_15a_" + std::to_string(k), m_inv, {32000, 2000 + k * 1000});
                const ieco::InstId ib = dv.createInst(
                    "midhfn_opt_15b_" + std::to_string(k), m_inv, {35000, 2000 + k * 1000});
                const ieco::NetId ni1 = dv.createNet("n_15_vg_i1_" + std::to_string(k));
                const ieco::NetId ni2 = dv.createNet("n_15_vg_i2_" + std::to_string(k));
                connTerm(ia, "A", n_vg);
                connTerm(ia, "Y", ni1);
                connTerm(ib, "A", ni1);
                connTerm(ib, "Y", ni2);
                if (k == 0) check(dv.connectPin(ffout_d, ni2), "15a_vg connect D");
              }
              est.estimateAllPlacementRc();
              tv.updateIncremental();

              const auto vg_blocked =
                  ecc_placeopt::opt::probeRebufferNetVg(n_vg, e15, scale, c15, s15);
              check(!vg_blocked.has_value(),
                    "15a: probeRebufferNetVg must refuse to stack a 3rd repeater stage in front of a 2-stage INV chain");
              tx15_vg.rollback();
            }

            tx15.rollback();
            est.estimateAllPlacementRc();
            tv.updateIncremental();
          }

          {
            // 15b (P0.1): Malformed MappedCone fails replaceCone AFTER creating an instance;
            // verify edit.ok == false even if created_insts is non-empty!
            ieco::EcoTransaction tx15b(dv);
            const ieco::InstId ff_a = dv.findInst("u_ff_a");
            const ieco::NetId n_qa_b = dv.findNet("n_qa");
            const ieco::NetId n_out_b = dv.createNet("n_15b_out");
            const ieco::InstId g_old = dv.createInst("u_15b_old", m_inv, {5000, 2000});
            connTerm(g_old, "A", n_qa_b);
            connTerm(g_old, "Y", n_out_b);
            ecc_placeopt::abc_bridge::ExtractedCone bad_cone;
            bad_cone.cone_insts = {g_old};
            bad_cone.pi_nets = {n_qa_b};
            bad_cone.po_nets = {n_out_b};
            ieco::MappedCone bad_mc;
            bad_mc.input_nets = {n_qa_b};
            bad_mc.output_nets = {n_out_b};
            bad_mc.output_driver_signals = {1u};
            ieco::MappedConeNode mn;
            mn.name_hint = "bad_node_0";
            mn.master = m_inv;
            mn.location = {5000, 2000};
            // Invalid input port name -> fails AFTER creating node 0 (reproducing P0.1:
            // edit.ok == false with non-empty edit.created_insts!).
            mn.input_connections = {{"NONEXISTENT_PIN", 0u}};
            mn.output_port_name = "Y";
            bad_mc.nodes.push_back(mn);
            const auto edit = ecc_placeopt::abc_bridge::spliceConeIntoDesign(dv, bad_cone, bad_mc);
            check(!edit.ok && !edit.created_insts.empty(),
                  "15b (P0.1): malformed cone splice must report edit.ok == false even when created_insts is populated");
            check(dv.isInstAlive(g_old), "15b (P0.1): failed splice must leave original inst alive");
            (void)ff_a;
            tx15b.rollback();
          }

          {
            // 15c (P0.2): Unified TrialScope::classifyNetMutation for 2-pin buffer insert,
            // 2-pin unbuffer (moving existing sink pin), and explicit equivalent pin swap!
            ieco::EcoTransaction tx15c(dv);
            const ieco::MasterId m_nand2 = dv.findMaster("NAND2X1");
            const ieco::InstId ff_a = dv.findInst("u_ff_a");
            const ieco::InstId ff_b = dv.findInst("u_ff_b");
            const ieco::InstId ff_out = dv.findInst("u_ff_out");
            auto findPin15c = [&](ieco::InstId iid, std::string_view term) -> ieco::PinId {
              for (ieco::PinId p : dv.instPins(iid)) {
                if (dv.isPinAlive(p) && dv.pinTermName(p) == term) return p;
              }
              check(false, "15c missing pin");
              return ieco::kInvalidId;
            };
            const ieco::PinId ffa_q = findPin15c(ff_a, "Q");
            const ieco::PinId ffb_q = findPin15c(ff_b, "Q");
            const ieco::PinId ffout_d = findPin15c(ff_out, "D");
            const ieco::NetId n_2p = dv.createNet("n_15c_2p");
            const ieco::NetId n_2p_b = dv.createNet("n_15c_2p_b");
            check(dv.disconnectPin(ffa_q) && dv.connectPin(ffa_q, n_2p), "15c rewire ffa");
            check(dv.disconnectPin(ffout_d) && dv.connectPin(ffout_d, n_2p), "15c rewire ffout");
            est.estimateAllPlacementRc();
            tv.updateIncremental();

            ecc_placeopt::analysis::LocalConeEvaluator e15c(session, est, nullptr);
            // Subcase 1: 2-pin buffer insert (count stays 2, sink changes S -> B/A) => kStructural!
            {
              ecc_placeopt::analysis::LocalConeEvaluator::TrialScope trial(e15c, {&ff_a, 1},
                                                                           {&n_2p, 1});
              ieco::BufferTreePlan plan;
              plan.net = n_2p;
              plan.nodes.push_back({m_buf4, {15000, 2000}, {ffout_d}, {}});
              const auto bres = dv.applyBufferTree(plan);
              check(bres.ok && bres.insertions.size() == 1u, "15c 2-pin insert failed");
              trial.trackCreatedNet(bres.insertions[0].output_net);
              check(trial.classifyNetMutation(n_2p) ==
                        ecc_placeopt::analysis::LocalConeEvaluator::TrialScope::NetMutation::kStructural,
                    "15c (P0.2): 2-pin buffer insert surviving net must classify as kStructural");
              check(trial.classifyNetMutation(bres.insertions[0].output_net) ==
                        ecc_placeopt::analysis::LocalConeEvaluator::TrialScope::NetMutation::kStructural,
                    "15c (P0.2): 2-pin buffer insert created net must classify as kStructural");
            }
            // Subcase 2: 2-pin unbuffer (D -> B -> S becomes D -> S; S already in orig_pin_loc_) => kStructural!
            {
              const ieco::InstId b_mid = dv.createInst("u_15c_buf", m_buf4, {15000, 2000});
              check(dv.disconnectPin(ffout_d), "15c unbuf disconnect D");
              connTerm(b_mid, "A", n_2p);
              connTerm(b_mid, "Y", n_2p_b);
              check(dv.connectPin(ffout_d, n_2p_b), "15c unbuf connect D");
              est.estimateAllPlacementRc();
              tv.updateIncremental();

              std::vector<ieco::NetId> both{n_2p, n_2p_b};
              ecc_placeopt::analysis::LocalConeEvaluator::TrialScope trial(e15c, {&b_mid, 1}, both);
              check(dv.removeBuffer(b_mid), "15c removeBuffer failed");
              check(trial.classifyNetMutation(n_2p) ==
                        ecc_placeopt::analysis::LocalConeEvaluator::TrialScope::NetMutation::kStructural,
                    "15c (P0.2): 2-pin unbuffer moving existing pin must classify as kStructural");
            }
            // Subcase 3: Registered equivalent pin swap => kEquivalentPinSwap!
            {
              const ieco::NetId na = dv.createNet("n_15c_pa");
              const ieco::NetId nb = dv.createNet("n_15c_pb");
              const ieco::NetId ny = dv.createNet("n_15c_py");
              const ieco::InstId g_nd = dv.createInst("u_15c_nand", m_nand2, {10000, 3000});
              check(dv.disconnectPin(ffa_q) && dv.connectPin(ffa_q, na), "15c swap ffa");
              check(dv.disconnectPin(ffb_q) && dv.connectPin(ffb_q, nb), "15c swap ffb");
              connTerm(g_nd, "A", na);
              connTerm(g_nd, "B", nb);
              connTerm(g_nd, "Y", ny);
              est.estimateAllPlacementRc();
              tv.updateIncremental();

              const ieco::PinId pa = findPin15c(g_nd, "A");
              const ieco::PinId pb = findPin15c(g_nd, "B");
              std::vector<ieco::NetId> snets{na, nb, ny};
              ecc_placeopt::analysis::LocalConeEvaluator::TrialScope trial(e15c, {&g_nd, 1}, snets);
              trial.markEquivalentPinSwapNet(na);
              trial.markEquivalentPinSwapNet(nb);
              check(dv.swapEquivalentPins(g_nd, pa, pb), "15c swapEquivalentPins failed");
              check(trial.classifyNetMutation(na) ==
                        ecc_placeopt::analysis::LocalConeEvaluator::TrialScope::NetMutation::kEquivalentPinSwap,
                    "15c (P0.2): registered pin swap net A must classify as kEquivalentPinSwap");
              check(trial.classifyNetMutation(nb) ==
                        ecc_placeopt::analysis::LocalConeEvaluator::TrialScope::NetMutation::kEquivalentPinSwap,
                    "15c (P0.2): registered pin swap net B must classify as kEquivalentPinSwap");
            }
            tx15c.rollback();
            est.estimateAllPlacementRc();
            tv.updateIncremental();
          }

          {
            // 15d (P0.4): FIXED buffer must NEVER be removed by RTO!
            ieco::EcoTransaction tx15d(dv);
            const ieco::InstId fixed_buf = dv.findInst("u_fixed_buf");
            const ieco::InstId ff_a = dv.findInst("u_ff_a");
            const ieco::InstId ff_out = dv.findInst("u_ff_out");
            check(fixed_buf != ieco::kInvalidId && dv.isInstFixed(fixed_buf),
                  "15d u_fixed_buf must exist and be FIXED");
            auto findPin15d = [&](ieco::InstId iid, std::string_view term) -> ieco::PinId {
              for (ieco::PinId p : dv.instPins(iid)) {
                if (dv.isPinAlive(p) && dv.pinTermName(p) == term) return p;
              }
              check(false, "15d missing pin");
              return ieco::kInvalidId;
            };
            const ieco::PinId ffa_q = findPin15d(ff_a, "Q");
            const ieco::PinId fb_a = findPin15d(fixed_buf, "A");
            const ieco::PinId fb_y = findPin15d(fixed_buf, "Y");
            const ieco::PinId ffout_d = findPin15d(ff_out, "D");
            const ieco::NetId n_d1 = dv.createNet("n_15d_1");
            const ieco::NetId n_d2 = dv.createNet("n_15d_2");
            const ieco::NetId n_d3 = dv.createNet("n_15d_3");
            const ieco::InstId b_extra = dv.createInst("u_15d_extra_buf", m_buf1, {25000, 5000});
            check(dv.disconnectPin(ffa_q) && dv.connectPin(ffa_q, n_d1), "15d ffa->n1");
            check(dv.disconnectPin(fb_a) && dv.connectPin(fb_a, n_d1), "15d fb_a->n1");
            check(dv.disconnectPin(fb_y) && dv.connectPin(fb_y, n_d2), "15d fb_y->n2");
            connTerm(b_extra, "A", n_d2);
            connTerm(b_extra, "Y", n_d3);
            check(dv.disconnectPin(ffout_d) && dv.connectPin(ffout_d, n_d3), "15d ffout->n3");
            est.estimateAllPlacementRc();
            tv.updateIncremental();

            ecc_placeopt::opt::CellCandidates c15d;
            c15d.build(dv, tv, true);
            ecc_placeopt::analysis::LocalConeEvaluator e15d(session, est, nullptr);
            ecc_placeopt::opt::RepeaterTreeOptOptions rto_opts;
            rto_opts.use_gr_routes = false;
            rto_opts.check_hold = false;
            rto_opts.slack_cutoff_s = 1.0f;
            rto_opts.min_gain_s = 1e-12f;
            (void)ecc_placeopt::opt::runRepeaterTreeOpt(e15d, scale, c15d, rto_opts);
            check(dv.isInstAlive(fixed_buf),
                  "15d (P0.4): RTO must NEVER remove a FIXED buffer even on a back-to-back chain!");
            tx15d.rollback();
            est.estimateAllPlacementRc();
            tv.updateIncremental();
          }

          {
            // 15e: Batched Phase-0 unbuffer (`dry_run` + `applyUnbufferBatch`) and batched
            //      Phase-B structural commit (`applyStructuralProposalsBatched` + two-stage
            //      `full_incremental_buffer_trial` + fallback isolation).
            const ieco::InstId ff_a = dv.findInst("u_ff_a");
            const ieco::InstId ff_b = dv.findInst("u_ff_b");
            const ieco::InstId ff_out = dv.findInst("u_ff_out");
            const ieco::InstId ff_hold = dv.findInst("u_ff_hold_dst");
            check(ff_a != ieco::kInvalidId && ff_b != ieco::kInvalidId &&
                      ff_out != ieco::kInvalidId && ff_hold != ieco::kInvalidId,
                  "15e missing base FFs");

            // Part 1: Two disjoint redundant buffers probed with dry_run=true and committed in 1 batch.
            {
              ieco::EcoTransaction tx_ub(dv);
              const ieco::PinId ffa_q = dv.findInstPin(ff_a, "Q");
              const ieco::PinId ffb_q = dv.findInstPin(ff_b, "Q");
              const ieco::PinId ffout_d = dv.findInstPin(ff_out, "D");
              const ieco::PinId ffhold_d = dv.findInstPin(ff_hold, "D");

              const ieco::NetId n_a0 = dv.createNet("n_15e_a0");
              const ieco::NetId n_a1 = dv.createNet("n_15e_a1");
              const ieco::NetId n_a2 = dv.createNet("n_15e_a2");
              const ieco::NetId n_b0 = dv.createNet("n_15e_b0");
              const ieco::NetId n_b1 = dv.createNet("n_15e_b1");
              const ieco::NetId n_b2 = dv.createNet("n_15e_b2");
              const ieco::InstId d1 = dv.createInst("u_15e_drv1", m_buf4, {2000, 2000});
              const ieco::InstId b1 = dv.createInst("u_15e_ub1", m_buf1, {2400, 2000});
              const ieco::InstId d2 = dv.createInst("u_15e_drv2", m_buf4, {2000, 3000});
              const ieco::InstId b2 = dv.createInst("u_15e_ub2", m_buf1, {2400, 3000});
              check(dv.disconnectPin(ffa_q) && dv.connectPin(ffa_q, n_a0), "15e ffa->n_a0");
              connTerm(d1, "A", n_a0);
              connTerm(d1, "Y", n_a1);
              connTerm(b1, "A", n_a1);
              connTerm(b1, "Y", n_a2);
              check(dv.disconnectPin(ffout_d) && dv.connectPin(ffout_d, n_a2), "15e ffout->n_a2");

              check(dv.disconnectPin(ffb_q) && dv.connectPin(ffb_q, n_b0), "15e ffb->n_b0");
              connTerm(d2, "A", n_b0);
              connTerm(d2, "Y", n_b1);
              connTerm(b2, "A", n_b1);
              connTerm(b2, "Y", n_b2);
              check(dv.disconnectPin(ffhold_d) && dv.connectPin(ffhold_d, n_b2),
                    "15e ffhold->n_b2");

              est.estimateAllPlacementRc();
              tv.updateIncremental();
              const float wns_before = tv.globalMetrics().setup_wns;

              ecc_placeopt::opt::CellCandidates c15e;
              c15e.build(dv, tv, true);
              ecc_placeopt::analysis::LocalConeEvaluator e15e(session, est, nullptr);
              ecc_placeopt::opt::SetupOpOptions uopts;
              uopts.check_hold = false;
              uopts.hold_margin_s = -1.0f;
              uopts.use_gr_routes = false;
              uopts.dry_run = true;

              const auto p1 = ecc_placeopt::opt::tryUnbufferInst(b1, e15e, uopts, &c15e);
              const auto p2 = ecc_placeopt::opt::tryUnbufferInst(b2, e15e, uopts, &c15e);
              check(p1.removed_cells == 1u && p2.removed_cells == 1u,
                    "15e: dry_run tryUnbufferInst must accept both redundant short-net buffers");
              check(dv.isInstAlive(b1) && dv.isInstAlive(b2),
                    "15e: dry_run tryUnbufferInst must not mutate the netlist");

              uopts.dry_run = false;
              std::vector<ecc_placeopt::opt::PendingUnbufferEdit> batch = {
                  {b1, p1.co_resized_inst, p1.chosen_master},
                  {b2, p2.co_resized_inst, p2.chosen_master},
              };
              std::vector<bool> flags;
              const uint32_t c_cnt =
                  ecc_placeopt::opt::applyUnbufferBatch(batch, e15e, uopts, &c15e, &flags);
              check(c_cnt == 2u && flags.size() == 2u && flags[0] && flags[1],
                    "15e: applyUnbufferBatch must commit both disjoint buffers in one batch");
              check(!dv.isInstAlive(b1) && !dv.isInstAlive(b2),
                    "15e: both unbuffered cells must be removed after batch commit");
              check(tv.globalMetrics().setup_wns >= wns_before - 1e-12f,
                    "15e: batched unbuffer must not regress setup WNS");

              tx_ub.rollback();
              est.estimateAllPlacementRc();
              tv.updateIncremental();
            }

            // Part 2: Two disjoint LoadIsolation proposals committed in 1 batch + fallback on stale item.
            {
              ieco::EcoTransaction tx_pb(dv);
              const ieco::PinId ffa_q = dv.findInstPin(ff_a, "Q");
              const ieco::PinId ffb_q = dv.findInstPin(ff_b, "Q");
              const ieco::PinId ffout_d = dv.findInstPin(ff_out, "D");
              const ieco::PinId ffhold_d = dv.findInstPin(ff_hold, "D");

              auto buildOverloadedBranch = [&](const std::string& tag, ieco::PinId launch_q,
                                               ieco::PinId cap_d, int32_t base_y) -> ieco::NetId {
                const ieco::NetId n_iso = dv.createNet("n_15e_iso_" + tag);
                check(dv.disconnectPin(launch_q) && dv.connectPin(launch_q, n_iso),
                      "15e rewire launch");
                if (dv.pinNet(cap_d) != ieco::kInvalidId) check(dv.disconnectPin(cap_d), "15e disc cap");
                ieco::NetId cur = n_iso;
                for (int k = 0; k < 8; ++k) {
                  const ieco::InstId g =
                      dv.createInst("u_15e_" + tag + "_c" + std::to_string(k), m_inv,
                                    {1800 + k * 400, base_y});
                  connTerm(g, "A", cur);
                  const ieco::NetId nxt = dv.createNet("n_15e_" + tag + "_c" + std::to_string(k));
                  connTerm(g, "Y", nxt);
                  cur = nxt;
                }
                check(dv.connectPin(cap_d, cur), "15e connect cap");
                for (int k = 0; k < 6; ++k) {
                  const ieco::InstId off =
                      dv.createInst("u_15e_" + tag + "_off" + std::to_string(k), m_buf4,
                                    {26000 + k * 600, base_y + (k % 2) * 1000});
                  connTerm(off, "A", n_iso);
                }
                return n_iso;
              };

              const ieco::NetId n_iso1 = buildOverloadedBranch("b1", ffa_q, ffout_d, 2000);
              const ieco::NetId n_iso2 = buildOverloadedBranch("b2", ffb_q, ffhold_d, 3000);
              est.estimateAllPlacementRc();
              tv.updateIncremental();
              const float wns_before = tv.globalMetrics().setup_wns;

              ecc_placeopt::opt::CellCandidates c15e;
              c15e.build(dv, tv, true);
              ecc_placeopt::analysis::LocalConeEvaluator e15e(session, est, nullptr);
              ecc_placeopt::opt::SetupOpOptions bopts;
              bopts.check_hold = false;
              bopts.hold_margin_s = -1.0f;
              bopts.use_gr_routes = false;

              auto prop1 = ecc_placeopt::opt::probeLoadIsolation(n_iso1, e15e, scale, c15e, bopts);
              auto prop2 = ecc_placeopt::opt::probeLoadIsolation(n_iso2, e15e, scale, c15e, bopts);
              check(prop1.has_value() && prop2.has_value(),
                    "15e: probeLoadIsolation must propose both disjoint branches");

              // (a) Clean disjoint batch: commits both in a single transaction with 0 rollbacks
              //     and strictly 1 authoritative STA sync (no per-created-net mid-wave syncs!).
              {
                ieco::EcoTransaction tx_clean(dv);
                tv.resetTrialEvalStats();
                std::vector<ecc_placeopt::opt::BatchedProposalItem> items = {
                    {&*prop1, bopts},
                    {&*prop2, bopts},
                };
                const auto bres = ecc_placeopt::opt::applyStructuralProposalsBatched(
                    items, e15e, scale, /*check_hold=*/false, -1.0f, bopts.wns_tolerance_s, 0.96);
                const auto st_pb = tv.trialEvalStats();
                check(bres.committed_count == 2u && bres.batch_rollbacks == 0u &&
                          bres.outcomes[0].committed && bres.outcomes[1].committed,
                      "15e: applyStructuralProposalsBatched must commit 2 disjoint proposals in 1 wave");
                if (tv.activeBackend() == ieco::TimingBackendKind::kOpenSta) {
                  check(st_pb.full_sync_updates == 1u && st_pb.drv_full_rebuilds == 0u,
                        "15e: 2-item LoadIsolation batch must use exactly 1 STA sync and 0 drv_rb");
                }
                check(tv.globalMetrics().setup_wns >= wns_before - 1e-12f,
                      "15e: batched Phase B commit must not regress setup WNS");
                tx_clean.rollback();
                est.estimateAllPlacementRc();
                tv.updateIncremental();
              }

              // (b) Mixed batch with one valid proposal + one stale invalid proposal: valid commits!
              {
                ieco::EcoTransaction tx_mix(dv);
                ecc_placeopt::opt::StructuralProposal bad_prop = *prop2;
                bad_prop.primary_net = ieco::kInvalidId;
                std::vector<ecc_placeopt::opt::BatchedProposalItem> items = {
                    {&*prop1, bopts},
                    {&bad_prop, bopts},
                };
                const auto bres = ecc_placeopt::opt::applyStructuralProposalsBatched(
                    items, e15e, scale, /*check_hold=*/false, -1.0f, bopts.wns_tolerance_s, 0.96);
                check(bres.committed_count == 1u && bres.outcomes[0].committed &&
                          !bres.outcomes[1].committed,
                      "15e: mixed batch must cleanly commit valid proposal and skip invalid one");
                check(tv.globalMetrics().setup_wns >= wns_before - 1e-12f,
                      "15e: mixed batch must not regress setup WNS");
                tx_mix.rollback();
                est.estimateAllPlacementRc();
                tv.updateIncremental();
              }

              tx_pb.rollback();
              est.estimateAllPlacementRc();
              tv.updateIncremental();
            }

            // 15f: Route A inner-loop full-STA prohibition + batched LoadDownsize + telemetry gate.
            {
              ieco::EcoTransaction tx_ra(dv);
              est.estimateAllPlacementRc();
              tv.updateIncremental();

              ecc_placeopt::opt::CellCandidates c15f;
              c15f.build(dv, tv, true);
              ecc_placeopt::analysis::LocalConeEvaluator e15f(session, est, nullptr);
              e15f.resetTrialStats();
              tv.resetTrialEvalStats();

              // (a) ScopedForbidExplicitFullTrials must intercept accidental evaluateFullIncremental()
              //     and downgrade to local projection while recording blocked_explicit_full_trials.
              const ieco::InstId g1 = dv.findInst("u_g1");
              if (g1 != ieco::kInvalidId && dv.isInstAlive(g1)) {
                const auto cur_m = dv.instMaster(g1);
                const auto up_cands = c15f.upsizeCandidates(cur_m, false, 4);
                if (!up_cands.empty()) {
                  ecc_placeopt::analysis::LocalConeEvaluator::ScopedForbidExplicitFullTrials guard(e15f);
                  std::vector<ieco::NetId> lnets;
                  for (ieco::PinId p : dv.instPins(g1)) {
                    const auto n = dv.pinNet(p);
                    if (n != ieco::kInvalidId && !dv.isClockNet(n)) lnets.push_back(n);
                  }
                  ecc_placeopt::analysis::LocalConeEvaluator::TrialScope ts(e15f, {&g1, 1}, lnets);
                  check(dv.replaceMaster(g1, up_cands.front()), "15f guard replaceMaster");
                  (void)ts.evaluateFullIncremental({}, lnets);
                }
                const auto st_guard = e15f.trialStats();
                check(st_guard.blocked_explicit_full_trials == 1u &&
                          st_guard.explicit_full_trials == 0u &&
                          st_guard.local_trials == 1u,
                      "15f: ScopedForbidExplicitFullTrials must block explicit full trial and stay local");
              }

              // (b) runRepairSetup in Placement mode (`use_gr_routes = false`) with
              //     allow_load_isolation = true, allow_inverter_pair = true, allow_load_downsize = true
              //     must keep explicit_full_trials == 0, blocked_explicit_full_trials == 0,
              //     and fallback_full_trials == 0 while syncing authoritatively at batch boundaries.
              e15f.resetTrialStats();
              tv.resetTrialEvalStats();
              ecc_placeopt::opt::RepairSetupOptions ropts;
              ropts.use_gr_routes = false;
              ropts.check_hold = false;
              ropts.hold_margin_s = -1.0f;
              ropts.allow_load_isolation = true;
              ropts.allow_inverter_pair = true;
              ropts.allow_load_downsize = true;
              ropts.allow_vg_rebuffer = true;
              ropts.max_passes = 2;
              ropts.max_commits = 16;
              const auto rres = ecc_placeopt::opt::runRepairSetup(e15f, scale, c15f, nullptr, ropts);
              check(rres.explicit_full_trials == 0u,
                    "15f: inner Placement repairSetup must never execute explicit_full_trials");
              check(rres.blocked_explicit_full_trials == 0u,
                    "15f: inner Placement repairSetup must never attempt blocked explicit full trials");
              check(rres.fallback_full_trials == 0u,
                    "15f: inner Placement repairSetup must have zero silent fallback_full_trials");
              check(rres.sta_trials == rres.local_trials,
                    "15f: every inner repairSetup STA trial must complete in kLocalProjection");
              check(std::abs(tv.globalMetrics().setup_wns - rres.wns_after_s) < 1e-12f,
                    "15f: post-repairSetup WNS must match authoritative TimingView");
              const uint64_t ph_sum = rres.sync_p0a + rres.sync_p0b_ld + rres.sync_p0b_lr +
                                      rres.sync_pa + rres.sync_pb_buf + rres.sync_pb_oth +
                                      rres.sync_cone;
              check(ph_sum <= rres.full_sync_updates,
                    "15f: per-phase sync breakdown must not exceed total full_sync_updates");

              tx_ra.rollback();
              est.estimateAllPlacementRc();
              tv.updateIncremental();
            }

            // 15g: Batched Phase-0b LogicRestructure (`probeLogicRestructure` +
            //      `applyLogicRestructureBatch`) commits disjoint INV-INV pairs in 1 STA sync
            //      with zero full DRV rebuilds (`drv_full_rebuilds == 0`).
            {
              ieco::EcoTransaction tx_lr(dv);
              const ieco::PinId ffa_q = dv.findInstPin(ff_a, "Q");
              const ieco::PinId ffb_q = dv.findInstPin(ff_b, "Q");
              const ieco::PinId ffout_d = dv.findInstPin(ff_out, "D");
              const ieco::PinId ffhold_d = dv.findInstPin(ff_hold, "D");

              const ieco::NetId n_a0 = dv.createNet("n_15g_a0");
              const ieco::NetId n_a1 = dv.createNet("n_15g_a1");
              const ieco::NetId n_a2 = dv.createNet("n_15g_a2");
              const ieco::NetId n_b0 = dv.createNet("n_15g_b0");
              const ieco::NetId n_b1 = dv.createNet("n_15g_b1");
              const ieco::NetId n_b2 = dv.createNet("n_15g_b2");
              const ieco::InstId i1a = dv.createInst("u_15g_i1a", m_inv, {2000, 2000});
              const ieco::InstId i2a = dv.createInst("u_15g_i2a", m_inv, {2400, 2000});
              const ieco::InstId i1b = dv.createInst("u_15g_i1b", m_inv, {2000, 3000});
              const ieco::InstId i2b = dv.createInst("u_15g_i2b", m_inv, {2400, 3000});
              check(dv.disconnectPin(ffa_q) && dv.connectPin(ffa_q, n_a0), "15g ffa->n_a0");
              connTerm(i1a, "A", n_a0);
              connTerm(i1a, "Y", n_a1);
              connTerm(i2a, "A", n_a1);
              connTerm(i2a, "Y", n_a2);
              check(dv.disconnectPin(ffout_d) && dv.connectPin(ffout_d, n_a2), "15g ffout->n_a2");

              check(dv.disconnectPin(ffb_q) && dv.connectPin(ffb_q, n_b0), "15g ffb->n_b0");
              connTerm(i1b, "A", n_b0);
              connTerm(i1b, "Y", n_b1);
              connTerm(i2b, "A", n_b1);
              connTerm(i2b, "Y", n_b2);
              check(dv.disconnectPin(ffhold_d) && dv.connectPin(ffhold_d, n_b2),
                    "15g ffhold->n_b2");

              est.estimateAllPlacementRc();
              tv.updateIncremental();
              const float wns_before = tv.globalMetrics().setup_wns;

              ecc_placeopt::opt::CellCandidates c15g;
              c15g.build(dv, tv, true);
              ecc_placeopt::analysis::LocalConeEvaluator e15g(session, est, nullptr);
              ecc_placeopt::opt::SetupOpOptions lopts;
              lopts.check_hold = false;
              lopts.hold_margin_s = -1.0f;
              lopts.use_gr_routes = false;
              lopts.dry_run = true;

              tv.resetTrialEvalStats();
              const auto p1 = ecc_placeopt::opt::probeLogicRestructure(i1a, i2a, e15g, c15g, lopts);
              const auto p2 = ecc_placeopt::opt::probeLogicRestructure(i1b, i2b, e15g, c15g, lopts);
              check(p1.has_value() && p2.has_value(),
                    "15g: probeLogicRestructure must propose both disjoint INV-INV pairs");
              check(dv.isInstAlive(i1a) && dv.isInstAlive(i2a) && dv.isInstAlive(i1b) &&
                        dv.isInstAlive(i2b),
                    "15g: probeLogicRestructure must remain strictly read-only");
              const auto st_probe = tv.trialEvalStats();
              check(st_probe.full_sync_updates == 0u,
                    "15g: probeLogicRestructure must execute 0 full STA syncs");

              lopts.dry_run = false;
              std::vector<ecc_placeopt::opt::PendingLogicRestructure> lbatch{*p1, *p2};
              std::vector<bool> lflags;
              const uint32_t lc =
                  ecc_placeopt::opt::applyLogicRestructureBatch(lbatch, e15g, lopts, c15g, &lflags);
              const auto st_commit = tv.trialEvalStats();
              check(lc == 2u && lflags.size() == 2u && lflags[0] && lflags[1],
                    "15g: applyLogicRestructureBatch must commit both disjoint pairs in 1 wave");
              check(!dv.isInstAlive(i1a) && !dv.isInstAlive(i2a) && !dv.isInstAlive(i1b) &&
                        !dv.isInstAlive(i2b),
                    "15g: all 4 bypassed inverters must be removed after batch commit");
              if (tv.activeBackend() == ieco::TimingBackendKind::kOpenSta) {
                check(st_commit.full_sync_updates == 1u && st_commit.drv_full_rebuilds == 0u,
                      "15g: 2-item LogicRestructure batch must use exactly 1 STA sync and 0 drv_rb");
              }
              check(tv.globalMetrics().setup_wns >= wns_before - 1e-12f,
                    "15g: batched LogicRestructure must not regress setup WNS");

              tx_lr.rollback();
              est.estimateAllPlacementRc();
              tv.updateIncremental();
            }
          }
        }
      }

      session.flushAllAndDetach();
    }

    // ------------------------------------------------------------------------
    // 16. OpenSTA sync-storm discipline regression: verify WaveDrvTracker
    //     never triggers mid-wave syncs on created nets, batched Phase-0b
    //     LogicRestructure commits in 1 STA sync with 0 drv_rb, and
    //     runRepairSetup keeps syncs & per-phase breakdown tightly bounded.
    // ------------------------------------------------------------------------
    if (ieco::TimingView::isOpenStaAvailable()) {
      ieco::EcoSession osess;
      auto& odv = osess.design();
      auto& otv = osess.timing();
      check(odv.attachFromCurrentIdm(), "16: attachFromCurrentIdm failed");
      ieco::OpenStaAttachConfig ocfg;
      ocfg.max_lib_paths = {max_lib.string()};
      ocfg.min_lib_paths = {min_lib.string()};
      ocfg.sdc_path = sdc_path.string();
      ocfg.top_module_name = "wave4_top";
      ocfg.thread_count = 1;
      check(otv.attachFromOpenSta(ocfg), "16: attachFromOpenSta failed");

      const auto oscale = ecc_placeopt::analysis::TechDesignScale::calibrate(odv, otv);
      ecc_placeopt::analysis::ParasiticEstimator oest(odv, otv, nullptr);
      oest.estimateAllPlacementRc();
      otv.updateIncremental();

      const ieco::MasterId om_buf4 = odv.findMaster("BUFX4");
      const ieco::MasterId om_inv = odv.findMaster("INVX1");
      const ieco::InstId off_a = odv.findInst("u_ff_a");
      const ieco::InstId off_b = odv.findInst("u_ff_b");
      const ieco::InstId off_out = odv.findInst("u_ff_out");
      const ieco::InstId off_hold = odv.findInst("u_ff_hold_dst");
      auto oConn = [&](ieco::InstId inst, const char* term, ieco::NetId nid) {
        const ieco::PinId p = odv.findInstPin(inst, term);
        check(p != ieco::kInvalidId && odv.connectPin(p, nid),
              std::string("16: connect ") + term);
      };

      // 16a: Two disjoint LoadIsolation buffer insertions must commit in EXACTLY 1 OpenSTA sync
      //      (0 mid-wave syncs from WaveDrvTracker::bindCreatedNetToEdit, 0 drv_rb).
      {
        ieco::EcoTransaction tx_pb(odv);
        const ieco::PinId ffa_q = odv.findInstPin(off_a, "Q");
        const ieco::PinId ffb_q = odv.findInstPin(off_b, "Q");
        const ieco::PinId ffout_d = odv.findInstPin(off_out, "D");
        const ieco::PinId ffhold_d = odv.findInstPin(off_hold, "D");

        auto buildHeavy = [&](const std::string& tag, ieco::PinId launch_q, ieco::PinId cap_d,
                              int32_t base_y) -> ieco::NetId {
          const ieco::NetId n_iso = odv.createNet("n_16a_iso_" + tag);
          check(odv.disconnectPin(launch_q) && odv.connectPin(launch_q, n_iso), "16a launch");
          if (odv.pinNet(cap_d) != ieco::kInvalidId) check(odv.disconnectPin(cap_d), "16a disc cap");
          ieco::NetId cur = n_iso;
          for (int k = 0; k < 8; ++k) {
            const ieco::InstId g =
                odv.createInst("u_16a_" + tag + "_c" + std::to_string(k), om_inv,
                               {1800 + k * 400, base_y});
            oConn(g, "A", cur);
            const ieco::NetId nxt = odv.createNet("n_16a_" + tag + "_c" + std::to_string(k));
            oConn(g, "Y", nxt);
            cur = nxt;
          }
          check(odv.connectPin(cap_d, cur), "16a cap");
          for (int k = 0; k < 6; ++k) {
            const ieco::InstId off =
                odv.createInst("u_16a_" + tag + "_off" + std::to_string(k), om_buf4,
                               {26000 + k * 600, base_y + (k % 2) * 1000});
            oConn(off, "A", n_iso);
          }
          return n_iso;
        };

        const ieco::NetId n1 = buildHeavy("b1", ffa_q, ffout_d, 2000);
        const ieco::NetId n2 = buildHeavy("b2", ffb_q, ffhold_d, 3000);
        oest.estimateAllPlacementRc();
        otv.updateIncremental();

        ecc_placeopt::opt::CellCandidates oc;
        oc.build(odv, otv, true);
        ecc_placeopt::analysis::LocalConeEvaluator oe(osess, oest, nullptr);
        ecc_placeopt::opt::SetupOpOptions bopts;
        bopts.check_hold = false;
        bopts.hold_margin_s = -1.0f;
        bopts.use_gr_routes = false;
        bopts.full_incremental_buffer_trial = false;

        auto prop1 = ecc_placeopt::opt::probeLoadIsolation(n1, oe, oscale, oc, bopts);
        auto prop2 = ecc_placeopt::opt::probeLoadIsolation(n2, oe, oscale, oc, bopts);
        check(prop1.has_value() && prop2.has_value(),
              "16a: OpenSTA probeLoadIsolation must propose both disjoint branches");

        otv.updateIncremental();
        otv.resetTrialEvalStats();
        std::vector<ecc_placeopt::opt::BatchedProposalItem> items = {
            {&*prop1, bopts},
            {&*prop2, bopts},
        };
        const auto bres = ecc_placeopt::opt::applyStructuralProposalsBatched(
            items, oe, oscale, /*check_hold=*/false, -1.0f, bopts.wns_tolerance_s, 0.96);
        const auto st = otv.trialEvalStats();
        check(bres.committed_count == 2u && bres.batch_rollbacks == 0u,
              "16a: OpenSTA 2-item LoadIsolation batch must commit both cleanly");
        check(st.full_sync_updates == 1u && st.drv_full_rebuilds == 0u,
              "16a: OpenSTA 2-item LoadIsolation batch must use exactly 1 STA sync and 0 drv_rb "
              "(got syncs=" + std::to_string(st.full_sync_updates) +
                  " drv_rb=" + std::to_string(st.drv_full_rebuilds) + ")");

        tx_pb.rollback();
        otv.reconcileReclaimedSlots();
        oest.estimateAllPlacementRc();
        otv.updateIncremental();
      }

      // 16b: Two disjoint INV-INV pairs probed & committed via applyLogicRestructureBatch
      //      under OpenSTA must use 0 probe syncs, 1 commit sync, and 0 drv_rb.
      {
        ieco::EcoTransaction tx_lr(odv);
        const ieco::PinId ffa_q = odv.findInstPin(off_a, "Q");
        const ieco::PinId ffb_q = odv.findInstPin(off_b, "Q");
        const ieco::PinId ffout_d = odv.findInstPin(off_out, "D");
        const ieco::PinId ffhold_d = odv.findInstPin(off_hold, "D");

        const ieco::NetId n_a_pre = odv.createNet("n_16b_a_pre");
        const ieco::NetId n_a0 = odv.createNet("n_16b_a0");
        const ieco::NetId n_a1 = odv.createNet("n_16b_a1");
        const ieco::NetId n_a2 = odv.createNet("n_16b_a2");
        const ieco::NetId n_b_pre = odv.createNet("n_16b_b_pre");
        const ieco::NetId n_b0 = odv.createNet("n_16b_b0");
        const ieco::NetId n_b1 = odv.createNet("n_16b_b1");
        const ieco::NetId n_b2 = odv.createNet("n_16b_b2");
        const ieco::InstId da = odv.createInst("u_16b_da", om_buf4, {1600, 2000});
        const ieco::InstId i1a = odv.createInst("u_16b_i1a", om_inv, {2000, 2000});
        const ieco::InstId i2a = odv.createInst("u_16b_i2a", om_inv, {2400, 2000});
        const ieco::InstId db = odv.createInst("u_16b_db", om_buf4, {1600, 3000});
        const ieco::InstId i1b = odv.createInst("u_16b_i1b", om_inv, {2000, 3000});
        const ieco::InstId i2b = odv.createInst("u_16b_i2b", om_inv, {2400, 3000});
        check(odv.disconnectPin(ffa_q) && odv.connectPin(ffa_q, n_a_pre), "16b ffa->n_a_pre");
        oConn(da, "A", n_a_pre);
        oConn(da, "Y", n_a0);
        oConn(i1a, "A", n_a0);
        oConn(i1a, "Y", n_a1);
        oConn(i2a, "A", n_a1);
        oConn(i2a, "Y", n_a2);
        check(odv.disconnectPin(ffout_d) && odv.connectPin(ffout_d, n_a2), "16b ffout->n_a2");

        check(odv.disconnectPin(ffb_q) && odv.connectPin(ffb_q, n_b_pre), "16b ffb->n_b_pre");
        oConn(db, "A", n_b_pre);
        oConn(db, "Y", n_b0);
        oConn(i1b, "A", n_b0);
        oConn(i1b, "Y", n_b1);
        oConn(i2b, "A", n_b1);
        oConn(i2b, "Y", n_b2);
        check(odv.disconnectPin(ffhold_d) && odv.connectPin(ffhold_d, n_b2), "16b ffhold->n_b2");

        oest.estimateAllPlacementRc();
        otv.updateIncremental();

        ecc_placeopt::opt::CellCandidates oc;
        oc.build(odv, otv, true);
        ecc_placeopt::analysis::LocalConeEvaluator oe(osess, oest, nullptr);
        ecc_placeopt::opt::SetupOpOptions lopts;
        lopts.check_hold = false;
        lopts.hold_margin_s = -1.0f;
        lopts.use_gr_routes = false;
        lopts.dry_run = true;

        otv.resetTrialEvalStats();
        const auto p1 = ecc_placeopt::opt::probeLogicRestructure(i1a, i2a, oe, oc, lopts);
        const auto p2 = ecc_placeopt::opt::probeLogicRestructure(i1b, i2b, oe, oc, lopts);
        check(p1.has_value() && p2.has_value(),
              "16b: OpenSTA probeLogicRestructure must propose both INV-INV pairs");
        check(otv.trialEvalStats().full_sync_updates == 0u,
              "16b: OpenSTA probeLogicRestructure must execute 0 full STA syncs");

        lopts.dry_run = false;
        std::vector<ecc_placeopt::opt::PendingLogicRestructure> lbatch{*p1, *p2};
        std::vector<bool> lflags;
        const uint32_t lc =
            ecc_placeopt::opt::applyLogicRestructureBatch(lbatch, oe, lopts, oc, &lflags);
        const auto st = otv.trialEvalStats();
        check(lc == 2u && lflags.size() == 2u && lflags[0] && lflags[1],
              "16b: OpenSTA applyLogicRestructureBatch must commit both pairs");
        check(st.full_sync_updates == 1u && st.drv_full_rebuilds == 0u,
              "16b: OpenSTA 2-item LogicRestructure batch must use exactly 1 STA sync and 0 drv_rb "
              "(got syncs=" + std::to_string(st.full_sync_updates) +
                  " drv_rb=" + std::to_string(st.drv_full_rebuilds) + ")");

        tx_lr.rollback();
        otv.reconcileReclaimedSlots();
        oest.estimateAllPlacementRc();
        otv.updateIncremental();
      }

      // 16c: OpenSTA runRepairSetup per-phase sync breakdown & tight sync discipline.
      {
        ieco::EcoTransaction tx_rs(odv);
        ecc_placeopt::opt::CellCandidates oc;
        oc.build(odv, otv, true);
        ecc_placeopt::analysis::LocalConeEvaluator oe(osess, oest, nullptr);
        oe.resetTrialStats();
        otv.resetTrialEvalStats();

        ecc_placeopt::opt::RepairSetupOptions ropts;
        ropts.use_gr_routes = false;
        ropts.check_hold = false;
        ropts.hold_margin_s = -1.0f;
        ropts.allow_load_isolation = true;
        ropts.allow_inverter_pair = true;
        ropts.allow_load_downsize = true;
        ropts.allow_vg_rebuffer = true;
        ropts.allow_logic_restructure = true;
        ropts.max_passes = 2;
        ropts.max_commits = 16;
        const auto rres = ecc_placeopt::opt::runRepairSetup(oe, oscale, oc, nullptr, ropts);
        check(rres.explicit_full_trials == 0u && rres.blocked_explicit_full_trials == 0u &&
                  rres.fallback_full_trials == 0u,
              "16c: OpenSTA runRepairSetup must stay 100% local projection");
        check(rres.drv_full_rebuilds == 0u,
              "16c: OpenSTA runRepairSetup must incur 0 full DRV rebuilds");
        const uint64_t ph_sum = rres.sync_p0a + rres.sync_p0b_ld + rres.sync_p0b_lr +
                                rres.sync_pa + rres.sync_pb_buf + rres.sync_pb_oth +
                                rres.sync_cone;
        check(ph_sum <= rres.full_sync_updates && rres.full_sync_updates <= 12u,
              "16c: OpenSTA runRepairSetup syncs must remain bounded (syncs=" +
                  std::to_string(rres.full_sync_updates) + " ph_sum=" +
                  std::to_string(ph_sum) + ")");

        tx_rs.rollback();
        otv.reconcileReclaimedSlots();
      }

      osess.flushAllAndDetach();
    }

    ecc_placeopt_native::resetData();
    fs::remove_all(work_dir);
    std::cout << "test_wave4_abc_repairs PASSED\n";
    return 0;
  } catch (const std::exception& ex) {
    ecc_placeopt_native::resetData();
    std::error_code ec;
    fs::remove_all(work_dir, ec);
    std::cerr << ex.what() << "\n";
    return 1;
  }
}
