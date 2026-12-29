// SPDX-License-Identifier: MIT
#pragma once

#include <filesystem>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace test_support {
namespace fs = std::filesystem;

inline void writeText(const fs::path& path, const std::string& text) {
  std::ofstream out(path);
  out << text;
  out.close();
  if (!out.good()) throw std::runtime_error("Cannot write " + path.string());
}

inline std::string readText(const fs::path& path) {
  std::ifstream in(path);
  if (!in.good()) throw std::runtime_error("Cannot read " + path.string());
  return {std::istreambuf_iterator<char>(in), {}};
}

// A two-register timing path with two routing layers and no combinational logic.
inline void writeTinyTimingDesign(const fs::path& root) {
  using Json = nlohmann::json;
  writeText(root / "tech.lef", R"LEF(VERSION 5.8 ;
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
  # WIDTH 0.07 ;
  WIDTH 0.10 ;
  MINWIDTH 0.08 ;
  RESISTANCE RPERSQ 0.5 ;
  CAPACITANCE CPERSQDIST 0.0002 ;
  EDGECAPACITANCE 0.00005 ;
END M1
LAYER M2
  TYPE ROUTING ;
  DIRECTION VERTICAL ;
  PITCH 0.200 ;
  # WIDTH 0.07 ;
  WIDTH 0.10 ;
  MINWIDTH 0.08 ;
  RESISTANCE RPERSQ 0.4 ;
  CAPACITANCE CPERSQDIST 0.00018 ;
  EDGECAPACITANCE 0.00004 ;
END M2
END LIBRARY
)LEF");
  writeText(root / "cells.lef", R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;

MACRO DFFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END CK
  PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.30 0.4 0.40 0.6 ; END END D
  PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.05 0.4 1.15 0.6 ; END END Q
END DFFX1

END LIBRARY
)LEF");
  writeText(root / "cells.lib", R"LIB(library(v2) {
  delay_model : table_lookup;
  time_unit : "1ns";
  voltage_unit : "1V";
  current_unit : "1mA";
  capacitive_load_unit (1, pf);
  slew_derate_from_library : 1.0;
  slew_lower_threshold_pct_rise : 20.0;
  slew_upper_threshold_pct_rise : 80.0;
  slew_lower_threshold_pct_fall : 20.0;
  slew_upper_threshold_pct_fall : 80.0;
  input_threshold_pct_rise : 50.0;
  input_threshold_pct_fall : 50.0;
  output_threshold_pct_rise : 50.0;
  output_threshold_pct_fall : 50.0;
  default_max_transition : 0.35;

  lu_table_template(d2x2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.01, 0.20");
    index_2 ("0.002, 0.050");
  }
  lu_table_template(c2x2) {
    variable_1 : constrained_pin_transition;
    variable_2 : related_pin_transition;
    index_1 ("0.01, 0.20");
    index_2 ("0.01, 0.20");
  }

  cell(DFFX1) {
    area : 1.20; cell_leakage_power : 8.0;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.006; }
    pin(D) {
      direction : input; capacitance : 0.004;
      timing() {
        related_pin : "CK"; timing_type : setup_rising;
        rise_constraint(c2x2) { values ("0.040, 0.050", "0.050, 0.060"); }
        fall_constraint(c2x2) { values ("0.040, 0.050", "0.050, 0.060"); }
      }
      timing() {
        related_pin : "CK"; timing_type : hold_rising;
        rise_constraint(c2x2) { values ("0.090, 0.095", "0.095, 0.100"); }
        fall_constraint(c2x2) { values ("0.090, 0.095", "0.095, 0.100"); }
      }
    }
    pin(Q) {
      direction : output; function : "IQ"; max_capacitance : 0.080; max_transition : 0.30;
      timing() {
        related_pin : "CK"; timing_type : rising_edge;
        cell_rise(d2x2) { values ("0.055, 0.110", "0.065, 0.125"); }
        cell_fall(d2x2) { values ("0.055, 0.110", "0.065, 0.125"); }
        rise_transition(d2x2) { values ("0.015, 0.055", "0.022, 0.070"); }
        fall_transition(d2x2) { values ("0.015, 0.055", "0.022, 0.070"); }
      }
    }
  }
}
)LIB");
  writeText(root / "design.def", R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN v2_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 40000 20000 ) ;
ROW row0 core 1000 1000 N DO 180 BY 1 STEP 200 0 ;
ROW row1 core 1000 2000 FS DO 180 BY 1 STEP 200 0 ;
TRACKS X 100 DO 200 STEP 200 LAYER M1 M2 ;
TRACKS Y 100 DO 100 STEP 200 LAYER M1 M2 ;
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M2 ( -50 -50 ) ( 50 50 ) + PLACED ( 100 1100 ) N ;
- in_a + NET in_a + DIRECTION INPUT + USE SIGNAL + LAYER M2 ( -50 -50 ) ( 50 50 ) + PLACED ( 100 3100 ) N ;
- out_y + NET out_y + DIRECTION OUTPUT + USE SIGNAL + LAYER M2 ( -50 -50 ) ( 50 50 ) + PLACED ( 39900 13100 ) N ;
END PINS
COMPONENTS 2 ;
- ff0 DFFX1 + PLACED ( 4000 1000 ) N ;
- ff1 DFFX1 + PLACED ( 32000 2000 ) FS ;
END COMPONENTS
NETS 4 ;
- clk ( PIN clk ) ( ff0 CK ) ( ff1 CK ) + USE CLOCK ;
- in_a ( PIN in_a ) ( ff0 D ) ;
- data ( ff0 Q ) ( ff1 D ) ;
- out_y ( ff1 Q ) ( PIN out_y ) ;
END NETS
END DESIGN
)DEF");
  writeText(root / "design.sdc", "create_clock -name clk -period 10 [get_ports clk]\n");
  const Json input = {{"tech_lef_path", (root / "tech.lef").string()},
                      {"lef_paths", {(root / "cells.lef").string()}}};
  writeText(root / "db.json", Json{{"INPUT", input}}.dump());
}

inline void addThirdRoutingLayer(const fs::path& root) {
  auto tech = readText(root / "tech.lef");
  tech.insert(tech.find("LAYER M2"), "LAYER V12 TYPE CUT ; SPACING 0.1 ; END V12\n");
  tech.insert(tech.find("END LIBRARY"), R"LEF(LAYER V23 TYPE CUT ; SPACING 0.1 ; END V23
LAYER M3 TYPE ROUTING ; DIRECTION HORIZONTAL ; PITCH 0.2 ; WIDTH 0.1 ; SPACING 0.1 ; END M3
VIA VIA12 DEFAULT
  LAYER M1 ; RECT -0.05 -0.05 0.05 0.05 ;
  LAYER V12 ; RECT -0.05 -0.05 0.05 0.05 ;
  LAYER M2 ; RECT -0.05 -0.05 0.05 0.05 ;
END VIA12
VIA VIA23 DEFAULT
  LAYER M2 ; RECT -0.05 -0.05 0.05 0.05 ;
  LAYER V23 ; RECT -0.05 -0.05 0.05 0.05 ;
  LAYER M3 ; RECT -0.05 -0.05 0.05 0.05 ;
END VIA23
)LEF");
  writeText(root / "tech.lef", tech);
  auto def = readText(root / "design.def");
  for (auto at = def.find("M1 M2 ;"); at != std::string::npos; at = def.find("M1 M2 ;")) {
    def.insert(at + 5, " M3");
  }
  writeText(root / "design.def", def);
}

// ThermalC1 = 0.004/C for both metals and the via. At 0, 125 and -40 C
// their resistances are 0.90, 1.40 and 0.74 times the nominal values.
inline constexpr const char* kThermalTable = R"(FORMAT OPEN_CAPTAB 1.0
TEMP_C 25.0
BEGIN LAYER_RC
  METAL M1 0.1 0.1 0.16 0.07 3.0 0.004 0.0
  METAL M2 0.1 0.1 0.07 open 3.0 0.004 0.0
  VIA V1 M1 M2 4.0 0.02 0.004 0.0
END LAYER_RC
BEGIN PREROUTE_CAP_TABLE
  LAYER M1
    open  0.1 0.1 0.04 0 0 0.18
    open  0.1 inf 0.11 0 0 0
    below 0.1 0.1 0 0.08 0 0.16
    below 0.1 inf 0 0.13 0 0
    above 0.1 0.1 0.02 0 0.08 0.15
    above 0.1 inf 0.03 0 0.11 0
    both  0.1 0.1 0 0.07 0.08 0.13
    both  0.1 inf 0 0.085 0.095 0
  END LAYER
  LAYER M2
    open  0.1 0.1 0.04 0 0 0.18
    open  0.1 inf 0.11 0 0 0
    below 0.1 0.1 0 0.08 0 0.16
    below 0.1 inf 0 0.13 0 0
  END LAYER
END PREROUTE_CAP_TABLE
)";

}  // namespace test_support
