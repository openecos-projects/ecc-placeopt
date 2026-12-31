// SPDX-License-Identifier: MIT
// Live OpenSTA and iSTA regressions for pin protection and sequential timing.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>
#include <unistd.h>

#include "PlaceoptSession.h"
#include "ecc_placeopt/analysis/critical_cone_graph.hpp"
#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/clock/useful_skew.hpp"
#include "ecc_placeopt/db/abc_bridge/abc_liberty_builder.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_extractor.hpp"
#include "ecc_placeopt/flows/repair_buffering.h"
#include "ecc_placeopt/flows/repair_buffering.hpp"
#include "ecc_placeopt/opt/buffering/spatial_hfn.hpp"
#include "ecc_placeopt/opt/phymap/phymap_aig.hpp"
#include "ecc_placeopt/opt/repair/clock_protection.hpp"
#include "ecc_placeopt/opt/repair/remove_buffers.hpp"
#include "ecc_placeopt/opt/repair/repair_design.hpp"
#include "ecc_placeopt/opt/repair/repair_hold.hpp"
#include "ecc_placeopt/opt/repair/repair_setup.hpp"
#include "ecc_placeopt/opt/repair/setup_ops.hpp"
#include "ecc_placeopt/opt/resyn/lowstack_cone_resyn.hpp"
#include "ieco/eco_session.hpp"

namespace {

namespace fs = std::filesystem;
using namespace ecc_placeopt;

static_assert(ECC_TOOLS_PLACEOPT_API_VERSION == 2);

void check(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

struct TempDirGuard {
  const fs::path root = fs::temp_directory_path() / ("ecc_pin_guards_" + std::to_string(::getpid()));

  TempDirGuard() { check(fs::create_directory(root), "Cannot create " + root.string()); }
  TempDirGuard(const TempDirGuard&) = delete;
  TempDirGuard& operator=(const TempDirGuard&) = delete;
  ~TempDirGuard() {
    std::error_code ec;
    fs::remove_all(root, ec);
  }
};

void writeText(const fs::path& path, const std::string& text) {
  std::ofstream out(path);
  out << text;
  out.close();
  check(out.good(), "Cannot write " + path.string());
}

constexpr char kTech[] = R"LEF(VERSION 5.8 ;
UNITS DATABASE MICRONS 1000 ; END UNITS
SITE core CLASS CORE ; SYMMETRY Y ; SIZE 0.200 BY 1.000 ; END core
LAYER M1
  TYPE ROUTING ; DIRECTION HORIZONTAL ; PITCH 0.200 ; WIDTH 0.100 ;
  RESISTANCE RPERSQ 0.5 ; CAPACITANCE CPERSQDIST 0.0002 ; EDGECAPACITANCE 0.00005 ;
END M1
LAYER M2
  TYPE ROUTING ; DIRECTION VERTICAL ; PITCH 0.200 ; WIDTH 0.100 ;
  RESISTANCE RPERSQ 0.4 ; CAPACITANCE CPERSQDIST 0.00018 ; EDGECAPACITANCE 0.00004 ;
END M2
END LIBRARY
)LEF";

enum class CellSet { kGuards, kFusion, kStructural, kDataMax, kGateMin, kLatch, kLatchHold };

constexpr const char* kSwapCells[] = {"TAND2_EN", "TAND2_ARC", "AND2_MACRO", "AND2", "AND2B1"};

std::string cellLef(CellSet cells = CellSet::kGuards) {
  std::ostringstream lef;
  lef << "VERSION 5.8 ;\n";
  auto cell = [&](const char* name, const char* cls, double width,
                  std::initializer_list<std::pair<std::string, std::string>> pins) {
    lef << "MACRO " << name << "\n  CLASS " << cls << " ; ORIGIN 0 0 ; SIZE " << width
        << " BY 1.000 ; SYMMETRY X Y ; ";
    if (std::string(cls) == "CORE") lef << "SITE core ;";
    double x = 0.05;
    for (const auto& [term, dir] : pins) {
      // Deliberately omit the LEF clock role on the weak FF and the SRAM.
      const bool clock = term == "CK" && std::string(name) != "DFFX1" && std::string(cls) == "CORE";
      lef << "\n  PIN " << term << " DIRECTION " << dir << " ; USE " << (clock ? "CLOCK" : "SIGNAL")
          << " ; PORT LAYER M1 ; RECT " << x << " 0.4 " << x + 0.1 << " 0.6 ; END END " << term;
      x += 0.2;
    }
    lef << "\nEND " << name << "\n";
  };
  if (cells == CellSet::kLatch || cells == CellSet::kLatchHold) {
    for (const char* name : {"DFF", "LAT_BOTH"}) {
      cell(name, "CORE", 1.6, {{"CK", "INPUT"}, {"D", "INPUT"}, {"Q", "OUTPUT"}});
    }
    cell("BUF", "CORE", 0.8, {{"A", "INPUT"}, {"Y", "OUTPUT"}});
    if (cells == CellSet::kLatchHold) {
      cell("BUF_HVT", "CORE", 0.8, {{"A", "INPUT"}, {"Y", "OUTPUT"}});
      cell("OR2", "CORE", 1.0, {{"A", "INPUT"}, {"B", "INPUT"}, {"Y", "OUTPUT"}});
    }
    lef << "END LIBRARY\n";
    return lef.str();
  }
  for (const char* name : {"DFFX1", "DFFX4"}) {
    cell(name, "CORE", 1.6, {{"CK", "INPUT"}, {"D", "INPUT"}, {"Q", "OUTPUT"}});
  }
  for (const char* name : {"CKGTX1", "CKGTX4"}) {
    cell(name, "CORE", std::string(name) == "CKGTX4" ? 2.4 : 1.2,
         {{"CK", "INPUT"}, {"E", "INPUT"}, {"ECK", "OUTPUT"}});
  }
  cell("CKGT_DUAL", "CORE", 1.6,
       {{"CK", "INPUT"}, {"E", "INPUT"}, {"ECK0", "OUTPUT"}, {"ECK1", "OUTPUT"}});
  for (const char* name : {"BUFX1", "BUFX4"}) {
    cell(name, "CORE", std::string(name) == "BUFX4" ? 1.6 : 0.8, {{"A", "INPUT"}, {"Y", "OUTPUT"}});
  }
  cell("BUF_EN_X1", "CORE", 0.8, {{"EN", "INPUT"}, {"Y", "OUTPUT"}});
  cell("ARC_ONLY_X4", "CORE", 1.6, {{"EN", "INPUT"}, {"Y", "OUTPUT"}});
  for (const char* name : {"DUAL_TS_Z_X1", "DUAL_TS_Y_X4"}) {
    cell(name, "CORE", std::string(name) == "DUAL_TS_Y_X4" ? 1.6 : 0.8,
         {{"A", "INPUT"}, {"Y", "OUTPUT"}, {"Z", "OUTPUT"}});
  }
  cell("PDBSDU", "PAD", 4.0, {{"A", "INPUT"}, {"OE", "INPUT"}, {"PAD", "INOUT"}, {"C", "OUTPUT"}});
  cell("TBUFX1", "CORE", 1.0, {{"A", "INPUT"}, {"EN", "INPUT"}, {"Y", "OUTPUT"}});
  if (cells == CellSet::kStructural) {
    cell("BUF_MACRO", "CORE", 0.8, {{"A", "INPUT"}, {"Y", "OUTPUT"}});
    cell("INVX4", "CORE", 1.6, {{"A", "INPUT"}, {"Y", "OUTPUT"}});
    cell("AOI22", "CORE", 1.2, {{"A1", "INPUT"}, {"A2", "INPUT"}, {"B1", "INPUT"},
                                 {"B2", "INPUT"}, {"Y", "OUTPUT"}});
    cell("AND2_WEAK", "CORE", 1.0, {{"A", "INPUT"}, {"B", "INPUT"}, {"Y", "OUTPUT"}});
    cell("AND2B1_X4", "CORE", 1.6, {{"A", "INPUT"}, {"B", "INPUT"}, {"Y", "OUTPUT"}});
    for (const auto* name : kSwapCells) {
      cell(name, "CORE", 1.0, {{"A", "INPUT"}, {"B", "INPUT"}, {"Y", "OUTPUT"}});
    }
    lef << "END LIBRARY\n";
    return lef.str();
  }
  if (cells == CellSet::kFusion) {
    for (const char* name : {"NAND2_NORM", "TAND2_ARC"}) {
      cell(name, "CORE", 1.0, {{"A", "INPUT"}, {"B", "INPUT"}, {"Y", "OUTPUT"}});
    }
    cell("INV_NORM", "CORE", 0.8, {{"A", "INPUT"}, {"Y", "OUTPUT"}});
    cell("TAND2_PERM", "CORE", 1.0, {{"X", "INPUT"}, {"Z", "INPUT"}, {"Y", "OUTPUT"}});
    cell("TBUF_EN", "CORE", 1.0, {{"A", "INPUT"}, {"OE", "INPUT"}, {"Y", "OUTPUT"}});
    lef << "END LIBRARY\n";
    return lef.str();
  }
  cell("AND2X1", "CORE", 1.0, {{"A", "INPUT"}, {"B", "INPUT"}, {"Y", "OUTPUT"}});
  cell("COREMAC", "CORE", 1.6, {{"CK", "INPUT"}, {"D", "INPUT"}, {"Q", "OUTPUT"}});
  cell("SRAM1R1W", "BLOCK", 6.0, {{"CK", "INPUT"}, {"DI", "INPUT"}, {"DO", "OUTPUT"}});
  lef << "END LIBRARY\n";
  return lef.str();
}

// Delays in ps, capacitances in pF.
constexpr char kLibertyTables[] = R"LIB(
  delay_model : table_lookup;
  time_unit : "1ps"; voltage_unit : "1V"; current_unit : "1mA";
  pulling_resistance_unit : "1kohm"; capacitive_load_unit(1, pf);
  slew_lower_threshold_pct_rise : 20; slew_upper_threshold_pct_rise : 80;
  slew_lower_threshold_pct_fall : 20; slew_upper_threshold_pct_fall : 80;
  input_threshold_pct_rise : 50; input_threshold_pct_fall : 50;
  output_threshold_pct_rise : 50; output_threshold_pct_fall : 50;
  default_max_transition : 250;
  lu_table_template(delay2) {
    variable_1 : input_net_transition; variable_2 : total_output_net_capacitance;
    index_1("10, 110"); index_2("0, 0.1");
  }
  lu_table_template(check2) {
    variable_1 : related_pin_transition; variable_2 : constrained_pin_transition;
    index_1("10, 110"); index_2("10, 110");
  }
)LIB";

// The recovery fixture retains the Liberty ICG declaration while omitting clock
// pin attributes and timing checks.
std::string liberty(bool annotate_gate_clock = true, CellSet cells = CellSet::kGuards) {
  std::ostringstream lib;
  lib << (cells == CellSet::kGateMin ? "library(gate_min) {" : "library(guards) {")
      << kLibertyTables;
  auto arc = [&](const char* from, int delay, int load_delay, const char* type = "combinational",
                 int loaded_slew = 45, const char* sense = "positive_unate") {
    lib << "    timing() { related_pin : \"" << from << "\"; timing_type : " << type << ";\n";
    if (std::string(type) == "combinational") lib << "      timing_sense : " << sense << ";\n";
    for (const char* table : {"cell_rise", "cell_fall"}) {
      lib << "      " << table << "(delay2) { values(\"" << delay << ", " << delay + load_delay
          << "\", \"" << delay + 5 << ", " << delay + load_delay + 5 << "\"); }\n";
    }
    for (const char* table : {"rise_transition", "fall_transition"}) {
      lib << "      " << table << "(delay2) { values(\"15, " << loaded_slew << "\", \"20, "
          << loaded_slew + 5 << "\"); }\n";
    }
    lib << "    }\n";
  };
  const char* checks = R"LIB(
    timing() { related_pin : "CK"; timing_type : setup_rising;
      rise_constraint(check2) { values("30, 30", "30, 30"); }
      fall_constraint(check2) { values("30, 30", "30, 30"); }
    }
    timing() { related_pin : "CK"; timing_type : hold_rising;
      rise_constraint(check2) { values("5, 5", "5, 5"); }
      fall_constraint(check2) { values("5, 5", "5, 5"); }
    }
)LIB";
  if (cells == CellSet::kDataMax || cells == CellSet::kGateMin) {
    const bool gate = cells == CellSet::kGateMin;
    lib << "  cell(CKGTX1) { area : 1.2;\n";
    if (gate) lib << "    clock_gating_integrated_cell : latch_posedge;\n";
    lib << R"LIB(    pin(CK) { direction : input; clock : true; }
    pin(E) { direction : input; capacitance : 0.003; }
    pin(ECK) { direction : output;
)LIB";
    if (!gate) lib << "      function : \"E\";\n";
    arc(gate ? "CK" : "E", 30, 15);
    lib << "  } }\n}\n";
    return lib.str();
  }
  if (cells == CellSet::kLatch) {
    // The downstream hold check stays tighter than the latch check even at maximum RC.
    lib << R"LIB(  cell(DFF) { area : 1.6;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; }
    pin(D) { direction : input; capacitance : 0.003;
      timing() { related_pin : "CK"; timing_type : setup_rising;
        rise_constraint(check2) { values("30, 30", "30, 30"); }
        fall_constraint(check2) { values("30, 30", "30, 30"); }
      }
      timing() { related_pin : "CK"; timing_type : hold_rising;
        rise_constraint(check2) { values("3000, 3000", "3000, 3000"); }
        fall_constraint(check2) { values("3000, 3000", "3000, 3000"); }
      }
    }
    pin(Q) { direction : output; function : "IQ";
)LIB";
    arc("CK", 45, 15, "rising_edge");
    lib << R"LIB(  } }
  cell(LAT_BOTH) { area : 1.6;
    latch(IQ, IQN) { enable : "CK"; data_in : "D"; }
    pin(CK) { direction : input; clock : true; }
    pin(D) { direction : input; capacitance : 0.003;
)LIB" << checks << R"LIB(    }
    pin(Q) { direction : output; function : "IQ";
)LIB";
    arc("D", 20, 15);
    lib << R"LIB(  } }
  cell(BUF) { area : 0.8;
    pin(A) { direction : input; capacitance : 0.003; }
    pin(Y) { direction : output; function : "A";
)LIB";
    arc("A", 30, 15);
    lib << "  } }\n}\n";
    return lib.str();
  }
  for (bool strong : {false, true}) {
    const char* suffix = strong ? "X4" : "X1";
    const int load_delay = strong ? 15 : 150;
    const double max_cap = strong ? 0.6 : 0.012;
    lib << "  cell(BUF" << suffix << ") { area : " << (strong ? 1.6 : 0.8) << ";\n"
        << "    pin(A) { direction : input; capacitance : 0.003; }\n"
        << "    pin(Y) { direction : output; function : \"A\"; max_capacitance : " << max_cap << ";\n";
    // OpenSTA derives drive resistance from the transition at maximum load.
    arc("A", 30, load_delay, "combinational", strong ? 20 : 45);
    lib << "  } }\n";
    // Both masters have identical functions and a three-state arc, but on opposite outputs.
    const char tri_output = strong ? 'Y' : 'Z';
    lib << "  cell(DUAL_TS_" << tri_output << "_" << suffix << ") { area : "
        << (strong ? 1.6 : 0.8) << ";\n"
        << "    pin(A) { direction : input; capacitance : 0.003; }\n";
    for (char output : {'Y', 'Z'}) {
      lib << "    pin(" << output << ") { direction : output; function : \"A\"; max_capacitance : "
          << max_cap << ";\n";
      arc("A", strong ? 10 : 30, load_delay,
          output == tri_output ? "three_state_enable" : "combinational", strong ? 20 : 45);
      lib << "    }\n";
    }
    lib << "  }\n";
    lib << "  cell(DFF" << suffix << R"LIB() { area : 1.6;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.004; }
    pin(D) { direction : input; capacitance : 0.003;
)LIB" << checks << "    }\n"
        << "    pin(Q) { direction : output; function : \"IQ\"; max_capacitance : " << max_cap << ";\n";
    arc("CK", 45, load_delay, "rising_edge");
    lib << "  } }\n";
    lib << "  cell(CKGT" << suffix << ") { area : " << (strong ? 2.4 : 1.2) << R"LIB(;
    clock_gating_integrated_cell : latch_posedge_precontrol;
    statetable("CK E", "ENL") { table : "L L : - : L, L H : - : H, H - : - : N"; }
    pin(CK) { direction : input; capacitance : 0.004;
)LIB";
    if (annotate_gate_clock) lib << "      clock : true; clock_gate_clock_pin : true;\n";
    lib << R"LIB(    }
    pin(E) { direction : input; clock_gate_enable_pin : true; capacitance : 0.003;
)LIB" << (annotate_gate_clock ? checks : "") << R"LIB(    }
    pin(ECK) { direction : output; clock_gate_out_pin : true; function : "(CK & ENL)";
)LIB" << "      max_capacitance : " << (strong ? 0.6 : 0.15) << ";\n";
    arc("CK", strong ? 15 : 45, load_delay);
    lib << "  } }\n";
  }
  lib << R"LIB(  cell(CKGT_DUAL) { area : 1.6;
    clock_gating_integrated_cell : latch_posedge_precontrol;
    statetable("CK E", "ENL") { table : "L L : - : L, L H : - : H, H - : - : N"; }
    pin(CK) { direction : input; clock : true; clock_gate_clock_pin : true; capacitance : 0.004; }
    pin(E) { direction : input; clock_gate_enable_pin : true; capacitance : 0.003;
)LIB" << checks << "    }\n";
  for (const char* output : {"ECK0", "ECK1"}) {
    lib << "    pin(" << output << R"LIB() { direction : output; clock_gate_out_pin : true;
      function : "(CK & ENL)"; max_capacitance : 0.6;
)LIB";
    arc("CK", 45, 15);
    lib << "    }\n";
  }
  lib << R"LIB(  }
  cell(BUF_EN_X1) { area : 0.8;
    pin(EN) { direction : input; capacitance : 0.003; }
    pin(Y) { direction : output; function : "EN"; max_capacitance : 0.012;
)LIB";
  arc("EN", 30, 150);
  lib << R"LIB(  } }
  cell(ARC_ONLY_X4) { area : 1.6;
    pin(EN) { direction : input; capacitance : 0.003; }
    pin(Y) { direction : output; function : "EN"; max_capacitance : 0.6;
)LIB";
  arc("EN", 10, 15, "three_state_enable", 20);
  lib << R"LIB(  } }
  cell(PDBSDU) { area : 4;
    pin(A) { direction : input; capacitance : 0.060; }
    pin(OE) { direction : input; capacitance : 0.003; }
    pin(PAD) { direction : inout; function : "A"; three_state : "!OE";
      capacitance : 0.004; max_capacitance : 0.012;
)LIB";
  arc("A", 25, 60);
  arc("OE", 25, 60, "three_state_enable");
  lib << "    }\n    pin(C) { direction : output; function : \"PAD\"; max_capacitance : 0.2;\n";
  arc("PAD", 25, 60);
  lib << R"LIB(  } }
  cell(TBUFX1) { area : 1;
    pin(A) { direction : input; capacitance : 0.003; }
    pin(EN) { direction : input; capacitance : 0.003; }
    pin(Y) { direction : output; function : "A"; three_state : "!EN"; max_capacitance : 0.012;
)LIB";
  arc("A", 25, 60);
  arc("EN", 25, 60, "three_state_enable");
  if (cells == CellSet::kStructural) {
    lib << R"LIB(  } }
  cell(INVX4) { area : 1.6;
    pin(A) { direction : input; capacitance : 0.003; }
    pin(Y) { direction : output; function : "!A"; max_capacitance : 0.6;
)LIB";
    arc("A", 10, 15, "combinational", 20, "negative_unate");
    lib << R"LIB(  } }
  cell(BUF_MACRO) { area : 0.8; is_macro_cell : true;
    pin(A) { direction : input; capacitance : 0.003; }
    pin(Y) { direction : output; function : "A"; max_capacitance : 0.012;
)LIB";
    arc("A", 30, 150);
    lib << R"LIB(  } }
  cell(AOI22) { area : 1.2;
    pin(A1) { direction : input; capacitance : 0.003; }
    pin(A2) { direction : input; capacitance : 0.003; }
    pin(B1) { direction : input; capacitance : 0.003; }
    pin(B2) { direction : input; capacitance : 0.003; }
    pin(Y) { direction : output; function : "!((A1 & A2) | (B1 & B2))";
)LIB";
    for (const auto* term : {"A1", "A2", "B1", "B2"}) {
      arc(term, 50, 10, "combinational", 45, "negative_unate");
    }
    auto addAnd = [&](const std::string& name) {
      const bool asymmetric = name.starts_with("AND2B1");
      lib << "  } }\n  cell(" << name << ") { area : 1;\n";
      if (name == "AND2_MACRO") lib << "    is_macro_cell : true;\n";
      lib << R"LIB(    pin(A) { direction : input; capacitance : 0.030; }
    pin(B) { direction : input; capacitance : 0.003; }
    pin(Y) { direction : output; function : ")LIB" << (asymmetric ? "!A" : "A")
          << " & B\"; max_capacitance : 0.2;\n";
      if (name == "TAND2_EN") lib << "      three_state : \"!B\";\n";
      // A weak driver makes unloading three FF inputs profitable even with a BUFX1.
      arc("A", name == "AND2B1_X4" ? 90 : 120, name == "AND2_WEAK" ? 1600 : 10,
          "combinational", 45, asymmetric ? "negative_unate" : "positive_unate");
      arc("B", 10, 10, name == "TAND2_ARC" ? "three_state_enable" : "combinational");
    };
    for (const auto* name : kSwapCells) addAnd(name);
    addAnd("AND2_WEAK");
    addAnd("AND2B1_X4");
    lib << "  } }\n}\n";
    return lib.str();
  }
  if (cells == CellSet::kFusion) {
    // Omit AND2X1 so the only apparent NAND complements are three-state.
    lib << R"LIB(  } }
  cell(NAND2_NORM) { area : 1;
    pin(A) { direction : input; capacitance : 0.003; }
    pin(B) { direction : input; capacitance : 0.003; }
    pin(Y) { direction : output; function : "!(A & B)"; max_capacitance : 0.2;
)LIB";
    arc("A", 100, 30, "combinational", 45, "negative_unate");
    arc("B", 100, 30, "combinational", 45, "negative_unate");
    lib << R"LIB(  } }
  cell(INV_NORM) { area : 0.8;
    pin(A) { direction : input; capacitance : 0.003; }
    pin(Y) { direction : output; function : "!A"; max_capacitance : 0.2;
)LIB";
    arc("A", 180, 30, "combinational", 45, "negative_unate");
    lib << R"LIB(  } }
  cell(TAND2_ARC) { area : 1;
    pin(A) { direction : input; capacitance : 0.003; }
    pin(B) { direction : input; capacitance : 0.003; }
    pin(Y) { direction : output; function : "A & B"; max_capacitance : 0.2;
)LIB";
    arc("A", 4, 10);
    arc("B", 4, 10, "three_state_enable");
    lib << R"LIB(  } }
  cell(TAND2_PERM) { area : 1;
    pin(X) { direction : input; capacitance : 0.003; }
    pin(Z) { direction : input; capacitance : 0.003; }
    pin(Y) { direction : output; function : "X & Z"; max_capacitance : 0.2;
)LIB";
    arc("X", 4, 10);
    arc("Z", 4, 10, "three_state_enable");
    lib << R"LIB(  } }
  cell(TBUF_EN) { area : 1;
    pin(A) { direction : input; capacitance : 0.003; }
    pin(OE) { direction : input; capacitance : 0.003; }
    pin(Y) { direction : output; function : "A"; three_state : "!OE"; max_capacitance : 0.2;
)LIB";
    arc("A", 4, 10);
    lib << "  } }\n}\n";
    return lib.str();
  }
  lib << R"LIB(  } }
  cell(AND2X1) { area : 1;
    pin(A) { direction : input; capacitance : 0.060; }
    pin(B) { direction : input; capacitance : 0.060; }
    pin(Y) { direction : output; function : "A & B"; max_capacitance : 0.2;
)LIB";
  arc("A", 25, 60);
  arc("B", 25, 60);
  lib << R"LIB(  } }
  cell(COREMAC) { area : 1.6; is_macro_cell : true;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.004; }
    pin(D) { direction : input; capacitance : 0.003;
)LIB" << checks << R"LIB(    }
    pin(Q) { direction : output; function : "IQ"; max_capacitance : 0.2;
)LIB";
  arc("CK", 45, 15, "rising_edge");
  lib << R"LIB(  } }
  cell(SRAM1R1W) { area : 6;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "DI"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.005; }
    pin(DI) { direction : input; capacitance : 0.004;
)LIB" << checks << R"LIB(    }
    pin(DO) { direction : output; function : "IQ"; max_capacitance : 0.2;
)LIB";
  arc("CK", 365, 45, "rising_edge");
  lib << "  } }\n}\n";
  return lib.str();
}

constexpr char kDef[] = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN guards ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 120000 10000 ) ;
ROW row0 core 1000 1000 N DO 500 BY 1 STEP 200 0 ;
ROW row1 core 1000 2000 FS DO 500 BY 1 STEP 200 0 ;
ROW row2 core 1000 3000 N DO 500 BY 1 STEP 200 0 ;
COMPONENTS 16 ;
- u_ckgt CKGTX1 + PLACED ( 2000 1000 ) N ;
- ff_weak DFFX1 + PLACED ( 6000 1000 ) N ;
- u_pad PDBSDU + FIXED ( 110000 1000 ) N ;
- u_bus BUFX1 + PLACED ( 90000 1000 ) N ;
- u_tbuf TBUFX1 + PLACED ( 90000 3000 ) N ;
- u_load AND2X1 + PLACED ( 96000 3000 ) N ;
- u_mixed BUFX1 + PLACED ( 10000 1000 ) N ;
- u_pair1 BUFX1 + PLACED ( 12000 1000 ) N ;
- u_pair2 BUFX1 + PLACED ( 14000 1000 ) N ;
- u_mixed_load AND2X1 + PLACED ( 18000 1000 ) N ;
- u_floating AND2X1 + PLACED ( 20000 1000 ) N ;
- u_control BUFX1 + PLACED ( 22000 1000 ) N ;
- u_en BUF_EN_X1 + PLACED ( 10000 3000 ) N ;
- u_en_load AND2X1 + PLACED ( 14000 3000 ) N ;
- u_dual DUAL_TS_Z_X1 + PLACED ( 18000 3000 ) N ;
- u_swapped DUAL_TS_Y_X4 + PLACED ( 22000 3000 ) N ;
END COMPONENTS
PINS 5 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 3000 ) N ;
- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
- en + NET en + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 1000 ) N ;
- dout + NET dout + DIRECTION OUTPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 120000 3000 ) N ;
- mixed + NET mixed + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 120000 2000 ) N ;
END PINS
NETS 15 ;
- clk ( PIN clk ) ( u_ckgt CK ) + USE CLOCK ;
- gated ( u_ckgt ECK ) ( ff_weak CK ) + USE CLOCK ;
- din ( PIN din ) ( ff_weak D ) ( u_bus A ) ( u_mixed A ) ( u_control A )
  ( u_pair1 A ) ( u_pair2 A ) ( u_dual A ) ( u_swapped A ) ;
- en ( PIN en ) ( u_ckgt E ) ( u_pad OE ) ( u_tbuf EN ) ( u_en EN ) ;
- n_ff_to_pad_a ( ff_weak Q ) ( u_pad A ) ;
- n_pad ( u_bus Y ) ( u_pad PAD ) ( u_load A ) ;
- n_sense ( u_pad C ) ( u_tbuf A ) ;
- n_tri ( u_tbuf Y ) ( u_load B ) ;
- dout ( u_load Y ) ( PIN dout ) ;
- mixed ( PIN mixed ) ( u_mixed Y ) ( u_mixed_load A ) ;
- pair ( u_pair1 Y ) ( u_pair2 Y ) ( u_mixed_load B ) ;
- floating ( u_floating A ) ;
- control ( u_control Y ) ( u_floating B ) ;
- en_load ( u_en Y ) ( u_en_load A ) ;
- dual_load ( u_dual Y ) ( u_en_load B ) ;
END NETS
END DESIGN
)DEF";

constexpr char kSdc[] = R"SDC(create_clock -name clk -period 240 [get_ports clk]
set_propagated_clock [get_clocks clk]
set_input_transition 10 [get_ports {clk din en}]
set_input_delay 100 -clock clk [get_ports din]
set_input_delay 245 -clock clk [get_ports en]
)SDC";

ieco::PinId pin(const ieco::DesignView& dv, const std::string& inst, const std::string& term) {
  const auto id = dv.findInstPin(dv.findInst(inst), term);
  check(dv.isPinAlive(id), "Missing pin " + inst + "/" + term);
  return id;
}

void testRepairDesign(analysis::LocalConeEvaluator& eval, const analysis::TechDesignScale& scale) {
  auto& dv = eval.design();
  auto& tv = eval.timing();
  const auto ff = dv.findInst("ff_weak");
  const auto weak = dv.instMaster(ff);
  check(dv.isInstSequential(ff), "Liberty did not identify the weak FF");
  const auto en_driver = dv.findInst("u_en");
  const auto ordinary = dv.findMaster("BUF_EN_X1");
  const auto arc_only = dv.findMaster("ARC_ONLY_X4");
  const auto en_load = dv.findNet("en_load");
  const auto arc_max_cap = tv.masterMaxCap(arc_only, "Y");
  check(dv.instMaster(en_driver) == ordinary && !tv.isMasterThreeState(ordinary) &&
            tv.isMasterThreeState(arc_only) && dv.netDriverPin(en_load) == pin(dv, "u_en", "Y") &&
            std::isfinite(arc_max_cap) && arc_max_cap > tv.netTotalCap(en_load),
        "Expected an ordinary driver and a stronger arc-only three-state master");
  const auto equiv = tv.equivMasters(ordinary);

  const auto dual = dv.findInst("u_dual");
  const auto dual_weak = dv.findMaster("DUAL_TS_Z_X1");
  const auto swapped = dv.findMaster("DUAL_TS_Y_X4");
  const auto dual_load = dv.findNet("dual_load");
  const auto swapped_cap = tv.masterMaxCap(swapped, "Y");
  check(dv.instMaster(dual) == dual_weak && dv.instMaster(dv.findInst("u_swapped")) == swapped &&
            tv.isMasterThreeState(dual_weak) && tv.isMasterThreeState(swapped) &&
            !tv.isPinThreeState(pin(dv, "u_dual", "Y")) &&
            tv.isPinThreeState(pin(dv, "u_dual", "Z")) &&
            tv.isPinThreeState(pin(dv, "u_swapped", "Y")) &&
            !tv.isPinThreeState(pin(dv, "u_swapped", "Z")),
        "Expected opposite arc-only three-state outputs on the dual-output masters");
  check(dv.netDriverPin(dual_load) == pin(dv, "u_dual", "Y") &&
            std::isfinite(swapped_cap) && swapped_cap > tv.netTotalCap(dual_load),
        "Expected the swapped master to have enough drive for the ordinary Y net");
  const auto dual_equiv = tv.equivMasters(dual_weak);

  for (const auto* inst : {"u_pad", "u_tbuf"}) {
    check(tv.isMasterThreeState(dv.instMaster(dv.findInst(inst))),
          std::string(inst) + " must be a three-state master");
  }
  const auto pad_pin = pin(dv, "u_pad", "PAD");
  check(dv.pinDir(pad_pin) == ieco::PinDir::kInout && tv.isPinThreeState(pad_pin),
        "Expected bidirectional u_pad/PAD");
  check(tv.isPinThreeState(pin(dv, "u_tbuf", "Y")), "Expected tri-state u_tbuf/Y");
  for (const auto* term : {"A", "OE", "C"}) {
    check(!tv.isPinThreeState(pin(dv, "u_pad", term)),
          std::string("Unexpected tri-state u_pad/") + term);
  }
  for (const auto* term : {"A", "EN"}) {
    check(!tv.isPinThreeState(pin(dv, "u_tbuf", term)),
          std::string("Unexpected tri-state u_tbuf/") + term);
  }

  const auto data = dv.findNet("n_ff_to_pad_a");
  const auto pad = dv.findNet("n_pad");
  const auto tri = dv.findNet("n_tri");
  const auto pad_pins = dv.netPins(pad);
  const auto tri_pins = dv.netPins(tri);
  const auto bus = dv.findInst("u_bus");
  const auto bus_master = dv.instMaster(bus);
  check(dv.pinNet(pad_pin) == pad && dv.pinNet(pin(dv, "u_tbuf", "Y")) == tri, "Wrong bus nets");
  check(dv.pinNet(pin(dv, "u_pad", "A")) == data && dv.netDriverPin(data) == pin(dv, "ff_weak", "Q"),
        "Expected ff_weak/Q to drive u_pad/A");

  const auto mixed = dv.findNet("mixed");
  const auto mixed_pins = dv.netPins(mixed);
  const auto mixed_drv = dv.findInst("u_mixed");
  const auto mixed_master = dv.instMaster(mixed_drv);
  const auto control = dv.findInst("u_control");
  check(dv.instMaster(control) == mixed_master && mixed_pins.size() == 3 &&
            dv.netDriverPin(mixed) == pin(dv, "u_mixed", "Y") &&
            dv.pinNet(pin(dv, "u_mixed_load", "A")) == mixed &&
            std::any_of(mixed_pins.begin(), mixed_pins.end(), [&](auto p) {
              return dv.pinIsIoPort(p) && dv.pinDir(p) == ieco::PinDir::kInput;
            }), "Expected a top-level input, a cell output and a load on mixed");

  abc_bridge::NetProtectionCache cache(dv.numNetSlots());
  auto checkNet = [&](ieco::NetId net, bool protect, bool single) {
    check(dv.isNetAlive(net), "Missing ABC test net");
    check(abc_bridge::isProtectedOrClockOrTristateNet(dv, tv, net) == protect &&
              cache.isProtected(dv, tv, net) == protect && cache.hasSingleDriver(dv, tv, net) == single,
          "Wrong ABC protection or driver count on " + std::string(dv.netName(net)));
  };
  checkNet(dv.findNet("floating"), false, false);
  checkNet(data, false, true);
  checkNet(en_load, false, true);
  checkNet(dual_load, false, true);
  checkNet(dv.findNet("n_sense"), false, true);
  checkNet(dv.findNet("din"), false, true);
  checkNet(dv.findNet("pair"), true, false);
  checkNet(mixed, true, false);
  checkNet(pad, true, true);
  checkNet(tri, true, true);

  // u_bus supplies an ordinary driver on the PAD bus, so even the inout net
  // has a measurable violation and would be eligible for resizing without the guard.
  auto measure = [&](ieco::NetId net) {
    return eval.measureCone(dv.netPins(net), std::span<const ieco::NetId>(&net, 1));
  };
  for (auto net : {data, pad, tri, mixed, dv.findNet("control"), en_load, dual_load}) {
    check(measure(net).local_cap_vios > 0, "Expected overload on " + std::string(dv.netName(net)));
  }
  opt::RepairDesignOptions opts;
  opts.allow_buffering = true;
  std::vector<ieco::NetId> edited;
  opts.edited_nets_out = &edited;
  const auto result =
      opt::runRepairDesign(eval.session(), eval.parasitics(), scale, eval.abacus(), opts);
  tv.updateIncremental();
  auto wasEdited = [&](ieco::NetId net) {
    return std::find(edited.begin(), edited.end(), net) != edited.end();
  };
  check(!wasEdited(pad) && !wasEdited(tri) && dv.instMaster(bus) == bus_master &&
            dv.netPins(pad) == pad_pins && dv.netPins(tri) == tri_pins,
        "RepairDesign changed the PAD or tri-state bus");
  check(!wasEdited(mixed) && dv.netPins(mixed) == mixed_pins &&
            dv.instMaster(mixed_drv) == mixed_master &&
            std::all_of(mixed_pins.begin(), mixed_pins.end(), [&](auto p) { return dv.pinNet(p) == mixed; }),
        "RepairDesign changed mixed-driver connectivity or resized its driver");
  check(wasEdited(dv.findNet("control")), "Skipped the equivalent single-driver overload");
  check(dv.instMaster(en_driver) == ordinary, "RepairDesign resized BUF_EN_X1 to ARC_ONLY_X4");
  check(std::find(equiv.begin(), equiv.end(), arc_only) == equiv.end(),
        "BUF_EN_X1 must not be equivalent to ARC_ONLY_X4");
  check(wasEdited(en_load), "RepairDesign skipped the overloaded BUF_EN_X1 net");
  check(dv.instMaster(dual) == dual_weak, "RepairDesign resized DUAL_TS_Z_X1 to DUAL_TS_Y_X4");
  check(std::find(dual_equiv.begin(), dual_equiv.end(), swapped) == dual_equiv.end(),
        "DUAL_TS_Z_X1 must not be equivalent to DUAL_TS_Y_X4");
  check(wasEdited(dual_load), "RepairDesign skipped the overloaded ordinary DUAL_TS_Z_X1/Y net");
  check(wasEdited(data), "RepairDesign skipped ff_weak/Q to u_pad/A");

  // Follow any inserted repeaters back to Q and check every segment, including
  // the one carrying the large pad input capacitance.
  auto net = dv.pinNet(pin(dv, "u_pad", "A"));
  for (uint32_t depth = 0;; ++depth) {
    check(depth <= result.inserted_buffers && dv.isNetAlive(net), "Broken FF-to-pad path");
    const auto drv = dv.netDriverPin(net);
    const auto after = measure(net);
    check(dv.isPinAlive(drv) && tv.netTotalCap(net) > 0 && std::isfinite(tv.pinMaxCapLimit(drv)) &&
              after.local_cap_vios == 0 && after.local_slew_vios == 0,
          "Residual DRV on " + std::string(dv.netName(net)));
    if (drv == pin(dv, "ff_weak", "Q")) {
      check(dv.instMaster(ff) != weak || depth > 0, "No FF upsize or repeater on the pad path");
      break;
    }
    const auto repeater = dv.pinInst(drv);
    check(tv.isMasterBuffer(dv.instMaster(repeater)), "Unexpected pad driver");
    net = dv.pinNet(dv.findInstPin(repeater, "A"));
  }
}

void testSetup(analysis::LocalConeEvaluator& eval, const analysis::TechDesignScale& scale) {
  auto& dv = eval.design();
  auto& tv = eval.timing();
  const auto gate = dv.findInst("u_ckgt");
  const auto master = dv.instMaster(gate);
  check(tv.isMasterClockGating(master) && !dv.isInstSequential(gate), "Incorrect CKGT role");
  const float slack = tv.pinWorstSlack(pin(dv, "u_ckgt", "E"), ieco::CornerMode::kLate);
  check(std::isfinite(slack) && slack < 0, "Expected a setup violation at u_ckgt/E");
  const auto equivs = tv.equivMasters(master);
  check(std::find(equivs.begin(), equivs.end(), dv.findMaster("CKGTX4")) != equivs.end(),
        "Missing faster equivalent clock gate");
  const auto location = dv.instLocation(gate);
  const auto pins = dv.instPins(gate);
  const auto gated = dv.findNet("gated");
  const auto gated_pins = dv.netPins(gated);
  std::vector<ieco::NetId> nets;
  for (auto p : pins) nets.push_back(dv.pinNet(p));
  auto checkGate = [&] {
    check(dv.netPins(gated) == gated_pins, "Setup repair changed the gated clock fanout");
    check(dv.instMaster(gate) == master && dv.instLocation(gate) == location &&
              dv.instPins(gate) == pins,
          "Setup repair resized or moved u_ckgt");
    for (size_t i = 0; i < pins.size(); ++i) {
      check(dv.pinNet(pins[i]) == nets[i], "Setup repair rewired u_ckgt");
    }
  };
  opt::CellCandidates candidates;
  candidates.build(dv, tv);
  check(!opt::trySwapEquivalentPins(gate, eval, {}, &candidates).committed, "Swapped u_ckgt pins");
  checkGate();
  check(!opt::tryRebufferNetVg(gated, eval, scale, candidates).committed,
        "Buffered u_ckgt/ECK");
  checkGate();
  check(!opt::tryUpsizeInst(gate, eval, candidates).committed, "Upsized u_ckgt");
  checkGate();
  opt::RepairSetupOptions opts;
  opts.max_passes = 1;
  opts.use_gr_routes = false;
  opt::runRepairSetup(eval, scale, candidates, nullptr, opts);
  checkGate();
}

void testSpatialHfn(analysis::LocalConeEvaluator& eval) {
  auto& dv = eval.design();
  const auto data = dv.pinNet(pin(dv, "u_pad", "A"));
  const auto pad = dv.pinNet(pin(dv, "u_pad", "PAD"));
  const auto tri = dv.pinNet(pin(dv, "u_tbuf", "Y"));
  const auto before = dv.netPins(data);
  const auto pad_pins = dv.netPins(pad);
  const auto tri_pins = dv.netPins(tri);
  opt::SpatialHfnOptions opts;
  opts.hfn_fanout_threshold = 12;
  opts.leaf_max_fanout = 8;
  opts.trunk_max_fanout = 6;
  check(std::min({before.size(), pad_pins.size(), tri_pins.size()}) > opts.hfn_fanout_threshold + 1,
        "Missing high-fanout loads");
  const auto result = opt::runSpatialHfnSynthesis(eval.session(), eval.parasitics(), opts);
  check(result.buffers_inserted > 0 && dv.netPins(data) != before,
        "Spatial HFN failed to buffer the ordinary PDBSDU/A net");
  check(dv.netPins(pad) == pad_pins && dv.netPins(tri) == tri_pins,
        "Spatial HFN rewired PDBSDU/PAD or TBUFX1/Y");
}

// Deliberately overfill one row so recovery bypasses Pass 1. Drive CK with
// a data input so clock-net checks alone cannot protect the Liberty ICG.
constexpr char kRecoveryDef[] = R"DEF(VERSION 5.8 ;
DESIGN recovery ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 3600 1000 ) ;
ROW row0 core 0 0 N DO 18 BY 1 STEP 200 0 ;
COMPONENTS 2 ;
- u_ckgt CKGTX4 + PLACED ( 0 0 ) N ;
- u_large BUFX4 + PLACED ( 2000 0 ) N ;
END COMPONENTS
PINS 4 ;
- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 0 ) N ;
- en + NET en + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 800 ) N ;
- gated + NET gated + DIRECTION OUTPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 3500 0 ) N ;
- dout + NET dout + DIRECTION OUTPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 3500 800 ) N ;
END PINS
NETS 4 ;
- din ( PIN din ) ( u_ckgt CK ) ( u_large A ) ;
- en ( PIN en ) ( u_ckgt E ) ;
- gated ( u_ckgt ECK ) ( PIN gated ) ;
- dout ( u_large Y ) ( PIN dout ) ;
END NETS
END DESIGN
)DEF";

constexpr char kRecoverySdc[] = R"SDC(create_clock -name reference -period 2000
set_input_delay 100 -clock reference [get_ports {din en}]
set_output_delay 100 -clock reference [get_ports {gated dout}]
)SDC";

void testRecovery(ieco::EcoSession& session) {
  auto& dv = session.design();
  auto& tv = session.timing();
  const auto gate = dv.findInst("u_ckgt");
  const auto control = dv.findInst("u_large");
  const auto big = dv.findMaster("CKGTX4");
  const auto small = dv.findMaster("CKGTX1");
  const auto equiv = tv.equivMasters(big);
  check(dv.instMaster(gate) == big && tv.isMasterClockGating(big) &&
            !dv.isInstSequential(gate) && !dv.isInstProtected(gate) && !dv.isInstFixed(gate) &&
            dv.masterSize(small).area() < dv.masterSize(big).area() &&
            std::find(equiv.begin(), equiv.end(), small) != equiv.end(),
        "Expected an unprotected CKGTX4 with a smaller equivalent");
  for (auto p : dv.instPins(gate)) {
    check(!tv.isClockPin(p) && !tv.isClockNet(dv.pinNet(p)) && !dv.isClockNet(dv.pinNet(p)),
          "Clock annotations would mask Liberty ICG protection");
  }
  const auto slack = tv.pinWorstSlack(pin(dv, "u_ckgt", "ECK"), ieco::CornerMode::kLate);
  check(std::isfinite(slack) && slack > 0, "Expected a non-critical gate");
  check(opt::detail::isProtectedClockComb(dv, tv, gate) &&
            !opt::detail::isProtectedClockComb(dv, tv, control),
        "Setup protection missed the non-clock-network ICG or blocked the control");
  check(dv.instMaster(control) == dv.findMaster("BUFX4"), "Missing oversized control");
  for (bool allow_seq : {false, true}) {
    check(!flows::detail::isEligibleForPreplaceAreaDownsize(dv, tv, gate, true, allow_seq),
          "Pass 2 admitted an unannotated Liberty ICG");
    check(flows::detail::isEligibleForPreplaceAreaDownsize(dv, tv, control, true, allow_seq),
          "Pass 2 rejected the ordinary combinational control");
  }
  const auto result = flows::recoverPreplaceOverUtilization(session, 0.96, 0.50);
  check(result.triggered && result.util_before > 0.99 && result.ar_edits == 0 &&
            result.forced_downsizes == 1 && result.util_after < result.util_before &&
            dv.instMaster(control) == dv.findMaster("BUFX1") && dv.instMaster(gate) == big,
        "Pass 2 must downsize the ordinary core cell alone");
}

// The long FF-to-FF data path sets WNS. The other clock tree has a failing
// SRAM launch path and three late captures that would also benefit from skew.
std::string skewDef() {
  constexpr int stages = 14;
  std::ostringstream def;
  def << R"DEF(VERSION 5.8 ;
DESIGN skew ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 120000 10000 ) ;
ROW row0 core 1000 1000 N DO 500 BY 1 STEP 200 0 ;
ROW row1 core 1000 2000 FS DO 500 BY 1 STEP 200 0 ;
ROW row2 core 1000 3000 N DO 500 BY 1 STEP 200 0 ;
COMPONENTS )DEF" << 17 + stages << R"DEF( ;
- u_root BUFX4 + PLACED ( 4000 3000 ) N ;
- b_sram BUFX1 + PLACED ( 8000 3000 ) N ;
- b_macro BUFX1 + PLACED ( 20000 3000 ) N ;
- b_fixed BUFX1 + PLACED ( 30000 3000 ) N ;
- b_dt BUFX1 + PLACED ( 40000 3000 ) N ;
- u_sram SRAM1R1W + PLACED ( 12000 3000 ) N ;
- u_core_macro COREMAC + PLACED ( 24000 3000 ) N ;
- ff_fixed DFFX4 + FIXED ( 34000 3000 ) N ;
- ff_dt DFFX4 + PLACED ( 44000 3000 ) N ;
- u_fast BUFX4 + PLACED ( 4000 1000 ) N ;
- b_shared BUFX1 + PLACED ( 10000 1000 ) N ;
- u_clk_mux AND2X1 + PLACED ( 12000 1000 ) N ;
- u_mux_macro COREMAC + PLACED ( 16000 1000 ) N ;
- ff_capture DFFX4 + PLACED ( 8000 1000 ) N ;
- ff_launch DFFX4 + PLACED ( 14000 1000 ) N ;
- ff_cap DFFX4 + PLACED ( 50000 1000 ) N ;
- ff_end DFFX4 + PLACED ( 58000 1000 ) N ;
)DEF";
  for (int i = 0; i < stages; ++i) {
    def << "- d" << i << " BUFX4 + PLACED ( " << 18000 + i * 2000 << " 1000 ) N ;\n";
  }
  def << R"DEF(END COMPONENTS
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 3000 ) N ;
- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 1000 ) N ;
- late + NET late + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
END PINS
NETS )DEF" << 14 + stages << R"DEF( ;
- clk ( PIN clk ) ( u_root A ) ( u_fast A ) ( b_shared A ) + USE CLOCK ;
- trunk ( u_root Y ) ( b_sram A ) ( b_macro A ) ( b_fixed A ) ( b_dt A ) + USE CLOCK ;
- sram_clk ( b_sram Y ) ( u_sram CK ) + USE CLOCK ;
- macro_clk ( b_macro Y ) ( u_core_macro CK ) + USE CLOCK ;
- fixed_clk ( b_fixed Y ) ( ff_fixed CK ) + USE CLOCK ;
- dt_clk ( b_dt Y ) ( ff_dt CK ) + USE CLOCK ;
- fast ( u_fast Y ) ( ff_cap CK ) ( ff_end CK ) ( ff_capture CK ) + USE CLOCK ;
- shared_clk ( b_shared Y ) ( ff_launch CK ) ( u_clk_mux A ) + USE CLOCK ;
- mux_clk ( u_clk_mux Y ) ( u_mux_macro CK ) + USE CLOCK ;
- din ( PIN din ) ( ff_launch D ) ( u_sram DI ) ( u_clk_mux B ) ( u_mux_macro D ) ;
- late ( PIN late ) ( u_core_macro D ) ( ff_fixed D ) ( ff_dt D ) ;
- sram_data ( u_sram DO ) ( ff_capture D ) ;
- outgoing ( ff_cap Q ) ( ff_end D ) ;
- start ( ff_launch Q ) ( d0 A ) ;
)DEF";
  for (int i = 0; i < stages; ++i) {
    def << "- stage" << i << " ( d" << i << " Y ) ( ";
    if (i + 1 == stages) {
      def << "ff_cap D";
    } else {
      def << "d" << i + 1 << " A";
    }
    def << " ) ;\n";
  }
  def << "END NETS\nEND DESIGN\n";
  return def.str();
}

constexpr char kSkewSdc[] = R"SDC(create_clock -name clk -period 360 [get_ports clk]
set_input_transition 10 [get_ports {clk din late}]
set_input_delay 120 -clock clk [get_ports din]
set_input_delay 430 -clock clk [get_ports late]
)SDC";

void testUsefulSkew(ieco::EcoSession& session) {
  auto& dv = session.design();
  auto& tv = session.timing();
  dv.setDontTouchInst(dv.findInst("ff_dt"), true);
  const auto sram = dv.findInst("u_sram");
  const auto macro = dv.findInst("u_core_macro");
  check(dv.isMasterBlock(dv.instMaster(sram)) && !dv.isInstFixed(sram), "Expected placed BLOCK");
  check(dv.isMasterCore(dv.instMaster(macro)) && tv.isMasterMacro(dv.instMaster(macro)) &&
            !dv.isInstFixed(macro) && !dv.isInstProtected(macro), "Expected Liberty-only core macro");
  check(dv.isInstFixed(dv.findInst("ff_fixed")) && dv.isInstDontTouch(dv.findInst("ff_dt")),
        "Missing fixed or dont_touch FF");
  const auto protected_ffs = {"u_sram", "u_core_macro", "u_mux_macro", "ff_fixed", "ff_dt"};
  for (auto name : protected_ffs) {
    check(dv.isInstSequential(dv.findInst(name)), std::string("Not sequential: ") + name);
  }

  // AND2X1 models an unrecognized combinational clock branch. The weak
  // launch driver must otherwise qualify for acceleration to BUFX4.
  const auto shared = dv.findInst("b_shared");
  const auto shared_clk = dv.findNet("shared_clk");
  const auto mux_clk = dv.findNet("mux_clk");
  const auto mux = dv.findInst("u_clk_mux");
  const auto mux_master = dv.instMaster(mux);
  check(dv.instMaster(shared) == dv.findMaster("BUFX1") &&
            dv.netDriverPin(shared_clk) == pin(dv, "b_shared", "Y") &&
            dv.pinNet(pin(dv, "ff_launch", "CK")) == shared_clk &&
            dv.pinNet(pin(dv, "u_clk_mux", "A")) == shared_clk,
        "Expected b_shared to drive both the launch FF and combinational clock logic");
  check(!dv.isInstSequential(mux) && !tv.isMasterClockGating(mux_master) &&
            !tv.isMasterBuffer(mux_master) && !tv.isMasterInverter(mux_master) &&
            dv.netDriverPin(mux_clk) == pin(dv, "u_clk_mux", "Y") &&
            dv.pinNet(pin(dv, "u_mux_macro", "CK")) == mux_clk &&
            tv.isMasterMacro(dv.instMaster(dv.findInst("u_mux_macro"))),
        "Expected a protected macro behind unrecognized combinational clock logic");
  const auto weak_r = tv.masterDriveResistance(dv.instMaster(shared), ieco::CornerMode::kLate);
  const auto strong_r = tv.masterDriveResistance(dv.findMaster("BUFX4"), ieco::CornerMode::kLate);
  check(strong_r > 0 && strong_r <= 0.8f * weak_r, "Missing stronger launch clock buffer");

  // Snapshot each protected branch through its shared root. This catches
  // both clock-pin reparenting and in-place driver resizing.
  struct Branch {
    ieco::NetId net;
    std::vector<ieco::PinId> pins;
    ieco::InstId driver;
    ieco::MasterId master;
  };
  std::vector<Branch> branches;
  for (auto name : {"sram_clk", "macro_clk", "fixed_clk", "dt_clk", "trunk", "shared_clk"}) {
    const auto net = dv.findNet(name);
    const auto driver = dv.pinInst(dv.netDriverPin(net));
    check(dv.isInstAlive(driver) && tv.isMasterBuffer(dv.instMaster(driver)),
          std::string("Missing upstream clock buffer on ") + name);
    branches.push_back({net, dv.netPins(net), driver, dv.instMaster(driver)});
  }
  branches.push_back({mux_clk, dv.netPins(mux_clk), mux, mux_master});
  const auto root_net = dv.findNet("clk");
  const auto root_pins = dv.netPins(root_net);
  auto checkBranches = [&] {
    check(dv.netPins(root_net) == root_pins, "Skew rewired the shared clock root");
    for (const auto& b : branches) {
      check(dv.netPins(b.net) == b.pins && dv.pinInst(dv.netDriverPin(b.net)) == b.driver &&
                dv.instMaster(b.driver) == b.master,
            "Skew altered protected branch " + std::string(dv.netName(b.net)));
      for (auto p : b.pins) check(dv.pinNet(p) == b.net, "Protected clock pin reconnected");
    }
  };

  tv.setPropagatedClock(false);
  analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();
  const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
  const auto capture = pin(dv, "ff_cap", "CK");
  auto hasViolation = [&](const char* from, const char* to) {
    const auto paths = tv.findPathEnds(ieco::CornerMode::kLate, 32);
    const auto source = dv.findInst(from);
    const auto endpoint = pin(dv, to, "D");
    return std::any_of(paths.begin(), paths.end(), [&](const auto& path) {
      return path.endpoint_pin == endpoint && std::isfinite(path.slack_s) && path.slack_s < 0 &&
             path.path_pins.size() >= 2 && dv.pinInst(path.path_pins.front()) == source;
    });
  };
  const auto outgoing = tv.pinWorstSlack(pin(dv, "ff_cap", "Q"), ieco::CornerMode::kLate);
  check(hasViolation("ff_launch", "ff_cap") && std::isfinite(outgoing) && outgoing > 0,
        "Expected a failing movable path with outgoing headroom");
  for (auto name : {"u_core_macro", "ff_fixed", "ff_dt"}) {
    const auto slack = tv.pinWorstSlack(pin(dv, name, "D"), ieco::CornerMode::kLate);
    check(std::isfinite(slack) && slack < 0,
          std::string("Expected late protected capture at ") + name);
  }

  const auto plan = clock::planPreCtsUsefulSkew(session);
  check(plan.active && plan.nonzero_ffs > 0 && plan.setup_wns_projected_s > plan.setup_wns_before_s &&
            (plan.pin_offsets_ns.contains("ff_cap/CK") || plan.pin_offsets_ns.contains("ff_launch/CK")),
        "Pre-CTS skew did not improve the movable path");
  for (auto name : protected_ffs) {
    check(!plan.pin_offsets_ns.contains(std::string(name) + "/CK"),
          std::string("Pre-CTS skew targeted ") + name);
  }
  checkBranches();

  clock::UsefulSkewOptions opts;
  opts.physical_buffers = false;
  opts.max_rounds = 2;
  const auto offsets = clock::runDualCornerUsefulSkew(session, scale, opts);
  check(offsets.applied_clock_offsets_s.contains(capture) &&
            offsets.applied_clock_offsets_s.at(capture) > 0 &&
            offsets.setup_wns_after_s > offsets.setup_wns_before_s, "No useful ff_cap clock offset");
  for (auto name : protected_ffs) {
    check(!offsets.applied_clock_offsets_s.contains(pin(dv, name, "CK")),
          std::string("Dual-corner skew targeted ") + name);
  }
  checkBranches();

  tv.clearClockLatencyOffsets();
  tv.setPropagatedClock(true);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();
  check(hasViolation("u_sram", "ff_capture"), "Missing setup-violating SRAM-to-FF path");
  check(hasViolation("ff_launch", "ff_cap"), "Missing propagated-clock setup violation");
  legalizer::IncrementalAbacus abacus;
  check(tv.isPropagatedClock() && abacus.init(dv) && abacus.active(),
        "Missing physical skew prerequisites");
  opts.physical_buffers = true;
  opts.abacus = &abacus;
  opts.parasitics = &parasitics;
  const auto original_clock = dv.pinNet(capture);
  const auto physical = clock::runDualCornerUsefulSkew(session, scale, opts);
  check(physical.buffers_inserted > 0 && physical.ffs_pushed > 0 && dv.pinNet(capture) != original_clock &&
            physical.setup_wns_after_s > physical.setup_wns_before_s, "No physical ff_cap skew edit");
  checkBranches();
}

// Four clock buffers make capture late enough to violate hold. The return path
// to ff_end sets the setup floor, leaving room to delay the shared gate input.
std::string holdSkewDef(bool fixed_sibling) {
  std::ostringstream def;
  def << R"DEF(VERSION 5.8 ;
DESIGN hold_skew ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 120000 10000 ) ;
ROW row0 core 1000 1000 N DO 500 BY 1 STEP 200 0 ;
ROW row1 core 1000 2000 FS DO 500 BY 1 STEP 200 0 ;
COMPONENTS 9 ;
- u_icg_dual CKGT_DUAL + PLACED ( 10000 1000 ) N ;
- ff_launch DFFX4 + PLACED ( 16000 1000 ) N ;
- ff_sibling DFFX4 + )DEF" << (fixed_sibling ? "FIXED" : "PLACED") << R"DEF( ( 16000 2000 ) N ;
- b0 BUFX4 + PLACED ( 20000 2000 ) N ;
- b1 BUFX4 + PLACED ( 24000 2000 ) N ;
- b2 BUFX4 + PLACED ( 28000 2000 ) N ;
- b3 BUFX4 + PLACED ( 32000 2000 ) N ;
- ff_capture DFFX4 + PLACED ( 36000 1000 ) N ;
- ff_end DFFX4 + PLACED ( 42000 1000 ) N ;
END COMPONENTS
PINS 2 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 1000 ) N ;
- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
END PINS
NETS 10 ;
- clk ( PIN clk ) ( u_icg_dual CK ) ( b0 A ) ( ff_end CK ) + USE CLOCK ;
- din ( PIN din ) ( u_icg_dual E ) ( ff_launch D ) ( ff_sibling D ) ;
- launch_clk ( u_icg_dual ECK0 ) ( ff_launch CK ) + USE CLOCK ;
- sibling_clk ( u_icg_dual ECK1 ) ( ff_sibling CK ) + USE CLOCK ;
- c0 ( b0 Y ) ( b1 A ) + USE CLOCK ;
- c1 ( b1 Y ) ( b2 A ) + USE CLOCK ;
- c2 ( b2 Y ) ( b3 A ) + USE CLOCK ;
- capture_clk ( b3 Y ) ( ff_capture CK ) + USE CLOCK ;
- data ( ff_launch Q ) ( ff_capture D ) ;
- outgoing ( ff_capture Q ) ( ff_end D ) ;
END NETS
END DESIGN
)DEF";
  return def.str();
}

constexpr char kHoldSkewSdc[] = R"SDC(create_clock -name clk -period 1000 [get_ports clk]
set_propagated_clock [get_clocks clk]
set_input_transition 10 [get_ports {clk din}]
set_input_delay 250 -clock clk [get_ports din]
)SDC";

void testHoldSkew(ieco::EcoSession& session, bool fixed_sibling) {
  auto& dv = session.design();
  auto& tv = session.timing();
  const auto gate = dv.findInst("u_icg_dual");
  const auto gate_ck = pin(dv, "u_icg_dual", "CK");
  const auto root = dv.findNet("clk");
  const auto launch = dv.findNet("launch_clk");
  const auto sibling = dv.findNet("sibling_clk");
  const auto sibling_ck = pin(dv, "ff_sibling", "CK");
  check(tv.isMasterClockGating(dv.instMaster(gate)) && dv.pinNet(gate_ck) == root &&
            dv.netDriverPin(launch) == pin(dv, "u_icg_dual", "ECK0") &&
            dv.pinNet(pin(dv, "ff_launch", "CK")) == launch &&
            dv.netDriverPin(sibling) == pin(dv, "u_icg_dual", "ECK1") &&
            dv.pinNet(sibling_ck) == sibling &&
            dv.isInstFixed(dv.pinInst(sibling_ck)) == fixed_sibling,
        "Expected a dual-output ICG driving separate launch and sibling FFs");
  const auto root_pins = dv.netPins(root);
  const auto launch_pins = dv.netPins(launch);
  const auto sibling_pins = dv.netPins(sibling);

  analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();
  const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
  legalizer::IncrementalAbacus abacus;
  check(tv.isPropagatedClock() && abacus.init(dv) && abacus.active(),
        "Missing physical hold-skew prerequisites");
  clock::UsefulSkewOptions opts;
  opts.enable_hold_fixing_skew = true;
  opts.abacus = &abacus;
  opts.parasitics = &parasitics;
  const auto paths = tv.findPathEnds(ieco::CornerMode::kEarly, 32);
  const auto launch_q = pin(dv, "ff_launch", "Q");
  const auto capture_d = pin(dv, "ff_capture", "D");
  check(std::any_of(paths.begin(), paths.end(), [&](const auto& path) {
          return path.endpoint_pin == capture_d && std::isfinite(path.slack_s) &&
                 path.slack_s < opts.hold_fixing_trigger_s && path.path_pins.size() >= 2 &&
                 dv.pinInst(path.path_pins.front()) == dv.pinInst(launch_q);
        }), "Expected a hold violation from ff_launch to ff_capture");
  const auto setup = tv.pinWorstSlack(launch_q, ieco::CornerMode::kLate);
  check(tv.globalMetrics().setup_wns >= 0 && std::isfinite(setup) && setup > 0,
        "Expected setup headroom on the ECK0 launch path");

  const auto result = clock::runDualCornerUsefulSkew(session, scale, opts);
  if (fixed_sibling) {
    check(result.buffers_inserted == 0 && !result.applied_clock_offsets_s.contains(gate_ck) &&
              dv.pinNet(gate_ck) == root && dv.netPins(root) == root_pins,
          "Hold skew pushed u_icg_dual/CK despite a fixed FF on ECK1");
  } else {
    check(result.buffers_inserted > 0 && dv.pinNet(gate_ck) != root &&
              result.hold_wns_after_s > result.hold_wns_before_s,
          "Hold skew failed to push u_icg_dual/CK with two movable FFs");
  }
  check(dv.netPins(launch) == launch_pins && dv.netPins(sibling) == sibling_pins &&
            dv.pinNet(sibling_ck) == sibling && dv.pinNet(pin(dv, "u_icg_dual", "ECK1")) == sibling,
        "Hold skew rewired a dual ICG output branch");
}

void readDesign(const fs::path& root, const std::string& def, const std::string& sdc) {
  writeText(root / "design.def", def);
  writeText(root / "design.sdc", sdc);
  check(ecc_placeopt_native::initConfig({{}, root / "out", root / "feat"}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(root / "tech.lef"), "initTechLef failed");
  check(ecc_placeopt_native::initLef({root / "cells.lef"}), "initLef failed");
  check(ecc_placeopt_native::readDef(root / "design.def"), "readDef failed");
}

void loadDesign(const fs::path& root, ieco::EcoSession& session, const std::string& def,
                const std::string& sdc, bool high_fanout = false) {
  readDesign(root, def, sdc);
  auto& dv = session.design();
  auto& tv = session.timing();
  check(dv.attachFromCurrentIdm(), "DesignView attach failed");
  const auto ff = dv.findInst("ff_weak");
  if (dv.isInstAlive(ff)) check(!dv.isInstSequential(ff), "USE SIGNAL CK should not imply an FF");
  if (high_fanout) {
    int y = 1000;
    for (const auto* name : {"n_ff_to_pad_a", "n_pad", "n_tri"}) {
      for (int i = 0; i < 24; ++i) {
        const auto id = dv.createInst(std::string(name) + "_load_" + std::to_string(i),
                                      dv.findMaster("BUFX1"), {26000 + 2400 * i, y});
        check(dv.connectPin(dv.findInstPin(id, "A"), dv.findNet(name)), "Cannot add HFN sink");
      }
      y += 1000;
    }
  }
  ieco::OpenStaAttachConfig config;
  config.max_lib_paths = {(root / "cells.lib").string()};
  config.min_lib_paths = config.max_lib_paths;
  config.sdc_path = (root / "design.sdc").string();
  config.propagate_all_clocks = true;
  config.thread_count = 1;
  check(tv.attachFromOpenSta(config), "OpenSTA attach failed");
  tv.updateIncremental();
}

void testThreeStateHoldRepair(const fs::path& root) {
  // Parallel branches make both tri_bus and ordinary candidates for a shared
  // upstream cut. The direct nets isolate three-state and driver-count checks.
  ieco::EcoSession session;
  loadDesign(root, session, R"DEF(VERSION 5.8 ;
DESIGN hold_bus ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 60000 6000 ) ;
ROW row0 core 1000 1000 N DO 280 BY 1 STEP 200 0 ;
ROW row1 core 1000 2000 FS DO 280 BY 1 STEP 200 0 ;
ROW row2 core 1000 3000 N DO 280 BY 1 STEP 200 0 ;
COMPONENTS 16 ;
- tri0 TBUFX1 + PLACED ( 3000 1000 ) N ;
- tri1 TBUFX1 + PLACED ( 5000 1000 ) N ;
- branch0 BUFX4 + PLACED ( 9000 1000 ) N ;
- branch1 BUFX4 + PLACED ( 12000 1000 ) N ;
- ff0 DFFX4 + PLACED ( 18000 1000 ) N ;
- ff1 DFFX4 + PLACED ( 22000 1000 ) N ;
- direct TBUFX1 + PLACED ( 26000 1000 ) N ;
- ff_direct DFFX4 + PLACED ( 31000 1000 ) N ;
- pair0 BUFX4 + PLACED ( 36000 1000 ) N ;
- pair1 BUFX4 + PLACED ( 39000 1000 ) N ;
- ff_pair DFFX4 + PLACED ( 44000 1000 ) N ;
- source BUFX4 + PLACED ( 3000 3000 ) N ;
- safe0 BUFX4 + PLACED ( 9000 3000 ) N ;
- safe1 BUFX4 + PLACED ( 12000 3000 ) N ;
- ff_safe0 DFFX4 + PLACED ( 18000 3000 ) N ;
- ff_safe1 DFFX4 + PLACED ( 22000 3000 ) N ;
END COMPONENTS
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + FIXED ( 0 1000 ) N ;
- din + NET din + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 2000 ) N ;
- en + NET en + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 3000 ) N ;
END PINS
NETS 11 ;
- clk ( PIN clk ) ( ff0 CK ) ( ff1 CK ) ( ff_direct CK ) ( ff_pair CK )
  ( ff_safe0 CK ) ( ff_safe1 CK ) + USE CLOCK ;
- din ( PIN din ) ( tri0 A ) ( tri1 A ) ( direct A ) ( pair0 A ) ( pair1 A ) ( source A ) ;
- en ( PIN en ) ( tri0 EN ) ( tri1 EN ) ( direct EN ) ;
- tri_bus ( tri0 Y ) ( tri1 Y ) ( branch0 A ) ( branch1 A ) ;
- tri_d0 ( branch0 Y ) ( ff0 D ) ;
- tri_d1 ( branch1 Y ) ( ff1 D ) ;
- tri_direct ( direct Y ) ( ff_direct D ) ;
- pair ( pair0 Y ) ( pair1 Y ) ( ff_pair D ) ;
- ordinary ( source Y ) ( safe0 A ) ( safe1 A ) ;
- safe_d0 ( safe0 Y ) ( ff_safe0 D ) ;
- safe_d1 ( safe1 Y ) ( ff_safe1 D ) ;
END NETS
END DESIGN
)DEF", R"SDC(create_clock -name clk -period 1000 [get_ports clk]
set_input_transition 10 [get_ports {clk din en}]
set_input_delay -min -75 -clock clk [get_ports din]
set_input_delay -max 150 -clock clk [get_ports din]
)SDC");
  auto& dv = session.design();
  auto& tv = session.timing();
  analysis::ParasiticEstimator parasitics(dv, tv);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();
  constexpr auto early = ieco::CornerMode::kEarly;
  for (const auto* ff : {"ff0", "ff1", "ff_direct", "ff_pair", "ff_safe0", "ff_safe1"}) {
    const auto d = pin(dv, ff, "D");
    const float hold = tv.endpointWorstSlack(d, early);
    const float setup = tv.endpointWorstSlack(d, ieco::CornerMode::kLate);
    check(std::isfinite(hold) && hold < 0 && std::isfinite(setup) && setup > 0,
          std::string(ff) + " must fail hold with setup headroom");
  }
  for (const auto* branch : {"branch0", "branch1", "safe0", "safe1"}) {
    check(tv.pinWorstSlack(pin(dv, branch, "A"), early) < 0,
          std::string(branch) + " must expose a violating upstream edge");
  }
  const auto bus = dv.findNet("tri_bus");
  const auto direct = dv.findNet("tri_direct");
  const auto pair = dv.findNet("pair");
  const auto ordinary = dv.findNet("ordinary");
  const auto bus_pins = dv.netPins(bus);
  const auto direct_pins = dv.netPins(direct);
  const auto pair_pins = dv.netPins(pair);
  const auto y0 = pin(dv, "tri0", "Y");
  const auto y1 = pin(dv, "tri1", "Y");
  check(bus_pins.size() == 4 && dv.pinNet(y0) == bus && dv.pinNet(y1) == bus &&
            tv.isPinThreeState(y0) && tv.isPinThreeState(y1) && direct_pins.size() == 2 &&
            tv.isPinThreeState(pin(dv, "direct", "Y")) && pair_pins.size() == 3,
        "Missing three-state or multi-driver hold fixture");

  legalizer::IncrementalAbacus abacus;
  check(abacus.init(dv), "Hold bus Abacus init failed");
  opt::RepairHoldOptions opts;
  opts.zero_area_first = false;
  opts.enable_shared_upstream_cut = true;
  const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
  const auto result = opt::runRepairHold(session, parasitics, scale, &abacus, opts);
  tv.updateIncremental();
  check(dv.pinNet(y0) == bus && dv.pinNet(y1) == bus && dv.netPins(bus) == bus_pins,
        "Shared hold cut split tri_bus or moved a three-state driver");
  check(dv.netPins(direct) == direct_pins, "Hold repair buffered the direct three-state net");
  check(dv.netPins(pair) == pair_pins, "Hold repair buffered a net with two ordinary drivers");
  const auto buffered = dv.pinNet(pin(dv, "safe0", "A"));
  check(result.shared_insertions > 0 && dv.isNetAlive(buffered) && buffered != ordinary &&
            buffered == dv.pinNet(pin(dv, "safe1", "A")),
        "Expected a shared hold buffer on the ordinary single-driver net");
  for (const auto* ff : {"ff_safe0", "ff_safe1"}) {
    const float slack = tv.endpointWorstSlack(pin(dv, ff, "D"), early);
    check(std::isfinite(slack) && slack >= 0, std::string(ff) + " still fails hold");
  }
}

void testThreeStateCloning(const fs::path& root) {
  // Each AND input adds 60 fF. Both nets exceed their drivers' max loads,
  // and each branch ends at a timed capture FF.
  constexpr char def[] = R"DEF(VERSION 5.8 ;
DESIGN clone_guards ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 40000 4000 ) ;
ROW row0 core 1000 1000 N DO 180 BY 1 STEP 200 0 ;
ROW row1 core 1000 2000 FS DO 180 BY 1 STEP 200 0 ;
COMPONENTS 12 ;
- u_tbuf1 TBUFX1 + PLACED ( 2000 1000 ) N ;
- u_tbuf2 TBUFX1 + PLACED ( 4000 1000 ) N ;
- u_norm AND2X1 + PLACED ( 2000 2000 ) FS ;
- u_pad PDBSDU + FIXED ( 36000 2000 ) N ;
- sink1 AND2X1 + PLACED ( 10000 1000 ) N ;
- sink2 AND2X1 + PLACED ( 14000 1000 ) N ;
- sink3 AND2X1 + PLACED ( 26000 1000 ) N ;
- sink4 AND2X1 + PLACED ( 30000 1000 ) N ;
- ff1 DFFX4 + PLACED ( 10000 2000 ) FS ;
- ff2 DFFX4 + PLACED ( 14000 2000 ) FS ;
- ff3 DFFX4 + PLACED ( 26000 2000 ) FS ;
- ff4 DFFX4 + PLACED ( 30000 2000 ) FS ;
END COMPONENTS
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 3000 ) N ;
- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
- en + NET en + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 1000 ) N ;
END PINS
NETS 9 ;
- clk ( PIN clk ) ( ff1 CK ) ( ff2 CK ) ( ff3 CK ) ( ff4 CK ) + USE CLOCK ;
- din ( PIN din ) ( u_tbuf1 A ) ( u_tbuf2 EN ) ( u_norm A ) ( u_pad A ) ;
- en ( PIN en ) ( u_tbuf1 EN ) ( u_tbuf2 A ) ( u_norm B ) ( u_pad OE ) ;
- tri_bus ( u_tbuf1 Y ) ( u_tbuf2 Y ) ( sink1 A ) ( sink2 A ) ( sink3 A ) ( sink4 A ) ;
- net_with_tristate ( u_norm Y ) ( sink1 B ) ( sink2 B ) ( sink3 B ) ( sink4 B ) ( u_pad PAD ) ;
- d1 ( sink1 Y ) ( ff1 D ) ;
- d2 ( sink2 Y ) ( ff2 D ) ;
- d3 ( sink3 Y ) ( ff3 D ) ;
- d4 ( sink4 Y ) ( ff4 D ) ;
END NETS
END DESIGN
)DEF";
  writeText(root / "cells.lef", cellLef());
  writeText(root / "cells.lib", liberty());
  ieco::EcoSession session;
  loadDesign(root, session, def, kSdc);
  auto& dv = session.design();
  auto& tv = session.timing();
  analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();
  analysis::LocalConeEvaluator eval(session, parasitics);
  const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
  opt::CellCandidates candidates;
  candidates.build(dv, tv);
  opt::SetupOpOptions opts;
  opts.check_hold = false;
  opts.use_gr_routes = false;

  const auto bus = dv.findNet("tri_bus");
  const auto mixed = dv.findNet("net_with_tristate");
  const auto tbuf = dv.findInst("u_tbuf1");
  const auto norm = dv.findInst("u_norm");
  const auto pad = pin(dv, "u_pad", "PAD");
  const auto bus_pins = dv.netPins(bus);
  const auto mixed_pins = dv.netPins(mixed);
  const auto instances = dv.aliveInstCount();
  for (auto name : {"u_tbuf1", "u_tbuf2"}) {
    const auto y = pin(dv, name, "Y");
    check(dv.pinNet(y) == bus && tv.isPinThreeState(y) &&
              tv.isMasterThreeState(dv.instMaster(dv.pinInst(y))) &&
              tv.netTotalCap(bus) > tv.pinMaxCapLimit(y), "Expected overloaded three-state drivers");
  }
  check(!tv.isMasterThreeState(dv.instMaster(norm)) &&
            dv.netDriverPin(mixed) == pin(dv, "u_norm", "Y") && dv.pinNet(pad) == mixed &&
            dv.pinDir(pad) == ieco::PinDir::kInout && tv.isPinThreeState(pad),
        "Expected an ordinary driver sharing its output with a bidirectional pad");
  for (auto name : {"sink1", "sink2", "sink3", "sink4"}) {
    const auto a = pin(dv, name, "A");
    const auto slack = tv.pinWorstSlack(a, ieco::CornerMode::kLate);
    check(dv.pinNet(a) == bus && dv.pinNet(pin(dv, name, "B")) == mixed &&
              std::isfinite(slack) && slack < 0, std::string("Expected a late bus load at ") + name);
  }
  check(!opt::probeCloneInst(tbuf, eval, opts, &candidates), "Proposed cloning a shared bus driver");
  check(!opt::probeCloneInst(norm, eval, opts, &candidates), "Proposed cloning onto an inout net");
  check(!opt::probeRebufferNetVg(bus, eval, scale, candidates, opts),
        "Proposed buffering the shared three-state bus");

  opt::StructuralProposal prop;
  prop.kind = opt::StructuralProposalKind::kCloneGate;
  prop.primary_inst = tbuf;
  prop.primary_net = bus;
  prop.clone_moved_sinks = {pin(dv, "sink1", "A"), pin(dv, "sink2", "A")};
  prop.target_loc = {12000, 1000};
  check(!opt::applyStructuralProposal(prop, eval, scale, opts).committed,
        "Replayed a clone on the shared three-state bus");
  auto checkUnchanged = [&] {
    check(dv.aliveInstCount() == instances && dv.netPins(bus) == bus_pins &&
              dv.netPins(mixed) == mixed_pins, "Clone attempt changed the instances or protected nets");
    for (auto p : bus_pins) check(dv.pinNet(p) == bus, "Clone attempt reconnected a bus pin");
  };
  checkUnchanged();

  auto pad_prop = prop;
  pad_prop.primary_inst = norm;
  pad_prop.primary_net = mixed;
  pad_prop.clone_moved_sinks = {pin(dv, "sink1", "B"), pin(dv, "sink2", "B")};
  const opt::BatchedProposalItem batch[] = {{&prop, opts}, {&pad_prop, opts}};
  const auto result = opt::applyStructuralProposalsBatched(
      batch, eval, scale, opts.check_hold, opts.hold_margin_s, opts.wns_tolerance_s,
      opts.max_utilization);
  check(result.committed_count == 0, "Batch cloned a protected driver net");
  checkUnchanged();
}

void testThreeStateFusion(const fs::path& root) {
  constexpr char def[] = R"DEF(VERSION 5.8 ;
DESIGN fusion ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 20000 4000 ) ;
ROW row0 core 1000 1000 N DO 90 BY 1 STEP 200 0 ;
ROW row1 core 1000 2000 FS DO 90 BY 1 STEP 200 0 ;
COMPONENTS 7 ;
- ff_launch DFFX4 + PLACED ( 2000 1000 ) N ;
- u_nand NAND2_NORM + PLACED ( 5000 1000 ) N ;
- u_inv INV_NORM + PLACED ( 7000 1000 ) N ;
- ff_capt DFFX4 + PLACED ( 9000 1000 ) N ;
- u_tand TAND2_ARC + PLACED ( 5000 2000 ) FS ;
- u_inv_after_tand INV_NORM + PLACED ( 7000 2000 ) FS ;
- ff_capt_tand DFFX4 + PLACED ( 9000 2000 ) FS ;
END COMPONENTS
PINS 2 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 1000 ) N ;
- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
END PINS
NETS 7 ;
- clk ( PIN clk ) ( ff_launch CK ) ( ff_capt CK ) ( ff_capt_tand CK ) + USE CLOCK ;
- din ( PIN din ) ( ff_launch D ) ( u_nand B ) ( u_tand B ) ;
- data ( ff_launch Q ) ( u_nand A ) ( u_tand A ) ;
- nand_y ( u_nand Y ) ( u_inv A ) ;
- inv_y ( u_inv Y ) ( ff_capt D ) ;
- tand_y ( u_tand Y ) ( u_inv_after_tand A ) ;
- inv_tand_y ( u_inv_after_tand Y ) ( ff_capt_tand D ) ;
END NETS
END DESIGN
)DEF";
  constexpr char sdc[] = R"SDC(create_clock -name clk -period 160 [get_ports clk]
set_propagated_clock [get_clocks clk]
set_input_transition 10 [get_ports {clk din}]
set_input_delay 10 -clock clk [get_ports din]
)SDC";
  writeText(root / "cells.lef", cellLef(CellSet::kFusion));
  writeText(root / "cells.lib", liberty(/*annotate_gate_clock=*/true, CellSet::kFusion));
  ieco::EcoSession session;
  loadDesign(root, session, def, sdc);
  auto& dv = session.design();
  auto& tv = session.timing();
  analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();
  analysis::LocalConeEvaluator eval(session, parasitics);
  opt::CellCandidates candidates;
  candidates.build(dv, tv);

  const auto nand = dv.findMaster("NAND2_NORM");
  const auto tand = dv.findMaster("TAND2_ARC");
  const auto* normal = candidates.info(nand);
  check(normal && normal->has_truth_table && !normal->is_three_state &&
            normal->num_inputs == 2 && normal->truth_table == 0x7,
        "Expected an ordinary NAND2 complement for TAND2_ARC");
  for (const auto* name : {"TAND2_ARC", "TAND2_PERM", "TBUF_EN"}) {
    const auto master = dv.findMaster(name);
    const auto* info = candidates.info(master);
    check(tv.isMasterThreeState(master) && info && info->is_three_state && !info->has_truth_table,
          std::string("Expected three-state classification without a truth table for ") + name);
    check(candidates.complementMasters(master).empty() &&
              candidates.complementMastersPermuted(master).empty(),
          std::string("Found a complement for three-state master ") + name);
  }
  check(candidates.complementMasters(nand).empty() &&
            candidates.complementMastersPermuted(nand).empty(),
        "Three-state AND admitted as an exact or permuted NAND complement");
  for (const auto& repeater : candidates.repeaterCandidates()) {
    check(!tv.isMasterThreeState(repeater.master), "Three-state master admitted as a repeater");
  }

  opt::SetupOpOptions opts;
  opts.search.ops = true;  // Exercise the permuted fallback when exact matches are absent.
  opts.check_hold = false;
  const auto paths = tv.findPathEnds(ieco::CornerMode::kLate, 32);
  const auto launch = dv.findInst("ff_launch");
  auto checkFusion = [&](const std::string& gate_name, ieco::MasterId master,
                         const char* inv_name, const char* capture) {
    const auto gate = dv.findInst(gate_name);
    const auto inv = dv.findInst(inv_name);
    const auto endpoint = pin(dv, capture, "D");
    check(dv.isInstAlive(gate) && dv.instMaster(gate) == master && dv.isInstAlive(inv) &&
              tv.isMasterInverter(dv.instMaster(inv)),
          "Missing gate-inverter pair at " + gate_name);
    check(std::any_of(paths.begin(), paths.end(), [&](const auto& path) {
            return path.endpoint_pin == endpoint && std::isfinite(path.slack_s) && path.slack_s < 0 &&
                   !path.path_pins.empty() && dv.pinInst(path.path_pins.front()) == launch;
          }),
          "Expected a setup-violating FF path through " + gate_name);
    const auto result = opt::tryLogicRestructure(gate, inv, eval, candidates, opts);
    check(!result.committed && dv.isInstAlive(gate) && dv.instMaster(gate) == master &&
              dv.isInstAlive(inv),
          "Unexpected three-state fusion at " + gate_name);
  };
  checkFusion("u_nand", nand, "u_inv", "ff_capt");
  checkFusion("u_tand", tand, "u_inv_after_tand", "ff_capt_tand");
}

std::string structuralDef(const std::string& name, bool logic_sink = false) {
  // Drive the ICG's CK with the same late data input as the ordinary drivers.
  const bool gate = name == "CKGTX1";
  const bool enable = name == "BUF_EN_X1" || name == "ARC_ONLY_X4";
  const std::string input = gate ? "CK" : (enable ? "EN" : "A");
  const std::string output = gate ? "ECK" : "Y";
  const std::string second_input = gate ? "( driver E ) " : (name == "AND2_WEAK" ? "( driver B ) " : "");
  return R"DEF(VERSION 5.8 ;
DESIGN macro_clone ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 40000 4000 ) ;
ROW row0 core 1000 1000 N DO 180 BY 1 STEP 200 0 ;
COMPONENTS 6 ;
- driver )DEF" + name + R"DEF( + PLACED ( 2000 1000 ) N ;
- sink )DEF" + (logic_sink ? "AND2" : "BUFX1") + R"DEF( + PLACED ( 8000 1000 ) N ;
- ff1 DFFX4 + PLACED ( 10000 1000 ) N ;
- ff2 DFFX4 + PLACED ( 14000 1000 ) N ;
- ff3 DFFX4 + PLACED ( 26000 1000 ) N ;
- ff4 DFFX4 + PLACED ( 30000 1000 ) N ;
END COMPONENTS
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 3000 ) N ;
- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
- en + NET en + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 1000 ) N ;
END PINS
NETS 5 ;
- clk ( PIN clk ) ( ff1 CK ) ( ff2 CK ) ( ff3 CK ) ( ff4 CK ) + USE CLOCK ;
- din ( PIN din ) )DEF" + second_input + (logic_sink ? "( sink B ) " : "") + R"DEF(;
- en ( PIN en ) ( driver )DEF" + input + R"DEF( ) ;
- data ( driver )DEF" + output + R"DEF( ) ( sink A ) ( ff2 D ) ( ff3 D ) ( ff4 D ) ;
- capture ( sink Y ) ( ff1 D ) ;
END NETS
END DESIGN
)DEF";
}

void testMacroCloning(const fs::path& root) {
  writeText(root / "cells.lef", cellLef(CellSet::kStructural));
  writeText(root / "cells.lib", liberty(true, CellSet::kStructural));
  // Identical fanout, placement, function and timing. Only the Liberty role differs.
  for (const std::string name : {"BUF_MACRO", "BUFX1"}) {
    ieco::EcoSession session;
    loadDesign(root, session, structuralDef(name), kSdc);
    auto& dv = session.design();
    auto& tv = session.timing();
    analysis::ParasiticEstimator parasitics(dv, tv);
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();
    analysis::LocalConeEvaluator eval(session, parasitics);
    const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
    const auto driver = dv.findInst("driver");
    const auto sink = dv.findInst("sink");
    const auto net = dv.findNet("data");
    const auto pins = dv.netPins(net);
    const auto master = dv.instMaster(driver);
    const auto macro = dv.findMaster("BUF_MACRO");
    const auto buf = dv.findMaster("BUFX1");
    const bool is_macro = name == "BUF_MACRO";
    check(master == dv.findMaster(name) && dv.isMasterCore(master) && !dv.isInstFixed(driver) &&
              !dv.isInstProtected(driver) && !dv.isInstSequential(driver) &&
              tv.isMasterMacro(master) == is_macro && !tv.isMasterSequential(master) &&
              !tv.isMasterThreeState(master) && !tv.masterOutputFunction(master, "Y").empty() &&
              pins.size() == 5 && tv.pinWorstSlack(pin(dv, "sink", "A"), ieco::CornerMode::kLate) < 0,
          name + " expected a movable combinational CORE driver with four late loads");

    opt::CellCandidates candidates;
    candidates.build(dv, tv);
    const auto* normal = candidates.info(buf);
    check(normal && normal->is_buffer && normal->has_truth_table && normal->truth_table == 2,
          "BUFX1 missing from Boolean candidates");
    const auto equivalents = candidates.equivMasters(buf);
    check(!candidates.info(macro) && !candidates.info(dv.findMaster("AND2_MACRO")) &&
              candidates.equivMasters(macro).empty() &&
              std::find(equivalents.begin(), equivalents.end(), macro) == equivalents.end() &&
              candidates.complementMasters(macro).empty() &&
              candidates.complementMastersPermuted(macro).empty(),
          "BUF_MACRO entered a replacement table");
    bool saw_buf = false;
    for (const auto& rep : candidates.repeaterCandidates()) {
      check(rep.master != macro, "BUF_MACRO offered as a repeater");
      saw_buf |= rep.master == buf;
    }
    check(saw_buf, "BUFX1 missing from repeaters");
    const auto genlib = abc_bridge::buildGenlibFromIeco(dv, tv);
    check(!genlib.master_output_term.contains(macro) && genlib.master_output_term.contains(buf),
          "ABC mapping library did not distinguish BUF_MACRO from BUFX1");
    // The default low-stack policy protects all repeaters with four or more loads.
    check(opt::isLowStackWindowGate(dv, tv, driver, 4, /*allow_branch_aware_repeaters=*/true) ==
              !is_macro,
          name + " incorrect low-stack window eligibility");
    for (bool by_slack : {false, true}) {
      abc_bridge::ConeExtractOptions extract;
      extract.filter_fanin_by_slack = by_slack;
      const auto seed = abc_bridge::collectCombinationalCone(dv, tv, {&driver, 1}, extract);
      const auto cone = abc_bridge::collectCombinationalCone(dv, tv, {&sink, 1}, extract);
      const bool included = std::find(cone.cone_insts.begin(), cone.cone_insts.end(), driver) !=
                            cone.cone_insts.end();
      check(seed.valid() == !is_macro && cone.valid() && included == !is_macro &&
                cone.pi_net_to_idx.contains(net) == is_macro,
            name + " incorrect seed or fanin boundary");
    }

    // A caller can supply a cone without going through collectCombinationalCone.
    abc_bridge::ExtractedCone manual;
    manual.cone_insts = {driver};
    manual.pi_nets = {dv.findNet("en")};
    manual.po_nets = {net};
    manual.pi_net_to_idx[manual.pi_nets.front()] = 0;
    manual.po_net_to_idx[net] = 0;
    phymap::PhyAig aig;
    check(phymap::buildPhyAigFromCone(dv, tv, manual, aig) == !is_macro,
          name + " incorrect PhyMap AIG eligibility");
#if ECC_PLACEOPT_HAS_ABC
    {
      std::lock_guard lock(abc_bridge::abcGlobalMutex());
      abc_bridge::ensureAbcStarted();
      auto* ntk = abc_bridge::extractConeToAbcAigLocked(dv, tv, manual);
      const bool extracted = ntk != nullptr;
      if (ntk) abc_bridge::deleteAbcNtkLocked(ntk);
      check(extracted == !is_macro, name + " incorrect ABC AIG eligibility");
    }
#endif

    opt::SetupOpOptions opts;
    opts.check_hold = false;
    opts.use_gr_routes = false;
    const auto count = dv.aliveInstCount();
    opt::StructuralProposal clone;
    clone.kind = opt::StructuralProposalKind::kCloneGate;
    clone.primary_inst = driver;
    clone.primary_net = net;
    clone.clone_moved_sinks = {pin(dv, "ff3", "D"), pin(dv, "ff4", "D")};
    clone.target_loc = {24000, 1000};
    opt::StructuralProposal resize;
    resize.kind = opt::StructuralProposalKind::kPairResize;
    resize.primary_inst = driver;
    resize.resize_pairs = {{driver, is_macro ? buf : macro}};
    auto pair = clone;
    if (is_macro) {
      // Request an ordinary replacement on both branches of a protected source.
      pair.clone_pair_master = buf;
    } else {
      // A legal source cannot be resized to a macro on either branch.
      clone.clone_orig_master = macro;
      pair.clone_orig_master = buf;
      pair.clone_pair_master = macro;
    }
    for (const auto& prop : {clone, pair, resize}) {
      check(!opt::applyStructuralProposal(prop, eval, scale, opts).committed,
            name + " replayed a macro clone or resize");
    }
    const opt::BatchedProposalItem batch[] = {{&clone, opts}, {&pair, opts}, {&resize, opts}};
    const auto result = opt::applyStructuralProposalsBatched(
        batch, eval, scale, opts.check_hold, opts.hold_margin_s, opts.wns_tolerance_s,
        opts.max_utilization);
    check(!result.committed_count && !eval.trialEvaluations() &&
              dv.aliveInstCount() == count && dv.instMaster(driver) == master &&
              dv.netPins(net) == pins,
          name + " macro replay reached a trial or changed the design");
    if (!is_macro) {
      const auto outcome = opt::tryCloneInst(driver, eval, opts, &candidates);
      check(outcome.committed && dv.aliveInstCount() == count + 1,
            "Expected a profitable BUFX1 clone");
      continue;
    }
    check(!opt::probeCloneInst(driver, eval, opts) &&
              !opt::tryCloneInst(driver, eval, opts, &candidates).committed &&
              !opt::trySwapEquivalentPins(driver, eval, opts).committed && !eval.trialEvaluations(),
          "BUF_MACRO reached a clone or swap trial");
    opt::RepairSetupOptions repair;
    repair.max_passes = 1;
    repair.use_gr_routes = false;
    repair.check_hold = false;
    repair.allow_vg_rebuffer = false;
    repair.allow_unbuffer = false;
    const auto repaired = opt::runRepairSetup(eval, scale, candidates, nullptr, repair);
    check(!repaired.cloned_cells && dv.aliveInstCount() == count &&
              dv.instMaster(driver) == macro && dv.netPins(net) == pins,
          "RepairSetup cloned or restructured BUF_MACRO");
  }
}

bool replayProposal(const opt::StructuralProposal& prop, analysis::LocalConeEvaluator& eval,
                    const analysis::TechDesignScale& scale, const opt::SetupOpOptions& opts,
                    bool batched) {
  if (!batched) return opt::applyStructuralProposal(prop, eval, scale, opts).committed;
  // A singleton delegates to single replay. An empty second slot keeps this edit isolated.
  const opt::BatchedProposalItem items[] = {{&prop, opts}, {}};
  const auto result = opt::applyStructuralProposalsBatched(
      items, eval, scale, opts.check_hold, opts.hold_margin_s, opts.wns_tolerance_s,
      opts.max_utilization);
  check(result.committed_count == (result.outcomes[0].committed ? 1u : 0u),
        "Inconsistent batch count");
  return result.committed_count != 0;
}

void testStructuralReplay(const fs::path& root) {
  using Kind = opt::StructuralProposalKind;
  writeText(root / "cells.lef", cellLef(CellSet::kStructural));
  writeText(root / "cells.lib", liberty(/*annotate_gate_clock=*/false, CellSet::kStructural));
  opt::SetupOpOptions opts;
  opts.check_hold = false;
  opts.use_gr_routes = false;
  const std::pair<std::string, std::string> cases[] = {
      {"BUF_EN_X1", "ARC_ONLY_X4"}, {"ARC_ONLY_X4", "BUF_EN_X1"},
      {"CKGTX1", "CKGTX4"}, {"BUFX1", "INVX4"}};
  for (const auto& [source, target] : cases) {
    for (bool batched : {false, true}) {
      const std::string label = source + " -> " + target + (batched ? " batched " : " single ");
      ieco::EcoSession session;
      loadDesign(root, session, structuralDef(source), kSdc);
      auto& dv = session.design();
      auto& tv = session.timing();
      analysis::ParasiticEstimator parasitics(dv, tv);
      parasitics.estimateAllPlacementRc();
      tv.updateIncremental();
      analysis::LocalConeEvaluator eval(session, parasitics);
      const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
      const auto driver = dv.findInst("driver");
      const auto sink = dv.findInst("sink");
      const auto net = dv.findNet("data");
      const auto pins = dv.netPins(net);
      const auto count = dv.aliveInstCount();
      const auto location = dv.instLocation(driver);
      const auto orig = dv.findMaster(source);
      const auto replacement = dv.findMaster(target);
      const auto buf = dv.findMaster("BUFX1");
      check(dv.instMaster(driver) == orig && dv.instMaster(sink) == buf &&
                replacement != ieco::kInvalidId && !dv.isInstProtected(driver) &&
                !dv.isInstSequential(driver) && !dv.isInstFixed(driver) &&
                tv.isMasterThreeState(orig) == (source == "ARC_ONLY_X4") &&
                tv.isMasterThreeState(replacement) == (target == "ARC_ONLY_X4"),
            label + "unexpected driver or replacement");
      const auto equiv = tv.equivMasters(orig);
      const bool equivalent = std::find(equiv.begin(), equiv.end(), replacement) != equiv.end();
      if (source == "CKGTX1") {
        check(equivalent && tv.isMasterClockGating(orig) && tv.isMasterClockGating(replacement),
              label + "expected equivalent clock gates");
      } else if (source == "BUFX1") {
        check(!equivalent && tv.isMasterInverter(replacement), label + "expected an inverter");
      }

      auto replay = [&](const opt::StructuralProposal& prop) {
        return replayProposal(prop, eval, scale, opts, batched);
      };
      auto reject = [&](const opt::StructuralProposal& prop, const std::string& op) {
        check(!replay(prop) && eval.trialEvaluations() == 0,
              label + op + " reached a trial or committed");
        check(dv.instMaster(driver) == orig && dv.instLocation(driver) == location &&
                  dv.instMaster(sink) == buf && dv.aliveInstCount() == count && dv.netPins(net) == pins,
              label + op + " changed the design");
      };
      opt::StructuralProposal resize;
      resize.primary_inst = driver;
      resize.kind = Kind::kPairResize;
      resize.resize_pairs = {{driver, replacement}, {sink, buf}};
      reject(resize, "pair resize");
      resize.kind = Kind::kChainResize;
      resize.resize_pairs = {{sink, buf}, {driver, replacement}};
      reject(resize, "chain resize");
      if (source == "CKGTX1" || source == "ARC_ONLY_X4") {
        // Even an unchanged protected stage must veto an otherwise valid upsize.
        resize.resize_pairs = {{sink, dv.findMaster("BUFX4")}, {driver, orig}};
        reject(resize, "chain with unchanged protected stage");
      }

      if (source == "CKGTX1" || source == "BUFX1") {
        opt::StructuralProposal clone;
        clone.kind = Kind::kCloneGate;
        clone.primary_inst = driver;
        clone.primary_net = net;
        clone.clone_moved_sinks = {pin(dv, "ff3", "D"), pin(dv, "ff4", "D")};
        clone.target_loc = {24000, 1000};
        clone.clone_orig_master = replacement;
        reject(clone, "clone original");
        clone.clone_orig_master = orig;
        clone.clone_pair_master = replacement;
        reject(clone, "clone pair");
      }
      if (source == "CKGTX1") {
        opt::StructuralProposal move;
        move.kind = Kind::kGateMove;
        move.primary_inst = driver;
        move.target_loc = {6000, 1000};
        reject(move, "gate move");
        check(!opt::probeMoveInstTowardCriticalCenter(driver, eval, opts) &&
                  eval.trialEvaluations() == 0, label + "probed a clock gate move");
      }
      if (source == "BUFX1") {
        const auto strong = dv.findMaster("BUFX4");
        resize.kind = batched ? Kind::kChainResize : Kind::kPairResize;
        resize.resize_pairs = {{sink, buf}, {driver, strong}};
        check(replay(resize) && dv.instMaster(driver) == strong && dv.instMaster(sink) == buf &&
                  (!batched || eval.trialEvaluations() == 0),
              label + "failed the BUFX1 -> BUFX4 control");
      }
    }
  }
}

void testBufferPlanReplay(const fs::path& root) {
  using Kind = opt::StructuralProposalKind;
  writeText(root / "cells.lef", cellLef(CellSet::kStructural));
  writeText(root / "cells.lib", liberty(false, CellSet::kStructural));
  opt::SetupOpOptions opts;
  opts.check_hold = false;
  opts.use_gr_routes = false;
  for (const std::string name : {"CKGTX1", "AND2_WEAK"}) {
    for (bool batched : {false, true}) {
      ieco::EcoSession session;
      loadDesign(root, session, structuralDef(name), kSdc);
      auto& dv = session.design();
      auto& tv = session.timing();
      analysis::ParasiticEstimator parasitics(dv, tv);
      parasitics.estimateAllPlacementRc();
      tv.updateIncremental();
      analysis::LocalConeEvaluator eval(session, parasitics);
      const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
      const auto driver = dv.findInst("driver");
      const auto net = dv.findNet("data");
      const auto pins = dv.netPins(net);
      const auto count = dv.aliveInstCount();
      const auto buf = dv.findMaster("BUFX1");
      const auto load = pin(dv, "ff4", "D");
      const auto label = name + (batched ? " batch " : " single ");
      check(!dv.isClockNet(net) && !tv.isClockNet(net) && !tv.isClockPin(dv.netDriverPin(net)) &&
                tv.isMasterClockGating(dv.instMaster(driver)) == (name == "CKGTX1"),
            label + "expected an unannotated data net");
      opt::StructuralProposal prop;
      prop.primary_inst = driver;
      prop.primary_net = prop.vg_plan.net = net;
      prop.vg_plan.nodes.push_back(
          {buf, {12000, 1000}, {pin(dv, "ff2", "D"), pin(dv, "ff3", "D"), load}, {}});
      auto reject = [&](const std::string& reason) {
        check(!replayProposal(prop, eval, scale, opts, batched) && !eval.trialEvaluations() &&
                  dv.aliveInstCount() == count && dv.instMaster(driver) == dv.findMaster(name) &&
                  dv.netPins(net) == pins,
              label + reason + " reached a trial or changed the design");
      };
      for (auto kind : {Kind::kVgRebuffer, Kind::kLoadIsolation, Kind::kInverterPair}) {
        prop.kind = kind;
        if (name == "CKGTX1") {
          reject("ICG driver");
          continue;
        }
        for (const std::string target : {"ARC_ONLY_X4", "CKGTX1", "INVX4", "AND2", "AND2_WEAK"}) {
          prop.vg_plan.driver_replacement = dv.findMaster(target);
          reject("embedded " + target);
        }
        prop.vg_plan.driver_replacement.reset();
        auto& node = prop.vg_plan.nodes.front();
        for (const std::string target : {"CKGTX1", "ARC_ONLY_X4", "BUF_MACRO", "AND2", "DFFX4"}) {
          node.master = dv.findMaster(target);
          reject("repeater " + target);
        }
        node.master = buf;
        node.loads.back() = dv.netDriverPin(net);
        reject("driver as load");
        node.loads.back() = pin(dv, "ff1", "D");
        reject("stale load");
        node.loads.back() = load;
        prop.vg_driver_master = dv.findMaster("AND2B1");
        prop.vg_driver_pin = dv.netDriverPin(net);
        prop.vg_original_master = dv.instMaster(driver);
        prop.vg_original_pins = pins;
        std::sort(prop.vg_original_pins.begin(), prop.vg_original_pins.end());
        opts.vg_joint = true;
        reject("non-equivalent VG resize");
        opts.vg_joint = false;
        prop.vg_driver_pin = prop.vg_driver_master = ieco::kInvalidId;
      }
      if (name == "CKGTX1") continue;
      prop.kind = Kind::kVgRebuffer;
      check(replayProposal(prop, eval, scale, opts, batched) && dv.aliveInstCount() == count + 1 &&
                dv.instMaster(driver) == dv.findMaster(name) && (!batched || !eval.trialEvaluations()),
            label + "valid BUFX1 plan did not commit");
      const auto branch = dv.pinNet(load);
      const auto repeater = dv.pinInst(dv.netDriverPin(branch));
      check(branch != net && dv.instMaster(repeater) == buf &&
                dv.pinNet(dv.findInstPin(repeater, "A")) == net,
            label + "BUFX1 did not drive the new branch");
    }
  }
}

void testBufferTreeParity(const fs::path& root) {
  using Kind = opt::StructuralProposalKind;
  writeText(root / "cells.lef", cellLef(CellSet::kStructural));
  writeText(root / "cells.lib", liberty(false, CellSet::kStructural));
  for (bool batched : {false, true}) {
    ieco::EcoSession session;
    // Avoid the independent depth limit on inserting a pair before another repeater.
    loadDesign(root, session, structuralDef("AND2_WEAK", /*logic_sink=*/true), kSdc);
    auto& dv = session.design();
    auto& tv = session.timing();
    analysis::ParasiticEstimator parasitics(dv, tv);
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();
    analysis::LocalConeEvaluator eval(session, parasitics);
    const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
    opt::SetupOpOptions opts;
    opts.check_hold = false;
    opts.use_gr_routes = false;
    opt::StructuralProposal prop;
    prop.primary_inst = dv.findInst("driver");
    const auto net = dv.findNet("data");
    prop.primary_net = prop.vg_plan.net = net;
    const auto pins = dv.netPins(net);
    const auto count = dv.aliveInstCount();
    const auto inst_slots = dv.numInstSlots(), net_slots = dv.numNetSlots();
    const auto inv = dv.findMaster("INVX4"), buf = dv.findMaster("BUFX1");
    const auto a = pin(dv, "ff2", "D"), b = pin(dv, "ff3", "D"), c = pin(dv, "ff4", "D");
    const ieco::PointDbu first{5000, 1000}, second{12000, 1000};
    const std::string label = batched ? "batched " : "single ";
    auto reject = [&](const std::string& reason, std::vector<ieco::BufferTreeNode> nodes) {
      prop.vg_plan.nodes = std::move(nodes);
      check(!replayProposal(prop, eval, scale, opts, batched) && !eval.trialEvaluations() &&
                dv.numInstSlots() == inst_slots && dv.numNetSlots() == net_slots &&
                dv.aliveInstCount() == count && dv.netPins(net) == pins,
            label + reason + " reached a trial or changed the design");
    };
    prop.kind = Kind::kLoadIsolation;
    reject("isolation inverter", {{inv, first, {a, b, c}, {}}});
    opts.allow_logic_isolation = true;
    prop.logic_isolation = true;
    reject("partial logic isolation", {{buf, first, {a, b, c}, {}}});
    reject("multi-node logic isolation",
           {{buf, first, {a, pin(dv, "sink", "A")}, {1}}, {buf, second, {b, c}, {}}});
    prop.logic_isolation = false;
    prop.kind = Kind::kVgRebuffer;
    reject("VG inverter", {{inv, first, {a, b, c}, {}}});
    reject("odd branch", {{buf, first, {a}, {1}}, {inv, second, {b, c}, {}}});
    reject("shared load", {{buf, first, {a, b}, {}}, {buf, second, {b, c}, {}}});
    reject("invalid child", {{buf, first, {a}, {1}}});
    reject("self loop", {{buf, first, {a}, {0}}});
    reject("dead leaf", {{buf, first, {a}, {1}}, {buf, second, {}, {}}});
    reject("shared child", {{buf, first, {}, {2}}, {buf, second, {}, {2}}, {buf, {}, {a}, {}}});
    reject("disconnected cycle",
           {{buf, first, {a}, {}}, {buf, second, {}, {2}}, {buf, {}, {}, {1}}});
    prop.kind = Kind::kInverterPair;
    reject("incomplete inverter pair", {{inv, first, {a, b, c}, {}}});
    reject("odd tap", {{inv, first, {a}, {1}}, {inv, second, {b, c}, {}}});
    reject("buffer pair", {{buf, first, {}, {1}}, {buf, second, {a, b, c}, {}}});
    reject("duplicate load", {{inv, first, {}, {1}}, {inv, second, {a, a}, {}}});
    reject("cyclic pair", {{inv, first, {}, {1}}, {inv, second, {a}, {0}}});
    reject("single buffer", {{buf, first, {a, b, c}, {}}});

    // The planner emits the child first.
    prop.vg_plan.nodes = {{inv, second, {a, b, c}, {}}, {inv, first, {}, {0}}};
    check(replayProposal(prop, eval, scale, opts, batched) && dv.aliveInstCount() == count + 2 &&
              (!batched || !eval.trialEvaluations()),
          label + "valid inverter pair did not commit");
    const auto branch = dv.pinNet(a);
    const auto child = dv.pinInst(dv.netDriverPin(branch));
    const auto mid = dv.pinNet(dv.findInstPin(child, "A"));
    const auto parent = dv.pinInst(dv.netDriverPin(mid));
    check(branch != net && mid != net && mid != branch && dv.pinNet(b) == branch &&
              dv.pinNet(c) == branch && dv.instMaster(child) == inv && dv.instMaster(parent) == inv &&
              dv.pinNet(dv.findInstPin(parent, "A")) == net && dv.netPins(mid).size() == 2,
          label + "expected two serial inverters with no intermediate tap");
  }
}

void testProtectedPinSwap(const fs::path& root) {
  writeText(root / "cells.lef", cellLef(CellSet::kStructural));
  writeText(root / "cells.lib", liberty(true, CellSet::kStructural));
  // Isolate each path so another gate cannot mask the gain. kSdc puts the late
  // signal (245 ps) on slow A and the early one (100 ps) on fast B.
  for (const std::string name : kSwapCells) {
    const std::string def = R"DEF(VERSION 5.8 ;
DESIGN pin_swap ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 20000 4000 ) ;
ROW row0 core 1000 1000 N DO 90 BY 1 STEP 200 0 ;
COMPONENTS 2 ;
- gate )DEF" + name + R"DEF( + PLACED ( 5000 1000 ) N ;
- capture DFFX4 + PLACED ( 9000 1000 ) N ;
END COMPONENTS
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 3000 ) N ;
- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
- en + NET en + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 1000 ) N ;
END PINS
NETS 4 ;
- clk ( PIN clk ) ( capture CK ) + USE CLOCK ;
- en ( PIN en ) ( gate A ) ;
- din ( PIN din ) ( gate B ) ;
- data ( gate Y ) ( capture D ) ;
END NETS
END DESIGN
)DEF";
    ieco::EcoSession session;
    loadDesign(root, session, def, kSdc);
    auto& dv = session.design();
    auto& tv = session.timing();
    analysis::ParasiticEstimator parasitics(dv, tv);
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();
    analysis::LocalConeEvaluator eval(session, parasitics);
    opt::SetupOpOptions opts;
    opts.check_hold = false;
    const auto inst = dv.findInst("gate");
    const auto a = pin(dv, "gate", "A");
    const auto b = pin(dv, "gate", "B");
    const auto na = dv.pinNet(a);
    const auto nb = dv.pinNet(b);
    check(na != nb && dv.isNetAlive(na) && dv.isNetAlive(nb) &&
              tv.isMasterThreeState(dv.instMaster(inst)) == name.starts_with("TAND2") &&
              tv.isMasterMacro(dv.instMaster(inst)) == (name == "AND2_MACRO") &&
              tv.pinWorstSlack(a, ieco::CornerMode::kLate) < 0,
          name + " expected distinct inputs, correct Liberty roles and late A");

    const auto result = opt::trySwapEquivalentPins(inst, eval, opts);
    if (name == "AND2") {
      check(result.committed && result.cone_slack_gain_s > 50e-12f &&
                dv.pinNet(a) == nb && dv.pinNet(b) == na,
            "Expected a profitable default AND2 pin swap");
      opt::detail::PinPermutation reverse;
      reverse.setSingle(a, b);
      check(opt::detail::applyPinPermutationAtomic(dv, tv, inst, reverse) &&
                dv.pinNet(a) == na && dv.pinNet(b) == nb, "AND2 atomic swap failed");
      continue;
    }
    auto unchanged = [&] { return dv.pinNet(a) == na && dv.pinNet(b) == nb; };
    check(!result.committed && unchanged(), name + " default pin swap changed wiring");
    opt::CellCandidates candidates;
    candidates.build(dv, tv);
    check(!opt::trySwapEquivalentPins(inst, eval, opts, &candidates).committed && unchanged(),
          name + " candidate-based pin swap changed wiring");
    check(eval.trialEvaluations() == 0, name + " should be rejected before any swap trial");
    opt::detail::PinPermutation perm;
    perm.setSingle(a, b);
    check(!opt::detail::applyPinPermutationAtomic(dv, tv, inst, perm) && unchanged(),
          name + " atomic replay changed wiring");
    if (name == "AND2B1") {
      const auto orig = dv.instMaster(inst);
      const auto strong = dv.findMaster("AND2B1_X4");
      const auto equiv = tv.equivMasters(orig);
      check(std::find(equiv.begin(), equiv.end(), strong) != equiv.end(),
            "Missing legal AND2B1 resize");
      const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
      opt::StructuralProposal prop;
      prop.primary_inst = inst;
      prop.resize_pairs = {{inst, strong}};
      prop.pair_pin_swap_a = a;
      prop.pair_pin_swap_b = b;
      for (auto kind : {opt::StructuralProposalKind::kPairResize,
                        opt::StructuralProposalKind::kChainResize}) {
        prop.kind = kind;
        for (bool batched : {false, true}) {
          check(!replayProposal(prop, eval, scale, opts, batched) && !eval.trialEvaluations() &&
                    unchanged() && dv.instMaster(inst) == orig,
                "Asymmetric swap survived resize replay");
        }
      }
      prop.pair_pin_swap_a = prop.pair_pin_swap_b = ieco::kInvalidId;
      check(replayProposal(prop, eval, scale, opts, false) && dv.instMaster(inst) == strong &&
                unchanged(), "Expected the same resize without a swap to succeed");
    }
  }
}

void testCompoundPinReplay(const fs::path& root) {
  writeText(root / "cells.lef", cellLef(CellSet::kStructural));
  writeText(root / "cells.lib", liberty(false, CellSet::kStructural));
  ieco::EcoSession session;
  loadDesign(root, session, R"DEF(VERSION 5.8 ;
DESIGN compound ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 20000 4000 ) ;
ROW row0 core 1000 1000 N DO 90 BY 1 STEP 200 0 ;
COMPONENTS 4 ;
- fixed_gate AND2 + FIXED ( 2000 1000 ) N ;
- icg CKGTX1 + PLACED ( 4000 1000 ) N ;
- gate AOI22 + PLACED ( 6000 1000 ) N ;
- ff DFFX4 + PLACED ( 9000 1000 ) N ;
END COMPONENTS
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 3000 ) N ;
- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
- en + NET en + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 1000 ) N ;
END PINS
NETS 6 ;
- clk ( PIN clk ) ( ff CK ) + USE CLOCK ;
- din ( PIN din ) ( fixed_gate A ) ( icg CK ) ( gate A1 ) ;
- en ( PIN en ) ( fixed_gate B ) ( icg E ) ( gate A2 ) ;
- n1 ( fixed_gate Y ) ( gate B1 ) ;
- n2 ( icg ECK ) ( gate B2 ) ;
- data ( gate Y ) ( ff D ) ;
END NETS
END DESIGN
)DEF", kSdc);
  auto& dv = session.design();
  auto& tv = session.timing();
  opt::detail::PinPermutation perm;
  auto reject = [&](const std::string& name, const char* first, const char* second) {
    const auto a = pin(dv, name, first), b = pin(dv, name, second);
    const auto na = dv.pinNet(a), nb = dv.pinNet(b);
    perm.setSingle(a, b);
    check(na != nb && !opt::detail::applyPinPermutationAtomic(dv, tv, dv.findInst(name), perm) &&
              dv.pinNet(a) == na && dv.pinNet(b) == nb, name + " accepted invalid swap");
  };
  check(dv.isInstFixed(dv.findInst("fixed_gate")) && dv.isInstSequential(dv.findInst("ff")) &&
            tv.isMasterClockGating(dv.instMaster(dv.findInst("icg"))), "Missing gate protections");
  reject("fixed_gate", "A", "B");
  reject("icg", "CK", "E");
  reject("ff", "CK", "D");
  reject("gate", "A1", "B1");

  const auto gate = dv.findInst("gate");
  const auto a1 = pin(dv, "gate", "A1"), a2 = pin(dv, "gate", "A2");
  const auto b1 = pin(dv, "gate", "B1"), b2 = pin(dv, "gate", "B2");
  const auto na1 = dv.pinNet(a1), na2 = dv.pinNet(a2);
  const auto nb1 = dv.pinNet(b1), nb2 = dv.pinNet(b2);
  std::vector<ieco::NetId> swapped;
  perm.setDouble(a1, a2, b1, a2);
  check(!opt::detail::applyPinPermutationAtomic(dv, tv, gate, perm, &swapped) && swapped.empty() &&
            dv.pinNet(a1) == na1 && dv.pinNet(a2) == na2 && dv.pinNet(b1) == nb1 &&
            dv.pinNet(b2) == nb2, "Overlapping AOI22 pairs changed wiring");
  perm.setDouble(a1, b1, a2, b2);
  check(opt::detail::applyPinPermutationAtomic(dv, tv, gate, perm, &swapped) && swapped.size() == 4 &&
            dv.pinNet(a1) == nb1 && dv.pinNet(a2) == nb2 && dv.pinNet(b1) == na1 &&
            dv.pinNet(b2) == na2, "Valid AOI22 group swap failed");
}

std::string unbufferDef(const std::string& extra, bool on_input) {
  // The spare BUFX1 is a legal resize candidate, but drives a different net.
  const bool sole_tri = extra == "sole_tri";
  const bool clean = extra.empty();
  const std::string side = clean || sole_tri ? "BUFX1" : extra;
  const std::string connection = clean || sole_tri ? "" :
      (side == "PDBSDU" ? "( side PAD ) " : "( side Y ) ");
  std::string enable;
  if (sole_tri) enable = "( up EN ) ";
  if (side == "TBUFX1") enable = "( side EN ) ";
  if (side == "PDBSDU") enable = "( side OE ) ";
  return R"DEF(VERSION 5.8 ;
DESIGN unbuffer ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 20000 4000 ) ;
ROW row0 core 1000 1000 N DO 90 BY 1 STEP 200 0 ;
COMPONENTS 4 ;
- up )DEF" + std::string(sole_tri ? "TBUFX1" : "BUFX1") + R"DEF( + PLACED ( 2000 1000 ) N ;
- buf BUFX1 + PLACED ( 4000 1000 ) N ;
- ff DFFX4 + PLACED ( 6000 1000 ) N ;
- side )DEF" + side + R"DEF( + PLACED ( 10000 1000 ) N ;
END COMPONENTS
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 3000 ) N ;
- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
- en + NET en + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 1000 ) N ;
END PINS
NETS )DEF" + (clean ? "6" : "5") + R"DEF( ;
- clk ( PIN clk ) ( ff CK ) + USE CLOCK ;
- din ( PIN din ) ( side A ) ;
- en ( PIN en ) ( up A ) )DEF" + enable + R"DEF(;
- before_buf ( up Y ) ( buf A ) )DEF" + (on_input ? connection : "") + R"DEF(;
- after_buf ( buf Y ) ( ff D ) )DEF" + (on_input ? "" : connection) + R"DEF(;
)DEF" + (clean ? "- spare ( side Y ) ;\n" : "") + R"DEF(END NETS
END DESIGN
)DEF";
}

void testUnbufferReplay(const fs::path& root) {
  writeText(root / "cells.lef", cellLef(CellSet::kStructural));
  writeText(root / "cells.lib", liberty(false, CellSet::kStructural));
  opt::SetupOpOptions opts;
  opts.check_hold = false;
  opts.use_gr_routes = false;
  for (const std::string extra : {"BUFX1", "TBUFX1", "PDBSDU", "sole_tri", ""}) {
    // For clean nets run the two committing controls in separate sessions.
    for (bool on_input : {true, false}) {
      if (extra == "sole_tri" && !on_input) continue;
      ieco::EcoSession session;
      loadDesign(root, session, unbufferDef(extra, on_input), kSdc);
      auto& dv = session.design();
      auto& tv = session.timing();
      analysis::ParasiticEstimator parasitics(dv, tv);
      parasitics.estimateAllPlacementRc();
      tv.updateIncremental();
      analysis::LocalConeEvaluator eval(session, parasitics);
      const auto buf = dv.findInst("buf"), up = dv.findInst("up"), side = dv.findInst("side");
      const auto in = dv.findNet("before_buf"), out = dv.findNet("after_buf");
      const auto in_pins = dv.netPins(in), out_pins = dv.netPins(out);
      const auto weak = dv.findMaster("BUFX1"), strong = dv.findMaster("BUFX4");
      const auto count = dv.aliveInstCount();
      const auto label = extra + (on_input ? " input" : " output");
      auto unchanged = [&] {
        return dv.isInstAlive(buf) && dv.aliveInstCount() == count && dv.isNetAlive(in) &&
               dv.isNetAlive(out) && dv.netPins(in) == in_pins && dv.netPins(out) == out_pins;
      };
      auto batch = [&](const opt::PendingUnbufferEdit& edit, size_t size) {
        const opt::PendingUnbufferEdit edits[] = {edit, {}};
        std::vector<bool> flags;
        const auto n = opt::applyUnbufferBatch({edits, size}, eval, opts, nullptr, &flags);
        check(flags.size() == size && n == (flags[0] ? 1u : 0u) && (size == 1 || !flags[1]),
              "Unbuffer batch flags disagree");
        return n;
      };
      check(dv.instMaster(buf) == weak && tv.isMasterBuffer(weak) && !dv.isInstProtected(buf),
            "Expected removable BUFX1");
      if (!extra.empty()) {
        const auto bad = pin(dv, extra == "sole_tri" ? "up" : "side", extra == "PDBSDU" ? "PAD" : "Y");
        check(dv.pinNet(bad) == (on_input ? in : out) &&
                  (extra == "PDBSDU" ? dv.pinDir(bad) == ieco::PinDir::kInout
                                     : dv.pinDir(bad) == ieco::PinDir::kOutput) &&
                  (extra == "BUFX1" || extra == "PDBSDU" || tv.isPinThreeState(bad)),
              label + " missing unsafe pin");
        check(!opt::tryUnbufferInst(buf, eval, opts).committed && unchanged() &&
                  !batch({buf}, 2) && unchanged() && !eval.trialEvaluations(),
              label + " allowed unbuffering");
        continue;
      }

      check(dv.pinInst(dv.netDriverPin(in)) == up && dv.instMaster(side) == weak &&
                dv.pinInst(dv.netDriverPin(dv.findNet("spare"))) == side &&
                dv.instMaster(up) == weak && side != up, "Missing distinct upstream drivers");
      for (size_t size : {1u, 2u}) {
        check(!batch({buf, side, strong}, size) && unchanged() && dv.instMaster(side) == weak &&
                  !eval.trialEvaluations(), "Stale upstream resize replayed");
      }
      if (on_input) {
        check(opt::tryUnbufferInst(buf, eval, opts).committed, "Clean singleton failed");
      } else {
        check(batch({buf, up, strong}, 2) == 1 && dv.instMaster(up) == strong &&
                  !eval.trialEvaluations(), "Clean batch with upstream resize failed");
      }
      check(!dv.isInstAlive(buf) && dv.aliveInstCount() + 1 == count && !dv.isNetAlive(out) &&
                dv.pinNet(pin(dv, "ff", "D")) == in && dv.netDriverPin(in) == pin(dv, "up", "Y"),
            "Unbuffer did not merge clean nets");
    }
  }
}

std::string repeaterRemovalDef(const std::string& upstream, bool pair) {
  const std::string inputs = upstream == "ARC_ONLY_X4" ? "( up EN )" : "( up A )";
  return R"DEF(VERSION 5.8 ;
DESIGN removal ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 20000 4000 ) ;
ROW row0 core 1000 1000 N DO 90 BY 1 STEP 200 0 ;
COMPONENTS )DEF" + std::to_string(pair ? 4 : 3) + R"DEF( ;
- up )DEF" + upstream + R"DEF( + PLACED ( 2000 1000 ) N ;
- ff DFFX4 + PLACED ( 10000 1000 ) N ;
)DEF" + (pair ? R"DEF(- abc_inv1 INVX4 + PLACED ( 4000 1000 ) N ;
- abc_inv2 INVX4 + PLACED ( 6000 1000 ) N ;
)DEF" : "- buf BUFX1 + PLACED ( 4000 1000 ) N ;\n") + R"DEF(END COMPONENTS
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 3000 ) N ;
- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
- en + NET en + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 1000 ) N ;
END PINS
NETS )DEF" + (pair ? "6" : "5") + R"DEF( ;
- clk ( PIN clk ) ( ff CK ) + USE CLOCK ;
- din ( PIN din ) )DEF" + (upstream == "TBUFX1" ? "( up EN ) " : "") + R"DEF(;
- en ( PIN en ) )DEF" + inputs + R"DEF( ;
)DEF" + (pair ? R"DEF(- src ( up Y ) ( abc_inv1 A ) ;
- mid ( abc_inv1 Y ) ( abc_inv2 A ) ;
- dst ( abc_inv2 Y ) ( ff D ) ;
)DEF" : R"DEF(- src ( up Y ) ( buf A ) ;
- dst ( buf Y ) ( ff D ) ;
)DEF") + R"DEF(END NETS
END DESIGN
)DEF";
}

void testRepeaterRemoval(const fs::path& root) {
  writeText(root / "cells.lef", cellLef(CellSet::kStructural));
  writeText(root / "cells.lib", liberty(false, CellSet::kStructural));
  enum class Path { kBuffer, kAbcPair, kBypass };
  for (const auto path : {Path::kBuffer, Path::kAbcPair, Path::kBypass}) {
    const bool pair = path != Path::kBuffer;
    for (const std::string upstream : {"TBUFX1", "ARC_ONLY_X4", "BUFX1"}) {
      ieco::EcoSession session;
      loadDesign(root, session, repeaterRemovalDef(upstream, pair), kSdc);
      auto& dv = session.design();
      auto& tv = session.timing();
      analysis::ParasiticEstimator parasitics(dv, tv);
      parasitics.estimateAllPlacementRc();
      tv.updateIncremental();
      const auto src = dv.findNet("src"), dst = dv.findNet("dst"), mid = dv.findNet("mid");
      const auto first = dv.findInst(pair ? "abc_inv1" : "buf");
      const auto last = pair ? dv.findInst("abc_inv2") : first;
      const auto driver = pin(dv, "up", "Y"), sink = pin(dv, "ff", "D");
      const auto count = dv.aliveInstCount();
      const auto src_pins = dv.netPins(src), dst_pins = dv.netPins(dst);
      const auto mid_pins = pair ? dv.netPins(mid) : std::vector<ieco::PinId>{};
      const bool safe = upstream == "BUFX1";
      const auto label =
          upstream + (path == Path::kBypass ? " bypass" : pair ? " ABC pair" : " buffer");
      check(src_pins.size() == 2 && dv.netDriverPin(src) == driver &&
                tv.isPinThreeState(driver) == !safe && dv.isInstAlive(first) && dv.isInstAlive(last),
            label + " missing sole upstream driver or repeater");
      const unsigned expected = safe ? (pair ? 2u : 1u) : 0u;
      if (path == Path::kBypass) {
        analysis::LocalConeEvaluator eval(session, parasitics);
        opt::CellCandidates candidates;
        candidates.build(dv, tv);
        opt::SetupOpOptions opts;
        opts.check_hold = false;
        opts.use_gr_routes = false;
        const auto result = opt::tryLogicRestructure(first, last, eval, candidates, opts);
        check(result.committed == safe && result.removed_cells == expected &&
                  (safe || !eval.trialEvaluations()), label + " unexpected trial or commit");
      } else {
        // Keep the ordinary upstream buffer out of the cleanup candidate set.
        const std::unordered_set<ieco::InstId> allowed{first, last};
        opt::RemoveBuffersOptions opts;
        opts.allowed_insts = &allowed;
        opts.remove_abc_inv_pairs = pair;
        const auto result = opt::removeRedundantBuffers(session, nullptr, opts);
        check(result.removed_count == expected && result.removed_inv_pairs == (safe && pair),
              label + " unexpected cleanup count");
      }
      check(dv.aliveInstCount() + expected == count && dv.isInstAlive(first) == !safe &&
                dv.isInstAlive(last) == !safe && dv.netDriverPin(src) == driver,
            label + " unexpected surviving cells");
      if (safe) {
        check(dv.pinNet(sink) == src && !dv.isNetAlive(dst) && (!pair || !dv.isNetAlive(mid)),
              label + " did not merge clean nets");
      } else {
        check(dv.netPins(src) == src_pins && dv.netPins(dst) == dst_pins &&
                  (!pair || dv.netPins(mid) == mid_pins), label + " changed protected nets");
      }
    }
  }
}

struct IstaTimingGuard {
  IstaTimingGuard(const fs::path& root, bool with_hvt = false) {
    ecc_placeopt_native::PlaceTimingInputs inputs;
    inputs.lib_paths = {root / "cells.lib"};
    if (with_hvt) inputs.lib_paths.push_back(root / "hvt.lib");
    inputs.sdc_path = root / "design.sdc";
    inputs.work_dir = root / "ista";
    ecc_placeopt_native::preparePlaceTiming(inputs);
  }
  ~IstaTimingGuard() { ecc_placeopt_native::destroyPlaceTiming(); }
};

void testEarlyOnlyClockCone(const fs::path& root) {
  writeText(root / "cells.lef", cellLef());
  writeText(root / "cells.lib", liberty(true, CellSet::kDataMax));
  writeText(root / "min.lib", liberty(true, CellSet::kGateMin));
  readDesign(root, R"DEF(VERSION 5.8 ;
DESIGN early_gate ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 20000 4000 ) ;
ROW row0 core 1000 1000 N DO 90 BY 1 STEP 200 0 ;
COMPONENTS 1 ;
- gate CKGTX1 + PLACED ( 5000 1000 ) N ;
END COMPONENTS
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + FIXED ( 0 1000 ) N ;
- din + NET din + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 2000 ) N ;
- dout + NET dout + DIRECTION OUTPUT + USE SIGNAL + FIXED ( 20000 1000 ) N ;
END PINS
NETS 3 ;
- clk ( PIN clk ) ( gate CK ) + USE CLOCK ;
- din ( PIN din ) ( gate E ) ;
- dout ( gate ECK ) ( PIN dout ) ;
END NETS
END DESIGN
)DEF", R"SDC(create_clock -name clk -period 1000 [get_ports clk]
set_input_delay -clock clk 950 [get_ports din]
set_output_delay -clock clk 100 [get_ports dout]
)SDC");
  IstaTimingGuard guard(root);
  ieco::EcoSession session;
  auto& dv = session.design();
  auto& tv = session.timing();
  check(dv.attachFromCurrentIdm() && tv.attachFromCurrentIsta() &&
            tv.loadMinCornerLiberty({(root / "min.lib").string()}),
        "Early-only ICG iSTA attach failed");
  tv.setPropagatedClock(true);
  tv.updateIncremental();
  constexpr auto late = ieco::CornerMode::kLate;
  const auto ck = pin(dv, "gate", "CK");
  const auto data = pin(dv, "gate", "E");
  const auto out = pin(dv, "gate", "ECK");
  ieco::PinId ep = ieco::kInvalidId;
  for (auto p : dv.netPins(dv.pinNet(out))) {
    if (dv.pinIsIoPort(p)) ep = p;
  }
  check(tv.isMasterClockGating(dv.instMaster(dv.pinInst(out))) && tv.isClockPin(ck, late) &&
            ep != ieco::kInvalidId, "Missing clock gate or output endpoint");
  for (auto p : {out, ep}) {
    check(tv.isClockPin(p) && tv.isClockPin(p, ieco::CornerMode::kEarly) && !tv.isClockPin(p, late),
          "Expected an early-only clock on gate/ECK and dout");
  }
  const float slack = tv.endpointWorstSlack(ep, late);
  check(std::isfinite(slack) && slack < 0, "Expected a late setup violation on dout");
  const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
  for (bool bounded : {false, true}) {
    analysis::CriticalConeOptions opts;
    if (bounded) opts.max_backward_slack_loss_s = 10e-12f;
    const auto cone = analysis::CriticalConeGraph::build(dv, tv, scale, opts);
    const auto& active = cone.activeEndpoints();
    check(active.size() == 1 && active.front().first == ep &&
              std::abs(active.front().second - slack) < 1e-12f,
          "Late cone lost the early-clock output endpoint");
    auto hasEdge = [&](ieco::PinId from, ieco::PinId to) {
      return std::any_of(cone.edges().begin(), cone.edges().end(), [&](const auto& edge) {
        return edge.from_idx == cone.pinIndex(from) && edge.to_idx == cone.pinIndex(to);
      });
    };
    check(hasEdge(data, out) && hasEdge(out, ep) &&
              cone.pinIndex(ck) == analysis::CriticalConeGraph::kInvalidIdx,
          "Late cone must follow E -> ECK -> dout and exclude CK");
  }
}

std::string latchDef(bool bypass) {
  std::ostringstream def;
  def << R"DEF(VERSION 5.8 ;
DESIGN latch_path ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 20000 4000 ) ;
ROW row0 core 1000 1000 N DO 90 BY 1 STEP 200 0 ;
COMPONENTS 5 ;
- FF_LAUNCH DFF + PLACED ( 2000 1000 ) N ;
- BUF_UP BUF + PLACED ( 5000 1000 ) N ;
- LAT_BOTH LAT_BOTH + PLACED ( 8000 1000 ) N ;
- BUF_SLOW )DEF" << (bypass ? "OR2" : "BUF") << R"DEF( + PLACED ( 11000 1000 ) N ;
- FF_DOWN DFF + PLACED ( 14000 1000 ) N ;
END COMPONENTS
PINS 1 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 1000 ) N ;
END PINS
NETS 5 ;
- clk ( PIN clk ) ( FF_LAUNCH CK ) ( LAT_BOTH CK ) ( FF_DOWN CK ) + USE CLOCK ;
- launch_q ( FF_LAUNCH Q ) ( BUF_UP A ) )DEF" << (bypass ? "( BUF_SLOW B ) " : "") << R"DEF(;
- up_y ( BUF_UP Y ) ( LAT_BOTH D ) ;
- latch_q ( LAT_BOTH Q ) ( BUF_SLOW A ) ;
- slow_y ( BUF_SLOW Y ) ( FF_DOWN D ) ;
END NETS
END DESIGN
)DEF";
  return def.str();
}

void testTransparentLatchEndpoints(const fs::path& root) {
  writeText(root / "cells.lef", cellLef(CellSet::kLatch));
  writeText(root / "cells.lib", liberty(true, CellSet::kLatch));
  readDesign(root, latchDef(false), "create_clock -name clk -period 1000 [get_ports clk]\n");
  IstaTimingGuard guard(root);
  ieco::EcoSession session;
  auto& dv = session.design();
  auto& tv = session.timing();
  check(dv.attachFromCurrentIdm() && tv.attachFromCurrentIsta(), "Latch iSTA attach failed");
  const auto lat_d = pin(dv, "LAT_BOTH", "D");
  const auto down_d = pin(dv, "FF_DOWN", "D");
  const auto out = pin(dv, "BUF_SLOW", "Y");
  check(tv.isStartpointPin(pin(dv, "FF_LAUNCH", "Q")) &&
            !tv.isStartpointPin(pin(dv, "LAT_BOTH", "Q")) &&
            tv.isEndpointPin(lat_d) && tv.isEndpointPin(down_d),
        "Expected a checked transparent latch without a clock launch arc");

  ieco::NetRcTree wire{dv.pinNet(out), {out, down_d}, {0.0, 40e-15}, {{0, 1, 40000.0, 0.0}}};
  tv.setNetRcTree(wire);
  tv.syncFromAuthoritativeSta();
  const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
  constexpr auto late = ieco::CornerMode::kLate;
  constexpr auto early = ieco::CornerMode::kEarly;
  auto verify = [&](const std::string& state) {
    const float local = tv.endpointWorstSlack(lat_d, late);
    const float propagated = tv.pinWorstSlack(lat_d, late);
    const float down = tv.endpointWorstSlack(down_d, late);
    check(std::isfinite(local) && local > 0 && propagated < 0 && down < 0 &&
              std::abs(propagated - down) < 1e-12f,
          state + " LAT_BOTH/D must pass setup while propagating the FF_DOWN/D violation");
    const float hold = tv.endpointWorstSlack(lat_d, early);
    const float down_hold = tv.endpointWorstSlack(down_d, early);
    check(std::isfinite(hold) && hold > 0 && down_hold < 0 &&
              std::abs(tv.pinWorstSlack(lat_d, early) - down_hold) < 1e-12f,
          state + " LAT_BOTH/D must retain its own passing hold check");
    for (bool bounded : {false, true}) {
      analysis::CriticalConeOptions opts;
      if (bounded) opts.max_backward_slack_loss_s = 10e-12f;
      const auto cone = analysis::CriticalConeGraph::build(dv, tv, scale, opts);
      const auto& active = cone.activeEndpoints();
      const auto mode = state + (bounded ? " bounded" : " BFS");
      check(active.size() == 1 && active.front().first == down_d &&
                std::abs(active.front().second - down) < 1e-12f,
            mode + " expected only FF_DOWN/D in the active cone");
      check(std::abs(cone.negTns() - tv.globalMetrics().setup_tns) < 1e-12 &&
                std::abs(cone.negTns() - down) < 1e-12,
            mode + " downstream setup violation must count once");

      // Include the passing latch as a seed to exercise both slacks on the same node.
      opts.target_slack_s = local + 1e-12f;
      const auto expanded = analysis::CriticalConeGraph::build(dv, tv, scale, opts);
      const auto& seeds = expanded.activeEndpoints();
      check(seeds.size() == 2 && seeds.back().first == lat_d &&
                std::abs(seeds.back().second - local) < 1e-12f,
            mode + " latch seed must report its own setup slack");
      const auto idx = expanded.pinIndex(lat_d);
      check(idx != analysis::CriticalConeGraph::kInvalidIdx, mode + " missing latch seed");
      const auto& node = expanded.nodes()[idx];
      check(node.is_endpoint && !node.is_neg_endpoint && node.ep_mass == 0.0 &&
                std::abs(node.ep_slack_s - local) < 1e-12f &&
                std::abs(node.slack_s - propagated) < 1e-12f,
            mode + " latch seed lost its local or propagated slack");
    }
    return down;
  };
  const float initial = verify("initial");
  wire.segments.front().resistance_ohm = 50000.0;
  tv.setNetRcTree(wire);
  tv.updateIncremental();
  const float incremental = verify("incremental");
  check(incremental < initial - 1e-12f, "Increased wire delay must worsen FF_DOWN/D setup");
  tv.syncFromAuthoritativeSta();
  check(std::abs(verify("rebuilt") - incremental) < 1e-12f, "Rebuilt and incremental slack differ");
}

std::string latchHoldLiberty(int local_hold_ps, bool hvt) {
  std::ostringstream lib;
  lib << "library(" << (hvt ? "slow" : "fast") << ") {" << kLibertyTables
      << "  leakage_power_unit : \"1nW\";\n";
  auto table = [&](const char* name, const char* model, double value) {
    lib << name << "(" << model << ") { values(\"" << value << ", " << value
        << "\", \"" << value << ", " << value << "\"); }\n";
  };
  auto arc = [&](const char* from, double delay, bool launch = false) {
    lib << "timing() { related_pin : \"" << from << "\"; "
        << (launch ? "timing_type : rising_edge;\n"
                   : "timing_type : combinational; timing_sense : positive_unate;\n");
    for (const auto* name : {"cell_rise", "cell_fall"}) table(name, "delay2", delay);
    for (const auto* name : {"rise_transition", "fall_transition"}) table(name, "delay2", 15);
    lib << "}\n";
  };
  lib << "cell(" << (hvt ? "BUF_HVT" : "BUF") << ") { area : 0.8; cell_leakage_power : "
      << (hvt ? 1 : 10) << R"LIB(;
    pin(A) { direction : input; capacitance : 0.003; }
    pin(Y) { direction : output; function : "A"; max_capacitance : 0.2;
)LIB";
  arc("A", hvt ? 50 : 30);
  lib << "} }\n";
  if (!hvt) {
    for (bool latch : {false, true}) {
      lib << (latch ? R"LIB(cell(LAT_BOTH) { latch(IQ, IQN) { enable : "CK"; data_in : "D"; })LIB"
                    : R"LIB(cell(DFF) { ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; })LIB")
          << R"LIB(
        area : 1.6;
        pin(CK) { direction : input; clock : true; }
        pin(D) { direction : input; capacitance : 0.003;
)LIB";
      for (bool hold : {false, true}) {
        lib << "timing() { related_pin : \"CK\"; timing_type : "
            << (hold ? "hold_rising" : "setup_rising") << ";\n";
        // FF_LAUNCH and BUF_UP deliver data to the latch at 45 + 30 ps.
        const int constraint = hold ? (latch ? 75 - local_hold_ps : 155) : 30;
        for (const auto* name : {"rise_constraint", "fall_constraint"}) {
          table(name, "check2", constraint);
        }
        lib << "}\n";
      }
      lib << "} pin(Q) { direction : output; function : \"IQ\";\n";
      if (latch) {
        arc("D", 20);
      } else {
        arc("CK", 45, true);
      }
      lib << "} }\n";
    }
    // Both transitions reach FF_DOWN slightly earlier via B, so its worst hold
    // paths bypass BUF_UP. The latch branch still sets the worst setup slack.
    lib << R"LIB(cell(OR2) { area : 1.0;
      pin(A) { direction : input; capacitance : 0.003; }
      pin(B) { direction : input; capacitance : 0.003; }
      pin(Y) { direction : output; function : "A + B";
)LIB";
    arc("A", 30);
    arc("B", 79.5);
    lib << "} }\n";
  }
  lib << "}\n";
  return lib.str();
}

void testTransparentLatchHoldRepair(const fs::path& root, int local_hold_ps) {
  writeText(root / "cells.lef", cellLef(CellSet::kLatchHold));
  writeText(root / "cells.lib", latchHoldLiberty(local_hold_ps, false));
  writeText(root / "hvt.lib", latchHoldLiberty(local_hold_ps, true));
  readDesign(root, latchDef(true), "create_clock -name clk -period 200 [get_ports clk]\n");
  IstaTimingGuard guard(root, true);
  ieco::EcoSession session;
  auto& dv = session.design();
  auto& tv = session.timing();
  check(dv.attachFromCurrentIdm() && tv.attachFromCurrentIsta(), "Hold latch iSTA attach failed");
  const auto lat_d = pin(dv, "LAT_BOTH", "D");
  const auto down_d = pin(dv, "FF_DOWN", "D");
  const auto up_y = pin(dv, "BUF_UP", "Y");
  const auto up = dv.pinInst(up_y);
  const auto fast = dv.instMaster(up);
  const auto slow = dv.findMaster("BUF_HVT");
  dv.setDontTouchInst(dv.pinInst(down_d), true);
  analysis::ParasiticEstimator parasitics(dv, tv);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();
  constexpr auto early = ieco::CornerMode::kEarly;
  const float local = tv.endpointWorstSlack(lat_d, early);
  const float downstream = tv.endpointWorstSlack(down_d, early);
  check(std::abs(local - local_hold_ps * 1e-12f) < 1e-12f,
        "Expected LAT_BOTH/D local hold of " + std::to_string(local_hold_ps) + " ps");
  check(std::abs(downstream + 30e-12f) < 1e-12f &&
            std::abs(tv.pinWorstSlack(lat_d, early) - downstream) < 1e-12f,
        "Expected FF_DOWN hold violation to propagate through LAT_BOTH/D");
  bool latch_path = false;
  for (const auto& path : tv.findPathEnds(early, 16)) {
    const auto& pins = path.path_pins;
    if (std::find(pins.begin(), pins.end(), up_y) == pins.end()) continue;
    check(path.endpoint_pin == lat_d, "FF_DOWN hold path must bypass BUF_UP");
    latch_path = true;
  }
  check(latch_path, "Missing hold path from BUF_UP to LAT_BOTH/D");

  opt::RepairHoldOptions opts;
  opts.allow_setup_violations = false;
  opts.hold_margin_s = 15e-12f;
  const float setup = tv.globalMetricsDetailed().raw_setup_wns;
  // A 200 ps clock leaves 45 ps of raw setup slack and a 4.5 ps cushion allowance.
  check(std::abs(setup - 45e-12f) < 1e-12f, "Expected a setup-sensitive path through BUF_UP");
  const float floor =
      setup - opt::detail::holdSafetyFloorSetupAllowance(setup, opts.setup_margin_s, true);
  const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
  legalizer::IncrementalAbacus abacus;
  check(abacus.init(dv), "Hold latch Abacus init failed");
  const auto result = opt::runRepairHold(session, parasitics, scale, &abacus, opts);
  tv.updateIncremental();
  const float after = tv.globalMetricsDetailed().raw_setup_wns;
  check(std::isfinite(after), "Missing raw setup WNS after latch hold repair");
  check(!result.hold_tiers.empty(), "Latch fixture must offer hold buffers");
  check(result.inserted_buffers == 0, "Unexpected hold buffering");
  if (local_hold_ps < 0) {
    // The same 20 ps slowdown is legal for a real hold violation.
    check(result.zero_area_swaps == 1 && dv.instMaster(up) == slow && after > 15e-12f &&
              after < floor - 1e-12f && tv.endpointWorstSlack(lat_d, early) > local + 10e-12f,
          "Expected a slower VT swap that spends more setup than cushion repair allows");
  } else {
    check(result.zero_area_swaps == 0 && dv.instMaster(up) == fast && after >= floor - 1e-12f,
          "Downstream hold violation caused an unnecessary latch swap or setup floor loss");
  }
}

void run(const fs::path& root) {
  writeText(root / "tech.lef", kTech);
  writeText(root / "cells.lef", cellLef());
  writeText(root / "cells.lib", liberty());
  testThreeStateHoldRepair(root);
  for (bool high_fanout : {false, true}) {
    ieco::EcoSession session;
    loadDesign(root, session, kDef, kSdc, high_fanout);
    auto& dv = session.design();
    auto& tv = session.timing();
    analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();
    legalizer::IncrementalAbacus abacus;
    check(abacus.init(dv), "Abacus init failed");
    analysis::LocalConeEvaluator eval(session, parasitics, &abacus);
    if (high_fanout) {
      testSpatialHfn(eval);
    } else {
      const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
      testRepairDesign(eval, scale);
      testSetup(eval, scale);
    }
  }
  {
    ieco::EcoSession session;
    loadDesign(root, session, skewDef(), kSkewSdc);
    testUsefulSkew(session);
  }
  for (bool fixed_sibling : {false, true}) {
    ieco::EcoSession session;
    loadDesign(root, session, holdSkewDef(fixed_sibling), kHoldSkewSdc);
    testHoldSkew(session, fixed_sibling);
  }
  {
    ieco::EcoSession session;
    writeText(root / "cells.lib", liberty(/*annotate_gate_clock=*/false));
    loadDesign(root, session, kRecoveryDef, kRecoverySdc);
    testRecovery(session);
  }
}

}  // namespace

int main() {
  try {
    const TempDirGuard temp;
    run(temp.root);
    testThreeStateCloning(temp.root);
    testThreeStateFusion(temp.root);
    testMacroCloning(temp.root);
    testStructuralReplay(temp.root);
    testBufferPlanReplay(temp.root);
    testBufferTreeParity(temp.root);
    testProtectedPinSwap(temp.root);
    testCompoundPinReplay(temp.root);
    testUnbufferReplay(temp.root);
    testRepeaterRemoval(temp.root);
    testEarlyOnlyClockCone(temp.root);
    testTransparentLatchEndpoints(temp.root);
    for (int hold_ps : {5, 25, -5}) testTransparentLatchHoldRepair(temp.root, hold_ps);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "pin_tristate_drv_and_icg_guards failed: " << e.what() << '\n';
    return 1;
  }
}
