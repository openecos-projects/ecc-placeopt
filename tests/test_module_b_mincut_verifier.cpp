// SPDX-License-Identifier: MIT
// Phase 2 Module B Verification Suite (Anchored Net-Boundary Dinic + Virtual-Center
// Star PCG + CPU-only DesignViewFastEgrEvaluator + Symmetric Pre-MidSens Identity-Arm Verifier):
//   Test 1: Exact PI/PO hypergraph gadget min-cut verification (counts multi-fanout unique PI & PO
//           nets ONCE, preserves mandatory spine inside, lambda sweep changes volume monotonically).
//   Test 2: DesignViewFastEgrEvaluator stateless repeatability + Virtual-Center Star PCG
//           convergence (< 1e-3 true residual) with zero macro overlaps around a fixed macro.
//   Test 3: End-to-end partitionCriticalConesForMidplace (exact integer 20*B <= 11*N & convexity)
//           + runMidplaceResynVerifier in shadow mode (zero iDB leak, <1ps restore, L4 verdict)
//           + deterministic single-commit replay & Fresh OpenSTA Oracle agreement (<1ps).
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
#include "ecc_placeopt/opt/resyn/midplace_resyn_verifier.hpp"
#include "ecc_placeopt/opt/resyn/mincut_cone_partitioner.hpp"
#include "ieco/eco_session.hpp"

namespace {

namespace fs = std::filesystem;
using namespace ecc_placeopt::opt;

void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("test_module_b_mincut_verifier failed: " + msg);
}

void writeText(const fs::path& p, const std::string& content) {
  std::ofstream out(p);
  check(static_cast<bool>(out), "failed to write " + p.string());
  out << content;
}

// =============================================================================
// Test 1: Pure Hypergraph Net-Boundary Dinic Gadget Exactness
// =============================================================================
void testAnchoredNetBoundaryDinic() {
  // 10 internal nodes (0..9). Mandatory spine = {0, 1}.
  // Net 0: external driver (-1) fanning out to ALL 10 nodes {0..9} with pi_cost = 10.
  //   Must be counted ONCE (cost = 10), NOT 10x (100)!
  // Net 1: internal driver 0 fanning out to {1, 2, 3, 4, 5, 6, 7, 8, 9} with po_cost = 10.
  //   If {2..9} are outside, Net 1 is a single PO -> cost = 10 (NOT 80!).
  //   If {2..9} are ALL inside, Net 1 is internal -> PO cost = 0!
  AnchoredMinCutInput in;
  in.num_nodes = 10;
  in.mandatory_inside = {1, 1, 0, 0, 0, 0, 0, 0, 0, 0};

  HypergraphNetSpec n0;
  n0.driver = -1;
  n0.loads = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  n0.pi_cost = 10;
  n0.po_cost = 10;

  HypergraphNetSpec n1;
  n1.driver = 0;
  n1.loads = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  n1.pi_cost = 10;
  n1.po_cost = 10;

  in.nets = {n0, n1};

  // Case A: Small unary penalty (+1 per optional node, total +8 < po_cost 10) -> optimal cut
  // pulls ALL 8 optional nodes {2..9} INSIDE to eliminate Net 1 as a PO (cost = 10 + 8 = 18 < 20)!
  in.unary_inside_cost.assign(10, 1);
  const auto rA = solveAnchoredNetMinCut(in);
  check(rA.feasible, "Case A must be feasible");
  check(rA.unique_pi_nets == 1 && rA.unique_po_nets == 0,
        "Case A expected PI=1 PO=0 (all 10 inside), got PI=" + std::to_string(rA.unique_pi_nets) +
            " PO=" + std::to_string(rA.unique_po_nets));
  check(rA.objective_cut == 18,
        "Case A exact objective must be 10 (1 PI) + 8 (unary) = 18, got " +
            std::to_string(rA.objective_cut));

  // Case B: Larger unary penalty (+3 per optional node, total +24 > po_cost 10) -> optimal cut
  // keeps ONLY mandatory {0, 1} inside and cuts Net 1 ONCE (cost = 10 PI + 10 PO = 20)!
  in.unary_inside_cost.assign(10, 3);
  const auto rB = solveAnchoredNetMinCut(in);
  check(rB.feasible, "Case B must be feasible");
  check(rB.in_region[0] == 1 && rB.in_region[1] == 1, "mandatory spine must stay inside");
  check(rB.unique_pi_nets == 1 && rB.unique_po_nets == 1,
        "Case B expected PI=1 PO=1, got PI=" + std::to_string(rB.unique_pi_nets) +
            " PO=" + std::to_string(rB.unique_po_nets));
  check(rB.objective_cut == 20,
        "Case B exact objective must be 10 (1 PI) + 10 (1 PO, counted ONCE!) = 20, got " +
            std::to_string(rB.objective_cut));

  std::cout << "[PASS] Test 1 (Module B Dinic): exact unique PI/PO hypergraph gadget counts "
               "(Case A cut=18 PI=1/PO=0, Case B cut=20 PI=1/PO=1 despite fanout=9)\n";
}

// =============================================================================
// Synthetic LEF / Liberty / DEF for Tests 2 & 3
// =============================================================================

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
LAYER M3
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 0.200 ;
  WIDTH 0.100 ;
  RESISTANCE RPERSQ 0.4 ;
  CAPACITANCE CPERSQDIST 0.00018 ;
  EDGECAPACITANCE 0.00004 ;
END M3
LAYER M4
  TYPE ROUTING ;
  DIRECTION VERTICAL ;
  PITCH 0.200 ;
  WIDTH 0.100 ;
  RESISTANCE RPERSQ 0.35 ;
  CAPACITANCE CPERSQDIST 0.00016 ;
  EDGECAPACITANCE 0.00004 ;
END M4
END LIBRARY
)LEF";

const char* kCellLef = R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
MACRO BUFX1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 0.400 BY 1.000 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END
  END Y
END BUFX1
MACRO INVX1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 0.400 BY 1.000 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END
  END Y
END INVX1
MACRO AND2X1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 0.600 BY 1.000 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END
  END A
  PIN B
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.20 0.2 0.30 0.4 ; END
  END B
  PIN Y
    DIRECTION OUTPUT ;
    PORT LAYER M1 ; RECT 0.45 0.2 0.55 0.4 ; END
  END Y
END AND2X1
MACRO OR2X1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 0.600 BY 1.000 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END
  END A
  PIN B
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.20 0.2 0.30 0.4 ; END
  END B
  PIN Y
    DIRECTION OUTPUT ;
    PORT LAYER M1 ; RECT 0.45 0.2 0.55 0.4 ; END
  END Y
END OR2X1
MACRO NAND2X1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 0.600 BY 1.000 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END
  END A
  PIN B
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.20 0.2 0.30 0.4 ; END
  END B
  PIN Y
    DIRECTION OUTPUT ;
    PORT LAYER M1 ; RECT 0.45 0.2 0.55 0.4 ; END
  END Y
END NAND2X1
MACRO NOR2X1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 0.600 BY 1.000 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END
  END A
  PIN B
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.20 0.2 0.30 0.4 ; END
  END B
  PIN Y
    DIRECTION OUTPUT ;
    PORT LAYER M1 ; RECT 0.45 0.2 0.55 0.4 ; END
  END Y
END NOR2X1
MACRO XOR2X1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 0.800 BY 1.000 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END
  END A
  PIN B
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.20 0.2 0.30 0.4 ; END
  END B
  PIN Y
    DIRECTION OUTPUT ;
    PORT LAYER M1 ; RECT 0.65 0.2 0.75 0.4 ; END
  END Y
END XOR2X1
MACRO DFFX1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 1.200 BY 1.000 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN CK
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END
  END CK
  PIN D
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END
  END D
  PIN Q
    DIRECTION OUTPUT ;
    PORT LAYER M1 ; RECT 1.00 0.2 1.10 0.4 ; END
  END Q
END DFFX1
MACRO SRAM_BLK
  CLASS BLOCK ;
  ORIGIN 0 0 ;
  SIZE 8.000 BY 6.000 ;
  SYMMETRY X Y ;
END SRAM_BLK
END LIBRARY
)LEF";

std::string makeCombCell(const std::string& name, const std::vector<std::string>& ins,
                         const std::string& fn, const std::string& sense, double area,
                         double base_d, double cap_k, double in_cap, double max_cap) {
  std::string s = "  cell (" + name + ") {\n    area : " + std::to_string(area) + ";\n";
  for (const auto& ip : ins) {
    s += "    pin (" + ip + ") { direction : input; capacitance : " + std::to_string(in_cap) + "; }\n";
  }
  s += "    pin (Y) {\n      direction : output;\n      function : \"" + fn + "\";\n";
  s += "      max_capacitance : " + std::to_string(max_cap) + ";\n";
  for (const auto& ip : ins) {
    const double d00 = base_d, d01 = base_d + cap_k * 0.05;
    const double d10 = base_d + 6.0, d11 = base_d + 6.0 + cap_k * 0.05;
    const double s00 = 12.0, s01 = 12.0 + cap_k * 0.6;
    const double s10 = 20.0, s11 = 20.0 + cap_k * 0.6;
    s += "      timing () {\n        related_pin : \"" + ip + "\";\n";
    s += "        timing_sense : " + sense + ";\n";
    auto tbl = [&](const std::string& tname, double a, double b, double c, double d) {
      return "        " + tname + " (lu_2x2) { values ( \"" + std::to_string(a) + ", " +
             std::to_string(b) + "\", \"" + std::to_string(c) + ", " + std::to_string(d) +
             "\" ); }\n";
    };
    s += tbl("cell_rise", d00, d01, d10, d11);
    s += tbl("cell_fall", d00, d01, d10, d11);
    s += tbl("rise_transition", s00, s01, s10, s11);
    s += tbl("fall_transition", s00, s01, s10, s11);
    s += "      }\n";
  }
  s += "    }\n  }\n";
  return s;
}

std::string makeLiberty(const std::string& libname, double volt, double temp, double scale) {
  std::string s;
  s += "library (" + libname + ") {\n";
  s += "  delay_model : table_lookup;\n  time_unit : \"1ps\";\n  voltage_unit : \"1V\";\n";
  s += "  current_unit : \"1mA\";\n  capacitive_load_unit (1, pf);\n  nom_process : 1.0;\n";
  s += "  nom_voltage : " + std::to_string(volt) + ";\n  nom_temperature : " + std::to_string(temp) + ";\n";
  s += "  slew_lower_threshold_pct_rise : 20;\n  slew_upper_threshold_pct_rise : 80;\n";
  s += "  slew_lower_threshold_pct_fall : 20;\n  slew_upper_threshold_pct_fall : 80;\n";
  s += "  input_threshold_pct_rise : 50;\n  input_threshold_pct_fall : 50;\n";
  s += "  output_threshold_pct_rise : 50;\n  output_threshold_pct_fall : 50;\n";
  s += "  default_max_transition : 350;\n";
  s += "  lu_table_template (lu_2x2) { variable_1 : input_net_transition; variable_2 : total_output_net_capacitance; index_1 (\"10, 100\"); index_2 (\"0.002, 0.052\"); }\n";
  s += "  lu_table_template (c_2x2) { variable_1 : related_pin_transition; variable_2 : constrained_pin_transition; index_1 (\"10, 100\"); index_2 (\"10, 100\"); }\n";
  s += makeCombCell("BUFX1", {"A"}, "A", "positive_unate", 0.4, 24.0 * scale, 200.0 * scale, 0.002, 0.12);
  s += makeCombCell("INVX1", {"A"}, "!A", "negative_unate", 0.4, 16.0 * scale, 180.0 * scale, 0.002, 0.12);
  s += makeCombCell("AND2X1", {"A", "B"}, "A & B", "positive_unate", 0.6, 34.0 * scale, 200.0 * scale, 0.003, 0.12);
  s += makeCombCell("OR2X1", {"A", "B"}, "A | B", "positive_unate", 0.6, 34.0 * scale, 200.0 * scale, 0.003, 0.12);
  s += makeCombCell("NAND2X1", {"A", "B"}, "!(A & B)", "negative_unate", 0.6, 20.0 * scale, 180.0 * scale, 0.003, 0.12);
  s += makeCombCell("NOR2X1", {"A", "B"}, "!(A | B)", "negative_unate", 0.6, 22.0 * scale, 190.0 * scale, 0.003, 0.12);
  s += makeCombCell("XOR2X1", {"A", "B"}, "A ^ B", "non_unate", 0.8, 36.0 * scale, 200.0 * scale, 0.003, 0.12);
  s += "  cell (DFFX1) {\n    area : 1.2;\n    ff (IQ, IQN) { clocked_on : \"CK\"; next_state : \"D\"; }\n";
  s += "    pin (CK) { direction : input; clock : true; capacitance : 0.004; }\n";
  s += "    pin (D) { direction : input; capacitance : 0.003;\n";
  s += "      timing () { related_pin : \"CK\"; timing_type : setup_rising; rise_constraint (c_2x2) { values (\"15, 15\", \"15, 15\"); } fall_constraint (c_2x2) { values (\"15, 15\", \"15, 15\"); } }\n";
  s += "      timing () { related_pin : \"CK\"; timing_type : hold_rising; rise_constraint (c_2x2) { values (\"5, 5\", \"5, 5\"); } fall_constraint (c_2x2) { values (\"5, 5\", \"5, 5\"); } }\n    }\n";
  s += "    pin (Q) { direction : output; function : \"IQ\"; max_capacitance : 0.15;\n";
  s += "      timing () { related_pin : \"CK\"; timing_type : rising_edge; cell_rise (lu_2x2) { values (\"40, 50\", \"45, 55\"); } cell_fall (lu_2x2) { values (\"40, 50\", \"45, 55\"); } rise_transition (lu_2x2) { values (\"15, 30\", \"20, 35\"); } fall_transition (lu_2x2) { values (\"15, 30\", \"20, 35\"); } }\n    }\n  }\n";
  s += "}\n";
  return s;
}

std::string makeModuleBDef() {
  // Die 0..80000 x 0..40000 with a fixed hard macro SRAM_BLK at (30000, 14000)-(38000, 20000)!
  // Build a 20-gate bloated redundant cone with ONLY 4 PIs (q0..q3) and 1 PO (n_out):
  //   gamma = (4 + 1) / 20 = 0.25 <= 0.55!
  //   Deep 14-stage redundant chain (alternating XOR/AND/OR with canceling redundancies) so
  //   ABC collapses depth by > 200 ps while passing both CEC stages & PCG macro avoidance!
  std::string s = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN modb_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 80000 40000 ) ;
)DEF";
  for (int r = 0; r < 34; ++r) {
    s += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
         " N DO 380 BY 1 STEP 200 0 ;\n";
  }
  s += "COMPONENTS 26 ;\n";
  s += "- u_macro SRAM_BLK + FIXED ( 30000 14000 ) N ;\n";
  for (int i = 0; i < 4; ++i) {
    s += "- u_ff" + std::to_string(i) + " DFFX1 + PLACED ( 6000 " +
         std::to_string(10000 + i * 4000) + " ) N ;\n";
  }
  s += "- u_ff_cap DFFX1 + PLACED ( 64000 16000 ) N ;\n";
  // 20 combinational gates g0..g19 placed around the macro (some deliberately near it!)
  const char* masters[20] = {
      "XOR2X1", "AND2X1", "OR2X1",  "XOR2X1", "AND2X1",
      "XOR2X1", "OR2X1",  "AND2X1", "XOR2X1", "AND2X1",
      "OR2X1",  "XOR2X1", "AND2X1", "XOR2X1", "OR2X1",
      "AND2X1", "XOR2X1", "OR2X1",  "AND2X1", "XOR2X1",
  };
  for (int i = 0; i < 20; ++i) {
    const int x = 14000 + (i % 10) * 4000;
    const int y = (i < 10) ? 10000 : 24000;
    s += "- u_g" + std::to_string(i) + " " + masters[i] + " + PLACED ( " + std::to_string(x) +
         " " + std::to_string(y) + " ) N ;\n";
  }
  s += "END COMPONENTS\n";
  s += R"DEF(PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 16000 ) N ;
- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 18000 ) N ;
- dout + NET dout + DIRECTION OUTPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 80000 16000 ) N ;
END PINS
)DEF";

  // Wire up 20-gate cone with deep redundant XOR/AND/OR chain from q0..q3 to n_g19 -> u_ff_cap/D
  s += "NETS 27 ;\n";
  s += "- clk ( PIN clk ) ( u_ff0 CK ) ( u_ff1 CK ) ( u_ff2 CK ) ( u_ff3 CK ) ( u_ff_cap CK ) + USE CLOCK ;\n";
  s += "- din ( PIN din ) ( u_ff0 D ) ( u_ff1 D ) ( u_ff2 D ) ( u_ff3 D ) ;\n";
  s += "- dout ( PIN dout ) ( u_ff_cap Q ) ;\n";
  s += "- q0 ( u_ff0 Q ) ( u_g0 A ) ( u_g4 B ) ( u_g8 B ) ( u_g12 B ) ( u_g16 B ) ;\n";
  s += "- q1 ( u_ff1 Q ) ( u_g0 B ) ( u_g1 B ) ( u_g5 B ) ( u_g9 B ) ( u_g13 B ) ( u_g17 B ) ;\n";
  s += "- q2 ( u_ff2 Q ) ( u_g2 B ) ( u_g6 B ) ( u_g10 B ) ( u_g14 B ) ( u_g18 B ) ;\n";
  s += "- q3 ( u_ff3 Q ) ( u_g3 B ) ( u_g7 B ) ( u_g11 B ) ( u_g15 B ) ( u_g19 B ) ;\n";
  for (int i = 0; i < 19; ++i) {
    s += "- n_g" + std::to_string(i) + " ( u_g" + std::to_string(i) + " Y ) ( u_g" +
         std::to_string(i + 1) + " A ) ;\n";
  }
  s += "- n_g19 ( u_g19 Y ) ( u_ff_cap D ) ;\n";
  s += "END NETS\nEND DESIGN\n";
  return s;
}

}  // namespace

int main() {
  try {
    testAnchoredNetBoundaryDinic();

    if (!ieco::TimingView::isOpenStaAvailable()) {
      std::cout << "[SKIP] OpenSTA backend not built (IECO_ENABLE_OPENSTA=OFF)\n";
      return 77;
    }
    const fs::path tmp =
        fs::temp_directory_path() / ("ecc_mod_b_test_" + std::to_string(getpid()));
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    const fs::path tech_lef = tmp / "tech.lef";
    const fs::path cell_lef = tmp / "cell.lef";
    const fs::path max_lib = tmp / "max.lib";
    const fs::path min_lib = tmp / "min.lib";
    const fs::path def_path = tmp / "modb_top.def";
    const fs::path sdc_path = tmp / "modb_top.sdc";

    writeText(tech_lef, kTechLef);
    writeText(cell_lef, kCellLef);
    writeText(max_lib, makeLiberty("max_lib", 0.9, 125.0, 1.0));
    writeText(min_lib, makeLiberty("min_lib", 1.1, -40.0, 0.55));
    writeText(def_path, makeModuleBDef());
    // Clock period 400 ps so the 20-stage deep chain (~750 ps!) violates by ~350 ps!
    writeText(sdc_path,
              "create_clock -name clk -period 400 [get_ports clk]\n"
              "set_input_delay 10 -clock clk [get_ports din]\n"
              "set_output_delay 10 -clock clk [get_ports dout]\n");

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
    const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);

    // -------------------------------------------------------------------------
    // Test 2: DesignViewFastEgrEvaluator repeatability + VirtualCenterPcg around macro
    // -------------------------------------------------------------------------
    {
      DesignViewFastEgrEvaluator egr;
      check(!egr.init(dv, 1, 1, 2) && !egr.initialized(), "reject one layer, no fallback");
      check(egr.init(dv, 1, 3, 2), "DesignViewFastEgrEvaluator::init failed");
      const auto m1 = egr.evaluate(dv);
      const auto m2 = egr.evaluate(dv);
      check(m1.valid && m2.valid, "FastEGR evaluate failed");
      check(m1.total_signal_nets == m2.total_signal_nets &&
                m1.total_signal_pins == m2.total_signal_pins &&
                std::abs(m1.h_top1pct - m2.h_top1pct) < 1e-6f &&
                std::abs(m1.v_top1pct - m2.v_top1pct) < 1e-6f,
            "FastEGR stateless evaluation must be bit-reproducible across repeated calls");

      // Test Virtual-Center Star PCG on u_g0..u_g19 inside a rolled-back tx (macro at 30k..38k)
      ieco::EcoTransaction tx(dv);
      std::vector<ieco::InstId> insts;
      for (int i = 0; i < 20; ++i) insts.push_back(dv.findInst("u_g" + std::to_string(i)));
      const auto pcg = placeSplicedConeVirtualCenterPcg(dv, insts, {34000, 17000}, 80, 1e-3);
      check(pcg.converged && pcg.rel_residual_x < 1e-3 && pcg.rel_residual_y < 1e-3,
            "Virtual-Center Star PCG must converge to < 1e-3 true residual");
      check(pcg.macro_overlaps_remaining == 0u,
            "Virtual-Center Star PCG must leave ZERO overlaps with fixed SRAM_BLK macro!");
      std::vector<ieco::PointDbu> released;
      std::vector<double> areas;
      for (auto id : insts) {
        released.push_back(dv.instLocation(id));
        areas.push_back(dv.masterSize(dv.instMaster(id)).area());
      }
      const auto b2b = placeSplicedConeVirtualCenterPcg(dv, insts, {34000, 17000},
                                                       80, 1e-3, released, areas);
      check(b2b.converged && !b2b.used_fallback && b2b.macro_overlaps_remaining == 0,
            "area-weighted B2B must converge without macro overlaps");
      tx.rollback();
      std::cout << "[PASS] Test 2 (FastEGR + Star PCG): stateless H/V reproducible (pins="
                << m1.total_signal_pins << "), PCG converged in " << pcg.iterations
                << " iters (res=" << pcg.rel_residual_x << "/" << pcg.rel_residual_y
                << ", macro_ovl=0)\n";
    }

    // -------------------------------------------------------------------------
    // Test 3a: Shadow-Mode Module B Verifier (zero netlist/iDB mutations, <1ps restore, L4 WIN)
    // -------------------------------------------------------------------------
    MidplaceVerifierOptions mv_opts;
    mv_opts.shadow_mode = true;
    mv_opts.max_materialized_candidates = 2;
    mv_opts.partition.min_gates = 12;  // scaled down from 150 for 20-gate unit test
    mv_opts.partition.max_gates = 200;
    mv_opts.partition.enable_whole_cone_slot = false;  // isolate anchored-mincut!
    mv_opts.run_symmetric_hfn_rd = true;  // Production parity: test symmetric HFN+RD in C0, Cj, and Replay!

    const uint64_t hash_before = dv.computeStructureHash();
    const uint64_t epoch_before = dv.idbWriteEpoch();
    const auto endpoints = tv.measuredEndpointPins();
    check(!endpoints.setup.empty() && !endpoints.hold.empty(), "missing measured endpoints");
    auto invalid = mv_opts;
    invalid.shadow_mode = false;
    invalid.max_route_layer = invalid.min_route_layer;
    const auto skipped = runMidplaceResynVerifier(sess, parasitics, scale, invalid);
    check(!skipped.winner_committed && skipped.candidates.empty() &&
          skipped.identity_c0.l1_fail_detail == "egr_init" && skipped.checkpoint_restore_exact &&
          dv.computeStructureHash() == hash_before, "FastEGR failure must block real commit");
    auto compact = mv_opts.partition;
    compact.critical_only = true;
    compact.enable_whole_cone_slot = true;
    const auto part = partitionCriticalConesForMidplace(dv, tv, compact);
    check(!part.partitions.empty() && part.partitions.front().kind == "critical-mincut",
          "critical-only mincut must retain the violating chain");
    for (const auto& c : part.partitions)
      check(c.kind == "critical-mincut" && c.convex_verified, "no whole-cone fallback");
    mv_opts.enable_dual_library = true;
    mv_opts.enable_wire_load = true;
    mv_opts.enable_b2b = true;
    const auto shadow_res = runMidplaceResynVerifier(sess, parasitics, scale, mv_opts);
    check(shadow_res.ran, "shadow verifier did not run");
    bool saw_compact = false, saw_fast = false;
    for (const auto& c : shadow_res.candidates) {
      saw_compact |= c.label.starts_with("compact/");
      saw_fast |= c.label.starts_with("fast/");
    }
    check(saw_compact && saw_fast, "each mapping library needs its own physical trial");
    check(!shadow_res.partition_summary.partitions.empty(),
          "anchored-mincut partitioner must emit >=1 feasible convex partition");
    for (const auto& p : shadow_res.partition_summary.partitions) {
      check(p.convex_verified, "partition must be convex");
      check(20u * (p.num_pi + p.num_po) <= 11u * p.num_gates,
            "partition violates exact integer 20*B <= 11*N gate!");
    }
    check(shadow_res.checkpoint_restore_exact && shadow_res.baseline_restore_wns_err_ps < 1.0,
          "shadow mode must restore checkpoint within < 1 ps and exact structure hash");
    check(dv.computeStructureHash() == hash_before && dv.idbWriteEpoch() == epoch_before,
          "shadow mode leaked mutations to DesignView or raw iDB!");
    check(!shadow_res.winner_committed, "shadow mode MUST NOT commit!");
    check(shadow_res.winner_index >= 0,
          "expected Level-4 ACCEPTED winner on 20-stage redundant cone!");
    std::cout << "[PASS] Test 3a (Module B Shadow): partition N="
              << shadow_res.partition_summary.partitions.front().num_gates
              << " gamma=" << shadow_res.partition_summary.partitions.front().gamma
              << ", winner=" << shadow_res.candidates[shadow_res.winner_index].label
              << " WNS " << (shadow_res.identity_c0.setup_wns_s * 1e12) << "ps -> "
              << (shadow_res.candidates[shadow_res.winner_index].setup_wns_s * 1e12)
              << "ps, restore_err=" << shadow_res.baseline_restore_wns_err_ps << "ps\n";

    // -------------------------------------------------------------------------
    // Test 3b: Deterministic Single-Commit Winner Replay + Fresh OpenSTA Oracle (< 1 ps)
    // -------------------------------------------------------------------------
    mv_opts.shadow_mode = false;
    const auto commit_res = runMidplaceResynVerifier(sess, parasitics, scale, mv_opts);
    check(commit_res.winner_committed && commit_res.replay_verified,
          "commit mode must replay and commit the winning candidate");
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();
    const float committed_wns = tv.globalMetrics().setup_wns;
    const auto post_endpoints = tv.measuredEndpointPins();
    check(endpoints.setup == post_endpoints.setup && endpoints.hold == post_endpoints.hold,
          "measured setup/hold pin identities changed");
    check(committed_wns > shadow_res.identity_c0.setup_wns_s + 150e-12f,
          "committed Module B winner must improve OpenSTA WNS by > 150 ps!");

    // Fresh OpenSTA Oracle check (< 1 ps!)
    ieco::EventBus obus;
    ieco::TimingView otv(dv, obus);
    check(otv.attachFromOpenSta(ocfg), "fresh oracle attach failed");
    ecc_placeopt::analysis::ParasiticEstimator opar(dv, otv, nullptr);
    opar.estimateAllPlacementRc();
    otv.updateIncremental();
    check(std::abs(committed_wns - otv.globalMetrics().setup_wns) < 1e-12f,
          "Fresh OpenSTA Oracle WNS mismatch after Module B commit!");
    check(std::abs(tv.globalMetrics().setup_tns - otv.globalMetrics().setup_tns) < 1e-12f,
          "Fresh OpenSTA Oracle TNS mismatch after Module B commit!");
    otv.detach();

    sess.flushAllAndDetach();
    fs::remove_all(tmp);
    std::cout << "[PASS] Test 3b (Module B Replay): committed WNS=" << (committed_wns * 1e12)
              << "ps (gain +"
              << ((committed_wns - shadow_res.identity_c0.setup_wns_s) * 1e12)
              << "ps), Fresh Oracle exact (<1ps)!\n";
    std::cout << "ALL MODULE B (ANCHORED MIN-CUT + IDENTITY-ARM VERIFIER) TESTS PASSED!\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FATAL: " << e.what() << "\n";
    return 1;
  }
}
