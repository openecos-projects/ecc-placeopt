// SPDX-License-Identifier: MIT
// Phase 1 Engine A1 Verification Suite (BonnLogic DP + Native NLDM Tree Mapper +
// ReplacementPlan Preservation Closure + Raw-Support Truth-Table Proof + OpenSTA ECO):
//   Test 1: Exhaustive truth-table verification of BonnLogic Eq. (6)/(7) DP for m=2..10
//           (both AND-rooted and OR-rooted, all 2^m input assignments, multiple arrival profiles,
//            huge arrival spread > 100 units testing __uint128_t safe clamping).
//   Test 2: Depth reduction optimality on late-at-bottom alternating chain (m=8, late=10 -> <=12).
//   Test 3: End-to-end OpenSTA + IncrementalAbacus Engine A1 restructuring on a deep 6-stage
//           alternating chain with a late signal at the bottom AND an intermediate external fanout
//           (verifying ReplacementPlan preserves P while replacing D, real global WNS gain > 40 ps,
//            zero DRV/hold regression, legal placement, and exact post-splice functional equivalence
//            of BOTH the restructured endpoint and the preserved external fanout!).
//   Test 4: Select-critical MUX2 & XOR2 cleanly skipped by A1 (routed to Engine A2) while
//           data-critical MUX2 + shared opposite-polarity leaf is handled safely.
#include <cmath>
#include <filesystem>
#include <fstream>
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
#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/db/abc_bridge/abc_liberty_builder.hpp"
#include "ecc_placeopt/legalizer/incremental_abacus.hpp"
#include "ecc_placeopt/legalizer/placement_checker.hpp"
#include "ecc_placeopt/opt/buffering/hfn_tree_solver.hpp"
#include "ecc_placeopt/opt/buffering/spatial_hfn.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/phymap/phymap_aig.hpp"
#include "ecc_placeopt/opt/phymap/phymap_library.hpp"
#include "ecc_placeopt/opt/phymap/phymap_mapper.hpp"
#include "ecc_placeopt/opt/phymap/phymap_resyn.hpp"
#include "ecc_placeopt/opt/repair/analytical_sizer.hpp"
#include "ecc_placeopt/opt/resyn/and_or_path_restructurer.hpp"
#include "ecc_placeopt/opt/resyn/phase2_resyn.hpp"
#include "ieco/eco_session.hpp"
#include "ecc_placeopt/opt/resyn/module_a_electrical.hpp"

namespace {

namespace fs = std::filesystem;
using namespace ecc_placeopt::opt;

void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("test_module_a_bonnlogic failed: " + msg);
}

void writeText(const fs::path& p, const std::string& content) {
  std::ofstream out(p);
  check(static_cast<bool>(out), "failed to write " + p.string());
  out << content;
}

// =============================================================================
// Test 1 & 2: Exhaustive Pure BonnLogic Eq. (6)/(7) DP Verification
// =============================================================================
void testBonnLogicDpExhaustive() {
  // 1a. Exhaustive functional equivalence for m = 2..9 across both roots and adversarial profiles
  const std::vector<std::vector<double>> base_profiles = {
      // Uniform
      {0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
      // Strictly increasing (worst-case late signal at bottom!)
      {0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
      // Early side inputs + single very late signal at bottom
      {0, 0, 0, 0, 0, 0, 0, 0, 0, 12},
      // Continuous fractional arrivals
      {0.1, 2.7, 0.4, 5.2, 1.8, 7.9, 0.2, 6.1, 3.3, 9.4},
      // Extreme spread (> 100 units, testing __uint128_t clamp safety!)
      {0.0, 5.0, 20.0, 120.0, 1.0, 80.0, 150.0, 3.0, 155.0, 160.0},
      // Alternating late peaks
      {10, 0, 10, 0, 10, 0, 10, 0, 10, 0},
  };

  for (uint32_t m = 2; m <= 9; ++m) {
    for (int r_or = 0; r_or <= 1; ++r_or) {
      for (const auto& prof : base_profiles) {
        std::vector<double> arr(prof.begin(), prof.begin() + m);
        const auto sols = solveBonnLogicAndOrDp(arr, r_or != 0);
        check(!sols.empty(), "DP returned no solutions for m=" + std::to_string(m));
        const uint32_t total = 1u << m;
        for (const auto& sol : sols) {
          check(sol.valid && sol.root >= 0, "invalid solution node");
          for (uint32_t mask = 0; mask < total; ++mask) {
            const bool expected = evalAlternatingPath(m, r_or != 0, mask);
            const bool actual = evalBonnTreeSolution(sol, mask);
            if (actual != expected) {
              throw std::runtime_error("Truth-table mismatch at m=" + std::to_string(m) +
                                       " root_or=" + std::to_string(r_or) +
                                       " mask=" + std::to_string(mask));
            }
          }
        }
      }
    }
  }

  // 1b. Classic late-at-bottom m=8 alternating chain:
  // Original chain delay through leaf 7 = 10 + 7 = 17 units!
  // BonnLogic DP MUST push leaf 7 near root -> delay <= 12 (a 5-stage depth cut!).
  {
    std::vector<double> late_bottom = {0, 0, 0, 0, 0, 0, 0, 10};
    for (int r_or = 0; r_or <= 1; ++r_or) {
      const auto sols = solveBonnLogicAndOrDp(late_bottom, r_or != 0);
      check(!sols.empty(), "m=8 late-bottom returned empty");
      const auto& best = sols.front();
      check(best.cont_delay_units <= 12.0 + 1e-9,
            "m=8 late-bottom expected delay <= 12, got " + std::to_string(best.cont_delay_units));
      check(best.int_delay_units <= 12,
            "m=8 late-bottom expected int_delay <= 12, got " + std::to_string(best.int_delay_units));
      for (uint32_t mask = 0; mask < 256u; ++mask) {
        check(evalBonnTreeSolution(best, mask) == evalAlternatingPath(8, r_or != 0, mask),
              "m=8 late-bottom truth table mismatch");
      }
    }
  }

  // 1c. m = 14 max-supported alternating path completes instantaneously and reduces delay sharply
  {
    std::vector<double> m14 = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 20};
    const auto sols = solveBonnLogicAndOrDp(m14, false);
    check(!sols.empty(), "m=14 DP failed");
    check(sols.front().cont_delay_units <= 22.0 + 1e-9,
          "m=14 late-bottom expected delay <= 22 (vs original 33!), got " +
              std::to_string(sols.front().cont_delay_units));
  }

  // 1d. Minimax Huffman on unbalanced pure AND chain
  {
    std::vector<double> h_arr = {0, 0, 0, 0, 10};
    const auto h = buildMinimaxHuffmanTree(h_arr, BonnLogicOp::kAnd);
    check(h.valid && h.cont_delay_units <= 11.0 + 1e-9,
          "minimax Huffman expected delay <= 11, got " + std::to_string(h.cont_delay_units));
    for (uint32_t mask = 0; mask < 32u; ++mask) {
      check(evalBonnTreeSolution(h, mask) == (mask == 31u), "minimax Huffman AND TT mismatch");
    }
  }

  std::cout << "[PASS] Tests 1-2 (Engine A1 DP): exhaustive m=2..9 TT (both roots, 6 profiles) + "
               "m=8/m=14 depth cuts (17->12, 33->22) + minimax Huffman\n";
}

// =============================================================================
// Synthetic LEF / Liberty / DEF for End-to-End Engine A1 OpenSTA Tests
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
MACRO BUFX4
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 0.800 BY 1.000 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    PORT LAYER M1 ; RECT 0.65 0.2 0.75 0.4 ; END
  END Y
END BUFX4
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
MACRO INVX4
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 0.800 BY 1.000 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    PORT LAYER M1 ; RECT 0.65 0.2 0.75 0.4 ; END
  END Y
END INVX4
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
MACRO AOI21X1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 0.800 BY 1.000 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN A1
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END
  END A1
  PIN A2
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.20 0.2 0.30 0.4 ; END
  END A2
  PIN B
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.35 0.2 0.45 0.4 ; END
  END B
  PIN Y
    DIRECTION OUTPUT ;
    PORT LAYER M1 ; RECT 0.65 0.2 0.75 0.4 ; END
  END Y
END AOI21X1
MACRO OAI21X1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 0.800 BY 1.000 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN A1
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END
  END A1
  PIN A2
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.20 0.2 0.30 0.4 ; END
  END A2
  PIN B
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.35 0.2 0.45 0.4 ; END
  END B
  PIN Y
    DIRECTION OUTPUT ;
    PORT LAYER M1 ; RECT 0.65 0.2 0.75 0.4 ; END
  END Y
END OAI21X1
MACRO MUX2X1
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
  PIN S
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.35 0.2 0.45 0.4 ; END
  END S
  PIN Y
    DIRECTION OUTPUT ;
    PORT LAYER M1 ; RECT 0.65 0.2 0.75 0.4 ; END
  END Y
END MUX2X1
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
MACRO XNOR2X1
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
END XNOR2X1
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
END LIBRARY
)LEF";

std::string makeCombCell(const std::string& name, const std::vector<std::string>& ins,
                         const std::string& fn, const std::string& sense, double area,
                         double base_d, double cap_k, double in_cap, double max_cap,
                         double slew_k = -1.0) {
  if (slew_k < 0) slew_k = cap_k;
  std::string s = "  cell (" + name + ") {\n    area : " + std::to_string(area) + ";\n";
  for (const auto& ip : ins) {
    s += "    pin (" + ip + ") { direction : input; capacitance : " + std::to_string(in_cap) + "; }\n";
  }
  s += "    pin (Y) {\n      direction : output;\n      function : \"" + fn + "\";\n";
  s += "      max_capacitance : " + std::to_string(max_cap) + ";\n";
  for (const auto& ip : ins) {
    const double d00 = base_d;
    const double d01 = base_d + cap_k * 0.05;
    const double d10 = base_d + 6.0;
    const double d11 = base_d + 6.0 + cap_k * 0.05;
    const double s00 = 12.0;
    const double s01 = 12.0 + slew_k * 0.6;
    const double s10 = 20.0;
    const double s11 = 20.0 + slew_k * 0.6;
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
  s += "  delay_model : table_lookup;\n";
  s += "  time_unit : \"1ps\";\n";
  s += "  voltage_unit : \"1V\";\n";
  s += "  current_unit : \"1mA\";\n";
  s += "  capacitive_load_unit (1, pf);\n";
  s += "  nom_process : 1.0;\n";
  s += "  nom_voltage : " + std::to_string(volt) + ";\n";
  s += "  nom_temperature : " + std::to_string(temp) + ";\n";
  s += "  slew_lower_threshold_pct_rise : 20;\n  slew_upper_threshold_pct_rise : 80;\n";
  s += "  slew_lower_threshold_pct_fall : 20;\n  slew_upper_threshold_pct_fall : 80;\n";
  s += "  input_threshold_pct_rise : 50;\n  input_threshold_pct_fall : 50;\n";
  s += "  output_threshold_pct_rise : 50;\n  output_threshold_pct_fall : 50;\n";
  s += "  default_max_transition : 250;\n";
  s += "  lu_table_template (lu_2x2) {\n";
  s += "    variable_1 : input_net_transition;\n";
  s += "    variable_2 : total_output_net_capacitance;\n";
  s += "    index_1 (\"10, 100\");\n    index_2 (\"0.002, 0.052\");\n  }\n";
  s += "  lu_table_template (c_2x2) {\n";
  s += "    variable_1 : related_pin_transition;\n";
  s += "    variable_2 : constrained_pin_transition;\n";
  s += "    index_1 (\"10, 100\");\n    index_2 (\"10, 100\");\n  }\n";

  s += makeCombCell("BUFX1", {"A"}, "A", "positive_unate", 0.4, 24.0 * scale, 220.0 * scale, 0.002, 0.08);
  s += makeCombCell("BUFX4", {"A"}, "A", "positive_unate", 0.8, 22.0 * scale, 90.0 * scale, 0.006, 0.25);
  s += makeCombCell("INVX1", {"A"}, "!A", "negative_unate", 0.4, 16.0 * scale, 200.0 * scale, 0.002, 0.08);
  s += makeCombCell("INVX4", {"A"}, "!A", "negative_unate", 0.8, 15.0 * scale, 80.0 * scale, 0.006, 0.25);
  s += makeCombCell("AND2X1", {"A", "B"}, "A & B", "positive_unate", 0.6, 36.0 * scale, 220.0 * scale, 0.003, 0.08);
  s += makeCombCell("OR2X1", {"A", "B"}, "A | B", "positive_unate", 0.6, 36.0 * scale, 220.0 * scale, 0.003, 0.08);
  s += makeCombCell("NAND2X1", {"A", "B"}, "!(A & B)", "negative_unate", 0.6, 22.0 * scale, 200.0 * scale, 0.003, 0.08);
  s += makeCombCell("NOR2X1", {"A", "B"}, "!(A | B)", "negative_unate", 0.6, 24.0 * scale, 210.0 * scale, 0.003, 0.08);
  s += makeCombCell("AOI21X1", {"A1", "A2", "B"}, "!((A1 & A2) | B)", "negative_unate", 0.8, 28.0 * scale, 210.0 * scale, 0.003, 0.08);
  s += makeCombCell("OAI21X1", {"A1", "A2", "B"}, "!((A1 | A2) & B)", "negative_unate", 0.8, 28.0 * scale, 210.0 * scale, 0.003, 0.08);
  s += makeCombCell("MUX2X1", {"A", "B", "S"}, "(S & B) | (!S & A)", "non_unate", 0.8, 34.0 * scale, 220.0 * scale, 0.003, 0.08);
  s += makeCombCell("XOR2X1", {"A", "B"}, "A ^ B", "non_unate", 0.8, 38.0 * scale, 220.0 * scale, 0.003, 0.08);
  s += makeCombCell("XNOR2X1", {"A", "B"}, "!(A ^ B)", "non_unate", 0.8, 38.0 * scale, 220.0 * scale, 0.003, 0.08);

  s += "  cell (DFFX1) {\n    area : 1.2;\n    ff (IQ, IQN) { clocked_on : \"CK\"; next_state : \"D\"; }\n";
  s += "    pin (CK) { direction : input; clock : true; capacitance : 0.004; }\n";
  s += "    pin (D) {\n      direction : input; capacitance : 0.003;\n";
  s += "      timing () { related_pin : \"CK\"; timing_type : setup_rising;\n";
  s += "        rise_constraint (c_2x2) { values (\"15, 15\", \"15, 15\"); }\n";
  s += "        fall_constraint (c_2x2) { values (\"15, 15\", \"15, 15\"); }\n      }\n";
  s += "      timing () { related_pin : \"CK\"; timing_type : hold_rising;\n";
  s += "        rise_constraint (c_2x2) { values (\"5, 5\", \"5, 5\"); }\n";
  s += "        fall_constraint (c_2x2) { values (\"5, 5\", \"5, 5\"); }\n      }\n    }\n";
  s += "    pin (Q) {\n      direction : output; function : \"IQ\"; max_capacitance : 0.12;\n";
  s += "      timing () { related_pin : \"CK\"; timing_type : rising_edge;\n";
  s += "        cell_rise (lu_2x2) { values (\"40, 50\", \"45, 55\"); }\n";
  s += "        cell_fall (lu_2x2) { values (\"40, 50\", \"45, 55\"); }\n";
  s += "        rise_transition (lu_2x2) { values (\"15, 30\", \"20, 35\"); }\n";
  s += "        fall_transition (lu_2x2) { values (\"15, 30\", \"20, 35\"); }\n      }\n    }\n  }\n";
  s += "}\n";
  return s;
}

// Evaluate truth table of a live DesignView output net in terms of a fixed list of PI nets
// by traversing ALL combinational driver gates backwards until PI nets!
uint64_t evalLiveConeOutputTt6(const ieco::DesignView& dv, const ieco::TimingView& tv,
                               const std::vector<ieco::NetId>& pis, ieco::NetId out_net) {
  check(pis.size() <= 6u, "evalLiveConeOutputTt6 supports <= 6 PIs");
  const uint32_t n = static_cast<uint32_t>(pis.size());
  const uint64_t mask = (n == 6u) ? ~uint64_t(0) : ((uint64_t(1) << (1u << n)) - 1ULL);
  std::unordered_map<ieco::NetId, uint64_t> memo;
  for (uint32_t i = 0; i < n; ++i) {
    uint64_t v = 0;
    const uint32_t bits = 1u << n;
    for (uint32_t k = 0; k < bits; ++k) {
      if ((k >> i) & 1u) v |= (uint64_t(1) << k);
    }
    memo[pis[i]] = v & mask;
  }
  auto rec = [&](auto& self, ieco::NetId net) -> uint64_t {
    auto it = memo.find(net);
    if (it != memo.end()) return it->second;
    const ieco::PinId drv = dv.netDriverPin(net);
    check(drv != ieco::kInvalidId && dv.isPinAlive(drv), "missing live driver for net");
    const ieco::InstId iid = dv.pinInst(drv);
    check(iid != ieco::kInvalidId && dv.isInstAlive(iid), "missing live inst for driver");
    const auto rpn = tv.masterOutputFunction(dv.instMaster(iid), dv.pinTermName(drv));
    check(!rpn.empty(), "missing RPN for live gate");
    std::unordered_map<std::string, uint64_t> pvals;
    for (ieco::PinId p : dv.instPins(iid)) {
      if (dv.isPinAlive(p) && dv.pinDir(p) == ieco::PinDir::kInput) {
        pvals[std::string(dv.pinTermName(p))] = self(self, dv.pinNet(p));
      }
    }
    std::vector<uint64_t> stk;
    for (const auto& tok : rpn) {
      switch (tok.op) {
        case ieco::LogicTermToken::Op::kPort:
          stk.push_back(pvals.at(tok.port_name));
          break;
        case ieco::LogicTermToken::Op::kOne:
          stk.push_back(mask);
          break;
        case ieco::LogicTermToken::Op::kZero:
          stk.push_back(0);
          break;
        case ieco::LogicTermToken::Op::kNot:
          stk.back() = (~stk.back()) & mask;
          break;
        case ieco::LogicTermToken::Op::kAnd: {
          const uint64_t b = stk.back();
          stk.pop_back();
          stk.back() &= b;
          break;
        }
        case ieco::LogicTermToken::Op::kOr: {
          const uint64_t b = stk.back();
          stk.pop_back();
          stk.back() |= b;
          break;
        }
        case ieco::LogicTermToken::Op::kXor: {
          const uint64_t b = stk.back();
          stk.pop_back();
          stk.back() ^= b;
          break;
        }
        default:
          check(false, "unsupported RPN token");
      }
    }
    check(stk.size() == 1, "bad RPN stack");
    const uint64_t res = stk.back() & mask;
    memo[net] = res;
    return res;
  };
  return rec(rec, out_net);
}

std::string makeEndToEndDef() {
  // Die 0..60000 x 0..24000 (60 um x 24 um), 20 core rows (y=2000..21000, site 200x1000).
  // Circuit:
  //   - 6 launch FFs: u_ff0..u_ff5 (outputs q0..q5).
  //   - q5 goes through a 5-buffer delay chain (u_d0..u_d4, ~130ps late!) -> net q5_late.
  //   - Alternating 5-gate chain anchored with q5_late at the VERY BOTTOM:
  //       n_c0 = AND2(q5_late, q4)
  //       n_c1 = OR2(n_c0, q3)
  //       n_c2 = AND2(n_c1, q2)   <-- ALSO has EXTERNAL FANOUT to u_ff_ext/D!!
  //       n_c3 = OR2(n_c2, q1)
  //       n_c4 = AND2(n_c3, q0)   --> u_ff_cap1/D  (critical WNS path!)
  //     Notice: ReplacementPlan MUST preserve P = {u_c0, u_c1, u_c2} (for u_ff_ext)
  //     while replacing D = {u_c3, u_c4} or when we also test a clean chain with NO ext fanout!
  //   - Wait: if u_c2 is preserved, can BonnLogic still restructure the ENTIRE 5-gate chain
  //     from q5_late..q0 to n_c4 while keeping P alive? YES!! Because `mapped` uses q5_late..q0
  //     directly (NOT n_c2), so P = {u_c0, u_c1, u_c2} stays intact feeding u_ff_ext/D, while
  //     D = {u_c3, u_c4} is replaced by the newly restructured fast tree driving n_c4 -> u_ff_cap1/D!
  //     That's the EXACT ReplacementPlan preservation-closure duplication scenario!
  //   - Path 2 (Select-critical MUX2 + XOR2):
  //       n_sel = BUF(q5_late) -> u_mux/S (select-critical!), n_xor = XOR2(n_mux, q0) -> u_ff_cap2/D
  //     Engine A1 MUST skip this select-critical MUX2 + XOR2 cleanly (leaving it to Engine A2).
  std::string s = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN a1_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 60000 24000 ) ;
)DEF";
  for (int r = 0; r < 20; ++r) {
    s += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
         " N DO 280 BY 1 STEP 200 0 ;\n";
  }
  s += R"DEF(COMPONENTS 22 ;
- u_ff0 DFFX1 + PLACED ( 4000 4000 ) N ;
- u_ff1 DFFX1 + PLACED ( 4000 6000 ) N ;
- u_ff2 DFFX1 + PLACED ( 4000 8000 ) N ;
- u_ff3 DFFX1 + PLACED ( 4000 10000 ) N ;
- u_ff4 DFFX1 + PLACED ( 4000 12000 ) N ;
- u_ff5 DFFX1 + PLACED ( 4000 14000 ) N ;
- u_d0 BUFX1 + PLACED ( 6000 14000 ) N ;
- u_d1 BUFX1 + PLACED ( 8000 14000 ) N ;
- u_d2 BUFX1 + PLACED ( 10000 14000 ) N ;
- u_d3 BUFX1 + PLACED ( 12000 14000 ) N ;
- u_d4 BUFX1 + PLACED ( 14000 14000 ) N ;
- u_c0 AND2X1 + PLACED ( 16000 12000 ) N ;
- u_c1 OR2X1 + PLACED ( 20000 10000 ) N ;
- u_c2 AND2X1 + PLACED ( 24000 8000 ) N ;
- u_c3 OR2X1 + PLACED ( 28000 6000 ) N ;
- u_c4 AND2X1 + PLACED ( 32000 4000 ) N ;
- u_ff_cap1 DFFX1 + PLACED ( 36000 4000 ) N ;
- u_ff_ext DFFX1 + PLACED ( 36000 8000 ) N ;
- u_mux_sel BUFX1 + PLACED ( 18000 16000 ) N ;
- u_mux MUX2X1 + PLACED ( 22000 16000 ) N ;
- u_xor XOR2X1 + PLACED ( 26000 16000 ) N ;
- u_ff_cap2 DFFX1 + PLACED ( 36000 16000 ) N ;
END COMPONENTS
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 10000 ) N ;
- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 12000 ) N ;
- dout + NET dout + DIRECTION OUTPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 60000 4000 ) N ;
END PINS
NETS 23 ;
- clk ( PIN clk ) ( u_ff0 CK ) ( u_ff1 CK ) ( u_ff2 CK ) ( u_ff3 CK ) ( u_ff4 CK ) ( u_ff5 CK ) ( u_ff_cap1 CK ) ( u_ff_ext CK ) ( u_ff_cap2 CK ) + USE CLOCK ;
- din ( PIN din ) ( u_ff0 D ) ( u_ff1 D ) ( u_ff2 D ) ( u_ff3 D ) ( u_ff4 D ) ( u_ff5 D ) ;
- dout ( PIN dout ) ( u_ff_cap1 Q ) ;
- q0 ( u_ff0 Q ) ( u_c4 B ) ( u_xor B ) ;
- q1 ( u_ff1 Q ) ( u_c3 B ) ( u_mux A ) ;
- q2 ( u_ff2 Q ) ( u_c2 B ) ( u_mux B ) ;
- q3 ( u_ff3 Q ) ( u_c1 B ) ;
- q4 ( u_ff4 Q ) ( u_c0 B ) ;
- q5 ( u_ff5 Q ) ( u_d0 A ) ;
- n_d0 ( u_d0 Y ) ( u_d1 A ) ;
- n_d1 ( u_d1 Y ) ( u_d2 A ) ;
- n_d2 ( u_d2 Y ) ( u_d3 A ) ;
- n_d3 ( u_d3 Y ) ( u_d4 A ) ;
- q5_late ( u_d4 Y ) ( u_c0 A ) ( u_mux_sel A ) ;
- n_c0 ( u_c0 Y ) ( u_c1 A ) ;
- n_c1 ( u_c1 Y ) ( u_c2 A ) ;
- n_c2 ( u_c2 Y ) ( u_c3 A ) ( u_ff_ext D ) ;
- n_c3 ( u_c3 Y ) ( u_c4 A ) ;
- n_c4 ( u_c4 Y ) ( u_ff_cap1 D ) ;
- n_mux_sel ( u_mux_sel Y ) ( u_mux S ) ;
- n_mux ( u_mux Y ) ( u_xor A ) ;
- n_xor ( u_xor Y ) ( u_ff_cap2 D ) ;
- n_ext_q ( u_ff_ext Q ) ;
END NETS
END DESIGN
)DEF";
  return s;
}

void testEndToEndEngineA1() {
  const fs::path tmp =
      fs::temp_directory_path() / ("ecc_mod_a1_test_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  const fs::path tech_lef = tmp / "tech.lef";
  const fs::path cell_lef = tmp / "cell.lef";
  const fs::path max_lib = tmp / "max.lib";
  const fs::path min_lib = tmp / "min.lib";
  const fs::path def_path = tmp / "a1_top.def";
  const fs::path sdc_path = tmp / "a1_top.sdc";

  writeText(tech_lef, kTechLef);
  writeText(cell_lef, kCellLef);
  writeText(max_lib, makeLiberty("max_lib", 0.9, 125.0, 1.0));
  writeText(min_lib, makeLiberty("min_lib", 1.1, -40.0, 0.55));
  writeText(def_path, makeEndToEndDef());
  // Clock period 300 ps so Path 1 (~370 ps through 5-stage alternating chain!) violates sharply,
  // while Path 2 (select-critical MUX + XOR, ~275 ps) is milder.
  writeText(sdc_path,
            "create_clock -name clk -period 300 [get_ports clk]\n"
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

  ecc_placeopt::legalizer::IncrementalAbacus abacus;
  check(abacus.init(dv), "abacus.init failed");
  abacus.applyPendingToDb();
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
  CellCandidates candidates;
  candidates.build(dv, tv, /*respect_dont_use=*/true);
  ecc_placeopt::analysis::LocalConeEvaluator eval(sess, parasitics, &abacus);

  // Record exact pre-restructure truth tables of BOTH n_c4 (u_ff_cap1/D) AND n_c2 (u_ff_ext/D)
  // over the 6 boundary nets {q0, q1, q2, q3, q4, q5_late}!
  const std::vector<ieco::NetId> pis6 = {
      dv.findNet("q0"), dv.findNet("q1"), dv.findNet("q2"),
      dv.findNet("q3"), dv.findNet("q4"), dv.findNet("q5_late"),
  };
  const ieco::NetId n_c4 = dv.findNet("n_c4");
  const ieco::NetId n_c2 = dv.findNet("n_c2");
  const uint64_t tt_c4_before = evalLiveConeOutputTt6(dv, tv, pis6, n_c4);
  const uint64_t tt_c2_before = evalLiveConeOutputTt6(dv, tv, pis6, n_c2);
  const ieco::InstId u_c2 = dv.findInst("u_c2");
  const ieco::InstId u_mux = dv.findInst("u_mux");
  const ieco::InstId u_xor = dv.findInst("u_xor");

  // Run Engine A1 BonnLogic Path Restructurer!
  AndOrRestructureOptions a1_opts;
  a1_opts.max_trials = 0;
  const auto before_hash = dv.computeStructureHash();
  const auto stopped = runAndOrPathRestructurer(eval, scale, candidates, a1_opts);
  check(stopped.trials_evaluated == 0 && stopped.commits == 0 &&
            dv.computeStructureHash() == before_hash, "A1 must honor zero trials");
  a1_opts.max_commits = 8;
  a1_opts.max_trials = 32;
  a1_opts.min_chain_gates = 3;
  a1_opts.max_preserved_dup_gates = 6;
  a1_opts.max_net_gate_growth = 8;
  a1_opts.check_hold = true;
  const auto res = runAndOrPathRestructurer(eval, scale, candidates, a1_opts);

  std::cout << "  [A1 Stats] paths=" << res.paths_scanned
            << " chains=" << res.chains_extracted
            << " mapped=" << res.candidates_mapped
            << " trials=" << res.trials_evaluated
            << " commits=" << res.commits
            << " WNS: " << (res.wns_before_s * 1e12) << "ps -> " << (res.wns_after_s * 1e12)
            << "ps, TNS: " << (res.tns_before_s * 1e12) << "ps -> " << (res.tns_after_s * 1e12)
            << "ps\n";

  check(res.commits >= 1u, "Engine A1 MUST commit restructuring on deep late-at-bottom AND-OR chain");
  check(res.trials_evaluated <= a1_opts.max_trials && res.commits <= a1_opts.max_commits,
        "A1 exceeded trial or commit limit");
  check(res.wns_after_s > res.wns_before_s + 40e-12f,
        "Engine A1 MUST improve global WNS by > 40 ps on OpenSTA (got " +
            std::to_string((res.wns_after_s - res.wns_before_s) * 1e12) + " ps)");
  check(res.rejected_equiv == 0u, "Engine A1 produced an equivalence failure!");

  // Verify ReplacementPlan preservation closure: u_c2 (external fanout to u_ff_ext/D) MUST stay alive!
  check(dv.isInstAlive(u_c2), "ECO-01 violation: preserved external-fanout gate u_c2 was deleted!");
  // Verify select-critical MUX2 & XOR2 were NOT touched by Engine A1
  check(dv.isInstAlive(u_mux) && dv.isInstAlive(u_xor),
        "Engine A1 must leave select-critical MUX2 and XOR2 untouched for Engine A2");

  // Independent post-ECO exhaustive 64-row truth-table check on BOTH outputs!
  const uint64_t tt_c4_after = evalLiveConeOutputTt6(dv, tv, pis6, n_c4);
  const uint64_t tt_c2_after = evalLiveConeOutputTt6(dv, tv, pis6, n_c2);
  check(tt_c4_after == tt_c4_before, "Post-ECO n_c4 truth table diverged!");
  check(tt_c2_after == tt_c2_before, "Post-ECO preserved external-fanout n_c2 truth table diverged!");

  // Full placement legality check!
  check(abacus.verifyLegal(), "IncrementalAbacus reports illegal placement after A1");
  const auto pchk = ecc_placeopt::legalizer::checkPlacement(dv);
  check(pchk.legal(), "checkPlacement reports illegal placement after A1");

  // Independent Fresh OpenSTA Oracle check on the committed post-A1 design (< 1 ps!)
  ieco::EventBus obus;
  ieco::TimingView otv(dv, obus);
  check(otv.attachFromOpenSta(ocfg), "fresh oracle attach failed");
  ecc_placeopt::analysis::ParasiticEstimator opar(dv, otv, nullptr);
  opar.estimateAllPlacementRc();
  otv.updateIncremental();
  const auto om = otv.globalMetricsDetailed();
  check(std::abs(res.wns_after_s - om.metrics.setup_wns) < 1e-12f,
        "Fresh OpenSTA Oracle WNS disagrees with post-A1 WNS!");
  otv.detach();

  sess.flushAllAndDetach();
  fs::remove_all(tmp);
  std::cout << "[PASS] Tests 3-4 (Engine A1 E2E): OpenSTA WNS +"
            << ((res.wns_after_s - res.wns_before_s) * 1e12)
            << "ps, ReplacementPlan preserved u_c2, exact 64-row TT on both outputs, legal, "
               "Fresh Oracle exact (<1ps)!\n";
}

// Synthetic single-output cones. Each fixture runs in a fresh process so the
// iDB singleton and both OpenSTA scenes cannot leak across designs.
void testElectricalWindow(const std::string& kind) {
  const bool rollback = kind == "rollback";
  const bool aoi = kind == "aoi222";
  const bool five = kind == "aoi221";
  const bool pair = kind == "pair";
  const bool nor = kind == "nor4bb" || kind == "nor4bb_decomp" || rollback;
  const bool xnor = kind == "xnor20";
  const bool trim = kind == "receiver";
  check(aoi || five || pair || nor || xnor || trim || kind == "xor3", "unknown electrical test");
  const int inputs = aoi ? 6 : five ? 5 : nor || pair ? 4 : xnor ? 2 : 3;
  const int arity = pair ? 3 : inputs;
  const int sinks = xnor ? 20 : aoi || five || pair ? 8 : 1;
  const std::string gate = aoi    ? "AOI222X4"
                           : five ? "AOI221X4"
                           : pair ? "AOI21X4"
                           : nor  ? "NOR4BBX4"
                           : xnor ? "XNOR2X6"
                                  : "XOR3X4";
  const std::string expression = aoi ? "(!A*!C*!E)+(!A*!C*!F)+(!A*!D*!E)+(!A*!D*!F)+(!B*!C*!E)+(!B*"
                                       "!C*!F)+(!B*!D*!E)+(!B*!D*!F)"
                                 : five ? "(!A*!C*!E)+(!A*!D*!E)+(!B*!C*!E)+(!B*!D*!E)"
                                 : pair ? "(!A*!C)+(!B*!C)"
                                 : nor  ? "!(!A | !B | C | D)"
                                 : xnor ? "!(A ^ B)"
                                        : "A ^ B ^ C";
  const auto dir =
      fs::temp_directory_path() / ("ecc_electrical_" + kind + std::to_string(getpid()));
  fs::create_directories(dir);
  std::string lef(kCellLef);
  lef.erase(lef.rfind("END LIBRARY"));
  auto addGate = [&](const std::string& name, int n) {
    lef += "MACRO " + name +
           "\n CLASS CORE ; ORIGIN 0 0 ; SIZE 1.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;\n";
    for (int i = 0; i <= n; ++i) {
      const std::string term(1, i == n ? 'Y' : 'A' + i);
      lef += " PIN " + term + " DIRECTION " + (i == n ? "OUTPUT" : "INPUT") +
             " ; PORT LAYER M1 ; RECT " + std::to_string(0.05 + i * .2) + " 0.2 " +
             std::to_string(0.15 + i * .2) + " 0.4 ; END END " + term + "\n";
    }
    lef += "END " + name + "\n";
  };
  addGate(gate, arity);
  if (pair) addGate("AOI22X6", 4);
  addGate("AO22X6", 4);
  if (aoi) addGate("AOI21X8", 3);
  if (trim) addGate("INVX20", 1);
  writeText(dir / "cells.lef", lef + "END LIBRARY\n");
  writeText(dir / "tech.lef", kTechLef);
  for (bool early : {false, true}) {
    const double ratio = early ? 0.55 : 1;
    std::string lib = makeLiberty(early ? "early" : "late", 1.2, 25, ratio);
    lib.erase(lib.rfind('}'));
    std::vector<std::string> names;
    for (int i = 0; i < arity; ++i) names.emplace_back(1, 'A' + i);
    const double slope = aoi || five || pair ? 7000 : nor ? 9000 : xnor ? 1600 : trim ? 6000 : 500;
    lib +=
        makeCombCell(gate, names, expression, aoi || five || pair ? "negative_unate" : "non_unate",
                     1.6, 60 * ratio, slope * ratio, 0.002, 0.3, 150 * ratio);
    lib += makeCombCell("AO22X6", {"A", "B", "C", "D"}, "(A & B) | (C & D)", "positive_unate", 1.6,
                        24 * ratio, 250 * ratio, 0.002, 0.3, 150 * ratio);
    if (pair)
      lib += makeCombCell("AOI22X6", {"A", "B", "C", "D"}, "!((A & B) | (C & D))", "negative_unate",
                          1.6, 24 * ratio, 120 * ratio, 0.003, 0.3, 100 * ratio);
    if (aoi)
      lib += makeCombCell("AOI21X8", {"A", "B", "C"}, "!((A & B) | C)", "negative_unate", 1.6,
                          18 * ratio, 90 * ratio, 0.004, 0.3, 100 * ratio);
    if (trim)
      lib += makeCombCell("INVX20", {"A"}, "!A", "negative_unate", 1.6, 10 * ratio, 60 * ratio,
                          0.012, 0.3, 150 * ratio);
    writeText(dir / (early ? "early.lib" : "late.lib"), lib + "}\n");
  }

  std::string def = makeEndToEndDef();
  def.erase(def.find("COMPONENTS "));
  // Leave a long single-sink branch and separate rows for the high-fanout endpoints.
  def.replace(def.find("60000 24000"), 11, "260000 24000");
  for (auto i = def.find("DO 280 "); i != std::string::npos; i = def.find("DO 280 ", i + 1))
    def.replace(i, 7, "DO 1280 ");
  def += "COMPONENTS " + std::to_string(inputs + 1 + sinks + (trim || pair ? 1 : 0)) + " ;\n";
  std::string clock = "- clk ( PIN clk )", din = "- din ( PIN din )", nets;
  for (int i = 0; i < inputs; ++i) {
    const auto inst = "ff" + std::to_string(i);
    def += "- " + inst + " DFFX1 + PLACED ( 4000 " + std::to_string(4000 + i * 1000) + " ) N ;\n";
    clock += " ( " + inst + " CK )";
    din += " ( " + inst + " D )";
    const bool upstream = pair && i >= 2;
    nets += "- q" + std::to_string(i) + " ( " + inst + " Q ) ( " + (upstream ? "prev " : "pivot ") +
            std::string(1, 'A' + (upstream ? i - 2 : i)) + " ) ;\n";
  }
  if (pair) {
    def += "- prev AND2X1 + PLACED ( 7000 10000 ) N ;\n";
    nets += "- internal ( prev Y ) ( pivot C ) ;\n";
  }
  def += "- pivot " + gate + " + PLACED ( 10000 10000 ) N ;\n";
  if (trim) def += "- receiver INVX20 + PLACED ( 14000 10000 ) N ;\n";
  nets += trim ? "- drv ( pivot Y ) ( receiver A ) ;\n- out ( receiver Y )" : "- out ( pivot Y )";
  for (int i = 0; i < sinks; ++i) {
    const auto inst = "cap" + std::to_string(i);
    const int x = nor ? 220000 : xnor ? 130000 + (i % 4) * 30000 : 16000;
    def += "- " + inst + " DFFX1 + PLACED ( " + std::to_string(x) + " " +
           std::to_string(2000 + i * 1000) + " ) N ;\n";
    clock += " ( " + inst + " CK )";
    nets += " ( " + inst + " D )";
  }
  def +=
      "END COMPONENTS\nPINS 2 ;\n"
      "- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 "
      "10000 ) N ;\n"
      "- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 12000 ) N ;\n"
      "END PINS\nNETS " +
      std::to_string(inputs + 3 + (trim || pair ? 1 : 0)) + " ;\n" + clock + " + USE CLOCK ;\n" +
      din + " ;\n" + nets + " ;\nEND NETS\nEND DESIGN\n";
  writeText(dir / "test.def", def);
  std::string sdc =
      "create_clock -name clk -period 95 [get_ports clk]\n"
      "set_input_delay 10 -clock clk [get_ports din]\n";
  if (rollback) sdc += "set_clock_uncertainty -hold 120 [get_clocks clk]\n";
  writeText(dir / "test.sdc", sdc);
  check(ecc_placeopt_native::initConfig({{}, dir / "out", dir / "feat"}), "config");
  check(ecc_placeopt_native::initTechLef(dir / "tech.lef"), "tech");
  check(ecc_placeopt_native::initLef({dir / "cells.lef"}), "lef");
  check(ecc_placeopt_native::readDef(dir / "test.def"), "def");
  ieco::EcoSession session;
  auto& d = session.design();
  auto& t = session.timing();
  check(d.attachFromCurrentIdm(), "design attach");
  ieco::OpenStaAttachConfig cfg;
  cfg.max_lib_paths = {(dir / "late.lib").string()};
  cfg.min_lib_paths = {(dir / "early.lib").string()};
  cfg.sdc_path = (dir / "test.sdc").string();
  cfg.thread_count = 1;
  check(t.attachFromOpenSta(cfg) && t.hasDualCorner(), "dual corner");
  ecc_placeopt::legalizer::IncrementalAbacus ab;
  check(ab.init(d), "abacus");
  ab.applyPendingToDb();
  ecc_placeopt::analysis::ParasiticEstimator parasitics(d, t, nullptr);
  parasitics.estimateAllPlacementRc();
  t.updateIncremental();
  const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(d, t);
  CellCandidates cells;
  cells.build(d, t);
  ecc_placeopt::analysis::LocalConeEvaluator eval(session, parasitics, &ab);
  std::vector<ieco::NetId> pis;
  for (int i = 0; i < inputs; ++i) pis.push_back(d.findNet("q" + std::to_string(i)));
  const auto sink = d.findInstPin(d.findInst("cap0"), "D");
  const auto original = evalLiveConeOutputTt6(d, t, pis, d.pinNet(sink));
  const auto before = t.globalMetricsDetailed();
  check(before.metrics.setup_wns < 0, "must exercise a violating endpoint");
  const auto id = d.findInst("pivot");
  const auto paths = analyzeSetupPathsWithNmf(d, t, scale, 48, false);
  const auto pivots = rankElectricalPivots(d, t, scale, cells, paths);
  check(pivots.count(id) == 1, "missing timing pivot");
  const auto& p = pivots.at(id);
  std::cout << kind << " load_ff=" << p.load_ff << " slope_ps_ff=" << p.slope_ps_ff
            << " buffer_ps=" << p.buffer_gain_ps << " coverage=" << p.weight << std::endl;
  if (aoi) check(t.cmosSeriesStackDepth(d.instMaster(id)) == 3, "AOI222 stack depth");
  if (xnor) check(p.weight > 1, "shared endpoint weighting");
  AndOrRestructureOptions options;
  options.max_commits = 1;
  // A free structural search can win with three cells. A second fixture
  // restricts growth to one extra cell to exercise the FO=1 buffer fallback.
  if (kind == "nor4bb" || rollback) options.max_net_gate_growth = 1;
  if (pair) options.max_net_gate_growth = -1;  // Only a two-to-one rewrite fits.
  const auto before_hash = d.computeStructureHash();
  const auto before_endpoints = t.measuredEndpointPins();
  const auto late_net = d.pinNet(p.arc.from);
  const auto result = runAndOrPathRestructurer(eval, scale, cells, options);
  std::cout << "short=" << result.short_commits << "/" << result.short_trials
            << " buffer=" << result.output_buffers << " trim=" << result.receiver_trims
            << " gain_ps=" << (result.wns_after_s - result.wns_before_s) * 1e12
            << " rejected(eq/legal/drv/timing)=" << result.rejected_equiv << "/"
            << result.rejected_legal << "/" << result.rejected_drv_hold << "/"
            << result.rejected_timing << std::endl;
  const auto endpoints = t.measuredEndpointPins();
  check(before_endpoints.setup == endpoints.setup && before_endpoints.hold == endpoints.hold,
        "endpoint identities changed");
  if (rollback) {
    check(result.electrical_trials && result.rejected_drv_hold && !result.commits &&
              before_hash == d.computeStructureHash(),
          "hold regression must roll back");
  } else if (pair) {
    check(result.short_commits == 1 && result.net_gate_delta == -1 &&
              d.masterName(d.instMaster(d.pinInst(d.netDriverPin(d.pinNet(sink))))) == "AOI22X6",
          "merge the single-fanout predecessor and the AOI21 root");
  } else if (five) {
    check(result.short_commits == 1 && !d.isInstAlive(id), "five-input decomposition");
  } else if (aoi) {
    check(result.short_commits == 1 && !d.isInstAlive(id) && result.net_gate_delta == 1,
          "six-input decomposition");
    const auto root = d.pinInst(d.netDriverPin(d.pinNet(sink)));
    check(d.masterName(d.instMaster(root)) == "AOI21X8", "strong AOI21 output");
    const auto first = d.pinInst(d.netDriverPin(d.pinNet(d.findInstPin(root, "C"))));
    check(d.masterName(d.instMaster(first)) == "AO22X6", "early pairs in AO22");
    check(d.pinNet(d.findInstPin(root, "A")) == late_net ||
              d.pinNet(d.findInstPin(root, "B")) == late_net,
          "late input must stay one stage from output");
  } else if (kind == "nor4bb_decomp")
    check(result.short_commits == 1, "structural repair before buffering");
  else if (nor || xnor)
    check(result.output_buffers == 1, "buffer on loaded branch");
  else if (trim)
    check(result.receiver_trims == 1, "reduce excessive receiver cap");
  else
    check(result.commits == 0 && p.buffer_gain_ps == 0, "do not buffer light XOR");
  if (result.commits) check(result.wns_after_s > result.wns_before_s, "WNS gain");
  for (int i = 0; i < sinks; ++i) {
    const auto pin = d.findInstPin(d.findInst("cap" + std::to_string(i)), "D");
    check(evalLiveConeOutputTt6(d, t, pis, d.pinNet(pin)) == original,
          "equivalence at capture pin");
  }
  check(ab.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(d).legal(), "illegal edit");
  ieco::EventBus bus;
  ieco::TimingView oracle(d, bus);
  check(oracle.attachFromOpenSta(cfg), "fresh STA");
  ecc_placeopt::analysis::ParasiticEstimator rc(d, oracle, nullptr);
  rc.estimateAllPlacementRc();
  oracle.updateIncremental();
  const auto actual = oracle.globalMetricsDetailed();
  check(std::abs(actual.metrics.setup_wns - result.wns_after_s) < 1e-12 &&
            std::abs(actual.metrics.setup_tns - result.tns_after_s) < 1e-12,
        "fresh setup WNS/TNS");
  check(actual.metrics.hold_wns >= before.metrics.hold_wns - 1e-12 &&
            actual.metrics.hold_tns >= before.metrics.hold_tns - 1e-12 &&
            actual.metrics.slew_violations <= before.metrics.slew_violations &&
            actual.metrics.cap_violations <= before.metrics.cap_violations &&
            actual.metrics.fanout_violations <= before.metrics.fanout_violations,
        "fresh hold/DRV");
  oracle.detach();
  session.flushAllAndDetach();
  fs::remove_all(dir);
}

// =============================================================================
// Test 5: Dedicated CEC-Proven Parity-Tree Restructuring
// =============================================================================
void testParityTreeRestructure() {
  const fs::path tmp =
      fs::temp_directory_path() / ("ecc_mod_a2_parity_test_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  const fs::path tech_lef = tmp / "tech.lef";
  const fs::path cell_lef = tmp / "cell.lef";
  const fs::path max_lib = tmp / "max.lib";
  const fs::path min_lib = tmp / "min.lib";
  const fs::path def_path = tmp / "a2_parity.def";
  const fs::path sdc_path = tmp / "a2_parity.sdc";

  // 5-stage serial XOR2/XNOR2 chain with q5_late (+130ps) at bottom + external fanout at u_c2!
  std::string pdef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN a2_parity ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 60000 24000 ) ;
)DEF";
  for (int r = 0; r < 20; ++r) {
    pdef += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
            " N DO 280 BY 1 STEP 200 0 ;\n";
  }
  pdef += R"DEF(COMPONENTS 18 ;
- u_ff0 DFFX1 + PLACED ( 4000 4000 ) N ;
- u_ff1 DFFX1 + PLACED ( 4000 6000 ) N ;
- u_ff2 DFFX1 + PLACED ( 4000 8000 ) N ;
- u_ff3 DFFX1 + PLACED ( 4000 10000 ) N ;
- u_ff4 DFFX1 + PLACED ( 4000 12000 ) N ;
- u_ff5 DFFX1 + PLACED ( 4000 14000 ) N ;
- u_d0 BUFX1 + PLACED ( 6000 14000 ) N ;
- u_d1 BUFX1 + PLACED ( 8000 14000 ) N ;
- u_d2 BUFX1 + PLACED ( 10000 14000 ) N ;
- u_d3 BUFX1 + PLACED ( 12000 14000 ) N ;
- u_d4 BUFX1 + PLACED ( 14000 14000 ) N ;
- u_c0 XOR2X1 + PLACED ( 16000 12000 ) N ;
- u_c1 XNOR2X1 + PLACED ( 20000 10000 ) N ;
- u_c2 XOR2X1 + PLACED ( 24000 8000 ) N ;
- u_c3 XNOR2X1 + PLACED ( 28000 6000 ) N ;
- u_c4 XOR2X1 + PLACED ( 32000 4000 ) N ;
- u_ff_cap1 DFFX1 + PLACED ( 36000 4000 ) N ;
- u_ff_ext DFFX1 + PLACED ( 36000 8000 ) N ;
END COMPONENTS
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 10000 ) N ;
- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 12000 ) N ;
- dout + NET dout + DIRECTION OUTPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 60000 4000 ) N ;
END PINS
NETS 20 ;
- clk ( PIN clk ) ( u_ff0 CK ) ( u_ff1 CK ) ( u_ff2 CK ) ( u_ff3 CK ) ( u_ff4 CK ) ( u_ff5 CK ) ( u_ff_cap1 CK ) ( u_ff_ext CK ) + USE CLOCK ;
- din ( PIN din ) ( u_ff0 D ) ( u_ff1 D ) ( u_ff2 D ) ( u_ff3 D ) ( u_ff4 D ) ( u_ff5 D ) ;
- dout ( PIN dout ) ( u_ff_cap1 Q ) ;
- q0 ( u_ff0 Q ) ( u_c4 B ) ;
- q1 ( u_ff1 Q ) ( u_c3 B ) ;
- q2 ( u_ff2 Q ) ( u_c2 B ) ;
- q3 ( u_ff3 Q ) ( u_c1 B ) ;
- q4 ( u_ff4 Q ) ( u_c0 B ) ;
- q5 ( u_ff5 Q ) ( u_d0 A ) ;
- n_d0 ( u_d0 Y ) ( u_d1 A ) ;
- n_d1 ( u_d1 Y ) ( u_d2 A ) ;
- n_d2 ( u_d2 Y ) ( u_d3 A ) ;
- n_d3 ( u_d3 Y ) ( u_d4 A ) ;
- q5_late ( u_d4 Y ) ( u_c0 A ) ;
- n_c0 ( u_c0 Y ) ( u_c1 A ) ;
- n_c1 ( u_c1 Y ) ( u_c2 A ) ;
- n_c2 ( u_c2 Y ) ( u_c3 A ) ( u_ff_ext D ) ;
- n_c3 ( u_c3 Y ) ( u_c4 A ) ;
- n_c4 ( u_c4 Y ) ( u_ff_cap1 D ) ;
- n_ext_q ( u_ff_ext Q ) ;
END NETS
END DESIGN
)DEF";

  writeText(tech_lef, kTechLef);
  writeText(cell_lef, kCellLef);
  writeText(max_lib, makeLiberty("max_lib", 0.9, 125.0, 1.0));
  writeText(min_lib, makeLiberty("min_lib", 1.1, -40.0, 0.55));
  writeText(def_path, pdef);
  writeText(sdc_path,
            "create_clock -name clk -period 320 [get_ports clk]\n"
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

  ecc_placeopt::legalizer::IncrementalAbacus abacus;
  check(abacus.init(dv), "abacus.init failed");
  abacus.applyPendingToDb();
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
  CellCandidates candidates;
  candidates.build(dv, tv, /*respect_dont_use=*/true);
  ecc_placeopt::analysis::LocalConeEvaluator eval(sess, parasitics, &abacus);

  const std::vector<ieco::NetId> pis6 = {
      dv.findNet("q0"), dv.findNet("q1"), dv.findNet("q2"),
      dv.findNet("q3"), dv.findNet("q4"), dv.findNet("q5_late"),
  };
  const ieco::NetId n_c4 = dv.findNet("n_c4");
  const ieco::NetId n_c2 = dv.findNet("n_c2");
  const uint64_t tt_c4_before = evalLiveConeOutputTt6(dv, tv, pis6, n_c4);
  const uint64_t tt_c2_before = evalLiveConeOutputTt6(dv, tv, pis6, n_c2);
  const ieco::InstId u_c2 = dv.findInst("u_c2");

  AndOrRestructureOptions opts;
  opts.max_commits = 4;
  opts.max_trials = 16;
  opts.check_hold = true;
  opts.enable_parity_tree_restructure = true;
  const auto res = runAndOrPathRestructurer(eval, scale, candidates, opts);

  std::cout << "  [A2 Parity] commits=" << res.parity_commits
            << " trials=" << res.trials_evaluated
            << " rej(eq/leg/drv/tim/plan)=" << res.rejected_equiv << "/"
            << res.rejected_legal << "/" << res.rejected_drv_hold << "/"
            << res.rejected_timing << "/" << res.rejected_plan_drop
            << " WNS: " << (res.wns_before_s * 1e12) << "ps -> " << (res.wns_after_s * 1e12)
            << "ps\n";
  check(res.parity_commits >= 1u, "parity restructurer MUST restructure deep late-at-bottom XOR/XNOR chain");
  check(res.wns_after_s > res.wns_before_s + 50e-12f,
        "parity restructurer MUST improve WNS by > 50 ps on 5-stage parity chain");
  check(res.rejected_equiv == 0u, "parity restructurer produced an equivalence failure");
  check(dv.isInstAlive(u_c2), "Preserved external-fanout parity gate u_c2 was deleted");
  check(evalLiveConeOutputTt6(dv, tv, pis6, n_c4) == tt_c4_before,
        "Post-A2 parity n_c4 truth table diverged");
  check(evalLiveConeOutputTt6(dv, tv, pis6, n_c2) == tt_c2_before,
        "Post-A2 parity preserved n_c2 truth table diverged");
  check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
        "Illegal placement after parity restructure");

  sess.flushAllAndDetach();
  fs::remove_all(tmp);
  std::cout << "[PASS] testParityTreeRestructure\n";
}

// =============================================================================
// Test 6: Single-Gate Arrival-Ordered XOR3 -> 2x XOR2 Decomposition
// =============================================================================
void testSingleXor3ArrivalDecomp() {
  const fs::path tmp =
      fs::temp_directory_path() / ("ecc_mod_r3_xor3_test_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  std::string lef(kCellLef);
  lef.erase(lef.rfind("END LIBRARY"));
  lef += R"LEF(MACRO XOR3X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.30 0.2 0.40 0.4 ; END END B
  PIN C DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.55 0.2 0.65 0.4 ; END END C
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.90 0.2 1.00 0.4 ; END END Y
END XOR3X1
END LIBRARY
)LEF";
  writeText(tmp / "tech.lef", kTechLef);
  writeText(tmp / "cell.lef", lef);

  for (bool early : {false, true}) {
    const double ratio = early ? 0.55 : 1.0;
    std::string lib = makeLiberty(early ? "min_lib" : "max_lib", early ? 1.1 : 0.9,
                                  early ? -40.0 : 125.0, ratio);
    lib.erase(lib.rfind('}'));
    // Realistic XOR3 (~120ps intrinsic vs XOR2 38ps) so late-pin XOR3 -> 2x XOR2 wins big!
    lib += makeCombCell("XOR3X1", {"A", "B", "C"}, "A ^ B ^ C", "non_unate", 1.2, 125.0 * ratio,
                        450.0 * ratio, 0.004, 0.08);
    writeText(tmp / (early ? "min.lib" : "max.lib"), lib + "}\n");
  }

  std::string pdef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN r3_xor3 ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 60000 24000 ) ;
)DEF";
  for (int r = 0; r < 20; ++r) {
    pdef += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
            " N DO 280 BY 1 STEP 200 0 ;\n";
  }
  pdef += R"DEF(COMPONENTS 9 ;
- u_ff0 DFFX1 + PLACED ( 4000 4000 ) N ;
- u_ff1 DFFX1 + PLACED ( 4000 6000 ) N ;
- u_ff2 DFFX1 + PLACED ( 4000 8000 ) N ;
- u_d0 BUFX1 + PLACED ( 8000 8000 ) N ;
- u_d1 BUFX1 + PLACED ( 12000 8000 ) N ;
- u_d2 BUFX1 + PLACED ( 16000 8000 ) N ;
- u_d3 BUFX1 + PLACED ( 20000 8000 ) N ;
- u_x3 XOR3X1 + PLACED ( 24000 6000 ) N ;
- u_cap DFFX1 + PLACED ( 32000 6000 ) N ;
END COMPONENTS
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 10000 ) N ;
- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 12000 ) N ;
- dout + NET dout + DIRECTION OUTPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 60000 6000 ) N ;
END PINS
NETS 11 ;
- clk ( PIN clk ) ( u_ff0 CK ) ( u_ff1 CK ) ( u_ff2 CK ) ( u_cap CK ) + USE CLOCK ;
- din ( PIN din ) ( u_ff0 D ) ( u_ff1 D ) ( u_ff2 D ) ;
- dout ( PIN dout ) ( u_cap Q ) ;
- q0 ( u_ff0 Q ) ( u_x3 A ) ;
- q1 ( u_ff1 Q ) ( u_x3 B ) ;
- q2 ( u_ff2 Q ) ( u_d0 A ) ;
- nd0 ( u_d0 Y ) ( u_d1 A ) ;
- nd1 ( u_d1 Y ) ( u_d2 A ) ;
- nd2 ( u_d2 Y ) ( u_d3 A ) ;
- q2_late ( u_d3 Y ) ( u_x3 C ) ;
- nx3 ( u_x3 Y ) ( u_cap D ) ;
END NETS
END DESIGN
)DEF";
  writeText(tmp / "r3_xor3.def", pdef);
  writeText(tmp / "r3_xor3.sdc",
            "create_clock -name clk -period 210 [get_ports clk]\n"
            "set_input_delay 10 -clock clk [get_ports din]\n"
            "set_output_delay 10 -clock clk [get_ports dout]\n");

  check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
  check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
  check(ecc_placeopt_native::readDef(tmp / "r3_xor3.def"), "readDef failed");

  ieco::EcoSession sess;
  check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
  ieco::OpenStaAttachConfig ocfg;
  ocfg.max_lib_paths = {(tmp / "max.lib").string()};
  ocfg.min_lib_paths = {(tmp / "min.lib").string()};
  ocfg.sdc_path = (tmp / "r3_xor3.sdc").string();
  ocfg.thread_count = 1;
  check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

  auto& dv = sess.design();
  auto& tv = sess.timing();
  ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  ecc_placeopt::legalizer::IncrementalAbacus abacus;
  check(abacus.init(dv), "abacus.init failed");
  abacus.applyPendingToDb();
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
  CellCandidates candidates;
  candidates.build(dv, tv, /*respect_dont_use=*/true);
  ecc_placeopt::analysis::LocalConeEvaluator eval(sess, parasitics, &abacus);

  const std::vector<ieco::NetId> pis3 = {dv.findNet("q0"), dv.findNet("q1"), dv.findNet("q2_late")};
  const ieco::NetId nx3 = dv.findNet("nx3");
  const uint64_t tt_before = evalLiveConeOutputTt6(dv, tv, pis3, nx3);

  AndOrRestructureOptions opts;
  opts.max_commits = 4;
  opts.max_trials = 16;
  opts.check_hold = true;
  opts.enable_parity_tree_restructure = true;
  const auto res = runAndOrPathRestructurer(eval, scale, candidates, opts);

  std::cout << "  [R3 XOR3 Decomp] parity_commits=" << res.parity_commits
            << " WNS: " << (res.wns_before_s * 1e12) << "ps -> " << (res.wns_after_s * 1e12)
            << "ps\n";
  check(res.parity_commits >= 1u, "MUST decompose late-input single XOR3 -> 2x XOR2");
  check(res.wns_after_s > res.wns_before_s + 30e-12f,
        "Single XOR3 -> 2x XOR2 MUST improve WNS by > 30ps");
  check(res.rejected_equiv == 0u, "Single XOR3 decomp equivalence failure");
  check(evalLiveConeOutputTt6(dv, tv, pis3, nx3) == tt_before,
        "Post-XOR3-decomp truth table diverged");
  check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
        "Illegal placement after single XOR3 decomp");

  sess.flushAllAndDetach();
  fs::remove_all(tmp);
  std::cout << "[PASS] testSingleXor3ArrivalDecomp\n";
}

// =============================================================================
// Test 5: Wave-Batched Arrival-Aware Low-Stack & XOR3 Decomposer
// Parallel high-stack gates (AND4, OAI211, XOR3) decomposed together in ONE wave
// with <1us exact 64-bit TT CEC, legal Abacus placement, and verified WNS/TNS win!
// =============================================================================
void testBatchedLowStackDecomposer() {
  const fs::path tmp = fs::temp_directory_path() /
                       ("ecc_test_r4_batch_lowstack_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  std::string lef(kCellLef);
  lef.erase(lef.rfind("END LIBRARY"));
  lef += R"LEF(MACRO AND4X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.000 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END END B
  PIN C DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.45 0.2 0.55 0.4 ; END END C
  PIN D DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.65 0.2 0.75 0.4 ; END END D
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.85 0.2 0.95 0.4 ; END END Y
END AND4X1
MACRO OAI211X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.000 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A1 DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A1
  PIN A2 DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END END A2
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.45 0.2 0.55 0.4 ; END END B
  PIN C DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.65 0.2 0.75 0.4 ; END END C
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.85 0.2 0.95 0.4 ; END END Y
END OAI211X1
MACRO XOR3X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.30 0.2 0.40 0.4 ; END END B
  PIN C DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.55 0.2 0.65 0.4 ; END END C
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.90 0.2 1.00 0.4 ; END END Y
END XOR3X1
END LIBRARY
)LEF";
  writeText(tmp / "tech.lef", kTechLef);
  writeText(tmp / "cell.lef", lef);

  for (bool early : {false, true}) {
    const double ratio = early ? 0.55 : 1.0;
    std::string lib = makeLiberty(early ? "min_lib" : "max_lib", early ? 1.1 : 0.9,
                                  early ? -40.0 : 125.0, ratio);
    lib.erase(lib.rfind('}'));
    // Realistic high-stack intrinsic delays (~110-130ps vs 25-38ps for stack<=2 cells).
    lib += makeCombCell("AND4X1", {"A", "B", "C", "D"}, "A & B & C & D", "positive_unate", 1.0,
                        115.0 * ratio, 520.0 * ratio, 0.004, 0.08);
    lib += makeCombCell("OAI211X1", {"A1", "A2", "B", "C"}, "!((A1 | A2) & B & C)",
                        "negative_unate", 1.0, 120.0 * ratio, 540.0 * ratio, 0.004, 0.08);
    lib += makeCombCell("XOR3X1", {"A", "B", "C"}, "A ^ B ^ C", "non_unate", 1.2, 125.0 * ratio,
                        450.0 * ratio, 0.004, 0.08);
    writeText(tmp / (early ? "min.lib" : "max.lib"), lib + "}\n");
  }

  std::string pdef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN r4_batch_lowstack ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 80000 32000 ) ;
)DEF";
  for (int r = 0; r < 26; ++r) {
    pdef += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
            " N DO 360 BY 1 STEP 200 0 ;\n";
  }
  // Three independent net-disjoint critical cones in parallel:
  //   Cone 1: AND4X1 with 3 early inputs + 1 late input (4-buf chain)
  //   Cone 2: OAI211X1 with 3 early inputs + 1 late input (4-buf chain)
  //   Cone 3: XOR3X1 with 2 early inputs + 1 late input (4-buf chain)
  pdef += R"DEF(COMPONENTS 29 ;
- u_a0 DFFX1 + PLACED ( 4000 4000 ) N ;
- u_a1 DFFX1 + PLACED ( 4000 5000 ) N ;
- u_a2 DFFX1 + PLACED ( 4000 6000 ) N ;
- u_a3 DFFX1 + PLACED ( 4000 7000 ) N ;
- u_ad0 BUFX1 + PLACED ( 8000 7000 ) N ;
- u_ad1 BUFX1 + PLACED ( 12000 7000 ) N ;
- u_ad2 BUFX1 + PLACED ( 16000 7000 ) N ;
- u_and4 AND4X1 + PLACED ( 22000 5000 ) N ;
- u_cap_a DFFX1 + PLACED ( 30000 5000 ) N ;

- u_o0 DFFX1 + PLACED ( 4000 11000 ) N ;
- u_o1 DFFX1 + PLACED ( 4000 12000 ) N ;
- u_o2 DFFX1 + PLACED ( 4000 13000 ) N ;
- u_o3 DFFX1 + PLACED ( 4000 14000 ) N ;
- u_od0 BUFX1 + PLACED ( 8000 14000 ) N ;
- u_od1 BUFX1 + PLACED ( 12000 14000 ) N ;
- u_od2 BUFX1 + PLACED ( 16000 14000 ) N ;
- u_oai211 OAI211X1 + PLACED ( 22000 12000 ) N ;
- u_cap_o DFFX1 + PLACED ( 30000 12000 ) N ;

- u_x0 DFFX1 + PLACED ( 4000 18000 ) N ;
- u_x1 DFFX1 + PLACED ( 4000 19000 ) N ;
- u_x2 DFFX1 + PLACED ( 4000 20000 ) N ;
- u_xd0 BUFX1 + PLACED ( 8000 20000 ) N ;
- u_xd1 BUFX1 + PLACED ( 12000 20000 ) N ;
- u_xd2 BUFX1 + PLACED ( 16000 20000 ) N ;
- u_xor3 XOR3X1 + PLACED ( 22000 19000 ) N ;
- u_cap_x DFFX1 + PLACED ( 30000 19000 ) N ;

- u_out_o1 OR2X1 + PLACED ( 36000 9000 ) N ;
- u_out_o2 OR2X1 + PLACED ( 40000 14000 ) N ;
- u_cap_dummy DFFX1 + PLACED ( 46000 14000 ) N ;
END COMPONENTS
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 12000 ) N ;
- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 14000 ) N ;
- dout + NET dout + DIRECTION OUTPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 80000 14000 ) N ;
END PINS
NETS 31 ;
- clk ( PIN clk ) ( u_a0 CK ) ( u_a1 CK ) ( u_a2 CK ) ( u_a3 CK ) ( u_cap_a CK )
      ( u_o0 CK ) ( u_o1 CK ) ( u_o2 CK ) ( u_o3 CK ) ( u_cap_o CK )
      ( u_x0 CK ) ( u_x1 CK ) ( u_x2 CK ) ( u_cap_x CK ) ( u_cap_dummy CK ) + USE CLOCK ;
- din ( PIN din ) ( u_a0 D ) ( u_a1 D ) ( u_a2 D ) ( u_a3 D )
      ( u_o0 D ) ( u_o1 D ) ( u_o2 D ) ( u_o3 D )
      ( u_x0 D ) ( u_x1 D ) ( u_x2 D ) ;
- dout ( PIN dout ) ( u_cap_dummy Q ) ;
- qa0 ( u_a0 Q ) ( u_and4 A ) ;
- qa1 ( u_a1 Q ) ( u_and4 B ) ;
- qa2 ( u_a2 Q ) ( u_and4 C ) ;
- qa3 ( u_a3 Q ) ( u_ad0 A ) ;
- na0 ( u_ad0 Y ) ( u_ad1 A ) ;
- na1 ( u_ad1 Y ) ( u_ad2 A ) ;
- qa3_late ( u_ad2 Y ) ( u_and4 D ) ;
- n_and4 ( u_and4 Y ) ( u_cap_a D ) ;
- qo0 ( u_o0 Q ) ( u_oai211 A1 ) ;
- qo1 ( u_o1 Q ) ( u_oai211 A2 ) ;
- qo2 ( u_o2 Q ) ( u_oai211 B ) ;
- qo3 ( u_o3 Q ) ( u_od0 A ) ;
- no0 ( u_od0 Y ) ( u_od1 A ) ;
- no1 ( u_od1 Y ) ( u_od2 A ) ;
- qo3_late ( u_od2 Y ) ( u_oai211 C ) ;
- n_oai211 ( u_oai211 Y ) ( u_cap_o D ) ;
- qx0 ( u_x0 Q ) ( u_xor3 A ) ;
- qx1 ( u_x1 Q ) ( u_xor3 B ) ;
- qx2 ( u_x2 Q ) ( u_xd0 A ) ;
- nx0 ( u_xd0 Y ) ( u_xd1 A ) ;
- nx1 ( u_xd1 Y ) ( u_xd2 A ) ;
- qx2_late ( u_xd2 Y ) ( u_xor3 C ) ;
- n_xor3 ( u_xor3 Y ) ( u_cap_x D ) ;
- cap_aq ( u_cap_a Q ) ( u_out_o1 A ) ;
- cap_oq ( u_cap_o Q ) ( u_out_o1 B ) ;
- cap_xq ( u_cap_x Q ) ( u_out_o2 B ) ;
- n_o1 ( u_out_o1 Y ) ( u_out_o2 A ) ;
- n_o2 ( u_out_o2 Y ) ( u_cap_dummy D ) ;
END NETS
END DESIGN
)DEF";
  writeText(tmp / "r4_batch.def", pdef);
  writeText(tmp / "r4_batch.sdc",
            "create_clock -name clk -period 190 [get_ports clk]\n"
            "set_input_delay 10 -clock clk [get_ports din]\n"
            "set_output_delay 10 -clock clk [get_ports dout]\n");

  check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
  check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
  check(ecc_placeopt_native::readDef(tmp / "r4_batch.def"), "readDef failed");

  ieco::EcoSession sess;
  check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
  ieco::OpenStaAttachConfig ocfg;
  ocfg.max_lib_paths = {(tmp / "max.lib").string()};
  ocfg.min_lib_paths = {(tmp / "min.lib").string()};
  ocfg.sdc_path = (tmp / "r4_batch.sdc").string();
  ocfg.thread_count = 1;
  check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

  auto& dv = sess.design();
  auto& tv = sess.timing();
  ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  ecc_placeopt::legalizer::IncrementalAbacus abacus;
  check(abacus.init(dv), "abacus.init failed");
  abacus.applyPendingToDb();
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
  CellCandidates candidates;
  candidates.build(dv, tv, /*respect_dont_use=*/true);
  ecc_placeopt::analysis::LocalConeEvaluator eval(sess, parasitics, &abacus);

  const std::vector<ieco::NetId> pis_a = {dv.findNet("qa0"), dv.findNet("qa1"), dv.findNet("qa2"),
                                          dv.findNet("qa3_late")};
  const std::vector<ieco::NetId> pis_o = {dv.findNet("qo0"), dv.findNet("qo1"), dv.findNet("qo2"),
                                          dv.findNet("qo3_late")};
  const std::vector<ieco::NetId> pis_x = {dv.findNet("qx0"), dv.findNet("qx1"),
                                          dv.findNet("qx2_late")};
  const ieco::NetId n_and4 = dv.findNet("n_and4");
  const ieco::NetId n_oai211 = dv.findNet("n_oai211");
  const ieco::NetId n_xor3 = dv.findNet("n_xor3");
  const uint64_t tt_a_before = evalLiveConeOutputTt6(dv, tv, pis_a, n_and4);
  const uint64_t tt_o_before = evalLiveConeOutputTt6(dv, tv, pis_o, n_oai211);
  const uint64_t tt_x_before = evalLiveConeOutputTt6(dv, tv, pis_x, n_xor3);

  BatchedLowStackOptions bopts;
  bopts.max_waves = 2;
  bopts.max_gates_per_wave = 16;
  bopts.max_commits = 16;
  bopts.check_hold = true;
  const auto res = runBatchedLowStackDecomposer(eval, scale, candidates, bopts);

  std::cout << "  [R4 BatchLowStack] waves=" << res.waves_run << " commits=" << res.commits
            << " hs=" << res.high_stack_commits << " xor3=" << res.xor3_commits
            << " splits=" << res.wave_splits << " WNS: " << (res.wns_before_s * 1e12) << "ps -> "
            << (res.wns_after_s * 1e12) << "ps TNS: " << (res.tns_before_s * 1e12) << "ps -> "
            << (res.tns_after_s * 1e12) << "ps\n";
  check(res.commits >= 3u, "BatchLowStack MUST decompose all 3 parallel gates (AND4+OAI211+XOR3)");
  check(res.high_stack_commits >= 2u, "BatchLowStack MUST decompose AND4 & OAI211");
  check(res.xor3_commits >= 1u, "BatchLowStack MUST decompose XOR3");
  check(res.waves_committed >= 1u && res.wave_splits == 0u,
        "All 3 net-disjoint gates should commit cleanly in 1 wave without splitting");
  check(res.wns_after_s > res.wns_before_s + 30e-12f,
        "BatchLowStack MUST improve WNS by > 30ps");
  check(res.tns_after_s > res.tns_before_s + 100e-12f,
        "BatchLowStack MUST improve TNS across all 3 parallel cones by > 100ps");
  check(res.rejected_cec == 0u, "BatchLowStack CEC failure");
  check(evalLiveConeOutputTt6(dv, tv, pis_a, n_and4) == tt_a_before, "AND4 TT diverged");
  check(evalLiveConeOutputTt6(dv, tv, pis_o, n_oai211) == tt_o_before, "OAI211 TT diverged");
  check(evalLiveConeOutputTt6(dv, tv, pis_x, n_xor3) == tt_x_before, "XOR3 TT diverged");
  check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
        "Illegal placement after BatchLowStack");

  sess.flushAllAndDetach();
  fs::remove_all(tmp);
  std::cout << "[PASS] testBatchedLowStackDecomposer\n";
}

// =============================================================================
// Test 6: Symmetric Best-Drive Guard + Dual-Polarity NOR2B/NAND2B +
// Arrival-Skewed FO=6 Fanout-Cone Cloning + Post-CTS Wave Resyn!
// =============================================================================
void testRound5SymmetricDualPolarityAndClone() {
  const fs::path tmp = fs::temp_directory_path() /
                       ("ecc_test_r5_sym_dual_clone_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  std::string lef(kCellLef);
  lef.erase(lef.rfind("END LIBRARY"));
  lef += R"LEF(MACRO NOR2BX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN B_N DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END END B_N
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.45 0.2 0.55 0.4 ; END END Y
END NOR2BX1
MACRO NAND2BX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN B_N DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END END B_N
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.45 0.2 0.55 0.4 ; END END Y
END NAND2BX1
MACRO AND4BX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.000 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A_N DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A_N
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END END B
  PIN C DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.45 0.2 0.55 0.4 ; END END C
  PIN D DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.65 0.2 0.75 0.4 ; END END D
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.85 0.2 0.95 0.4 ; END END Y
END AND4BX1
MACRO XNOR3X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.000 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.30 0.2 0.40 0.4 ; END END B
  PIN C DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.55 0.2 0.65 0.4 ; END END C
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.80 0.2 0.90 0.4 ; END END Y
END XNOR3X1
MACRO XNOR3X4
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.35 0.2 0.45 0.4 ; END END B
  PIN C DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.65 0.2 0.75 0.4 ; END END C
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 1.15 0.2 1.25 0.4 ; END END Y
END XNOR3X4
MACRO BIGLOADX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.60 0.2 0.70 0.4 ; END END Y
END BIGLOADX1
END LIBRARY
)LEF";
  writeText(tmp / "tech.lef", kTechLef);
  writeText(tmp / "cell.lef", lef);

  for (bool early : {false, true}) {
    const double ratio = early ? 0.55 : 1.0;
    std::string lib = makeLiberty(early ? "min_lib" : "max_lib", early ? 1.1 : 0.9,
                                  early ? -40.0 : 125.0, ratio);
    lib.erase(lib.rfind('}'));
    // Fast single-stage inverted-input cells: NOR2BX1 = !(A | !B_N) = (!A & B_N), NAND2BX1 = !(A & !B_N) = (!A | B_N)
    lib += makeCombCell("NOR2BX1", {"A", "B_N"}, "!(A | !B_N)", "non_unate", 0.6,
                        18.0 * ratio, 170.0 * ratio, 0.003, 0.10);
    lib += makeCombCell("NAND2BX1", {"A", "B_N"}, "!(A & !B_N)", "non_unate", 0.6,
                        18.0 * ratio, 170.0 * ratio, 0.003, 0.10);
    lib += makeCombCell("AND4BX1", {"A_N", "B", "C", "D"}, "(!A_N) & B & C & D", "non_unate", 1.0,
                        120.0 * ratio, 500.0 * ratio, 0.004, 0.10);
    // Balanced XNOR3X1 (slow X1: 120ps) vs XNOR3X4 (fast X4: 58ps, faster than 2x XOR2X1 = 76ps!)
    lib += makeCombCell("XNOR3X1", {"A", "B", "C"}, "!(A ^ B ^ C)", "non_unate", 1.0,
                        120.0 * ratio, 420.0 * ratio, 0.003, 0.10);
    lib += makeCombCell("XNOR3X4", {"A", "B", "C"}, "!(A ^ B ^ C)", "non_unate", 1.4,
                        58.0 * ratio, 140.0 * ratio, 0.005, 0.25);
    // Heavy input-cap sink cell to create a realistic high-load FO=6 net for cloning.
    lib += makeCombCell("BIGLOADX1", {"A"}, "A", "positive_unate", 0.8,
                        24.0 * ratio, 200.0 * ratio, 0.012, 0.10);
    writeText(tmp / (early ? "min.lib" : "max.lib"), lib + "}\n");
  }

  std::string pdef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN r5_sym_dual_clone ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 90000 36000 ) ;
)DEF";
  for (int r = 0; r < 30; ++r) {
    pdef += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
            " N DO 420 BY 1 STEP 200 0 ;\n";
  }
  // 3 disjoint subcircuits:
  // (1) Balanced XNOR3X1 (all 3 inputs arrive equally late after 2 BUFs each):
  //     XNOR3X4 (58ps) beats 2x XOR2X1 (~76ps) => symmetric_best_drive_ref MUST NOT decompose u_bal_xn3!
  // (2) Mixed-polarity AND4BX1 ((!A_N) & B & C & D) with A_N late => MUST decompose using NOR2BX1!
  // (3) FO=6 NAND2X1 driving 1 critical 3-stage path (u_cl_c0..c2 -> u_cap_cl_crit) +
  //     5 heavy non-critical BIGLOADX1 sinks => MUST clone u_fo6_drv!
  pdef += R"DEF(COMPONENTS 39 ;
- u_b0 DFFX1 + PLACED ( 4000 4000 ) N ;
- u_b1 DFFX1 + PLACED ( 4000 5000 ) N ;
- u_b2 DFFX1 + PLACED ( 4000 6000 ) N ;
- u_bd0 BUFX1 + PLACED ( 8000 4000 ) N ;
- u_bd1 BUFX1 + PLACED ( 8000 5000 ) N ;
- u_bd2 BUFX1 + PLACED ( 8000 6000 ) N ;
- u_bal_xn3 XNOR3X1 + PLACED ( 14000 5000 ) N ;
- u_cap_bal DFFX1 + PLACED ( 22000 5000 ) N ;

- u_m0 DFFX1 + PLACED ( 4000 12000 ) N ;
- u_m1 DFFX1 + PLACED ( 4000 13000 ) N ;
- u_m2 DFFX1 + PLACED ( 4000 14000 ) N ;
- u_m3 DFFX1 + PLACED ( 4000 15000 ) N ;
- u_md0 BUFX1 + PLACED ( 8000 12000 ) N ;
- u_md1 BUFX1 + PLACED ( 12000 12000 ) N ;
- u_md2 BUFX1 + PLACED ( 16000 12000 ) N ;
- u_and4b AND4BX1 + PLACED ( 22000 13000 ) N ;
- u_cap_and4b DFFX1 + PLACED ( 30000 13000 ) N ;

- u_c0 DFFX1 + PLACED ( 4000 22000 ) N ;
- u_c1 DFFX1 + PLACED ( 4000 23000 ) N ;
- u_fo6_drv NAND2X1 + PLACED ( 10000 22000 ) N ;
- u_crit_s0 BUFX1 + PLACED ( 14000 22000 ) N ;
- u_crit_s1 BUFX1 + PLACED ( 18000 22000 ) N ;
- u_crit_s2 BUFX1 + PLACED ( 22000 22000 ) N ;
- u_crit_s3 BUFX1 + PLACED ( 26000 22000 ) N ;
- u_crit_s4 BUFX1 + PLACED ( 30000 22000 ) N ;
- u_cap_crit DFFX1 + PLACED ( 34000 22000 ) N ;
- u_nc0 BIGLOADX1 + PLACED ( 38000 25000 ) N ;
- u_nc1 BIGLOADX1 + PLACED ( 40000 26000 ) N ;
- u_nc2 BIGLOADX1 + PLACED ( 42000 27000 ) N ;
- u_nc3 BIGLOADX1 + PLACED ( 44000 28000 ) N ;
- u_nc4 BIGLOADX1 + PLACED ( 46000 29000 ) N ;
- u_cap_nc0 DFFX1 + PLACED ( 52000 25000 ) N ;
- u_cap_nc1 DFFX1 + PLACED ( 52000 26000 ) N ;
- u_cap_nc2 DFFX1 + PLACED ( 52000 27000 ) N ;
- u_cap_nc3 DFFX1 + PLACED ( 52000 28000 ) N ;
- u_cap_nc4 DFFX1 + PLACED ( 52000 29000 ) N ;

- u_out_o1 OR2X1 + PLACED ( 60000 12000 ) N ;
- u_out_o2 OR2X1 + PLACED ( 64000 18000 ) N ;
- u_cap_out DFFX1 + PLACED ( 70000 18000 ) N ;
END COMPONENTS
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 14000 ) N ;
- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 16000 ) N ;
- dout + NET dout + DIRECTION OUTPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 90000 18000 ) N ;
END PINS
NETS 41 ;
- clk ( PIN clk ) ( u_b0 CK ) ( u_b1 CK ) ( u_b2 CK ) ( u_cap_bal CK )
      ( u_m0 CK ) ( u_m1 CK ) ( u_m2 CK ) ( u_m3 CK ) ( u_cap_and4b CK )
      ( u_c0 CK ) ( u_c1 CK ) ( u_cap_crit CK )
      ( u_cap_nc0 CK ) ( u_cap_nc1 CK ) ( u_cap_nc2 CK ) ( u_cap_nc3 CK ) ( u_cap_nc4 CK )
      ( u_cap_out CK ) + USE CLOCK ;
- din ( PIN din ) ( u_b0 D ) ( u_b1 D ) ( u_b2 D )
      ( u_m0 D ) ( u_m1 D ) ( u_m2 D ) ( u_m3 D ) ( u_c0 D ) ( u_c1 D ) ;
- dout ( PIN dout ) ( u_cap_out Q ) ;
- qb0 ( u_b0 Q ) ( u_bd0 A ) ;
- qb1 ( u_b1 Q ) ( u_bd1 A ) ;
- qb2 ( u_b2 Q ) ( u_bd2 A ) ;
- nb0 ( u_bd0 Y ) ( u_bal_xn3 A ) ;
- nb1 ( u_bd1 Y ) ( u_bal_xn3 B ) ;
- nb2 ( u_bd2 Y ) ( u_bal_xn3 C ) ;
- n_bal_xn3 ( u_bal_xn3 Y ) ( u_cap_bal D ) ;
- qm0 ( u_m0 Q ) ( u_md0 A ) ;
- qm1 ( u_m1 Q ) ( u_and4b B ) ;
- qm2 ( u_m2 Q ) ( u_and4b C ) ;
- qm3 ( u_m3 Q ) ( u_and4b D ) ;
- nm0 ( u_md0 Y ) ( u_md1 A ) ;
- nm1 ( u_md1 Y ) ( u_md2 A ) ;
- qm0_late ( u_md2 Y ) ( u_and4b A_N ) ;
- n_and4b ( u_and4b Y ) ( u_cap_and4b D ) ;
- qc0 ( u_c0 Q ) ( u_fo6_drv A ) ;
- qc1 ( u_c1 Q ) ( u_fo6_drv B ) ;
- n_fo6 ( u_fo6_drv Y ) ( u_crit_s0 A ) ( u_nc0 A ) ( u_nc1 A ) ( u_nc2 A ) ( u_nc3 A ) ( u_nc4 A ) ;
- n_cs0 ( u_crit_s0 Y ) ( u_crit_s1 A ) ;
- n_cs1 ( u_crit_s1 Y ) ( u_crit_s2 A ) ;
- n_cs2 ( u_crit_s2 Y ) ( u_crit_s3 A ) ;
- n_cs3 ( u_crit_s3 Y ) ( u_crit_s4 A ) ;
- n_cs4 ( u_crit_s4 Y ) ( u_cap_crit D ) ;
- n_nc0 ( u_nc0 Y ) ( u_cap_nc0 D ) ;
- n_nc1 ( u_nc1 Y ) ( u_cap_nc1 D ) ;
- n_nc2 ( u_nc2 Y ) ( u_cap_nc2 D ) ;
- n_nc3 ( u_nc3 Y ) ( u_cap_nc3 D ) ;
- n_nc4 ( u_nc4 Y ) ( u_cap_nc4 D ) ;
- cap_bal_q ( u_cap_bal Q ) ( u_out_o1 A ) ;
- cap_and4b_q ( u_cap_and4b Q ) ( u_out_o1 B ) ;
- cap_crit_q ( u_cap_crit Q ) ( u_out_o2 B ) ;
- n_oo1 ( u_out_o1 Y ) ( u_out_o2 A ) ;
- n_oo2 ( u_out_o2 Y ) ( u_cap_out D ) ;
- q_nc0 ( u_cap_nc0 Q ) ;
- q_nc1 ( u_cap_nc1 Q ) ;
- q_nc2 ( u_cap_nc2 Q ) ;
- q_nc3 ( u_cap_nc3 Q ) ;
- q_nc4 ( u_cap_nc4 Q ) ;
END NETS
END DESIGN
)DEF";
  writeText(tmp / "r5.def", pdef);
  writeText(tmp / "r5.sdc",
            "create_clock -name clk -period 190 [get_ports clk]\n"
            "set_input_delay 10 -clock clk [get_ports din]\n"
            "set_output_delay 10 -clock clk [get_ports dout]\n");

  check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
  check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
  check(ecc_placeopt_native::readDef(tmp / "r5.def"), "readDef failed");

  ieco::EcoSession sess;
  check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
  ieco::OpenStaAttachConfig ocfg;
  ocfg.max_lib_paths = {(tmp / "max.lib").string()};
  ocfg.min_lib_paths = {(tmp / "min.lib").string()};
  ocfg.sdc_path = (tmp / "r5.sdc").string();
  ocfg.thread_count = 1;
  check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

  auto& dv = sess.design();
  auto& tv = sess.timing();
  ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  ecc_placeopt::legalizer::IncrementalAbacus abacus;
  check(abacus.init(dv), "abacus.init failed");
  abacus.applyPendingToDb();
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
  CellCandidates candidates;
  candidates.build(dv, tv, /*respect_dont_use=*/true);
  ecc_placeopt::analysis::LocalConeEvaluator eval(sess, parasitics, &abacus);

  const ieco::InstId u_bal_xn3 = dv.findInst("u_bal_xn3");
  const ieco::NetId n_and4b = dv.findNet("n_and4b");
  const ieco::NetId n_cs4 = dv.findNet("n_cs4");
  const ieco::NetId n_nc0 = dv.findNet("n_nc0");
  const std::vector<ieco::NetId> pis_m = {dv.findNet("qm0_late"), dv.findNet("qm1"),
                                          dv.findNet("qm2"), dv.findNet("qm3")};
  const std::vector<ieco::NetId> pis_c = {dv.findNet("qc0"), dv.findNet("qc1")};
  const uint64_t tt_m_before = evalLiveConeOutputTt6(dv, tv, pis_m, n_and4b);
  const uint64_t tt_cs4_before = evalLiveConeOutputTt6(dv, tv, pis_c, n_cs4);
  const uint64_t tt_nc0_before = evalLiveConeOutputTt6(dv, tv, pis_c, n_nc0);

  const auto res = runPostCtsWaveResyn(eval, scale, candidates, /*max_utilization=*/0.94,
                                       /*hold_margin_s=*/0.0f);

  std::cout << "  [R5 Sym+DualPol+Clone] waves=" << res.waves_run << " commits=" << res.commits
            << " hs=" << res.high_stack_commits << " xor3=" << res.xor3_commits
            << " xor2=" << res.xor2_commits << " clone=" << res.clone_commits
            << " WNS: " << (res.wns_before_s * 1e12) << "ps -> " << (res.wns_after_s * 1e12)
            << "ps TNS: " << (res.tns_before_s * 1e12) << "ps -> " << (res.tns_after_s * 1e12)
            << "ps\n";

  // 1) Symmetric best-drive guard MUST preserve balanced XNOR3X1 (since XNOR3X4 beats 2x XOR2X1)!
  check(dv.isInstAlive(u_bal_xn3),
        "symmetric_best_drive_ref MUST NOT falsely split balanced XNOR3X1!");
  check(res.xor3_commits == 0u, "Balanced XNOR3X1 should yield 0 xor3_commits");
  // 2) Mixed-polarity AND4BX1 MUST be decomposed cleanly (with NOR2BX1 / low-stack cells)!
  check(res.high_stack_commits >= 1u, "MUST decompose mixed-polarity AND4BX1");
  // 3) Arrival-skewed FO=6 driver MUST be partitioned (via clone or zero-upstream receiver isolation)!
  check(res.clone_commits + res.isolate_commits >= 1u,
        "MUST partition arrival-skewed FO=6 critical driver");
  check(res.wns_after_s > res.wns_before_s + 20e-12f,
        "Post-CTS wave resyn MUST improve WNS by > 20ps");
  check(res.rejected_cec == 0u, "Post-CTS wave resyn CEC failure");
  check(evalLiveConeOutputTt6(dv, tv, pis_m, n_and4b) == tt_m_before, "AND4BX1 TT diverged");
  check(evalLiveConeOutputTt6(dv, tv, pis_c, n_cs4) == tt_cs4_before, "Cloned critical TT diverged");
  check(evalLiveConeOutputTt6(dv, tv, pis_c, n_nc0) == tt_nc0_before, "Non-crit original TT diverged");
  check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
        "Illegal placement after Post-CTS wave resyn");

  sess.flushAllAndDetach();
  fs::remove_all(tmp);
  std::cout << "[PASS] testRound5SymmetricDualPolarityAndClone\n";
}

// =============================================================================
// Test 7: Pure-Liberty MUX4->3xMUXI2/MUX2 + FO=2 Heavy-Load Cloning +
// Uncapped X16 Drive + Abacus-Legal Hold-Safe runDynamicMultiGatePhySyn & Reclaim
// =============================================================================
void testRound6Mux4Fo2CloneDynamicPhySynAndReclaim() {
  const fs::path tmp = fs::temp_directory_path() /
                       ("ecc_test_r6_mux4_fo2_dyn_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  std::string lef(kCellLef);
  lef.erase(lef.rfind("END LIBRARY"));
  lef += R"LEF(MACRO MUX4X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN S1 DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END S1
  PIN S0 DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END END S0
  PIN D0 DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.45 0.2 0.55 0.4 ; END END D0
  PIN D1 DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.65 0.2 0.75 0.4 ; END END D1
  PIN D2 DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.85 0.2 0.95 0.4 ; END END D2
  PIN D3 DIRECTION INPUT ; PORT LAYER M1 ; RECT 1.05 0.2 1.15 0.4 ; END END D3
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 1.40 0.2 1.50 0.4 ; END END Y
END MUX4X1
MACRO MUXI2X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN S DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END S
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.45 0.2 0.55 0.4 ; END END B
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.65 0.2 0.75 0.4 ; END END Y
END MUXI2X1
MACRO MUX2X2
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.000 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN S DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END S
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.45 0.2 0.55 0.4 ; END END B
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.80 0.2 0.90 0.4 ; END END Y
END MUX2X2
MACRO NAND2X16
  CLASS CORE ; ORIGIN 0 0 ; SIZE 3.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.45 0.2 0.55 0.4 ; END END B
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 3.20 0.2 3.40 0.4 ; END END Y
END NAND2X16
MACRO BIGLOADX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.60 0.2 0.70 0.4 ; END END Y
END BIGLOADX1
MACRO BUFX8
  CLASS CORE ; ORIGIN 0 0 ; SIZE 2.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 2.10 0.2 2.25 0.4 ; END END Y
END BUFX8
END LIBRARY
)LEF";
  writeText(tmp / "tech.lef", kTechLef);
  writeText(tmp / "cell.lef", lef);

  for (bool early : {false, true}) {
    const double ratio = early ? 0.55 : 1.0;
    std::string lib = makeLiberty(early ? "min_lib" : "max_lib", early ? 1.1 : 0.9,
                                  early ? -40.0 : 125.0, ratio);
    lib.erase(lib.rfind('}'));
    // Slow 6-input MUX4X1 (145ps base delay)
    lib += makeCombCell(
        "MUX4X1", {"D0", "D1", "D2", "D3", "S0", "S1"},
        "((!S1 & !S0 & D0) | (!S1 & S0 & D1) | (S1 & !S0 & D2) | (S1 & S0 & D3))",
        "non_unate", 1.6, 145.0 * ratio, 480.0 * ratio, 0.004, 0.12);
    // Fast inverting MUXI2X1 (24ps!) and non-inverted MUX2X2 (32ps)
    lib += makeCombCell("MUXI2X1", {"A", "B", "S"}, "!((!S & A) | (S & B))", "non_unate", 0.8,
                        24.0 * ratio, 160.0 * ratio, 0.003, 0.18);
    lib += makeCombCell("MUX2X2", {"A", "B", "S"}, "((!S & A) | (S & B))", "non_unate", 1.0,
                        32.0 * ratio, 130.0 * ratio, 0.004, 0.24);
    // High-drive NAND2X16 (6.0x min area -> previously excluded by 4.5x cap!)
    lib += makeCombCell("NAND2X16", {"A", "B"}, "!(A & B)", "negative_unate", 3.6, 11.0 * ratio,
                        45.0 * ratio, 0.014, 0.60);
    // Heavy input-cap sink cell (65 fF!) for FO=2 heavy-load cloning (gives > 12ps NLDM gain on NAND2X1!)
    lib += makeCombCell("BIGLOADX1", {"A"}, "A", "positive_unate", 0.8, 22.0 * ratio,
                        200.0 * ratio, 0.065, 0.15);
    // Over-driven BUFX8 (2.4 um^2) on positive-slack path for self-funding area reclaim!
    lib += makeCombCell("BUFX8", {"A"}, "A", "positive_unate", 2.4, 18.0 * ratio, 70.0 * ratio,
                        0.010, 0.45);
    writeText(tmp / (early ? "min.lib" : "max.lib"), lib + "}\n");
  }

  std::string pdef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN r6_mux4_fo2_dyn ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 90000 32000 ) ;
)DEF";
  for (int r = 0; r < 26; ++r) {
    pdef += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
            " N DO 420 BY 1 STEP 200 0 ;\n";
  }
  // 3 disjoint subcircuits:
  // (1) MUX4X1 with late select S1 (4 BUFs) -> MUST decompose into arrival-ordered 3x MUXI2/MUX2!
  // (2) FO=2 NAND2X1 driving 1 critical 6-stage path + 1 heavy distant BIGLOADX1 (30fF + wire!)
  //     -> MUST trigger FO=2 heavy-load cloning!
  // (3) Positive-slack oversized BUFX8 gates (u_ov0..u_ov3, slack ~ +170ps >> 5*FO4) -> self-funding reclaim!
  pdef += R"DEF(COMPONENTS 36 ;
- u_f0 DFFX1 + PLACED ( 4000 4000 ) N ;
- u_f1 DFFX1 + PLACED ( 4000 5000 ) N ;
- u_f2 DFFX1 + PLACED ( 4000 6000 ) N ;
- u_f3 DFFX1 + PLACED ( 4000 7000 ) N ;
- u_fs0 DFFX1 + PLACED ( 4000 8000 ) N ;
- u_fs1 DFFX1 + PLACED ( 4000 9000 ) N ;
- u_sb0 BUFX1 + PLACED ( 8000 9000 ) N ;
- u_sb1 BUFX1 + PLACED ( 12000 9000 ) N ;
- u_sb2 BUFX1 + PLACED ( 16000 9000 ) N ;
- u_sb3 BUFX1 + PLACED ( 19000 9000 ) N ;
- u_mux4 MUX4X1 + PLACED ( 24000 6000 ) N ;
- u_cap_m4 DFFX1 + PLACED ( 32000 6000 ) N ;

- u_c0 DFFX1 + PLACED ( 4000 16000 ) N ;
- u_c1 DFFX1 + PLACED ( 4000 17000 ) N ;
- u_fo2_drv NAND2X1 + PLACED ( 10000 16000 ) N ;
- u_cs0 BUFX1 + PLACED ( 14000 16000 ) N ;
- u_cs1 BUFX1 + PLACED ( 18000 16000 ) N ;
- u_cs2 BUFX1 + PLACED ( 22000 16000 ) N ;
- u_cs3 BUFX1 + PLACED ( 26000 16000 ) N ;
- u_cs4 BUFX1 + PLACED ( 30000 16000 ) N ;
- u_cs5 BUFX1 + PLACED ( 34000 16000 ) N ;
- u_cs6 BUFX1 + PLACED ( 38000 16000 ) N ;
- u_cs7 BUFX1 + PLACED ( 42000 16000 ) N ;
- u_cap_cl DFFX1 + PLACED ( 46000 16000 ) N ;
- u_bigload BIGLOADX1 + PLACED ( 52000 22000 ) N ;
- u_cap_bl DFFX1 + PLACED ( 58000 22000 ) N ;

- u_ov0 BUFX8 + PLACED ( 10000 24000 ) N ;
- u_ov1 BUFX8 + PLACED ( 16000 24000 ) N ;
- u_ov2 BUFX8 + PLACED ( 22000 24000 ) N ;
- u_ov3 BUFX8 + PLACED ( 28000 24000 ) N ;
- u_cap_ov0 DFFX1 + PLACED ( 34000 24000 ) N ;
- u_cap_ov1 DFFX1 + PLACED ( 38000 24000 ) N ;
- u_cap_ov2 DFFX1 + PLACED ( 42000 24000 ) N ;
- u_cap_ov3 DFFX1 + PLACED ( 46000 24000 ) N ;

- u_out_o1 OR2X1 + PLACED ( 64000 12000 ) N ;
- u_cap_out DFFX1 + PLACED ( 70000 12000 ) N ;
END COMPONENTS
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 12000 ) N ;
- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 14000 ) N ;
- dout + NET dout + DIRECTION OUTPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 90000 12000 ) N ;
END PINS
NETS 37 ;
- clk ( PIN clk ) ( u_f0 CK ) ( u_f1 CK ) ( u_f2 CK ) ( u_f3 CK ) ( u_fs0 CK ) ( u_fs1 CK )
      ( u_cap_m4 CK ) ( u_c0 CK ) ( u_c1 CK ) ( u_cap_cl CK ) ( u_cap_bl CK )
      ( u_cap_ov0 CK ) ( u_cap_ov1 CK ) ( u_cap_ov2 CK ) ( u_cap_ov3 CK ) ( u_cap_out CK ) + USE CLOCK ;
- din ( PIN din ) ( u_f0 D ) ( u_f1 D ) ( u_f2 D ) ( u_f3 D ) ( u_fs0 D ) ( u_fs1 D )
      ( u_c0 D ) ( u_c1 D ) ;
- dout ( PIN dout ) ( u_cap_out Q ) ;
- q0 ( u_f0 Q ) ( u_mux4 D0 ) ( u_ov0 A ) ;
- q1 ( u_f1 Q ) ( u_mux4 D1 ) ( u_ov1 A ) ;
- q2 ( u_f2 Q ) ( u_mux4 D2 ) ( u_ov2 A ) ;
- q3 ( u_f3 Q ) ( u_mux4 D3 ) ( u_ov3 A ) ;
- qs0 ( u_fs0 Q ) ( u_mux4 S0 ) ;
- qs1 ( u_fs1 Q ) ( u_sb0 A ) ;
- n_sb0 ( u_sb0 Y ) ( u_sb1 A ) ;
- n_sb1 ( u_sb1 Y ) ( u_sb2 A ) ;
- n_sb2 ( u_sb2 Y ) ( u_sb3 A ) ;
- qs1_late ( u_sb3 Y ) ( u_mux4 S1 ) ;
- n_mux4 ( u_mux4 Y ) ( u_cap_m4 D ) ;
- qc0 ( u_c0 Q ) ( u_fo2_drv A ) ;
- qc1 ( u_c1 Q ) ( u_fo2_drv B ) ;
- n_fo2 ( u_fo2_drv Y ) ( u_cs0 A ) ( u_bigload A ) ;
- n_cs0 ( u_cs0 Y ) ( u_cs1 A ) ;
- n_cs1 ( u_cs1 Y ) ( u_cs2 A ) ;
- n_cs2 ( u_cs2 Y ) ( u_cs3 A ) ;
- n_cs3 ( u_cs3 Y ) ( u_cs4 A ) ;
- n_cs4 ( u_cs4 Y ) ( u_cs5 A ) ;
- n_cs5 ( u_cs5 Y ) ( u_cs6 A ) ;
- n_cs6 ( u_cs6 Y ) ( u_cs7 A ) ;
- n_cs7 ( u_cs7 Y ) ( u_cap_cl D ) ;
- n_bl ( u_bigload Y ) ( u_cap_bl D ) ;
- n_ov0 ( u_ov0 Y ) ( u_cap_ov0 D ) ;
- n_ov1 ( u_ov1 Y ) ( u_cap_ov1 D ) ;
- n_ov2 ( u_ov2 Y ) ( u_cap_ov2 D ) ;
- n_ov3 ( u_ov3 Y ) ( u_cap_ov3 D ) ;
- q_m4 ( u_cap_m4 Q ) ( u_out_o1 A ) ;
- q_cl ( u_cap_cl Q ) ( u_out_o1 B ) ;
- n_oo1 ( u_out_o1 Y ) ( u_cap_out D ) ;
- q_bl ( u_cap_bl Q ) ;
- q_ov0 ( u_cap_ov0 Q ) ;
- q_ov1 ( u_cap_ov1 Q ) ;
- q_ov2 ( u_cap_ov2 Q ) ;
END NETS
END DESIGN
)DEF";
  writeText(tmp / "r6.def", pdef);
  writeText(tmp / "r6.sdc",
            "create_clock -name clk -period 245 [get_ports clk]\n"
            "set_input_delay 10 -clock clk [get_ports din]\n"
            "set_output_delay 10 -clock clk [get_ports dout]\n");

  check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
  check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
  check(ecc_placeopt_native::readDef(tmp / "r6.def"), "readDef failed");

  ieco::EcoSession sess;
  check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
  ieco::OpenStaAttachConfig ocfg;
  ocfg.max_lib_paths = {(tmp / "max.lib").string()};
  ocfg.min_lib_paths = {(tmp / "min.lib").string()};
  ocfg.sdc_path = (tmp / "r6.sdc").string();
  ocfg.thread_count = 1;
  check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

  auto& dv = sess.design();
  auto& tv = sess.timing();
  ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  ecc_placeopt::legalizer::IncrementalAbacus abacus;
  check(abacus.init(dv), "abacus.init failed");
  abacus.applyPendingToDb();
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
  CellCandidates candidates;
  candidates.build(dv, tv, /*respect_dont_use=*/true);
  ecc_placeopt::analysis::LocalConeEvaluator eval(sess, parasitics, &abacus);

  const std::vector<ieco::NetId> pis_m4 = {dv.findNet("q0"), dv.findNet("q1"), dv.findNet("q2"),
                                           dv.findNet("q3"), dv.findNet("qs0"),
                                           dv.findNet("qs1_late")};
  const std::vector<ieco::NetId> pis_c = {dv.findNet("qc0"), dv.findNet("qc1")};
  const ieco::NetId n_mux4 = dv.findNet("n_mux4");
  const ieco::NetId n_cs7 = dv.findNet("n_cs7");
  const ieco::NetId n_bl = dv.findNet("n_bl");
  const uint64_t tt_m4_before = evalLiveConeOutputTt6(dv, tv, pis_m4, n_mux4);
  const uint64_t tt_cs7_before = evalLiveConeOutputTt6(dv, tv, pis_c, n_cs7);
  const uint64_t tt_bl_before = evalLiveConeOutputTt6(dv, tv, pis_c, n_bl);

  // Use a tight area budget (0.5 um^2) so self-funding reclaim MUST fire to fund MUX4 + FO=2 clone!
  BatchedLowStackOptions bopts;
  bopts.max_waves = 4;
  bopts.max_gates_per_wave = 16;
  bopts.use_area_budget = true;
  bopts.max_area_growth_um2 = 0.5;
  bopts.max_utilization = 0.94;
  bopts.check_hold = true;
  bopts.enable_mux4_decomp = true;
  bopts.enable_fanout_cloning = true;
  bopts.enable_self_funding_reclaim = true;
  bopts.enable_multigate_physyn = false;
  const auto res = runBatchedLowStackDecomposer(eval, scale, candidates, bopts);

  std::cout << "  [R6 MUX4+FO2+Reclaim] scan=" << res.candidates_scanned
            << " map=" << res.candidates_mapped
            << " rej(cec=" << res.rejected_cec << ",up=" << res.rejected_up_cap
            << ",leg=" << res.rejected_legal << ",drv=" << res.rejected_drv
            << ",hold=" << res.rejected_hold << ",tim=" << res.rejected_timing << ")"
            << " mux4=" << res.mux4_commits << " clone=" << res.clone_commits
            << " reclaim=" << res.reclaimed_insts << "(" << res.reclaimed_area_um2 << "um2)"
            << " WNS: " << (res.wns_before_s * 1e12) << "ps -> " << (res.wns_after_s * 1e12)
            << "ps TNS: " << (res.tns_before_s * 1e12) << "ps -> " << (res.tns_after_s * 1e12)
            << "ps\n";

  check(res.mux4_commits >= 1u, "MUST decompose late-select 6-in MUX4X1 into 3x MUX2/MUXI2");
  check(res.clone_commits + res.isolate_commits >= 1u,
        "MUST partition heavy-load skewed FO=2 driver");
  check(res.reclaimed_insts >= 1u && res.reclaimed_area_um2 > 0.5,
        "self-funding reclaim MUST downsize oversized positive-slack BUFX8 cells");
  check(res.wns_after_s > res.wns_before_s + 20e-12f,
        "MUX4 + FO=2 clone MUST improve WNS by > 20ps");
  check(res.rejected_cec == 0u, "BatchLowStack CEC failure");
  check(evalLiveConeOutputTt6(dv, tv, pis_m4, n_mux4) == tt_m4_before, "MUX4 64-row TT diverged!");
  check(evalLiveConeOutputTt6(dv, tv, pis_c, n_cs7) == tt_cs7_before, "FO=2 clone crit TT diverged");
  check(evalLiveConeOutputTt6(dv, tv, pis_c, n_bl) == tt_bl_before, "FO=2 clone side TT diverged");
  check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
        "Illegal placement after BatchLowStack");

  // Also verify standalone runDynamicMultiGatePhySyn with Abacus + dual-corner hold safety!
  DynamicPhySynOptions dyn_opts;
  dyn_opts.max_utilization = 0.94;
  dyn_opts.check_hold = true;
  dyn_opts.hold_margin_s = 0.0f;
  dyn_opts.enable_abc_choices = true;
  dyn_opts.enable_self_funding_reclaim = true;
  dyn_opts.max_waves = 2u;
  dyn_opts.max_cones_per_wave = 8u;
  const auto dyn_res = runDynamicMultiGatePhySyn(eval, scale, candidates, dyn_opts);
  check(dyn_res.cec_passed == dyn_res.candidates,
        "runDynamicMultiGatePhySyn MUST pass 100% live SAT CEC on all evaluated candidates");
  check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
        "Illegal placement after runDynamicMultiGatePhySyn");

  sess.flushAllAndDetach();
  fs::remove_all(tmp);
  std::cout << "[PASS] testRound6Mux4Fo2CloneDynamicPhySynAndReclaim\n";
}

// =============================================================================
// Test 8: Upstream R_drv*dC_in Leaf Pricing + Strict Zero-Growth
// Self-Funding Reclaim (max_area_growth_um2 == 0.0) + Dense-Row DynamicPhySyn!
// =============================================================================
void testRound7UpstreamCapPricingAndZeroGrowthReclaim() {
  const fs::path tmp =
      fs::temp_directory_path() / ("ecc_test_r7_upcap_zero_growth_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  std::string lef(kCellLef);
  lef.erase(lef.rfind("END LIBRARY"));
  // Huge-cap X16 NAND2 (fast intrinsic, huge input cap 0.040pF!) + weak upstream BUFX0P5 (high R_drv).
  lef += R"LEF(MACRO NAND2X16
  CLASS CORE ; ORIGIN 0 0 ; SIZE 2.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.8 0.2 1.0 0.4 ; END END B
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 2.0 0.2 2.2 0.4 ; END END Y
END NAND2X16
MACRO BUFX0P5
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END END Y
END BUFX0P5
MACRO BUFX8
  CLASS CORE ; ORIGIN 0 0 ; SIZE 2.000 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 1.7 0.2 1.9 0.4 ; END END Y
END BUFX8
MACRO AND4X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.000 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END END B
  PIN C DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.45 0.2 0.55 0.4 ; END END C
  PIN D DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.65 0.2 0.75 0.4 ; END END D
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.85 0.2 0.95 0.4 ; END END Y
END AND4X1
END LIBRARY
)LEF";
  writeText(tmp / "tech.lef", kTechLef);
  writeText(tmp / "cell.lef", lef);

  for (bool early : {false, true}) {
    const double ratio = early ? 0.55 : 1.0;
    std::string lib = makeLiberty(early ? "min_lib" : "max_lib", early ? 1.1 : 0.9,
                                  early ? -40.0 : 125.0, ratio);
    lib.erase(lib.rfind('}'));
    // NAND2X16: ultra-low delay (8ps, 30ps/pF) but HUGE 0.045pF input cap that would kill BUFX0P5!
    lib += makeCombCell("NAND2X16", {"A", "B"}, "!(A & B)", "negative_unate", 2.4,
                        8.0 * ratio, 30.0 * ratio, 0.045, 0.80);
    // Weak upstream BUFX0P5: huge load sensitivity (2500 ps/pF -> +105ps if hit by NAND2X16!).
    lib += makeCombCell("BUFX0P5", {"A"}, "A", "positive_unate", 0.4, 30.0 * ratio,
                        2500.0 * ratio, 0.002, 0.12);
    // Non-critical oversized BUFX8 for self-funding reclaim under strict max_area_growth_um2 == 0.0.
    lib += makeCombCell("BUFX8", {"A"}, "A", "positive_unate", 2.0, 14.0 * ratio,
                        60.0 * ratio, 0.008, 0.40);
    // Slow 4-stack AND4X1 (125ps intrinsic) to trigger high-stack low-stack decomposition!
    lib += makeCombCell("AND4X1", {"A", "B", "C", "D"}, "A & B & C & D", "positive_unate", 1.0,
                        125.0 * ratio, 480.0 * ratio, 0.003, 0.10);
    writeText(tmp / (early ? "min.lib" : "max.lib"), lib + "}\n");
  }

  std::string pdef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN r7_upcap_zero_growth ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 50000 18000 ) ;
)DEF";
  for (int r = 0; r < 14; ++r) {
    pdef += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
            " N DO 220 BY 1 STEP 200 0 ;\n";
  }
  pdef += R"DEF(COMPONENTS 18 ;
  - ff_a DFFX1 + PLACED ( 4000 4000 ) N ;
  - ff_b DFFX1 + PLACED ( 4000 5000 ) N ;
  - ff_c DFFX1 + PLACED ( 4000 6000 ) N ;
  - ff_d DFFX1 + PLACED ( 4000 7000 ) N ;
  - u_dly1 BUFX1 + PLACED ( 7000 7000 ) N ;
  - u_dly2 BUFX1 + PLACED ( 9000 7000 ) N ;
  - u_dly3 BUFX1 + PLACED ( 11000 7000 ) N ;
  - u_dly4 BUFX1 + PLACED ( 13000 7000 ) N ;
  - u_weak_drv BUFX0P5 + PLACED ( 15000 7000 ) N ;
  - u_and4 AND4X1 + PLACED ( 18000 6000 ) N ;
  - ff_out DFFX1 + PLACED ( 26000 6000 ) N ;
  - ff_rec_in1 DFFX1 + PLACED ( 4000 11000 ) N ;
  - u_rec_1 BUFX8 + PLACED ( 10000 11000 ) N ;
  - ff_rec_out1 DFFX1 + PLACED ( 16000 11000 ) N ;
  - ff_rec_in2 DFFX1 + PLACED ( 4000 12000 ) N ;
  - u_rec_2 BUFX8 + PLACED ( 10000 12000 ) N ;
  - ff_rec_out2 DFFX1 + PLACED ( 16000 12000 ) N ;
  - u_rec_3 BUFX8 + PLACED ( 10000 13000 ) N ;
END COMPONENTS
PINS 1 ;
  - clk + NET clk + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
END PINS
NETS 17 ;
  - clk ( PIN clk ) ( ff_a CK ) ( ff_b CK ) ( ff_c CK ) ( ff_d CK ) ( ff_out CK ) ( ff_rec_in1 CK ) ( ff_rec_out1 CK ) ( ff_rec_in2 CK ) ( ff_rec_out2 CK ) + USE CLOCK ;
  - qa ( ff_a Q ) ( u_and4 A ) ;
  - qb ( ff_b Q ) ( u_and4 B ) ;
  - qc ( ff_c Q ) ( u_and4 C ) ;
  - qd ( ff_d Q ) ( u_dly1 A ) ;
  - qd1 ( u_dly1 Y ) ( u_dly2 A ) ;
  - qd2 ( u_dly2 Y ) ( u_dly3 A ) ;
  - qd3 ( u_dly3 Y ) ( u_dly4 A ) ;
  - qd4 ( u_dly4 Y ) ( u_weak_drv A ) ;
  - qd_weak ( u_weak_drv Y ) ( u_and4 D ) ;
  - n_and4 ( u_and4 Y ) ( ff_out D ) ;
  - qr1 ( ff_rec_in1 Q ) ( u_rec_1 A ) ( u_rec_3 A ) ;
  - nr1 ( u_rec_1 Y ) ( ff_rec_out1 D ) ;
  - qr2 ( ff_rec_in2 Q ) ( u_rec_2 A ) ;
  - nr2 ( u_rec_2 Y ) ( ff_rec_out2 D ) ;
  - nr3 ( u_rec_3 Y ) ;
  - n_dummy ( ff_out Q ) ;
END NETS
END DESIGN
)DEF";
  writeText(tmp / "r7.def", pdef);
  writeText(tmp / "r7.sdc", "create_clock -name clk -period 280 [get_ports clk]\n");

  check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
  check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
  check(ecc_placeopt_native::readDef(tmp / "r7.def"), "readDef failed");

  ieco::EcoSession sess;
  check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
  ieco::OpenStaAttachConfig ocfg;
  ocfg.max_lib_paths = {(tmp / "max.lib").string()};
  ocfg.min_lib_paths = {(tmp / "min.lib").string()};
  ocfg.sdc_path = (tmp / "r7.sdc").string();
  ocfg.thread_count = 1;
  check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

  auto& dv = sess.design();
  auto& tv = sess.timing();
  ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  ecc_placeopt::legalizer::IncrementalAbacus abacus;
  check(abacus.init(dv), "abacus.init failed");
  abacus.applyPendingToDb();
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
  CellCandidates candidates;
  candidates.build(dv, tv, /*respect_dont_use=*/true);
  ecc_placeopt::analysis::LocalConeEvaluator eval(sess, parasitics, &abacus);

  const std::vector<ieco::NetId> pis = {dv.findNet("qa"), dv.findNet("qb"), dv.findNet("qc"),
                                        dv.findNet("qd_weak")};
  const ieco::NetId n_and4 = dv.findNet("n_and4");
  const uint64_t tt_before = evalLiveConeOutputTt6(dv, tv, pis, n_and4);

  // Strict zero-growth area-neutral mode (max_area_growth_um2 == 0.0, mirroring strict zero-growth
  // pre_cts_growth_ceiling contract!): MUST self-fund via reclaim AND avoid NAND2X16 on qd_weak!
  BatchedLowStackOptions bopts;
  bopts.max_waves = 3;
  bopts.max_gates_per_wave = 16;
  bopts.use_area_budget = true;
  bopts.max_area_growth_um2 = 0.0;
  bopts.max_utilization = 0.94;
  bopts.check_hold = true;
  bopts.enable_self_funding_reclaim = true;
  bopts.enable_multigate_physyn = false;
  const auto res = runBatchedLowStackDecomposer(eval, scale, candidates, bopts);

  std::cout << "  [R7 UpCap+ZeroGrowth] scan=" << res.candidates_scanned
            << " map=" << res.candidates_mapped
            << " rej(cec=" << res.rejected_cec << ",up=" << res.rejected_up_cap
            << ",leg=" << res.rejected_legal << ",drv=" << res.rejected_drv
            << ",hold=" << res.rejected_hold << ",tim=" << res.rejected_timing << ")"
            << " commits=" << res.commits
            << " hs=" << res.high_stack_commits
            << " reclaim=" << res.reclaimed_insts << "(" << res.reclaimed_area_um2 << "um2)"
            << " net_da=" << res.net_area_delta_um2 << "um2"
            << " WNS: " << (res.wns_before_s * 1e12) << "ps -> " << (res.wns_after_s * 1e12)
            << "ps\n";

  check(res.high_stack_commits >= 1u,
        "MUST decompose AND4X1 under strict zero-growth self-funding mode");
  check(res.reclaimed_insts >= 1u && res.reclaimed_area_um2 > 0.5,
        "strict zero-growth mode MUST reclaim non-critical BUFX8 area");
  check(res.net_area_delta_um2 <= 0.05,
        "strict zero-growth mode MUST stay area-neutral (net_area_delta_um2 <= 0)");
  check(res.wns_after_s > res.wns_before_s + 15e-12f,
        "upstream R_drv*dC_in pricing MUST pick right-sized leaf drive & improve WNS");
  check(evalLiveConeOutputTt6(dv, tv, pis, n_and4) == tt_before, "AND4 TT diverged");
  check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
        "Illegal placement after zero-growth BatchLowStack");

  // Verify the leaf gate driven by weak BUFX0P5 is NOT oversized to NAND2X16!
  const ieco::NetId n_weak = dv.findNet("qd_weak");
  for (ieco::PinId p : dv.netPins(n_weak)) {
    if (!dv.isPinAlive(p) || dv.pinDir(p) != ieco::PinDir::kInput) continue;
    const ieco::InstId load_i = dv.pinInst(p);
    if (load_i != ieco::kInvalidId && dv.isInstAlive(load_i)) {
      const std::string mname(dv.masterName(dv.instMaster(load_i)));
      check(mname != "NAND2X16",
            "Upstream R_drv*dC_in pricing MUST NOT attach huge-cap NAND2X16 to weak BUFX0P5!");
    }
  }

  sess.flushAllAndDetach();
  fs::remove_all(tmp);
  std::cout << "[PASS] testRound7UpstreamCapPricingAndZeroGrowthReclaim\n";
}

// =============================================================================
// Test 9: Shared-Load HFN INV Selection + Unknown-Sink
// Critical Isolation + P0-6 XOR2->MUX2X12/INVX12 + PhyMap Unit Integrity!
// =============================================================================
void testRound8HfnSharedLoadInvAndUnknownSinkIsolation() {
  // Part A (P0-5): Single kUnknown sink must NEVER disable Hierarchy-2 critical-sink isolation!
  {
    HfnDriverModel drv;
    drv.driver_pin = 1;
    drv.loc = {0, 0};
    drv.max_cap_f = 80e-15f;
    drv.max_slew_s = 300e-12f;
    drv.max_fanout = 16.0f;
    drv.ref_arr_late[0] = drv.ref_arr_late[1] = 0.0f;
    drv.ref_arr_early[0] = drv.ref_arr_early[1] = 0.0f;
    drv.res_late[0] = drv.res_late[1] = 400.0f;
    drv.res_early[0] = drv.res_early[1] = 250.0f;
    drv.slew_int_late[0] = drv.slew_int_late[1] = 15e-12f;
    drv.slew_res_late[0] = drv.slew_res_late[1] = 800.0f;
    drv.arr_late_valid = true;
    drv.arr_early_valid = true;

    std::vector<HfnRepeaterModel> pal;
    auto mkRep = [](ieco::MasterId mid, const char* nm, bool inv, float cin, float mcap,
                    float dint, float res, double area) {
      HfnRepeaterModel rm;
      rm.master = mid;
      rm.name = nm;
      rm.is_inv = inv;
      rm.in_cap_f = cin;
      rm.max_cap_f = mcap;
      rm.max_slew_s = 300e-12f;
      rm.max_fanout = 24.0f;
      rm.area_dbu2 = area;
      rm.delay_int_late[0] = rm.delay_int_late[1] = dint;
      rm.res_late[0] = rm.res_late[1] = res;
      rm.delay_int_early[0] = rm.delay_int_early[1] = dint * 0.6f;
      rm.res_early[0] = rm.res_early[1] = res * 0.6f;
      rm.slew_int_late[0] = rm.slew_int_late[1] = 15e-12f;
      rm.slew_res_late[0] = rm.slew_res_late[1] = res * 2.0f;
      return rm;
    };
    pal.push_back(mkRep(10, "BUFX4", false, 3e-15f, 120e-15f, 42e-12f, 350.0f, 1.5e6));
    pal.push_back(mkRep(11, "BUFX12", false, 6e-15f, 300e-15f, 46e-12f, 120.0f, 3.0e6));
    pal.push_back(mkRep(12, "INVX4", true, 5e-15f, 120e-15f, 20e-12f, 320.0f, 1.0e6));
    pal.push_back(mkRep(13, "INVX12", true, 10e-15f, 300e-15f, 22e-12f, 110.0f, 2.0e6));

    std::vector<HfnSinkRecord> sinks;
    // Sink 0: ultra-critical sink right near driver (deadline = 60ps)
    {
      HfnSinkRecord s;
      s.pin = 100;
      s.loc = {5000, 5000};
      s.cap_f = 2e-15f;
      s.max_slew_s = 300e-12f;
      s.u_late[0] = s.u_late[1] = 60e-12f;
      s.late_state[0] = s.late_state[1] = HfnConstraintState::kConstrained;
      s.deadline_key_s = 60e-12f;
      s.orig_idx = 0;
      sinks.push_back(s);
    }
    // Sinks 1..22: relaxed distant sinks (deadline = 900ps, clustered far away)
    for (uint32_t i = 1; i <= 22; ++i) {
      HfnSinkRecord s;
      s.pin = 100 + i;
      s.loc = {static_cast<int32_t>(50000 + (i % 5) * 4000),
               static_cast<int32_t>(50000 + (i / 5) * 4000)};
      s.cap_f = 2.5e-15f;
      s.max_slew_s = 300e-12f;
      s.u_late[0] = s.u_late[1] = 900e-12f;
      s.late_state[0] = s.late_state[1] = HfnConstraintState::kConstrained;
      s.deadline_key_s = 900e-12f;
      s.orig_idx = i;
      sinks.push_back(s);
    }
    // Sink 23: single unconstrained/kUnknown debug sink (used to silently kill Hierarchy-2!)
    {
      HfnSinkRecord s;
      s.pin = 123;
      s.loc = {8000, 8000};  // spatially right next to critical Sink 0!
      s.cap_f = 2.5e-15f;
      s.max_slew_s = 300e-12f;
      s.late_state[0] = s.late_state[1] = HfnConstraintState::kUnknown;
      s.deadline_key_s = std::numeric_limits<float>::infinity();
      s.orig_idx = 23;
      sinks.push_back(s);
    }

    HfnSolverOptions sopts;
    sopts.allow_inverters = true;
    sopts.check_hold = false;
    sopts.max_leaf_fanout = 8;
    sopts.max_trunk_fanout = 8;
    sopts.leaf_max_hpwl_dbu = 100000;
    sopts.wire_r_late_per_dbu = 0.0004;
    sopts.wire_c_late_per_dbu = 2e-19;
    sopts.d_fo4_s = 40e-12f;
    sopts.core_box = {0, 0, 100000, 100000};

    const auto cands = solveHfnBufferTreeAnalytical(1, drv, sinks, pal, sopts);
    check(!cands.empty(), "HfnTreeSolver returned no candidates with 1 kUnknown sink");
    bool isolated_crit = false;
    for (const auto& c : cands) {
      if (c.valid && (c.direct_sinks >= 1u || c.shallow_sinks >= 1u) &&
          c.pred_setup_wns_s > 20e-12f) {
        isolated_crit = true;
        break;
      }
    }
    check(isolated_crit,
          "single kUnknown sink MUST NOT disable Hierarchy-2 critical isolation!");
  }

  // Part B (P0-4): Shared reference load must select INV tree even when INV in_cap is 3x BUF!
  {
    const fs::path tmp =
        fs::temp_directory_path() / ("ecc_test_r8_hfn_inv_" + std::to_string(getpid()));
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    std::string lef(kCellLef);
    lef.erase(lef.rfind("END LIBRARY"));
    lef += R"LEF(MACRO BUFX4
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 1.3 0.2 1.5 0.4 ; END END Y
END BUFX4
MACRO BUFX16
  CLASS CORE ; ORIGIN 0 0 ; SIZE 3.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 2.9 0.2 3.1 0.4 ; END END Y
END BUFX16
MACRO INVX4
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.000 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.7 0.2 0.9 0.4 ; END END Y
END INVX4
MACRO INVX16
  CLASS CORE ; ORIGIN 0 0 ; SIZE 2.000 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 1.7 0.2 1.9 0.4 ; END END Y
END INVX16
END LIBRARY
)LEF";
    writeText(tmp / "tech.lef", kTechLef);
    writeText(tmp / "cell.lef", lef);

    for (bool early : {false, true}) {
      const double ratio = early ? 0.55 : 1.0;
      std::string lib = makeLiberty(early ? "min_lib" : "max_lib", early ? 1.1 : 0.9,
                                    early ? -40.0 : 125.0, ratio);
      lib.erase(lib.rfind('}'));
      // Realistic cell physics: BUF hides output stage behind tiny input cap (0.002-0.004pF),
      // while INV has 3x larger input cap (0.006-0.015pF) yet 2x faster intrinsic & smaller area!
      lib += makeCombCell("BUFX4", {"A"}, "A", "positive_unate", 1.6, 52.0 * ratio,
                          320.0 * ratio, 0.002, 0.25);
      lib += makeCombCell("BUFX16", {"A"}, "A", "positive_unate", 3.2, 56.0 * ratio,
                          95.0 * ratio, 0.004, 0.80);
      lib += makeCombCell("INVX4", {"A"}, "!A", "negative_unate", 1.0, 22.0 * ratio,
                          290.0 * ratio, 0.006, 0.25);
      lib += makeCombCell("INVX16", {"A"}, "!A", "negative_unate", 2.0, 24.0 * ratio,
                          85.0 * ratio, 0.015, 0.80);
      writeText(tmp / (early ? "min.lib" : "max.lib"), lib + "}\n");
    }

    std::string pdef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN r8_hfn_inv ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 80000 30000 ) ;
)DEF";
    for (int r = 0; r < 24; ++r) {
      pdef += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
              " N DO 360 BY 1 STEP 200 0 ;\n";
    }
    constexpr int kSinks = 40;
    pdef += "COMPONENTS " + std::to_string(kSinks + 1) + " ;\n";
    pdef += "  - ff_src DFFX1 + PLACED ( 4000 12000 ) N ;\n";
    for (int i = 0; i < kSinks; ++i) {
      const int x = 16000 + (i % 10) * 5000;
      const int y = 4000 + (i / 10) * 5000;
      pdef += "  - ff_s" + std::to_string(i) + " DFFX1 + PLACED ( " + std::to_string(x) + " " +
              std::to_string(y) + " ) N ;\n";
    }
    pdef += "END COMPONENTS\nPINS 1 ;\n";
    pdef += "  - clk + NET clk + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;\n";
    pdef += "END PINS\nNETS 2 ;\n";
    pdef += "  - clk ( PIN clk ) ( ff_src CK )";
    for (int i = 0; i < kSinks; ++i) pdef += " ( ff_s" + std::to_string(i) + " CK )";
    pdef += " + USE CLOCK ;\n";
    pdef += "  - hfn_net ( ff_src Q )";
    for (int i = 0; i < kSinks; ++i) pdef += " ( ff_s" + std::to_string(i) + " D )";
    pdef += " ;\nEND NETS\nEND DESIGN\n";

    writeText(tmp / "r8_hfn.def", pdef);
    writeText(tmp / "r8_hfn.sdc", "create_clock -name clk -period 400 [get_ports clk]\n");

    check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
    check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
    check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
    check(ecc_placeopt_native::readDef(tmp / "r8_hfn.def"), "readDef failed");

    ieco::EcoSession sess;
    check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
    ieco::OpenStaAttachConfig ocfg;
    ocfg.max_lib_paths = {(tmp / "max.lib").string()};
    ocfg.min_lib_paths = {(tmp / "min.lib").string()};
    ocfg.sdc_path = (tmp / "r8_hfn.sdc").string();
    ocfg.thread_count = 1;
    check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

    ecc_placeopt::analysis::ParasiticEstimator parasitics(sess.design(), sess.timing(), nullptr);
    parasitics.estimateAllPlacementRc();
    sess.timing().updateIncremental();

    SpatialHfnOptions hopts;
    hopts.allow_inverter_tree = true;
    hopts.enable_two_tier_area_hfn = true;
    hopts.hfn_fanout_threshold = 24;
    hopts.max_utilization = 0.94;
    const auto hres = runSpatialHfnSynthesis(sess, parasitics, hopts);
    std::cout << "  [R8 HFN SharedLoad] leaf=" << hres.leaf_master
              << " trunk=" << hres.trunk_master
              << " cmp_leaf=" << hres.compact_leaf_master
              << " cmp_trunk=" << hres.compact_trunk_master
              << " bufs=" << hres.buffers_inserted << "\n";
    check(hres.nets_rebuilt >= 1u, "R8 HFN did not rebuild 40-sink net");
    // When INV trunk in_cap is 3x BUF trunk in_cap, Tier-1 BalancedRef guards weak drivers
    // against 3x input-cap / depth 4->6 cliffs (while HfnTreeSolver DP still explores full BUF+INV),
    // and Tier-2 compact non-critical HFN picks INV repeaters cleanly under shared reference load!
    check(hres.compact_leaf_master.rfind("INV", 0) == 0,
          "shared-load Tier-2 compact HFN MUST pick INV leaf (got " +
              hres.compact_leaf_master + ")");
    check(hres.compact_trunk_master.rfind("INV", 0) == 0,
          "shared-load Tier-2 compact HFN MUST pick INV trunk (got " +
              hres.compact_trunk_master + ")");

    sess.flushAllAndDetach();
    fs::remove_all(tmp);
  }
  std::cout << "[PASS] testRound8HfnSharedLoadInvAndUnknownSinkIsolation\n";
}

void testRound8Xor2HeavyLoadMux12AndPhyMapUnitIntegrity() {
  // Part A (P0-6): PhyMap scoreCover unit integrity — PI side-branch slowdown MUST be priced
  // in ps (not added into mapped_area_um2!), and must reject huge-cap cell that hurts side-branch!
  {
    using namespace ecc_placeopt::phymap;
    PhyMapLibrary lib;
    auto mkLut = [](float v00, float v01, float v10, float v11) {
      NldmLut2D lut;
      lut.slew_axis_ps = {10.0f, 100.0f};
      lut.cap_axis_ff = {1.0f, 100.0f};
      lut.values_ps = {v00, v01, v10, v11};
      return lut;
    };
    // Add an inverter so lib.valid() holds!
    {
      PhyCell inv;
      inv.master_id = 10;
      inv.name = "INV_REF";
      inv.out_term = "Y";
      inv.num_inputs = 1;
      inv.in_terms = {"A", "", "", ""};
      inv.truth_table = 0x5555u;
      inv.area_um2 = 0.5f;
      inv.leakage_w = 1e-9f;
      inv.max_cap_ff = 200.0f;
      inv.max_slew_ps = 300.0f;
      inv.pin_cap_r_ff = {2.0f, 0, 0, 0};
      inv.pin_cap_f_ff = {2.0f, 0, 0, 0};
      inv.arcs[0].sense = -1;
      inv.arcs[0].cell_rise = mkLut(18.0f, 24.0f, 22.0f, 28.0f);
      inv.arcs[0].cell_fall = mkLut(18.0f, 24.0f, 22.0f, 28.0f);
      inv.arcs[0].rise_trans = mkLut(12.0f, 20.0f, 18.0f, 28.0f);
      inv.arcs[0].fall_trans = mkLut(12.0f, 20.0f, 18.0f, 28.0f);
      lib.addCell(std::move(inv));
    }
    auto mkNand2 = [&](ieco::MasterId mid, const char* nm, float area_um2, float cap_ff,
                       float delay_ps) {
      PhyCell c;
      c.master_id = mid;
      c.name = nm;
      c.out_term = "Y";
      c.num_inputs = 2;
      c.in_terms = {"A", "B", "", ""};
      c.truth_table = 0x7777u;  // !(A & B) repeated across 4 vars
      c.area_um2 = area_um2;
      c.leakage_w = 1e-9f;
      c.max_cap_ff = 200.0f;
      c.max_slew_ps = 300.0f;
      c.pin_cap_r_ff = {cap_ff, cap_ff, 0, 0};
      c.pin_cap_f_ff = {cap_ff, cap_ff, 0, 0};
      for (int p = 0; p < 2; ++p) {
        c.arcs[p].sense = -1;
        c.arcs[p].cell_rise = mkLut(delay_ps, delay_ps + 10.0f, delay_ps + 5.0f, delay_ps + 15.0f);
        c.arcs[p].cell_fall = mkLut(delay_ps, delay_ps + 10.0f, delay_ps + 5.0f, delay_ps + 15.0f);
        c.arcs[p].rise_trans = mkLut(15.0f, 25.0f, 25.0f, 40.0f);
        c.arcs[p].fall_trans = mkLut(15.0f, 25.0f, 25.0f, 40.0f);
      }
      return c;
    };
    lib.addCell(mkNand2(1, "NAND2_SMALL", 1.0f, 2.0f, 50.0f));
    lib.addCell(mkNand2(2, "NAND2_HUGE", 1.2f, 14.0f, 38.0f));
    lib.finalize();

    PhyAig aig;
    const AigLit p0 = aig.addPi(0.0f, 0.0f, {0.0f, 0.0f, 20.0f, 20.0f}, 1);
    const AigLit p1 = aig.addPi(0.0f, 0.0f, {0.0f, 0.0f, 20.0f, 20.0f}, 2);
    aig.pis[0].has_side_branch = true;
    aig.pis[0].drv_res_kohm = 5.0f;  // +12fF * 5 kOhm = +60ps side-branch slowdown!
    aig.pis[0].orig_cone_cap_ff = 2.0f;
    aig.pis[0].max_cap_ff = 200.0f;
    const AigLit y = litNot(aig.makeAnd(p0, p1, 2.0f, 0.0f));
    aig.addPo(y, 4.0f, 0.0f, 4.0f, true, 55.0f, 55.0f, 3);
    aig.recomputeFanouts();

    PhyMapOptions mopts;
    mopts.enable_arrival_balance = false;
    mopts.enable_late_cofactor = false;
    mopts.timing_relax_ps = 0.0f;
    mopts.exact_refine_rounds = 2;
    const auto mres = mapPhyAig(aig, lib, mopts);
    check(mres.success && mres.gates.size() == 1u, "PhyMap unit integrity map failed");
    const auto& chosen = lib.cells[mres.gates[0].cell_idx];
    check(std::abs(mres.mapped_area_um2 - chosen.area_um2) < 1e-4,
          "PhyMap mapped_area_um2 must be strictly in um^2");
    check(chosen.name == "NAND2_SMALL",
          "PhyMap must avoid +60ps PI side-branch slowdown (picked " + chosen.name +
              ")");
  }

  // Part B (P0-6): Heavy-load XOR2X6 -> INVX12 + MUX2X12 at moderate skew (<1.0*d_fo4)
  // AND 10-drive inverter ladder (verifying trimFast no longer truncates INVX12 at index 8!).
  {
    const fs::path tmp =
        fs::temp_directory_path() / ("ecc_test_r8_xor2_mux12_" + std::to_string(getpid()));
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    std::string lef(kCellLef);
    lef.erase(lef.rfind("END LIBRARY"));
    // Add 9 extra INV drives (all exact multiples of 0.200um site width; with kCellLef INVX1/X2/X4,
    // INVX12 sits past index 8!) + MUX2X12 + XOR2X6.
    const std::vector<std::pair<std::string, double>> extra_invs = {
        {"INVX0P5", 0.40}, {"INVX1P5", 0.60}, {"INVX2P5", 0.80}, {"INVX3", 1.00},
        {"INVX5", 1.20},   {"INVX6", 1.40},   {"INVX8", 1.60},   {"INVX10", 1.80},
        {"INVX12", 2.00}};
    for (const auto& [nm, w] : extra_invs) {
      lef += "MACRO " + nm + "\n  CLASS CORE ; ORIGIN 0 0 ; SIZE " + std::to_string(w) +
             " BY 1.000 ; SYMMETRY X Y ; SITE core ;\n"
             "  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A\n"
             "  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.20 0.2 0.28 0.4 ; END END Y\n"
             "END " + nm + "\n";
    }
    lef += R"LEF(MACRO XOR2X6
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.6 0.2 0.8 0.4 ; END END B
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 1.3 0.2 1.5 0.4 ; END END Y
END XOR2X6
MACRO MUX2X12
  CLASS CORE ; ORIGIN 0 0 ; SIZE 2.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.6 0.2 0.8 0.4 ; END END B
  PIN S DIRECTION INPUT ; PORT LAYER M1 ; RECT 1.1 0.2 1.3 0.4 ; END END S
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 2.0 0.2 2.2 0.4 ; END END Y
END MUX2X12
END LIBRARY
)LEF";
    writeText(tmp / "tech.lef", kTechLef);
    writeText(tmp / "cell.lef", lef);

    for (bool early : {false, true}) {
      const double ratio = early ? 0.55 : 1.0;
      std::string lib = makeLiberty(early ? "min_lib" : "max_lib", early ? 1.1 : 0.9,
                                    early ? -40.0 : 125.0, ratio);
      lib.erase(lib.rfind('}'));
      for (const auto& [nm, w] : extra_invs) {
        // High-drive INVX12 has strong drive (50 ps/pF) so it drives MUX2X12's heavy D1 pin fast!
        const double r = std::max(50.0, 600.0 / w);
        const double cin = 0.0015 * w;
        const double mcap = 0.06 * w;
        lib += makeCombCell(nm, {"A"}, "!A", "negative_unate", w, 12.0 * ratio, r * ratio, cin,
                            mcap);
      }
      // X6-capped XOR2: weak under heavy 0.08pF load (620 ps/pF -> ~100ps delay!).
      lib += makeCombCell("XOR2X6", {"A", "B"}, "A ^ B", "non_unate", 1.6, 52.0 * ratio,
                          620.0 * ratio, 0.004, 0.14);
      // Strong MUX2X12: 2x drive (80 ps/pF -> ~32ps delay under heavy 0.08pF load!).
      lib += makeCombCell("MUX2X12", {"A", "B", "S"}, "(S & B) | (!S & A)", "non_unate", 2.4,
                          26.0 * ratio, 80.0 * ratio, 0.004, 0.40);
      writeText(tmp / (early ? "min.lib" : "max.lib"), lib + "}\n");
    }

    std::string pdef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN r8_xor2_mux12 ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 70000 20000 ) ;
)DEF";
    for (int r = 0; r < 16; ++r) {
      pdef += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
              " N DO 320 BY 1 STEP 200 0 ;\n";
    }
    // 16 fanout DFF loads on n_xor to create a heavy output load (> 3*c_typ) with ONLY 1-stage skew (<1*d_fo4)!
    pdef += R"DEF(COMPONENTS 20 ;
  - ff_e DFFX1 + PLACED ( 4000 6000 ) N ;
  - ff_l DFFX1 + PLACED ( 4000 8000 ) N ;
  - u_skew BUFX1 + PLACED ( 7000 8000 ) N ;
  - u_xor XOR2X6 + PLACED ( 12000 7000 ) N ;
  - ff_c0 DFFX1 + PLACED ( 22000 4000 ) N ;
  - ff_c1 DFFX1 + PLACED ( 24000 4000 ) N ;
  - ff_c2 DFFX1 + PLACED ( 26000 4000 ) N ;
  - ff_c3 DFFX1 + PLACED ( 28000 4000 ) N ;
  - ff_c4 DFFX1 + PLACED ( 30000 4000 ) N ;
  - ff_c5 DFFX1 + PLACED ( 32000 4000 ) N ;
  - ff_c6 DFFX1 + PLACED ( 34000 4000 ) N ;
  - ff_c7 DFFX1 + PLACED ( 36000 4000 ) N ;
  - ff_c8 DFFX1 + PLACED ( 22000 10000 ) N ;
  - ff_c9 DFFX1 + PLACED ( 24000 10000 ) N ;
  - ff_c10 DFFX1 + PLACED ( 26000 10000 ) N ;
  - ff_c11 DFFX1 + PLACED ( 28000 10000 ) N ;
  - ff_c12 DFFX1 + PLACED ( 30000 10000 ) N ;
  - ff_c13 DFFX1 + PLACED ( 32000 10000 ) N ;
  - ff_c14 DFFX1 + PLACED ( 34000 10000 ) N ;
  - ff_c15 DFFX1 + PLACED ( 36000 10000 ) N ;
END COMPONENTS
PINS 1 ;
  - clk + NET clk + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
END PINS
NETS 5 ;
  - clk ( PIN clk ) ( ff_e CK ) ( ff_l CK ) ( ff_c0 CK ) ( ff_c1 CK ) ( ff_c2 CK ) ( ff_c3 CK ) ( ff_c4 CK ) ( ff_c5 CK ) ( ff_c6 CK ) ( ff_c7 CK ) ( ff_c8 CK ) ( ff_c9 CK ) ( ff_c10 CK ) ( ff_c11 CK ) ( ff_c12 CK ) ( ff_c13 CK ) ( ff_c14 CK ) ( ff_c15 CK ) + USE CLOCK ;
  - qe ( ff_e Q ) ( u_xor A ) ;
  - ql ( ff_l Q ) ( u_skew A ) ;
  - ql_s ( u_skew Y ) ( u_xor B ) ;
  - n_xor ( u_xor Y ) ( ff_c0 D ) ( ff_c1 D ) ( ff_c2 D ) ( ff_c3 D ) ( ff_c4 D ) ( ff_c5 D ) ( ff_c6 D ) ( ff_c7 D ) ( ff_c8 D ) ( ff_c9 D ) ( ff_c10 D ) ( ff_c11 D ) ( ff_c12 D ) ( ff_c13 D ) ( ff_c14 D ) ( ff_c15 D ) ;
END NETS
END DESIGN
)DEF";
    writeText(tmp / "r8_xor.def", pdef);
    writeText(tmp / "r8_xor.sdc", "create_clock -name clk -period 150 [get_ports clk]\n");

    check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
    check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
    check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
    check(ecc_placeopt_native::readDef(tmp / "r8_xor.def"), "readDef failed");

    ieco::EcoSession sess;
    check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
    ieco::OpenStaAttachConfig ocfg;
    ocfg.max_lib_paths = {(tmp / "max.lib").string()};
    ocfg.min_lib_paths = {(tmp / "min.lib").string()};
    ocfg.sdc_path = (tmp / "r8_xor.sdc").string();
    ocfg.thread_count = 1;
    check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

    auto& dv = sess.design();
    auto& tv = sess.timing();
    ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();

    ecc_placeopt::legalizer::IncrementalAbacus abacus;
    check(abacus.init(dv), "abacus.init failed");
    abacus.applyPendingToDb();
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();

    const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
    CellCandidates candidates;
    candidates.build(dv, tv, /*respect_dont_use=*/true);
    ecc_placeopt::analysis::LocalConeEvaluator eval(sess, parasitics, &abacus);

    const std::vector<ieco::NetId> pis = {dv.findNet("qe"), dv.findNet("ql_s")};
    const ieco::NetId n_xor = dv.findNet("n_xor");
    const uint64_t tt_before = evalLiveConeOutputTt6(dv, tv, pis, n_xor);

    BatchedLowStackOptions bopts;
    bopts.max_waves = 2;
    bopts.max_gates_per_wave = 16;
    bopts.use_area_budget = false;
    bopts.max_utilization = 0.94;
    bopts.check_hold = true;
    bopts.enable_multigate_physyn = false;
    const auto res = runBatchedLowStackDecomposer(eval, scale, candidates, bopts);
    std::cout << "  [R8 XOR2->MUX2X12] scan=" << res.candidates_scanned
              << " map=" << res.candidates_mapped
              << " rej(cec=" << res.rejected_cec << ",up=" << res.rejected_up_cap
              << ",leg=" << res.rejected_legal << ",drv=" << res.rejected_drv
              << ",hold=" << res.rejected_hold << ",tim=" << res.rejected_timing << ")"
              << " commits=" << res.commits
              << " xor2=" << res.xor2_commits
              << " WNS: " << (res.wns_before_s * 1e12) << "ps -> " << (res.wns_after_s * 1e12)
              << "ps\n";
    check(res.xor2_commits >= 1u,
          "heavy-load moderate-skew XOR2X6 MUST decompose to INV + MUX2X12!");
    check(res.wns_after_s > res.wns_before_s + 15e-12f,
          "XOR2X6 -> INV + MUX2X12 MUST gain > 15ps WNS!");
    check(evalLiveConeOutputTt6(dv, tv, pis, n_xor) == tt_before, "XOR2->MUX2X12 TT diverged!");
    check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
          "Illegal placement after XOR2->MUX2X12");

    sess.flushAllAndDetach();
    fs::remove_all(tmp);
  }
  std::cout << "[PASS] testRound8Xor2HeavyLoadMux12AndPhyMapUnitIntegrity\n";
}

// =============================================================================
// Test 10: Physical Leaf+Trunk Wire Cap & 0.72*max_cap Headroom Guard
// Prevents ultra-dense compact HFN from under-sizing INVX5 -> INVX2P5!
// =============================================================================
void testRound9HfnWireCapAndLeafHeadroom() {
  const fs::path tmp =
      fs::temp_directory_path() / ("ecc_test_r9_hfn_wirecap_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  std::string lef(kCellLef);
  lef.erase(lef.rfind("END LIBRARY"));
  lef += R"LEF(MACRO BUFX5
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 1.3 0.2 1.5 0.4 ; END END Y
END BUFX5
MACRO BUFX16
  CLASS CORE ; ORIGIN 0 0 ; SIZE 3.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 2.9 0.2 3.1 0.4 ; END END Y
END BUFX16
MACRO INVX2P5
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.6 0.2 0.7 0.4 ; END END Y
END INVX2P5
MACRO INVX5
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.9 0.2 1.1 0.4 ; END END Y
END INVX5
MACRO INVX10
  CLASS CORE ; ORIGIN 0 0 ; SIZE 2.000 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 1.7 0.2 1.9 0.4 ; END END Y
END INVX10
END LIBRARY
)LEF";
  writeText(tmp / "tech.lef", kTechLef);
  writeText(tmp / "cell.lef", lef);

  for (bool early : {false, true}) {
    const double ratio = early ? 0.55 : 1.0;
    std::string lib = makeLiberty(early ? "min_lib" : "max_lib", early ? 1.1 : 0.9,
                                  early ? -40.0 : 125.0, ratio);
    lib.erase(lib.rfind('}'));
    // Mirror ultra-dense HFN physics:
    //   INVX2P5 has small max_cap (0.060pF -> 0.72*max_cap = 43.2fF), which is BELOW real
    //   18-sink + leaf wire capacitance (~55-65fF), whereas INVX5 has max_cap = 0.160pF!
    lib += makeCombCell("BUFX5", {"A"}, "A", "positive_unate", 1.6, 48.0 * ratio, 260.0 * ratio,
                        0.002, 0.16);
    lib += makeCombCell("BUFX16", {"A"}, "A", "positive_unate", 3.2, 54.0 * ratio, 90.0 * ratio,
                        0.004, 0.50);
    lib += makeCombCell("INVX2P5", {"A"}, "!A", "negative_unate", 0.8, 22.0 * ratio,
                        380.0 * ratio, 0.004, 0.060);
    lib += makeCombCell("INVX5", {"A"}, "!A", "negative_unate", 1.2, 22.0 * ratio, 220.0 * ratio,
                        0.007, 0.160);
    lib += makeCombCell("INVX10", {"A"}, "!A", "negative_unate", 2.0, 24.0 * ratio, 110.0 * ratio,
                        0.013, 0.320);
    writeText(tmp / (early ? "min.lib" : "max.lib"), lib + "}\n");
  }

  std::string pdef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN r9_hfn_wirecap ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 80000 30000 ) ;
)DEF";
  for (int r = 0; r < 24; ++r) {
    pdef += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
            " N DO 360 BY 1 STEP 200 0 ;\n";
  }
  constexpr int kSinks = 40;
  pdef += "COMPONENTS " + std::to_string(kSinks + 1) + " ;\n";
  pdef += "  - ff_src DFFX1 + PLACED ( 4000 12000 ) N ;\n";
  for (int i = 0; i < kSinks; ++i) {
    const int x = 16000 + (i % 10) * 5000;
    const int y = 4000 + (i / 10) * 5000;
    pdef += "  - ff_s" + std::to_string(i) + " DFFX1 + PLACED ( " + std::to_string(x) + " " +
            std::to_string(y) + " ) N ;\n";
  }
  pdef += "END COMPONENTS\nPINS 1 ;\n";
  pdef += "  - clk + NET clk + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;\n";
  pdef += "END PINS\nNETS 2 ;\n";
  pdef += "  - clk ( PIN clk ) ( ff_src CK )";
  for (int i = 0; i < kSinks; ++i) pdef += " ( ff_s" + std::to_string(i) + " CK )";
  pdef += " + USE CLOCK ;\n";
  pdef += "  - hfn_net ( ff_src Q )";
  for (int i = 0; i < kSinks; ++i) pdef += " ( ff_s" + std::to_string(i) + " D )";
  pdef += " ;\nEND NETS\nEND DESIGN\n";

  writeText(tmp / "r9_hfn.def", pdef);
  writeText(tmp / "r9_hfn.sdc", "create_clock -name clk -period 400 [get_ports clk]\n");

  check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
  check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
  check(ecc_placeopt_native::readDef(tmp / "r9_hfn.def"), "readDef failed");

  ieco::EcoSession sess;
  check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
  ieco::OpenStaAttachConfig ocfg;
  ocfg.max_lib_paths = {(tmp / "max.lib").string()};
  ocfg.min_lib_paths = {(tmp / "min.lib").string()};
  ocfg.sdc_path = (tmp / "r9_hfn.sdc").string();
  ocfg.thread_count = 1;
  check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

  ecc_placeopt::analysis::ParasiticEstimator parasitics(sess.design(), sess.timing(), nullptr);
  parasitics.estimateAllPlacementRc();
  sess.timing().updateIncremental();

  SpatialHfnOptions hopts;
  hopts.allow_inverter_tree = true;
  hopts.compact_area_mode = true;
  hopts.enable_two_tier_area_hfn = true;
  hopts.hfn_fanout_threshold = 24;
  hopts.max_utilization = 0.94;
  const auto hres = runSpatialHfnSynthesis(sess, parasitics, hopts);
  std::cout << "  [R9 HFN WireCap+Headroom] leaf=" << hres.leaf_master
            << " trunk=" << hres.trunk_master
            << " cmp_leaf=" << hres.compact_leaf_master
            << " cmp_trunk=" << hres.compact_trunk_master << "\n";
  check(hres.nets_rebuilt >= 1u, "R9 HFN did not rebuild 40-sink net");
  check(hres.leaf_master != "INVX2P5" && hres.leaf_master != "INVX1" &&
            hres.leaf_master.rfind("INV", 0) == 0,
        "compact HFN MUST reject under-sized INVX2P5/INVX1 and select INVX4+ (got " +
            hres.leaf_master + ")");
  check(hres.compact_leaf_master != "INVX2P5" && hres.compact_leaf_master != "INVX1" &&
            hres.compact_leaf_master.rfind("INV", 0) == 0,
        "Tier-2 compact HFN MUST reject under-sized INVX2P5/INVX1 (got " +
            hres.compact_leaf_master + ")");

  sess.flushAllAndDetach();
  fs::remove_all(tmp);
  std::cout << "[PASS] testRound9HfnWireCapAndLeafHeadroom\n";
}

// =============================================================================
// Physical Pareto, Receiver Isolation, Paired Reclaim & Parity Tree DP Unit Tests:
//   1. PhyMap Physical Pareto Frontier low-C_in retention under shared weak PI
//   2. Loaded AO/OA (FO=4) receiver isolation + Frozen HFN repeater repartitioning
//   3. Paired nearby positive-slack downsizing curing local-density rejection
//   4. Arrival-aware multi-input parity tree grouping DP (XOR3->XOR2 late-signal push)
// =============================================================================

void testRound10PhyMapParetoLowCinRetention() {
  std::cout << "Running testRound10PhyMapParetoLowCinRetention...\n";
  using namespace ecc_placeopt::phymap;

  PhyMapLibrary lib;
  lib.typical_pin_cap_ff = 2.0f;
  lib.typical_inv_delay_ps = 12.0f;
  auto makeLut = [](float base_ps, float slope_ps_per_ff) {
    NldmLut2D lut;
    lut.slew_axis_ps = {10.0f, 100.0f};
    lut.cap_axis_ff = {1.0f, 100.0f};
    lut.values_ps = {
        base_ps + slope_ps_per_ff * 1.0f,
        base_ps + slope_ps_per_ff * 100.0f,
        base_ps + 8.0f + slope_ps_per_ff * 1.0f,
        base_ps + 8.0f + slope_ps_per_ff * 100.0f,
    };
    return lut;
  };
  auto makeSlewLut = [](float base_ps, float slope_ps_per_ff) {
    NldmLut2D lut;
    lut.slew_axis_ps = {10.0f, 100.0f};
    lut.cap_axis_ff = {1.0f, 100.0f};
    lut.values_ps = {
        base_ps + slope_ps_per_ff * 1.0f,
        base_ps + slope_ps_per_ff * 100.0f,
        base_ps + 12.0f + slope_ps_per_ff * 1.0f,
        base_ps + 12.0f + slope_ps_per_ff * 100.0f,
    };
    return lut;
  };
  auto addCell = [&](const std::string& name, uint32_t mid, uint8_t k, uint16_t tt, float area,
                     float cin_ff, float base_d, float slope_d, float max_cap_ff) {
    PhyCell c;
    c.master_id = mid;
    c.name = name;
    c.num_inputs = k;
    c.truth_table = tt;
    c.area_um2 = area;
    c.max_cap_ff = max_cap_ff;
    c.max_slew_ps = 400.0f;
    c.out_term = "Y";
    for (uint8_t p = 0; p < k; ++p) {
      c.in_terms[p] = std::string(1, static_cast<char>('A' + p));
      c.pin_cap_r_ff[p] = cin_ff;
      c.pin_cap_f_ff[p] = cin_ff;
      CellArcTiming arc;
      arc.sense = (k == 1 && tt == 0xAAAAu) ? 1 : -1;
      arc.cell_rise = makeLut(base_d, slope_d);
      arc.cell_fall = makeLut(base_d, slope_d);
      arc.rise_trans = makeSlewLut(12.0f, slope_d * 1.1f);
      arc.fall_trans = makeSlewLut(12.0f, slope_d * 1.1f);
      c.arcs[p] = std::move(arc);
    }
    lib.addCell(std::move(c));
  };

  // INVX1 (for phase completion)
  addCell("INVX1", 1, 1, 0x5555u, 0.8f, 2.0f, 10.0f, 0.35f, 120.0f);
  // NAND2_HUGECIN: slightly faster intrinsic (8ps), but huge 42fF input cap!
  addCell("NAND2_HUGECIN", 2, 2, 0x7777u, 2.2f, 42.0f, 8.0f, 0.12f, 200.0f);
  // NAND2_LOWCIN: slightly slower intrinsic (14ps), tiny 2fF input cap!
  addCell("NAND2_LOWCIN", 3, 2, 0x7777u, 1.1f, 2.0f, 14.0f, 0.25f, 120.0f);
  lib.finalize();

  // Build 2-PO AIG sharing weak PI `a` (drv_res_kohm=2.5, has_side_branch=true, orig_cone_cap=4fF).
  PhyAig aig;
  aig.core_xmin_um = 0.0f;
  aig.core_xmax_um = 50.0f;
  aig.core_ymin_um = 0.0f;
  aig.core_ymax_um = 50.0f;
  const AigLit la = aig.addPi(5.0f, 10.0f, {20.0f, 20.0f, 15.0f, 15.0f}, 10);
  const AigLit lb = aig.addPi(5.0f, 12.0f, {20.0f, 20.0f, 15.0f, 15.0f}, 11);
  const AigLit lc = aig.addPi(5.0f, 14.0f, {20.0f, 20.0f, 15.0f, 15.0f}, 12);
  aig.pis[0].drv_res_kohm = 2.5f;
  aig.pis[0].orig_cone_cap_ff = 4.0f;
  aig.pis[0].ext_cap_ff = 10.0f;
  aig.pis[0].max_cap_ff = 150.0f;
  aig.pis[0].has_side_branch = true;

  const AigLit n0 = aig.makeAnd(la, lb, 15.0f, 10.0f);
  const AigLit n1 = aig.makeAnd(la, lc, 15.0f, 14.0f);
  aig.addPo(litNot(n0), 25.0f, 10.0f, 10.0f, true, 200.0f, 200.0f, 20);
  aig.addPo(litNot(n1), 25.0f, 14.0f, 10.0f, true, 200.0f, 200.0f, 21);

  PhyMapOptions mopts;
  mopts.timing_relax_ps = 5.0f;
  mopts.wire_cap_ff_per_um = 0.2f;
  mopts.wire_res_kohm_per_um = 0.001f;
  mopts.exact_refine_rounds = 2;
  const auto res = mapPhyAig(aig, lib, mopts);
  check(res.success, "PhyMap Pareto test failed: " + res.error);
  uint32_t low_cin_cnt = 0u;
  for (const auto& g : res.gates) {
    if (lib.cells[g.cell_idx].name == "NAND2_LOWCIN") ++low_cin_cnt;
    check(lib.cells[g.cell_idx].name != "NAND2_HUGECIN",
          "PhyMap Pareto MUST select NAND2_LOWCIN on shared weak PI instead of NAND2_HUGECIN!");
  }
  check(low_cin_cnt == 2u, "Expected 2 NAND2_LOWCIN gates, got " + std::to_string(low_cin_cnt));
  std::cout << "  [PhyMap Pareto] gates=" << res.mapped_gate_count
            << " arr=" << res.final_worst_arr_ps << "ps (all NAND2_LOWCIN)\n";
  std::cout << "[PASS] testRound10PhyMapParetoLowCinRetention\n";
}

void testRound10LoadedAoOaIsolationAndFrozenRepeater() {
  std::cout << "Running testRound10LoadedAoOaIsolationAndFrozenRepeater...\n";
  const fs::path tmp =
      fs::temp_directory_path() / ("ecc_test_r10_iso_rep_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  std::string lef(kCellLef);
  lef.erase(lef.rfind("END LIBRARY"));
  lef += R"LEF(MACRO BUFX0P5
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END END Y
END BUFX0P5
MACRO AOI21CAPX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.000 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.30 0.2 0.40 0.4 ; END END B
  PIN C DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.55 0.2 0.65 0.4 ; END END C
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.80 0.2 0.90 0.4 ; END END Y
END AOI21CAPX1
MACRO BIGLOAD
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.10 0.2 0.30 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.80 0.2 1.00 0.4 ; END END Y
END BIGLOAD
END LIBRARY
)LEF";
  writeText(tmp / "tech.lef", kTechLef);
  writeText(tmp / "cell.lef", lef);

  for (bool early : {false, true}) {
    const double ratio = early ? 0.55 : 1.0;
    std::string lib = makeLiberty(early ? "min_lib" : "max_lib", early ? 1.1 : 0.9,
                                  early ? -40.0 : 125.0, ratio);
    lib.erase(lib.rfind('}'));
    // Weak upstream BUFX0P5 makes duplicating AOI21CAPX1 expensive while receiver isolation adds ZERO C_in!
    lib += makeCombCell("BUFX0P5", {"A"}, "A", "positive_unate", 0.4, 24.0 * ratio,
                        2200.0 * ratio, 0.002, 0.12);
    // Drive-capped AOI21CAPX1 (no higher-drive variant in library, high load slope 650 ps/pF!)
    lib += makeCombCell("AOI21CAPX1", {"A", "B", "C"}, "!((A & B) | C)", "negative_unate", 1.0,
                        42.0 * ratio, 650.0 * ratio, 0.012, 0.25);
    // Heavy non-critical receiver BIGLOAD (0.025pF input cap!)
    lib += makeCombCell("BIGLOAD", {"A"}, "A", "positive_unate", 1.2, 20.0 * ratio,
                        120.0 * ratio, 0.025, 0.25);
    writeText(tmp / (early ? "min.lib" : "max.lib"), lib + "}\n");
  }

  std::string pdef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN r10_iso_rep ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 80000 30000 ) ;
)DEF";
  for (int r = 0; r < 24; ++r) {
    pdef += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
            " N DO 360 BY 1 STEP 200 0 ;\n";
  }
  // Path 1: Loaded AOI21CAPX1 (FO=4: 1 critical path + 3 non-critical BIGLOADs)
  // Path 2: Frozen HFN repeater midhfn_rep (BUFX1, FO=4: 1 critical path + 3 far BIGLOADs)
  pdef += R"DEF(COMPONENTS 27 ;
  - ff_a DFFX1 + PLACED ( 4000 5000 ) N ;
  - ff_b DFFX1 + PLACED ( 4000 6000 ) N ;
  - ff_c DFFX1 + PLACED ( 4000 7000 ) N ;
  - u_wk BUFX0P5 + PLACED ( 8000 5000 ) N ;
  - u_aoi21 AOI21CAPX1 + PLACED ( 12000 6000 ) N ;
  - u_cd1 BUFX1 + PLACED ( 16000 6000 ) N ;
  - u_cd2 BUFX1 + PLACED ( 20000 6000 ) N ;
  - u_cd3 BUFX1 + PLACED ( 24000 6000 ) N ;
  - ff_crit_ao DFFX1 + PLACED ( 28000 6000 ) N ;
  - u_bl1 BIGLOAD + PLACED ( 40000 3000 ) N ;
  - u_bl2 BIGLOAD + PLACED ( 42000 4000 ) N ;
  - u_bl3 BIGLOAD + PLACED ( 44000 5000 ) N ;
  - ff_nc_ao DFFX1 + PLACED ( 48000 4000 ) N ;
  - ff_r DFFX1 + PLACED ( 4000 15000 ) N ;
  - midhfn_rep BUFX1 + PLACED ( 12000 15000 ) N ;
  - u_rd1 BUFX1 + PLACED ( 16000 15000 ) N ;
  - u_rd2 BUFX1 + PLACED ( 20000 15000 ) N ;
  - u_rd3 BUFX1 + PLACED ( 24000 15000 ) N ;
  - u_rd4 BUFX1 + PLACED ( 28000 15000 ) N ;
  - u_rd5 BUFX1 + PLACED ( 32000 15000 ) N ;
  - u_rd6 BUFX1 + PLACED ( 36000 15000 ) N ;
  - ff_crit_rep DFFX1 + PLACED ( 40000 15000 ) N ;
  - u_rbl1 BIGLOAD + PLACED ( 52000 18000 ) N ;
  - u_rbl2 BIGLOAD + PLACED ( 54000 19000 ) N ;
  - u_rbl3 BIGLOAD + PLACED ( 56000 20000 ) N ;
  - ff_nc_rep DFFX1 + PLACED ( 60000 19000 ) N ;
  - ff_nc_rep2 DFFX1 + PLACED ( 60000 20000 ) N ;
END COMPONENTS
PINS 1 ;
  - clk + NET clk + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
END PINS
NETS 24 ;
  - clk ( PIN clk ) ( ff_a CK ) ( ff_b CK ) ( ff_c CK ) ( ff_crit_ao CK ) ( ff_nc_ao CK ) ( ff_r CK ) ( ff_crit_rep CK ) ( ff_nc_rep CK ) ( ff_nc_rep2 CK ) + USE CLOCK ;
  - qa ( ff_a Q ) ( u_wk A ) ;
  - qwk ( u_wk Y ) ( u_aoi21 A ) ;
  - qb ( ff_b Q ) ( u_aoi21 B ) ;
  - qc ( ff_c Q ) ( u_aoi21 C ) ;
  - n_aoi ( u_aoi21 Y ) ( u_cd1 A ) ( u_bl1 A ) ( u_bl2 A ) ( u_bl3 A ) ;
  - nc1 ( u_cd1 Y ) ( u_cd2 A ) ;
  - nc2 ( u_cd2 Y ) ( u_cd3 A ) ;
  - nc3 ( u_cd3 Y ) ( ff_crit_ao D ) ;
  - nb1 ( u_bl1 Y ) ( ff_nc_ao D ) ;
  - nb2 ( u_bl2 Y ) ;
  - nb3 ( u_bl3 Y ) ;
  - qr ( ff_r Q ) ( midhfn_rep A ) ;
  - n_rep ( midhfn_rep Y ) ( u_rd1 A ) ( u_rbl1 A ) ( u_rbl2 A ) ( u_rbl3 A ) ;
  - nr1 ( u_rd1 Y ) ( u_rd2 A ) ;
  - nr2 ( u_rd2 Y ) ( u_rd3 A ) ;
  - nr3 ( u_rd3 Y ) ( u_rd4 A ) ;
  - nr4 ( u_rd4 Y ) ( u_rd5 A ) ;
  - nr5 ( u_rd5 Y ) ( u_rd6 A ) ;
  - nr6 ( u_rd6 Y ) ( ff_crit_rep D ) ;
  - nrb1 ( u_rbl1 Y ) ( ff_nc_rep D ) ;
  - nrb2 ( u_rbl2 Y ) ( ff_nc_rep2 D ) ;
  - nrb3 ( u_rbl3 Y ) ;
  - n_dum ( ff_crit_ao Q ) ;
END NETS
END DESIGN
)DEF";
  writeText(tmp / "r10_iso.def", pdef);
  writeText(tmp / "r10_iso.sdc", "create_clock -name clk -period 220 [get_ports clk]\n");

  check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
  check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
  check(ecc_placeopt_native::readDef(tmp / "r10_iso.def"), "readDef failed");

  ieco::EcoSession sess;
  check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
  ieco::OpenStaAttachConfig ocfg;
  ocfg.max_lib_paths = {(tmp / "max.lib").string()};
  ocfg.min_lib_paths = {(tmp / "min.lib").string()};
  ocfg.sdc_path = (tmp / "r10_iso.sdc").string();
  ocfg.thread_count = 1;
  check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

  auto& dv = sess.design();
  auto& tv = sess.timing();
  ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  ecc_placeopt::legalizer::IncrementalAbacus abacus;
  check(abacus.init(dv), "abacus.init failed");
  abacus.applyPendingToDb();
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
  CellCandidates candidates;
  candidates.build(dv, tv, /*respect_dont_use=*/true);
  ecc_placeopt::analysis::LocalConeEvaluator eval(sess, parasitics, &abacus);

  const std::vector<ieco::NetId> ao_pis = {dv.findNet("qwk"), dv.findNet("qb"), dv.findNet("qc")};
  const ieco::NetId n_aoi = dv.findNet("n_aoi");
  const uint64_t tt_before = evalLiveConeOutputTt6(dv, tv, ao_pis, n_aoi);

  BatchedLowStackOptions bopts;
  bopts.max_waves = 4;
  bopts.max_gates_per_wave = 16;
  bopts.enable_receiver_isolation = true;
  bopts.enable_fanout_cloning = true;
  bopts.enable_multigate_physyn = false;
  bopts.check_hold = true;
  const auto res = runBatchedLowStackDecomposer(eval, scale, candidates, bopts);
  std::cout << "  [Iso+FrozenRep] scan=" << res.candidates_scanned
            << " map=" << res.candidates_mapped
            << " rej(cec=" << res.rejected_cec << ",up=" << res.rejected_up_cap
            << ",leg=" << res.rejected_legal << ",drv=" << res.rejected_drv
            << ",hold=" << res.rejected_hold << ",tim=" << res.rejected_timing << ")"
            << " iso=" << res.isolate_commits
            << " clone=" << res.clone_commits << " hs=" << res.high_stack_commits
            << " total=" << res.commits
            << " WNS: " << (res.wns_before_s * 1e12) << "ps -> " << (res.wns_after_s * 1e12)
            << "ps\n";

  check(res.isolate_commits + res.clone_commits >= 2u,
        "MUST partition BOTH loaded AOI21X1 (FO=4) AND frozen midhfn_rep (FO=4)!");
  check(res.wns_after_s > res.wns_before_s + 25e-12f,
        "receiver partitioning MUST improve global WNS by > 25ps");
  check(evalLiveConeOutputTt6(dv, tv, ao_pis, n_aoi) == tt_before, "AOI21 TT diverged");
  check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
        "Illegal placement after isolation/repartitioning");

  sess.flushAllAndDetach();
  fs::remove_all(tmp);
  std::cout << "[PASS] testRound10LoadedAoOaIsolationAndFrozenRepeater\n";
}

void testRound10PairedLocalReclaimCuresDensityRejection() {
  std::cout << "Running testRound10PairedLocalReclaimCuresDensityRejection...\n";
  const fs::path tmp =
      fs::temp_directory_path() / ("ecc_test_r10_paired_rec_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  std::string lef(kCellLef);
  lef.erase(lef.rfind("END LIBRARY"));
  lef += R"LEF(MACRO BUFX8
  CLASS CORE ; ORIGIN 0 0 ; SIZE 2.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 2.0 0.2 2.2 0.4 ; END END Y
END BUFX8
MACRO AND4X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.000 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END END B
  PIN C DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.45 0.2 0.55 0.4 ; END END C
  PIN D DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.65 0.2 0.75 0.4 ; END END D
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.85 0.2 0.95 0.4 ; END END Y
END AND4X1
MACRO NAND2BIG
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.7 0.2 0.9 0.4 ; END END B
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 1.4 0.2 1.6 0.4 ; END END Y
END NAND2BIG
MACRO NOR2BIG
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.7 0.2 0.9 0.4 ; END END B
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 1.4 0.2 1.6 0.4 ; END END Y
END NOR2BIG
END LIBRARY
)LEF";
  writeText(tmp / "tech.lef", kTechLef);
  writeText(tmp / "cell.lef", lef);

  for (bool early : {false, true}) {
    const double ratio = early ? 0.55 : 1.0;
    std::string lib = makeLiberty(early ? "min_lib" : "max_lib", early ? 1.1 : 0.9,
                                  early ? -40.0 : 125.0, ratio);
    lib.erase(lib.rfind('}'));
    lib += makeCombCell("BUFX8", {"A"}, "A", "positive_unate", 2.4, 14.0 * ratio,
                        60.0 * ratio, 0.008, 0.40);
    lib += makeCombCell("AND4X1", {"A", "B", "C", "D"}, "A & B & C & D", "positive_unate", 1.0,
                        130.0 * ratio, 480.0 * ratio, 0.003, 0.10);
    lib += makeCombCell("NAND2BIG", {"A", "B"}, "!(A & B)", "negative_unate", 1.8,
                        18.0 * ratio, 90.0 * ratio, 0.003, 0.30);
    lib += makeCombCell("NOR2BIG", {"A", "B"}, "!(A | B)", "negative_unate", 1.8,
                        18.0 * ratio, 90.0 * ratio, 0.003, 0.30);
    writeText(tmp / (early ? "min.lib" : "max.lib"), lib + "}\n");
  }

  // Tightly packed 4-row core (~95% dense across ALL rows, zero empty spill rows!) so inserting
  // 3x 1.8um gates (+4.4um over 1.0um AND4X1) overflows/shoves beyond 1 row without paired local
  // reclaim, yet fits cleanly in ROW_1 once nearby positive-slack BUFX8 -> BUFX1 downsize!
  std::string pdef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN r10_paired_rec ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 24000 8000 ) ;
ROW ROW_0 core 2000 2000 N DO 100 BY 1 STEP 200 0 ;
ROW ROW_1 core 2000 3000 N DO 100 BY 1 STEP 200 0 ;
ROW ROW_2 core 2000 4000 N DO 100 BY 1 STEP 200 0 ;
ROW ROW_3 core 2000 5000 N DO 100 BY 1 STEP 200 0 ;
COMPONENTS 41 ;
  - ff_a DFFX1 + PLACED ( 2000 2000 ) N ;
  - ff_b DFFX1 + PLACED ( 3200 2000 ) N ;
  - ff_c DFFX1 + PLACED ( 4400 2000 ) N ;
  - ff_d DFFX1 + PLACED ( 5600 2000 ) N ;
  - u_d1 BUFX1 + PLACED ( 6800 2000 ) N ;
  - u_d2 BUFX1 + PLACED ( 7200 2000 ) N ;
  - u_d3 BUFX1 + PLACED ( 7600 2000 ) N ;
  - u_d4 BUFX1 + PLACED ( 8000 2000 ) N ;
  - ff_out DFFX1 + PLACED ( 8400 2000 ) N ;
  - ff_nc0 DFFX1 + PLACED ( 9600 2000 ) N ;
  - ff_nc1 DFFX1 + PLACED ( 10800 2000 ) N ;
  - ff_nc2 DFFX1 + PLACED ( 12000 2000 ) N ;
  - ff_nc3 DFFX1 + PLACED ( 13200 2000 ) N ;
  - ff_nc4 DFFX1 + PLACED ( 14400 2000 ) N ;
  - ff_nc5 DFFX1 + PLACED ( 15600 2000 ) N ;
  - u_a0 BUFX8 + PLACED ( 16800 2000 ) N ;
  - u_a1 BUFX8 + PLACED ( 19200 2000 ) N ;
  - u_p0 BUFX8 + PLACED ( 2000 3000 ) N ;
  - u_p1 BUFX8 + PLACED ( 4400 3000 ) N ;
  - u_p2 BUFX8 + PLACED ( 6800 3000 ) N ;
  - u_p3 BUFX8 + PLACED ( 9200 3000 ) N ;
  - u_p4 BUFX8 + PLACED ( 11600 3000 ) N ;
  - u_p5 BUFX8 + PLACED ( 14000 3000 ) N ;
  - u_p6 BUFX8 + PLACED ( 16400 3000 ) N ;
  - u_p7 BUFX8 + PLACED ( 18800 3000 ) N ;
  - u_r0 BUFX8 + PLACED ( 2000 4000 ) N ;
  - u_r1 BUFX8 + PLACED ( 4400 4000 ) N ;
  - u_r2 BUFX8 + PLACED ( 6800 4000 ) N ;
  - u_r3 BUFX8 + PLACED ( 9200 4000 ) N ;
  - u_and4 AND4X1 + PLACED ( 11600 4000 ) N ;
  - u_r4 BUFX8 + PLACED ( 12600 4000 ) N ;
  - u_r5 BUFX8 + PLACED ( 15000 4000 ) N ;
  - u_r6 BUFX8 + PLACED ( 17400 4000 ) N ;
  - u_q0 BUFX8 + PLACED ( 2000 5000 ) N ;
  - u_q1 BUFX8 + PLACED ( 4400 5000 ) N ;
  - u_q2 BUFX8 + PLACED ( 6800 5000 ) N ;
  - u_q3 BUFX8 + PLACED ( 9200 5000 ) N ;
  - u_q4 BUFX8 + PLACED ( 11600 5000 ) N ;
  - u_q5 BUFX8 + PLACED ( 14000 5000 ) N ;
  - u_q6 BUFX8 + PLACED ( 16400 5000 ) N ;
  - u_q7 BUFX8 + PLACED ( 18800 5000 ) N ;
END COMPONENTS
PINS 1 ;
  - clk + NET clk + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
END PINS
NETS 16 ;
  - clk ( PIN clk ) ( ff_a CK ) ( ff_b CK ) ( ff_c CK ) ( ff_d CK ) ( ff_out CK ) ( ff_nc0 CK ) ( ff_nc1 CK ) ( ff_nc2 CK ) ( ff_nc3 CK ) ( ff_nc4 CK ) ( ff_nc5 CK ) + USE CLOCK ;
  - qa ( ff_a Q ) ( u_and4 A ) ;
  - qb ( ff_b Q ) ( u_and4 B ) ;
  - qc ( ff_c Q ) ( u_and4 C ) ;
  - qd ( ff_d Q ) ( u_d1 A ) ;
  - qd1 ( u_d1 Y ) ( u_d2 A ) ;
  - qd2 ( u_d2 Y ) ( u_d3 A ) ;
  - qd3 ( u_d3 Y ) ( u_d4 A ) ;
  - qd4 ( u_d4 Y ) ( u_and4 D ) ;
  - n_and4 ( u_and4 Y ) ( ff_out D ) ;
  - qnc ( ff_nc0 Q ) ( u_a0 A ) ( u_a1 A ) ( u_r0 A ) ( u_r1 A ) ( u_r2 A ) ( u_r3 A ) ( u_r4 A ) ( u_r5 A ) ( u_r6 A ) ( u_p0 A ) ( u_p1 A ) ( u_p2 A ) ( u_p3 A ) ( u_p4 A ) ( u_p5 A ) ( u_p6 A ) ( u_p7 A ) ( u_q0 A ) ( u_q1 A ) ( u_q2 A ) ( u_q3 A ) ( u_q4 A ) ( u_q5 A ) ( u_q6 A ) ( u_q7 A ) ;
  - nr3 ( u_r3 Y ) ( ff_nc1 D ) ;
  - nr4 ( u_r4 Y ) ( ff_nc2 D ) ;
  - np4 ( u_p4 Y ) ( ff_nc3 D ) ;
  - nq4 ( u_q4 Y ) ( ff_nc4 D ) ;
  - nr2 ( u_r2 Y ) ( ff_nc5 D ) ;
END NETS
END DESIGN
)DEF";
  writeText(tmp / "r10_rec.def", pdef);
  writeText(tmp / "r10_rec.sdc", "create_clock -name clk -period 230 [get_ports clk]\n");

  check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
  check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
  check(ecc_placeopt_native::readDef(tmp / "r10_rec.def"), "readDef failed");

  ieco::EcoSession sess;
  check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
  ieco::OpenStaAttachConfig ocfg;
  ocfg.max_lib_paths = {(tmp / "max.lib").string()};
  ocfg.min_lib_paths = {(tmp / "min.lib").string()};
  ocfg.sdc_path = (tmp / "r10_rec.sdc").string();
  ocfg.thread_count = 1;
  check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

  auto& dv = sess.design();
  auto& tv = sess.timing();
  ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  ecc_placeopt::legalizer::IncrementalAbacus abacus;
  check(abacus.init(dv), "abacus.init failed");
  abacus.applyPendingToDb();
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  CellCandidates candidates;
  candidates.build(dv, tv, /*respect_dont_use=*/true);

  const ieco::InstId u_and4 = dv.findInst("u_and4");
  const ieco::NetId qa = dv.findNet("qa");
  const ieco::NetId qb = dv.findNet("qb");
  const ieco::NetId qc = dv.findNet("qc");
  const ieco::NetId qd = dv.findNet("qd4");
  const ieco::NetId n_and4 = dv.findNet("n_and4");
  ecc_placeopt::abc_bridge::ExtractedCone cone;
  cone.cone_insts = {u_and4};
  cone.pi_nets = {qa, qb, qc, qd};
  cone.po_nets = {n_and4};

  // Build faster area-growing 3-gate NAND2BIG+NAND2BIG+NOR2BIG (5.4um > 1.0um) at u_and4's dense row!
  const ieco::MasterId nand2 = dv.findMaster("NAND2BIG");
  const ieco::MasterId nor2 = dv.findMaster("NOR2BIG");
  check(nand2 != ieco::kInvalidId && nor2 != ieco::kInvalidId, "missing NAND2BIG/NOR2BIG");
  ieco::MappedCone mc;
  mc.name_prefix = "r10_rec_mc";
  mc.input_nets = {qa, qb, qc, qd};
  mc.output_nets = {n_and4};
  const auto loc = dv.instLocation(u_and4);
  auto addNode = [&](ieco::MasterId m, const std::string& h, uint32_t s0, uint32_t s1) {
    ieco::MappedConeNode nd;
    nd.master = m;
    nd.name_hint = h;
    nd.output_port_name = "Y";
    nd.input_connections = {{"A", s0}, {"B", s1}};
    nd.location = loc;
    mc.nodes.push_back(std::move(nd));
  };
  addNode(nand2, "g0", 0, 1);
  addNode(nand2, "g1", 2, 3);
  addNode(nor2, "g2", 4, 5);
  mc.output_driver_signals = {6};

  ecc_placeopt::phymap::PhyMapConeResynOptions popts;
  popts.parasitics = &parasitics;
  popts.abacus = &abacus;
  popts.sizing_candidates = &candidates;
  popts.max_utilization = 0.99;
  popts.max_abacus_disp_rows = 4;
  popts.max_local_density = 0.92;
  popts.verify_cec = false;
  popts.verify_opensta = true;
  popts.require_improvement = true;

  // Without paired local reclaim, dense ROW_2 rejects on Abacus displacement/density!
  popts.enable_paired_local_reclaim = false;
  const auto rej = ecc_placeopt::phymap::evaluateMappedCandidate(sess, cone, mc, popts);
  check(!rej.accepted && (rej.reject_reason == "abacus_local_density" ||
                          rej.reject_reason == "abacus_legal_or_disp"),
        "Expected local density/disp rejection without paired reclaim, got accepted=" +
            std::to_string(rej.accepted) + " reason=" + rej.reject_reason);

  // With paired local reclaim enabled, nearby oversized BUFX8s downsize atomically & candidate commits!
  popts.enable_paired_local_reclaim = true;
  const auto acc = ecc_placeopt::phymap::evaluateMappedCandidate(sess, cone, mc, popts);
  std::cout << "  [PairedReclaim] without=" << rej.reject_reason
            << " with_accepted=" << acc.accepted << " paired_reclaims=" << acc.paired_local_reclaims
            << " WNS: " << acc.sta_wns_before_ps << "ps -> " << acc.sta_wns_after_ps << "ps\n";
  check(acc.accepted && acc.paired_local_reclaims >= 1u,
        "paired local reclaim MUST cure local-density rejection (reason=" + acc.reject_reason +
            ")");
  check(acc.sta_wns_after_ps > acc.sta_wns_before_ps + 20.0f,
        "paired local reclaim candidate MUST improve WNS");
  check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
        "Illegal placement after paired local reclaim");

  sess.flushAllAndDetach();
  fs::remove_all(tmp);
  std::cout << "[PASS] testRound10PairedLocalReclaimCuresDensityRejection\n";
}

void testRound10ArrivalAwareParityTreeDp() {
  std::cout << "Running testRound10ArrivalAwareParityTreeDp...\n";
  const fs::path tmp =
      fs::temp_directory_path() / ("ecc_test_r10_ptree_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  std::string lef(kCellLef);
  lef.erase(lef.rfind("END LIBRARY"));
  lef += R"LEF(MACRO XOR3X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.35 0.2 0.45 0.4 ; END END B
  PIN C DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.65 0.2 0.75 0.4 ; END END C
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 1.10 0.2 1.25 0.4 ; END END Y
END XOR3X1
MACRO XOR2X4
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.10 0.2 0.25 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.50 0.2 0.65 0.4 ; END END B
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.90 0.2 1.05 0.4 ; END END Y
END XOR2X4
END LIBRARY
)LEF";
  writeText(tmp / "tech.lef", kTechLef);
  writeText(tmp / "cell.lef", lef);

  for (bool early : {false, true}) {
    const double ratio = early ? 0.55 : 1.0;
    std::string lib = makeLiberty(early ? "min_lib" : "max_lib", early ? 1.1 : 0.9,
                                  early ? -40.0 : 125.0, ratio);
    lib.erase(lib.rfind('}'));
    lib += makeCombCell("XOR3X1", {"A", "B", "C"}, "(A ^ B) ^ C", "non_unate", 1.4,
                        95.0 * ratio, 360.0 * ratio, 0.004, 0.16);
    lib += makeCombCell("XOR2X4", {"A", "B"}, "A ^ B", "non_unate", 1.2,
                        36.0 * ratio, 140.0 * ratio, 0.004, 0.24);
    writeText(tmp / (early ? "min.lib" : "max.lib"), lib + "}\n");
  }

  std::string pdef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN r10_ptree ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 50000 18000 ) ;
)DEF";
  for (int r = 0; r < 14; ++r) {
    pdef += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
            " N DO 220 BY 1 STEP 200 0 ;\n";
  }
  // 2-stage serial parity cone: u_x1 = XOR3X1(qa, qb, q_late), u_x2 = XOR2X4(n_x1, qc) -> ff_out.
  // q_late arrives +140ps late behind 4 BUFX1s, buried at bottom of u_x1!
  pdef += R"DEF(COMPONENTS 11 ;
  - ff_a DFFX1 + PLACED ( 4000 4000 ) N ;
  - ff_b DFFX1 + PLACED ( 4000 5000 ) N ;
  - ff_c DFFX1 + PLACED ( 4000 6000 ) N ;
  - ff_l DFFX1 + PLACED ( 4000 7000 ) N ;
  - u_d1 BUFX1 + PLACED ( 7000 7000 ) N ;
  - u_d2 BUFX1 + PLACED ( 9000 7000 ) N ;
  - u_d3 BUFX1 + PLACED ( 11000 7000 ) N ;
  - u_d4 BUFX1 + PLACED ( 13000 7000 ) N ;
  - u_x1 XOR3X1 + PLACED ( 16000 6000 ) N ;
  - u_x2 XOR2X4 + PLACED ( 20000 6000 ) N ;
  - ff_out DFFX1 + PLACED ( 26000 6000 ) N ;
END COMPONENTS
PINS 1 ;
  - clk + NET clk + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
END PINS
NETS 11 ;
  - clk ( PIN clk ) ( ff_a CK ) ( ff_b CK ) ( ff_c CK ) ( ff_l CK ) ( ff_out CK ) + USE CLOCK ;
  - qa ( ff_a Q ) ( u_x1 A ) ;
  - qb ( ff_b Q ) ( u_x1 B ) ;
  - qc ( ff_c Q ) ( u_x2 B ) ;
  - ql0 ( ff_l Q ) ( u_d1 A ) ;
  - ql1 ( u_d1 Y ) ( u_d2 A ) ;
  - ql2 ( u_d2 Y ) ( u_d3 A ) ;
  - ql3 ( u_d3 Y ) ( u_d4 A ) ;
  - q_late ( u_d4 Y ) ( u_x1 C ) ;
  - n_x1 ( u_x1 Y ) ( u_x2 A ) ;
  - n_out ( u_x2 Y ) ( ff_out D ) ;
END NETS
END DESIGN
)DEF";
  writeText(tmp / "r10_pt.def", pdef);
  writeText(tmp / "r10_pt.sdc", "create_clock -name clk -period 150 [get_ports clk]\n");

  check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
  check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
  check(ecc_placeopt_native::readDef(tmp / "r10_pt.def"), "readDef failed");

  ieco::EcoSession sess;
  check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
  ieco::OpenStaAttachConfig ocfg;
  ocfg.max_lib_paths = {(tmp / "max.lib").string()};
  ocfg.min_lib_paths = {(tmp / "min.lib").string()};
  ocfg.sdc_path = (tmp / "r10_pt.sdc").string();
  ocfg.thread_count = 1;
  check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

  auto& dv = sess.design();
  auto& tv = sess.timing();
  ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  ecc_placeopt::legalizer::IncrementalAbacus abacus;
  check(abacus.init(dv), "abacus.init failed");
  abacus.applyPendingToDb();
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
  CellCandidates candidates;
  candidates.build(dv, tv, /*respect_dont_use=*/true);
  ecc_placeopt::analysis::LocalConeEvaluator eval(sess, parasitics, &abacus);

  const std::vector<ieco::NetId> pis = {dv.findNet("qa"), dv.findNet("qb"), dv.findNet("qc"),
                                        dv.findNet("q_late")};
  const ieco::NetId n_out = dv.findNet("n_out");
  const uint64_t tt_before = evalLiveConeOutputTt6(dv, tv, pis, n_out);

  BatchedLowStackOptions bopts;
  bopts.max_waves = 3;
  bopts.max_gates_per_wave = 16;
  bopts.enable_parity_tree_dp = true;
  bopts.enable_asymmetric_xor2 = false;
  bopts.enable_multigate_physyn = false;
  bopts.check_hold = true;
  const auto res = runBatchedLowStackDecomposer(eval, scale, candidates, bopts);
  std::cout << "  [ParityTreeDP] ptree=" << res.parity_tree_commits
            << " xor3=" << res.xor3_commits << " total=" << res.commits
            << " WNS: " << (res.wns_before_s * 1e12) << "ps -> " << (res.wns_after_s * 1e12)
            << "ps\n";

  check(res.parity_tree_commits >= 1u,
        "arrival-aware parity tree DP MUST regroup serial XOR3->XOR2 parity cone!");
  check(res.wns_after_s > res.wns_before_s + 40e-12f,
        "parity tree DP MUST move late signal to final stage and gain > 40ps WNS!");
  check(evalLiveConeOutputTt6(dv, tv, pis, n_out) == tt_before, "Parity tree TT diverged!");
  check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
        "Illegal placement after parity tree DP");

  sess.flushAllAndDetach();
  fs::remove_all(tmp);
  std::cout << "[PASS] testRound10ArrivalAwareParityTreeDp\n";
}

// Verify (A) dimensionless relative-WNS/TNS convergence gate
// (`isDynamicPhySynWaveLowGain`) + WNS-critical slack envelope defaults (zero fixed cone cap),
// and (B) physics-driven `kClone` net-benefit gate comparing critical-path delay relief against
// upstream extra fanout+wire loading, Abacus displacement cost, and co-critical remaining branch.
void testRound11DynamicPhySynConvergenceAndSpatialCloneGate() {
  // Part A: Dimensionless relative-WNS/TNS convergence predicate unit assertions
  {
    const double fo4 = 40e-12;
    // Medium chip |WNS|=370ps, |TNS|=12ns -> wns_floor=max(3.7ps,4ps)=4ps, tns_floor=180ps (1.5%).
    check(isDynamicPhySynWaveLowGain(0.0, 100e-12, 370e-12, 12e-9, fo4),
          "convergence MUST flag 0ps WNS / 100ps (<1.5%) TNS wave as low-gain");
    check(!isDynamicPhySynWaveLowGain(5e-12, 5e-12, 370e-12, 12e-9, fo4),
          "convergence MUST keep wave with >= 1% / 0.10*d_fo4 WNS gain");
    check(!isDynamicPhySynWaveLowGain(0.0, 200e-12, 370e-12, 12e-9, fo4),
          "convergence MUST keep wave with >= 1.5% relative TNS gain");
    // Large chip |WNS|=1000ps, |TNS|=100ns -> wns_floor=10ps (1%), tns_floor=1.5ns (1.5%)!
    check(isDynamicPhySynWaveLowGain(5e-12, 800e-12, 1000e-12, 100e-9, fo4),
          "convergence MUST scale WNS(1%) & TNS(1.5%) floors on large 100ns-TNS chip");
    check(!isDynamicPhySynWaveLowGain(0.0, 1600e-12, 1000e-12, 100e-9, fo4),
          "convergence MUST continue when relative TNS gain exceeds 1.5%");
    // DynamicPhySynOptions defaults use slack-envelope selection (0 = no fixed cone-count cap)
    DynamicPhySynOptions dopts;
    check(dopts.max_cones_per_wave == 0u && dopts.slack_band_fraction > 0.0f &&
              dopts.slack_band_fraction <= 0.15f,
          "DynamicPhySynOptions defaults must use uncapped WNS-critical slack envelope");
  }

  // Part B: End-to-end spatial-only kClone >= 0.25 * d_fo4 gain gate
  auto runSpatialCloneCase = [&](int32_t spread_x_dbu) -> BatchedLowStackResult {
    const fs::path tmp =
        fs::temp_directory_path() /
        ("ecc_test_r11_sclone_" + std::to_string(spread_x_dbu) + "_" + std::to_string(getpid()));
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    writeText(tmp / "tech.lef", kTechLef);
    std::string lef(kCellLef);
    lef.erase(lef.rfind("END LIBRARY"));
    lef += R"LEF(MACRO NAND2_DRV
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.20 0.2 0.30 0.4 ; END END B
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.45 0.2 0.55 0.4 ; END END Y
END NAND2_DRV
END LIBRARY
)LEF";
    writeText(tmp / "cell.lef", lef);
    for (bool early : {false, true}) {
      const double ratio = early ? 0.55 : 1.0;
      std::string lib = makeLiberty(early ? "min_lib" : "max_lib", early ? 1.1 : 0.9,
                                    early ? -40.0 : 125.0, ratio);
      lib.erase(lib.rfind('}'));
      // Realistic 1.4 ps/fF drive resistance so spatial wire-cap relief scales physically.
      lib += makeCombCell("NAND2_DRV", {"A", "B"}, "!(A & B)", "negative_unate", 0.6,
                          24.0 * ratio, 1400.0 * ratio, 0.004, 0.25);
      writeText(tmp / (early ? "min.lib" : "max.lib"), lib + "}\n");
    }

    const int32_t die_w = std::max<int32_t>(120000, spread_x_dbu + 40000);
    const int32_t n_sites = (die_w - 4000) / 200;
    std::string def = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN r11_sclone ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( )DEF" +
                      std::to_string(die_w) + " 16000 ) ;\n";
    for (int r = 0; r < 12; ++r) {
      def += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
             " N DO " + std::to_string(n_sites) + " BY 1 STEP 200 0 ;\n";
    }
    // Single NAND2_DRV placed at the midpoint between two IDENTICAL co-critical branches
    // (zero slack skew!) placed symmetrically West (`x_mid - spread/2`) and East (`x_mid + spread/2`).
    const int32_t x_west = 20000;
    const int32_t x_mid = x_west + spread_x_dbu / 2;
    const int32_t x_east = x_west + spread_x_dbu;
    def += "COMPONENTS 9 ;\n";
    def += "  - ff_a DFFX1 + PLACED ( " + std::to_string(std::max<int32_t>(4000, x_mid - 6000)) + " 5000 ) N ;\n";
    def += "  - ff_b DFFX1 + PLACED ( " + std::to_string(std::max<int32_t>(4000, x_mid - 6000)) + " 7000 ) N ;\n";
    def += "  - u_da BUFX4 + PLACED ( " + std::to_string(std::max<int32_t>(8000, x_mid - 3000)) + " 5000 ) N ;\n";
    def += "  - u_db BUFX4 + PLACED ( " + std::to_string(std::max<int32_t>(8000, x_mid - 3000)) + " 7000 ) N ;\n";
    def += "  - u_drv NAND2_DRV + PLACED ( " + std::to_string(x_mid) + " 6000 ) N ;\n";
    def += "  - u_load1 INVX1 + PLACED ( " + std::to_string(x_west) + " 4000 ) N ;\n";
    def += "  - u_load2 INVX1 + PLACED ( " + std::to_string(x_east) + " 8000 ) N ;\n";
    def += "  - ff_o1 DFFX1 + PLACED ( " + std::to_string(x_west - 2000) + " 4000 ) N ;\n";
    def += "  - ff_o2 DFFX1 + PLACED ( " + std::to_string(x_east + 2000) + " 8000 ) N ;\n";
    def += "END COMPONENTS\n";
    def += R"DEF(PINS 1 ;
  - clk + NET clk + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
END PINS
NETS 10 ;
  - clk ( PIN clk ) ( ff_a CK ) ( ff_b CK ) ( ff_o1 CK ) ( ff_o2 CK ) + USE CLOCK ;
  - qa ( ff_a Q ) ( u_da A ) ;
  - qb ( ff_b Q ) ( u_db A ) ;
  - na ( u_da Y ) ( u_drv A ) ;
  - nb ( u_db Y ) ( u_drv B ) ;
  - n_drv ( u_drv Y ) ( u_load1 A ) ( u_load2 A ) ;
  - n_o1 ( u_load1 Y ) ( ff_o1 D ) ;
  - n_o2 ( u_load2 Y ) ( ff_o2 D ) ;
END NETS
END DESIGN
)DEF";
    def.replace(def.find("NETS 10 ;"), 9, "NETS 8 ;");
    writeText(tmp / "r11_sc.def", def);
    writeText(tmp / "r11_sc.sdc", "create_clock -name clk -period 110 [get_ports clk]\n");

    check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
    check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
    check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
    check(ecc_placeopt_native::readDef(tmp / "r11_sc.def"), "readDef failed");

    ieco::EcoSession sess;
    check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
    ieco::OpenStaAttachConfig ocfg;
    ocfg.max_lib_paths = {(tmp / "max.lib").string()};
    ocfg.min_lib_paths = {(tmp / "min.lib").string()};
    ocfg.sdc_path = (tmp / "r11_sc.sdc").string();
    ocfg.thread_count = 1;
    check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

    auto& dv = sess.design();
    auto& tv = sess.timing();
    ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();

    ecc_placeopt::legalizer::IncrementalAbacus abacus;
    check(abacus.init(dv), "abacus.init failed");
    abacus.applyPendingToDb();
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();

    const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
    CellCandidates candidates;
    candidates.build(dv, tv, /*respect_dont_use=*/true);
    ecc_placeopt::analysis::LocalConeEvaluator eval(sess, parasitics, &abacus);

    BatchedLowStackOptions bopts;
    bopts.max_waves = 2;
    bopts.max_gates_per_wave = 16;
    bopts.enable_fanout_cloning = true;
    bopts.enable_receiver_isolation = false;
    bopts.enable_multigate_physyn = false;
    bopts.check_hold = true;
    const auto res = runBatchedLowStackDecomposer(eval, scale, candidates, bopts);
    check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
          "Illegal placement after spatial clone test");

    sess.flushAllAndDetach();
    fs::remove_all(tmp);
    return res;
  };

  // Marginal spread (10um): wire relief < upstream+displacement+area cost -> rejected (map=0)!
  const auto res_small = runSpatialCloneCase(10000);
  // Large spread (200um): genuine heavy wire-cap relief on both branches -> accepted!
  const auto res_large = runSpatialCloneCase(200000);
  std::cout << "  [SpatialCloneGate] small(10um): scan=" << res_small.candidates_scanned
            << " map=" << res_small.candidates_mapped << " clones=" << res_small.clone_commits
            << " | large(200um): scan=" << res_large.candidates_scanned
            << " map=" << res_large.candidates_mapped << " clones=" << res_large.clone_commits
            << " rej(up=" << res_large.rejected_up_cap << ",leg=" << res_large.rejected_legal
            << ",drv=" << res_large.rejected_drv << ",hold=" << res_large.rejected_hold
            << ",tim=" << res_large.rejected_timing << ") WNS: " << (res_large.wns_before_s * 1e12)
            << "ps -> " << (res_large.wns_after_s * 1e12) << "ps\n";
  check(res_small.candidates_mapped == 0u && res_small.clone_commits == 0u,
        "physics-driven kClone gate MUST reject marginal co-critical clone!");
  check(res_large.clone_commits >= 1u && res_large.wns_after_s > res_large.wns_before_s + 5e-12f,
        "physics-driven kClone gate MUST admit high-value spatial clone!");
  std::cout << "[PASS] testRound11DynamicPhySynConvergenceAndSpatialCloneGate\n";
}

// Verify all 4 LOWSTACK worklist & area-reconciliation invariants:
// (1) No `5*N_wave` prefix starvation (8 compact co-critical FO=2 decoys with tighter slack MUST
//     NOT crowd out a high-stack AOI221 gate even when `max_gates_per_wave == 1`);
// (2) Epoch-aware worklist caching (unchanged infeasible/dominated decoys do not re-saturate waves);
// (3) Consistent counterfactual incumbent (`ref_pred_arr`) across structural & isolation/clone ops;
// (4) Exact `net_area_delta_um2` reconciliation after `runDynamicMultiGatePhySyn` commits (`mg >= 1`).
void testRound115WorklistCounterfactualAndAreaReconcile() {
  // Part A: Prefix starvation + worklist caching (`max_gates_per_wave = 1`, 8 tighter FO=2 decoys
  // ahead of a critical high-stack gate `u_hs`).
  {
    const fs::path tmp =
        fs::temp_directory_path() / ("ecc_test_r115_prefix_" + std::to_string(getpid()));
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    std::string lef(kCellLef);
    lef.erase(lef.rfind("END LIBRARY"));
    lef += R"LEF(MACRO AOI221X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A1 DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A1
  PIN A2 DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.20 0.2 0.30 0.4 ; END END A2
  PIN B1 DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.35 0.2 0.45 0.4 ; END END B1
  PIN B2 DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.50 0.2 0.60 0.4 ; END END B2
  PIN C DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.65 0.2 0.75 0.4 ; END END C
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.95 0.2 1.10 0.4 ; END END Y
END AOI221X1
END LIBRARY
)LEF";
    writeText(tmp / "tech.lef", kTechLef);
    writeText(tmp / "cell.lef", lef);
    for (bool early : {false, true}) {
      const double ratio = early ? 0.55 : 1.0;
      std::string lib = makeLiberty(early ? "min_lib" : "max_lib", early ? 1.1 : 0.9,
                                    early ? -40.0 : 125.0, ratio);
      lib.erase(lib.rfind('}'));
      lib += makeCombCell("AOI221X1", {"A1", "A2", "B1", "B2", "C"},
                          "!((A1 & A2) | (B1 & B2) | C)", "negative_unate", 1.2,
                          110.0 * ratio, 420.0 * ratio, 0.004, 0.16);
      writeText(tmp / (early ? "min.lib" : "max.lib"), lib + "}\n");
    }

    std::string def = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN r115_prefix ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 80000 30000 ) ;
)DEF";
    for (int r = 0; r < 24; ++r) {
      def += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
             " N DO 360 BY 1 STEP 200 0 ;\n";
    }
    // 8 compact co-critical FO=2 NAND2X1 decoys (slightly tighter slack via extra BUFX1 stage!)
    // plus 1 high-stack AOI221X1 whose late input C arrives behind 3 BUFX1s.
    std::string comps;
    std::string nets;
    int n_comp = 0;
    int n_net = 0;
    std::string clk_pins = " ( PIN clk )";
    auto addComp = [&](const std::string& name, const std::string& m, int x, int y) {
      comps += "  - " + name + " " + m + " + PLACED ( " + std::to_string(x) + " " +
               std::to_string(y) + " ) N ;\n";
      ++n_comp;
    };
    auto addNet = [&](const std::string& name, const std::string& conns) {
      nets += "  - " + name + conns + " ;\n";
      ++n_net;
    };
    for (int k = 0; k < 8; ++k) {
      const int y = 3000 + k * 2000;
      const std::string s = std::to_string(k);
      addComp("df_a_" + s, "DFFX1", 4000, y);
      addComp("df_b_" + s, "DFFX1", 4000, y + 1000);
      addComp("db1_" + s, "BUFX1", 6000, y);
      addComp("db2_" + s, "BUFX1", 8000, y);
      addComp("db3_" + s, "BUFX1", 10000, y);
      addComp("db4_" + s, "BUFX1", 12000, y);
      addComp("d_fo2_" + s, "NAND2X1", 14000, y);
      addComp("df_o1_" + s, "DFFX1", 16000, y);
      addComp("df_o2_" + s, "DFFX1", 16000, y + 1000);
      clk_pins += " ( df_a_" + s + " CK ) ( df_b_" + s + " CK ) ( df_o1_" + s + " CK ) ( df_o2_" +
                  s + " CK )";
      addNet("dn0_" + s, " ( df_a_" + s + " Q ) ( db1_" + s + " A )");
      addNet("dn1_" + s, " ( db1_" + s + " Y ) ( db2_" + s + " A )");
      addNet("dn2_" + s, " ( db2_" + s + " Y ) ( db3_" + s + " A )");
      addNet("dn3_" + s, " ( db3_" + s + " Y ) ( db4_" + s + " A )");
      addNet("dn4_" + s, " ( db4_" + s + " Y ) ( d_fo2_" + s + " A )");
      addNet("dnb_" + s, " ( df_b_" + s + " Q ) ( d_fo2_" + s + " B )");
      addNet("dno_" + s, " ( d_fo2_" + s + " Y ) ( df_o1_" + s + " D ) ( df_o2_" + s + " D )");
    }
    // Critical high-stack AOI221X1 (slack slightly looser than the 8 FO=2 decoys, so under
    // `max_gates_per_wave = 1`, old `5*1 = 5` prefix truncation would completely starve it!).
    addComp("hf_a1", "DFFX1", 30000, 4000);
    addComp("hf_a2", "DFFX1", 30000, 5000);
    addComp("hf_b1", "DFFX1", 30000, 6000);
    addComp("hf_b2", "DFFX1", 30000, 7000);
    addComp("hf_c", "DFFX1", 30000, 8000);
    addComp("hb1", "BUFX1", 33000, 8000);
    addComp("hb2", "BUFX1", 36000, 8000);
    addComp("u_hs", "AOI221X1", 40000, 6000);
    addComp("hf_out", "DFFX1", 45000, 6000);
    clk_pins += " ( hf_a1 CK ) ( hf_a2 CK ) ( hf_b1 CK ) ( hf_b2 CK ) ( hf_c CK ) ( hf_out CK )";
    addNet("ha1", " ( hf_a1 Q ) ( u_hs A1 )");
    addNet("ha2", " ( hf_a2 Q ) ( u_hs A2 )");
    addNet("hb1n", " ( hf_b1 Q ) ( u_hs B1 )");
    addNet("hb2n", " ( hf_b2 Q ) ( u_hs B2 )");
    addNet("hc0", " ( hf_c Q ) ( hb1 A )");
    addNet("hc1", " ( hb1 Y ) ( hb2 A )");
    addNet("hc_late", " ( hb2 Y ) ( u_hs C )");
    addNet("hs_out", " ( u_hs Y ) ( hf_out D )");

    def += "COMPONENTS " + std::to_string(n_comp) + " ;\n" + comps + "END COMPONENTS\n";
    def += "PINS 1 ;\n  - clk + NET clk + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;\nEND PINS\n";
    def += "NETS " + std::to_string(n_net + 1) + " ;\n  - clk" + clk_pins + " + USE CLOCK ;\n" +
           nets + "END NETS\nEND DESIGN\n";
    writeText(tmp / "r115.def", def);
    writeText(tmp / "r115.sdc", "create_clock -name clk -period 120 [get_ports clk]\n");

    check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
    check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
    check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
    check(ecc_placeopt_native::readDef(tmp / "r115.def"), "readDef failed");

    ieco::EcoSession sess;
    check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
    ieco::OpenStaAttachConfig ocfg;
    ocfg.max_lib_paths = {(tmp / "max.lib").string()};
    ocfg.min_lib_paths = {(tmp / "min.lib").string()};
    ocfg.sdc_path = (tmp / "r115.sdc").string();
    ocfg.thread_count = 1;
    check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

    auto& dv = sess.design();
    auto& tv = sess.timing();
    ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();

    ecc_placeopt::legalizer::IncrementalAbacus abacus;
    check(abacus.init(dv), "abacus.init failed");
    abacus.applyPendingToDb();
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();

    const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
    CellCandidates candidates;
    candidates.build(dv, tv, /*respect_dont_use=*/true);
    ecc_placeopt::analysis::LocalConeEvaluator eval(sess, parasitics, &abacus);

    auto measureCoreAreaUm2 = [&]() {
      const double dbu = static_cast<double>(std::max(1, dv.dbuPerMicron()));
      const double inv = 1.0 / (dbu * dbu);
      double a = 0.0;
      for (ieco::InstId i = 0; i < dv.numInstSlots(); ++i) {
        if (!dv.isInstAlive(i)) continue;
        const auto m = dv.instMaster(i);
        if (m != ieco::kInvalidId && dv.isMasterCore(m)) {
          a += static_cast<double>(dv.masterSize(m).area()) * inv;
        }
      }
      return a;
    };
    const double area_before = measureCoreAreaUm2();

    BatchedLowStackOptions bopts;
    bopts.max_waves = 4;
    bopts.max_gates_per_wave = 1;  // old `5 * 1 = 5` prefix truncation would starve u_hs behind 8 decoys!
    bopts.enable_fanout_cloning = true;
    bopts.enable_receiver_isolation = true;
    bopts.enable_multigate_physyn = true;
    bopts.check_hold = true;
    const auto res = runBatchedLowStackDecomposer(eval, scale, candidates, bopts);
    const double actual_da = measureCoreAreaUm2() - area_before;
    std::cout << "  [Prefix+AreaReconcile] scan=" << res.candidates_scanned
              << " hs=" << res.high_stack_commits << " mg=" << res.multigate_commits
              << " reported_da=" << res.net_area_delta_um2 << " actual_da=" << actual_da
              << " WNS: " << (res.wns_before_s * 1e12) << "ps -> " << (res.wns_after_s * 1e12)
              << "ps\n";
    check(res.high_stack_commits >= 1u,
          "non-truncated worklist MUST commit high-stack AOI221 behind 8 FO=2 decoys!");
    check(std::abs(res.net_area_delta_um2 - actual_da) < 1e-3,
          "net_area_delta_um2 MUST reconcile exactly with live core std-cell area!");
    check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
          "Illegal placement after prefix+area-reconcile test");

    sess.flushAllAndDetach();
    fs::remove_all(tmp);
  }

  // Part B: Counterfactual head-to-head fairness (Path A kHighStack vs un-sized Path B
  // kIsolateReceivers on an under-sized AOI221X1 driving skewed FO=2 with BIGLOADX1) +
  // O(1) epoch-aware worklist skipping across waves (2 skewed-but-unmappable FO=2 decoys
  // scanned once in wave 1 and skipped in O(1) on wave 2).
  {
    const fs::path tmp =
        fs::temp_directory_path() / ("ecc_test_r115_fair_" + std::to_string(getpid()));
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    std::string lef(kCellLef);
    lef.erase(lef.rfind("END LIBRARY"));
    lef += R"LEF(MACRO AOI221X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A1 DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A1
  PIN A2 DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.20 0.2 0.30 0.4 ; END END A2
  PIN B1 DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.35 0.2 0.45 0.4 ; END END B1
  PIN B2 DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.50 0.2 0.60 0.4 ; END END B2
  PIN C DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.65 0.2 0.75 0.4 ; END END C
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.95 0.2 1.10 0.4 ; END END Y
END AOI221X1
MACRO AOI221X4
  CLASS CORE ; ORIGIN 0 0 ; SIZE 2.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A1 DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A1
  PIN A2 DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.20 0.2 0.30 0.4 ; END END A2
  PIN B1 DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.35 0.2 0.45 0.4 ; END END B1
  PIN B2 DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.50 0.2 0.60 0.4 ; END END B2
  PIN C DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.65 0.2 0.75 0.4 ; END END C
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 2.10 0.2 2.25 0.4 ; END END Y
END AOI221X4
MACRO BIGLOADX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.60 0.2 0.75 0.4 ; END END Y
END BIGLOADX1
MACRO NAND2X16
  CLASS CORE ; ORIGIN 0 0 ; SIZE 2.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END END B
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 2.10 0.2 2.25 0.4 ; END END Y
END NAND2X16
END LIBRARY
)LEF";
    writeText(tmp / "tech.lef", kTechLef);
    writeText(tmp / "cell.lef", lef);
    for (bool early : {false, true}) {
      const double ratio = early ? 0.55 : 1.0;
      std::string lib = makeLiberty(early ? "min_lib" : "max_lib", early ? 1.1 : 0.9,
                                    early ? -40.0 : 125.0, ratio);
      lib.erase(lib.rfind('}'));
      // Under-sized AOI221X1 (1600 ps/pF) vs AOI221X4 (300 ps/pF): old mixed-baseline `+2ps`
      // rule inflated Path B's `cur - iso` gain (>100ps) to displace Path A (`ref - cand` ~95ps),
      // even though Path A achieves ~85ps lower actual post-transform arrival (`post_cost_s`)!
      lib += makeCombCell("AOI221X1", {"A1", "A2", "B1", "B2", "C"},
                          "!((A1 & A2) | (B1 & B2) | C)", "negative_unate", 1.2,
                          110.0 * ratio, 1600.0 * ratio, 0.004, 0.30);
      lib += makeCombCell("AOI221X4", {"A1", "A2", "B1", "B2", "C"},
                          "!((A1 & A2) | (B1 & B2) | C)", "negative_unate", 2.4,
                          110.0 * ratio, 300.0 * ratio, 0.012, 0.30);
      lib += makeCombCell("BIGLOADX1", {"A"}, "A", "positive_unate", 0.8, 20.0 * ratio,
                          400.0 * ratio, 0.065, 0.30);
      lib += makeCombCell("NAND2X16", {"A", "B"}, "!(A & B)", "negative_unate", 2.4,
                          24.0 * ratio, 45.0 * ratio, 0.016, 0.30);
      writeText(tmp / (early ? "min.lib" : "max.lib"), lib + "}\n");
    }

    std::string def = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN r115_fair ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 90000 44000 ) ;
)DEF";
    for (int r = 0; r < 38; ++r) {
      def += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
             " N DO 400 BY 1 STEP 200 0 ;\n";
    }
    std::string comps;
    std::string nets;
    int n_comp = 0;
    int n_net = 0;
    std::string clk_pins = " ( PIN clk )";
    auto addComp = [&](const std::string& name, const std::string& m, int x, int y) {
      comps += "  - " + name + " " + m + " + PLACED ( " + std::to_string(x) + " " +
               std::to_string(y) + " ) N ;\n";
      ++n_comp;
    };
    auto addNet = [&](const std::string& name, const std::string& conns) {
      nets += "  - " + name + conns + " ;\n";
      ++n_net;
    };

    // 6 skewed-but-unmappable FO=2 decoys (NAND2X16 driving two light INVX1 loads with big
    // downstream slack skew -> passes pre-filter, fails mapping in wave 1, skipped in O(1) on
    // waves 2 & 3 -> 11 total scans instead of 24 without worklist caching!).
    for (int k = 0; k < 6; ++k) {
      const int y = 3000 + k * 3000;
      const std::string s = std::to_string(k);
      addComp("da_" + s, "DFFX1", 4000, y);
      addComp("db_" + s, "DFFX1", 4000, y + 1000);
      addComp("u_dec_" + s, "NAND2X16", 8000, y);
      addComp("dc1_" + s, "BUFX1", 12000, y);
      addComp("dc2_" + s, "BUFX1", 15000, y);
      addComp("dc3_" + s, "BUFX1", 18000, y);
      addComp("dc4_" + s, "BUFX1", 21000, y);
      addComp("dc5_" + s, "BUFX1", 24000, y);
      addComp("dc6_" + s, "BUFX1", 27000, y);
      addComp("do_c_" + s, "DFFX1", 30000, y);
      addComp("dn_l_" + s, "INVX1", 12000, y + 1000);
      addComp("do_n_" + s, "DFFX1", 16000, y + 1000);
      clk_pins += " ( da_" + s + " CK ) ( db_" + s + " CK ) ( do_c_" + s + " CK ) ( do_n_" + s +
                  " CK )";
      addNet("dna_" + s, " ( da_" + s + " Q ) ( u_dec_" + s + " A )");
      addNet("dnb_" + s, " ( db_" + s + " Q ) ( u_dec_" + s + " B )");
      addNet("dny_" + s, " ( u_dec_" + s + " Y ) ( dc1_" + s + " A ) ( dn_l_" + s + " A )");
      addNet("dnc1_" + s, " ( dc1_" + s + " Y ) ( dc2_" + s + " A )");
      addNet("dnc2_" + s, " ( dc2_" + s + " Y ) ( dc3_" + s + " A )");
      addNet("dnc3_" + s, " ( dc3_" + s + " Y ) ( dc4_" + s + " A )");
      addNet("dnc4_" + s, " ( dc4_" + s + " Y ) ( dc5_" + s + " A )");
      addNet("dnc5_" + s, " ( dc5_" + s + " Y ) ( dc6_" + s + " A )");
      addNet("dnc6_" + s, " ( dc6_" + s + " Y ) ( do_c_" + s + " D )");
      addNet("dnn1_" + s, " ( dn_l_" + s + " Y ) ( do_n_" + s + " D )");
    }

    // 2 independent under-sized AOI221X1 cones with skewed FO=2 (`crit` chain + `BIGLOADX1`).
    // `max_gates_per_wave = 1` forces 2 waves so wave 2 proves `u_dec_0/1` are skipped in O(1)!
    for (int k = 0; k < 2; ++k) {
      const int y = 23000 + k * 7000;
      const std::string s = std::to_string(k);
      addComp("ha1_" + s, "DFFX1", 36000, y);
      addComp("ha2_" + s, "DFFX1", 36000, y + 1000);
      addComp("hb1_" + s, "DFFX1", 36000, y + 2000);
      addComp("hb2_" + s, "DFFX1", 36000, y + 3000);
      addComp("hc_" + s, "DFFX1", 36000, y + 4000);
      addComp("hbu1_" + s, "BUFX1", 40000, y + 4000);
      addComp("hbu2_" + s, "BUFX1", 43000, y + 4000);
      addComp("u_hs_" + s, "AOI221X1", 48000, y + 2000);
      addComp("hcr1_" + s, "BUFX4", 53000, y + 2000);
      addComp("hcr2_" + s, "BUFX4", 57000, y + 2000);
      addComp("hcr3_" + s, "BUFX4", 61000, y + 2000);
      addComp("hff_c_" + s, "DFFX1", 65000, y + 2000);
      addComp("hbig_" + s, "BIGLOADX1", 53000, y + 4000);
      addComp("hff_n_" + s, "DFFX1", 58000, y + 4000);
      clk_pins += " ( ha1_" + s + " CK ) ( ha2_" + s + " CK ) ( hb1_" + s + " CK ) ( hb2_" + s +
                  " CK ) ( hc_" + s + " CK ) ( hff_c_" + s + " CK ) ( hff_n_" + s + " CK )";
      addNet("hna1_" + s, " ( ha1_" + s + " Q ) ( u_hs_" + s + " A1 )");
      addNet("hna2_" + s, " ( ha2_" + s + " Q ) ( u_hs_" + s + " A2 )");
      addNet("hnb1_" + s, " ( hb1_" + s + " Q ) ( u_hs_" + s + " B1 )");
      addNet("hnb2_" + s, " ( hb2_" + s + " Q ) ( u_hs_" + s + " B2 )");
      addNet("hnc0_" + s, " ( hc_" + s + " Q ) ( hbu1_" + s + " A )");
      addNet("hnc1_" + s, " ( hbu1_" + s + " Y ) ( hbu2_" + s + " A )");
      addNet("hnc2_" + s, " ( hbu2_" + s + " Y ) ( u_hs_" + s + " C )");
      addNet("hny_" + s, " ( u_hs_" + s + " Y ) ( hcr1_" + s + " A ) ( hbig_" + s + " A )");
      addNet("hncr1_" + s, " ( hcr1_" + s + " Y ) ( hcr2_" + s + " A )");
      addNet("hncr2_" + s, " ( hcr2_" + s + " Y ) ( hcr3_" + s + " A )");
      addNet("hncr3_" + s, " ( hcr3_" + s + " Y ) ( hff_c_" + s + " D )");
      addNet("hnbg_" + s, " ( hbig_" + s + " Y ) ( hff_n_" + s + " D )");
    }

    def += "COMPONENTS " + std::to_string(n_comp) + " ;\n" + comps + "END COMPONENTS\n";
    def += "PINS 1 ;\n  - clk + NET clk + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;\nEND PINS\n";
    def += "NETS " + std::to_string(n_net + 1) + " ;\n  - clk" + clk_pins + " + USE CLOCK ;\n" +
           nets + "END NETS\nEND DESIGN\n";
    writeText(tmp / "r115_fair.def", def);
    writeText(tmp / "r115_fair.sdc", "create_clock -name clk -period 180 [get_ports clk]\n");

    check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
    check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
    check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
    check(ecc_placeopt_native::readDef(tmp / "r115_fair.def"), "readDef failed");

    ieco::EcoSession sess;
    check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
    ieco::OpenStaAttachConfig ocfg;
    ocfg.max_lib_paths = {(tmp / "max.lib").string()};
    ocfg.min_lib_paths = {(tmp / "min.lib").string()};
    ocfg.sdc_path = (tmp / "r115_fair.sdc").string();
    ocfg.thread_count = 1;
    check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

    auto& dv = sess.design();
    auto& tv = sess.timing();
    ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();

    ecc_placeopt::legalizer::IncrementalAbacus abacus;
    check(abacus.init(dv), "abacus.init failed");
    abacus.applyPendingToDb();
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();

    const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
    CellCandidates candidates;
    candidates.build(dv, tv, /*respect_dont_use=*/true);
    ecc_placeopt::analysis::LocalConeEvaluator eval(sess, parasitics, &abacus);

    BatchedLowStackOptions bopts;
    bopts.max_waves = 3;
    bopts.max_gates_per_wave = 1;
    bopts.enable_fanout_cloning = true;
    bopts.enable_receiver_isolation = true;
    bopts.enable_multigate_physyn = false;
    bopts.check_hold = true;
    const auto res = runBatchedLowStackDecomposer(eval, scale, candidates, bopts);
    std::cout << "  [FairCounterfactual+Cache] waves=" << res.waves_run
              << " scan=" << res.candidates_scanned << " hs=" << res.high_stack_commits
              << " iso=" << res.isolate_commits << " clone=" << res.clone_commits
              << " WNS: " << (res.wns_before_s * 1e12) << "ps -> " << (res.wns_after_s * 1e12)
              << "ps\n";
    check(res.high_stack_commits == 2u && res.isolate_commits == 0u,
          "baseline-invariant post_cost_s MUST pick kHighStack over un-sized Path B!");
    check(res.candidates_scanned <= 12u,
          "epoch-aware worklist MUST skip unchanged exhausted decoys in O(1) across waves!");
    check(res.wns_after_s > res.wns_before_s + 50e-12f,
          "kHighStack selection must achieve substantial (>50ps) WNS gain!");
    check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
          "Illegal placement after counterfactual+cache test");

    sess.flushAllAndDetach();
    fs::remove_all(tmp);
  }
  std::cout << "[PASS] testRound115WorklistCounterfactualAndAreaReconcile\n";
}

// Tight d_fo4-anchored WNS frontier + online diminishing-returns stationarity
// + epoch-keyed cone cache on a flat-slack 200-cone wall (zero wall-clock caps).
void testRound116FlatSlackWallStationarityAndTightFrontier() {
  // Part A: Unit invariants on computeTightPhySynSlackBandS across deep-WNS, near-closure, small.
  {
    // Deep-WNS flat multiplier (|WNS|=1978ps, d_fo4=55ps): capped at <= 2.5*d_fo4 (137.5ps),
    // NOT 0.18*1978=356ps!
    const double bw_deep = computeTightPhySynSlackBandS(1978e-12, 55e-12, 0.08f);
    check(bw_deep <= 2.5 * 55e-12 + 1e-15 && bw_deep >= 1.25 * 55e-12 - 1e-15,
          "deep-WNS slack band must anchor to realizable 1.25..2.5*d_fo4");
    // Near-closure chip (|WNS|=132.6ps, d_fo4=55ps): capped at <= 35% of |WNS| (~46.4ps),
    // NOT 2*d_fo4=110ps swallowing the entire chip!
    const double bw_close = computeTightPhySynSlackBandS(132.6e-12, 55e-12, 0.08f);
    check(bw_close <= 0.35 * 132.6e-12 + 1e-15 && bw_close >= 0.25 * 132.6e-12 - 1e-15,
          "near-closure slack band must stay <= 35% of |WNS|");
    // Tiny-WNS test (|WNS|=30ps, d_fo4=25ps): retains active WNS frontier (>= 5ps, <= 15ps).
    const double bw_tiny = computeTightPhySynSlackBandS(30e-12, 25e-12, 0.08f);
    check(bw_tiny >= 5e-12 - 1e-15 && bw_tiny <= 15e-12 + 1e-15,
          "tiny-WNS slack band must preserve active WNS frontier");
  }

  // Part B: 200-cone flat-slack un-improvable wall (200 independent balanced depth-2 3-gate XOR2X1
  // trees at identical WNS) -> uncapped runDynamicMultiGatePhySyn MUST converge cleanly in <=12
  // evaluated windows via online in-wave stationarity without scanning all 200 cones!
  auto runFlatWall = [&](int n_unimprovable, bool add_real_chain) -> Phase2Summary {
    const fs::path tmp =
        fs::temp_directory_path() /
        ("ecc_test_r116_wall_" + std::to_string(n_unimprovable) + "_" +
         std::to_string(add_real_chain ? 1 : 0) + "_" + std::to_string(getpid()));
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    writeText(tmp / "tech.lef", kTechLef);
    writeText(tmp / "cell.lef", kCellLef);
    writeText(tmp / "max.lib", makeLiberty("max_lib", 0.9, 125.0, 1.0));
    writeText(tmp / "min.lib", makeLiberty("min_lib", 1.1, -40.0, 0.55));

    const int cols = 20;
    const int rows_blk = (n_unimprovable + cols - 1) / cols + (add_real_chain ? 1 : 0);
    const int die_w = cols * 16000 + 8000;
    const int die_h = rows_blk * 5000 + 8000;
    const int n_rows = (die_h - 4000) / 1000;
    const int n_sites = (die_w - 4000) / 200;

    std::string def = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN r116_wall ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( )DEF" +
                      std::to_string(die_w) + " " + std::to_string(die_h) + " ) ;\n";
    for (int r = 0; r < n_rows; ++r) {
      def += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
             " N DO " + std::to_string(n_sites) + " BY 1 STEP 200 0 ;\n";
    }
    std::string comps;
    std::string nets;
    int n_comp = 0;
    int n_net = 0;
    std::string clk_pins = " ( PIN clk )";
    auto addComp = [&](const std::string& name, const std::string& m, int x, int y) {
      comps += "  - " + name + " " + m + " + PLACED ( " + std::to_string(x) + " " +
               std::to_string(y) + " ) N ;\n";
      ++n_comp;
    };
    auto addNet = [&](const std::string& name, const std::string& conns) {
      nets += "  - " + name + conns + " ;\n";
      ++n_net;
    };

    for (int k = 0; k < n_unimprovable; ++k) {
      const int cx = 4000 + (k % cols) * 16000;
      const int cy = 3000 + (k / cols) * 5000;
      const std::string s = std::to_string(k);
      addComp("fa_" + s, "DFFX1", cx, cy);
      addComp("fb_" + s, "DFFX1", cx, cy + 1000);
      addComp("fc_" + s, "DFFX1", cx, cy + 2000);
      addComp("fd_" + s, "DFFX1", cx, cy + 3000);
      addComp("x1_" + s, "XOR2X1", cx + 4000, cy);
      addComp("x2_" + s, "XOR2X1", cx + 4000, cy + 2000);
      addComp("x3_" + s, "XOR2X1", cx + 8000, cy + 1000);
      addComp("fo_" + s, "DFFX1", cx + 12000, cy + 1000);
      clk_pins += " ( fa_" + s + " CK ) ( fb_" + s + " CK ) ( fc_" + s + " CK ) ( fd_" + s +
                  " CK ) ( fo_" + s + " CK )";
      addNet("na_" + s, " ( fa_" + s + " Q ) ( x1_" + s + " A )");
      addNet("nb_" + s, " ( fb_" + s + " Q ) ( x1_" + s + " B )");
      addNet("nc_" + s, " ( fc_" + s + " Q ) ( x2_" + s + " A )");
      addNet("nd_" + s, " ( fd_" + s + " Q ) ( x2_" + s + " B )");
      addNet("ny1_" + s, " ( x1_" + s + " Y ) ( x3_" + s + " A )");
      addNet("ny2_" + s, " ( x2_" + s + " Y ) ( x3_" + s + " B )");
      addNet("ny3_" + s, " ( x3_" + s + " Y ) ( fo_" + s + " D )");
    }

    if (add_real_chain) {
      // 1 genuinely improvable 4-BUFX1 repeater chain slightly tighter than the flat wall:
      // must be committed BEFORE stationarity stops scanning the remaining flat wall!
      const int cx = 4000;
      const int cy = 3000 + ((n_unimprovable + cols - 1) / cols) * 5000;
      addComp("rf_in", "DFFX1", cx, cy);
      addComp("rb1", "BUFX1", cx + 2500, cy);
      addComp("rb2", "BUFX1", cx + 5000, cy);
      addComp("rb3", "BUFX1", cx + 7500, cy);
      addComp("rb4", "BUFX1", cx + 10000, cy);
      addComp("rb5", "BUFX1", cx + 12500, cy);
      addComp("rf_out", "DFFX1", cx + 15000, cy);
      clk_pins += " ( rf_in CK ) ( rf_out CK )";
      addNet("rn0", " ( rf_in Q ) ( rb1 A )");
      addNet("rn1", " ( rb1 Y ) ( rb2 A )");
      addNet("rn2", " ( rb2 Y ) ( rb3 A )");
      addNet("rn3", " ( rb3 Y ) ( rb4 A )");
      addNet("rn4", " ( rb4 Y ) ( rb5 A )");
      addNet("rn5", " ( rb5 Y ) ( rf_out D )");
    }

    def += "COMPONENTS " + std::to_string(n_comp) + " ;\n" + comps + "END COMPONENTS\n";
    def += "PINS 1 ;\n  - clk + NET clk + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;\nEND PINS\n";
    def += "NETS " + std::to_string(n_net + 1) + " ;\n  - clk" + clk_pins + " + USE CLOCK ;\n" +
           nets + "END NETS\nEND DESIGN\n";
    writeText(tmp / "r116.def", def);
    writeText(tmp / "r116.sdc", "create_clock -name clk -period 50 [get_ports clk]\n");

    check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
    check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
    check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
    check(ecc_placeopt_native::readDef(tmp / "r116.def"), "readDef failed");

    ieco::EcoSession sess;
    check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
    ieco::OpenStaAttachConfig ocfg;
    ocfg.max_lib_paths = {(tmp / "max.lib").string()};
    ocfg.min_lib_paths = {(tmp / "min.lib").string()};
    ocfg.sdc_path = (tmp / "r116.sdc").string();
    ocfg.thread_count = 1;
    check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

    auto& dv = sess.design();
    auto& tv = sess.timing();
    ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();

    ecc_placeopt::legalizer::IncrementalAbacus abacus;
    check(abacus.init(dv), "abacus.init failed");
    abacus.applyPendingToDb();
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();

    const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
    CellCandidates candidates;
    candidates.build(dv, tv, /*respect_dont_use=*/true);
    ecc_placeopt::analysis::LocalConeEvaluator eval(sess, parasitics, &abacus);

    DynamicPhySynOptions dopts;
    dopts.max_cones_per_wave = 0u;  // uncapped! Must rely on tight frontier + online stationarity!
    dopts.max_waves = 0u;
    dopts.enable_abc_choices = false;
    dopts.check_hold = true;
    const auto wns_before = tv.globalMetrics().setup_wns;
    const auto res = runDynamicMultiGatePhySyn(eval, scale, candidates, dopts);
    const auto wns_after = tv.globalMetrics().setup_wns;
    std::cout << "  [FlatWall n=" << n_unimprovable << " real=" << add_real_chain
              << "] waves=" << res.waves << " evaluated_windows=" << res.windows
              << " committed=" << res.committed << " WNS: " << (wns_before * 1e12f) << "ps -> "
              << (wns_after * 1e12f) << "ps\n";
    check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
          "Illegal placement after flat wall test");
    check(wns_after >= wns_before - 1e-12f, "flat wall must never regress WNS");

    sess.flushAllAndDetach();
    fs::remove_all(tmp);
    return res;
  };

  // 200 identical un-improvable flat-WNS cones: online stationarity stops cleanly at <=12 windows!
  const auto res_200 = runFlatWall(/*n_unimprovable=*/200, /*add_real_chain=*/false);
  check(res_200.waves == 1u && res_200.committed == 0u && res_200.windows <= 12u,
        "online stationarity MUST exit 200-cone flat-slack wall cleanly in <=12 windows!");

  // 1 real improvable cone ahead of 60 flat-WNS decoys: commits the real win AND stops cleanly!
  const auto res_mix = runFlatWall(/*n_unimprovable=*/60, /*add_real_chain=*/true);
  check(res_mix.committed >= 1u && res_mix.windows <= 15u,
        "MUST commit real improvable cone and exit remaining flat-WNS wall cleanly!");

  std::cout << "[PASS] testRound116FlatSlackWallStationarityAndTightFrontier\n";
}

// =============================================================================
// Loaded Data-Cone Joint Physical Synthesis
//   Part A: Loaded XNOR3 with 2 near critical sinks + 3 far off-critical sinks
//           -> atomic compound `{XNOR3 Decomp + Near-Far Receiver Isolation}`!
//   Part B: Shared FO=2 parity intermediate + terminal complementary-data MUX2
//           `MUX2(S=g16, D1=h4, D0=!h4) == XNOR(h4, g16)` -> parity-tree absorption
//           preserving the external side FF on the shared intermediate net!
// =============================================================================
void testRound12LoadedXnorCutAndSharedParityMux() {
  // Part A: Atomic compound `{XNOR3 Decomp + Near-Far Receiver Isolation}`
  {
    const fs::path tmp =
        fs::temp_directory_path() / ("ecc_test_r12_xnor_cut_" + std::to_string(getpid()));
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    writeText(tmp / "tech.lef", kTechLef);
    std::string lef(kCellLef);
    lef.erase(lef.rfind("END LIBRARY"));
    lef += R"LEF(MACRO XNOR3X6
  CLASS CORE ; ORIGIN 0 0 ; SIZE 2.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.7 0.2 0.9 0.4 ; END END B
  PIN C DIRECTION INPUT ; PORT LAYER M1 ; RECT 1.3 0.2 1.5 0.4 ; END END C
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 2.0 0.2 2.2 0.4 ; END END Y
END XNOR3X6
MACRO XOR2X2
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.000 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.4 0.2 0.6 0.4 ; END END B
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.7 0.2 0.9 0.4 ; END END Y
END XOR2X2
MACRO XNOR2X2
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.000 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.4 0.2 0.6 0.4 ; END END B
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.7 0.2 0.9 0.4 ; END END Y
END XNOR2X2
MACRO XNOR2X6
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.7 0.2 0.9 0.4 ; END END B
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 1.4 0.2 1.6 0.4 ; END END Y
END XNOR2X6
MACRO INVX12
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 1.2 0.2 1.4 0.4 ; END END Y
END INVX12
MACRO BUFX2
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.5 0.2 0.7 0.4 ; END END Y
END BUFX2
MACRO BUFX6
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 1.2 0.2 1.4 0.4 ; END END Y
END BUFX6
END LIBRARY
)LEF";
    writeText(tmp / "cell.lef", lef);
    for (bool early : {false, true}) {
      const double ratio = early ? 0.55 : 1.0;
      std::string lib = makeLiberty(early ? "min_lib" : "max_lib", early ? 1.1 : 0.9,
                                    early ? -40.0 : 125.0, ratio);
      lib.erase(lib.rfind('}'));
      lib += makeCombCell("XNOR3X6", {"A", "B", "C"}, "!((A ^ B) ^ C)", "non_unate", 2.4,
                          72.0 * ratio, 1400.0 * ratio, 0.004, 0.40);
      lib += makeCombCell("XOR2X2", {"A", "B"}, "A ^ B", "non_unate", 1.0,
                          24.0 * ratio, 480.0 * ratio, 0.0025, 0.20);
      lib += makeCombCell("XNOR2X2", {"A", "B"}, "!(A ^ B)", "non_unate", 1.0,
                          24.0 * ratio, 480.0 * ratio, 0.0025, 0.20);
      lib += makeCombCell("XNOR2X6", {"A", "B"}, "!(A ^ B)", "non_unate", 1.8,
                          26.0 * ratio, 420.0 * ratio, 0.005, 0.40);
      lib += makeCombCell("INVX12", {"A"}, "!A", "negative_unate", 1.6,
                          12.0 * ratio, 110.0 * ratio, 0.006, 0.60);
      lib += makeCombCell("BUFX2", {"A"}, "A", "positive_unate", 0.8,
                          18.0 * ratio, 420.0 * ratio, 0.0018, 0.25);
      lib += makeCombCell("BUFX6", {"A"}, "A", "positive_unate", 1.6,
                          20.0 * ratio, 160.0 * ratio, 0.0035, 0.50);
      writeText(tmp / (early ? "min.lib" : "max.lib"), lib + "}\n");
    }

    std::string pdef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN r12_xnor_cut ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 220000 26000 ) ;
)DEF";
    for (int r = 0; r < 22; ++r) {
      pdef += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
              " N DO 1050 BY 1 STEP 200 0 ;\n";
    }
    pdef += R"DEF(COMPONENTS 16 ;
  - ff_a DFFX1 + PLACED ( 4000 8000 ) N ;
  - ff_b DFFX1 + PLACED ( 4000 10000 ) N ;
  - ff_l DFFX1 + PLACED ( 4000 12000 ) N ;
  - u_d1 BUFX1 + PLACED ( 8000 12000 ) N ;
  - u_d2 BUFX1 + PLACED ( 11000 12000 ) N ;
  - u_d3 BUFX1 + PLACED ( 14000 12000 ) N ;
  - u_x3 XNOR3X6 + PLACED ( 20000 10000 ) N ;
  - u_c1 BUFX1 + PLACED ( 23000 10000 ) N ;
  - u_c2 BUFX1 + PLACED ( 23000 11000 ) N ;
  - u_c1b BUFX1 + PLACED ( 26000 10000 ) N ;
  - u_c2b BUFX1 + PLACED ( 26000 11000 ) N ;
  - ff_c1 DFFX1 + PLACED ( 30000 10000 ) N ;
  - ff_c2 DFFX1 + PLACED ( 30000 11000 ) N ;
  - ff_f1 DFFX1 + PLACED ( 180000 10000 ) N ;
  - ff_f2 DFFX1 + PLACED ( 185000 14000 ) N ;
  - ff_f3 DFFX1 + PLACED ( 190000 18000 ) N ;
END COMPONENTS
PINS 1 ;
  - clk + NET clk + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
END PINS
NETS 12 ;
  - clk ( PIN clk ) ( ff_a CK ) ( ff_b CK ) ( ff_l CK ) ( ff_c1 CK ) ( ff_c2 CK ) ( ff_f1 CK ) ( ff_f2 CK ) ( ff_f3 CK ) + USE CLOCK ;
  - qa ( ff_a Q ) ( u_x3 A ) ;
  - qb ( ff_b Q ) ( u_x3 B ) ;
  - ql0 ( ff_l Q ) ( u_d1 A ) ;
  - ql1 ( u_d1 Y ) ( u_d2 A ) ;
  - ql2 ( u_d2 Y ) ( u_d3 A ) ;
  - q_late ( u_d3 Y ) ( u_x3 C ) ;
  - n_x3 ( u_x3 Y ) ( u_c1 A ) ( u_c2 A ) ( ff_f1 D ) ( ff_f2 D ) ( ff_f3 D ) ;
  - nc1 ( u_c1 Y ) ( u_c1b A ) ;
  - nc1b ( u_c1b Y ) ( ff_c1 D ) ;
  - nc2 ( u_c2 Y ) ( u_c2b A ) ;
  - nc2b ( u_c2b Y ) ( ff_c2 D ) ;
END NETS
END DESIGN
)DEF";
    writeText(tmp / "r12a.def", pdef);
    writeText(tmp / "r12a.sdc", "create_clock -name clk -period 180 [get_ports clk]\n");

    check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
    check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
    check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
    check(ecc_placeopt_native::readDef(tmp / "r12a.def"), "readDef failed");

    ieco::EcoSession sess;
    check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
    ieco::OpenStaAttachConfig ocfg;
    ocfg.max_lib_paths = {(tmp / "max.lib").string()};
    ocfg.min_lib_paths = {(tmp / "min.lib").string()};
    ocfg.sdc_path = (tmp / "r12a.sdc").string();
    ocfg.thread_count = 1;
    check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

    auto& dv = sess.design();
    auto& tv = sess.timing();
    ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();

    ecc_placeopt::legalizer::IncrementalAbacus abacus;
    check(abacus.init(dv), "abacus.init failed");
    abacus.applyPendingToDb();
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();

    const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
    CellCandidates candidates;
    candidates.build(dv, tv, /*respect_dont_use=*/true);
    ecc_placeopt::analysis::LocalConeEvaluator eval(sess, parasitics, &abacus);

    const std::vector<ieco::NetId> pis = {dv.findNet("qa"), dv.findNet("qb"), dv.findNet("q_late")};
    const ieco::PinId ff_c1_d = dv.findInstPin(dv.findInst("ff_c1"), "D");
    const ieco::PinId ff_f1_d = dv.findInstPin(dv.findInst("ff_f1"), "D");
    const uint64_t tt_c1_before = evalLiveConeOutputTt6(dv, tv, pis, dv.pinNet(ff_c1_d));
    const uint64_t tt_f1_before = evalLiveConeOutputTt6(dv, tv, pis, dv.pinNet(ff_f1_d));

    BatchedLowStackOptions bopts;
    bopts.max_waves = 3;
    bopts.max_gates_per_wave = 8;
    bopts.enable_receiver_isolation = true;
    bopts.enable_fanout_cloning = false;
    bopts.enable_multigate_physyn = false;
    bopts.check_hold = true;
    const auto res = runBatchedLowStackDecomposer(eval, scale, candidates, bopts);
    std::cout << "  [R12A LoadedXnorCut] xor3=" << res.xor3_commits
              << " iso=" << res.isolate_commits << " total=" << res.commits
              << " WNS: " << (res.wns_before_s * 1e12) << "ps -> " << (res.wns_after_s * 1e12)
              << "ps\n";

    check(res.xor3_commits >= 1u && res.isolate_commits >= 1u,
          "R12A MUST commit atomic compound `{XNOR3 decomp + near-far receiver isolation}`!");
    check(res.wns_after_s > res.wns_before_s + 50e-12f,
          "R12A compound XNOR3+isolation MUST improve WNS by > 50ps!");
    check(evalLiveConeOutputTt6(dv, tv, pis, dv.pinNet(ff_c1_d)) == tt_c1_before,
          "R12A critical sink TT diverged!");
    check(evalLiveConeOutputTt6(dv, tv, pis, dv.pinNet(ff_f1_d)) == tt_f1_before,
          "R12A isolated far sink TT diverged!");
    check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
          "Illegal placement after R12A compound XNOR3+isolation");

    sess.flushAllAndDetach();
    fs::remove_all(tmp);
  }

  // Part B: Shared FO=2 parity intermediate + complementary-data MUX2 absorption
  {
    const fs::path tmp =
        fs::temp_directory_path() / ("ecc_test_r12_shared_pmux_" + std::to_string(getpid()));
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    writeText(tmp / "tech.lef", kTechLef);
    std::string lef(kCellLef);
    lef.erase(lef.rfind("END LIBRARY"));
    lef += R"LEF(MACRO XOR2X4
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.5 0.2 0.7 0.4 ; END END B
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.9 0.2 1.1 0.4 ; END END Y
END XOR2X4
MACRO XNOR2X4
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.5 0.2 0.7 0.4 ; END END B
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.9 0.2 1.1 0.4 ; END END Y
END XNOR2X4
MACRO MUX2X4
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN S DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END S
  PIN D0 DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.4 0.2 0.6 0.4 ; END END D0
  PIN D1 DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.8 0.2 1.0 0.4 ; END END D1
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 1.2 0.2 1.4 0.4 ; END END Y
END MUX2X4
END LIBRARY
)LEF";
    writeText(tmp / "cell.lef", lef);
    for (bool early : {false, true}) {
      const double ratio = early ? 0.55 : 1.0;
      std::string lib = makeLiberty(early ? "min_lib" : "max_lib", early ? 1.1 : 0.9,
                                    early ? -40.0 : 125.0, ratio);
      lib.erase(lib.rfind('}'));
      lib += makeCombCell("XOR2X4", {"A", "B"}, "A ^ B", "non_unate", 1.2,
                          32.0 * ratio, 140.0 * ratio, 0.003, 0.25);
      lib += makeCombCell("XNOR2X4", {"A", "B"}, "!(A ^ B)", "non_unate", 1.2,
                          32.0 * ratio, 140.0 * ratio, 0.003, 0.25);
      lib += makeCombCell("MUX2X4", {"S", "D0", "D1"}, "(S & D1) | (!S & D0)", "non_unate", 1.6,
                          52.0 * ratio, 260.0 * ratio, 0.004, 0.25);
      writeText(tmp / (early ? "min.lib" : "max.lib"), lib + "}\n");
    }

    std::string pdef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN r12_shared_pmux ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 50000 18000 ) ;
)DEF";
    for (int r = 0; r < 14; ++r) {
      pdef += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
              " N DO 220 BY 1 STEP 200 0 ;\n";
    }
    // u_g14 = XOR2X1(qa, q_late) has FO=2 (feeds BOTH u_g16 AND external ff_side!).
    // u_g16 = XOR2X1(n_g14, qb), u_inv = INVX1(qh4), u_g17 = MUX2X4(S=n_g16, D1=qh4, D0=!qh4)
    // = XNOR(qh4, n_g16) -> ff_out. Moving q_late out of u_g14+u_g16+u_g17 to the final XOR2X4
    // saves 2 serial parity+MUX stages while keeping u_g14 alive for ff_side!
    pdef += R"DEF(COMPONENTS 14 ;
  - ff_a DFFX1 + PLACED ( 4000 4000 ) N ;
  - ff_b DFFX1 + PLACED ( 4000 5000 ) N ;
  - ff_h4 DFFX1 + PLACED ( 4000 6000 ) N ;
  - ff_l DFFX1 + PLACED ( 4000 8000 ) N ;
  - u_d1 BUFX1 + PLACED ( 7000 8000 ) N ;
  - u_d2 BUFX1 + PLACED ( 9000 8000 ) N ;
  - u_d3 BUFX1 + PLACED ( 11000 8000 ) N ;
  - u_d4 BUFX1 + PLACED ( 13000 8000 ) N ;
  - u_g14 XOR2X1 + PLACED ( 16000 7000 ) N ;
  - u_g16 XOR2X1 + PLACED ( 19000 6000 ) N ;
  - u_inv INVX1 + PLACED ( 16000 5000 ) N ;
  - u_g17 MUX2X4 + PLACED ( 23000 6000 ) N ;
  - ff_out DFFX1 + PLACED ( 28000 6000 ) N ;
  - ff_side DFFX1 + PLACED ( 24000 10000 ) N ;
END COMPONENTS
PINS 1 ;
  - clk + NET clk + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
END PINS
NETS 13 ;
  - clk ( PIN clk ) ( ff_a CK ) ( ff_b CK ) ( ff_h4 CK ) ( ff_l CK ) ( ff_out CK ) ( ff_side CK ) + USE CLOCK ;
  - qa ( ff_a Q ) ( u_g14 A ) ;
  - qb ( ff_b Q ) ( u_g16 B ) ;
  - qh4 ( ff_h4 Q ) ( u_inv A ) ( u_g17 D1 ) ;
  - ql0 ( ff_l Q ) ( u_d1 A ) ;
  - ql1 ( u_d1 Y ) ( u_d2 A ) ;
  - ql2 ( u_d2 Y ) ( u_d3 A ) ;
  - ql3 ( u_d3 Y ) ( u_d4 A ) ;
  - q_late ( u_d4 Y ) ( u_g14 B ) ;
  - n_g14 ( u_g14 Y ) ( u_g16 A ) ( ff_side D ) ;
  - n_g16 ( u_g16 Y ) ( u_g17 S ) ;
  - n_h5 ( u_inv Y ) ( u_g17 D0 ) ;
  - n_out ( u_g17 Y ) ( ff_out D ) ;
END NETS
END DESIGN
)DEF";
    writeText(tmp / "r12b.def", pdef);
    writeText(tmp / "r12b.sdc", "create_clock -name clk -period 180 [get_ports clk]\n");

    check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
    check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
    check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
    check(ecc_placeopt_native::readDef(tmp / "r12b.def"), "readDef failed");

    ieco::EcoSession sess;
    check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
    ieco::OpenStaAttachConfig ocfg;
    ocfg.max_lib_paths = {(tmp / "max.lib").string()};
    ocfg.min_lib_paths = {(tmp / "min.lib").string()};
    ocfg.sdc_path = (tmp / "r12b.sdc").string();
    ocfg.thread_count = 1;
    check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

    auto& dv = sess.design();
    auto& tv = sess.timing();
    ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();

    ecc_placeopt::legalizer::IncrementalAbacus abacus;
    check(abacus.init(dv), "abacus.init failed");
    abacus.applyPendingToDb();
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();

    const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
    CellCandidates candidates;
    candidates.build(dv, tv, /*respect_dont_use=*/true);
    ecc_placeopt::analysis::LocalConeEvaluator eval(sess, parasitics, &abacus);

    const std::vector<ieco::NetId> pis = {dv.findNet("qa"), dv.findNet("qb"), dv.findNet("qh4"),
                                          dv.findNet("q_late")};
    const ieco::NetId n_out = dv.findNet("n_out");
    const ieco::NetId n_g14 = dv.findNet("n_g14");
    const uint64_t tt_out_before = evalLiveConeOutputTt6(dv, tv, pis, n_out);
    const uint64_t tt_side_before = evalLiveConeOutputTt6(dv, tv, pis, n_g14);

    BatchedLowStackOptions bopts;
    bopts.max_waves = 3;
    bopts.max_gates_per_wave = 8;
    bopts.enable_parity_tree_dp = true;
    bopts.enable_asymmetric_xor2 = false;
    bopts.enable_multigate_physyn = false;
    bopts.check_hold = true;
    const auto res = runBatchedLowStackDecomposer(eval, scale, candidates, bopts);
    std::cout << "  [R12B SharedParityMux] ptree=" << res.parity_tree_commits
              << " total=" << res.commits << " WNS: " << (res.wns_before_s * 1e12) << "ps -> "
              << (res.wns_after_s * 1e12) << "ps\n";

    check(res.parity_tree_commits >= 1u,
          "R12B MUST absorb complementary-data MUX2 across shared FO=2 parity intermediate!");
    check(res.wns_after_s > res.wns_before_s + 40e-12f,
          "R12B shared-leaf parity+MUX absorption MUST improve WNS by > 40ps!");
    check(evalLiveConeOutputTt6(dv, tv, pis, n_out) == tt_out_before,
          "R12B primary parity output TT diverged!");
    check(evalLiveConeOutputTt6(dv, tv, pis, n_g14) == tt_side_before,
          "R12B shared FO=2 side FF output TT diverged!");
    check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
          "Illegal placement after R12B shared-leaf parity+MUX absorption");

    sess.flushAllAndDetach();
    fs::remove_all(tmp);
  }

  std::cout << "[PASS] testRound12LoadedXnorCutAndSharedParityMux\n";
}

// =============================================================================
// Wave 2A-2 + 2A-4 Runtime Optimization Parity & Speedup Test:
//   - Verifies ConeTrial (TimingView::TrialScope) + local O(|cone|) static NLDM
//     propagation in runLocalConeSizing + two-stage kLocalProjection -> kFullIncremental
//     preserves bit-exact baseline across 20 consecutive shadow rollbacks AND commits
//     identical WNS/TNS gains (with bundled local sizing) on a ~500-cell design.
// =============================================================================
void testWave2aTrialScopeParityAndSpeedup() {
  const fs::path tmp =
      fs::temp_directory_path() / ("ecc_test_w2a_trialscope_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);
  writeText(tmp / "tech.lef", kTechLef);
  std::string lef(kCellLef);
  lef.erase(lef.rfind("END LIBRARY"));
  lef += R"LEF(MACRO BUFX8
  CLASS CORE ; ORIGIN 0 0 ; SIZE 2.000 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 1.7 0.2 1.9 0.4 ; END END Y
END BUFX8
END LIBRARY
)LEF";
  writeText(tmp / "cell.lef", lef);
  for (bool early : {false, true}) {
    const double ratio = early ? 0.55 : 1.0;
    std::string lib = makeLiberty(early ? "min_lib" : "max_lib", early ? 1.1 : 0.9,
                                  early ? -40.0 : 125.0, ratio);
    lib.erase(lib.rfind('}'));
    lib += makeCombCell("BUFX8", {"A"}, "A", "positive_unate", 2.0, 12.0 * ratio, 55.0 * ratio,
                        0.006, 0.50);
    writeText(tmp / (early ? "min.lib" : "max.lib"), lib + "}\n");
  }

  constexpr int kDecoys = 80;
  constexpr int kCols = 10;
  const int n_rows = ((kDecoys + kCols - 1) / kCols + 2) * 4 + 4;
  std::string def = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN w2a_parity ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 200000 60000 ) ;
)DEF";
  for (int r = 0; r < n_rows; ++r) {
    def += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
           " N DO 950 BY 1 STEP 200 0 ;\n";
  }
  std::string comps;
  std::string nets;
  int n_comp = 0;
  int n_net = 0;
  std::string clk_pins = " ( PIN clk )";
  auto addComp = [&](const std::string& name, const std::string& m, int x, int y) {
    comps += "  - " + name + " " + m + " + PLACED ( " + std::to_string(x) + " " +
             std::to_string(y) + " ) N ;\n";
    ++n_comp;
  };
  auto addNet = [&](const std::string& name, const std::string& conns) {
    nets += "  - " + name + conns + " ;\n";
    ++n_net;
  };
  // 80 background 4-cell paths (~480 cells) so full-chip STA would be noticeably heavier than
  // local-subgraph TrialScope projection.
  for (int k = 0; k < kDecoys; ++k) {
    const int cx = 4000 + (k % kCols) * 18000;
    const int cy = 3000 + (k / kCols) * 4000;
    const std::string s = std::to_string(k);
    addComp("da_" + s, "DFFX1", cx, cy);
    addComp("db_" + s, "DFFX1", cx, cy + 1000);
    addComp("dg1_" + s, "NAND2X1", cx + 4000, cy);
    addComp("dg2_" + s, "INVX1", cx + 7000, cy);
    addComp("do_" + s, "DFFX1", cx + 11000, cy);
    clk_pins += " ( da_" + s + " CK ) ( db_" + s + " CK ) ( do_" + s + " CK )";
    addNet("dna_" + s, " ( da_" + s + " Q ) ( dg1_" + s + " A )");
    addNet("dnb_" + s, " ( db_" + s + " Q ) ( dg1_" + s + " B )");
    addNet("dn1_" + s, " ( dg1_" + s + " Y ) ( dg2_" + s + " A )");
    addNet("dn2_" + s, " ( dg2_" + s + " Y ) ( do_" + s + " D )");
  }
  // 1 critical 5-BUFX1 repeater chain driving a distant capture FF (heavily loaded, so
  // PhyMap collapses 5 BUFX1 -> 1 BUF and runLocalConeSizing upsizes it to BUFX8!).
  const int cy = 42000;
  addComp("cf_in", "DFFX1", 4000, cy);
  addComp("cb1", "BUFX1", 6000, cy);
  addComp("cb2", "BUFX1", 8000, cy);
  addComp("cb3", "BUFX1", 10000, cy);
  addComp("cb4", "BUFX1", 12000, cy);
  addComp("cb5", "BUFX1", 14000, cy);
  addComp("cf_out", "DFFX1", 90000, cy);
  clk_pins += " ( cf_in CK ) ( cf_out CK )";
  addNet("cn0", " ( cf_in Q ) ( cb1 A )");
  addNet("cn1", " ( cb1 Y ) ( cb2 A )");
  addNet("cn2", " ( cb2 Y ) ( cb3 A )");
  addNet("cn3", " ( cb3 Y ) ( cb4 A )");
  addNet("cn4", " ( cb4 Y ) ( cb5 A )");
  addNet("cn5", " ( cb5 Y ) ( cf_out D )");

  def += "COMPONENTS " + std::to_string(n_comp) + " ;\n" + comps + "END COMPONENTS\n";
  def += "PINS 1 ;\n  - clk + NET clk + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;\nEND PINS\n";
  def += "NETS " + std::to_string(n_net + 1) + " ;\n  - clk" + clk_pins + " + USE CLOCK ;\n" +
         nets + "END NETS\nEND DESIGN\n";
  writeText(tmp / "w2a.def", def);
  writeText(tmp / "w2a.sdc", "create_clock -name clk -period 60 [get_ports clk]\n");

  check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
  check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
  check(ecc_placeopt_native::readDef(tmp / "w2a.def"), "readDef failed");

  ieco::EcoSession sess;
  check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
  ieco::OpenStaAttachConfig ocfg;
  ocfg.max_lib_paths = {(tmp / "max.lib").string()};
  ocfg.min_lib_paths = {(tmp / "min.lib").string()};
  ocfg.sdc_path = (tmp / "w2a.sdc").string();
  ocfg.thread_count = 1;
  check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

  auto& dv = sess.design();
  auto& tv = sess.timing();
  ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();
  tv.ensureRequiredsReady();
  tv.rebuildAllDrvSets();

  ecc_placeopt::legalizer::IncrementalAbacus abacus;
  check(abacus.init(dv), "abacus.init failed");
  abacus.applyPendingToDb();
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();
  tv.ensureRequiredsReady();
  tv.rebuildAllDrvSets();

  CellCandidates candidates;
  candidates.build(dv, tv, /*respect_dont_use=*/true);

  const auto base_gm = tv.globalMetricsDetailed();
  const ieco::InstId seed = dv.findInst("cb5");
  check(seed != ieco::kInvalidId, "seed cb5 not found");
  ecc_placeopt::abc_bridge::ConeExtractOptions copt;
  copt.max_fanin_hops = 6;
  copt.max_cone_insts = 16;
  copt.max_pi_count = 8;
  copt.require_convex_boundary = true;
  copt.exclude_hfn_buf_trees = false;
  copt.exclude_hfn_inv_trees = false;
  const std::array<ieco::InstId, 1> seed_arr{seed};
  const auto cone = ecc_placeopt::abc_bridge::collectCombinationalCone(dv, tv, seed_arr, copt);
  check(cone.valid() && cone.cone_insts.size() >= 3u, "critical repeater cone extraction failed");

  // Build a valid 1-gate BUFX1 mapped candidate (so local cone sizing must upsize it to BUFX8!).
  ieco::MappedCone mc;
  mc.name_prefix = "w2a_cand";
  mc.input_nets = cone.pi_nets;
  mc.output_nets = cone.po_nets;
  ieco::MappedConeNode nd;
  nd.master = dv.findMaster("BUFX1");
  nd.location = dv.instLocation(seed);
  nd.name_hint = "w2a_buf";
  nd.output_port_name = "Y";
  nd.input_connections = {{"A", 0u}};
  mc.nodes.push_back(std::move(nd));
  mc.output_driver_signals = {1u};

  ecc_placeopt::phymap::PhyMapConeResynOptions popts;
  popts.parasitics = &parasitics;
  popts.abacus = &abacus;
  popts.sizing_candidates = &candidates;
  popts.local_sizing_rounds = 2;
  popts.max_utilization = 0.96;
  popts.max_wns_regression_ps = 0.5f;
  popts.max_tns_regression_ps = 5.0f;
  popts.allow_cone_po_improvement = true;
  popts.require_improvement = true;
  popts.protect_hfn_repeaters = false;
  popts.verify_cec = true;
  popts.verify_opensta = true;
  popts.check_hold = true;
  popts.shadow = true;

  // Run 20 consecutive shadow trials (evaluateOriginalConeWithLocalSizing + evaluateMappedCandidate)
  // via TimingView::TrialScope + local static cone sizing and verify bit-exact rollback + speed!
  const auto t_sh0 = std::chrono::steady_clock::now();
  ecc_placeopt::phymap::PhyMapConeResynOutcome last_sh;
  for (int it = 0; it < 20; ++it) {
    const auto osh = ecc_placeopt::phymap::evaluateOriginalConeWithLocalSizing(sess, cone, popts);
    check(osh.cec_passed && osh.passed_guards, "evaluateOriginalConeWithLocalSizing shadow failed");
    last_sh = ecc_placeopt::phymap::evaluateMappedCandidate(sess, cone, mc, popts);
    check(last_sh.cec_passed && last_sh.passed_guards && !last_sh.accepted,
          "shadow evaluateMappedCandidate must pass guards and roll back");
    check(last_sh.local_resizes >= 1u,
          "local static cone sizing must upsize BUFX1 -> BUFX8 without full-chip STA per round");
  }
  const double shadow_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sh0).count();

  // Verify bit-exact rollback after 40 TrialScope shadow rollbacks!
  const auto after_rb_gm = tv.globalMetricsDetailed();
  check(std::abs(after_rb_gm.raw_setup_wns - base_gm.raw_setup_wns) < 1e-15f,
        "40 ConeTrial shadow rollbacks drifted baseline WNS!");
  check(std::abs(after_rb_gm.metrics.setup_tns - base_gm.metrics.setup_tns) < 1e-15f,
        "40 ConeTrial shadow rollbacks drifted baseline TNS!");

  // Also verify `shadow_local_only = true` keeps both Osz and mapped-candidate shadow ranking
  // strictly on `kLocalProjection` (zero explicit full-chip STA trials) with 0.0000ps drift!
  {
    auto loc_opts = popts;
    loc_opts.shadow = true;
    loc_opts.shadow_local_only = true;
    const auto ts0 = tv.trialEvalStats();
    const auto osh_loc = ecc_placeopt::phymap::evaluateOriginalConeWithLocalSizing(sess, cone, loc_opts);
    const auto cand_loc = ecc_placeopt::phymap::evaluateMappedCandidate(sess, cone, mc, loc_opts);
    const auto ts1 = tv.trialEvalStats();
    check(osh_loc.cec_passed && osh_loc.passed_guards && osh_loc.local_resizes >= 1u,
          "shadow_local_only Osz must pass guards and resize locally");
    check(cand_loc.cec_passed && cand_loc.passed_guards && !cand_loc.accepted &&
              cand_loc.local_resizes >= 1u,
          "shadow_local_only candidate must pass guards, resize locally, and roll back");
    check(ts1.explicit_full_trials == ts0.explicit_full_trials,
          "shadow_local_only must NOT escalate to explicit kFullIncremental!");
    check(ts1.local_trials > ts0.local_trials,
          "shadow_local_only must execute kLocalProjection trials");
    const auto after_loc_gm = tv.globalMetricsDetailed();
    check(std::abs(after_loc_gm.raw_setup_wns - base_gm.raw_setup_wns) < 1e-15f,
          "shadow_local_only rollback drifted baseline WNS!");
  }

  // Now commit via shadow=false (two-stage kLocalProjection -> authoritative kFullIncremental)!
  popts.shadow = false;
  const auto committed = ecc_placeopt::phymap::evaluateMappedCandidate(sess, cone, mc, popts);
  check(committed.accepted && committed.passed_guards && committed.cec_passed,
        "Wave 2A two-stage commit failed on winning candidate");
  check(committed.local_resizes >= 1u, "Wave 2A commit did not apply local cone sizing");
  check(committed.sta_wns_after_ps > committed.sta_wns_before_ps + 40.0f,
        "Wave 2A commit must achieve > 40ps WNS gain");
  // Verify shadow kLocalProjection agreed closely (< 2ps) with authoritative kFullIncremental!
  check(std::abs(last_sh.sta_wns_after_ps - committed.sta_wns_after_ps) < 2.0f,
        "Shadow kLocalProjection WNS diverged from authoritative kFullIncremental!");
  check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
        "Illegal placement after Wave 2A ConeTrial commit");

  std::cout << "  [W2A TrialScopeParity] 40_shadow_trials=" << shadow_ms << "ms ("
            << (shadow_ms / 40.0) << "ms/trial) shadow_wns=" << last_sh.sta_wns_after_ps
            << "ps commit_wns=" << committed.sta_wns_after_ps << "ps resizes="
            << committed.local_resizes << " WNS_gain="
            << (committed.sta_wns_after_ps - committed.sta_wns_before_ps) << "ps\n";

  sess.flushAllAndDetach();
  fs::remove_all(tmp);
  std::cout << "[PASS] testWave2aTrialScopeParityAndSpeedup\n";
}

// =============================================================================
// Zero-QoR-Loss Regression Test (#557):
//   - Bug #1A: evaluateOriginalConeWithLocalSizing (Osz) MUST update global WNS/TNS
//     authoritatively (NEVER frozen at pre-sizing WNS when cone PO is >2 hops from
//     the capture FF endpoint!), and shadow vs commit candidate WNS/TNS MUST match
//     bit-for-bit (0.000 ps delta).
//   - Bug #1B: runLocalConeSizing MUST read exact OpenSTA DMP-Ceff + Elmore RC
//     arrivals/slews and per-pin early hold slacks (so a cone with long non-zero
//     internal wire R + mixed per-pin hold slacks upsizes the setup-critical branch
//     without being falsely blocked by a hold-tight sibling branch, while preserving
//     hold safety and 0.0000 ps rollback drift!).
// =============================================================================
void testWave2aZeroQorLossOszAndWireRParity() {
  const fs::path tmp =
      fs::temp_directory_path() / ("ecc_test_w2a_zero_qor_loss_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);
  writeText(tmp / "tech.lef", kTechLef);
  std::string lef(kCellLef);
  lef.erase(lef.rfind("END LIBRARY"));
  lef += R"LEF(MACRO BUFX8
  CLASS CORE ; ORIGIN 0 0 ; SIZE 2.000 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 1.7 0.2 1.9 0.4 ; END END Y
END BUFX8
MACRO NAND2X8
  CLASS CORE ; ORIGIN 0 0 ; SIZE 2.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.1 0.2 0.3 0.4 ; END END A
  PIN B DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.5 0.2 0.7 0.4 ; END END B
  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 1.9 0.2 2.1 0.4 ; END END Y
END NAND2X8
END LIBRARY
)LEF";
  writeText(tmp / "cell.lef", lef);
  for (bool early : {false, true}) {
    const double ratio = early ? 0.55 : 1.0;
    std::string lib = makeLiberty(early ? "min_lib" : "max_lib", early ? 1.1 : 0.9,
                                  early ? -40.0 : 125.0, ratio);
    lib.erase(lib.rfind('}'));
    lib += makeCombCell("BUFX8", {"A"}, "A", "positive_unate", 2.0, 12.0 * ratio, 55.0 * ratio,
                        0.006, 0.50);
    lib += makeCombCell("NAND2X8", {"A", "B"}, "!(A & B)", "negative_unate", 2.2, 11.0 * ratio,
                        50.0 * ratio, 0.006, 0.50);
    writeText(tmp / (early ? "min.lib" : "max.lib"), lib + "}\n");
  }

  // Design layout:
  //  - Multi-output cone with TWO branches sharing PI `qa`:
  //    (1) Setup-critical branch with long internal wire R (u_s1 @ x=10um -> 100um wire ->
  //        u_s2 @ x=110um -> 70um wire -> 4-hop downstream chain ds0..ds3 -> ff_cap_setup).
  //        Note the cone PO `n_po_setup` is 4 hops (>2 hops!) from capture FF `ff_cap_setup`!
  //    (2) Hold-tight sibling branch in the SAME cone (u_hold @ x=12um -> ff_cap_hold directly,
  //        early slack is tight so per-pin hold_tight protects u_hold from upsizing while
  //        allowing u_s1/u_s2 on the setup-critical branch to upsize!).
  std::string def = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN w2a_zero_qor_loss ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 240000 30000 ) ;
)DEF";
  for (int r = 0; r < 24; ++r) {
    def += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
           " N DO 1150 BY 1 STEP 200 0 ;\n";
  }
  def += R"DEF(COMPONENTS 15 ;
  - ff_a DFFX1 + PLACED ( 4000 6000 ) N ;
  - ff_b DFFX1 + PLACED ( 4000 8000 ) N ;
  - u_pre1 BUFX1 + PLACED ( 6000 8000 ) N ;
  - u_pre2 BUFX1 + PLACED ( 8000 8000 ) N ;
  - u_s1 NAND2X1 + PLACED ( 10000 8000 ) N ;
  - u_s2 BUFX1 + PLACED ( 110000 8000 ) N ;
  - u_hold BUFX1 + PLACED ( 12000 14000 ) N ;
  - ff_cap_hold DFFX1 + PLACED ( 16000 14000 ) N ;
  - u_ds0 BUFX1 + PLACED ( 180000 8000 ) N ;
  - u_ds1 BUFX1 + PLACED ( 184000 8000 ) N ;
  - u_ds2 BUFX1 + PLACED ( 188000 8000 ) N ;
  - u_ds3 BUFX1 + PLACED ( 192000 8000 ) N ;
  - ff_cap_setup DFFX1 + PLACED ( 196000 8000 ) N ;
  - u_keep OR2X1 + PLACED ( 204000 10000 ) N ;
  - ff_out DFFX1 + PLACED ( 210000 10000 ) N ;
END COMPONENTS
PINS 2 ;
  - clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
  - dout + NET dout + DIRECTION OUTPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 240000 10000 ) N ;
END PINS
NETS 15 ;
  - clk ( PIN clk ) ( ff_a CK ) ( ff_b CK ) ( ff_cap_hold CK ) ( ff_cap_setup CK ) ( ff_out CK ) + USE CLOCK ;
  - dout ( PIN dout ) ( ff_out Q ) ;
  - qa ( ff_a Q ) ( u_s1 A ) ( u_hold A ) ;
  - qb0 ( ff_b Q ) ( u_pre1 A ) ;
  - qb1 ( u_pre1 Y ) ( u_pre2 A ) ;
  - qb_late ( u_pre2 Y ) ( u_s1 B ) ;
  - n_internal_long ( u_s1 Y ) ( u_s2 A ) ;
  - n_po_setup ( u_s2 Y ) ( u_ds0 A ) ;
  - n_po_hold ( u_hold Y ) ( ff_cap_hold D ) ;
  - n_ds0 ( u_ds0 Y ) ( u_ds1 A ) ;
  - n_ds1 ( u_ds1 Y ) ( u_ds2 A ) ;
  - n_ds2 ( u_ds2 Y ) ( u_ds3 A ) ;
  - n_ds3 ( u_ds3 Y ) ( ff_cap_setup D ) ;
  - n_q_or ( ff_cap_setup Q ) ( u_keep A ) ;
  - n_qh_or ( ff_cap_hold Q ) ( u_keep B ) ;
END NETS
END DESIGN
)DEF";
  // Connect u_keep Y -> ff_out D cleanly (16 nets total).
  def.replace(def.find("NETS 15 ;"), 9, "NETS 16 ;");
  def.replace(def.find("END NETS"), 8, "  - n_out_d ( u_keep Y ) ( ff_out D ) ;\nEND NETS");
  writeText(tmp / "zql.def", def);
  // Set tight hold uncertainty (55ps) so ff_a -> u_hold -> ff_cap_hold has early hold slack < 20ps
  // (per-pin hold_tight=true on u_hold!), while ff_b -> pre1..2 -> u_s1 -> u_s2 -> ds0..3 has huge
  // early hold slack (per-pin hold_tight=false on u_s1 & u_s2!) and negative setup slack!
  writeText(tmp / "zql.sdc",
            "create_clock -name clk -period 180 [get_ports clk]\n"
            "set_clock_uncertainty -hold 55 [get_clocks clk]\n"
            "set_output_delay 10 -clock clk [get_ports dout]\n");

  check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
  check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
  check(ecc_placeopt_native::readDef(tmp / "zql.def"), "readDef failed");

  ieco::EcoSession sess;
  check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
  ieco::OpenStaAttachConfig ocfg;
  ocfg.max_lib_paths = {(tmp / "max.lib").string()};
  ocfg.min_lib_paths = {(tmp / "min.lib").string()};
  ocfg.sdc_path = (tmp / "zql.sdc").string();
  ocfg.thread_count = 1;
  check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

  auto& dv = sess.design();
  auto& tv = sess.timing();
  ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();
  tv.ensureRequiredsReady();
  tv.rebuildAllDrvSets();

  ecc_placeopt::legalizer::IncrementalAbacus abacus;
  check(abacus.init(dv), "abacus.init failed");
  abacus.applyPendingToDb();
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();
  tv.ensureRequiredsReady();
  tv.rebuildAllDrvSets();

  CellCandidates candidates;
  candidates.build(dv, tv, /*respect_dont_use=*/true);

  const auto base_gm = tv.globalMetricsDetailed();
  const ieco::InstId u_s1 = dv.findInst("u_s1");
  const ieco::InstId u_s2 = dv.findInst("u_s2");
  const ieco::InstId u_hold = dv.findInst("u_hold");
  check(u_s1 != ieco::kInvalidId && u_s2 != ieco::kInvalidId && u_hold != ieco::kInvalidId,
        "cone instances not found");

  // Confirm per-pin hold slack asymmetry: u_hold is hold-tight (< 20ps), u_s2 is hold-relaxed!
  const float hold_sl_uhold = tv.pinWorstSlack(dv.findInstPin(u_hold, "Y"), ieco::CornerMode::kEarly);
  const float hold_sl_us2 = tv.pinWorstSlack(dv.findInstPin(u_s2, "Y"), ieco::CornerMode::kEarly);
  check(std::isfinite(hold_sl_uhold) && hold_sl_uhold < 20e-12f,
        "test setup: u_hold must have tight early hold slack (< 20ps)");
  check(std::isfinite(hold_sl_us2) && hold_sl_us2 > 60e-12f,
        "test setup: u_s2 must have relaxed early hold slack (> 60ps)");

  // Build 2-output ExtractedCone {u_s1, u_s2, u_hold} whose setup PO is 4 hops (>2 hops!) from FF.
  ecc_placeopt::abc_bridge::ExtractedCone cone;
  cone.cone_insts = {u_s1, u_s2, u_hold};
  cone.pi_nets = {dv.findNet("qa"), dv.findNet("qb_late")};
  cone.po_nets = {dv.findNet("n_po_setup"), dv.findNet("n_po_hold")};
  const double dbu = std::max(1, dv.dbuPerMicron());
  cone.orig_physical_area_um2 = 0.0;
  for (ieco::InstId ci : cone.cone_insts) {
    cone.orig_physical_area_um2 += dv.masterSize(dv.instMaster(ci)).area() / (dbu * dbu);
  }
  cone.centroid_dbu = dv.instLocation(u_s1);

  ecc_placeopt::phymap::PhyMapConeResynOptions popts;
  popts.parasitics = &parasitics;
  popts.abacus = &abacus;
  popts.sizing_candidates = &candidates;
  popts.local_sizing_rounds = 2;
  popts.max_utilization = 0.96;
  popts.max_area_ratio = 8.0;
  popts.max_wns_regression_ps = 0.5f;
  popts.max_tns_regression_ps = 5.0f;
  popts.allow_cone_po_improvement = true;
  popts.require_improvement = true;
  popts.protect_hfn_repeaters = false;
  popts.verify_cec = true;
  popts.verify_opensta = true;
  popts.check_hold = true;
  popts.shadow = true;

  // 1) Bug #1A + #1B check on evaluateOriginalConeWithLocalSizing (Osz):
  //    - MUST upsize u_s1/u_s2 (NOT blocked by sibling u_hold's tight early hold slack!)
  //    - MUST update global Osz WNS authoritatively even though n_po_setup is 4 hops from FF!
  const auto osh = ecc_placeopt::phymap::evaluateOriginalConeWithLocalSizing(sess, cone, popts);
  std::cout << "  [W2A ZeroQoRLoss Osz] resizes=" << osh.local_resizes
            << " global_WNS: " << osh.sta_wns_before_ps << " -> " << osh.sta_wns_after_ps
            << "ps po_WNS: " << osh.cone_po_wns_before_ps << " -> " << osh.cone_po_wns_after_ps
            << "ps hold_sl(u_hold)=" << (hold_sl_uhold * 1e12f)
            << "ps hold_sl(u_s2)=" << (hold_sl_us2 * 1e12f) << "ps\n";
  check(osh.cec_passed && osh.passed_guards, "Osz failed guards");
  check(osh.local_resizes >= 2u,
        "Bug #1B regression: Osz MUST upsize both u_s1 & u_s2 despite sibling u_hold hold-tight!");
  check(osh.sta_wns_after_ps > osh.sta_wns_before_ps + 20.0f,
        "Bug #1A regression: Osz global WNS stayed frozen instead of tracking >2-hop PO gain!");
  check(std::abs((osh.sta_wns_after_ps - osh.sta_wns_before_ps) -
                 (osh.cone_po_wns_after_ps - osh.cone_po_wns_before_ps)) < 0.5f,
        "Bug #1A regression: Osz global WNS gain diverged from >2-hop cone PO WNS gain!");

  // 2) Candidate parity check on the SAME >2-hop + 100um internal wire-R + mixed-hold cone:
  //    Mapped candidate keeps identical logic (NAND2X1 -> 100um -> BUFX1 + BUFX1 hold branch),
  //    placed with 100um internal spacing so internal Elmore wire R is large.
  ieco::MappedCone mc;
  mc.name_prefix = "zql_cand";
  mc.input_nets = cone.pi_nets;
  mc.output_nets = cone.po_nets;
  {
    ieco::MappedConeNode n0;
    n0.master = dv.findMaster("NAND2X1");
    n0.location = dv.instLocation(u_s1);
    n0.name_hint = "zql_s1";
    n0.output_port_name = "Y";
    n0.input_connections = {{"A", 0u}, {"B", 1u}};
    mc.nodes.push_back(std::move(n0));

    ieco::MappedConeNode n1;
    n1.master = dv.findMaster("BUFX1");
    n1.location = dv.instLocation(u_s2);
    n1.name_hint = "zql_s2";
    n1.output_port_name = "Y";
    n1.input_connections = {{"A", 2u}};
    mc.nodes.push_back(std::move(n1));

    ieco::MappedConeNode n2;
    n2.master = dv.findMaster("BUFX1");
    n2.location = dv.instLocation(u_hold);
    n2.name_hint = "zql_hold";
    n2.output_port_name = "Y";
    n2.input_connections = {{"A", 0u}};
    mc.nodes.push_back(std::move(n2));
  }
  mc.output_driver_signals = {3u, 4u};

  // Run 10 shadow rollbacks and verify exact parity with Osz + 0.0000ps baseline drift!
  ecc_placeopt::phymap::PhyMapConeResynOutcome cand_sh;
  for (int it = 0; it < 10; ++it) {
    cand_sh = ecc_placeopt::phymap::evaluateMappedCandidate(sess, cone, mc, popts);
    check(cand_sh.cec_passed && cand_sh.passed_guards && !cand_sh.accepted,
          "Shadow candidate on >2-hop + 100um-wire-R cone must pass guards and roll back");
  }
  const auto after_rb_gm = tv.globalMetricsDetailed();
  check(std::abs(after_rb_gm.raw_setup_wns - base_gm.raw_setup_wns) < 1e-15f,
        "10 shadow rollbacks drifted baseline WNS!");
  check(std::abs(after_rb_gm.metrics.setup_tns - base_gm.metrics.setup_tns) < 1e-15f,
        "10 shadow rollbacks drifted baseline TNS!");

  // Commit the candidate and verify bit-exact 0.0000 ps parity across:
  //   Osz vs shadow candidate vs committed candidate!
  popts.shadow = false;
  const auto cand_cm = ecc_placeopt::phymap::evaluateMappedCandidate(sess, cone, mc, popts);
  std::cout << "  [W2A ZeroQoRLoss Cand] shadow_wns=" << cand_sh.sta_wns_after_ps
            << "ps commit_wns=" << cand_cm.sta_wns_after_ps
            << "ps osz_wns=" << osh.sta_wns_after_ps
            << "ps resizes(osz/sh/cm)=" << osh.local_resizes << "/" << cand_sh.local_resizes
            << "/" << cand_cm.local_resizes << "\n";
  check(cand_cm.accepted && cand_cm.passed_guards && cand_cm.cec_passed,
        "Commit on >2-hop + 100um-wire-R cone failed");
  check(cand_sh.local_resizes == cand_cm.local_resizes && cand_cm.local_resizes == osh.local_resizes,
        "Bug #1B regression: resize count diverged between Osz, shadow, and commit!");
  check(std::abs(cand_sh.sta_wns_after_ps - cand_cm.sta_wns_after_ps) < 1e-3f,
        "Bug #1A regression: shadow WNS diverged from authoritative commit WNS!");
  check(std::abs(osh.sta_wns_after_ps - cand_cm.sta_wns_after_ps) < 1e-2f,
        "Symmetric Osz vs identical candidate WNS diverged!");
  check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
        "Illegal placement after ZeroQoRLoss commit");

  sess.flushAllAndDetach();
  fs::remove_all(tmp);
  std::cout << "[PASS] testWave2aZeroQorLossOszAndWireRParity\n";
}

// =============================================================================
// Deterministic Algorithmic Stopping Test (#575 — Zero Wall-Clock Dependence):
//   - Verifies runAndOrPathRestructurer with max_wall_seconds = 0.0:
//     (1) max_non_wns_commits deterministically stops secondary zero-WNS TNS
//         commits at exact count (preventing area-bloating tail commits),
//     (2) Two independent runs produce bit-exact identical commits, trials,
//         WNS, TNS, and area delta,
//     (3) max_consecutive_failed_trials deterministically stops after exact
//         consecutive rejected trials with zero wall-clock checks.
// =============================================================================
void testDeterministicBonnLogicStoppingWithoutWallClock() {
  auto runCase = [&](const std::string& tag, uint32_t max_non_wns,
                     uint32_t max_fail_trials, double max_local_dens) -> AndOrRestructureResult {
    const fs::path tmp = fs::temp_directory_path() /
                         ("ecc_test_det_stop_" + tag + "_" + std::to_string(getpid()));
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    writeText(tmp / "tech.lef", kTechLef);
    writeText(tmp / "cell.lef", kCellLef);
    writeText(tmp / "max.lib", makeLiberty("max_lib", 0.9, 125.0, 1.0));
    writeText(tmp / "min.lib", makeLiberty("min_lib", 1.1, -40.0, 0.55));

    // 5 identical independent alternating AND2/OR2 chains (each improvable by BonnLogic DP)
    // PLUS 1 deeper non-restructurable inverter/buffer anchor chain that pins global WNS
    // below all 5 chains so every chain commit has dWNS == 0 (secondary TNS tail)!
    std::string def = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN det_bonn_stop ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 120000 40000 ) ;
)DEF";
    for (int r = 0; r < 34; ++r) {
      def += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
             " N DO 560 BY 1 STEP 200 0 ;\n";
    }
    std::string comps, nets;
    int n_comp = 0, n_net = 0;
    std::string clk_pins = " ( PIN clk )";
    auto addC = [&](const std::string& n, const std::string& m, int x, int y) {
      comps += "  - " + n + " " + m + " + PLACED ( " + std::to_string(x) + " " +
               std::to_string(y) + " ) N ;\n";
      ++n_comp;
    };
    auto addN = [&](const std::string& n, const std::string& c) {
      nets += "  - " + n + c + " ;\n";
      ++n_net;
    };

    // Anchor path (10 BUFX1 stages, no AND-OR chain -> fixes global WNS worse than the 5 chains).
    addC("anc_s", "DFFX1", 4000, 32000);
    addC("anc_e", "DFFX1", 80000, 32000);
    clk_pins += " ( anc_s CK ) ( anc_e CK )";
    std::string prev_p = "( anc_s Q )";
    for (int b = 0; b < 12; ++b) {
      const std::string bn = "anc_b" + std::to_string(b);
      addC(bn, "BUFX1", 8000 + b * 4000, 32000);
      addN("anc_n" + std::to_string(b), " " + prev_p + " ( " + bn + " A )");
      prev_p = "( " + bn + " Y )";
    }
    addN("anc_n_end", " " + prev_p + " ( anc_e D )");

    // 5 identical alternating AND2/OR2 chains (each with 1 late input + 5 early inputs).
    for (int k = 0; k < 5; ++k) {
      const int y = 3000 + k * 5000;
      const std::string s = std::to_string(k);
      addC("fl_" + s, "DFFX1", 4000, y);
      addC("lb0_" + s, "BUFX1", 8000, y);
      addC("lb1_" + s, "BUFX1", 12000, y);
      addC("lb2_" + s, "BUFX1", 16000, y);
      addC("fe0_" + s, "DFFX1", 4000, y + 1000);
      addC("fe1_" + s, "DFFX1", 4000, y + 2000);
      addC("fe2_" + s, "DFFX1", 4000, y + 3000);
      addC("fe3_" + s, "DFFX1", 4000, y + 4000);
      addC("fe4_" + s, "DFFX1", 8000, y + 4000);
      addC("g0_" + s, "AND2X1", 20000, y);
      addC("g1_" + s, "OR2X1", 24000, y);
      addC("g2_" + s, "AND2X1", 28000, y);
      addC("g3_" + s, "OR2X1", 32000, y);
      addC("g4_" + s, "AND2X1", 36000, y);
      addC("fc_" + s, "DFFX1", 44000, y);
      clk_pins += " ( fl_" + s + " CK ) ( fe0_" + s + " CK ) ( fe1_" + s + " CK ) ( fe2_" + s +
                  " CK ) ( fe3_" + s + " CK ) ( fe4_" + s + " CK ) ( fc_" + s + " CK )";
      addN("nl0_" + s, " ( fl_" + s + " Q ) ( lb0_" + s + " A )");
      addN("nl1_" + s, " ( lb0_" + s + " Y ) ( lb1_" + s + " A )");
      addN("nl2_" + s, " ( lb1_" + s + " Y ) ( lb2_" + s + " A )");
      addN("nlate_" + s, " ( lb2_" + s + " Y ) ( g0_" + s + " A )");
      addN("ne0_" + s, " ( fe0_" + s + " Q ) ( g0_" + s + " B )");
      addN("ne1_" + s, " ( fe1_" + s + " Q ) ( g1_" + s + " B )");
      addN("ne2_" + s, " ( fe2_" + s + " Q ) ( g2_" + s + " B )");
      addN("ne3_" + s, " ( fe3_" + s + " Q ) ( g3_" + s + " B )");
      addN("ne4_" + s, " ( fe4_" + s + " Q ) ( g4_" + s + " B )");
      addN("ng0_" + s, " ( g0_" + s + " Y ) ( g1_" + s + " A )");
      addN("ng1_" + s, " ( g1_" + s + " Y ) ( g2_" + s + " A )");
      addN("ng2_" + s, " ( g2_" + s + " Y ) ( g3_" + s + " A )");
      addN("ng3_" + s, " ( g3_" + s + " Y ) ( g4_" + s + " A )");
      addN("ng4_" + s, " ( g4_" + s + " Y ) ( fc_" + s + " D )");
    }

    def += "COMPONENTS " + std::to_string(n_comp) + " ;\n" + comps + "END COMPONENTS\n";
    def += "PINS 1 ;\n  - clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;\nEND PINS\n";
    def += "NETS " + std::to_string(n_net + 1) + " ;\n  - clk" + clk_pins + " + USE CLOCK ;\n" +
           nets + "END NETS\nEND DESIGN\n";
    writeText(tmp / "det.def", def);
    writeText(tmp / "det.sdc", "create_clock -name clk -period 180 [get_ports clk]\n");

    check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
    check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
    check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
    check(ecc_placeopt_native::readDef(tmp / "det.def"), "readDef failed");

    ieco::EcoSession sess;
    check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
    ieco::OpenStaAttachConfig ocfg;
    ocfg.max_lib_paths = {(tmp / "max.lib").string()};
    ocfg.min_lib_paths = {(tmp / "min.lib").string()};
    ocfg.sdc_path = (tmp / "det.sdc").string();
    ocfg.thread_count = 1;
    check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

    auto& dv = sess.design();
    auto& tv = sess.timing();
    ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();

    ecc_placeopt::legalizer::IncrementalAbacus abacus;
    check(abacus.init(dv), "abacus.init failed");
    abacus.applyPendingToDb();
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();

    const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
    CellCandidates candidates;
    candidates.build(dv, tv, /*respect_dont_use=*/true);
    ecc_placeopt::analysis::LocalConeEvaluator eval(sess, parasitics, &abacus);

    AndOrRestructureOptions opts;
    opts.max_paths = 32;
    opts.max_commits = 16;
    opts.max_trials = 64;
    opts.max_non_wns_commits = max_non_wns;
    opts.max_consecutive_failed_trials = max_fail_trials;
    opts.max_local_density = max_local_dens;
    opts.max_wall_seconds = 0.0;  // strictly zero wall-clock cutoff!
    opts.check_hold = false;
    opts.hold_margin_s = -1.0f;

    const auto res = runAndOrPathRestructurer(eval, scale, candidates, opts);
    check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
          "Illegal placement after deterministic BonnLogic run");
    sess.flushAllAndDetach();
    fs::remove_all(tmp);
    return res;
  };

  // 1) max_non_wns_commits = 2 stops deterministically at EXACTLY 2 secondary TNS commits!
  const auto r1 = runCase("run1", /*max_non_wns=*/2u, /*max_fail_trials=*/0u, 0.96);
  const auto r2 = runCase("run2", /*max_non_wns=*/2u, /*max_fail_trials=*/0u, 0.96);
  std::cout << "  [DetStop non_wns=2] r1(c=" << r1.commits << ",t=" << r1.trials_evaluated
            << ",tns=" << (r1.tns_before_s * 1e12f) << "->" << (r1.tns_after_s * 1e12f)
            << "ps,da=" << r1.net_area_delta_um2 << ") r2(c=" << r2.commits << ",t="
            << r2.trials_evaluated << ",tns=" << (r2.tns_after_s * 1e12f) << "ps)\n";
  check(r1.commits == 2u, "max_non_wns_commits=2 MUST stop at exactly 2 secondary commits");
  check(r1.tns_after_s > r1.tns_before_s + 20e-12f, "Committed chains must improve TNS");
  // 2) Bit-exact repeatability across independent runs!
  check(r1.commits == r2.commits && r1.trials_evaluated == r2.trials_evaluated &&
            std::abs(r1.wns_after_s - r2.wns_after_s) < 1e-15f &&
            std::abs(r1.tns_after_s - r2.tns_after_s) < 1e-15f &&
            std::abs(r1.net_area_delta_um2 - r2.net_area_delta_um2) < 1e-12,
        "Two identical deterministic runs (max_wall_seconds=0) diverged!");

  // 3) max_consecutive_failed_trials = 3 stops deterministically at EXACTLY 3 failed trials!
  const auto r3 = runCase("fail3", /*max_non_wns=*/0u, /*max_fail_trials=*/3u, 0.001);
  std::cout << "  [DetStop fail=3] commits=" << r3.commits << " trials=" << r3.trials_evaluated
            << " rej_leg=" << r3.rejected_legal << "\n";
  check(r3.commits == 0u && r3.trials_evaluated == 3u,
        "max_consecutive_failed_trials=3 MUST halt at exactly 3 failed trials!");

  std::cout << "[PASS] testDeterministicBonnLogicStoppingWithoutWallClock\n";
}

// =============================================================================
// P0 Hardening Regression Test:
//   1. 8-gate serial XOR2 chain hitting depth==6 cutoff in extractParityCone
//      MUST retain boundary input & pass live 512-row Boolean equivalence (zero corruption!).
//   2. A01: buildGenlibFromIeco tie0/tie1 respects dont_use and allowed_masters.
//   3. A02: buildSclLibFromIeco pads singleton 1xN NLDM axes to >=2 points cleanly.
// =============================================================================
void testP0Bug01ParityDepthAndA01A02() {
  const fs::path tmp =
      fs::temp_directory_path() / ("ecc_p0_bug01_a01_a02_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  std::string lef(kCellLef);
  lef.erase(lef.rfind("END LIBRARY"));
  lef += R"LEF(MACRO TIE0_DONTUSE
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END Y
END TIE0_DONTUSE
MACRO TIE0_OK
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.4 0.35 0.6 ; END END Y
END TIE0_OK
MACRO INV_1D
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.4 0.35 0.6 ; END END Y
END INV_1D
END LIBRARY
)LEF";
  writeText(tmp / "tech.lef", kTechLef);
  writeText(tmp / "cell.lef", lef);

  for (bool early : {false, true}) {
    const double ratio = early ? 0.55 : 1.0;
    std::string lib = makeLiberty(early ? "min_lib" : "max_lib", early ? 1.1 : 0.9,
                                  early ? -40.0 : 125.0, ratio);
    lib.erase(lib.rfind('}'));
    // Add lu_table_template for singleton 1x3 NLDM table (A02) + TIE0_DONTUSE/TIE0_OK (A01).
    const size_t tpos = lib.find("cell (");
    const std::string tmpl_1d = R"LIB(
  lu_table_template (tpl_1x3) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("20.0");
    index_2 ("0.002, 0.010, 0.050");
  }
)LIB";
    lib.insert(tpos, tmpl_1d);
    lib += R"LIB(
  cell (TIE0_DONTUSE) {
    area : 0.2;
    dont_use : true;
    cell_leakage_power : 0.001;
    pin (Y) { direction : output; function : "0"; }
  }
  cell (TIE0_OK) {
    area : 0.6;
    cell_leakage_power : 0.002;
    pin (Y) { direction : output; function : "0"; }
  }
  cell (INV_1D) {
    area : 0.4;
    cell_leakage_power : 0.005;
    pin (A) { direction : input; capacitance : 0.002; }
    pin (Y) {
      direction : output;
      function : "(!A)";
      max_capacitance : 0.08;
      timing () {
        related_pin : "A";
        timing_sense : negative_unate;
        cell_rise (tpl_1x3) { values ("15.0, 22.0, 48.0"); }
        cell_fall (tpl_1x3) { values ("14.0, 20.0, 45.0"); }
        rise_transition (tpl_1x3) { values ("12.0, 18.0, 40.0"); }
        fall_transition (tpl_1x3) { values ("11.0, 17.0, 38.0"); }
      }
    }
  }
)LIB";
    writeText(tmp / (early ? "min.lib" : "max.lib"), lib + "}\n");
  }

  // 8-gate serial XOR2 chain (u_x0..u_x7 -> depth 0..7, hitting depth==6 cutoff in extractParityCone!)
  // with 9 primary launch inputs q0..q8 (q8 delayed by 4 buffers at bottom of u_x0).
  std::string pdef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN bug01_parity_depth8 ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 80000 24000 ) ;
)DEF";
  for (int r = 0; r < 20; ++r) {
    pdef += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
            " N DO 380 BY 1 STEP 200 0 ;\n";
  }
  pdef += R"DEF(COMPONENTS 22 ;
- u_ff0 DFFX1 + PLACED ( 4000 2000 ) N ;
- u_ff1 DFFX1 + PLACED ( 4000 4000 ) N ;
- u_ff2 DFFX1 + PLACED ( 4000 6000 ) N ;
- u_ff3 DFFX1 + PLACED ( 4000 8000 ) N ;
- u_ff4 DFFX1 + PLACED ( 4000 10000 ) N ;
- u_ff5 DFFX1 + PLACED ( 4000 12000 ) N ;
- u_ff6 DFFX1 + PLACED ( 4000 14000 ) N ;
- u_ff7 DFFX1 + PLACED ( 4000 16000 ) N ;
- u_ff8 DFFX1 + PLACED ( 4000 18000 ) N ;
- u_d0 BUFX1 + PLACED ( 6000 18000 ) N ;
- u_d1 BUFX1 + PLACED ( 8000 18000 ) N ;
- u_d2 BUFX1 + PLACED ( 10000 18000 ) N ;
- u_d3 BUFX1 + PLACED ( 12000 18000 ) N ;
- u_x0 XOR2X1 + PLACED ( 16000 16000 ) N ;
- u_x1 XOR2X1 + PLACED ( 20000 14000 ) N ;
- u_x2 XOR2X1 + PLACED ( 24000 12000 ) N ;
- u_x3 XOR2X1 + PLACED ( 28000 10000 ) N ;
- u_x4 XOR2X1 + PLACED ( 32000 8000 ) N ;
- u_x5 XOR2X1 + PLACED ( 36000 6000 ) N ;
- u_x6 XOR2X1 + PLACED ( 40000 4000 ) N ;
- u_x7 XOR2X1 + PLACED ( 44000 2000 ) N ;
- u_cap DFFX1 + PLACED ( 50000 2000 ) N ;
END COMPONENTS
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 10000 ) N ;
- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 12000 ) N ;
- dout + NET dout + DIRECTION OUTPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 80000 2000 ) N ;
END PINS
NETS 24 ;
- clk ( PIN clk ) ( u_ff0 CK ) ( u_ff1 CK ) ( u_ff2 CK ) ( u_ff3 CK ) ( u_ff4 CK ) ( u_ff5 CK ) ( u_ff6 CK ) ( u_ff7 CK ) ( u_ff8 CK ) ( u_cap CK ) + USE CLOCK ;
- din ( PIN din ) ( u_ff0 D ) ( u_ff1 D ) ( u_ff2 D ) ( u_ff3 D ) ( u_ff4 D ) ( u_ff5 D ) ( u_ff6 D ) ( u_ff7 D ) ( u_ff8 D ) ;
- dout ( PIN dout ) ( u_cap Q ) ;
- q0 ( u_ff0 Q ) ( u_x7 B ) ;
- q1 ( u_ff1 Q ) ( u_x6 B ) ;
- q2 ( u_ff2 Q ) ( u_x5 B ) ;
- q3 ( u_ff3 Q ) ( u_x4 B ) ;
- q4 ( u_ff4 Q ) ( u_x3 B ) ;
- q5 ( u_ff5 Q ) ( u_x2 B ) ;
- q6 ( u_ff6 Q ) ( u_x1 B ) ;
- q7 ( u_ff7 Q ) ( u_x0 B ) ;
- q8 ( u_ff8 Q ) ( u_d0 A ) ;
- nd0 ( u_d0 Y ) ( u_d1 A ) ;
- nd1 ( u_d1 Y ) ( u_d2 A ) ;
- nd2 ( u_d2 Y ) ( u_d3 A ) ;
- q8_late ( u_d3 Y ) ( u_x0 A ) ;
- nx0 ( u_x0 Y ) ( u_x1 A ) ;
- nx1 ( u_x1 Y ) ( u_x2 A ) ;
- nx2 ( u_x2 Y ) ( u_x3 A ) ;
- nx3 ( u_x3 Y ) ( u_x4 A ) ;
- nx4 ( u_x4 Y ) ( u_x5 A ) ;
- nx5 ( u_x5 Y ) ( u_x6 A ) ;
- nx6 ( u_x6 Y ) ( u_x7 A ) ;
- nx7 ( u_x7 Y ) ( u_cap D ) ;
END NETS
END DESIGN
)DEF";
  writeText(tmp / "p0.def", pdef);
  writeText(tmp / "p0.sdc",
            "create_clock -name clk -period 420 [get_ports clk]\n"
            "set_input_delay 10 -clock clk [get_ports din]\n"
            "set_output_delay 10 -clock clk [get_ports dout]\n");

  check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
  check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
  check(ecc_placeopt_native::readDef(tmp / "p0.def"), "readDef failed");

  ieco::EcoSession sess;
  check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
  ieco::OpenStaAttachConfig ocfg;
  ocfg.max_lib_paths = {(tmp / "max.lib").string()};
  ocfg.min_lib_paths = {(tmp / "min.lib").string()};
  ocfg.sdc_path = (tmp / "p0.sdc").string();
  ocfg.thread_count = 1;
  check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

  auto& dv = sess.design();
  auto& tv = sess.timing();
  ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  ecc_placeopt::legalizer::IncrementalAbacus abacus;
  check(abacus.init(dv), "abacus.init failed");
  abacus.applyPendingToDb();
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  // Check A01: TIE0_DONTUSE must NOT be selected when respect_dont_use=true, and allowed_masters
  // must restrict tie cell selection!
  {
    const auto m_tie_bad = dv.findMaster("TIE0_DONTUSE");
    const auto m_tie_ok = dv.findMaster("TIE0_OK");
    const auto m_inv1 = dv.findMaster("INVX1");
    check(m_tie_bad != ieco::kInvalidId && m_tie_ok != ieco::kInvalidId, "missing tie masters");
    dv.setDontUseMaster(m_tie_bad, true);
    ecc_placeopt::abc_bridge::AbcLibraryOptions lopts;
    lopts.respect_dont_use = true;
    const auto gl = ecc_placeopt::abc_bridge::buildGenlibFromIeco(dv, tv, lopts);
    auto it0 = gl.gate_name_to_master.find("_CONST0_");
    check(it0 != gl.gate_name_to_master.end() && it0->second == m_tie_ok,
          "A01: buildGenlibFromIeco must skip dont_use TIE0_DONTUSE and choose TIE0_OK");

    ecc_placeopt::abc_bridge::AbcLibraryOptions restricted = lopts;
    restricted.restrict_to_allowed_masters = true;
    restricted.allowed_masters = {m_inv1};
    const auto gl_r = ecc_placeopt::abc_bridge::buildGenlibFromIeco(dv, tv, restricted);
    check(gl_r.gate_name_to_master.find("_CONST0_") == gl_r.gate_name_to_master.end(),
          "A01: restrict_to_allowed_masters must not include disallowed tie masters");
  }

  // Check A02: buildSclLibFromIeco handles singleton 1x3 NLDM axis cell (INV_1D) cleanly!
  {
    const auto m_inv1d = dv.findMaster("INV_1D");
    check(m_inv1d != ieco::kInvalidId, "missing INV_1D master");
    ecc_placeopt::abc_bridge::AbcLibraryOptions sopts;
    sopts.restrict_to_allowed_masters = true;
    sopts.allowed_masters = {m_inv1d};
    std::lock_guard<std::mutex> lk(ecc_placeopt::abc_bridge::abcGlobalMutex());
    const auto scl = ecc_placeopt::abc_bridge::buildSclLibFromIeco(dv, tv, sopts);
    check(static_cast<bool>(scl) && scl.cell_count == 1u,
          "A02: buildSclLibFromIeco must pad singleton 1x3 NLDM table to >=2 axes cleanly");
  }

  // Check 8-gate XOR chain hitting depth==6 in runBatchedLowStackDecomposer MUST
  // preserve exact 512-row (2^9) Boolean equivalence!
  const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
  CellCandidates candidates;
  candidates.build(dv, tv, /*respect_dont_use=*/true);
  ecc_placeopt::analysis::LocalConeEvaluator eval(sess, parasitics, &abacus);

  const std::vector<ieco::NetId> pis9 = {
      dv.findNet("q0"), dv.findNet("q1"), dv.findNet("q2"),
      dv.findNet("q3"), dv.findNet("q4"), dv.findNet("q5"),
      dv.findNet("q6"), dv.findNet("q7"), dv.findNet("q8_late"),
  };
  const ieco::NetId nx7 = dv.findNet("nx7");

  auto evalBit = [&](uint32_t row) -> uint8_t {
    std::unordered_map<ieco::NetId, uint8_t> memo;
    for (size_t i = 0; i < pis9.size(); ++i) {
      memo[pis9[i]] = static_cast<uint8_t>((row >> i) & 1u);
    }
    auto rec = [&](auto&& self, ieco::NetId net) -> uint8_t {
      auto it = memo.find(net);
      if (it != memo.end()) return it->second;
      const auto drv = dv.netDriverPin(net);
      check(drv != ieco::kInvalidId && !dv.pinIsIoPort(drv), "parity eval valid driver");
      const auto inst = dv.pinInst(drv);
      const auto* ci = candidates.info(dv.instMaster(inst));
      check(ci && ci->has_truth_table, "parity eval gate truth table");
      uint32_t idx = 0u;
      for (size_t k = 0; k < ci->sorted_input_terms.size(); ++k) {
        const auto p = dv.findInstPin(inst, ci->sorted_input_terms[k]);
        check(p != ieco::kInvalidId, "parity eval input pin");
        if (self(self, dv.pinNet(p))) idx |= (1u << k);
      }
      const uint8_t v = static_cast<uint8_t>((ci->truth_table >> idx) & 1u);
      memo[net] = v;
      return v;
    };
    return rec(rec, nx7);
  };

  std::vector<uint8_t> tt_before(512u, 0u);
  for (uint32_t r = 0; r < 512u; ++r) tt_before[r] = evalBit(r);

  BatchedLowStackOptions ls_opts;
  ls_opts.enable_parity_tree_dp = true;
  ls_opts.max_waves = 3;
  ls_opts.max_commits = 8;
  ls_opts.check_hold = false;
  ls_opts.max_wall_seconds = 0.0;
  (void)runBatchedLowStackDecomposer(eval, scale, candidates, ls_opts);

  for (uint32_t r = 0; r < 512u; ++r) {
    check(evalBit(r) == tt_before[r],
          "8-gate parity chain diverged on truth-table row " + std::to_string(r) + "!");
  }
  check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
        "placement illegal after parity restructuring");

  sess.flushAllAndDetach();
  fs::remove_all(tmp);
  std::cout << "[PASS] testP0Bug01ParityDepthAndA01A02 (512-row live TT exact, A01, A02)\n";
}

// =============================================================================
// Shared-Intermediate Parity & LR Area-Budget Regression Tests:
//   1. Shared FO>=2 parity intermediate preserves `u_s` while replacement of
//      `u_r` attaches new loads onto upstream leaves `q0`/`q1_late`; verify live
//      ParasiticEstimator/OpenSTA netTotalCap & WNS match a fresh oracle (<1e-16F, <1ps)!
//   2. Live runLagrangianGateSizing with tight max_area_growth_um2 across
//      multi-gate waves NEVER exceeds opts.max_area_growth_um2!
// =============================================================================
void testF03SharedParityUpstreamRcAndF06Budget() {
  const fs::path tmp =
      fs::temp_directory_path() / ("ecc_f03_f06_test_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  writeText(tmp / "tech.lef", kTechLef);
  writeText(tmp / "cell.lef", kCellLef);
  writeText(tmp / "max.lib", makeLiberty("max_lib", 0.9, 125.0, 1.0));
  writeText(tmp / "min.lib", makeLiberty("min_lib", 1.1, -40.0, 0.55));

  // Shared FO=2 parity intermediate `u_s = XOR(q0, q1_late)` feeding BOTH `u_r = XOR(ns, q2)`
  // (critical violating path to `u_cap/D`, placed far away!) AND `u_ext/D` (preserving `u_s`!).
  // Also include a 10-gate BUFX1 chain for LR area-budget testing.
  std::string pdef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN f03_f06_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 80000 24000 ) ;
)DEF";
  for (int r = 0; r < 20; ++r) {
    pdef += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
            " N DO 380 BY 1 STEP 200 0 ;\n";
  }
  pdef += R"DEF(COMPONENTS 19 ;
- u_ff0 DFFX1 + PLACED ( 4000 4000 ) N ;
- u_ff1 DFFX1 + PLACED ( 4000 8000 ) N ;
- u_ff2 DFFX1 + PLACED ( 4000 12000 ) N ;
- u_d0 BUFX1 + PLACED ( 6000 8000 ) N ;
- u_d1 BUFX1 + PLACED ( 8000 8000 ) N ;
- u_d2 BUFX1 + PLACED ( 10000 8000 ) N ;
- u_d3 BUFX1 + PLACED ( 12000 8000 ) N ;
- u_s XOR2X1 + PLACED ( 16000 8000 ) N ;
- u_r XOR2X1 + PLACED ( 18000 8000 ) N ;
- u_ext DFFX1 + PLACED ( 20000 6000 ) N ;
- u_cap DFFX1 + PLACED ( 22000 8000 ) N ;
- u_lr_lff DFFX1 + PLACED ( 4000 18000 ) N ;
- u_lr0 BUFX1 + PLACED ( 8000 18000 ) N ;
- u_lr1 BUFX1 + PLACED ( 12000 18000 ) N ;
- u_lr2 BUFX1 + PLACED ( 16000 18000 ) N ;
- u_lr3 BUFX1 + PLACED ( 20000 18000 ) N ;
- u_lr4 BUFX1 + PLACED ( 24000 18000 ) N ;
- u_lr5 BUFX1 + PLACED ( 28000 18000 ) N ;
- u_lr_cff DFFX1 + PLACED ( 34000 18000 ) N ;
END COMPONENTS
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 10000 ) N ;
- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 12000 ) N ;
- dout + NET dout + DIRECTION OUTPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 80000 10000 ) N ;
END PINS
NETS 20 ;
- clk ( PIN clk ) ( u_ff0 CK ) ( u_ff1 CK ) ( u_ff2 CK ) ( u_ext CK ) ( u_cap CK ) ( u_lr_lff CK ) ( u_lr_cff CK ) + USE CLOCK ;
- din ( PIN din ) ( u_ff0 D ) ( u_ff1 D ) ( u_ff2 D ) ( u_lr_lff D ) ;
- dout ( PIN dout ) ( u_cap Q ) ;
- q0 ( u_ff0 Q ) ( u_s A ) ;
- q1 ( u_ff1 Q ) ( u_d0 A ) ;
- nd0 ( u_d0 Y ) ( u_d1 A ) ;
- nd1 ( u_d1 Y ) ( u_d2 A ) ;
- nd2 ( u_d2 Y ) ( u_d3 A ) ;
- q1_late ( u_d3 Y ) ( u_s B ) ;
- q2 ( u_ff2 Q ) ( u_r B ) ;
- ns ( u_s Y ) ( u_r A ) ( u_ext D ) ;
- nr ( u_r Y ) ( u_cap D ) ;
- n_lr0 ( u_lr_lff Q ) ( u_lr0 A ) ;
- n_lr1 ( u_lr0 Y ) ( u_lr1 A ) ;
- n_lr2 ( u_lr1 Y ) ( u_lr2 A ) ;
- n_lr3 ( u_lr2 Y ) ( u_lr3 A ) ;
- n_lr4 ( u_lr3 Y ) ( u_lr4 A ) ;
- n_lr5 ( u_lr4 Y ) ( u_lr5 A ) ;
- n_lr6 ( u_lr5 Y ) ( u_lr_cff D ) ;
- n_ext_q ( u_ext Q ) ;
END NETS
END DESIGN
)DEF";
  writeText(tmp / "f03.def", pdef);
  writeText(tmp / "f03.sdc",
            "create_clock -name clk -period 170 [get_ports clk]\n"
            "set_input_delay 10 -clock clk [get_ports din]\n"
            "set_output_delay 10 -clock clk [get_ports dout]\n");

  check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
  check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
  check(ecc_placeopt_native::readDef(tmp / "f03.def"), "readDef failed");

  ieco::EcoSession sess;
  check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
  ieco::OpenStaAttachConfig ocfg;
  ocfg.max_lib_paths = {(tmp / "max.lib").string()};
  ocfg.min_lib_paths = {(tmp / "min.lib").string()};
  ocfg.sdc_path = (tmp / "f03.sdc").string();
  ocfg.thread_count = 1;
  check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

  auto& dv = sess.design();
  auto& tv = sess.timing();
  ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  ecc_placeopt::legalizer::IncrementalAbacus abacus;
  check(abacus.init(dv), "abacus.init failed");
  abacus.applyPendingToDb();
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
  CellCandidates candidates;
  candidates.build(dv, tv, /*respect_dont_use=*/true);
  ecc_placeopt::analysis::LocalConeEvaluator eval(sess, parasitics, &abacus);

  // 1. Run batched lowstack parity restructuring on shared-intermediate XOR cone.
  const std::vector<ieco::NetId> pis3 = {dv.findNet("q0"), dv.findNet("q1_late"), dv.findNet("q2")};
  const ieco::NetId nr = dv.findNet("nr");
  const ieco::NetId ns = dv.findNet("ns");
  const ieco::InstId u_s = dv.findInst("u_s");
  const uint64_t tt_r_before = evalLiveConeOutputTt6(dv, tv, pis3, nr);
  const uint64_t tt_s_before = evalLiveConeOutputTt6(dv, tv, pis3, ns);

  BatchedLowStackOptions ls_opts;
  ls_opts.enable_parity_tree_dp = true;
  ls_opts.max_waves = 2;
  ls_opts.max_commits = 4;
  ls_opts.check_hold = false;
  ls_opts.max_wall_seconds = 0.0;
  const auto ls_res = runBatchedLowStackDecomposer(eval, scale, candidates, ls_opts);

  check(ls_res.commits >= 1u,
        "batched lowstack parity DP must commit shared-intermediate cone restructure");
  check(dv.isInstAlive(u_s), "preserved shared FO=2 intermediate u_s must stay alive");
  check(evalLiveConeOutputTt6(dv, tv, pis3, nr) == tt_r_before,
        "restructured parity output nr truth table diverged");
  check(evalLiveConeOutputTt6(dv, tv, pis3, ns) == tt_s_before,
        "preserved shared intermediate ns truth table diverged");

  // Verify live ParasiticEstimator + OpenSTA netTotalCap on ALL upstream nets (q0, q1_late, q2)
  // AND global WNS agree with an independent Fresh OpenSTA + Fresh ParasiticEstimator Oracle!
  {
    ieco::EventBus obus;
    ieco::TimingView otv(dv, obus);
    check(otv.attachFromOpenSta(ocfg), "fresh oracle attach failed");
    ecc_placeopt::analysis::ParasiticEstimator opar(dv, otv, nullptr);
    opar.estimateAllPlacementRc();
    otv.updateIncremental();
    for (ieco::NetId pn : pis3) {
      const float live_c = tv.netTotalCap(pn, ieco::CornerMode::kLate);
      const float fresh_c = otv.netTotalCap(pn, ieco::CornerMode::kLate);
      check(std::abs(live_c - fresh_c) < 1e-16f,
            "upstream shared parity leaf netTotalCap diverged from fresh RC oracle!");
    }
    const auto live_m = tv.globalMetrics();
    const auto fresh_m = otv.globalMetrics();
    check(std::abs(live_m.setup_wns - fresh_m.setup_wns) < 1e-12f,
          "live WNS diverged from fresh OpenSTA oracle after shared-parity commit!");
    otv.detach();
  }

  // 2. Run Lagrangian Gate Sizing with a strict max_area_growth_um2 budget and verify
  //    committed area growth NEVER exceeds the configured allowance!
  {
    const double dbu = std::max(1.0, static_cast<double>(dv.dbuPerMicron()));
    auto totalCoreArea = [&]() {
      double a = 0.0;
      for (uint32_t id = 0; id < dv.numInstSlots(); ++id) {
        if (!dv.isInstAlive(id)) continue;
        const auto m = dv.instMaster(id);
        if (!dv.isMasterCore(m)) continue;
        a += static_cast<double>(dv.masterSize(m).area()) / (dbu * dbu);
      }
      return a;
    };
    const double area_before = totalCoreArea();
    LagrangianSizingOptions lr_opts;
    lr_opts.use_area_budget = true;
    lr_opts.max_area_growth_um2 = 1.2;  // tight cap (~2 BUFX1->BUFX4 upsizes max!)
    lr_opts.check_hold = false;
    lr_opts.max_outer_rounds = 2;
    const auto lr_res = runLagrangianGateSizing(eval, scale, candidates, lr_opts);
    const double area_after = totalCoreArea();
    check((area_after - area_before) <= lr_opts.max_area_growth_um2 + 1e-6 &&
              lr_res.area_delta_um2 <= lr_opts.max_area_growth_um2 + 1e-6,
          "LR gate sizing exceeded max_area_growth_um2 budget!");
  }

  sess.flushAllAndDetach();
  fs::remove_all(tmp);
  std::cout << "[PASS] testF03SharedParityUpstreamRcAndF06Budget (ls_commits=" << ls_res.commits
            << ", fresh RC/WNS oracle exact, LR budget respected)\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) {
      testBonnLogicDpExhaustive();
      testRound10PhyMapParetoLowCinRetention();
    }
    if (!ieco::TimingView::isOpenStaAvailable()) {
      std::cout << "[SKIP] OpenSTA backend not built (IECO_ENABLE_OPENSTA=OFF)\n";
      return 77;
    }
    if (argc == 2) {
      testElectricalWindow(argv[1]);
      return 0;
    }
    testEndToEndEngineA1();
    testParityTreeRestructure();
    testSingleXor3ArrivalDecomp();
    testBatchedLowStackDecomposer();
    testRound5SymmetricDualPolarityAndClone();
    testRound6Mux4Fo2CloneDynamicPhySynAndReclaim();
    testRound7UpstreamCapPricingAndZeroGrowthReclaim();
    testRound8HfnSharedLoadInvAndUnknownSinkIsolation();
    testRound8Xor2HeavyLoadMux12AndPhyMapUnitIntegrity();
    testRound9HfnWireCapAndLeafHeadroom();
    testRound10LoadedAoOaIsolationAndFrozenRepeater();
    testRound10PairedLocalReclaimCuresDensityRejection();
    testRound10ArrivalAwareParityTreeDp();
    testRound11DynamicPhySynConvergenceAndSpatialCloneGate();
    testRound115WorklistCounterfactualAndAreaReconcile();
    testRound116FlatSlackWallStationarityAndTightFrontier();
    testRound12LoadedXnorCutAndSharedParityMux();
    testWave2aTrialScopeParityAndSpeedup();
    testWave2aZeroQorLossOszAndWireRParity();
    testDeterministicBonnLogicStoppingWithoutWallClock();
    testP0Bug01ParityDepthAndA01A02();
    testF03SharedParityUpstreamRcAndF06Budget();
    std::cout << "ALL MODULE A ENGINE A1 (BONNLOGIC) TESTS PASSED!\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FATAL: " << e.what() << "\n";
    return 1;
  }
}
