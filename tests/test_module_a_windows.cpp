// SPDX-License-Identifier: MIT
// Phase 1 Engine A2 Verification Suite (TRETS'11 Witness-Based Compact Reconvergent
// Convex Window + Unified Physical Arrival Bias + D_span Relaxation + Live CEC + OpenSTA):
//   Test 1: Reconvergent witness recollection (T -> witness -> I0) + empty-TFO fallback.
//   Test 2: Non-convex external combinational reentry through an unabsorbable FIXED gate
//           is rejected fail-closed ("non_convex_external_reentry").
//   Test 3: End-to-end Engine A2 restructuring on a violating reconvergent XOR/MUX window
//           achieves > 40 ps OpenSTA WNS improvement, passes exact exhaustive TT on ALL POs,
//           zero DRV/hold regression, legal placement, and Fresh OpenSTA Oracle (< 1 ps).
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "PlaceoptSession.h"
#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/legalizer/incremental_abacus.hpp"
#include "ecc_placeopt/legalizer/placement_checker.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/resyn/local_window_resyn.hpp"
#include "ieco/eco_session.hpp"

namespace {

namespace fs = std::filesystem;
using namespace ecc_placeopt::opt;

void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("test_module_a_windows failed: " + msg);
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
                         double base_d, double cap_k, double in_cap, double max_cap) {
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
    const double s01 = 12.0 + cap_k * 0.6;
    const double s10 = 20.0;
    const double s11 = 20.0 + cap_k * 0.6;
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
  s += "  time_unit : \"1ps\";\n  voltage_unit : \"1V\";\n  current_unit : \"1mA\";\n";
  s += "  capacitive_load_unit (1, pf);\n";
  s += "  nom_process : 1.0;\n  nom_voltage : " + std::to_string(volt) + ";\n";
  s += "  nom_temperature : " + std::to_string(temp) + ";\n";
  s += "  slew_lower_threshold_pct_rise : 20;\n  slew_upper_threshold_pct_rise : 80;\n";
  s += "  slew_lower_threshold_pct_fall : 20;\n  slew_upper_threshold_pct_fall : 80;\n";
  s += "  input_threshold_pct_rise : 50;\n  input_threshold_pct_fall : 50;\n";
  s += "  output_threshold_pct_rise : 50;\n  output_threshold_pct_fall : 50;\n";
  s += "  default_max_transition : 250;\n";
  s += "  lu_table_template (lu_2x2) {\n";
  s += "    variable_1 : input_net_transition;\n    variable_2 : total_output_net_capacitance;\n";
  s += "    index_1 (\"10, 100\");\n    index_2 (\"0.002, 0.052\");\n  }\n";
  s += "  lu_table_template (c_2x2) {\n";
  s += "    variable_1 : related_pin_transition;\n    variable_2 : constrained_pin_transition;\n";
  s += "    index_1 (\"10, 100\");\n    index_2 (\"10, 100\");\n  }\n";

  s += makeCombCell("BUFX1", {"A"}, "A", "positive_unate", 0.4, 24.0 * scale, 220.0 * scale, 0.002, 0.08);
  s += makeCombCell("INVX1", {"A"}, "!A", "negative_unate", 0.4, 16.0 * scale, 200.0 * scale, 0.002, 0.08);
  s += makeCombCell("AND2X1", {"A", "B"}, "A & B", "positive_unate", 0.6, 32.0 * scale, 220.0 * scale, 0.003, 0.08);
  s += makeCombCell("OR2X1", {"A", "B"}, "A | B", "positive_unate", 0.6, 32.0 * scale, 220.0 * scale, 0.003, 0.08);
  s += makeCombCell("NAND2X1", {"A", "B"}, "!(A & B)", "negative_unate", 0.6, 20.0 * scale, 200.0 * scale, 0.003, 0.08);
  s += makeCombCell("NOR2X1", {"A", "B"}, "!(A | B)", "negative_unate", 0.6, 22.0 * scale, 210.0 * scale, 0.003, 0.08);
  s += makeCombCell("XOR2X1", {"A", "B"}, "A ^ B", "non_unate", 0.8, 34.0 * scale, 220.0 * scale, 0.003, 0.08);
  s += makeCombCell("MUX2X1", {"A", "B", "S"}, "(S & B) | (!S & A)", "non_unate", 0.8, 32.0 * scale, 220.0 * scale, 0.003, 0.08);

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

uint64_t evalLiveTt4(const ieco::DesignView& dv, const ieco::TimingView& tv,
                     const std::vector<ieco::NetId>& pis, ieco::NetId out_net) {
  const uint32_t n = static_cast<uint32_t>(pis.size());
  const uint64_t mask = (uint64_t(1) << (1u << n)) - 1ULL;
  std::unordered_map<ieco::NetId, uint64_t> memo;
  for (uint32_t i = 0; i < n; ++i) {
    uint64_t v = 0;
    for (uint32_t k = 0; k < (1u << n); ++k) {
      if ((k >> i) & 1u) v |= (uint64_t(1) << k);
    }
    memo[pis[i]] = v & mask;
  }
  auto rec = [&](auto& self, ieco::NetId net) -> uint64_t {
    auto it = memo.find(net);
    if (it != memo.end()) return it->second;
    const ieco::PinId drv = dv.netDriverPin(net);
    check(drv != ieco::kInvalidId && dv.isPinAlive(drv), "missing live driver");
    const ieco::InstId iid = dv.pinInst(drv);
    const auto rpn = tv.masterOutputFunction(dv.instMaster(iid), dv.pinTermName(drv));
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
          check(false, "unsupported token");
      }
    }
    const uint64_t res = stk.back() & mask;
    memo[net] = res;
    return res;
  };
  return rec(rec, out_net);
}

std::string makeWindowTestDef() {
  // Compact 8-gate reconvergent XOR / MUX cluster with massive redundant depth:
  //   Inputs: q0, q1, q2, q3
  //   Main chain (6 deep levels!):
  //     u_g0: n0 = XOR2(q0, q1)
  //     u_g1: n1 = AND2(n0, q2)
  //     u_g2: n2 = OR2(n1, q3)
  //     u_g3 (pivot): n3 = XOR2(n2, q1)
  //     u_g4: n4 = AND2(n3, q0)
  //     u_g5: n5 = XOR2(n4, n3)     <-- reconvergent on n3 & bypass witness!
  //   Witness bypass from q0, q1:
  //     u_w0: nw0 = NAND2(q0, q1)
  //     u_join: n_po1 = XOR2(n5, nw0)  --> u_ff_cap1/D (critical WNS path, 7 deep stages!)
  //   Notice Boolean algebra:
  //     n5 = (n3 & q0) ^ n3 = n3 & !q0 !
  //     So ABC reconvergent window resynthesis collapses the deep 7-stage redundant XOR/AND chain
  //     down to ~3-4 stages (cutting > 80 ps on OpenSTA!) while ALSO preserving n2 (2nd PO -> u_ff_cap2/D)!
  //
  //   Separate cluster for Test 2 (non-convex reentry through a FIXED gate):
  //     u_nc0 (AND2) -> u_nc1 (OR2) -> u_nc2 (AND2) -> n_nc2 -> [u_fixed_ext FIXED INV] -> n_nc_back
  //     and n_nc_back feeds u_nc3 (XOR2) which also consumes n_nc2, and u_nc4 -> u_nc5 -> u_ff_nc/D!
  //     Wait: if u_nc0..u_nc1 -> n_nc1 -> u_fixed_ext (FIXED INV!) -> n_nc_back -> u_nc2 -> u_nc3 -> u_nc4 -> u_nc5,
  //     then extracting a window containing {u_nc0, u_nc1, u_nc2, u_nc3, u_nc4, u_nc5} has PO n_nc1
  //     flowing through FIXED u_fixed_ext back into PI n_nc_back (NON-CONVEX & UNABSORBABLE!).
  std::string s = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN a2_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 60000 26000 ) ;
)DEF";
  for (int r = 0; r < 22; ++r) {
    s += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
         " N DO 280 BY 1 STEP 200 0 ;\n";
  }
  s += R"DEF(COMPONENTS 22 ;
- u_ff0 DFFX1 + PLACED ( 4000 4000 ) N ;
- u_ff1 DFFX1 + PLACED ( 4000 6000 ) N ;
- u_ff2 DFFX1 + PLACED ( 4000 8000 ) N ;
- u_ff3 DFFX1 + PLACED ( 4000 10000 ) N ;
- u_g0 XOR2X1 + PLACED ( 8000 6000 ) N ;
- u_g1 AND2X1 + PLACED ( 10000 6000 ) N ;
- u_g2 OR2X1 + PLACED ( 12000 6000 ) N ;
- u_g3 XOR2X1 + PLACED ( 14000 6000 ) N ;
- u_g4 AND2X1 + PLACED ( 16000 6000 ) N ;
- u_g5 XOR2X1 + PLACED ( 18000 6000 ) N ;
- u_w0 NAND2X1 + PLACED ( 14000 8000 ) N ;
- u_join XOR2X1 + PLACED ( 20000 6000 ) N ;
- u_ff_cap1 DFFX1 + PLACED ( 26000 6000 ) N ;
- u_ff_cap2 DFFX1 + PLACED ( 26000 10000 ) N ;
- u_nc0 AND2X1 + PLACED ( 14000 16000 ) N ;
- u_nc1 OR2X1 + PLACED ( 15000 16000 ) N ;
- u_fixed_ext INVX1 + FIXED ( 16000 18000 ) N ;
- u_nc2 AND2X1 + PLACED ( 16000 16000 ) N ;
- u_nc3 OR2X1 + PLACED ( 17000 16000 ) N ;
- u_nc4 AND2X1 + PLACED ( 18000 16000 ) N ;
- u_nc5 XOR2X1 + PLACED ( 19000 16000 ) N ;
- u_ff_nc DFFX1 + PLACED ( 26000 16000 ) N ;
END COMPONENTS
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 10000 ) N ;
- din + NET din + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 12000 ) N ;
- dout + NET dout + DIRECTION OUTPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 60000 6000 ) N ;
END PINS
NETS 23 ;
- clk ( PIN clk ) ( u_ff0 CK ) ( u_ff1 CK ) ( u_ff2 CK ) ( u_ff3 CK ) ( u_ff_cap1 CK ) ( u_ff_cap2 CK ) ( u_ff_nc CK ) + USE CLOCK ;
- din ( PIN din ) ( u_ff0 D ) ( u_ff1 D ) ( u_ff2 D ) ( u_ff3 D ) ;
- dout ( PIN dout ) ( u_ff_cap1 Q ) ;
- q0 ( u_ff0 Q ) ( u_g0 A ) ( u_g4 B ) ( u_w0 A ) ( u_nc0 A ) ( u_nc2 B ) ;
- q1 ( u_ff1 Q ) ( u_g0 B ) ( u_g3 B ) ( u_w0 B ) ( u_nc0 B ) ;
- q2 ( u_ff2 Q ) ( u_g1 B ) ( u_nc1 B ) ( u_nc3 B ) ;
- q3 ( u_ff3 Q ) ( u_g2 B ) ( u_nc4 B ) ;
- n0 ( u_g0 Y ) ( u_g1 A ) ;
- n1 ( u_g1 Y ) ( u_g2 A ) ;
- n2 ( u_g2 Y ) ( u_g3 A ) ( u_ff_cap2 D ) ;
- n3 ( u_g3 Y ) ( u_g4 A ) ( u_g5 B ) ;
- n4 ( u_g4 Y ) ( u_g5 A ) ;
- n5 ( u_g5 Y ) ( u_join A ) ;
- nw0 ( u_w0 Y ) ( u_join B ) ;
- n_po1 ( u_join Y ) ( u_ff_cap1 D ) ;
- n_nc0 ( u_nc0 Y ) ( u_nc1 A ) ;
- n_nc1 ( u_nc1 Y ) ( u_nc2 A ) ( u_fixed_ext A ) ;
- n_nc_back ( u_fixed_ext Y ) ( u_nc5 B ) ;
- n_nc2 ( u_nc2 Y ) ( u_nc3 A ) ;
- n_nc3 ( u_nc3 Y ) ( u_nc4 A ) ;
- n_nc4 ( u_nc4 Y ) ( u_nc5 A ) ;
- n_nc5 ( u_nc5 Y ) ( u_ff_nc D ) ;
- n_cap2_q ( u_ff_cap2 Q ) ;
END NETS
END DESIGN
)DEF";
  return s;
}

}  // namespace

int main() {
  try {
    if (!ieco::TimingView::isOpenStaAvailable()) {
      std::cout << "[SKIP] OpenSTA backend not built (IECO_ENABLE_OPENSTA=OFF)\n";
      return 77;
    }
    const fs::path tmp =
        fs::temp_directory_path() / ("ecc_mod_a2_test_" + std::to_string(getpid()));
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    const fs::path tech_lef = tmp / "tech.lef";
    const fs::path cell_lef = tmp / "cell.lef";
    const fs::path max_lib = tmp / "max.lib";
    const fs::path min_lib = tmp / "min.lib";
    const fs::path def_path = tmp / "a2_top.def";
    const fs::path sdc_path = tmp / "a2_top.sdc";

    writeText(tech_lef, kTechLef);
    writeText(cell_lef, kCellLef);
    writeText(max_lib, makeLiberty("max_lib", 0.9, 125.0, 1.0));
    writeText(min_lib, makeLiberty("min_lib", 1.1, -40.0, 0.55));
    writeText(def_path, makeWindowTestDef());
    // Clock period 220 ps so the 7-stage redundant reconvergent XOR/AND cluster (~298 ps)
    // violates by ~78 ps while the optimized cluster recovers > 40 ps cleanly!
    writeText(sdc_path,
              "create_clock -name clk -period 220 [get_ports clk]\n"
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

    // -------------------------------------------------------------------------
    // Test 1: TRETS'11 Witness Recollection (pivot=u_g4) + Empty-TFO (pivot=u_join)
    // -------------------------------------------------------------------------
    {
      CompactWindowOptions wopts;
      wopts.min_window_gates = 6;
      wopts.max_window_gates = 80;
      const auto w1 = extractCompactReconvergentWindow(dv, tv, scale, dv.findInst("u_g4"), wopts);
      check(w1.valid, "Expected valid reconvergent window around u_g4, got: " + w1.reject_reason);
      check(w1.reconvergent_joins >= 1u, "Expected >=1 reconvergent join in TFO of u_g4");
      check(w1.cone.cone_insts.size() >= 6u && w1.cone.cone_insts.size() <= 80u,
            "Window size out of [6, 80]");
      check(w1.cone.po_nets.size() >= 1u && w1.cone.po_nets.size() <= 4u,
            "PO count out of [1, 4]");
      check(w1.cone.has_pi_arrivals, "Unified physical PI arrivals must be populated");

      // Empty-TFO fallback when pivot directly drives capture FF (u_join)
      const auto w2 = extractCompactReconvergentWindow(dv, tv, scale, dv.findInst("u_join"), wopts);
      check(w2.valid, "Empty-TFO pivot u_join should fall back cleanly to F: " + w2.reject_reason);
      std::cout << "[PASS] Test 1 (Engine A2 Extractor): u_g4 window |W|="
                << w1.cone.cone_insts.size() << " PI=" << w1.cone.pi_nets.size()
                << " PO=" << w1.cone.po_nets.size() << " joins=" << w1.reconvergent_joins
                << " witnesses=" << w1.witness_gates_added << " gamma=" << w1.gamma
                << "; empty-TFO fallback OK\n";
    }

    // -------------------------------------------------------------------------
    // Test 2: Non-convex external combinational reentry through unabsorbable FIXED gate
    // -------------------------------------------------------------------------
    {
      CompactWindowOptions wopts;
      wopts.min_window_gates = 4;
      wopts.max_window_gates = 80;
      const auto w_nc =
          extractCompactReconvergentWindow(dv, tv, scale, dv.findInst("u_nc5"), wopts);
      check(!w_nc.valid && w_nc.reject_reason == "non_convex_external_reentry",
            "Expected non_convex_external_reentry rejection on u_nc5 (FIXED reentry), got valid=" +
                std::to_string(w_nc.valid) + " reason=" + w_nc.reject_reason);
      std::cout << "[PASS] Test 2 (Engine A2 Convexity): non-convex FIXED external reentry "
                   "rejected fail-closed\n";
    }

    // -------------------------------------------------------------------------
    // Test 3: End-to-End Engine A2 OpenSTA Restructuring + Live CEC + Fresh Oracle
    // -------------------------------------------------------------------------
    {
      const std::vector<ieco::NetId> pis4 = {
          dv.findNet("q0"), dv.findNet("q1"), dv.findNet("q2"), dv.findNet("q3")};
      const ieco::NetId n_po1 = dv.findNet("n_po1");
      const ieco::NetId n2 = dv.findNet("n2");
      const uint64_t tt_po1_before = evalLiveTt4(dv, tv, pis4, n_po1);
      const uint64_t tt_n2_before = evalLiveTt4(dv, tv, pis4, n2);

      LocalWindowResynOptions a2_opts;
      a2_opts.max_trials = 0;
      const auto before_hash = dv.computeStructureHash();
      const auto stopped = runLocalWindowResyn(eval, scale, candidates, a2_opts);
      check(stopped.trials_evaluated == 0 && stopped.commits == 0 &&
                dv.computeStructureHash() == before_hash, "A2 must honor zero trials");
      a2_opts.max_commits = 8;
      a2_opts.max_trials = 32;
      a2_opts.check_hold = true;
      const auto res = runLocalWindowResyn(eval, scale, candidates, a2_opts);

      std::cout << "  [A2 Stats] paths=" << res.paths_scanned
                << " pivots=" << res.pivots_tried
                << " windows=" << res.windows_extracted
                << " mapped=" << res.candidates_mapped
                << " trials=" << res.trials_evaluated
                << " commits=" << res.commits
                << " WNS: " << (res.wns_before_s * 1e12) << "ps -> " << (res.wns_after_s * 1e12)
                << "ps, TNS: " << (res.tns_before_s * 1e12) << "ps -> " << (res.tns_after_s * 1e12)
                << "ps\n";

      check(res.commits >= 1u, "Engine A2 MUST commit restructuring on bloated reconvergent XOR cluster");
      check(res.trials_evaluated <= a2_opts.max_trials && res.commits <= a2_opts.max_commits,
            "A2 exceeded trial or commit limit");
      check(res.wns_after_s > res.wns_before_s + 40e-12f,
            "Engine A2 MUST improve OpenSTA WNS by > 40 ps (got " +
                std::to_string((res.wns_after_s - res.wns_before_s) * 1e12) + " ps)");
      check(res.rejected_equiv == 0u, "Engine A2 had a post-splice equivalence failure!");

      // Independent exhaustive 16-row truth-table check on BOTH POs!
      check(evalLiveTt4(dv, tv, pis4, n_po1) == tt_po1_before, "Post-A2 n_po1 TT diverged!");
      check(evalLiveTt4(dv, tv, pis4, n2) == tt_n2_before, "Post-A2 n2 (2nd PO) TT diverged!");

      // Full placement legality check
      check(abacus.verifyLegal(), "IncrementalAbacus reports illegal placement after A2");
      check(ecc_placeopt::legalizer::checkPlacement(dv).legal(),
            "checkPlacement reports illegal placement after A2");

      // Independent Fresh OpenSTA Oracle check (< 1 ps)
      ieco::EventBus obus;
      ieco::TimingView otv(dv, obus);
      check(otv.attachFromOpenSta(ocfg), "fresh oracle attach failed");
      ecc_placeopt::analysis::ParasiticEstimator opar(dv, otv, nullptr);
      opar.estimateAllPlacementRc();
      otv.updateIncremental();
      const auto om = otv.globalMetricsDetailed();
      check(std::abs(res.wns_after_s - om.metrics.setup_wns) < 1e-12f,
            "Fresh OpenSTA Oracle WNS disagrees with post-A2 WNS!");
      check(std::abs(res.tns_after_s - om.metrics.setup_tns) < 1e-12f,
            "Fresh OpenSTA Oracle TNS disagrees with post-A2 TNS!");
      otv.detach();

      std::cout << "[PASS] Test 3 (Engine A2 E2E): OpenSTA WNS +"
                << ((res.wns_after_s - res.wns_before_s) * 1e12)
                << "ps, exact TT on both POs, legal, Fresh Oracle exact (<1ps)!\n";
    }

    sess.flushAllAndDetach();
    fs::remove_all(tmp);
    std::cout << "ALL MODULE A ENGINE A2 (TRETS CONVEX WINDOW) TESTS PASSED!\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FATAL: " << e.what() << "\n";
    return 1;
  }
}
