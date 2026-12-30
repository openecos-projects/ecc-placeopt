// SPDX-License-Identifier: MIT
// Deterministic Clock-Gating Hold, Bidirectional INOUT/Tri-State Protection & Buffer Commit Tests:
//   Test 1 (Inferred Clock-Gating Hold vs OpenSTA, < 1 ps parity):
//     Builds a live Liberty + LEF + DEF + SDC design with an inferred combinational
//     AND2 clock-gating cell (`clk` -> `u_clk_buf` -> `u_cg/A`, `ff_en/Q` -> `u_en_buf` -> `u_cg/B`,
//     `u_cg/Y` -> `ff_sink/CK`). Queries OpenSTA (`ieco::EcoSession::timing()`) for the
//     authoritative early/hold arrival, required time, and slack on `u_cg/B`, constructs
//     the matching `check_type == 8` (`kTimingCheckClassClockGatingHold`) HoldTimingData
//     via `read_hold_timing_schema` + `EarlyPropagation::forward`, and verifies < 1.0 ps
//     hold slack parity against OpenSTA on both rise and fall transitions.
//   Test 2 (Bidirectional INOUT & Tri-State Net Protection):
//     2a) Verifies `MacroPlaceDB::bidirectional_port_net_ids()` (STA start∩end terminal NI
//         and explicit INOUT/TRISTATE `pin_direct`), `exclude_bidirectional_port_nets` in
//         `gr_sizing`, Route-A `build_candidate_set`, and Route-B `build_segment_count_topology`
//         exclude bidirectional port nets while retaining normal signal nets.
//     2b) Runs live OpenSTA + `runSpatialHfnSynthesis` + `runRepairDesign` on a design
//         containing a top-level `INOUT` port bus driven by a tri-state buffer (`TBUFX1`),
//         an internal tri-state bus driven by `TBUFX1`, and a normal high-fanout data net.
//         Verifies 0 buffers inserted on both bidirectional/tri-state nets (preserving
//         high-Z semantics) while the normal heavy-fanout data net is actively buffered.
//   Test 3 (Strict Fail-Closed Buffer Commit Completeness):
//     Verifies `normalize_buffer_commit_summary`, `is_complete_buffer_commit`, and
//     `is_complete_buffer_summary` reject incomplete, partially failed, rejected, empty,
//     and malformed summaries fail-closed while preserving pure-removal count semantics.

#include <ecc_placeopt/analysis/parasitic_estimator.hpp>
#include <ecc_placeopt/analysis/tech_design_scale.hpp>
#include <ecc_placeopt/flows/discrete/buffer_commit.h>
#include <ecc_placeopt/flows/gr_sizing.h>
#include <ecc_placeopt/legalizer/incremental_abacus.hpp>
#include <ecc_placeopt/liberty_dont_use.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/buffer_insertion/candidate_set.h>
#include <ecc_placeopt/ops/buffer_insertion/segment_count_topology.h>
#include <ecc_placeopt/ops/discrete_gradient_topk/action_tables.h>
#include <ecc_placeopt/ops/gate_projection/gate_projection.h>
#include <ecc_placeopt/ops/placeio_ecc/timing_schema.h>
#include <ecc_placeopt/ops/timing_propagation/early_propagation.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <ecc_placeopt/opt/buffering/spatial_hfn.hpp>
#include <ecc_placeopt/opt/repair/repair_design.hpp>

#include "PlaceDBTiming.h"
#include "PlaceoptSession.h"
#include "ieco/eco_session.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

namespace fs = std::filesystem;

void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("test_clock_gating_hold_and_inout_protection failed: " + msg);
}

void writeText(const fs::path& p, const std::string& content) {
  std::ofstream out(p);
  check(static_cast<bool>(out), "failed to write " + p.string());
  out << content;
}

const char* kOracleTechLef = R"LEF(VERSION 5.8 ;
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

const char* kOracleCellLef = R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;

MACRO BUFX0P5
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END END Y
END BUFX0P5

MACRO BUFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.45 0.2 0.55 0.4 ; END END Y
END BUFX1

MACRO BUFX4
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.000 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.85 0.2 0.95 0.4 ; END END Y
END BUFX4

MACRO AND2X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN B DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.30 0.2 0.40 0.4 ; END END B
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.65 0.2 0.75 0.4 ; END END Y
END AND2X1

MACRO TBUFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN EN DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.30 0.2 0.40 0.4 ; END END EN
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.65 0.2 0.75 0.4 ; END END Y
END TBUFX1

MACRO BIGLOAD
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.10 0.2 0.30 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.80 0.2 1.00 0.4 ; END END Y
END BIGLOAD

MACRO DFFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END D
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.40 0.4 0.50 0.6 ; END END CK
  PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.40 0.4 1.50 0.6 ; END END Q
END DFFX1

END LIBRARY
)LEF";

// Construct a linear NLDM Liberty library (exact bilinear LUT matching EarlyPropagation).
std::string makeOracleLiberty(const std::string& lib_name, double scale) {
  auto f = [](double v) { return std::to_string(v); };
  auto makeLutBlock = [&](const std::string& attr, double v00, double v01, double v10, double v11) {
    return "        " + attr + " (lut_2x2) { values (\"" + f(v00) + ", " + f(v01) + "\", \"" +
           f(v10) + ", " + f(v11) + "\"); }\n";
  };
  auto makeBuf = [&](const std::string& name, double area, double c_in, double max_cap,
                     double r0, double r_slope_c, double r_slope_s,
                     double f0, double f_slope_c, double f_slope_s) {
    // axes: slew in {10, 110} ps, cap in {0.0, 0.1} pF
    const double rr00 = scale * (r0 + r_slope_s * 10.0);
    const double rr01 = scale * (r0 + r_slope_s * 10.0 + r_slope_c * 0.1);
    const double rr10 = scale * (r0 + r_slope_s * 110.0);
    const double rr11 = scale * (r0 + r_slope_s * 110.0 + r_slope_c * 0.1);
    const double ff00 = scale * (f0 + f_slope_s * 10.0);
    const double ff01 = scale * (f0 + f_slope_s * 10.0 + f_slope_c * 0.1);
    const double ff10 = scale * (f0 + f_slope_s * 110.0);
    const double ff11 = scale * (f0 + f_slope_s * 110.0 + f_slope_c * 0.1);
    std::string out = "  cell (" + name + ") {\n    area : " + f(area) + ";\n";
    out += "    pin (A) { direction : input; capacitance : " + f(c_in) +
           "; max_transition : 200.0; }\n";
    out += "    pin (Y) { direction : output; function : \"A\"; max_capacitance : " + f(max_cap) +
           "; max_transition : 200.0;\n";
    out += "      timing () { related_pin : \"A\"; timing_sense : positive_unate; timing_type : combinational;\n";
    out += makeLutBlock("cell_rise", rr00, rr01, rr10, rr11);
    out += makeLutBlock("cell_fall", ff00, ff01, ff10, ff11);
    out += makeLutBlock("rise_transition", 15.0 * scale, 55.0 * scale, 25.0 * scale, 65.0 * scale);
    out += makeLutBlock("fall_transition", 14.0 * scale, 50.0 * scale, 24.0 * scale, 60.0 * scale);
    out += "      }\n    }\n  }\n";
    return out;
  };

  std::string s = "library (" + lib_name + ") {\n"
      "  delay_model : table_lookup;\n"
      "  time_unit : \"1ps\";\n"
      "  voltage_unit : \"1V\";\n"
      "  current_unit : \"1mA\";\n"
      "  pulling_resistance_unit : \"1kohm\";\n"
      "  capacitive_load_unit (1, pf);\n"
      "  nom_process : 1.0;\n"
      "  nom_temperature : 25.0;\n"
      "  nom_voltage : 1.0;\n"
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
      "    index_1 (\"10.0, 110.0\");\n"
      "    index_2 (\"0.0, 0.1\");\n"
      "  }\n"
      "  lu_table_template (chk_2x2) {\n"
      "    variable_1 : related_pin_transition;\n"
      "    variable_2 : constrained_pin_transition;\n"
      "    index_1 (\"10.0, 110.0\");\n"
      "    index_2 (\"10.0, 110.0\");\n"
      "  }\n";

  // BUFX0P5: weak driver (triggers DRV / HFN buffering on heavy fanout nets).
  s += makeBuf("BUFX0P5", 0.4, 0.002, 0.08, 25.0, 2000.0, 0.10, 22.0, 1800.0, 0.10);
  // BUFX1: linear delay buf used on enable + clock branches in Oracle 1.
  s += makeBuf("BUFX1", 0.6, 0.005, 0.25, 20.0, 400.0, 0.10, 18.0, 350.0, 0.10);
  // BUFX4: strong repeater buffer.
  s += makeBuf("BUFX4", 1.0, 0.008, 0.60, 16.0, 150.0, 0.08, 15.0, 140.0, 0.08);
  // BIGLOAD: high input capacitance sink cell.
  s += makeBuf("BIGLOAD", 1.2, 0.020, 0.30, 20.0, 200.0, 0.05, 20.0, 200.0, 0.05);

  // AND2X1: combinational cell used as inferred clock gate (no Liberty hold check tables!).
  s += "  cell (AND2X1) {\n"
       "    area : 0.8;\n"
       "    pin (A) { direction : input; capacitance : 0.005; max_transition : 200.0; }\n"
       "    pin (B) { direction : input; capacitance : 0.005; max_transition : 200.0; }\n"
       "    pin (Y) { direction : output; function : \"A & B\"; max_capacitance : 0.25; max_transition : 200.0;\n";
  for (const char* ip : {"A", "B"}) {
    s += std::string("      timing () { related_pin : \"") + ip +
         "\"; timing_sense : positive_unate; timing_type : combinational;\n";
    s += makeLutBlock("cell_rise", 20.0 * scale, 50.0 * scale, 30.0 * scale, 60.0 * scale);
    s += makeLutBlock("cell_fall", 18.0 * scale, 45.0 * scale, 28.0 * scale, 55.0 * scale);
    s += makeLutBlock("rise_transition", 15.0 * scale, 55.0 * scale, 25.0 * scale, 65.0 * scale);
    s += makeLutBlock("fall_transition", 14.0 * scale, 50.0 * scale, 24.0 * scale, 60.0 * scale);
    s += "      }\n";
  }
  s += "    }\n  }\n";

  // TBUFX1: tri-state buffer (output pin with three_state attribute; low max_cap so unguarded
  // DRV/HFN passes would try to buffer it unless tri-state protection is active!).
  s += "  cell (TBUFX1) {\n"
       "    area : 0.8;\n"
       "    pin (A) { direction : input; capacitance : 0.003; max_transition : 200.0; }\n"
       "    pin (EN) { direction : input; capacitance : 0.003; max_transition : 200.0; }\n"
       "    pin (Y) { direction : output; function : \"A\"; three_state : \"!EN\"; "
       "max_capacitance : 0.08; max_transition : 200.0;\n"
       "      timing () { related_pin : \"A\"; timing_sense : positive_unate; timing_type : combinational;\n";
  s += makeLutBlock("cell_rise", 25.0 * scale, 225.0 * scale, 35.0 * scale, 235.0 * scale);
  s += makeLutBlock("cell_fall", 22.0 * scale, 202.0 * scale, 32.0 * scale, 212.0 * scale);
  s += makeLutBlock("rise_transition", 20.0 * scale, 180.0 * scale, 30.0 * scale, 190.0 * scale);
  s += makeLutBlock("fall_transition", 18.0 * scale, 160.0 * scale, 28.0 * scale, 170.0 * scale);
  s += "      }\n"
       "      timing () { related_pin : \"EN\"; timing_type : three_state_enable;\n";
  s += makeLutBlock("cell_rise", 25.0 * scale, 225.0 * scale, 35.0 * scale, 235.0 * scale);
  s += makeLutBlock("cell_fall", 22.0 * scale, 202.0 * scale, 32.0 * scale, 212.0 * scale);
  s += makeLutBlock("rise_transition", 20.0 * scale, 180.0 * scale, 30.0 * scale, 190.0 * scale);
  s += makeLutBlock("fall_transition", 18.0 * scale, 160.0 * scale, 28.0 * scale, 170.0 * scale);
  s += "      }\n"
       "      timing () { related_pin : \"EN\"; timing_type : three_state_disable;\n";
  s += makeLutBlock("cell_rise", 20.0 * scale, 120.0 * scale, 30.0 * scale, 130.0 * scale);
  s += makeLutBlock("cell_fall", 20.0 * scale, 120.0 * scale, 30.0 * scale, 130.0 * scale);
  s += makeLutBlock("rise_transition", 15.0 * scale, 95.0 * scale, 25.0 * scale, 105.0 * scale);
  s += makeLutBlock("fall_transition", 15.0 * scale, 95.0 * scale, 25.0 * scale, 105.0 * scale);
  s += "      }\n    }\n  }\n";

  // DFFX1: positive-edge flip-flop.
  s += "  cell (DFFX1) {\n"
       "    area : 1.6;\n"
       "    ff (IQ, IQN) { clocked_on : \"CK\"; next_state : \"D\"; }\n"
       "    pin (CK) { direction : input; clock : true; capacitance : 0.005; max_transition : 200.0; }\n"
       "    pin (D) { direction : input; capacitance : 0.004; max_transition : 200.0;\n"
       "      timing () { related_pin : \"CK\"; timing_type : setup_rising;\n"
       "        rise_constraint (chk_2x2) { values (\"25.0, 30.0\", \"30.0, 35.0\"); }\n"
       "        fall_constraint (chk_2x2) { values (\"25.0, 30.0\", \"30.0, 35.0\"); }\n"
       "      }\n"
       "      timing () { related_pin : \"CK\"; timing_type : hold_rising;\n"
       "        rise_constraint (chk_2x2) { values (\"5.0, 8.0\", \"8.0, 10.0\"); }\n"
       "        fall_constraint (chk_2x2) { values (\"5.0, 8.0\", \"8.0, 10.0\"); }\n"
       "      }\n"
       "    }\n"
       "    pin (Q) { direction : output; function : \"IQ\"; max_capacitance : 0.25; max_transition : 200.0;\n"
       "      timing () { related_pin : \"CK\"; timing_type : rising_edge;\n";
  s += makeLutBlock("cell_rise", 40.0 * scale, 80.0 * scale, 50.0 * scale, 90.0 * scale);
  s += makeLutBlock("cell_fall", 36.0 * scale, 76.0 * scale, 46.0 * scale, 86.0 * scale);
  s += makeLutBlock("rise_transition", 20.0 * scale, 60.0 * scale, 30.0 * scale, 70.0 * scale);
  s += makeLutBlock("fall_transition", 18.0 * scale, 58.0 * scale, 28.0 * scale, 68.0 * scale);
  s += "      }\n    }\n  }\n}\n";
  return s;
}

// =============================================================================
// Test 1: Inferred Clock-Gating Hold (check_type == 8) vs OpenSTA
// =============================================================================
void testOracle1InferredClockGatingHoldVsOpenSta() {
  using namespace ecc_placeopt::ops;

  const fs::path tmp =
      fs::temp_directory_path() / ("ecc_cg_hold_oracle_" + std::to_string(::getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);
  writeText(tmp / "tech.lef", kOracleTechLef);
  writeText(tmp / "cell.lef", kOracleCellLef);
  // Single symmetric corner (scale=1.0) so min and max LUTs share the exact known linear tables.
  writeText(tmp / "oracle.lib", makeOracleLiberty("oracle_lib", 1.0));

  // Circuit:
  //   clk -> u_clk_buf (BUFX1) -> u_cg/A (AND2X1)
  //   clk -> ff_en/CK; ff_en/Q -> u_en_buf (BUFX1) -> u_cg/B (AND2X1)
  //   u_cg/Y -> ff_sink/CK (causes OpenSTA to infer a clock-gating hold check on u_cg/B!)
  const std::string def =
      "VERSION 5.8 ;\nDIVIDERCHAR \"/\" ;\nBUSBITCHARS \"[]\" ;\n"
      "DESIGN cg_hold_oracle ;\nUNITS DISTANCE MICRONS 1000 ;\n"
      "DIEAREA ( 0 0 ) ( 20000 10000 ) ;\n"
      "ROW ROW_0 core 1000 1000 N DO 80 BY 1 STEP 200 0 ;\n"
      "ROW ROW_1 core 1000 2000 N DO 80 BY 1 STEP 200 0 ;\n"
      "ROW ROW_2 core 1000 3000 N DO 80 BY 1 STEP 200 0 ;\n"
      "COMPONENTS 5 ;\n"
      "  - ff_en DFFX1 + PLACED ( 2000 1000 ) N ;\n"
      "  - u_en_buf BUFX1 + PLACED ( 6000 1000 ) N ;\n"
      "  - u_clk_buf BUFX1 + PLACED ( 6000 2000 ) N ;\n"
      "  - u_cg AND2X1 + PLACED ( 10000 2000 ) N ;\n"
      "  - ff_sink DFFX1 + PLACED ( 14000 2000 ) N ;\n"
      "END COMPONENTS\n"
      "PINS 3 ;\n"
      "  - clk + NET clk + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;\n"
      "  - d_in + NET d_in + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 1000 ) N ;\n"
      "  - q_out + NET q_out + DIRECTION OUTPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 20000 2000 ) N ;\n"
      "END PINS\n"
      "NETS 7 ;\n"
      "  - clk ( PIN clk ) ( ff_en CK ) ( u_clk_buf A ) + USE CLOCK ;\n"
      "  - clk_buf ( u_clk_buf Y ) ( u_cg A ) ;\n"
      "  - d_in ( PIN d_in ) ( ff_en D ) ;\n"
      "  - en_q ( ff_en Q ) ( u_en_buf A ) ;\n"
      "  - en_cg ( u_en_buf Y ) ( u_cg B ) ;\n"
      "  - gclk ( u_cg Y ) ( ff_sink CK ) ;\n"
      "  - q_out ( ff_sink Q ) ( ff_sink D ) ( PIN q_out ) ;\n"
      "END NETS\n"
      "END DESIGN\n";
  writeText(tmp / "cg.def", def);

  // Explicit propagated clock, input transition 10ps on clk, clock-gating hold check 15ps,
  // hold uncertainty 4ps (zero wire parasitics -> pure pin-cap NLDM parity).
  writeText(tmp / "cg.sdc",
            "create_clock -name clk -period 1000 [get_ports clk]\n"
            "set_propagated_clock [get_clocks clk]\n"
            "set_input_transition 10.0 [get_ports clk]\n"
            "set_clock_uncertainty -hold 4.0 [get_clocks clk]\n"
            "set_clock_gating_check -hold 15.0 [get_cells u_cg]\n");

  check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
  check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
  check(ecc_placeopt_native::readDef(tmp / "cg.def"), "readDef failed");

  ieco::EcoSession sess;
  check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
  ieco::OpenStaAttachConfig ocfg;
  ocfg.max_lib_paths = {(tmp / "oracle.lib").string()};
  ocfg.min_lib_paths = {(tmp / "oracle.lib").string()};
  ocfg.sdc_path = (tmp / "cg.sdc").string();
  ocfg.propagate_all_clocks = true;
  ocfg.thread_count = 1;
  check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

  auto& dv = sess.design();
  auto& tv = sess.timing();
  tv.updateIncremental();

  // Locate u_cg/B (enable pin with inferred clock-gating hold check) and u_cg/A (clock pin).
  ieco::PinId en_pin = ieco::kInvalidId;
  ieco::PinId clk_cg_pin = ieco::kInvalidId;
  for (ieco::PinId p = 0; p < dv.numPinSlots(); ++p) {
    if (!dv.isPinAlive(p) || dv.pinIsIoPort(p)) continue;
    const auto iname = dv.instName(dv.pinInst(p));
    const auto tname = dv.pinTermName(p);
    if (iname == "u_cg" && tname == "B") en_pin = p;
    if (iname == "u_cg" && tname == "A") clk_cg_pin = p;
  }
  check(en_pin != ieco::kInvalidId && clk_cg_pin != ieco::kInvalidId,
        "failed to locate u_cg/A and u_cg/B pins");

  const double osta_arr_r_ps = tv.pinArrival(en_pin, ieco::CornerMode::kEarly, ieco::RiseFall::kRise) * 1e12;
  const double osta_arr_f_ps = tv.pinArrival(en_pin, ieco::CornerMode::kEarly, ieco::RiseFall::kFall) * 1e12;
  const double osta_req_r_ps = tv.pinRequired(en_pin, ieco::CornerMode::kEarly, ieco::RiseFall::kRise) * 1e12;
  const double osta_req_f_ps = tv.pinRequired(en_pin, ieco::CornerMode::kEarly, ieco::RiseFall::kFall) * 1e12;
  const double osta_slk_r_ps = tv.pinSlack(en_pin, ieco::CornerMode::kEarly, ieco::RiseFall::kRise) * 1e12;
  const double osta_slk_f_ps = tv.pinSlack(en_pin, ieco::CornerMode::kEarly, ieco::RiseFall::kFall) * 1e12;
  const double osta_cap_clk_r_ps = tv.pinArrival(clk_cg_pin, ieco::CornerMode::kLate, ieco::RiseFall::kRise) * 1e12;
  const double osta_cap_clk_f_ps = tv.pinArrival(clk_cg_pin, ieco::CornerMode::kLate, ieco::RiseFall::kFall) * 1e12;

  check(std::isfinite(osta_arr_r_ps) && std::isfinite(osta_req_r_ps) && std::isfinite(osta_slk_r_ps),
        "OpenSTA did not produce finite rise clock-gating hold check on u_cg/B");
  check(std::isfinite(osta_arr_f_ps) && std::isfinite(osta_req_f_ps) && std::isfinite(osta_slk_f_ps),
        "OpenSTA did not produce finite fall clock-gating hold check on u_cg/B");

  // For active-high AND2 clock gating, hold is checked against the active-clock falling edge
  // (or rising edge depending on polarity); infer exact capture arrival & check margin from OpenSTA.
  const double osta_cap_arr_ps =
      (std::abs((osta_cap_clk_f_ps + 15.0 + 4.0) - osta_req_r_ps) <
       std::abs((osta_cap_clk_r_ps + 15.0 + 4.0) - osta_req_r_ps))
          ? osta_cap_clk_f_ps
          : osta_cap_clk_r_ps;
  const int32_t cap_tr = (osta_cap_arr_ps == osta_cap_clk_f_ps) ? -1 : 1;
  const double osta_check_plus_unc_r = osta_req_r_ps - osta_cap_arr_ps;
  const double osta_check_plus_unc_f = osta_req_f_ps - osta_cap_arr_ps;
  const double osta_check_r = osta_check_plus_unc_r - 4.0;
  const double osta_check_f = osta_check_plus_unc_f - 4.0;

  // Now build matching HoldTimingSchema (check_type == 8, zero Liberty hold check arcs)
  // and run EarlyPropagation::forward with the exact same NLDM LUTs for DFFX1(CK->Q) and BUFX1(A->Y).
  python_interface::PlaceDB geom;
  geom.pin_names = {"ff_en:CK", "ff_en:Q", "u_en_buf:A", "u_en_buf:Y", "u_cg:B", "u_cg:A"};
  python_interface::PlaceDBTiming ptiming;
  ptiming.timing_schema_version = ptiming.hold_schema_version = 2;
  ptiming.timing_clock_names = {"clk"};
  ptiming.clock_pins = {0, 5};
  ptiming.start_points = {1};
  ptiming.end_points = {4};
  ptiming.endpoints_max = {{{false, false}, {4, 4}}};
  ptiming.endpoints_min = {{{true, true}, {0, 0}}};
  ptiming.endpoints_timing_check_arcs.clear();
  ptiming.endpoints_timing_check_max.clear();
  ptiming.endpoints_timing_check_min.clear();
  ptiming.flat_lib_pin_cap = {0.005, 0.005};
  ptiming.flat_lib_pin_min_rcap = {0.005, 0.005};
  ptiming.flat_lib_pin_min_fcap = {0.005, 0.005};
  ptiming.min_outcaps_rise = {0.0};
  ptiming.min_outcaps_fall = {0.0};
  ptiming.flat_libarc_info = {{"CK", "Q", 0, 0, 1, 1}, {"A", "Y", 1, 1, 1, 0}};
  ptiming.flat_libarc_check_types = {0, 0};
  ptiming.flat_libarc_is_latch_data = {false, false};
  ptiming.startpoints_min_valid = {{true, true}};
  ptiming.min_inrdelays = {0.0};
  ptiming.min_infdelays = {0.0};
  ptiming.min_inrtrans = {10.0};
  ptiming.min_inftrans = {10.0};

  auto makeCgCtx = [&](int32_t data_tr, double arr_ps, double req_ps, double chk_ps) {
    HoldContext c{};
    c.start_pin = 1;
    c.native_start_pin = 0;
    c.launch_pin = 0;
    c.capture_pin = 5;
    c.endpoint_pin = 4;
    c.launch_clock = c.capture_clock = c.path_tag = "clk";
    c.source_type = 2;
    c.check_type = kTimingCheckClassClockGatingHold;
    c.data_transition = data_tr;
    c.launch_transition = 1;
    c.capture_transition = cap_tr;
    c.capture_pin_transition = cap_tr;
    c.arrival_ps = arr_ps;
    c.required_ps = req_ps;
    c.normal_required_ps = req_ps;
    c.data_slew_ps = 20.0;
    c.launch_clock_slew_ps = 10.0;
    c.capture_edge_ps = 0.0;
    c.capture_arrival_ps = osta_cap_arr_ps;
    c.capture_slew_ps = 15.0;
    c.check_time_ps = chk_ps;
    c.uncertainty_ps = 4.0;
    c.cppr_ps = 0.0;
    return c;
  };
  ptiming.hold_contexts = {
      makeCgCtx(1, osta_arr_r_ps, osta_req_r_ps, osta_check_r),
      makeCgCtx(-1, osta_arr_f_ps, osta_req_f_ps, osta_check_f),
  };
  HoldLaunch seed{};
  seed.start_pin = 1;
  seed.launch_pin = 0;
  seed.launch_clock = seed.path_tag = "clk";
  seed.source_type = 2;
  seed.data_transition = seed.launch_transition = 1;
  seed.arrival_ps = 0.0;
  seed.slew_ps = seed.launch_slew_ps = 10.0;
  ptiming.hold_launches = {seed};

  auto hold_data = read_hold_timing_schema(geom, ptiming, nullptr);
  check(hold_data->contexts.size() == 2u, "expected 2 clock-gating hold contexts");

  // Build TimingPropagation with exact same DFFX1 (arc 0) + BUFX1 (arc 1) NLDM LUTs.
  TimingPropagation tp;
  tp.num_pins = 6;
  tp.dtype = torch::kFloat64;
  tp.timing_aggregation_mode = "hard";
  tp.timing_lut_2d_native_op = "on";
  // flat_inst_arcs_by_level columns: [src_pin, dst_pin, inst_id, libarc_id, sense, trigger, ...]
  // Level 0 (clock->Q): clock_pins[0]=0 -> pin 1 (arc 0, sense=0, trigger=+1)
  // Level 1 (BUFX1 A->Y): pin 2 -> pin 3 (arc 1, sense=+1, trigger=0)
  tp.flat_inst_arcs_by_level = torch::tensor(
      {{0, 1, 0, 0, 0, 1, 0, 0},
       {2, 3, 0, 1, 1, 0, 1, 0}},
      torch::kLong);
  tp.flat_inst_arcs_by_level_start = torch::tensor({0, 1, 2}, torch::kLong);
  // Net 0 carries arc (1 -> 2), net 1 carries arc (3 -> 4).
  tp.pin_net = torch::tensor({0, 0, 0, 1, 1, 0}, torch::kLong);
  tp.endpoints_timing_check_arcs = torch::empty({0, 8}, torch::kLong);

  auto make2x2Luts = [](const std::vector<std::array<double, 4>>& vals) {
    const int64_t n = static_cast<int64_t>(vals.size());
    std::vector<double> flat;
    flat.reserve(static_cast<size_t>(n * 4));
    for (const auto& a : vals) flat.insert(flat.end(), a.begin(), a.end());
    return LutsInfo(
        torch::tensor(flat, torch::kFloat64).reshape({n, 4}),
        torch::tensor({{10.0, 110.0}}, torch::kFloat64).repeat({n, 1}),
        torch::tensor({{0.0, 0.1}}, torch::kFloat64).repeat({n, 1}),
        torch::full({n, 2}, 2, torch::kLong));
  };
  // Arc 0 = DFFX1 CK->Q, Arc 1 = BUFX1 A->Y (matching makeOracleLiberty scale=1.0).
  tp.arcs_info.r_delay_luts = make2x2Luts({{40.0, 80.0, 50.0, 90.0}, {21.0, 61.0, 31.0, 71.0}});
  tp.arcs_info.f_delay_luts = make2x2Luts({{36.0, 76.0, 46.0, 86.0}, {19.0, 54.0, 29.0, 64.0}});
  tp.arcs_info.r_trans_luts = make2x2Luts({{20.0, 60.0, 30.0, 70.0}, {15.0, 55.0, 25.0, 65.0}});
  tp.arcs_info.f_trans_luts = make2x2Luts({{18.0, 58.0, 28.0, 68.0}, {14.0, 50.0, 24.0, 60.0}});

  EarlyTimingGraph graph{
      torch::tensor({1}, torch::kLong),
      torch::tensor({4}, torch::kLong),
      torch::tensor({0, 5}, torch::kLong),
      torch::tensor({{1, 2}, {3, 4}}, torch::kLong),
      torch::tensor({0, 1, 2}, torch::kLong)};

  // Load capacitances on output pins: pin 1 (ff_en/Q) sees u_en_buf/A = 0.005 pF;
  // pin 3 (u_en_buf/Y) sees u_cg/B = 0.005 pF. Zero wire RC -> delays = impulses = 0.
  auto caps = torch::tensor({0.0, 0.005, 0.0, 0.005, 0.0, 0.0}, torch::kFloat64);
  auto zeros = torch::zeros({6}, torch::kFloat64);

  for (bool use_native : {false, true}) {
    EarlyPropagation early(hold_data, graph, use_native);
    auto res = early.forward(tp, {zeros, zeros}, {zeros, zeros}, {caps, caps});
    const double ep_slk_r_ps = res.context_slack[0].item<double>();
    const double ep_slk_f_ps = res.context_slack[1].item<double>();
    const double err_r = std::abs(ep_slk_r_ps - osta_slk_r_ps);
    const double err_f = std::abs(ep_slk_f_ps - osta_slk_f_ps);
    check(err_r < 1.0 && err_f < 1.0,
          "EarlyPropagation vs OpenSTA clock-gating hold slack mismatch (> 1 ps): "
          "rise=" + std::to_string(ep_slk_r_ps) + " vs " + std::to_string(osta_slk_r_ps) +
              " (err=" + std::to_string(err_r) + " ps), "
          "fall=" + std::to_string(ep_slk_f_ps) + " vs " + std::to_string(osta_slk_f_ps) +
              " (err=" + std::to_string(err_f) + " ps)");
    if (!use_native) {
      std::cout << "[PASS] Test 1 (inferred clock-gating hold check_type==8 vs OpenSTA): "
                << "rise slack EarlyProp=" << ep_slk_r_ps << " ps vs OpenSTA=" << osta_slk_r_ps
                << " ps (|err|=" << err_r << " ps); "
                << "fall slack EarlyProp=" << ep_slk_f_ps << " ps vs OpenSTA=" << osta_slk_f_ps
                << " ps (|err|=" << err_f << " ps)\n";
    }
  }

  fs::remove_all(tmp);
}

// =============================================================================
// Test 2a: MacroPlaceDB::bidirectional_port_net_ids + gr_sizing +
//                        Route-A/Route-B candidate/segment exclusion
// =============================================================================
void testOracle2aBidirectionalPortProtectionOffline() {
  using namespace ecc_placeopt;
  using namespace ecc_placeopt::ops;
  using namespace ecc_placeopt::flows;

  // Layout:
  //   Nodes: 0=u0 (movable), 1=u1 (movable), 2=u_tri (movable),
  //          3=PORT_BIDIR_STA (terminal_NI), 4=PORT_BIDIR_DIR (terminal_NI)
  //   Nets:
  //     0: n_data (u0:Y -> u1:A)                     [normal, must be eligible]
  //     1: n_bidir_sta (u_tri:Y -> PORT_BIDIR_STA)   [pin_direct="INPUT", but terminal_NI in start∩end]
  //     2: n_bidir_dir (u_tri:Z -> PORT_BIDIR_DIR)   [pin_direct="INOUT" on terminal_NI]
  MacroPlaceDB db;
  db.num_physical_nodes = 5;
  db.num_terminals = 0;
  db.num_terminal_NIs = 2;
  db.node_names = {"u0", "u1", "u_tri", "PORT_BIDIR_STA", "PORT_BIDIR_DIR"};
  db.net_names = {"n_data", "n_bidir_sta", "n_bidir_dir"};
  db.pin_names = {"u0:Y", "u1:A", "u_tri:Y", "PORT_BIDIR_STA", "u_tri:Z", "PORT_BIDIR_DIR"};
  db.pin_direct = {"OUTPUT", "INPUT", "OUTPUT", "INPUT", "OUTPUT", "INOUT"};
  db.pin2node_map = {0, 1, 2, 3, 2, 4};
  db.pin2net_map = {0, 0, 1, 1, 2, 2};
  db.flat_net2pin_map = {0, 1, 2, 3, 4, 5};
  db.flat_net2pin_start_map = {0, 2, 4, 6};
  db.timing.emplace();
  // Pin 3 (PORT_BIDIR_STA, terminal_NI node 3) appears in both start_points and end_points!
  db.timing->start_points.data = {0, 3};
  db.timing->start_points.shape = {2};
  db.timing->end_points.data = {1, 3};
  db.timing->end_points.shape = {2};

  const auto bidir_ids = db.bidirectional_port_net_ids();
  check(bidir_ids == std::vector<int32_t>({1, 2}),
        "MacroPlaceDB::bidirectional_port_net_ids expected {1, 2}");

  // Verify gr_sizing exclusion helper clears eligible_nets for both bidirectional nets.
  GRPinMapping mapping;
  mapping.eligible_nets = {1, 1, 1};
  const auto excluded_names = exclude_bidirectional_port_nets(db, mapping);
  check(excluded_names == std::vector<std::string>({"n_bidir_dir", "n_bidir_sta"}),
        "exclude_bidirectional_port_nets name list mismatch");
  check(mapping.eligible_nets == std::vector<int>({1, 0, 0}),
        "exclude_bidirectional_port_nets eligible mask mismatch");

  // Verify Route-A (build_candidate_set) and Route-B (build_segment_count_topology)
  // emit ZERO candidates/segments on n_bidir_sta and n_bidir_dir when passed dont_touch_net_ids.
  std::vector<int32_t> net2driver = {0, 2, 4};
  std::vector<int32_t> clock_pins;
  std::vector<std::string> clock_net_names;
  CandidateSetInputs in;
  in.flat_net2pin = &db.flat_net2pin_map;
  in.flat_net2pin_start = &db.flat_net2pin_start_map;
  in.net2driver = &net2driver;
  in.pin2node = &db.pin2node_map;
  in.pin2net = &db.pin2net_map;
  in.net_names = &db.net_names;
  in.pin_names = &db.pin_names;
  in.clock_net_names = &clock_net_names;
  in.clock_pins = &clock_pins;
  in.pin_direct = &db.pin_direct;
  in.dont_touch_net_ids = &bidir_ids;
  in.num_movable_nodes = 3;
  in.num_terminals = 0;
  in.net_flat_topo_sort = torch::tensor({0, 1, 2, 3, 4, 5}, torch::kLong);
  in.net_flat_topo_sort_start = torch::tensor({0, 2, 4, 6}, torch::kLong);
  in.pin_fa = torch::tensor({-1, 0, -1, 2, -1, 4}, torch::kLong);
  // Long 200um edges on all 3 nets so every eligible net generates candidates/segments.
  in.node_x = torch::tensor({0.0, 200000.0, 0.0, 200000.0, 0.0, 200000.0}, torch::kFloat64);
  in.node_y = torch::zeros({6}, torch::kFloat64);
  in.node_x_dbu = in.node_x.clone();
  in.node_y_dbu = in.node_y.clone();
  in.pin_capacitance = torch::full({6}, 0.01, torch::kFloat64);
  in.dbu = 1000.0;
  in.scale_factor = 1.0;
  in.r_unit = 0.5;
  in.c_unit = 0.0002;
  in.max_candidates_per_segment = 2;

  const auto cset = build_candidate_set(in);
  check(!cset.candidates.empty(), "Route-A should generate candidates on normal net n_data");
  for (const auto& c : cset.candidates) {
    check(c.net_id == 0, "Route-A emitted candidate on protected bidirectional net " +
                             std::to_string(c.net_id));
  }

  auto drv_arr = torch::zeros({6}, torch::kFloat64);
  auto drv_slew = torch::full({6}, 10.0, torch::kFloat64);
  const auto seg_topo = build_segment_count_topology(in, 3, drv_arr, drv_slew);
  check(seg_topo.net_ids.numel() == 1 && seg_topo.net_ids.item<int64_t>() == 0,
        "Route-B should include only normal net n_data (net 0) and exclude bidirectional nets");
  check(seg_topo.segment_ids.numel() > 0, "Route-B should generate segments on normal net n_data");

  std::cout << "[PASS] Test 2a (MacroPlaceDB + gr_sizing + Route-A/B bidirectional exclusion): "
            << "excluded " << excluded_names.size() << " bidirectional nets, "
            << "Route-A cands=" << cset.candidates.size()
            << ", Route-B segs=" << seg_topo.segment_ids.numel() << " (all on n_data)\n";
}

// =============================================================================
// Test 2b: Live OpenSTA + SpatialHfn + RepairDesign on INOUT &
//                        Tri-State Nets vs Heavy Normal HFN Control Net
// =============================================================================
void testOracle2bLiveInoutAndTristateBufferProtection() {
  using namespace ecc_placeopt::opt;

  constexpr int kFanout = 24;
  const fs::path tmp =
      fs::temp_directory_path() / ("ecc_inout_tristate_oracle_" + std::to_string(::getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);
  writeText(tmp / "tech.lef", kOracleTechLef);
  writeText(tmp / "cell.lef", kOracleCellLef);
  writeText(tmp / "max.lib", makeOracleLiberty("max_lib", 1.0));
  writeText(tmp / "min.lib", makeOracleLiberty("min_lib", 0.6));

  // Build DEF with 3 heavy-fanout nets (each FO=24 BIGLOAD -> ~0.48 pF >> 0.08 pF max_cap):
  //   1) n_inout_bus:    top-level INOUT port dq_io + TBUFX1 u_tbuf_io + 24 BIGLOAD sinks
  //   2) n_tristate_int: internal tri-state net driven by TBUFX1 u_tbuf_int + 24 BIGLOAD sinks
  //   3) n_normal_hfn:   normal net driven by BUFX0P5 u_norm_drv + 24 BIGLOAD sinks (control!)
  const int total_comps = 4 + 3 * kFanout;  // ff_src + u_tbuf_io + u_tbuf_int + u_norm_drv + 72 sinks
  std::string def;
  def += "VERSION 5.8 ;\nDIVIDERCHAR \"/\" ;\nBUSBITCHARS \"[]\" ;\n"
         "DESIGN inout_tristate_oracle ;\nUNITS DISTANCE MICRONS 1000 ;\n"
         "DIEAREA ( 0 0 ) ( 120000 60000 ) ;\n";
  for (int r = 0; r < 50; ++r) {
    def += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
           " N DO 550 BY 1 STEP 200 0 ;\n";
  }
  def += "COMPONENTS " + std::to_string(total_comps) + " ;\n"
         "  - ff_src DFFX1 + PLACED ( 4000 4000 ) N ;\n"
         "  - u_tbuf_io TBUFX1 + PLACED ( 10000 4000 ) N ;\n"
         "  - u_tbuf_int TBUFX1 + PLACED ( 10000 8000 ) N ;\n"
         "  - u_norm_drv BUFX0P5 + PLACED ( 10000 12000 ) N ;\n";
  for (int i = 0; i < kFanout; ++i) {
    const int x = 16000 + (i % 12) * 8000;
    def += "  - u_io_sk_" + std::to_string(i) + " BIGLOAD + PLACED ( " + std::to_string(x) + " " +
           std::to_string(18000 + (i / 12) * 2000) + " ) N ;\n";
    def += "  - u_tri_sk_" + std::to_string(i) + " BIGLOAD + PLACED ( " + std::to_string(x) + " " +
           std::to_string(26000 + (i / 12) * 2000) + " ) N ;\n";
    def += "  - u_norm_sk_" + std::to_string(i) + " BIGLOAD + PLACED ( " + std::to_string(x) + " " +
           std::to_string(34000 + (i / 12) * 2000) + " ) N ;\n";
  }
  def += "END COMPONENTS\n"
         "PINS 4 ;\n"
         "  - clk + NET clk + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 4000 ) N ;\n"
         "  - en_in + NET en_in + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 6000 ) N ;\n"
         "  - d_in + NET d_in + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 8000 ) N ;\n"
         "  - dq_io + NET dq_io + DIRECTION INOUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 120000 18000 ) N ;\n"
         "END PINS\n"
         "NETS 7 ;\n"
         "  - clk ( PIN clk ) ( ff_src CK ) + USE CLOCK ;\n"
         "  - en_in ( PIN en_in ) ( u_tbuf_io EN ) ( u_tbuf_int EN ) ;\n"
         "  - d_in ( PIN d_in ) ( ff_src D ) ;\n"
         "  - q_src ( ff_src Q ) ( u_tbuf_io A ) ( u_tbuf_int A ) ( u_norm_drv A ) ;\n";
  def += "  - dq_io ( PIN dq_io ) ( u_tbuf_io Y )";
  for (int i = 0; i < kFanout; ++i) def += " ( u_io_sk_" + std::to_string(i) + " A )";
  def += " ;\n  - n_tristate_int ( u_tbuf_int Y )";
  for (int i = 0; i < kFanout; ++i) def += " ( u_tri_sk_" + std::to_string(i) + " A )";
  def += " ;\n  - n_normal_hfn ( u_norm_drv Y )";
  for (int i = 0; i < kFanout; ++i) def += " ( u_norm_sk_" + std::to_string(i) + " A )";
  def += " ;\nEND NETS\nEND DESIGN\n";
  writeText(tmp / "inout.def", def);
  writeText(tmp / "inout.sdc",
            "create_clock -name clk -period 1000 [get_ports clk]\n"
            "set_input_delay 10.0 -clock clk [get_ports {d_in en_in dq_io}]\n"
            "set_output_delay 10.0 -clock clk [get_ports dq_io]\n");

  check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
  check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
  check(ecc_placeopt_native::readDef(tmp / "inout.def"), "readDef failed");

  ieco::EcoSession sess;
  check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
  ieco::OpenStaAttachConfig ocfg;
  ocfg.max_lib_paths = {(tmp / "max.lib").string()};
  ocfg.min_lib_paths = {(tmp / "min.lib").string()};
  ocfg.sdc_path = (tmp / "inout.sdc").string();
  ocfg.thread_count = 1;
  check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

  auto& dv = sess.design();
  auto& tv = sess.timing();
  ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  auto netPinSignature = [&](const std::string& net_name) {
    const ieco::NetId nid = dv.findNet(net_name);
    check(nid != ieco::kInvalidId && dv.isNetAlive(nid), "missing net " + net_name);
    std::vector<std::string> sig;
    for (ieco::PinId p : dv.netPins(nid)) {
      if (!dv.isPinAlive(p)) continue;
      if (dv.pinIsIoPort(p)) {
        sig.push_back("PORT:" + std::string(dv.pinName(p)));
      } else {
        sig.push_back(std::string(dv.instName(dv.pinInst(p))) + "/" + std::string(dv.pinTermName(p)));
      }
    }
    std::sort(sig.begin(), sig.end());
    return sig;
  };

  const auto inout_before = netPinSignature("dq_io");
  const auto tristate_before = netPinSignature("n_tristate_int");
  const auto norm_before = netPinSignature("n_normal_hfn");

  // Confirm live DesignView + OpenSTA recognize both the INOUT port and TBUFX1 three-state master.
  {
    const ieco::NetId io_nid = dv.findNet("dq_io");
    bool saw_inout_port = false;
    for (ieco::PinId p : dv.netPins(io_nid)) {
      if (dv.isPinAlive(p) && dv.pinIsIoPort(p) && dv.pinDir(p) == ieco::PinDir::kInout) {
        saw_inout_port = true;
      }
    }
    check(saw_inout_port, "expected live PinDir::kInout on top-level port dq_io");

    const ieco::NetId tri_nid = dv.findNet("n_tristate_int");
    bool saw_tristate_drv = false;
    for (ieco::PinId p : dv.netPins(tri_nid)) {
      if (dv.isPinAlive(p) && !dv.pinIsIoPort(p)) {
        const ieco::InstId inst = dv.pinInst(p);
        if (inst != ieco::kInvalidId && tv.isMasterThreeState(dv.instMaster(inst))) {
          saw_tristate_drv = true;
        }
      }
    }
    check(saw_tristate_drv, "expected live TimingView::isMasterThreeState on TBUFX1");
  }

  // 1) Run SpatialHfnSynthesis with aggressive threshold so all 3 FO=24 nets are in range.
  SpatialHfnOptions hfn_opts;
  hfn_opts.hfn_fanout_threshold = 12;
  hfn_opts.leaf_max_fanout = 8;
  hfn_opts.trunk_max_fanout = 6;
  hfn_opts.min_drv_sinks = 4;
  hfn_opts.enable_drv_net_entry = true;
  hfn_opts.max_utilization = 0.95;
  const auto hfn_res = runSpatialHfnSynthesis(sess, parasitics, hfn_opts);

  // 2) Run RepairDesign (with buffering enabled) across the whole design.
  ecc_placeopt::legalizer::IncrementalAbacus abacus;
  check(abacus.init(dv), "abacus.init failed");
  const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
  RepairDesignOptions rd_opts;
  rd_opts.allow_buffering = true;
  rd_opts.max_utilization = 0.95;
  rd_opts.max_passes = 2;
  const auto rd_res = runRepairDesign(sess, parasitics, scale, &abacus, rd_opts);

  const auto inout_after = netPinSignature("dq_io");
  const auto tristate_after = netPinSignature("n_tristate_int");
  const auto norm_after = netPinSignature("n_normal_hfn");

  check(inout_before == inout_after,
        "top-level INOUT net dq_io was mutated/buffered! before_pins=" +
            std::to_string(inout_before.size()) + " after_pins=" +
            std::to_string(inout_after.size()));
  check(tristate_before == tristate_after,
        "internal tri-state net n_tristate_int was mutated/buffered! before_pins=" +
            std::to_string(tristate_before.size()) + " after_pins=" +
            std::to_string(tristate_after.size()));
  check((hfn_res.buffers_inserted + rd_res.inserted_buffers) > 0u && norm_before != norm_after,
        "control normal FO=24 net n_normal_hfn was not buffered (test did not exercise buffering!)");

  std::cout << "[PASS] Test 2b (Live OpenSTA INOUT/Tri-State Protection): "
            << "dq_io pins=" << inout_after.size() << " (0 bufs), "
            << "n_tristate_int pins=" << tristate_after.size() << " (0 bufs), "
            << "n_normal_hfn buffered (hfn_bufs=" << hfn_res.buffers_inserted
            << ", rd_bufs=" << rd_res.inserted_buffers << ")\n";

  fs::remove_all(tmp);
}

// =============================================================================
// Test 3: Strict Fail-Closed Buffer Commit Completeness Contract
// =============================================================================
void testOracle3StrictBufferCommitCompleteness() {
  using namespace ecc_placeopt::flows;
  using Json = ecc_placeopt::Params::Json;

  // 1) Valid complete commit passes.
  {
    const Json ok_sum = normalize_buffer_commit_summary({
        {"status", "accepted"},
        {"ok", true},
        {"action_count", 3},
        {"accepted_count", 3},
        {"failed_count", 0},
        {"rejected_actions", Json::array()},
    });
    check(is_complete_buffer_commit(ok_sum, 3), "valid complete summary rejected");
    check(!is_complete_buffer_commit(ok_sum, 4), "mismatched expected_count accepted");
    check(!is_complete_buffer_commit(ok_sum, 0), "zero expected_count accepted");
  }

  // 2) failed_count > 0 even when accepted == requested must fail closed.
  {
    const Json bad_fail = normalize_buffer_commit_summary({
        {"status", "accepted"},
        {"ok", true},
        {"action_count", 2},
        {"accepted_count", 2},
        {"failed_count", 1},
        {"rejected_actions", Json::array()},
    });
    check(!is_complete_buffer_commit(bad_fail, 2), "failed_count==1 was falsely accepted");
  }

  // 3) Non-empty rejected_actions must fail closed even when counts look clean.
  {
    const Json bad_rej = normalize_buffer_commit_summary({
        {"status", "accepted"},
        {"ok", true},
        {"action_count", 2},
        {"accepted_count", 2},
        {"failed_count", 0},
        {"rejected_actions", Json::array({{{"index", 1}, {"reason", "inout_net"}}})},
    });
    check(!is_complete_buffer_commit(bad_rej, 2), "non-empty rejected_actions was falsely accepted");
  }

  // 4) Partial commit (accepted < requested) with requires_refresh must fail closed.
  {
    const Json partial = normalize_buffer_commit_summary({
        {"status", "accepted"},
        {"ok", true},
        {"action_count", 3},
        {"accepted_count", 2},
        {"failed_count", 0},
        {"requires_refresh", true},
        {"topology_mutated", true},
    });
    check(!is_complete_buffer_commit(partial, 3), "partial commit was falsely accepted");
  }

  // 5) Malformed count types (bool, float, negative, string) must fail closed.
  for (const Json& bad_val : {Json(true), Json(1.0), Json(-1), Json("1")}) {
    const Json bad = normalize_buffer_commit_summary({
        {"status", "accepted"},
        {"ok", true},
        {"action_count", 1},
        {"accepted_count", bad_val},
    });
    check(!is_complete_buffer_commit(bad, 1),
          "malformed accepted_count " + bad_val.dump() + " was falsely accepted");
  }

  // 6) Pure removal count normalization:
  //    accepted_count==0 && removed_count==3 -> promoted to accepted_action_count=3;
  //    accepted_count==1 && removed_count==3 -> NOT double-counted!
  {
    const Json pure_rem = normalize_buffer_commit_summary(
        {{"status", "ok"}, {"ok", true}, {"action_count", 3}, {"accepted_count", 0}, {"removed_count", 3}},
        /*removing=*/true);
    check(is_complete_buffer_commit(pure_rem, 3), "pure removal summary failed completeness");

    const Json mixed = normalize_buffer_commit_summary(
        {{"status", "ok"}, {"ok", true}, {"action_count", 4}, {"accepted_count", 1}, {"removed_count", 3}},
        /*removing=*/true);
    check(!is_complete_buffer_commit(mixed, 4),
          "mixed accepted+removed summary must not sum accepted+removed");
  }

  // 7) Typed python_interface::BufferSummary overload.
  {
    python_interface::BufferSummary s;
    s.ok = true;
    s.status = "accepted";
    s.accepted_count = 2;
    s.failed_count = 0;
    check(is_complete_buffer_summary(s, 2), "valid typed BufferSummary rejected");
    check(!is_complete_buffer_summary(s, 0), "empty expected typed BufferSummary accepted");
    s.failed_count = 1;
    check(!is_complete_buffer_summary(s, 2), "typed BufferSummary with failed_count>0 accepted");
    s.failed_count = 0;
    s.rejected_actions.push_back({0, "tristate"});
    check(!is_complete_buffer_summary(s, 2), "typed BufferSummary with rejected_actions accepted");
    s.rejected_actions.clear();
    s.status = "partial";
    check(!is_complete_buffer_summary(s, 2), "typed BufferSummary with status=partial accepted");
  }

  std::cout << "[PASS] Test 3 (Strict Buffer Commit Completeness): all 7 contract cases passed\n";
}

// =============================================================================
// Test 4: Liberty `dont_use` / `dont_touch` Filtering across Liberty Scanner,
//         MacroPlaceDBTiming, Quad Candidate Lattice, Gate Projection & OpenSTA
// =============================================================================
void testTest4LibertyDontUseFiltering() {
  using namespace ecc_placeopt;
  using namespace ecc_placeopt::ops;
  using namespace ecc_placeopt::opt;

  const fs::path tmp =
      fs::temp_directory_path() / ("ecc_liberty_dont_use_" + std::to_string(::getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  // Synthetic Liberty with:
  //   - BUFX1, BUFX2 (legal)
  //   - GBUFX4 (faster, wider drive, marked `dont_use : true; dont_touch : true;`)
  //   - DFFX1, DFFX2 (legal; DFFX1 also contains a commented-out dont_use and a pin-level
  //     nested attribute to verify brace-depth and comment-aware parsing)
  //   - GDFFX2 (faster FF, marked `dont_use : true;`)
  std::string lib = makeOracleLiberty("du_test_lib", 1.0);
  // Splice additional cells right before the final closing brace of the library.
  const auto close_pos = lib.rfind('}');
  check(close_pos != std::string::npos, "malformed oracle liberty");
  const std::string extra_cells =
      "  cell (BUFX2) {\n"
      "    /* dont_use : true; */\n"
      "    area : 0.8;\n"
      "    pin (A) { direction : input; capacitance : 0.006; max_transition : 200.0; }\n"
      "    pin (Y) { direction : output; function : \"A\"; max_capacitance : 0.40; max_transition : 200.0;\n"
      "      timing () { related_pin : \"A\"; timing_sense : positive_unate; timing_type : combinational;\n"
      "        cell_rise (lut_2x2) { values (\"18.0, 42.0\", \"28.0, 52.0\"); }\n"
      "        cell_fall (lut_2x2) { values (\"16.0, 38.0\", \"26.0, 48.0\"); }\n"
      "        rise_transition (lut_2x2) { values (\"14.0, 44.0\", \"22.0, 52.0\"); }\n"
      "        fall_transition (lut_2x2) { values (\"13.0, 40.0\", \"21.0, 48.0\"); }\n"
      "      }\n    }\n  }\n"
      "  cell (GBUFX4) {\n"
      "    area : 0.9;\n"
      "    dont_use : true;\n"
      "    dont_touch : true;\n"
      "    pin (A) { direction : input; capacitance : 0.005; max_transition : 200.0; }\n"
      "    pin (Y) { direction : output; function : \"A\"; max_capacitance : 0.80; max_transition : 200.0;\n"
      "      timing () { related_pin : \"A\"; timing_sense : positive_unate; timing_type : combinational;\n"
      "        cell_rise (lut_2x2) { values (\"12.0, 22.0\", \"20.0, 30.0\"); }\n"
      "        cell_fall (lut_2x2) { values (\"11.0, 20.0\", \"19.0, 28.0\"); }\n"
      "        rise_transition (lut_2x2) { values (\"10.0, 24.0\", \"18.0, 32.0\"); }\n"
      "        fall_transition (lut_2x2) { values (\"10.0, 22.0\", \"18.0, 30.0\"); }\n"
      "      }\n    }\n  }\n"
      "  cell (DFFX2) {\n"
      "    area : 2.0;\n"
      "    ff (IQ, IQN) { clocked_on : \"CK\"; next_state : \"D\"; }\n"
      "    pin (CK) { direction : input; clock : true; capacitance : 0.006; max_transition : 200.0; }\n"
      "    pin (D) { direction : input; capacitance : 0.004; max_transition : 200.0; }\n"
      "    pin (Q) { direction : output; function : \"IQ\"; max_capacitance : 0.40; max_transition : 200.0;\n"
      "      timing () { related_pin : \"CK\"; timing_type : rising_edge;\n"
      "        cell_rise (lut_2x2) { values (\"32.0, 62.0\", \"42.0, 72.0\"); }\n"
      "        cell_fall (lut_2x2) { values (\"30.0, 58.0\", \"40.0, 68.0\"); }\n"
      "        rise_transition (lut_2x2) { values (\"16.0, 46.0\", \"24.0, 54.0\"); }\n"
      "        fall_transition (lut_2x2) { values (\"15.0, 44.0\", \"23.0, 52.0\"); }\n"
      "      }\n    }\n  }\n"
      "  cell (GDFFX2) {\n"
      "    area : 1.9;\n"
      "    dont_use : true;\n"
      "    ff (IQ, IQN) { clocked_on : \"CK\"; next_state : \"D\"; }\n"
      "    pin (CK) { direction : input; clock : true; capacitance : 0.005; max_transition : 200.0; }\n"
      "    pin (D) { direction : input; capacitance : 0.004; max_transition : 200.0; }\n"
      "    pin (Q) { direction : output; function : \"IQ\"; max_capacitance : 0.60; max_transition : 200.0;\n"
      "      timing () { related_pin : \"CK\"; timing_type : rising_edge;\n"
      "        cell_rise (lut_2x2) { values (\"22.0, 42.0\", \"30.0, 50.0\"); }\n"
      "        cell_fall (lut_2x2) { values (\"20.0, 40.0\", \"28.0, 48.0\"); }\n"
      "        rise_transition (lut_2x2) { values (\"12.0, 32.0\", \"20.0, 40.0\"); }\n"
      "        fall_transition (lut_2x2) { values (\"12.0, 30.0\", \"20.0, 38.0\"); }\n"
      "      }\n    }\n  }\n";
  lib.insert(close_pos, extra_cells);
  const fs::path lib_path = tmp / "du.lib";
  writeText(lib_path, lib);

  // 4a) Verify brace-depth & comment-aware Liberty scanner.
  const auto scanned = scan_liberty_dont_use_cells(std::vector<fs::path>{lib_path});
  check(scanned.dont_use_cells.count("GBUFX4") == 1 &&
            scanned.dont_use_cells.count("GDFFX2") == 1 &&
            scanned.dont_use_cells.size() == 2u,
        "scan_liberty_dont_use_cells mismatch on dont_use_cells");
  check(scanned.dont_touch_cells.count("GBUFX4") == 1 &&
            scanned.dont_touch_cells.size() == 1u,
        "scan_liberty_dont_use_cells mismatch on dont_touch_cells");
  check(scanned.dont_use_cells.count("BUFX2") == 0,
        "commented-out dont_use inside BUFX2 must not be flagged");

  // 4b) Verify MacroPlaceDBTiming::apply_liberty_dont_use + build_quad_candidate_table +
  //     project_gate_projection NEVER target GBUFX4 or GDFFX2!
  MacroPlaceDBTiming mt;
  // Cells: 0=BUFX1 (main 0, size 1, vt 0), 1=BUFX2 (main 0, size 2, vt 0),
  //        2=GBUFX4 (main 0, size 4, vt 0, dont_use+dont_touch),
  //        3=DFFX1 (main 1, size 1, vt 0), 4=DFFX2 (main 1, size 2, vt 0),
  //        5=GDFFX2 (main 1, size 2, vt 1, dont_use)
  mt.flat_libcell_names = {"BUFX1", "BUFX2", "GBUFX4", "DFFX1", "DFFX2", "GDFFX2"};
  mt.inst_cell_id.data = {0, 2, 3};  // inst 0=BUFX1, inst 1=GBUFX4 (dont_touch!), inst 2=DFFX1
  mt.inst_cell_id.shape = {3};
  mt.inst_is_sizeable.data = {true, true, true};
  mt.inst_is_sizeable.shape = {3};
  const int64_t masked = mt.apply_liberty_dont_use({lib_path});
  check(masked == 2, "expected exactly 2 Liberty dont_use cells masked");
  check(mt.flat_libcell_dont_use.data == std::vector<bool>({false, false, true, false, false, true}),
        "flat_libcell_dont_use mask mismatch");
  check(mt.inst_is_sizeable.data[0] && !mt.inst_is_sizeable.data[1] && mt.inst_is_sizeable.data[2],
        "instance with dont_touch master GBUFX4 must have inst_is_sizeable cleared");

  auto info = torch::tensor(
      {{0.0f, 0.0f, 1.0f, 0.0f},
       {1.0f, 0.0f, 2.0f, 0.0f},
       {2.0f, 0.0f, 4.0f, 0.0f},
       {3.0f, 1.0f, 1.0f, 0.0f},
       {4.0f, 1.0f, 2.0f, 0.0f},
       {5.0f, 1.0f, 2.0f, 1.0f}},
      torch::kFloat32);
  auto leakage = torch::tensor({10.0f, 20.0f, 40.0f, 15.0f, 30.0f, 50.0f}, torch::kFloat32);
  auto du_tensor = torch::tensor({false, false, true, false, false, true}, torch::kBool);

  // Without flat_libcell_dont_use, BUFX2 steps up into GBUFX4 (cell 2) and DFFX2 VT-speeds up
  // into GDFFX2 (cell 5) — proving the fail-before leak!
  const auto unguarded = build_quad_candidate_table(info, leakage, mt.flat_libcell_names);
  check(unguarded.target_cell_ids[1][kSizeUp].item<int64_t>() == 2,
        "sanity check: unguarded table should reproduce BUFX2->GBUFX4 leak");
  check(unguarded.target_cell_ids[4][kVtSpeedup].item<int64_t>() == 5,
        "sanity check: unguarded table should reproduce DFFX2->GDFFX2 leak");

  // With flat_libcell_dont_use, neither GBUFX4 nor GDFFX2 can ever appear as any target!
  const auto guarded = build_quad_candidate_table(info, leakage, mt.flat_libcell_names, du_tensor);
  check(guarded.target_cell_ids[0][kSizeUp].item<int64_t>() == 1,
        "guarded BUFX1 kSizeUp should step to legal BUFX2");
  check(guarded.target_cell_ids[1][kSizeUp].item<int64_t>() == -1,
        "guarded BUFX2 kSizeUp must NOT step into dont_use GBUFX4");
  check(guarded.target_cell_ids[3][kSizeUp].item<int64_t>() == 4,
        "guarded DFFX1 kSizeUp should step to legal DFFX2");
  check(guarded.target_cell_ids[4][kVtSpeedup].item<int64_t>() == -1,
        "guarded DFFX2 kVtSpeedup must NOT step into dont_use GDFFX2");
  for (int64_t r = 0; r < 6; ++r) {
    for (int64_t a = 0; a < 4; ++a) {
      const int64_t tgt = guarded.target_cell_ids[r][a].item<int64_t>();
      check(tgt != 2 && tgt != 5, "dont_use cell leaked into quad candidate table!");
    }
  }

  // Gate projection targeting size=4.0 on BUFX1 must project to BUFX2 (1), NOT GBUFX4 (2)!
  GateProjectionData gp_data;
  gp_data.inst_main_id = torch::tensor({0, 1}, torch::kLong);
  gp_data.inst_cell_id = torch::tensor({0, 3}, torch::kLong);
  gp_data.inst_libcell_offset = torch::tensor({0, 0}, torch::kLong);
  gp_data.inst_is_sizeable = torch::tensor({true, true}, torch::kBool);
  gp_data.inst_size_lower = torch::tensor({1.0f, 1.0f}, torch::kFloat32);
  gp_data.inst_size_upper = torch::tensor({4.0f, 2.0f}, torch::kFloat32);
  gp_data.inst_vt_mask = torch::tensor({{true, true}, {true, true}}, torch::kBool);
  gp_data.main_id_2_cell_id_start = torch::tensor({0, 3, 6}, torch::kLong);
  gp_data.flat_libcell_info = info;
  gp_data.flat_libcell_leakage = leakage;
  gp_data.flat_libcell_dont_use = du_tensor;
  auto size_var = torch::tensor({4.0f, 2.0f}, torch::kFloat32);
  auto vt_var = torch::tensor({{1.0f, 0.0f}, {0.0f, 1.0f}}, torch::kFloat32);
  const auto proj = project_gate_projection(gp_data, size_var, vt_var);
  check(proj.projected_cell_ids[0].item<int64_t>() == 1,
        "gate projection must pick legal BUFX2 (1), never dont_use GBUFX4 (2)");
  check(proj.projected_cell_ids[1].item<int64_t>() == 4,
        "gate projection must pick legal DFFX2 (4), never dont_use GDFFX2 (5)");

  // 4c) Live OpenSTA + RepairDesign: overloaded BUFX0P5 driver has BUFX1, BUFX2, and faster
  //     dont_use GBUFX4 available; verify RepairDesign upsizes only to legal masters (0 GBUFX4).
  std::string cell_lef = kOracleCellLef;
  const auto end_lib_pos = cell_lef.rfind("END LIBRARY");
  check(end_lib_pos != std::string::npos, "malformed oracle cell lef");
  const std::string extra_lef =
      "\nMACRO BUFX2\n"
      "  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;\n"
      "  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A\n"
      "  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.65 0.2 0.75 0.4 ; END END Y\n"
      "END BUFX2\n"
      "MACRO GBUFX4\n"
      "  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.900 BY 1.000 ; SYMMETRY X Y ; SITE core ;\n"
      "  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A\n"
      "  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.75 0.2 0.85 0.4 ; END END Y\n"
      "END GBUFX4\n";
  cell_lef.insert(end_lib_pos, extra_lef);
  writeText(tmp / "tech.lef", kOracleTechLef);
  writeText(tmp / "cell.lef", cell_lef);
  std::string def =
      "VERSION 5.8 ;\nDIVIDERCHAR \"/\" ;\nBUSBITCHARS \"[]\" ;\n"
      "DESIGN du_live_oracle ;\nUNITS DISTANCE MICRONS 1000 ;\n"
      "DIEAREA ( 0 0 ) ( 40000 20000 ) ;\n";
  for (int r = 0; r < 16; ++r) {
    def += "ROW ROW_" + std::to_string(r) + " core 1000 " + std::to_string(1000 + r * 1000) +
           " N DO 180 BY 1 STEP 200 0 ;\n";
  }
  def += "COMPONENTS 8 ;\n"
         "  - ff_src DFFX1 + PLACED ( 2000 2000 ) N ;\n"
         "  - u_drv BUFX0P5 + PLACED ( 6000 2000 ) N ;\n";
  for (int i = 0; i < 6; ++i) {
    def += "  - u_ld_" + std::to_string(i) + " BIGLOAD + PLACED ( " +
           std::to_string(12000 + i * 3000) + " 4000 ) N ;\n";
  }
  def += "END COMPONENTS\nPINS 2 ;\n"
         "  - clk + NET clk + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;\n"
         "  - d_in + NET d_in + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 4000 ) N ;\n"
         "END PINS\nNETS 4 ;\n"
         "  - clk ( PIN clk ) ( ff_src CK ) + USE CLOCK ;\n"
         "  - d_in ( PIN d_in ) ( ff_src D ) ;\n"
         "  - q_src ( ff_src Q ) ( u_drv A ) ;\n"
         "  - n_load ( u_drv Y )";
  for (int i = 0; i < 6; ++i) def += " ( u_ld_" + std::to_string(i) + " A )";
  def += " ;\nEND NETS\nEND DESIGN\n";
  writeText(tmp / "du.def", def);
  writeText(tmp / "du.sdc", "create_clock -name clk -period 1000 [get_ports clk]\n");

  check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
  check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
  check(ecc_placeopt_native::readDef(tmp / "du.def"), "readDef failed");

  ieco::EcoSession sess;
  check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
  ieco::OpenStaAttachConfig ocfg;
  ocfg.max_lib_paths = {lib_path.string()};
  ocfg.min_lib_paths = {lib_path.string()};
  ocfg.sdc_path = (tmp / "du.sdc").string();
  ocfg.thread_count = 1;
  check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");
  auto& dv = sess.design();
  auto& tv = sess.timing();
  ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();
  ecc_placeopt::legalizer::IncrementalAbacus abacus;
  check(abacus.init(dv), "abacus.init failed");
  const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
  RepairDesignOptions rd_opts;
  rd_opts.allow_buffering = false;
  rd_opts.respect_dont_use = true;
  rd_opts.max_passes = 2;
  const auto rd_res = runRepairDesign(sess, parasitics, scale, &abacus, rd_opts);
  check(rd_res.resized_drivers > 0u, "expected RepairDesign to upsize overloaded BUFX0P5 driver");
  for (ieco::InstId id = 0; id < dv.numInstSlots(); ++id) {
    if (!dv.isInstAlive(id)) continue;
    const auto mname = dv.masterName(dv.instMaster(id));
    check(mname != "GBUFX4" && mname != "GDFFX2",
          "live RepairDesign selected dont_use master: " + std::string(mname));
  }

  std::cout << "[PASS] Test 4 (Liberty dont_use filtering: scanner + MacroPlaceDBTiming + "
               "QuadCandidateTable + GateProjection + OpenSTA RepairDesign): 0 dont_use masters emitted\n";
  fs::remove_all(tmp);
}

}  // namespace

int main() {
  try {
    torch::set_num_threads(2);
    testOracle1InferredClockGatingHoldVsOpenSta();
    testOracle2aBidirectionalPortProtectionOffline();
    testOracle2bLiveInoutAndTristateBufferProtection();
    testOracle3StrictBufferCommitCompleteness();
    testTest4LibertyDontUseFiltering();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
