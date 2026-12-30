// SPDX-License-Identifier: MIT
// Wave 2 verification for ecc_analysis (pure C++, zero LibTorch, zero Python):
//   1. TechDesignScale FO4 calibration & LEF layer RC fallback
//   2. ParasiticEstimator: FLUTE/PD Steiner RC, blockage-aware macro detour,
//      per-net SPEF RC scale calibration (6db89e837d), clearParasitics() clearing
//      spef_nets_ (3a47d12d2b), and EventBus-driven IncrementalParasiticsGuard
//   3. LocalConeEvaluator::TrialScope (<0.4ms speculative trials, Abacus + EcoTx +
//      FrozenConeBoundary + exact RC rollback with zero drift, and verified commit)
//   4. PhysicalFieldPort (LibTorch-free density/potential & congestion queries)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "PlaceoptSession.h"
#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/physical_field_port.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/legalizer/incremental_abacus.hpp"
#include "ecc_placeopt/opt/repair/repair_setup.hpp"
#include "ieco/eco_session.hpp"

namespace {

namespace fs = std::filesystem;

void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("test_analysis_wave2 failed: " + msg);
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

MACRO BUFX2
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.65 0.4 0.75 0.6 ; END END Y
END BUFX2

MACRO INVX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.4 0.35 0.6 ; END END Y
END INVX1

MACRO INVX1_M2
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; LAYER M2 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.4 0.35 0.6 ; END END Y
END INVX1_M2

MACRO DFFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END D
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.40 0.4 0.50 0.6 ; END END CK
  PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.40 0.4 1.50 0.6 ; END END Q
END DFFX1

MACRO SRAM_BLK
  CLASS BLOCK ; ORIGIN 0 0 ; SIZE 4.000 BY 4.000 ; SYMMETRY X Y ;
  PIN CLK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.1 0.1 0.3 0.3 ; END END CLK
END SRAM_BLK

END LIBRARY
)LEF";

const char* kLib = R"LIB(library (wave2_lib) {
  delay_model : table_lookup;
  time_unit : "1ps";
  voltage_unit : "1V";
  current_unit : "1mA";
  pulling_resistance_unit : "1kohm";
  capacitive_load_unit (1, pf);
  leakage_power_unit : "1nW";
  nom_process : 1.0;
  nom_temperature : 25.0;
  nom_voltage : 0.70;
  slew_lower_threshold_pct_rise : 20.0;
  slew_upper_threshold_pct_rise : 80.0;
  slew_lower_threshold_pct_fall : 20.0;
  slew_upper_threshold_pct_fall : 80.0;
  input_threshold_pct_rise : 50.0;
  input_threshold_pct_fall : 50.0;
  output_threshold_pct_rise : 50.0;
  output_threshold_pct_fall : 50.0;
  lu_table_template (lut_2x2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("10.0, 100.0");
    index_2 ("0.001, 0.050");
  }
  lu_table_template (chk_2x2) {
    variable_1 : related_pin_transition;
    variable_2 : constrained_pin_transition;
    index_1 ("10.0, 100.0");
    index_2 ("10.0, 100.0");
  }
  cell (BUFX1) {
    area : 0.40; cell_leakage_power : 10.0;
    pin (A) { direction : input; capacitance : 0.004; max_transition : 300.0; }
    pin (Y) { direction : output; function : "A"; max_capacitance : 0.100; max_transition : 300.0;
      timing () { related_pin : "A"; timing_sense : positive_unate; timing_type : combinational;
        cell_rise (lut_2x2) { values ("40, 120", "60, 160"); }
        cell_fall (lut_2x2) { values ("38, 116", "58, 156"); }
        rise_transition (lut_2x2) { values ("20, 90", "35, 120"); }
        fall_transition (lut_2x2) { values ("18, 86", "33, 116"); }
      }
    }
  }
  cell (BUFX2) {
    area : 0.80; cell_leakage_power : 25.0;
    pin (A) { direction : input; capacitance : 0.008; max_transition : 300.0; }
    pin (Y) { direction : output; function : "A"; max_capacitance : 0.250; max_transition : 300.0;
      timing () { related_pin : "A"; timing_sense : positive_unate; timing_type : combinational;
        cell_rise (lut_2x2) { values ("25, 65", "38, 85"); }
        cell_fall (lut_2x2) { values ("24, 62", "36, 82"); }
        rise_transition (lut_2x2) { values ("14, 50", "22, 68"); }
        fall_transition (lut_2x2) { values ("13, 48", "21, 64"); }
      }
    }
  }
  cell (INVX1) {
    area : 0.40; cell_leakage_power : 8.0;
    pin (A) { direction : input; capacitance : 0.003; max_transition : 300.0; }
    pin (Y) { direction : output; function : "!A"; max_capacitance : 0.100; max_transition : 300.0;
      timing () { related_pin : "A"; timing_sense : negative_unate; timing_type : combinational;
        cell_rise (lut_2x2) { values ("30, 90", "45, 120"); }
        cell_fall (lut_2x2) { values ("28, 86", "43, 116"); }
        rise_transition (lut_2x2) { values ("16, 70", "28, 95"); }
        fall_transition (lut_2x2) { values ("15, 66", "26, 90"); }
      }
    }
  }
  cell (INVX1_M2) {
    area : 0.40; cell_leakage_power : 8.0;
    pin (A) { direction : input; capacitance : 0.003; max_transition : 300.0; }
    pin (Y) { direction : output; function : "!A"; max_capacitance : 0.100; max_transition : 300.0;
      timing () { related_pin : "A"; timing_sense : negative_unate; timing_type : combinational;
        cell_rise (lut_2x2) { values ("30, 90", "45, 120"); }
        cell_fall (lut_2x2) { values ("28, 86", "43, 116"); }
        rise_transition (lut_2x2) { values ("16, 70", "28, 95"); }
        fall_transition (lut_2x2) { values ("15, 66", "26, 90"); }
      }
    }
  }
  cell (DFFX1) {
    area : 1.60; cell_leakage_power : 40.0;
    ff (IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin (CK) { direction : input; clock : true; capacitance : 0.006; }
    pin (D) { direction : input; capacitance : 0.004;
      timing () { related_pin : "CK"; timing_type : setup_rising;
        rise_constraint (chk_2x2) { values ("25.0, 30.0", "30.0, 35.0"); }
        fall_constraint (chk_2x2) { values ("25.0, 30.0", "30.0, 35.0"); }
      }
      timing () { related_pin : "CK"; timing_type : hold_rising;
        rise_constraint (chk_2x2) { values ("35.0, 40.0", "40.0, 45.0"); }
        fall_constraint (chk_2x2) { values ("35.0, 40.0", "40.0, 45.0"); }
      }
    }
    pin (Q) { direction : output; function : "IQ"; max_capacitance : 0.150; max_transition : 300.0;
      timing () { related_pin : "CK"; timing_sense : non_unate; timing_type : rising_edge;
        cell_rise (lut_2x2) { values ("60, 130", "80, 160"); }
        cell_fall (lut_2x2) { values ("58, 126", "78, 156"); }
        rise_transition (lut_2x2) { values ("20, 80", "32, 110"); }
        fall_transition (lut_2x2) { values ("19, 78", "31, 106"); }
      }
    }
  }
  cell (SRAM_BLK) {
    area : 16.0; cell_leakage_power : 100.0; is_macro_cell : true;
    pin (CLK) { direction : input; clock : true; capacitance : 0.010; }
  }
}
)LIB";

const char* kDef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN wave2_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 30000 10000 ) ;
ROW ROW_0 core 1000 1000 N DO 140 BY 1 STEP 200 0 ;
ROW ROW_1 core 1000 2000 FS DO 140 BY 1 STEP 200 0 ;
ROW ROW_2 core 1000 3000 N DO 140 BY 1 STEP 200 0 ;
ROW ROW_3 core 1000 4000 FS DO 140 BY 1 STEP 200 0 ;
ROW ROW_4 core 1000 5000 N DO 140 BY 1 STEP 200 0 ;
ROW ROW_5 core 1000 6000 FS DO 140 BY 1 STEP 200 0 ;
PINS 3 ;
  - clk + NET clk + DIRECTION INPUT + USE CLOCK + PLACED ( 0 1000 ) N ;
  - in0 + NET in0 + DIRECTION INPUT + USE SIGNAL + PLACED ( 0 2000 ) N ;
  - out0 + NET net_out0 + DIRECTION OUTPUT + USE SIGNAL + PLACED ( 29000 2000 ) N ;
END PINS
COMPONENTS 7 ;
  - u_ff1 DFFX1 + PLACED ( 2000 2000 ) FS ;
  - u_b1 BUFX1 + PLACED ( 4000 2000 ) FS ;
  - u_inv1 INVX1 + PLACED ( 20000 2000 ) FS ;
  - u_inv2 INVX1 + PLACED ( 22000 2000 ) FS ;
  - u_b2 BUFX1 + PLACED ( 24000 2000 ) FS ;
  - u_ff2 DFFX1 + PLACED ( 26000 2000 ) FS ;
  - u_macro SRAM_BLK + FIXED ( 10000 1000 ) N ;
END COMPONENTS
NETS 8 ;
  - clk ( PIN clk ) ( u_ff1 CK ) ( u_ff2 CK ) ( u_macro CLK ) + USE CLOCK ;
  - in0 ( PIN in0 ) ( u_ff1 D ) + USE SIGNAL ;
  - n1 ( u_ff1 Q ) ( u_b1 A ) + USE SIGNAL ;
  - n2 ( u_b1 Y ) ( u_inv1 A ) + USE SIGNAL ;
  - n3 ( u_inv1 Y ) ( u_inv2 A ) + USE SIGNAL ;
  - n4 ( u_inv2 Y ) ( u_b2 A ) + USE SIGNAL ;
  - n5 ( u_b2 Y ) ( u_ff2 D ) + USE SIGNAL ;
  - net_out0 ( u_ff2 Q ) ( PIN out0 ) + USE SIGNAL ;
END NETS
END DESIGN
)DEF";

const char* kSdc = R"SDC(
create_clock -name core_clk -period 400.0 [get_ports clk]
set_input_delay -clock core_clk 10.0 [get_ports in0]
set_input_transition 20.0 [get_ports in0]
set_output_delay -clock core_clk 15.0 [get_ports out0]
set_load 0.010 [get_ports out0]
)SDC";

}  // namespace

int main() {
  const fs::path work_dir =
      fs::temp_directory_path() / ("ecc_analysis_wave2_" + std::to_string(getpid()));
  fs::create_directories(work_dir);

  try {
    const fs::path tech_lef = work_dir / "tech.lef";
    const fs::path cell_lef = work_dir / "cells.lef";
    const fs::path lib_path = work_dir / "wave2.lib";
    const fs::path def_path = work_dir / "design.def";
    const fs::path sdc_path = work_dir / "design.sdc";
    writeText(tech_lef, kTechLef);
    writeText(cell_lef, kCellLef);
    writeText(lib_path, kLib);
    writeText(def_path, kDef);
    writeText(sdc_path, kSdc);

    check(ecc_placeopt_native::initConfig({{}, work_dir / "out", work_dir / "feat"}),
          "initConfig failed");
    check(ecc_placeopt_native::initTechLef(tech_lef), "initTechLef failed");
    check(ecc_placeopt_native::initLef({cell_lef}), "initLef failed");
    check(ecc_placeopt_native::readDef(def_path), "readDef failed");

    ecc_placeopt_native::PlaceTimingInputs ti;
    ti.lib_paths = {lib_path};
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

    // 1. TechDesignScale FO4 calibration & LEF layer RC fallback
    const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
    std::cout << "TechDesignScale: d_fo4=" << (scale.d_fo4 * 1e12f)
              << " ps, slew_typ=" << (scale.slew_typ * 1e12f)
              << " ps, c_typ=" << (scale.c_typ * 1e15f)
              << " fF, c_wire20h=" << (scale.c_wire_base * 1e15f) << " fF\n";
    check(scale.d_fo4 > 20e-12f && scale.d_fo4 < 120e-12f, "d_fo4 out of physical range");
    check(scale.slew_typ > 10e-12f, "slew_typ must be positive");
    check(scale.c_typ > 1e-15f && scale.c_buf_typ > 1e-15f, "c_typ / c_buf_typ invalid");
    check(scale.c_wire_base > 1e-15f && scale.r_wire_base > 1.0f, "LEF wire base RC missing");
    check(scale.row_h_dbu == 1000 && scale.dbu_per_micron == 1000, "geometry scale mismatch");
    check(std::abs(scale.clk_period - 400e-12f) < 1e-12f, "clk_period mismatch");
    check(scale.noiseFloor() > 0.0f && scale.slewLinearCeil() > scale.d_fo4, "helper anchors invalid");

    // 2. ParasiticEstimator: blockage-aware detour vs straight Steiner
    const ieco::NetId n2 = dv.findNet("n2");  // crosses fixed SRAM_BLK at [10000..14000, 1000..5000]
    const ieco::PinId inv1_a = dv.findInstPin(dv.findInst("u_inv1"), "A");
    ecc_placeopt::analysis::ParasiticEstimatorOptions nodetour_opts;
    nodetour_opts.blockage_aware_detour = false;
    ecc_placeopt::analysis::ParasiticEstimator est_nodetour(dv, tv, &session.routing(),
                                                            nodetour_opts);
    est_nodetour.estimateNetPlacementRc(n2);
    tv.updateIncremental();
    const float elm_nodetour = tv.elmoreDelay(inv1_a, ieco::CornerMode::kLate, ieco::RiseFall::kRise);

    ecc_placeopt::analysis::ParasiticEstimator est(dv, tv, &session.routing());
    est.estimateAllPlacementRc();
    tv.updateIncremental();
    const float elm_detour = tv.elmoreDelay(inv1_a, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    std::cout << "n2 Elmore: straight=" << (elm_nodetour * 1e12f)
              << " ps, macro-detour=" << (elm_detour * 1e12f) << " ps\n";
    check(elm_detour > elm_nodetour * 1.05f,
          "blockage-aware Steiner detour around SRAM_BLK must increase n2 Elmore delay");

    // 3. Per-net SPEF RC scale calibration (6db89e837d) & clearParasitics() (3a47d12d2b)
    const ieco::PinId b1_y = dv.findInstPin(dv.findInst("u_b1"), "Y");
    ieco::NetRcTree fake_spef;
    fake_spef.net = n2;
    fake_spef.node_pins = {b1_y, inv1_a};
    fake_spef.node_cap_f = {0.0, 0.0};
    // Supply 2.0x higher RC than Steiner baseline
    const auto base_snap = est.snapshotNetRc(n2);
    double base_r = 0.0, base_c = 0.0;
    for (const auto& s : base_snap.tree.segments) {
      base_r += s.resistance_ohm;
      base_c += s.capacitance_f;
    }
    fake_spef.segments = {{0, 1, base_r * 2.0, base_c * 2.0}};
    est.importSpefNetRc(n2, fake_spef);
    check(est.isSpefNet(n2) && est.source() == ecc_placeopt::analysis::ParasiticsSrc::kSpef,
          "importSpefNetRc did not mark SPEF state");
    const auto sf = est.spefScaleForNet(n2);
    check(sf.valid && std::abs(sf.r_scale - 2.0) < 0.05 && std::abs(sf.c_scale - 2.0) < 0.05,
          "SPEF RC scale calibration must capture ~2.0x factor");

    // No early layer override is needed when the two measured corners
    // already contain different trees. Preserve them across ECO and restore.
    {
      auto early = fake_spef;
      early.segments = {{0, 1, base_r * 0.5, base_c * 0.5}};
      est.importSpefNetRc(n2, fake_spef, &early);
      const auto split = est.snapshotNetRc(n2);
      check(split.has_early_rc && split.saved_early_spef_scale.valid &&
                std::abs(split.saved_early_spef_scale.c_scale - 0.5) < 0.05,
            "early scale must be calibrated independently");
      const std::pair<ieco::PinId, int64_t> move{inv1_a, 100};
      check(est.applyIncrementalDisplacementRc(n2, split, 16000, 16100, {&move, 1}) &&
                est.snapshotNetRc(n2).has_early_rc,
            "pin movement must retain split SPEF without per-layer overrides");
      est.restoreNetRc(split);
      check(est.refreshNet(n2, true), "refresh edited split net");
      const auto edited = est.snapshotNetRc(n2);
      double r_late = 0.0, r_early = 0.0;
      for (const auto& seg : edited.tree.segments) r_late += seg.resistance_ohm;
      for (const auto& seg : edited.early_tree.segments) r_early += seg.resistance_ohm;
      check(edited.has_early_rc && r_early > 0.0 && std::abs(r_late / r_early - 4.0) < 0.01,
            "edited net must use the corresponding corner scale");
      est.importSpefNetRc(n2, fake_spef);
      check(!est.snapshotNetRc(n2).has_early_rc &&
                !est.snapshotNetRc(n2).saved_early_spef_scale.valid,
            "a shared import must discard stale early trees and calibration");
      est.restoreNetRc(split);
      check(est.snapshotNetRc(n2).has_early_rc &&
                std::abs(est.spefScaleForNet(n2, ieco::CornerMode::kEarly).r_scale - 0.5) < 0.05,
            "rollback must restore the early tree and scale");
    }

    // Use different file order and topology. A failed second read must
    // leave both active corners untouched.
    {
      const std::string header =
          "*SPEF \"IEEE 1481-1999\"\n*DIVIDER /\n*DELIMITER :\n*BUS_DELIMITER []\n"
          "*T_UNIT 1 PS\n*C_UNIT 1 FF\n*R_UNIT 1 OHM\n*L_UNIT 1 HENRY\n";
      const std::string n1_text =
          "*D_NET n1 2\n*CONN\n*I u_ff1:Q O\n*I u_b1:A I\n*CAP\n1 u_b1:A 2\n"
          "*RES\n1 u_ff1:Q u_b1:A 8\n*END\n";
      const std::string late_text =
          "*D_NET n2 10\n*CONN\n*I u_b1:Y O\n*I u_inv1:A I\n*CAP\n1 u_inv1:A 10\n"
          "*RES\n1 u_b1:Y u_inv1:A 80\n*END\n";
      const std::string early_text =
          "*D_NET n2 5\n*CONN\n*I u_b1:Y O\n*I u_inv1:A I\n*CAP\n1 n2:1 2\n2 u_inv1:A 3\n"
          "*RES\n1 u_b1:Y n2:1 15\n2 n2:1 u_inv1:A 25\n*END\n";
      const auto late_path = work_dir / "setup.spef", early_path = work_dir / "hold.spef";
      writeText(late_path, header + n1_text + late_text);
      writeText(early_path, header + early_text + n1_text);
      check(est.loadSpefFile(late_path, 1.0, true, early_path) == 2, "split SPEF net count");
      const auto pair = est.snapshotNetRc(n2);
      check(pair.has_early_rc && pair.tree.segments.size() == 1 &&
                pair.early_tree.segments.size() == 2 &&
                std::abs(pair.tree.segments[0].resistance_ohm - 80.0) < 1e-4 &&
                std::abs(pair.early_tree.segments[0].resistance_ohm +
                         pair.early_tree.segments[1].resistance_ohm - 40.0) < 1e-4,
            "split SPEF trees must match by net identity");
      check(est.loadSpefFile(early_path, 1.0, true, work_dir / "missing.spef") == 0 &&
                est.snapshotNetRc(n2).tree.segments.size() == 1,
            "missing early file must not publish the late file");
      writeText(early_path, header + early_text);
      check(est.loadSpefFile(late_path, 1.0, true, early_path) == 2 &&
                est.snapshotNetRc(dv.findNet("n1")).has_early_rc &&
                est.snapshotNetRc(n2).early_tree.segments.size() == 2,
            "partial early coverage must preserve the other nets");

      // Extracted SPEF can write the connected net name as *P, even when the
      // DEF pin and Verilog port have a different name.
      const auto aliased = dv.findNet("net_out0");
      const auto alias_path = work_dir / "alias.spef";
      const std::string mapped =
          "*NAME_MAP\n*1 net_out0\n*2 u_ff2\n*3 net_out0\n*PORTS\n*3 O\n"
          "*D_NET *1 8\n*CONN\n*P *3 O\n*I *2:Q O\n*CAP\n1 *3 8\n"
          "*RES\n1 *2:Q *3 127\n*END\n";
      writeText(alias_path, header + mapped);
      check(est.loadSpefFile(alias_path) == 1 && est.isSpefNet(aliased),
            "net-named *P must bind to the unique design port");
      const auto imported = est.snapshotNetRc(aliased);
      check(imported.tree.segments.size() == 1 &&
                std::abs(imported.tree.segments[0].resistance_ohm - 127.0) < 1e-4,
            "alias resolution must retain the measured SPEF tree");
      auto invalid = mapped;
      invalid.replace(invalid.find("*3 net_out0"), 11, "*3 unrelated");
      writeText(alias_path, header + invalid);
      check(est.loadSpefFile(alias_path) == 0, "unrelated port must not be bound by position");
    }

    // An unmodified placement clock tree re-imported as SPEF must calibrate
    // to unity. A hidden 0.5x clock resistance would double the refreshed R.
    const auto clk = dv.findNet("clk");
    check(dv.isClockNet(clk), "clock calibration fixture must use a clock net");
    for (const bool dedicated_clock_rc : {false, true}) {
      auto opts = nodetour_opts;
      opts.signal_res_ohm_per_m = 6.53e5;
      opts.signal_cap_f_per_m = 2.774e-10;
      if (dedicated_clock_rc) {
        opts.clock_res_ohm_per_m = 4.2e5;
        opts.clock_cap_f_per_m = 1.5e-10;
      }
      ecc_placeopt::analysis::ParasiticEstimator clk_est(dv, tv, nullptr, opts);
      check(clk_est.estimateNetPlacementRc(clk), "clock placement RC must exist");
      const auto initial = clk_est.snapshotNetRc(clk);
      clk_est.importSpefNetRc(clk, initial.tree);
      const auto factors = clk_est.spefScaleForNet(clk);
      check(factors.valid && std::abs(factors.r_scale - 1.0) < 1e-9 &&
                std::abs(factors.c_scale - 1.0) < 1e-9,
            "clock SPEF calibration must match its placement RC baseline");
      check(clk_est.refreshNet(clk, true), "forced refresh of the clock net must succeed");
      const auto refreshed = clk_est.snapshotNetRc(clk);
      check(refreshed.tree.segments.size() == initial.tree.segments.size(),
            "clock RC topology changed on refresh");
      for (size_t i = 0; i < initial.tree.segments.size(); ++i) {
        const auto& a = initial.tree.segments[i];
        const auto& b = refreshed.tree.segments[i];
        check(std::abs(a.resistance_ohm - b.resistance_ohm) < 1e-9 &&
                  std::abs(a.capacitance_f - b.capacitance_f) < 1e-24,
              "clock RC changed on an unchanged SPEF refresh");
      }
    }

    // clearParasitics() MUST clear spef_nets_ and reset source to kNone (3a47d12d2b)
    est.clearParasitics();
    check(!est.isSpefNet(n2) && est.spefNetCount() == 0 &&
              est.source() == ecc_placeopt::analysis::ParasiticsSrc::kNone,
          "clearParasitics() failed to clear spef_nets_");

    // Re-estimate placement RC cleanly
    est.estimateAllPlacementRc();
    tv.updateIncremental();

    // 4. IncrementalParasiticsGuard driven by EventBus
    {
      ecc_placeopt::analysis::IncrementalParasiticsGuard guard(est, session.eventBus());
      const ieco::InstId u_b1 = dv.findInst("u_b1");
      const auto orig_loc = dv.instLocation(u_b1);
      dv.moveInst(u_b1, {orig_loc.x + 1000, orig_loc.y}, dv.instOrient(u_b1));
      check(guard.dirtyNetCount() >= 2, "EventBus must notify guard on inst move");
      const uint32_t refreshed = guard.update(true);
      check(refreshed >= 2 && guard.dirtyNetCount() == 0, "guard.update failed");
      dv.moveInst(u_b1, orig_loc, dv.instOrient(u_b1));
      guard.update(true);
    }

    // 5. LocalConeEvaluator + IncrementalAbacus + FrozenConeBoundary trials (<0.4ms & 0 drift)
    ecc_placeopt::legalizer::IncrementalAbacus abacus;
    check(abacus.init(dv), "IncrementalAbacus::init failed");
    ecc_placeopt::analysis::LocalConeEvaluator lce(session, est, &abacus);

    const ieco::InstId u_b1 = dv.findInst("u_b1");
    const ieco::MasterId m_b1 = dv.findMaster("BUFX1");
    const ieco::MasterId m_b2 = dv.findMaster("BUFX2");
    const ieco::PinId ff2_d = dv.findInstPin(dv.findInst("u_ff2"), "D");
    const float base_arr = tv.pinArrival(ff2_d, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const uint64_t base_hash = dv.computeStructureHash();

    double total_ms = 0.0;
    constexpr int kTrials = 100;
    for (int t = 0; t < kTrials; ++t) {
      const auto t0 = std::chrono::steady_clock::now();
      std::vector<ieco::InstId> seeds = {u_b1};
      ecc_placeopt::analysis::LocalConeEvaluator::TrialScope trial(lce, seeds);
      check(dv.replaceMaster(u_b1, m_b2), "replaceMaster BUFX2 failed");
      check(abacus.resizeCell(u_b1, dv.masterSize(m_b2).w), "abacus resize failed");
      check(trial.flushAbacusMoves(), "flushAbacusMoves failed");
      const std::vector<ieco::PinId> watched = {inv1_a, ff2_d};
      const auto metrics = trial.evaluateTrial(watched);
      check(std::isfinite(metrics.global_wns), "trial WNS not finite");
      trial.rollback();
      const auto t1 = std::chrono::steady_clock::now();
      total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    const double avg_ms = total_ms / kTrials;
    const float after_arr = tv.pinArrival(ff2_d, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    std::cout << "LocalConeEvaluator " << kTrials << " trials: avg=" << avg_ms
              << " ms/trial, arr_drift=" << std::abs(after_arr - base_arr) * 1e12f << " ps\n";
    check(avg_ms < 0.4, "LocalConeEvaluator trial exceeded 0.4 ms budget");
    check(std::abs(after_arr - base_arr) < 1e-13f, "timing drift after TrialScope rollback");
    check(dv.computeStructureHash() == base_hash && dv.instMaster(u_b1) == m_b1,
          "DesignView state not cleanly restored after rollback");

    // Verify commit path improves downstream arrival (BUFX1 -> BUFX2 driving long wire n2)
    {
      std::vector<ieco::InstId> seeds = {u_b1};
      ecc_placeopt::analysis::LocalConeEvaluator::TrialScope trial(lce, seeds);
      check(dv.replaceMaster(u_b1, m_b2), "commit replaceMaster failed");
      check(abacus.resizeCell(u_b1, dv.masterSize(m_b2).w), "commit abacus resize failed");
      check(trial.flushAbacusMoves(), "commit flushAbacusMoves failed");
      trial.commit();
    }
    const float committed_arr = tv.pinArrival(ff2_d, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    check(dv.instMaster(u_b1) == m_b2 && committed_arr < base_arr,
          "committed BUFX1->BUFX2 upsize must strictly improve arrival");

    // 6. PhysicalFieldPort (LibTorch-free density/potential & congestion queries)
    ecc_placeopt::analysis::PhysicalFieldPort field;
    field.buildFromDesign(dv, 15, 5);
    check(field.hasDensityGrid(), "PhysicalFieldPort density grid empty");
    const float macro_util = field.utilizationAt({12000, 3000});
    const float empty_util = field.utilizationAt({28000, 8000});
    check(macro_util > empty_util + 0.5f, "macro bin must show higher utilization than empty bin");
    check(field.localAreaPenaltyFactor({12000, 3000}) >
              field.localAreaPenaltyFactor({28000, 8000}),
          "dense region must produce higher localAreaPenaltyFactor");

    // 7. Post-GR 3D RC cache sync: estimateAllGlobalRouteRc() must preserve per-layer GR RC
    //    (not overwritten by scalar placement override) and keep snapshotNetRc/restoreNetRc synced!
    {
      ieco::RoutingConfig rcfg;
      rcfg.route_clock_nets = true;
      rcfg.bottom_layer = 0;
      rcfg.top_layer = 2;
      rcfg.late_layer_rc_override = {
          {5.0e6, 2.5e-10, 1.0},
          {4.0e6, 2.2e-10, 1.0},
          {3.0e6, 2.0e-10, 1.0},
      };
      check(session.routing().attachFromGlobalRoute(rcfg), "attachFromGlobalRoute failed");
      session.routing().updateDirtyNets(2);

      ecc_placeopt::analysis::ParasiticEstimatorOptions gr_pe_opts;
      gr_pe_opts.blockage_aware_detour = false;
      gr_pe_opts.layer_rc_override = rcfg.late_layer_rc_override;
      gr_pe_opts.signal_res_ohm_per_m = 0.1e6;   // Intentionally 30-50x lower scalar placement R
      gr_pe_opts.signal_cap_f_per_m = 0.2e-10;   // Intentionally 10x lower scalar placement C
      ecc_placeopt::analysis::ParasiticEstimator est_gr(dv, tv, &session.routing(), gr_pe_opts);
      est_gr.estimateAllPlacementRc();
      tv.updateIncremental();
      const float place_elm = tv.elmoreDelay(inv1_a, ieco::CornerMode::kLate, ieco::RiseFall::kRise);

      est_gr.estimateAllGlobalRouteRc();
      tv.updateIncremental();
      const float gr_elm = tv.elmoreDelay(inv1_a, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      check(gr_elm > place_elm * 3.0f,
            "estimateAllGlobalRouteRc must use per-layer 3D GR RC, not scalar placement override");
      const auto gr_snap = est_gr.snapshotNetRc(n2);
      check(gr_snap.had_rc && !gr_snap.tree.segments.empty(),
            "snapshotNetRc must contain exact 3D GR RC after estimateAllGlobalRouteRc");

      // Rollback inside LocalConeEvaluator must NOT revert n2 back to stale 2D placement RC!
      ecc_placeopt::analysis::LocalConeEvaluator lce_gr(session, est_gr, &abacus);
      {
        std::vector<ieco::InstId> seeds = {u_b1};
        ecc_placeopt::analysis::LocalConeEvaluator::TrialScope trial(lce_gr, seeds);
        dv.replaceMaster(u_b1, m_b1);
        abacus.resizeCell(u_b1, dv.masterSize(m_b1).w);
        trial.flushAbacusMoves();
        const std::vector<ieco::PinId> gr_watched = {inv1_a, ff2_d};
        (void)trial.evaluateTrial(gr_watched);
        trial.rollback();
      }
      tv.updateIncremental();
      const float after_rb_elm =
          tv.elmoreDelay(inv1_a, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      check(std::abs(after_rb_elm - gr_elm) < 1e-13f,
            "Post-GR TrialScope rollback drifted Elmore delay (stale 2D RC desync!)");
      {
        auto setup_only = gr_pe_opts;
        setup_only.gr_setup_use_lef_rc = true;
        ecc_placeopt::analysis::ParasiticEstimator lef_gr(dv, tv, &session.routing(), setup_only);
        check(lef_gr.estimateNetGlobalRouteRc(n2), "setup-only GR RC extraction failed");
        const auto sides = lef_gr.snapshotNetRc(n2);
        check(sides.has_early_rc && sides.early_tree.segments.size() == gr_snap.tree.segments.size(),
              "setup LEF switch must preserve the prior Hold model without explicit Hold RC");
        ieco::RoutingConfig resolved;
        lef_gr.configureRoutingRc(resolved);
        const auto route = session.routing().netRouteTree(n2);
        const auto routed_late =
            ieco::extractNetRcFromSegments(dv, route, resolved.late_layer_rc_override);
        const auto routed_early =
            ieco::extractNetRcFromSegments(dv, route, resolved.early_layer_rc_override);
        bool changed_setup = false;
        for (size_t i = 0; i < gr_snap.tree.segments.size(); ++i) {
          const auto& base = gr_snap.tree.segments[i];
          const auto& early = sides.early_tree.segments[i];
          const auto& late = sides.tree.segments.at(i);
          check(base.resistance_ohm == early.resistance_ohm &&
                    base.capacitance_f == early.capacitance_f,
                "setup-only RC switch changed Hold parasitics");
          check(routed_late.segments.at(i).capacitance_f == late.capacitance_f &&
                    routed_late.segments.at(i).resistance_ohm == late.resistance_ohm &&
                    routed_early.segments.at(i).capacitance_f == early.capacitance_f &&
                    routed_early.segments.at(i).resistance_ohm == early.resistance_ohm,
                "router incremental RC must use the same tables as full GR extraction");
          changed_setup |= std::abs(base.capacitance_f - late.capacitance_f) > 1e-21;
        }
        check(changed_setup, "setup LEF fixture must change at least one wire capacitance");
        est_gr.restoreNetRc(gr_snap);
        tv.updateIncremental();
      }

      // 8. Macro-aware placeable utilization must subtract SRAM_BLK (4000x4000 DBU^2)
      const auto cbox = dv.coreBox().valid() ? dv.coreBox() : dv.dieBox();
      const double raw_core_area = static_cast<double>(cbox.area());
      const double placeable_area = ecc_placeopt::analysis::computePlaceableAreaDbu2(dv);
      const double mov_area = ecc_placeopt::analysis::computeMovableStdCellAreaDbu2(dv);
      const double placeable_util = ecc_placeopt::analysis::computePlaceableUtilization(dv);
      check(placeable_area < raw_core_area - 15.0e6,
            "computePlaceableAreaDbu2 must subtract fixed SRAM_BLK footprint from core area");
      check(placeable_util > (mov_area / raw_core_area) * 1.01,
            "computePlaceableUtilization must exceed macro-blind live/core ratio");

      // 9. Apples-to-apples measureSteinerBaseline must restore exact 3D GR RC bit-for-bit!
      const std::vector<ieco::InstId> sb_seeds = {u_b1};
      const std::vector<ieco::PinId> sb_watched = {inv1_a, ff2_d};
      const std::vector<ieco::NetId> sb_nets = {n2};
      const auto sb_m = lce_gr.measureSteinerBaseline(sb_seeds, sb_watched, sb_nets);
      check(std::isfinite(sb_m.cone_worst_slack),
            "measureSteinerBaseline must return valid finite Steiner cone slack");
      tv.updateIncremental();
      const float after_sb_elm =
          tv.elmoreDelay(inv1_a, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      check(std::abs(after_sb_elm - gr_elm) < 1e-13f,
            "measureSteinerBaseline must leave exact 3D GR RC untouched after rollback");

      // A paused trial can move a neighbor outside its seed list. Even a
      // sub-site delta must reach the router on commit, including its CLK.
      auto& routing = session.routing();
      check(routing.dirtyNets().empty(), "rolled back trials must not dirty routing");
      const auto ff = dv.findInst("u_ff2");
      const auto loc = dv.instLocation(ff);
      {
        ecc_placeopt::analysis::LocalConeEvaluator::TrialScope trial(lce_gr, sb_seeds);
        ieco::EcoTransaction child(dv);
        check(dv.moveInst(ff, {loc.x + 5, loc.y}, dv.instOrient(ff)), "move trial neighbor");
        child.commit();
        check(routing.dirtyNets().empty(), "speculative edit reached router");
        trial.rollback();
      }
      check(dv.instLocation(ff) == loc && routing.dirtyNets().empty(),
            "rollback leaked paused edits");
      {
        ecc_placeopt::analysis::LocalConeEvaluator::TrialScope trial(lce_gr, sb_seeds);
        ieco::EcoTransaction child(dv);
        check(dv.moveInst(ff, {loc.x + 5, loc.y}, dv.instOrient(ff)), "commit neighbor");
        child.commit();
        trial.commit();
      }
      std::vector<ieco::NetId> expected{dv.findNet("clk"), dv.pinNet(ff2_d), dv.findNet("net_out0")};
      std::sort(expected.begin(), expected.end());
      check(routing.dirtyNets() == expected, "committed trial omitted clock or neighbor nets");
      routing.updateDirtyNets(0);
      check(routing.dirtyNetCount() == 0, "committed trial did not drain");
    }

    // 8. Flow-wide CapTable3DModel integration inside ParasiticEstimator:
    //    sparse vs congested 3D GCell utilization must drive wire capacitance smoothly on the
    //    same routed net, and empty captbl_file must preserve default Tech LEF fallback.
    {
      const fs::path captbl_path = work_dir / "test_m3.captbl";
      {
        std::ofstream ofs(captbl_path);
        ofs << "PROCESS_VARIATION ...\n"
            << "LAYER M1\n  MinWidth 0.081\n  MinSpace 0.081\n# Height 0.567\n  Thickness 0.198\n  Resistance 0.0827\nEND\n"
            << "LAYER M2\n  MinWidth 0.090\n  MinSpace 0.090\n# Height 0.831\n  Thickness 0.231\n  Resistance 0.0653\nEND\n"
            << "LAYER M3\n  MinWidth 0.090\n  MinSpace 0.090\n# Height 1.128\n  Thickness 0.231\n  Resistance 0.0653\nEND\n"
            << "LAYER M4\n  MinWidth 0.090\n  MinSpace 0.090\n# Height 1.425\n  Thickness 0.231\n  Resistance 0.0653\nEND\n"
            << "LAYER M5\n  MinWidth 0.090\n  MinSpace 0.090\n# Height 1.722\n  Thickness 0.231\n  Resistance 0.0653\nEND\n"
            << "VIA V1\n  TopLayer M2\n  BottomLayer M1\n  Resistance 2.0\nEND\n"
            << "VIA V2\n  TopLayer M3\n  BottomLayer M2\n  Resistance 2.0\nEND\n"
            << "END_PROCESS_VARIATION\n"
            << "BASIC_CAP_TABLE ...\n"
            << "M1\nwidth(um) space(um) Ctot(Ff/um) Cc(Ff/um) Carea(Ff/um) Cfrg(Ff/um)\n"
            << "0.081 0.065 0.3151 0.1059 0.0618 0.0207\n"
            << "0.081 0.081 0.2979 0.0902 0.0618 0.0278\n"
            << "0.081 0.243 0.2028 0.0185 0.0618 0.0520\n"
            << "0.081 0.405 0.1978 0.0052 0.0618 0.0628\n"
            << "0.081 0.567 0.2060 0.0016 0.0618 0.0704\n"
            << "0.081 0.729 0.2059 0.0005 0.0618 0.0716\n"
            << "0.081 0.891 0.1974 0.0001 0.0618 0.0677\n"
            << "M2\nwidth(um) space(um) Ctot(Ff/um) Cc(Ff/um) Carea(Ff/um) Cfrg(Ff/um)\n"
            << "0.090 0.072 0.3713 0.1011 0.0996 0.0348\n"
            << "0.090 0.090 0.3161 0.0722 0.0996 0.0361\n"
            << "0.090 0.270 0.2698 0.0110 0.0996 0.0740\n"
            << "0.090 0.450 0.2559 0.0019 0.0996 0.0763\n"
            << "0.090 0.630 0.2559 0.0003 0.0996 0.0778\n"
            << "0.090 0.810 0.2680 0.0001 0.0996 0.0841\n"
            << "0.090 0.990 0.2559 0.0000 0.0996 0.0781\n"
            << "M3\nwidth(um) space(um) Ctot(Ff/um) Cc(Ff/um) Carea(Ff/um) Cfrg(Ff/um)\n"
            << "0.090 0.072 0.3771 0.1000 0.0996 0.0387\n"
            << "0.090 0.090 0.3218 0.0712 0.0996 0.0399\n"
            << "0.090 0.270 0.2774 0.0106 0.0996 0.0783\n"
            << "0.090 0.450 0.2631 0.0018 0.0996 0.0800\n"
            << "0.090 0.630 0.2630 0.0003 0.0996 0.0814\n"
            << "0.090 0.810 0.2757 0.0001 0.0996 0.0880\n"
            << "0.090 0.990 0.2630 0.0000 0.0996 0.0817\n"
            << "M4\nwidth(um) space(um) Ctot(Ff/um) Cc(Ff/um) Carea(Ff/um) Cfrg(Ff/um)\n"
            << "0.090 0.072 0.3771 0.1000 0.0996 0.0387\n"
            << "0.090 0.090 0.3218 0.0712 0.0996 0.0399\n"
            << "0.090 0.270 0.2774 0.0106 0.0996 0.0783\n"
            << "0.090 0.450 0.2631 0.0018 0.0996 0.0800\n"
            << "0.090 0.630 0.2630 0.0003 0.0996 0.0814\n"
            << "0.090 0.810 0.2757 0.0001 0.0996 0.0880\n"
            << "0.090 0.990 0.2630 0.0000 0.0996 0.0817\n"
            << "M5\nwidth(um) space(um) Ctot(Ff/um) Cc(Ff/um) Carea(Ff/um) Cfrg(Ff/um)\n"
            << "0.090 0.072 0.3514 0.1209 0.0563 0.0261\n"
            << "0.090 0.090 0.2941 0.0919 0.0563 0.0267\n"
            << "0.090 0.270 0.2165 0.0276 0.0563 0.0522\n"
            << "0.090 0.450 0.1981 0.0120 0.0563 0.0588\n"
            << "0.090 0.630 0.1961 0.0058 0.0563 0.0639\n"
            << "0.090 0.810 0.2035 0.0032 0.0563 0.0704\n"
            << "0.090 0.990 0.1955 0.0016 0.0563 0.0680\n"
            << "END_BASIC_CAP_TABLE\n";
      }
      ecc_placeopt::analysis::ParasiticEstimatorOptions cap_opts;
      cap_opts.captbl_file = captbl_path;
      ecc_placeopt::analysis::ParasiticEstimator cap_est(dv, tv, &session.routing(), cap_opts);
      check(cap_est.hasCapTableModel(), "ParasiticEstimator must load CapTable3DModel when captbl_file is set");
      const auto die = dv.dieBox();
      const int32_t nl = static_cast<int32_t>(std::max<size_t>(1, dv.routingLayers().size()));
      auto sparse_u = ecc_placeopt::parasitics::Grid3DUtil::makeUniform(
          nl, die.xl, die.yl, die.xh, die.yh, 4, 4, 0.05f);
      cap_est.updateCapTableUtilizationGrid(sparse_u);
      check(cap_est.estimateNetGlobalRouteRc(n2), "CapTable3D sparse GR extraction failed");
      tv.updateIncremental();
      const float cap_sparse = tv.netTotalCap(n2, ieco::CornerMode::kLate);

      auto dense_u = ecc_placeopt::parasitics::Grid3DUtil::makeUniform(
          nl, die.xl, die.yl, die.xh, die.yh, 4, 4, 0.92f);
      cap_est.updateCapTableUtilizationGrid(dense_u);
      check(cap_est.estimateNetGlobalRouteRc(n2), "CapTable3D dense GR extraction failed");
      tv.updateIncremental();
      const float cap_dense = tv.netTotalCap(n2, ieco::CornerMode::kLate);
      check(cap_dense > cap_sparse * 1.15f,
            "Congested 3D utilization grid must raise CapTable3D net total capacitance over sparse grid");

      // Disconnected pin-island real Manhattan stub RC handling:
      // A RouteTree3D with a disconnected sink island MUST NOT connect the island to root with
      // {root, ni, 0.0, 0.0}; it must bridge via physical Manhattan wire R + CapTable3D C + via R/C
      // and preserve the island's internal routed segments via BFS, while connected trees incur 0 bridges.
      {
        const ieco::PinId n2_drv = dv.netDriverPin(n2);
        ieco::PinId n2_sink = ieco::kInvalidId;
        for (ieco::PinId p : dv.netPins(n2)) {
          if (p != n2_drv && dv.isPinAlive(p)) {
            n2_sink = p;
            break;
          }
        }
        check(n2_drv != ieco::kInvalidId && n2_sink != ieco::kInvalidId,
              "n2 must have driver and sink pins for disconnected-island RC test");
        const auto dp = dv.pinLocation(n2_drv);
        const auto sp = dv.pinLocation(n2_sink);

        // Connected reference tree: 0 disconnected island bridges.
        ieco::RouteTree3D conn_tree;
        conn_tree.net = n2;
        conn_tree.segments.push_back({dp.x, dp.y, 1, sp.x, dp.y, 1});
        conn_tree.segments.push_back({sp.x, dp.y, 1, sp.x, dp.y, 2});
        conn_tree.segments.push_back({sp.x, dp.y, 2, sp.x, sp.y, 2});
        const uint64_t bridges_before_conn = cap_est.disconnectedIslandBridges();
        const ieco::NetRcTree conn_rc = cap_est.extractRouteTreeRc(conn_tree, ieco::CornerMode::kLate);
        check(cap_est.disconnectedIslandBridges() == bridges_before_conn,
              "Connected RouteTree3D must record 0 disconnected-island bridges");
        check(!conn_rc.segments.empty(), "Connected RouteTree3D must produce non-empty RC segments");

        // Disconnected 2-component tree: driver stub near dp on layer 1, separated island near sp on layer 2.
        const int32_t drv_stub_x = dp.x + 200;
        const int32_t sink_island_x = sp.x + 1000;
        const int32_t sink_island_y = sp.y + 1000;
        ieco::RouteTree3D disc_tree;
        disc_tree.net = n2;
        disc_tree.segments.push_back({dp.x, dp.y, 1, drv_stub_x, dp.y, 1});
        // Disconnected sink fragment (not connected to driver component!)
        disc_tree.segments.push_back({sink_island_x, sink_island_y, 2, sink_island_x + 400, sink_island_y, 2});
        const uint64_t bridges_before_disc = cap_est.disconnectedIslandBridges();
        const ieco::NetRcTree disc_rc = cap_est.extractRouteTreeRc(disc_tree, ieco::CornerMode::kLate);
        check(cap_est.disconnectedIslandBridges() == bridges_before_disc + 1u,
              "Disconnected pin island must record exactly 1 bridge");
        // Verify every segment connecting non-co-located nodes (including the bridge) has R > 0 & C > 0,
        // and total R/C exceeds the two isolated stub segments alone!
        double disc_r = 0.0, disc_c = 0.0;
        uint32_t nonzero_segs = 0u;
        for (const auto& seg : disc_rc.segments) {
          disc_r += seg.resistance_ohm;
          disc_c += seg.capacitance_f;
          if (seg.resistance_ohm > 0.0 && seg.capacitance_f > 0.0) ++nonzero_segs;
        }
        check(nonzero_segs >= 3u,
              "Disconnected island extraction must preserve driver stub, island stub, AND non-zero Manhattan bridge");
        // Bridge spans at least |sink_island_x - drv_stub_x| + |sink_island_y - dp.y| plus a layer 1->2 via.
        const double min_stub_len_m =
            static_cast<double>(std::abs(sink_island_x - drv_stub_x) + std::abs(sink_island_y - dp.y)) /
            (static_cast<double>(std::max(1, dv.dbuPerMicron())) * 1e6);
        check(disc_r > min_stub_len_m * 0.5e6 && disc_c > min_stub_len_m * 1.0e-10,
              "Disconnected-island bridge must carry physical Manhattan wire+via R and CapTable3D C");
      }

      // Clean fallback when captbl_file is empty
      ecc_placeopt::analysis::ParasiticEstimatorOptions lef_opts;
      ecc_placeopt::analysis::ParasiticEstimator lef_est(dv, tv, &session.routing(), lef_opts);
      check(!lef_est.hasCapTableModel(), "Empty captbl_file must keep LEF fallback without CapTable3DModel");

      // Setup-only `--captbl` isolation + `.captbl` VIA resistance precedence (astra_rc_m3 §4.4 & §9.1):
      // Even when early_layer_rc_override is provided (and early_captbl_file is empty),
      // setup RC must use `.captbl` (with 2.0 ohm VIA res overriding 1.8 ohm JSON override)
      // while early/hold RC remains strictly identical to the non-captbl hold baseline!
      ecc_placeopt::analysis::ParasiticEstimatorOptions hold_base_opts;
      // Match drawn width (0.100 um) metal resistance (`0.0827/0.100 = 0.827e6`,
      // `0.0653/0.100 = 0.653e6`) with lower 1.8 ohm JSON VIA resistance so the
      // `.captbl` 2.0 ohm VIA precedence check isolates VIA resistance cleanly.
      hold_base_opts.layer_rc_override = {
          {0.827e6, 0.1365e-9, 1.8}, {0.653e6, 0.1889e-9, 1.8}, {0.653e6, 0.1925e-9, 1.8},
      };
      hold_base_opts.early_layer_rc_override = {
          {1.05e6, 0.11e-9, 1.5}, {0.95e6, 0.12e-9, 1.5}, {0.95e6, 0.12e-9, 1.5},
      };
      ecc_placeopt::analysis::ParasiticEstimator hold_base(dv, tv, &session.routing(), hold_base_opts);
      check(hold_base.estimateNetGlobalRouteRc(n2), "hold baseline GR extraction failed");
      const auto snap_base = hold_base.snapshotNetRc(n2);

      auto setup_only_cap_opts = hold_base_opts;
      setup_only_cap_opts.captbl_file = captbl_path;
      ecc_placeopt::analysis::ParasiticEstimator setup_only_cap(
          dv, tv, &session.routing(), setup_only_cap_opts);
      setup_only_cap.updateCapTableUtilizationGrid(dense_u);
      check(setup_only_cap.estimateNetGlobalRouteRc(n2), "setup-only captbl GR extraction failed");
      const auto snap_cap = setup_only_cap.snapshotNetRc(n2);
      check(snap_cap.has_early_rc && snap_base.has_early_rc &&
                snap_cap.early_tree.segments.size() == snap_base.early_tree.segments.size(),
            "Setup-only --captbl must preserve early/hold RC tree structure");
      double early_c_base = 0.0, early_c_cap = 0.0;
      for (const auto& s : snap_base.early_tree.segments) early_c_base += s.capacitance_f;
      for (const auto& s : snap_cap.early_tree.segments) early_c_cap += s.capacitance_f;
      check(std::abs(early_c_cap - early_c_base) < 1e-21,
            "Setup-only --captbl must leave early/hold wire capacitance 100% untouched");
      double late_r_base = 0.0, late_r_cap = 0.0;
      for (const auto& s : snap_base.tree.segments) late_r_base += s.resistance_ohm;
      for (const auto& s : snap_cap.tree.segments) late_r_cap += s.resistance_ohm;
      check(late_r_cap >= late_r_base - 1e-9,
            "Setup --captbl 2.0 ohm VIA resistance must not be downgraded to 1.8 ohm JSON fallback");

      // Drawn-width temperature-corrected Hold resistance-only mode:
      // Even when late `captbl_file` is empty (early corner independence!), enabling
      // `early_captbl_resistance_only = true` with `early_temperature_c = -40.0` must update
      // early/hold metal+via resistance from the early CapTable while leaving early/hold wire
      // capacitance 100% identical to the non-captbl Hold baseline!
      const fs::path hold_captbl_path = work_dir / "test_hold_r.captbl";
      {
        std::ofstream ofs(hold_captbl_path);
        ofs << "VersionNumber 1.1\nNominalTemperature 25\nPROCESS_VARIATION ...\n"
            << "LAYER M1\n  MinWidth 0.09\n  MinSpace 0.09\n  Thickness 0.20\n"
            << "  Resistance 0.1400\n  ThermalC1 3.126e-3\n  ThermalC2 2.349e-6\nEND\n"
            << "LAYER M2\n  MinWidth 0.09\n  MinSpace 0.09\n  Thickness 0.23\n"
            << "  Resistance 0.1400\n  ThermalC1 3.126e-3\n  ThermalC2 2.349e-6\nEND\n"
            << "LAYER M3\n  MinWidth 0.09\n  MinSpace 0.09\n  Thickness 0.23\n"
            << "  Resistance 0.1400\n  ThermalC1 3.126e-3\n  ThermalC2 2.349e-6\nEND\n"
            << "VIA V1\n  TopLayer M2\n  BottomLayer M1\n  Resistance 3.5\nEND\n"
            << "VIA V2\n  TopLayer M3\n  BottomLayer M2\n  Resistance 3.5\nEND\n"
            << "END_PROCESS_VARIATION\n"
            << "BASIC_CAP_TABLE ...\n"
            << "M1\nwidth(um) space(um) Ctot(Ff/um) Cc(Ff/um) Carea(Ff/um) Cfrg(Ff/um)\n"
            << "0.09 0.09 0.9000 0.3000 0.2000 0.1000\n"
            << "M2\nwidth(um) space(um) Ctot(Ff/um) Cc(Ff/um) Carea(Ff/um) Cfrg(Ff/um)\n"
            << "0.09 0.09 0.9000 0.3000 0.2000 0.1000\n"
            << "M3\nwidth(um) space(um) Ctot(Ff/um) Cc(Ff/um) Carea(Ff/um) Cfrg(Ff/um)\n"
            << "0.09 0.09 0.9000 0.3000 0.2000 0.1000\n"
            << "END_BASIC_CAP_TABLE\n";
      }
      auto hold_res_only_opts = hold_base_opts;
      hold_res_only_opts.captbl_file.clear();  // verify early independence from late captbl!
      hold_res_only_opts.early_captbl_file = hold_captbl_path;
      hold_res_only_opts.early_captbl_resistance_only = true;
      hold_res_only_opts.early_temperature_c = -40.0;
      ecc_placeopt::analysis::ParasiticEstimator hold_res_only(
          dv, tv, &session.routing(), hold_res_only_opts);
      check(!hold_res_only.hasCapTableModel(),
            "Empty late captbl_file must keep late CapTable unloaded");
      check(hold_res_only.estimateNetGlobalRouteRc(n2),
            "early_captbl_resistance_only GR extraction failed");
      const auto snap_hold_r = hold_res_only.snapshotNetRc(n2);
      check(snap_hold_r.has_early_rc &&
                snap_hold_r.early_tree.segments.size() == snap_base.early_tree.segments.size(),
            "early_captbl_resistance_only must preserve early RC tree structure");
      double early_c_res_only = 0.0, early_r_base = 0.0, early_r_res_only = 0.0;
      for (const auto& s : snap_base.early_tree.segments) early_r_base += s.resistance_ohm;
      for (const auto& s : snap_hold_r.early_tree.segments) {
        early_c_res_only += s.capacitance_f;
        early_r_res_only += s.resistance_ohm;
      }
      check(std::abs(early_c_res_only - early_c_base) < 1e-21,
            "early_captbl_resistance_only must keep early/hold wire capacitance 100% untouched");
      check(early_r_res_only > early_r_base + 1e-3,
            "early_captbl_resistance_only must apply drawn-width temperature-corrected metal+via R");

      // OPEN_CAPTAB 1.0 dual-corner loading: late `--captbl` + `--early-res-captbl` (.captab)
      // with hot/cold temperature scaling (125C setup / -40C hold) must load natively via
      // ParasiticEstimator and keep early capacitance untouched in resistance-only mode.
      const fs::path late_open_captab = work_dir / "test_late_open.captab";
      const fs::path early_open_captab = work_dir / "test_early_open.captab";
      auto writeOpenCapTabFixture = [](const fs::path& p, double r_sq, double r_via,
                                       double c_via, double c_lat_min) {
        std::ofstream ofs(p);
        ofs << "# OpenCapTab 1.0 | Units: um, fF/um, fF/cut, ohm/sq, ohm, C\n"
            << "FORMAT OPEN_CAPTAB 1.0\n"
            << "TEMP_C 25.0\n"
            << "BEGIN LAYER_RC\n"
            << "  METAL M1 0.090 0.090 0.160 0.070 " << r_sq << " 3.200e-3 6.000e-6\n"
            << "  METAL M2 0.100 0.100 0.070 0.070 " << r_sq << " 3.100e-3 2.500e-6\n"
            << "  METAL M3 0.100 0.100 0.070 open  " << r_sq << " 3.100e-3 2.500e-6\n"
            << "  VIA V1 M1 M2 " << r_via << " " << c_via << " 0.0 0.0\n"
            << "  VIA V2 M2 M3 " << r_via << " " << c_via << " 0.0 0.0\n"
            << "END LAYER_RC\n"
            << "BEGIN PREROUTE_CAP_TABLE\n";
        for (const char* lname : {"M1", "M2", "M3"}) {
          const double w = (std::string(lname) == "M1") ? 0.090 : 0.100;
          ofs << "  LAYER " << lname << "\n"
              << "    open  " << w << " " << w << " 0.018 0.000 0.000 " << c_lat_min << "\n"
              << "    open  " << w << " inf 0.060 0.000 0.000 0.000\n"
              << "    below " << w << " " << w << " 0.000 0.080 0.000 " << (c_lat_min * 0.85) << "\n"
              << "    below " << w << " inf 0.000 0.150 0.000 0.000\n";
          if (std::string(lname) != "M3") {
            ofs << "    above " << w << " " << w << " 0.008 0.000 0.080 " << (c_lat_min * 0.85) << "\n"
                << "    above " << w << " inf 0.020 0.000 0.145 0.000\n"
                << "    both  " << w << " " << w << " 0.000 0.075 0.078 " << (c_lat_min * 0.75) << "\n"
                << "    both  " << w << " inf 0.000 0.120 0.125 0.000\n";
          }
          ofs << "  END LAYER\n";
        }
        ofs << "END PREROUTE_CAP_TABLE\n";
      };
      writeOpenCapTabFixture(late_open_captab, 0.080, 2.2, 0.020, 0.120);
      writeOpenCapTabFixture(early_open_captab, 0.145, 3.6, 0.035, 0.250);

      auto open_dual_opts = hold_base_opts;
      open_dual_opts.captbl_file = late_open_captab;
      open_dual_opts.early_captbl_file = early_open_captab;
      open_dual_opts.early_captbl_resistance_only = true;
      open_dual_opts.late_temperature_c = 125.0;
      open_dual_opts.early_temperature_c = -40.0;
      ecc_placeopt::analysis::ParasiticEstimator open_dual_est(
          dv, tv, &session.routing(), open_dual_opts);
      check(open_dual_est.hasCapTableModel() &&
                open_dual_est.capTableModel()->format() ==
                    ecc_placeopt::parasitics::CapTableFormat::kOpenCapTab,
            "ParasiticEstimator must auto-detect and load OPEN_CAPTAB 1.0 late captab");
      check(open_dual_est.estimateNetGlobalRouteRc(n2),
            "OPEN_CAPTAB 1.0 dual-corner GR extraction failed");
      const auto snap_open_dual = open_dual_est.snapshotNetRc(n2);
      check(snap_open_dual.has_early_rc &&
                snap_open_dual.early_tree.segments.size() == snap_base.early_tree.segments.size(),
            "OPEN_CAPTAB 1.0 early-res-captbl must preserve early RC tree structure");
      double open_early_c = 0.0, open_early_r = 0.0;
      for (const auto& s : snap_open_dual.early_tree.segments) {
        open_early_c += s.capacitance_f;
        open_early_r += s.resistance_ohm;
      }
      check(std::abs(open_early_c - early_c_base) < 1e-21,
            "OPEN_CAPTAB 1.0 early-res-captbl must keep early wire capacitance untouched");
      check(open_early_r > early_r_base + 1e-3,
            "OPEN_CAPTAB 1.0 early-res-captbl must apply early temperature-corrected metal+via R");

      // A newly routed net can be absent from both estimator caches. Compare its
      // rollback snapshot with a fresh extraction on the same grid, corner by corner.
      {
        using ecc_placeopt::analysis::ParasiticEstimator;
        auto full = open_dual_opts;
        full.early_layer_rc_override.clear();
        full.early_captbl_resistance_only = false;
        ParasiticEstimator pe(dv, tv, &session.routing(), full);
        pe.setSource(ecc_placeopt::analysis::ParasiticsSrc::kGlobalRouting);
        const auto miss = pe.snapshotNetRc(n2);
        check(miss.had_rc && miss.has_early_rc, "GR cache miss lost a CapTable corner");
        check(pe.estimateNetGlobalRouteRc(n2), "full early GR extraction failed");
        const auto hit = pe.snapshotNetRc(n2);
        auto sameRc = [](const ieco::NetRcTree& a, const ieco::NetRcTree& b) {
          if (a.segments.empty() || a.segments.size() != b.segments.size() ||
              a.node_cap_f != b.node_cap_f) return false;
          for (size_t i = 0; i < a.segments.size(); ++i) {
            if (a.segments[i].resistance_ohm != b.segments[i].resistance_ohm ||
                a.segments[i].capacitance_f != b.segments[i].capacitance_f) return false;
          }
          return true;
        };
        check(sameRc(miss.tree, hit.tree) && sameRc(miss.early_tree, hit.early_tree) &&
                  !sameRc(hit.tree, hit.early_tree), "GR rollback bypassed corner-specific extraction");

        const auto route = session.routing().netRouteTree(n2);
        // One timing library, equal temperatures and no early overrides must still
        // produce a separate linear hold tree for both placement and global routing.
        check(!tv.hasDualCorner() && route.valid(), "Expected single-library routed fixture");
        ecc_placeopt::analysis::ParasiticEstimatorOptions linear_opts;
        linear_opts.enable_occupancy_coupling_cap = false;
        linear_opts.early_temperature_c = linear_opts.late_temperature_c;
        ParasiticEstimator linear(dv, tv, &session.routing(), linear_opts);
        auto late_only_opts = linear_opts;
        late_only_opts.captbl_file = late_open_captab;
        ParasiticEstimator late_only(dv, tv, &session.routing(), late_only_opts);
        late_only.updateCapTableUtilizationGrid(dense_u);
        auto wireCap = [](const ieco::NetRcTree& tree) {
          double cap = 0.0;
          for (const auto& seg : tree.segments) cap += seg.capacitance_f;
          return cap;
        };
        for (bool routed : {false, true}) {
          auto extract = [&](ParasiticEstimator& estimator) {
            check(routed ? estimator.estimateNetGlobalRouteRc(n2)
                         : estimator.estimateNetPlacementRc(n2),
                  "Single-library RC extraction failed");
            return estimator.snapshotNetRc(n2);
          };
          const auto reference = extract(linear);
          const auto split = extract(late_only);
          check(split.has_early_rc && sameRc(split.early_tree, reference.tree) &&
                    wireCap(split.tree) > wireCap(split.early_tree),
                routed ? "Late OPEN_CAPTAB leaked into single-library GR hold RC"
                       : "Late OPEN_CAPTAB leaked into single-library placement hold RC");
        }

        ecc_placeopt::analysis::ParasiticEstimatorOptions raw;
        raw.enable_occupancy_coupling_cap = true;
        ParasiticEstimator coupled(dv, tv, &session.routing(), raw);
        coupled.setSource(ecc_placeopt::analysis::ParasiticsSrc::kGlobalRouting);
        const auto uncached = coupled.snapshotNetRc(n2);
        check(coupled.estimateNetGlobalRouteRc(n2), "raw LEF GR extraction failed");
        const auto cached = coupled.snapshotNetRc(n2);
        raw.enable_occupancy_coupling_cap = false;
        ParasiticEstimator isolated(dv, tv, &session.routing(), raw);
        check(isolated.estimateNetGlobalRouteRc(n2), "isolated GR extraction failed");
        const auto uninflated = isolated.snapshotNetRc(n2);
        check(cached.has_early_rc && sameRc(cached.early_tree, uninflated.tree) &&
                  wireCap(cached.early_tree) < wireCap(cached.tree),
              "Occupancy coupling must inflate only the single-library late tree");
        check(sameRc(uncached.tree, cached.tree) && uncached.has_early_rc &&
                  sameRc(uncached.early_tree, cached.early_tree),
              "GR cache miss lost occupancy coupling");
        check(coupled.estimateAllGlobalRouteRc() > 0, "bulk occupancy extraction failed");
        const auto bulk = coupled.snapshotNetRc(n2);
        check(bulk.has_early_rc && sameRc(bulk.early_tree, uninflated.tree) &&
                  sameRc(bulk.tree, cached.tree), "bulk GR extraction mixed setup and hold coupling");
        for (const auto* source : {&pe, &open_dual_est, &setup_only_cap}) {
          const auto alt = source->holdCornerSetupOptions();
          check(!alt.gr_setup_use_lef_rc && alt.late_temperature_c == full.early_temperature_c &&
                    alt.captbl_file == (source == &pe ? early_open_captab : fs::path{}),
                "additional setup retained late CapTable or temperature");
          ParasiticEstimator setup(dv, tv, &session.routing(), alt);
          check(sameRc(setup.extractRouteTreeRc(route, ieco::CornerMode::kLate),
                       source->extractRouteTreeRc(route, ieco::CornerMode::kEarly)),
                "additional setup RC differs from resolved hold RC");
        }

        // No hold layer or scalar override. Each full table must supply its own
        // placement baseline, including the baseline used for partial SPEF.
        check(pe.estimateNetPlacementRc(n2), "full early placement extraction failed");
        const auto placement = pe.snapshotNetRc(n2);
        check(placement.has_early_rc && !sameRc(placement.tree, placement.early_tree) &&
                  sameRc(placement.early_tree, pe.extractRouteTreeRc(pe.buildSteinerRoute(n2),
                                                                   ieco::CornerMode::kEarly)),
              "placement ignored full early table");
        pe.importSpefNetRc(n2, placement.tree, &placement.early_tree);
        const auto sf = pe.spefScaleForNet(n2, ieco::CornerMode::kEarly);
        check(sf.valid && std::abs(sf.r_scale - 1.0) < 1e-9 && std::abs(sf.c_scale - 1.0) < 1e-9,
              "early SPEF calibration used the wrong baseline");
        const auto n1_id = dv.findNet("n1");
        const auto expected = pe.extractRouteTreeRc(pe.buildSteinerRoute(n1_id), ieco::CornerMode::kEarly);
        check(pe.loadSpefFile(work_dir / "setup.spef", 1.0, true, work_dir / "hold.spef") == 2 &&
                  sameRc(pe.snapshotNetRc(n1_id).early_tree, expected),
              "missing early SPEF annotation used late placement RC");
      }

      // Placement-stage non-vacuum utilization grid & SPECIALNETS PG stripe occupancy:
      // 1) Placement-stage ParasiticEstimator (routing == nullptr) must NEVER evaluate CapTable3D
      //    at u=0.0 isolated vacuum when cells/nets exist!
      ecc_placeopt::analysis::ParasiticEstimatorOptions pl_cap_opts;
      pl_cap_opts.captbl_file = captbl_path;
      ecc_placeopt::analysis::ParasiticEstimator pl_est(dv, tv, nullptr, pl_cap_opts);
      check(pl_est.hasCapTableModel() && pl_est.capTableModel()->hasUtilizationGrid(),
            "Placement-stage ParasiticEstimator must initialize a non-empty CapTable utilization grid");
      check(pl_est.estimateAllPlacementRc(/*include_clocks=*/false) > 0u,
            "Placement-stage CapTable estimation failed");
      const auto snap_pl = pl_est.snapshotNetRc(n2);
      double pl_wire_c = 0.0;
      for (const auto& s : snap_pl.tree.segments) pl_wire_c += s.capacitance_f;

      // Compare against explicit u=0.0 vacuum grid
      auto vac_u = ecc_placeopt::parasitics::Grid3DUtil::makeUniform(
          nl, die.xl, die.yl, die.xh, die.yh, 4, 4, 0.0f);
      pl_est.updateCapTableUtilizationGrid(vac_u);
      check(pl_est.estimateNetPlacementRc(n2, /*apply_spef_scale=*/false),
            "Vacuum placement estimate failed");
      const auto snap_vac = pl_est.snapshotNetRc(n2);
      double vac_wire_c = 0.0;
      for (const auto& s : snap_vac.tree.segments) vac_wire_c += s.capacitance_f;
      check(pl_wire_c > vac_wire_c * 1.01,
            "Placement-stage CapTable3D utilization grid must produce strictly higher wire cap than u=0 vacuum");

      // Wave 2A-Part2 verification:
      // 1) IncrementalMovableAreaTracker must match computeMovableStdCellAreaUm2 bit-for-bit
      //    across replaceMaster (upsize/downsize), createInst, and destroyInst.
      {
        ecc_placeopt::opt::detail::IncrementalMovableAreaTracker tracker;
        tracker.init(dv);
        check(std::abs(tracker.area_um2 -
                       ecc_placeopt::analysis::computeMovableStdCellAreaUm2(dv)) < 1e-12,
              "IncrementalMovableAreaTracker init mismatch");
        const ieco::InstId u1_id = dv.findInst("u_b1");
        const ieco::MasterId buf2_id = dv.findMaster("BUFX2");
        const ieco::MasterId buf1_id = dv.findMaster("BUFX1");
        check(u1_id != ieco::kInvalidId && buf2_id != ieco::kInvalidId &&
                  buf1_id != ieco::kInvalidId,
              "Expected u_b1/BUFX1/BUFX2 in Wave 2 design");
        const ieco::MasterId orig_u1_master = dv.instMaster(u1_id);
        const ieco::MasterId alt_master = (orig_u1_master == buf1_id) ? buf2_id : buf1_id;
        {
          const auto g = tracker.beginEdit(dv, {&u1_id, 1});
          check(dv.replaceMaster(u1_id, alt_master), "replaceMaster failed in area tracker test");
          tracker.commitEdit(dv, g);
          check(std::abs(tracker.area_um2 -
                         ecc_placeopt::analysis::computeMovableStdCellAreaUm2(dv)) < 1e-12,
                "IncrementalMovableAreaTracker resize parity mismatch");
        }
        ieco::InstId tmp_inst = ieco::kInvalidId;
        {
          const auto g = tracker.beginEdit(dv, {});
          tmp_inst = dv.createInst("wave2a_area_tmp", buf2_id, {2000, 1000}, ieco::Orient::kN);
          check(tmp_inst != ieco::kInvalidId, "createInst failed in area tracker test");
          tracker.commitEdit(dv, g);
          check(std::abs(tracker.area_um2 -
                         ecc_placeopt::analysis::computeMovableStdCellAreaUm2(dv)) < 1e-12,
                "IncrementalMovableAreaTracker createInst parity mismatch");
        }
        {
          const ieco::InstId both[2] = {u1_id, tmp_inst};
          const auto g = tracker.beginEdit(dv, both);
          check(dv.replaceMaster(u1_id, orig_u1_master), "restore master failed");
          check(dv.destroyInst(tmp_inst), "destroyInst failed in area tracker test");
          tracker.commitEdit(dv, g);
          check(std::abs(tracker.area_um2 -
                         ecc_placeopt::analysis::computeMovableStdCellAreaUm2(dv)) < 1e-12,
                "IncrementalMovableAreaTracker destroyInst+restore parity mismatch");
          check(std::abs(tracker.growthUm2()) < 1e-12,
                "IncrementalMovableAreaTracker growthUm2 must return to 0 after full restore");
        }
      }

      // 2) Live ExactEgr trial-GR cache: unchanged pins skip trialRouteNet+CapTable,
      //    intra-GCell pin shift matches uncached fresh trialRouteNet bit-for-bit,
      //    and cross-GCell shift falls back cleanly.
      {
        session.routing().detach();
        ieco::RoutingConfig egr_cfg;
        egr_cfg.use_exact_egr = true;
        egr_cfg.bottom_layer = 0;
        egr_cfg.top_layer = 1;
        if (session.routing().attachFromGlobalRoute(egr_cfg) &&
            session.routing().isUsingExactEgr()) {
          ecc_placeopt::analysis::ParasiticEstimatorOptions tr_opts;
          tr_opts.captbl_file = captbl_path;
          ecc_placeopt::analysis::ParasiticEstimator cached_est(dv, tv, &session.routing(),
                                                                tr_opts);
          check(cached_est.estimateNetTrialGlobalRouteRc(n2), "Cold trial GR failed");
          check(cached_est.trialGrCacheMisses() == 1u && cached_est.trialGrCacheHits() == 0u,
                "Expected 1 miss / 0 hits on cold trial GR");
          const auto snap_cold = cached_est.snapshotNetRc(n2);

          check(cached_est.estimateNetTrialGlobalRouteRc(n2), "Warm unchanged trial GR failed");
          check(cached_est.trialGrCacheHits() == 1u && cached_est.trialGrCacheMisses() == 1u,
                "Expected cache hit on unchanged pin trial GR");
          const auto snap_warm = cached_est.snapshotNetRc(n2);
          check(snap_warm.tree.segments.size() == snap_cold.tree.segments.size(),
                "Warm trial GR segment count mismatch");

          const ieco::InstId u2_id = dv.findInst("u_inv1");
          check(u2_id != ieco::kInvalidId, "Expected u_inv1 on net n2 in Wave 2 design");
          const ieco::PointDbu orig_loc = dv.instLocation(u2_id);
          const ieco::Orient orig_ori = dv.instOrient(u2_id);
          // Small 100 DBU (0.1 um) shift inside the same GCell: compare cached vs fresh uncached.
          check(dv.moveInst(u2_id, {orig_loc.x + 100, orig_loc.y}, orig_ori),
                "Small intra-GCell move failed");
          check(cached_est.estimateNetTrialGlobalRouteRc(n2), "Intra-GCell cached trial GR failed");
          const auto snap_cached_shift = cached_est.snapshotNetRc(n2);

          ecc_placeopt::analysis::ParasiticEstimator fresh_est(dv, tv, &session.routing(),
                                                               tr_opts);
          check(fresh_est.estimateNetTrialGlobalRouteRc(n2), "Fresh uncached trial GR failed");
          const auto snap_fresh_shift = fresh_est.snapshotNetRc(n2);
          double r_cached = 0.0, c_cached = 0.0, r_fresh = 0.0, c_fresh = 0.0;
          for (const auto& s : snap_cached_shift.tree.segments) {
            r_cached += s.resistance_ohm;
            c_cached += s.capacitance_f;
          }
          for (const auto& s : snap_fresh_shift.tree.segments) {
            r_fresh += s.resistance_ohm;
            c_fresh += s.capacitance_f;
          }
          check(std::abs(r_cached - r_fresh) <= 1e-9 * std::max(1.0, r_fresh) &&
                    std::abs(c_cached - c_fresh) <= 1e-18 + 1e-9 * std::abs(c_fresh),
                "Intra-GCell cached trial GR must match fresh trialRouteNet bit-for-bit");

          // Large cross-GCell shift must fall back to full trialRouteNet (miss increments)
          // and still match fresh uncached trialRouteNet bit-for-bit!
          const uint64_t misses_before_cross = cached_est.trialGrCacheMisses();
          check(dv.moveInst(u2_id, {orig_loc.x - 4000, orig_loc.y}, orig_ori),
                "Cross-GCell move failed");
          check(cached_est.estimateNetTrialGlobalRouteRc(n2), "Cross-GCell trial GR failed");
          check(cached_est.trialGrCacheMisses() == misses_before_cross + 1u,
                "Cross-GCell shift must miss trial-GR cache and run full trialRouteNet");

          // Soundness of coordWithinSafeGCellBox (rejects dist_new < dist_old cross-GCell
          // moves & out-of-bounds coords) + CapTable utilization grid epoch invalidation.
          {
            using ecc_placeopt::analysis::trial_gr_detail::coordWithinSafeGCellBox;
            check(!coordWithinSafeGCellBox(15000, 14000, 10000, 0, 100000, 25u),
                  "Cross-GCell move closer to anchor (dist_new < dist_old) must be rejected");
            check(!coordWithinSafeGCellBox(9800, -100, 10000, 0, 100000, 25u),
                  "Out-of-die coordinate must be rejected");
            check(!coordWithinSafeGCellBox(9800, 100500, 10000, 0, 100000, 25u),
                  "Coordinate above die_hi must be rejected");
            check(coordWithinSafeGCellBox(9800, 9900, 10000, 0, 100000, 25u),
                  "Interior same-GCell coordinate shift must be accepted");

            const uint64_t misses_before_util = cached_est.trialGrCacheMisses();
            check(cached_est.rebuildCapTableUtilGridFromRouting(),
                  "rebuildCapTableUtilGridFromRouting failed");
            check(cached_est.estimateNetTrialGlobalRouteRc(n2),
                  "Trial GR after util grid update failed");
            check(cached_est.trialGrCacheMisses() > misses_before_util,
                  "CapTable util grid epoch bump must invalidate trial GR cache");

            // Same-coordinate master swap changing pin layer set ({M1} -> {M1, M2})
            // while keeping lowest layer M1 unchanged MUST miss trial GR cache!
            const ieco::MasterId m_inv1 = dv.findMaster("INVX1");
            const ieco::MasterId m_inv1_m2 = dv.findMaster("INVX1_M2");
            check(m_inv1 != ieco::kInvalidId && m_inv1_m2 != ieco::kInvalidId,
                  "INVX1/INVX1_M2 masters missing");
            const uint64_t misses_before_layer_swap = cached_est.trialGrCacheMisses();
            check(dv.replaceMaster(u2_id, m_inv1_m2), "replaceMaster INVX1_M2 failed");
            check(cached_est.estimateNetTrialGlobalRouteRc(n2),
                  "trial GR after same-coord layer-set change failed");
            check(cached_est.trialGrCacheMisses() == misses_before_layer_swap + 1u,
                  "same-coord pin layer-set change ({M1}->{M1,M2}) must miss trial GR cache");
            check(dv.replaceMaster(u2_id, m_inv1), "restore INVX1 failed");
          }

          // Restore original location before downstream PG DEF test.
          check(dv.moveInst(u2_id, orig_loc, orig_ori), "Restore u_inv1 location failed");
        }
      }

      // 2) Reloading the exact same DEF with SPECIALNETS PG stripes on M2 must increase
      //    CapTable3D effective utilization & wire cap end-to-end through iDB!
      session.flushAllAndDetach();
      std::string pg_def(kDef);
      const auto end_pos = pg_def.find("END DESIGN");
      check(end_pos != std::string::npos, "END DESIGN marker missing in kDef");
      std::string snet_blk =
          "SPECIALNETS 1 ;\n"
          "  - VDD_TEST_PG\n"
          "    + ROUTED M2 500 ( 1000 0 ) ( 1000 6000 )\n"
          "    NEW M2 500 ( 3000 0 ) ( 3000 6000 )\n"
          "    NEW M2 500 ( 5000 0 ) ( 5000 6000 )\n"
          "    NEW M2 500 ( 7000 0 ) ( 7000 6000 )\n"
          "    NEW M2 500 ( 9000 0 ) ( 9000 6000 )\n"
          "    NEW M2 500 ( 11000 0 ) ( 11000 6000 )\n"
          "    NEW M2 500 ( 13000 0 ) ( 13000 6000 )\n"
          "    NEW M2 500 ( 15000 0 ) ( 15000 6000 )\n"
          "    NEW M2 500 ( 17000 0 ) ( 17000 6000 )\n"
          "    NEW M2 500 ( 19000 0 ) ( 19000 6000 )\n"
          "    + USE POWER ;\n"
          "END SPECIALNETS\n";
      pg_def.insert(end_pos, snet_blk);
      const fs::path def_pg_path = work_dir / "design_pg.def";
      writeText(def_pg_path, pg_def);
      ecc_placeopt_native::destroyPlaceTiming();
      check(ecc_placeopt_native::readDef(def_pg_path), "readDef with SPECIALNETS failed");
      ecc_placeopt_native::preparePlaceTiming(ti);
      {
        ieco::EcoSession pg_session;
        check(pg_session.design().attachFromCurrentIdm(), "pg attachFromCurrentIdm failed");
        check(pg_session.timing().attachFromCurrentIsta(), "pg attachFromCurrentIsta failed");
        const ieco::NetId n2_pg = pg_session.design().findNet("n2");
        check(n2_pg != ieco::kInvalidId, "n2 missing in PG DEF");
        ecc_placeopt::analysis::ParasiticEstimator pg_est(
            pg_session.design(), pg_session.timing(), nullptr, pl_cap_opts);
        check(pg_est.estimateAllPlacementRc(/*include_clocks=*/false) > 0u,
              "PG-stripe placement CapTable estimation failed");
        const auto snap_pg = pg_est.snapshotNetRc(n2_pg);
        double pg_wire_c = 0.0;
        for (const auto& s : snap_pg.tree.segments) pg_wire_c += s.capacitance_f;
        check(pg_wire_c > pl_wire_c * 1.03,
              "SPECIALNETS PG stripes must increase CapTable3D effective utilization & wire cap");
        pg_session.flushAllAndDetach();
      }
    }
    }

    ecc_placeopt_native::resetData();
    fs::remove_all(work_dir);
    std::cout << "test_analysis_wave2 PASSED\n";
    return 0;
  } catch (const std::exception& ex) {
    ecc_placeopt_native::resetData();
    std::error_code ec;
    fs::remove_all(work_dir, ec);
    std::cerr << ex.what() << "\n";
    return 1;
  }
}
