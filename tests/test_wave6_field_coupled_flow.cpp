// SPDX-License-Identifier: MIT
// Wave 6 end-to-end verification (zero LibTorch, zero Python, zero OpenROAD):
//   1. PhysicalFieldPort density/congestion grid coupling into RepeaterTreeOpt
//      (hotspot >92% suppresses HFN buffer insertion; sparse <50% allows compact HFN!)
//   2. Multi-round Exclusive Writer Lifecycle Protocol (Soft-GP coord writeback <->
//      iECO Midplace <-> FlushAndDetach <-> Re-Attach <-> CCOPT <-> RouteOpt)
//   3. Checkpoint split-resume (--stop-after legalize -> --resume-from cts) +
//      valid structured JSON telemetry & 100% legal placement / 0 DRV / Hold >= 0!
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <vector>

#include "PlaceoptSession.h"
#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/physical_field_port.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/flows/place_opt_unified.hpp"
#include "ecc_placeopt/flows/route_opt_unified.hpp"
#include "ecc_placeopt/flows/unified_flow_types.hpp"
#include "ecc_placeopt/legalizer/incremental_abacus.hpp"
#include "ecc_placeopt/legalizer/placement_checker.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/repair/cone_opt.hpp"
#include "ecc_placeopt/opt/repair/repair_design.hpp"
#include "ecc_placeopt/opt/repair/repair_hold.hpp"
#include "ecc_placeopt/opt/repair/repair_setup.hpp"
#include "ecc_placeopt/opt/repair/repeater_tree_opt.hpp"
#include "ecc_placeopt/opt/repair/setup_ops.hpp"
#include "ieco/eco_session.hpp"

namespace {

namespace fs = std::filesystem;

void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("test_wave6_field_coupled_flow failed: " + msg);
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

MACRO DLYX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.65 0.4 0.75 0.6 ; END END Y
END DLYX1

MACRO DFFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END CK
  PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.30 0.4 0.40 0.6 ; END END D
  PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.05 0.4 1.15 0.6 ; END END Q
END DFFX1

END LIBRARY
)LEF";

const char* kLib = R"LIB(library(field_lib) {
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
  default_max_transition : 0.30;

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

  cell(BUFX1) {
    area : 0.40; cell_leakage_power : 2.0;
    pin(A) { direction : input; capacitance : 0.004; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.025; max_transition : 0.30;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2x2) { values ("0.030, 0.140", "0.045, 0.170"); }
        cell_fall(d2x2) { values ("0.030, 0.140", "0.045, 0.170"); }
        rise_transition(d2x2) { values ("0.015, 0.120", "0.025, 0.150"); }
        fall_transition(d2x2) { values ("0.015, 0.120", "0.025, 0.150"); }
      }
    }
  }
  cell(BUFX4) {
    area : 1.00; cell_leakage_power : 8.0;
    pin(A) { direction : input; capacitance : 0.010; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.180; max_transition : 0.30;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2x2) { values ("0.022, 0.042", "0.030, 0.055"); }
        cell_fall(d2x2) { values ("0.022, 0.042", "0.030, 0.055"); }
        rise_transition(d2x2) { values ("0.010, 0.032", "0.016, 0.044"); }
        fall_transition(d2x2) { values ("0.010, 0.032", "0.016, 0.044"); }
      }
    }
  }
  cell(DLYX1) {
    area : 0.80; cell_leakage_power : 2.0;
    pin(A) { direction : input; capacitance : 0.005; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.060; max_transition : 0.30;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2x2) { values ("0.150, 0.210", "0.170, 0.240"); }
        cell_fall(d2x2) { values ("0.150, 0.210", "0.170, 0.240"); }
        rise_transition(d2x2) { values ("0.020, 0.065", "0.028, 0.080"); }
        fall_transition(d2x2) { values ("0.020, 0.065", "0.028, 0.080"); }
      }
    }
  }
  cell(DFFX1) {
    area : 1.20; cell_leakage_power : 6.0;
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
        rise_constraint(c2x2) { values ("0.085, 0.090", "0.090, 0.095"); }
        fall_constraint(c2x2) { values ("0.085, 0.090", "0.090, 0.095"); }
      }
    }
    pin(Q) {
      direction : output; function : "IQ"; max_capacitance : 0.080; max_transition : 0.30;
      timing() {
        related_pin : "CK"; timing_type : rising_edge;
        cell_rise(d2x2) { values ("0.050, 0.100", "0.060, 0.115"); }
        cell_fall(d2x2) { values ("0.050, 0.100", "0.060, 0.115"); }
        rise_transition(d2x2) { values ("0.015, 0.050", "0.022, 0.065"); }
        fall_transition(d2x2) { values ("0.015, 0.050", "0.022, 0.065"); }
      }
    }
  }
}
)LIB";

const char* kDef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN field_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 40000 10000 ) ;

ROW ROW_0 core 2000 1000 N DO 180 BY 1 STEP 200 0 ;
ROW ROW_1 core 2000 2000 FS DO 180 BY 1 STEP 200 0 ;
ROW ROW_2 core 2000 3000 N DO 180 BY 1 STEP 200 0 ;
ROW ROW_3 core 2000 4000 FS DO 180 BY 1 STEP 200 0 ;
ROW ROW_4 core 2000 5000 N DO 180 BY 1 STEP 200 0 ;
ROW ROW_5 core 2000 6000 FS DO 180 BY 1 STEP 200 0 ;
ROW ROW_6 core 2000 7000 N DO 180 BY 1 STEP 200 0 ;
ROW ROW_7 core 2000 8000 FS DO 180 BY 1 STEP 200 0 ;

PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + PLACED ( 2000 4000 ) N ;
- din + NET din + DIRECTION INPUT + USE SIGNAL + PLACED ( 2000 2000 ) N ;
- dout + NET dout + DIRECTION OUTPUT + USE SIGNAL + PLACED ( 38000 2000 ) N ;
END PINS

COMPONENTS 13 ;
- ff0 DFFX1 + PLACED ( 4000 1000 ) N ;
- drv_hot BUFX1 + PLACED ( 6000 2000 ) FS ;
- s0 DFFX1 + PLACED ( 26000 1000 ) N ;
- s1 DFFX1 + PLACED ( 26000 2000 ) FS ;
- s2 DFFX1 + PLACED ( 26000 3000 ) N ;
- s3 DFFX1 + PLACED ( 26000 4000 ) FS ;
- s4 DFFX1 + PLACED ( 26000 5000 ) N ;
- s5 DFFX1 + PLACED ( 26000 6000 ) FS ;
- s6 DFFX1 + PLACED ( 28000 2000 ) FS ;
- s7 DFFX1 + PLACED ( 28000 4000 ) FS ;
- s8 DFFX1 + PLACED ( 28000 6000 ) FS ;
- s9 DFFX1 + PLACED ( 28000 7000 ) N ;
- ff_hold DFFX1 + PLACED ( 6000 7000 ) N ;
END COMPONENTS

NETS 5 ;
- clk ( PIN clk ) ( ff0 CK ) ( s0 CK ) ( s1 CK ) ( s2 CK ) ( s3 CK ) ( s4 CK ) ( s5 CK ) ( s6 CK ) ( s7 CK ) ( s8 CK ) ( s9 CK ) ( ff_hold CK ) + USE CLOCK ;
- din ( PIN din ) ( ff0 D ) ;
- n_q ( ff0 Q ) ( drv_hot A ) ( ff_hold D ) ;
- n_hfn ( drv_hot Y ) ( s0 D ) ( s1 D ) ( s2 D ) ( s3 D ) ( s4 D ) ( s5 D ) ( s6 D ) ( s7 D ) ( s8 D ) ( s9 D ) ;
- dout ( s0 Q ) ( PIN dout ) ;
END NETS

END DESIGN
)DEF";

const char* kSdc = R"SDC(
create_clock -name clk -period 0.32 [get_ports clk]
set_input_delay 0.02 -clock clk [get_ports din]
set_output_delay 0.02 -clock clk [get_ports dout]
)SDC";

}  // namespace

int main() {
  const fs::path tmp = fs::temp_directory_path() /
                       ("ecc_wave6_" + std::to_string(static_cast<long long>(::getpid())));
  try {
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    const auto tech_lef = tmp / "tech.lef";
    const auto cell_lef = tmp / "cells.lef";
    const auto lib = tmp / "lib.lib";
    const auto def = tmp / "design.def";
    const auto sdc = tmp / "design.sdc";
    const auto db_cfg = tmp / "db_ecc.json";
    writeText(tech_lef, kTechLef);
    writeText(cell_lef, kCellLef);
    writeText(lib, kLib);
    writeText(def, kDef);
    writeText(sdc, kSdc);
    writeText(db_cfg, std::string("{\"INPUT\":{\"tech_lef_path\":\"") + tech_lef.string() +
                          "\",\"lef_paths\":[\"" + cell_lef.string() + "\"]}}");

    auto loadDesign = [&]() {
      ecc_placeopt_native::resetData();
      check(ecc_placeopt_native::initConfig({db_cfg, "", ""}), "initConfig");
      check(ecc_placeopt_native::initTechLef(tech_lef), "initTechLef");
      check(ecc_placeopt_native::initLef({cell_lef}), "initLef");
      check(ecc_placeopt_native::readDef(def), "readDef");
      ecc_placeopt_native::PlaceTimingInputs tin;
      tin.lib_paths = {lib};
      tin.sdc_path = sdc;
      tin.timing_mode = "complete";
      ecc_placeopt_native::preparePlaceTiming(tin);
    };

    // --- Test 1: PhysicalFieldPort hotspot suppression vs sparse region allowance ---
    loadDesign();
    {
      ieco::EcoSession session;
      check(session.design().attachFromCurrentIdm(), "attach design");
      check(session.timing().attachFromCurrentIsta(), "attach timing");
      ecc_placeopt::analysis::ParasiticEstimator parasitics(session.design(), session.timing());
      parasitics.estimateAllPlacementRc();
      session.timing().updateIncremental();
      const auto scale =
          ecc_placeopt::analysis::TechDesignScale::calibrate(session.design(), session.timing());

      ecc_placeopt::opt::CellCandidates cands;
      cands.build(session.design(), session.timing(), true);
      ecc_placeopt::legalizer::IncrementalAbacus abacus;
      abacus.init(session.design());
      ecc_placeopt::analysis::LocalConeEvaluator eval(session, parasitics, &abacus);

      // Upload GP density field: 2x1 bins — left half (where drv_hot sits at x=6000) is 0.98 hotspot,
      // right half is 0.25 sparse! Plus congestion grid: left overflow=4.0, right overflow=0.0.
      ecc_placeopt::analysis::PhysicalFieldPort field;
      const ieco::BoxDbu region{0, 0, 40000, 10000};
      const std::vector<float> util_hot_left{0.98f, 0.25f};
      const std::vector<float> cong_hot_left{4.0f, 0.0f};
      field.setDensityGrid(region, 2, 1, util_hot_left);
      field.setCongestionGrid(region, 2, 1, cong_hot_left);

      const float hot_pen = field.localAreaPenaltyFactor({6000, 2000});
      const float sparse_pen = field.localAreaPenaltyFactor({34000, 2000});
      check(hot_pen > sparse_pen * 1.5f,
            "PhysicalFieldPort penalty factor must be significantly higher in dense/congested hotspot");

      // With hotspot util=0.98 > max_local_utilization=0.92, RepeaterTreeOpt suppresses insertion!
      ecc_placeopt::opt::RepeaterTreeOptOptions rt_opts;
      rt_opts.field_port = &field;
      rt_opts.max_local_utilization = 0.92f;
      rt_opts.max_fanout_per_leaf_buf = 4;
      rt_opts.use_gr_routes = false;
      const auto blocked = ecc_placeopt::opt::runRepeaterTreeOpt(eval, scale, cands, rt_opts);
      check(blocked.inserted_repeaters == 0,
            "Hotspot util=0.98 must suppress HFN repeater insertion");

      // Now relax density field to 0.30 everywhere -> RepeaterTreeOpt inserts compact HFN tree!
      const std::vector<float> util_sparse{0.30f, 0.25f};
      field.setDensityGrid(region, 2, 1, util_sparse);
      // Work limits still apply to the bypass, full tree and final dissolve passes.
      auto limited = rt_opts;
      limited.max_commits = 0;
      const auto hash = session.design().computeStructureHash();
      const auto stopped = ecc_placeopt::opt::runRepeaterTreeOpt(eval, scale, cands, limited);
      check(stopped.trees_committed == 0 && stopped.trees_attempted == 0 &&
                session.design().computeStructureHash() == hash,
            "zero tree commits must leave the design unchanged");
      auto deep = rt_opts;
      deep.enable_critical_branch_bypass = false;
      deep.enable_dissolve = false;
      deep.min_existing_depth = 4;
      deep.min_existing_repeaters = 12;
      const auto filtered = ecc_placeopt::opt::runRepeaterTreeOpt(eval, scale, cands, deep);
      check(filtered.trees_extracted == 0 && filtered.trees_attempted == 0 &&
                session.design().computeStructureHash() == hash,
            "early balance skips an unbuffered high-fanout net");
      // Local whitespace cannot override the chip-wide or phase budget.
      limited = rt_opts;
      limited.max_utilization =
          ecc_placeopt::analysis::computePlaceableUtilization(session.design());
      const auto at_cap = ecc_placeopt::opt::runRepeaterTreeOpt(eval, scale, cands, limited);
      check(at_cap.inserted_repeaters == 0, "no HFN growth at the chip-wide cap");
      limited = rt_opts;
      limited.max_area_growth_um2 = 0.0;
      const auto no_growth = ecc_placeopt::opt::runRepeaterTreeOpt(eval, scale, cands, limited);
      check(no_growth.inserted_repeaters == 0, "zero HFN growth budget must be enforced");
      const auto allowed = ecc_placeopt::opt::runRepeaterTreeOpt(eval, scale, cands, rt_opts);
      const uint32_t hfn_tree_wins =
          allowed.compact_hfn_wins + allowed.par1_wins + allowed.ss_dp_wins +
          allowed.buf2_wins + allowed.dual_pol_vg_wins;
      check(allowed.trees_committed > 0 && allowed.inserted_repeaters > 0 && hfn_tree_wins > 0,
            "Sparse density field must permit HFN repeater tree insertion");
      std::cout << "[PASS] PhysicalFieldPort hotspot gating: hot_pen=" << hot_pen
                << " vs sparse_pen=" << sparse_pen
                << ", blocked_ins=" << blocked.inserted_repeaters
                << ", sparse_ins=" << allowed.inserted_repeaters << "\n";

      // --- Test 2: Exclusive Writer Lifecycle detach + re-attach structure hash invariance ---
      const uint64_t hash_before = session.design().computeStructureHash();
      session.flushAllAndDetach();
      check(!session.design().isAttached() && !session.timing().isAttached(),
            "session fully detached");
      check(session.design().attachFromCurrentIdm() && session.timing().attachFromCurrentIsta(),
            "re-attach after flush");
      const uint64_t hash_after = session.design().computeStructureHash();
      check(hash_before == hash_after, "structure hash identical across flushAllAndDetach + re-attach");
      session.flushAllAndDetach();
    }

    // --- Test 3: Split Checkpoint Stop & Resume (--stop-after legalize -> --resume-from cts) ---
    loadDesign();
    const fs::path ckpt_dir = tmp / "ckpt_split";
    const fs::path tel1_path = tmp / "tel_part1.json";
    const fs::path tel2_path = tmp / "tel_part2.json";
    {
      ieco::EcoSession session;
      check(session.design().attachFromCurrentIdm() && session.timing().attachFromCurrentIsta(),
            "attach for split flow");

      ecc_placeopt::flows::UnifiedFlowConfig cfg1;
      cfg1.design_name = "field_top";
      cfg1.stop_after = ecc_placeopt::flows::UnifiedStage::kLegalize;
      cfg1.checkpoint_dir = ckpt_dir;
      cfg1.telemetry_json_path = tel1_path;
      const auto t1 = ecc_placeopt::flows::runFullUnifiedFlow(session, cfg1);
      check(!t1.completed && t1.stopped_after == "legalize", "part 1 stopped after legalize");
      check(fs::exists(ckpt_dir / "legalize.def") && fs::exists(ckpt_dir / "legalize.v"),
            "legalize checkpoint files created");

      ecc_placeopt::flows::UnifiedFlowConfig cfg2;
      cfg2.design_name = "field_top";
      cfg2.resume_from = ecc_placeopt::flows::UnifiedStage::kCts;
      cfg2.checkpoint_dir = ckpt_dir;
      cfg2.telemetry_json_path = tel2_path;
      const auto t2 = ecc_placeopt::flows::runFullUnifiedFlow(session, cfg2);
      check(t2.completed, "part 2 resumed from cts and completed through DR handoff");
      check(!session.routing().isAttached(), "RoutingView handed off and detached");
      const auto& fin = t2.stages.back();
      check(fin.legal && fin.legal_violations == 0, "final resumed placement 100% legal");
      check(fin.drv_slew == 0 && fin.drv_cap == 0, "final resumed design has 0 DRV");
      check(fin.hold_wns_ps >= -0.5f, "final resumed Hold WNS >= 0 ps");
      std::cout << "[PASS] Split stop-after/resume-from flow: part1_stages=" << t1.stages.size()
                << ", part2_stages=" << t2.stages.size()
                << ", final_hold_wns=" << fin.hold_wns_ps << " ps, legal=" << fin.legal << "\n";

      session.flushAllAndDetach();
    }

    // --- Test 4: Congestion-aware Post-GR invariants (enforce_area_budget=0.0, RepairHold raw_hold_wns) ---
    loadDesign();
    {
      ieco::EcoSession session;
      check(session.design().attachFromCurrentIdm() && session.timing().attachFromCurrentIsta(),
            "attach for Test 4");
      ecc_placeopt::analysis::ParasiticEstimator parasitics(session.design(), session.timing());
      parasitics.estimateAllPlacementRc();
      session.timing().updateIncremental();
      const auto scale =
          ecc_placeopt::analysis::TechDesignScale::calibrate(session.design(), session.timing());
      ecc_placeopt::opt::CellCandidates cands;
      cands.build(session.design(), session.timing(), true);
      ecc_placeopt::legalizer::IncrementalAbacus abacus;
      abacus.init(session.design());
      ecc_placeopt::analysis::LocalConeEvaluator eval(session, parasitics, &abacus);

      // 4a. enforce_area_budget=true with max_area_growth_fraction=0.0 must enforce zero growth.
      ecc_placeopt::opt::ConeOptOptions co_zero;
      co_zero.enforce_area_budget = true;
      co_zero.max_area_growth_fraction = 0.0;
      co_zero.use_gr_routes = false;
      co_zero.allow_vg_rebuffer = false;
      co_zero.allow_clone = false;
      co_zero.allow_gate_move = false;
      const auto co_res = ecc_placeopt::opt::runConeOpt(eval, scale, cands, nullptr, co_zero);
      check(co_res.area_after_um2 <= co_res.area_before_um2 + 1e-6,
            "ConeOpt enforce_area_budget=true with 0.0 must not grow core cell area");

      // 4b. RepairDesign with live routing runs cleanly and preserves legality.
      ieco::RoutingConfig rcfg;
      rcfg.use_exact_egr = false;
      check(session.routing().attachFromGlobalRoute(rcfg), "attach GR for Test 4b");
      parasitics.setRoutingView(&session.routing());
      parasitics.estimateAllGlobalRouteRc();
      session.timing().updateIncremental();
      abacus.init(session.design());
      ecc_placeopt::opt::RepairDesignOptions rd_opts;
      rd_opts.use_gr_routes = true;
      rd_opts.max_utilization = 0.95;
      const auto rd_res =
          ecc_placeopt::opt::runRepairDesign(session, parasitics, scale, &abacus, rd_opts);
      check(ecc_placeopt::legalizer::checkPlacement(session.design()).legal(),
            "RepairDesign with live RoutingView must preserve placement legality");

      // 4c. RepairHold checks unclamped raw_hold_wns when positive hold_margin_s is requested.
      abacus.init(session.design());
      ecc_placeopt::opt::RepairHoldOptions rh_opts;
      rh_opts.hold_margin_s = 60e-12f;
      rh_opts.max_passes = 3;
      rh_opts.max_buffers_per_pass = 16;
      rh_opts.extra_site_radius_rows = 12;
      const auto rh_res =
          ecc_placeopt::opt::runRepairHold(session, parasitics, scale, &abacus, rh_opts);
      const auto post_hold = session.timing().globalMetricsDetailed();
      check(post_hold.metrics.hold_wns >= -1e-12f, "RepairHold must keep hold_wns >= 0");
      check(ecc_placeopt::legalizer::checkPlacement(session.design()).legal(),
            "RepairHold must preserve placement legality");
      std::cout << "[PASS] Congestion-aware Post-GR invariants: co_area="
                << co_res.area_before_um2 << "->" << co_res.area_after_um2
                << " rd_bufs=" << rd_res.inserted_buffers
                << " rh_bufs=" << rh_res.inserted_buffers
                << " raw_hold_ps=" << (post_hold.raw_hold_wns * 1e12f) << "\n";

      // --- Test 5: Liberty + topology-derived pre-CTS utilization reserve ---
      const auto r_comb = ecc_placeopt::flows::computePreCtsUtilizationReserveFromStats(
          0u, 3.39, 40000.0, 0.96);
      check(r_comb.cts_reserve_du == 0.0 && std::abs(r_comb.growth_ceiling - 0.95) < 1e-9,
            "Pure combinational block must reserve 0.0 CTS area");

      const auto r_low = ecc_placeopt::flows::computePreCtsUtilizationReserveFromStats(
          530u, 3.39, 40000.0, 0.96, /*icg_count=*/0u, /*leaf_fanout=*/36.0);
      check(std::abs(r_low.cts_reserve_du - 0.005) < 1e-9 &&
                std::abs(r_low.growth_ceiling - 0.945) < 1e-9,
            "Low-FF flat-tree design must clamp CTS reserve to 0.5% floor");

      // Flat-tree FF-heavy chip (axi_dmac-like: 9,419 FFs, 0 ICGs, 87k um^2) must NOT
      // over-reserve 4.5% (regression check for #303/#304: ~1.1% reserve, ceiling ~93.9%).
      const auto r_flat_heavy = ecc_placeopt::flows::computePreCtsUtilizationReserveFromStats(
          9419u, 3.39, 87000.0, 0.96, /*icg_count=*/0u, /*leaf_fanout=*/40.0);
      check(r_flat_heavy.cts_reserve_du > 0.008 && r_flat_heavy.cts_reserve_du < 0.018 &&
                r_flat_heavy.growth_ceiling > 0.930,
            "Flat-tree FF-heavy design (axi_dmac-like) must reserve ~1.2%, never starving ConeOpt");

      // ICG-heavy FF chip (8,530 FFs, 600 ICGs, 70.7k um^2) must
      // still reserve full ~5.5% CTS headroom for ICG subtrees!
      const auto r_icg_heavy = ecc_placeopt::flows::computePreCtsUtilizationReserveFromStats(
          8530u, 3.39, 70700.0, 0.96, /*icg_count=*/600u, /*leaf_fanout=*/36.0);
      check(r_icg_heavy.cts_reserve_du > 0.045 && r_icg_heavy.cts_reserve_du <= 0.055 &&
                r_icg_heavy.growth_ceiling < 0.905,
            "ICG-heavy design must reserve ~5.5% for CTS clock buffers");

      const auto r_extreme = ecc_placeopt::flows::computePreCtsUtilizationReserveFromStats(
          25000u, 3.39, 70000.0, 0.96, /*icg_count=*/1000u, /*leaf_fanout=*/32.0);
      check(std::abs(r_extreme.cts_reserve_du - 0.055) < 1e-9 &&
                std::abs(r_extreme.growth_ceiling - 0.895) < 1e-9,
            "Extreme FF+ICG density must clamp CTS reserve to 5.5% ceiling");

      const auto r_live = ecc_placeopt::flows::computePreCtsUtilizationReserve(
          session.design(), session.timing(), 0.96);
      check(r_live.seq_sinks == 12u,
            "Live DesignView CTS reserve must count exact 12 DFF sinks on field_top");
      check(r_live.avg_clk_buf_area_um2 > 0.0 && r_live.placeable_area_um2 > 0.0 &&
                r_live.leaf_fanout >= 24.0 && r_live.leaf_fanout <= 48.0,
            "Live DesignView CTS reserve must extract positive Liberty buffer, cap fanout & placeable areas");
      check(r_live.cts_reserve_du >= 0.005 && r_live.cts_reserve_du <= 0.055 &&
                std::abs(r_live.growth_ceiling - (0.96 - r_live.cts_reserve_du - 0.01)) < 1e-9,
            "Live DesignView CTS reserve must satisfy growth_ceiling = max_util - reserve - 0.01");
      std::cout << "[PASS] Pre-CTS CTS-reserve invariants: live_sinks=" << r_live.seq_sinks
                << " icgs=" << r_live.icg_count
                << " fanout=" << r_live.leaf_fanout
                << " buf_um2=" << r_live.avg_clk_buf_area_um2
                << " reserve=" << (r_live.cts_reserve_du * 100.0) << "%"
                << " flat_heavy_ceil=" << (r_flat_heavy.growth_ceiling * 100.0) << "%"
                << " icg_heavy_ceil=" << (r_icg_heavy.growth_ceiling * 100.0) << "%\n";

      // --- Test 6: Continuous frontier + CTS-headroom Phase-2 cone scope ---
      check(ecc_placeopt::flows::computePhase2FrontierConeScope(0u, 0.70, 0.93) == 0u,
            "Empty failing frontier must request 0 Phase-2 cones");
      // Continuity across legacy 78% and 86% hard cliff boundaries (zero step jump!).
      const uint32_t c_779 = ecc_placeopt::flows::computePhase2FrontierConeScope(5600u, 0.779, 0.93);
      const uint32_t c_781 = ecc_placeopt::flows::computePhase2FrontierConeScope(5600u, 0.781, 0.93);
      const uint32_t c_859 = ecc_placeopt::flows::computePhase2FrontierConeScope(5600u, 0.859, 0.93);
      const uint32_t c_861 = ecc_placeopt::flows::computePhase2FrontierConeScope(5600u, 0.861, 0.93);
      check(c_779 >= c_781 && (c_779 - c_781) <= 1u,
            "Phase-2 cone scope must be continuous across legacy 0.78 utilization cliff");
      check(c_859 >= c_861 && (c_859 - c_861) <= 1u,
            "Phase-2 cone scope must be continuous across legacy 0.86 utilization cliff");
      // Large failing frontier with ample headroom must exceed legacy 80-cone cap without pre-GP1 bloat.
      const uint32_t c_large = ecc_placeopt::flows::computePhase2FrontierConeScope(8500u, 0.72, 0.93);
      check(c_large > 80u && c_large <= 128u,
            "Large active frontier with headroom must smoothly uncap legacy 80-cone limit up to 128");
      // Zero growth headroom must stay alive (>= 16 cones) for area-neutral / reclaim waves.
      const uint32_t c_zero_hr = ecc_placeopt::flows::computePhase2FrontierConeScope(5600u, 0.94, 0.92);
      check(c_zero_hr >= 16u && c_zero_hr < c_861,
            "Zero growth headroom must smoothly taper while keeping >= 16 cones alive");
      // Smooth scale-aware upper cap for large (>100k inst) netlists without cliffs.
      const uint32_t c_100k =
          ecc_placeopt::flows::computePhase2FrontierConeScope(30000u, 0.45, 0.94, 100000u);
      const uint32_t c_200k =
          ecc_placeopt::flows::computePhase2FrontierConeScope(60000u, 0.45, 0.94, 200000u);
      const uint32_t c_400k =
          ecc_placeopt::flows::computePhase2FrontierConeScope(120000u, 0.45, 0.94, 400000u);
      const uint32_t c_800k =
          ecc_placeopt::flows::computePhase2FrontierConeScope(240000u, 0.45, 0.94, 800000u);
      check(c_100k == 128u && c_200k == 64u && c_400k == 32u && c_800k == 24u,
            "Large-chip Phase-2 cone cap must smoothly taper 128 -> 64 -> 32 -> 24");
      std::cout << "[PASS] Continuous Phase-2 cone scope invariants: c78=" << c_779 << "/" << c_781
                << " c86=" << c_859 << "/" << c_861
                << " large=" << c_large
                << " zero_hr=" << c_zero_hr
                << " scale_caps=" << c_100k << "/" << c_200k << "/" << c_400k << "/" << c_800k
                << "\n";
      session.flushAllAndDetach();
    }

    // --- Test 7: Live reg2icg-masked reg2reg Fmax protection in RepairHold (`za` FF VT guard) ---
    // ICG endpoint sits at ~-200 ps setup WNS (masking global_wns), while a reg2reg FF has ~+40 ps
    // setup slack and a -15 ps hold violation. `runRepairHold` must REFUSE swapping the FF to HVT
    // (which would turn reg2reg negative / erode reg2reg WNS) and instead close hold cleanly with
    // a data-pin buffer while preserving positive reg2reg setup WNS!
    {
      const auto r2r_cell_lef = tmp / "r2r_cells.lef";
      const auto r2r_lib_lvt = tmp / "r2r_lvt.lib";
      const auto r2r_lib_hvt = tmp / "r2r_hvt.lib";
      const auto r2r_def = tmp / "r2r_design.def";
      const auto r2r_sdc = tmp / "r2r_design.sdc";
      const auto r2r_cfg = tmp / "r2r_db.json";
      writeText(r2r_cell_lef, R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
MACRO BUFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.4 0.35 0.6 ; END END Y
END BUFX1
MACRO BUFSLOW
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.45 0.4 0.55 0.6 ; END END Y
END BUFSLOW
MACRO DFFX1_LVT
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END D
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.40 0.4 0.50 0.6 ; END END CK
  PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.40 0.4 1.50 0.6 ; END END Q
END DFFX1_LVT
MACRO DFFX1_HVT
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END D
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.40 0.4 0.50 0.6 ; END END CK
  PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.40 0.4 1.50 0.6 ; END END Q
END DFFX1_HVT
MACRO ICGX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN E DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END E
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.40 0.4 0.50 0.6 ; END END CK
  PIN ECK DIRECTION OUTPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 1.40 0.4 1.50 0.6 ; END END ECK
END ICGX1
END LIBRARY
)LEF");
      writeText(r2r_lib_lvt, R"LIB(library (r2r_lib_lvt) {
  delay_model : table_lookup;
  time_unit : "1ns";
  voltage_unit : "1V";
  current_unit : "1mA";
  pulling_resistance_unit : "1kohm";
  capacitive_load_unit (1, pf);
  leakage_power_unit : "1nW";
  nom_process : 1; nom_temperature : 25; nom_voltage : 1.0;
  slew_lower_threshold_pct_rise : 20; slew_upper_threshold_pct_rise : 80;
  slew_lower_threshold_pct_fall : 20; slew_upper_threshold_pct_fall : 80;
  input_threshold_pct_rise : 50; input_threshold_pct_fall : 50;
  output_threshold_pct_rise : 50; output_threshold_pct_fall : 50;
  lu_table_template (t2x2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.005, 0.200");
    index_2 ("0.001, 0.100");
  }
  lu_table_template (c2x2) {
    variable_1 : constrained_pin_transition;
    variable_2 : related_pin_transition;
    index_1 ("0.005, 0.200");
    index_2 ("0.005, 0.200");
  }
  cell (BUFX1) {
    area : 0.4; cell_leakage_power : 10.0;
    pin (A) { direction : input; capacitance : 0.002; }
    pin (Y) {
      direction : output; function : "A"; max_capacitance : 0.200; max_transition : 0.500;
      timing () {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise (t2x2) { values ("0.025, 0.045", "0.030, 0.055"); }
        cell_fall (t2x2) { values ("0.025, 0.045", "0.030, 0.055"); }
        rise_transition (t2x2) { values ("0.015, 0.035", "0.020, 0.045"); }
        fall_transition (t2x2) { values ("0.015, 0.035", "0.020, 0.045"); }
      }
    }
  }
  cell (BUFSLOW) {
    area : 0.6; cell_leakage_power : 10.0;
    pin (A) { direction : input; capacitance : 0.002; }
    pin (Y) {
      direction : output; function : "A"; max_capacitance : 0.200; max_transition : 0.500;
      timing () {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise (t2x2) { values ("0.200, 0.220", "0.210, 0.230"); }
        cell_fall (t2x2) { values ("0.200, 0.220", "0.210, 0.230"); }
        rise_transition (t2x2) { values ("0.015, 0.035", "0.020, 0.045"); }
        fall_transition (t2x2) { values ("0.015, 0.035", "0.020, 0.045"); }
      }
    }
  }
  cell (DFFX1_LVT) {
    area : 1.6; cell_leakage_power : 100.0;
    ff (IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin (CK) { direction : input; clock : true; capacitance : 0.003; }
    pin (D) {
      direction : input; capacitance : 0.002;
      timing () {
        related_pin : "CK"; timing_type : setup_rising;
        rise_constraint (c2x2) { values ("0.020, 0.020", "0.020, 0.020"); }
        fall_constraint (c2x2) { values ("0.020, 0.020", "0.020, 0.020"); }
      }
      timing () {
        related_pin : "CK"; timing_type : hold_rising;
        rise_constraint (c2x2) { values ("0.055, 0.055", "0.055, 0.055"); }
        fall_constraint (c2x2) { values ("0.055, 0.055", "0.055, 0.055"); }
      }
    }
    pin (Q) {
      direction : output; function : "IQ"; max_capacitance : 0.200; max_transition : 0.500;
      timing () {
        related_pin : "CK"; timing_type : rising_edge;
        cell_rise (t2x2) { values ("0.040, 0.060", "0.045, 0.065"); }
        cell_fall (t2x2) { values ("0.040, 0.060", "0.045, 0.065"); }
        rise_transition (t2x2) { values ("0.015, 0.035", "0.020, 0.040"); }
        fall_transition (t2x2) { values ("0.015, 0.035", "0.020, 0.040"); }
      }
    }
  }
  cell (ICGX1) {
    area : 1.6; cell_leakage_power : 80.0;
    clock_gating_integrated_cell : latch_posedge_precontrol;
    pin (CK) { direction : input; clock : true; clock_gate_clock_pin : true; capacitance : 0.003; }
    pin (E) {
      direction : input; clock_gate_enable_pin : true; capacitance : 0.002;
      timing () {
        related_pin : "CK"; timing_type : setup_rising;
        rise_constraint (c2x2) { values ("0.260, 0.260", "0.260, 0.260"); }
        fall_constraint (c2x2) { values ("0.260, 0.260", "0.260, 0.260"); }
      }
      timing () {
        related_pin : "CK"; timing_type : hold_rising;
        rise_constraint (c2x2) { values ("0.005, 0.005", "0.005, 0.005"); }
        fall_constraint (c2x2) { values ("0.005, 0.005", "0.005, 0.005"); }
      }
    }
    pin (ECK) {
      direction : output; clock_gate_out_pin : true; function : "CK & E";
      max_capacitance : 0.200; max_transition : 0.500;
      timing () {
        related_pin : "CK"; timing_sense : positive_unate;
        cell_rise (t2x2) { values ("0.020, 0.035", "0.025, 0.040"); }
        cell_fall (t2x2) { values ("0.020, 0.035", "0.025, 0.040"); }
        rise_transition (t2x2) { values ("0.015, 0.030", "0.020, 0.035"); }
        fall_transition (t2x2) { values ("0.015, 0.030", "0.020, 0.035"); }
      }
    }
  }
}
)LIB");
      writeText(r2r_lib_hvt, R"LIB(library (r2r_lib_hvt) {
  delay_model : table_lookup;
  time_unit : "1ns";
  voltage_unit : "1V";
  current_unit : "1mA";
  pulling_resistance_unit : "1kohm";
  capacitive_load_unit (1, pf);
  leakage_power_unit : "1nW";
  nom_process : 1; nom_temperature : 25; nom_voltage : 1.0;
  slew_lower_threshold_pct_rise : 20; slew_upper_threshold_pct_rise : 80;
  slew_lower_threshold_pct_fall : 20; slew_upper_threshold_pct_fall : 80;
  input_threshold_pct_rise : 50; input_threshold_pct_fall : 50;
  output_threshold_pct_rise : 50; output_threshold_pct_fall : 50;
  lu_table_template (t2x2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.005, 0.200");
    index_2 ("0.001, 0.100");
  }
  lu_table_template (c2x2) {
    variable_1 : constrained_pin_transition;
    variable_2 : related_pin_transition;
    index_1 ("0.005, 0.200");
    index_2 ("0.005, 0.200");
  }
  cell (DFFX1_HVT) {
    area : 1.6; cell_leakage_power : 10.0;
    ff (IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin (CK) { direction : input; clock : true; capacitance : 0.003; }
    pin (D) {
      direction : input; capacitance : 0.002;
      timing () {
        related_pin : "CK"; timing_type : setup_rising;
        rise_constraint (c2x2) { values ("0.070, 0.070", "0.070, 0.070"); }
        fall_constraint (c2x2) { values ("0.070, 0.070", "0.070, 0.070"); }
      }
      timing () {
        related_pin : "CK"; timing_type : hold_rising;
        rise_constraint (c2x2) { values ("0.055, 0.055", "0.055, 0.055"); }
        fall_constraint (c2x2) { values ("0.055, 0.055", "0.055, 0.055"); }
      }
    }
    pin (Q) {
      direction : output; function : "IQ"; max_capacitance : 0.200; max_transition : 0.500;
      timing () {
        related_pin : "CK"; timing_type : rising_edge;
        cell_rise (t2x2) { values ("0.075, 0.095", "0.080, 0.100"); }
        cell_fall (t2x2) { values ("0.075, 0.095", "0.080, 0.100"); }
        rise_transition (t2x2) { values ("0.015, 0.035", "0.020, 0.040"); }
        fall_transition (t2x2) { values ("0.015, 0.035", "0.020, 0.040"); }
      }
    }
  }
}
)LIB");
      writeText(r2r_def, R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN r2r_guard_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 20000 8000 ) ;
ROW r0 core 2000 1000 N DO 80 BY 1 STEP 200 0 ;
ROW r1 core 2000 2000 FS DO 80 BY 1 STEP 200 0 ;
ROW r2 core 2000 3000 N DO 80 BY 1 STEP 200 0 ;
ROW r3 core 2000 4000 FS DO 80 BY 1 STEP 200 0 ;
ROW r4 core 2000 5000 N DO 80 BY 1 STEP 200 0 ;
ROW r5 core 2000 6000 FS DO 80 BY 1 STEP 200 0 ;

PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + FIXED ( 0 4000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- din + NET din + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 2000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- dout + NET dout + DIRECTION OUTPUT + USE SIGNAL + FIXED ( 20000 2000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
END PINS

COMPONENTS 7 ;
- ff_launch DFFX1_LVT + PLACED ( 4000 2000 ) FS ;
- u_slow_r2r BUFSLOW + PLACED ( 7000 2000 ) FS ;
- ff_cap_long DFFX1_LVT + PLACED ( 10000 2000 ) FS ;
- ff_cap_short DFFX1_LVT + PLACED ( 7000 3000 ) N ;
- ff_icg_src DFFX1_LVT + PLACED ( 4000 5000 ) N ;
- u_slow_icg BUFSLOW + PLACED ( 7000 5000 ) N ;
- u_icg ICGX1 + PLACED ( 10000 5000 ) N ;
END COMPONENTS

NETS 7 ;
- clk ( PIN clk ) ( ff_launch CK ) ( ff_cap_long CK ) ( ff_cap_short CK ) ( ff_icg_src CK ) ( u_icg CK ) + USE CLOCK ;
- din ( PIN din ) ( ff_launch D ) ( ff_icg_src D ) ;
- n_q ( ff_launch Q ) ( u_slow_r2r A ) ( ff_cap_short D ) ;
- n_long ( u_slow_r2r Y ) ( ff_cap_long D ) ;
- n_icg_a ( ff_icg_src Q ) ( u_slow_icg A ) ;
- n_icg_e ( u_slow_icg Y ) ( u_icg E ) ;
- dout ( ff_cap_long Q ) ( PIN dout ) ;
END NETS
END DESIGN
)DEF");
      writeText(r2r_sdc, R"SDC(
create_clock -name clk -period 0.300 [get_ports clk]
set_input_delay 0.020 -clock clk [get_ports din]
set_output_delay 0.020 -clock clk [get_ports dout]
)SDC");
      writeText(r2r_cfg, std::string("{\"INPUT\":{\"tech_lef_path\":\"") + tech_lef.string() +
                             "\",\"lef_paths\":[\"" + r2r_cell_lef.string() + "\"]}}");
      ecc_placeopt_native::resetData();
      check(ecc_placeopt_native::initConfig({r2r_cfg, "", ""}), "r2r initConfig");
      check(ecc_placeopt_native::initTechLef(tech_lef), "r2r initTechLef");
      check(ecc_placeopt_native::initLef({r2r_cell_lef}), "r2r initLef");
      check(ecc_placeopt_native::readDef(r2r_def), "r2r readDef");
      ecc_placeopt_native::PlaceTimingInputs r2r_tin;
      r2r_tin.lib_paths = {r2r_lib_lvt, r2r_lib_hvt};
      r2r_tin.sdc_path = r2r_sdc;
      r2r_tin.timing_mode = "complete";
      ecc_placeopt_native::preparePlaceTiming(r2r_tin);

      ieco::EcoSession r2r_session;
      check(r2r_session.design().attachFromCurrentIdm(), "r2r attach IDM");
      check(r2r_session.timing().attachFromCurrentIsta(), "r2r attach timing");
      auto& rdv = r2r_session.design();
      auto& rtv = r2r_session.timing();
      ecc_placeopt::analysis::ParasiticEstimator r2r_est(rdv, rtv, nullptr);
      r2r_est.estimateAllPlacementRc();
      rtv.updateIncremental();

      const auto r2r_m0 = rtv.globalMetrics();
      const float r2r_wns_before = ecc_placeopt::opt::detail::computeRawReg2RegSetupWns(rdv, rtv);
      check(r2r_m0.setup_wns < -100e-12f,
            "Test 7 fixture must have deep negative ICG global setup WNS (< -100ps)");
      check(r2r_wns_before > 20e-12f && r2r_wns_before < 80e-12f,
            "Test 7 fixture must have positive reg2reg setup WNS (~+40ps)");
      check(r2r_m0.hold_wns < -5e-12f,
            "Test 7 fixture must have active negative hold violation (~-15ps)");

      const auto r2r_scale = ecc_placeopt::analysis::TechDesignScale::calibrate(rdv, rtv);
      ecc_placeopt::legalizer::IncrementalAbacus r2r_abacus;
      r2r_abacus.init(rdv);
      ecc_placeopt::opt::RepairHoldOptions r2r_opts;
      r2r_opts.zero_area_first = true;
      r2r_opts.hold_margin_s = 0.0f;
      r2r_opts.max_passes = 2;
      const auto r2r_res =
          ecc_placeopt::opt::runRepairHold(r2r_session, r2r_est, r2r_scale, &r2r_abacus, r2r_opts);
      rtv.updateIncremental();
      const auto r2r_m1 = rtv.globalMetrics();
      const float r2r_wns_after = ecc_placeopt::opt::detail::computeRawReg2RegSetupWns(rdv, rtv);
      const ieco::InstId ff_launch = rdv.findInst("ff_launch");
      check(ff_launch != ieco::kInvalidId &&
                rdv.masterName(rdv.instMaster(ff_launch)) == "DFFX1_LVT",
            "RepairHold za must REFUSE HVT swap on ff_launch that would erode reg2reg setup WNS");
      check(r2r_res.zero_area_ff_swaps == 0u,
            "RepairHold za must record 0 FF VT downgrades on protected reg2reg launch FF");
      check(r2r_m1.hold_wns >= -1e-12f && r2r_res.inserted_buffers >= 1u,
            "RepairHold must still close the -15ps hold violation cleanly via data-pin buffer");
      check(r2r_wns_after >= r2r_wns_before - 2.0e-12f,
            "RepairHold must preserve reg2reg setup WNS without cannibalization under -200ps ICG");
      std::cout << "[PASS] reg2icg-masked reg2reg RepairHold guard: global_wns="
                << (r2r_m0.setup_wns * 1e12f) << "ps r2r_wns=" << (r2r_wns_before * 1e12f) << "->"
                << (r2r_wns_after * 1e12f) << "ps hold=" << (r2r_m0.hold_wns * 1e12f) << "->"
                << (r2r_m1.hold_wns * 1e12f) << "ps za_ff=" << r2r_res.zero_area_ff_swaps
                << " bufs=" << r2r_res.inserted_buffers << "\n";
      r2r_session.flushAllAndDetach();
    }
    // 8. DRV, pre-CTS ICG, and snap-RC unit & live verification suite:
    //    (a) Margined slew/cap vs raw DRV classification + hold prefilter
    //    (b) Pre-CTS multi-sink ICG load forecasting
    //    (c) Post-snap repeater load recomputation + wire-fraction cap-target scale
    //    (d) Route-verified Post-GR ICG slew guard (overflow, timing, reg2reg, DRV, legality)
    //    (e) Transactional wave culprit bisection
    //    (f) Physical RepairHold buffering reg2reg guard (helper + live tradeoff scenario)
    {
      // (a) MarginedSlew_IsNotRawViolation
      {
        const auto f_marg = ecc_placeopt::opt::detail::classifyDrvViolation(
            /*raw_cap_f=*/80e-15f, /*eff_cap_f=*/115e-15f, /*raw_max_cap_f=*/100e-15f,
            /*cap_scale=*/0.82f, /*drv_slew_s=*/425e-12f, /*raw_drv_max_slew_s=*/500e-12f,
            /*worst_load_slew_ratio_raw=*/0.86f, /*slew_scale=*/0.82f);
        check(!f_marg.isHardRaw(), "margined/detour-derated cap & slew must NOT set isHardRaw()");
        check(f_marg.margined_cap && f_marg.margined_drv_slew && f_marg.margined_load_slew,
              "margined flags must trigger when exceeding margined limits");
        check(ecc_placeopt::opt::detail::shouldSkipSpeculativeUpsizeForHold(
                  f_marg.isHardRaw(), /*drv_early_slack_s=*/5e-12f, /*hold_floor_s=*/25e-12f),
              "tight-hold driver must be skipped when only margined risk triggered");

        const auto f_raw = ecc_placeopt::opt::detail::classifyDrvViolation(
            /*raw_cap_f=*/80e-15f, /*eff_cap_f=*/80e-15f, /*raw_max_cap_f=*/100e-15f,
            /*cap_scale=*/0.82f, /*drv_slew_s=*/520e-12f, /*raw_drv_max_slew_s=*/500e-12f,
            /*worst_load_slew_ratio_raw=*/0.90f, /*slew_scale=*/0.82f);
        check(f_raw.isHardRaw() && f_raw.raw_drv_slew, "genuine raw slew violation must set isHardRaw()");
        check(!ecc_placeopt::opt::detail::shouldSkipSpeculativeUpsizeForHold(
                  f_raw.isHardRaw(), /*drv_early_slack_s=*/5e-12f, /*hold_floor_s=*/25e-12f),
              "genuine raw slew violation must NOT be skipped by hold prefilter");
      }

      // (b) PreCtsIcgLoadForecast
      {
        const float pre_cts_large = ecc_placeopt::opt::detail::forecastPreCtsIcgLoadCapF(
            /*is_icg_net=*/true, /*is_propagated_clock=*/false, /*sink_cnt=*/64u,
            /*raw_net_cap_f=*/180e-15f, /*c_buf_typ_f=*/4e-15f, /*c_wire_base_f=*/3e-15f);
        check(std::abs(pre_cts_large - 11e-15f) < 1e-18f,
              "pre-CTS multi-sink ICG must forecast 2*c_buf_typ + c_wire_base instead of raw fanout");
        const float post_cts_large = ecc_placeopt::opt::detail::forecastPreCtsIcgLoadCapF(
            /*is_icg_net=*/true, /*is_propagated_clock=*/true, /*sink_cnt=*/64u,
            /*raw_net_cap_f=*/180e-15f, /*c_buf_typ_f=*/4e-15f, /*c_wire_base_f=*/3e-15f);
        check(std::abs(post_cts_large - 180e-15f) < 1e-18f,
              "post-CTS propagated ICG must preserve full measured load");
        const float pre_cts_small = ecc_placeopt::opt::detail::forecastPreCtsIcgLoadCapF(
            /*is_icg_net=*/true, /*is_propagated_clock=*/false, /*sink_cnt=*/3u,
            /*raw_net_cap_f=*/180e-15f, /*c_buf_typ_f=*/4e-15f, /*c_wire_base_f=*/3e-15f);
        check(std::abs(pre_cts_small - 180e-15f) < 1e-18f,
              "small ICG fanout (<=4 sinks) must preserve full measured load");
      }

      // (c) SnappedRepeater_RecomputeLoad & WireFractionCapTargetScale
      {
        const auto snapped = ecc_placeopt::opt::detail::recomputeSnappedSegmentLoad(
            /*from_loc=*/{0, 0}, /*to_loc=*/{100000, 0}, /*safe_loc=*/{50000, 30000},
            /*dbu_per_m=*/1e9, /*wire_cap_per_m=*/200e-12, /*downstream_ref_cap_f=*/5e-15);
        // Manhattan down = |50000-100000| + |30000-0| = 80000 dbu = 80e-6 m -> 16fF + 5fF = 21fF
        check(std::abs(snapped.actual_down_m - 80e-6) < 1e-10,
              "snapped downstream distance must include orthogonal snap displacement");
        check(std::abs(snapped.actual_up_m - 80e-6) < 1e-10,
              "snapped upstream distance must include orthogonal snap displacement");
        check(std::abs(snapped.actual_load_cap_f - 21e-15f) < 1e-18f,
              "snapped load cap must include displaced wire cap + downstream ref cap");

        const float wf_pin_dom = ecc_placeopt::opt::detail::computeWireFractionCapTargetScale(
            /*pin_cap_f=*/90e-15f, /*wire_cap_f=*/10e-15f, /*k_wire=*/1.50f);
        const float wf_wire_dom = ecc_placeopt::opt::detail::computeWireFractionCapTargetScale(
            /*pin_cap_f=*/10e-15f, /*wire_cap_f=*/90e-15f, /*k_wire=*/1.50f);
        const float wf_zero_wire = ecc_placeopt::opt::detail::computeWireFractionCapTargetScale(
            /*pin_cap_f=*/100e-15f, /*wire_cap_f=*/0.0f, /*k_wire=*/1.50f);
        check(std::abs(wf_zero_wire - 1.0f) < 1e-6f, "zero wire cap must keep scale 1.0");
        check(wf_pin_dom > 0.94f && wf_wire_dom < 0.70f,
              "wire-fraction scale must tighten wire-dominated nets while sparing pin-dominated nets");
      }

      // (c2) WireRepeaterProgressGuard: strictly well-founded wire-repeater termination
      {
        using ecc_placeopt::opt::detail::WireRepeaterProgressGuard;

        // 1) Normal unobstructed multi-buffer splitting: 600um wire advancing 180um/step.
        auto g_norm = WireRepeaterProgressGuard::make(600e-6, 10e-15, 1.8e-6, 128u);
        check(g_norm.tryAcceptStep(false, 420e-6, 4e-15), "normal step 1 must accept");
        check(g_norm.tryAcceptStep(false, 240e-6, 4e-15), "normal step 2 must accept");
        check(g_norm.tryAcceptStep(false, 60e-6, 4e-15), "normal step 3 must accept");
        check(g_norm.seg_buffers == 3u, "normal splitting must count exactly 3 steps");

        // 2) Period-2 snap oscillation (macro boundary / congestion ring A <-> B):
        //    even step snaps to 350um with small Cin (2fF), odd step bounces to 354um with
        //    large Cin (12fF). Guard must stop immediately after reaching A (0 bounce buffers!).
        auto g_osc = WireRepeaterProgressGuard::make(400e-6, 12e-15, 1.8e-6, 128u);
        check(g_osc.tryAcceptStep(false, 350e-6, 2e-15), "first advance to macro edge must accept");
        check(!g_osc.tryAcceptStep(false, 354e-6, 12e-15),
              "backward snap bounce to 354um must be rejected before inserting");
        check(!g_osc.tryAcceptStep(false, 350e-6, 2e-15),
              "repeated snap at identical high-water mark 350um must be rejected");
        check(g_osc.seg_buffers == 1u, "period-2 oscillation must cap at 1 repeater");

        // 3) Sub-row crawl along a macro edge (shrinking by 0.2*row_h per step): must halt.
        auto g_crawl = WireRepeaterProgressGuard::make(200e-6, 3e-15, 1.8e-6, 128u);
        check(!g_crawl.tryAcceptStep(false, 199.64e-6, 3e-15),
              "sub-row 0.36um crawl must not count as geometric progress");

        // 4) Zero-advance load-isolation cascade: allows <= 2 strictly decreasing Cin stages,
        //    then stops cleanly even if downstream still violates.
        auto g_iso = WireRepeaterProgressGuard::make(120e-6, 200e-15, 1.8e-6, 128u);
        check(g_iso.tryAcceptStep(true, 120e-6, 15e-15), "zero-adv stage 1 (200fF->15fF) accepts");
        check(g_iso.tryAcceptStep(true, 120e-6, 2e-15), "zero-adv stage 2 (15fF->2fF) accepts");
        check(!g_iso.tryAcceptStep(true, 120e-6, 0.5e-15),
              "zero-adv stage 3 must stop at 2-stage cascade bound");
        check(g_iso.seg_buffers == 2u, "zero-advance isolation must stop at 2 buffers");

        // 5) Hard per-segment cap: never exceeds max_seg_buffers even on tiny valid steps.
        auto g_cap = WireRepeaterProgressGuard::make(500e-6, 3e-15, 1.8e-6, 4u);
        uint32_t accepted = 0;
        for (int k = 1; k <= 20; ++k) {
          if (g_cap.tryAcceptStep(false, 500e-6 - k * 20e-6, 3e-15)) ++accepted;
        }
        check(accepted == 4u, "WireRepeaterProgressGuard must enforce max_seg_buffers cap");
      }

      // (d) PostGrIcgSlewGuard
      {
        ecc_placeopt::flows::PostGrIcgSlewGuardMetrics m;
        m.legal = true;
        m.util_before = 0.96;
        m.util_after = 0.963;
        m.util_cap = 0.985;
        m.ovf_before = 7.5;
        m.ovf_after = 754.0;
        m.setup_wns_before_ps = -12.0;
        m.setup_wns_after_ps = -11.0;
        m.hold_wns_before_ps = 5.0;
        m.hold_wns_after_ps = 5.0;
        m.drv_before = 0;
        m.drv_after = 0;
        const auto d_ovf = ecc_placeopt::flows::evaluatePostGrIcgSlewGuard(m);
        check(!d_ovf.accept && d_ovf.ovf_exploded,
              "PostGrIcgSlewGuard must reject ovf 7.5 -> 754.0 blowup");

        m.ovf_after = 18.0;
        const auto d_ok = ecc_placeopt::flows::evaluatePostGrIcgSlewGuard(m);
        check(d_ok.accept, "PostGrIcgSlewGuard must accept bounded ovf & clean timing");

        m.setup_wns_before_ps = -200.0;
        m.setup_wns_after_ps = -200.0;
        m.raw_r2r_before_ps = 35.0;
        m.raw_r2r_after_ps = -5.0;
        const auto d_r2r = ecc_placeopt::flows::evaluatePostGrIcgSlewGuard(m);
        check(!d_r2r.accept && d_r2r.r2r_regressed,
              "PostGrIcgSlewGuard must reject positive reg2reg turning negative under ICG mask");
      }

      // (e) TransactionalWaveCulpritBisection
      {
        std::vector<ieco::NetId> nets;
        for (ieco::NetId i = 1; i <= 12; ++i) nets.push_back(i);
        constexpr ieco::NetId kCulprit = 7;
        uint32_t trial_count = 0;
        std::vector<ieco::NetId> committed_ids;
        const auto [ok_cnt, skip_cnt] = ecc_placeopt::flows::bisectTransactionalNetWave(
            nets,
            [&](const std::vector<ieco::NetId>& sub) -> bool {
              ++trial_count;
              for (ieco::NetId n : sub) {
                if (n == kCulprit) return false;
              }
              committed_ids.insert(committed_ids.end(), sub.begin(), sub.end());
              return true;
            },
            /*max_trials=*/24u, /*max_initial_chunk=*/32u, /*min_chunk=*/1u);
        check(ok_cnt == 11u && skip_cnt == 1u && committed_ids.size() == 11u,
              "bisectTransactionalNetWave must commit all 11 valid nets and skip only culprit #7");
        check(trial_count <= 24u, "bisectTransactionalNetWave must respect max_trials bound");
        for (ieco::NetId n : committed_ids) {
          check(n != kCulprit, "culprit net must never be committed");
        }
      }

      // (f) PhysHoldReg2RegGuard (unit + live physical hold buffering with tradeoff enabled)
      {
        // Pure helper checks:
        check(ecc_placeopt::opt::detail::physHoldReg2RegViolated(
                  /*initial_raw_r2r=*/40e-12f, /*initial_global=*/-200e-12f,
                  /*cur_raw_r2r=*/-10e-12f, /*setup_margin=*/0.0f, /*is_tradeoff=*/true,
                  /*is_cushion_only=*/false, /*allowed_drop=*/25e-12f),
              "tradeoff buffer must NOT turn positive reg2reg negative under -200ps ICG mask");
        check(ecc_placeopt::opt::detail::physHoldReg2RegViolated(
                  /*initial_raw_r2r=*/40e-12f, /*initial_global=*/-200e-12f,
                  /*cur_raw_r2r=*/10e-12f, /*setup_margin=*/0.0f, /*is_tradeoff=*/false,
                  /*is_cushion_only=*/true, /*allowed_drop=*/1.5e-12f),
              "cushion-only buffer must NOT drop positive reg2reg below 15ps reserve");
        check(!ecc_placeopt::opt::detail::physHoldReg2RegViolated(
                  /*initial_raw_r2r=*/40e-12f, /*initial_global=*/-200e-12f,
                  /*cur_raw_r2r=*/25e-12f, /*setup_margin=*/0.0f, /*is_tradeoff=*/false,
                  /*is_cushion_only=*/true, /*allowed_drop=*/1.5e-12f),
              "PO-T05: cushion-only buffer may spend surplus positive reg2reg above 15ps reserve");
        check(ecc_placeopt::opt::detail::physHoldReg2RegViolated(
                  /*initial_raw_r2r=*/12e-12f, /*initial_global=*/-200e-12f,
                  /*cur_raw_r2r=*/8e-12f, /*setup_margin=*/0.0f, /*is_tradeoff=*/false,
                  /*is_cushion_only=*/true, /*allowed_drop=*/1.5e-12f),
              "cushion-only buffer must protect tight +12ps reg2reg floor");
        check(ecc_placeopt::opt::detail::physHoldReg2RegViolated(
                  /*initial_raw_r2r=*/-15e-12f, /*initial_global=*/-200e-12f,
                  /*cur_raw_r2r=*/-25e-12f, /*setup_margin=*/0.0f, /*is_tradeoff=*/false,
                  /*is_cushion_only=*/false, /*allowed_drop=*/1.5e-12f),
              "safe batch must NOT push masked negative reg2reg down toward -200ps ICG");
        check(ecc_placeopt::opt::detail::physHoldReg2RegViolated(
                  /*initial_raw_r2r=*/-15e-12f, /*initial_global=*/-200e-12f,
                  /*cur_raw_r2r=*/-45e-12f, /*setup_margin=*/0.0f, /*is_tradeoff=*/true,
                  /*is_cushion_only=*/false, /*allowed_drop=*/20e-12f),
              "tradeoff batch must bound drop against initial_raw_r2r, not -200ps global WNS");

        // Live netlist test: tight positive reg2reg (~+30ps) + direct hold violation on the SAME
        // endpoint masked by -200ps ICG setup violation, with zero_area_first=false and
        // enable_zone23_tradeoff=true -> physical hold buffering MUST NOT push reg2reg negative!
        const fs::path ph_dir = tmp / "phys_hold_r2r";
        fs::create_directories(ph_dir);
        const fs::path ph_def = ph_dir / "phys_hold_r2r.def";
        const fs::path ph_sdc = ph_dir / "phys_hold_r2r.sdc";
        const fs::path ph_cfg = ph_dir / "phys_hold_r2r.json";
        const fs::path r2r_cell_lef = tmp / "r2r_cells.lef";
        const fs::path r2r_lib_lvt = tmp / "r2r_lvt.lib";
        // Construct a single-hop tight path: ff_a -> ff_b where setup slack is ~+25ps AND hold
        // slack is ~-15ps (buffer late delay = 50ps would push reg2reg setup to ~-25ps!), masked
        // by an ICG path with ~-200ps setup slack.
        writeText(ph_def, R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN phys_hold_r2r_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 20000 8000 ) ;
ROW r0 core 2000 1000 N DO 80 BY 1 STEP 200 0 ;
ROW r1 core 2000 2000 FS DO 80 BY 1 STEP 200 0 ;
ROW r2 core 2000 3000 N DO 80 BY 1 STEP 200 0 ;
ROW r3 core 2000 4000 FS DO 80 BY 1 STEP 200 0 ;
ROW r4 core 2000 5000 N DO 80 BY 1 STEP 200 0 ;
ROW r5 core 2000 6000 FS DO 80 BY 1 STEP 200 0 ;

PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + FIXED ( 0 4000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- din + NET din + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 2000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- dout + NET dout + DIRECTION OUTPUT + USE SIGNAL + FIXED ( 20000 2000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
END PINS

COMPONENTS 5 ;
- ff_a DFFX1_LVT + PLACED ( 4000 2000 ) FS ;
- ff_b DFFX1_LVT + PLACED ( 8000 2000 ) FS ;
- ff_icg_src DFFX1_LVT + PLACED ( 4000 5000 ) N ;
- u_slow_icg BUFSLOW + PLACED ( 7000 5000 ) N ;
- u_icg ICGX1 + PLACED ( 10000 5000 ) N ;
END COMPONENTS

NETS 6 ;
- clk ( PIN clk ) ( ff_a CK ) ( ff_b CK ) ( ff_icg_src CK ) ( u_icg CK ) + USE CLOCK ;
- din ( PIN din ) ( ff_a D ) ( ff_icg_src D ) ;
- n_ab ( ff_a Q ) ( ff_b D ) ;
- n_icg_a ( ff_icg_src Q ) ( u_slow_icg A ) ;
- n_icg_e ( u_slow_icg Y ) ( u_icg E ) ;
- dout ( ff_b Q ) ( PIN dout ) ;
END NETS
END DESIGN
)DEF");
        // Period = 0.085ns -> ff_a->ff_b delay ~0.042ns + setup 0.020ns => reg2reg slack ~+23ps!
        // Hold constraint 0.055ns vs ~0.042ns => hold slack ~-13ps!
        // ICG path delay ~0.242ns + setup 0.260ns vs 0.085ns => global WNS ~-417ps!
        // Inserting a 0.050ns BUFX1 on n_ab would drop reg2reg from +23ps to -27ps; the reg2reg
        // physical hold guard MUST refuse cannibalizing reg2reg despite the -417ps global ICG mask!
        writeText(ph_sdc, R"SDC(
create_clock -name clk -period 0.085 [get_ports clk]
set_input_delay 0.005 -clock clk [get_ports din]
set_output_delay 0.005 -clock clk [get_ports dout]
)SDC");
        writeText(ph_cfg, std::string("{\"INPUT\":{\"tech_lef_path\":\"") + tech_lef.string() +
                              "\",\"lef_paths\":[\"" + r2r_cell_lef.string() + "\"]}}");
        ecc_placeopt_native::resetData();
        check(ecc_placeopt_native::initConfig({ph_cfg, "", ""}), "ph initConfig");
        check(ecc_placeopt_native::initTechLef(tech_lef), "ph initTechLef");
        check(ecc_placeopt_native::initLef({r2r_cell_lef}), "ph initLef");
        check(ecc_placeopt_native::readDef(ph_def), "ph readDef");
        ecc_placeopt_native::PlaceTimingInputs ph_tin;
        ph_tin.lib_paths = {r2r_lib_lvt};
        ph_tin.sdc_path = ph_sdc;
        ph_tin.timing_mode = "complete";
        ecc_placeopt_native::preparePlaceTiming(ph_tin);

        ieco::EcoSession ph_session;
        check(ph_session.design().attachFromCurrentIdm(), "ph attach IDM");
        check(ph_session.timing().attachFromCurrentIsta(), "ph attach timing");
        auto& pdv = ph_session.design();
        auto& ptv = ph_session.timing();
        ecc_placeopt::analysis::ParasiticEstimator ph_est(pdv, ptv, nullptr);
        ph_est.estimateAllPlacementRc();
        ptv.updateIncremental();

        const auto ph_m0 = ptv.globalMetrics();
        const float ph_r2r_before = ecc_placeopt::opt::detail::computeRawReg2RegSetupWns(pdv, ptv);
        check(ph_m0.setup_wns < -150e-12f && ph_r2r_before > 5e-12f && ph_m0.hold_wns < -5e-12f,
              "Test 8(f) fixture must have deep negative ICG WNS, positive reg2reg, and neg hold");

        const auto ph_scale = ecc_placeopt::analysis::TechDesignScale::calibrate(pdv, ptv);
        ecc_placeopt::legalizer::IncrementalAbacus ph_abacus;
        ph_abacus.init(pdv);
        ecc_placeopt::opt::RepairHoldOptions ph_opts;
        ph_opts.zero_area_first = false;
        ph_opts.enable_zone23_tradeoff = true;
        ph_opts.hold_margin_s = 0.0f;
        ph_opts.max_passes = 2;
        (void)ecc_placeopt::opt::runRepairHold(ph_session, ph_est, ph_scale, &ph_abacus, ph_opts);
        ptv.updateIncremental();
        const float ph_r2r_after = ecc_placeopt::opt::detail::computeRawReg2RegSetupWns(pdv, ptv);
        check(ph_r2r_after >= -2.0e-12f,
              "Physical RepairHold buffering must NEVER turn positive reg2reg negative under ICG mask");
        ph_session.flushAllAndDetach();
      }
      std::cout << "[PASS] DRV/ICG/RC suite: drv_raw_vs_margined + pre_cts_icg + snap_rc + "
                   "wf_scale + icg_guard + wave_bisect + phys_hold_r2r\n";
    }
    // 9. Compound pin-swap, reg2reg WNS, and strict-weak-ordering verification suite:
    //    (a) Compound 2-pair symmetric pin swap (OAI22 / AOI22) dry-run -> rollback ->
    //        atomic replay preserves exact 16-assignment Boolean truth table + rolls back cleanly
    //        on partial failure
    //    (b) computeRawReg2RegSetupWns uses O(1) authoritative groupMetrics() without in2reg
    //        pollution
    //    (c) R05: Adaptive bisectTransactionalNetWave covers N=2365 nets within 24 trials
    //    (d) Strict weak ordering quantized slack comparator never cycles on {0, 1.5, 3}ps
    {
      // (a) Compound Pin-Swap Atomic Replay & Exhaustive Truth-Table Check
      if (ieco::TimingView::isOpenStaAvailable()) {
        const fs::path b01_dir = tmp / "b01_oai22";
        fs::create_directories(b01_dir);
        const fs::path b01_lef = b01_dir / "b01_cells.lef";
        const fs::path b01_lib = b01_dir / "b01_cells.lib";
        const fs::path b01_def = b01_dir / "b01_design.def";
        const fs::path b01_sdc = b01_dir / "b01_design.sdc";
        const fs::path b01_cfg = b01_dir / "b01_db.json";
        writeText(b01_lef, R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
MACRO OAI22X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A0 DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A0
  PIN A1 DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.4 0.35 0.6 ; END END A1
  PIN B0 DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.45 0.4 0.55 0.6 ; END END B0
  PIN B1 DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.65 0.4 0.75 0.6 ; END END B1
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.00 0.4 1.10 0.6 ; END END Y
END OAI22X1
MACRO AOI22X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A0 DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A0
  PIN A1 DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.4 0.35 0.6 ; END END A1
  PIN B0 DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.45 0.4 0.55 0.6 ; END END B0
  PIN B1 DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.65 0.4 0.75 0.6 ; END END B1
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.00 0.4 1.10 0.6 ; END END Y
END AOI22X1
MACRO DFFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END D
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.40 0.4 0.50 0.6 ; END END CK
  PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.40 0.4 1.50 0.6 ; END END Q
END DFFX1
END LIBRARY
)LEF");
        // Asymmetric arc delays: A0/A1 are slow (0.120ns), B0/B1 are fast (0.020ns), so swapping
        // (A0,A1) <-> (B0,B1) speeds up the critical A0 input without altering Boolean function!
        writeText(b01_lib, R"LIB(library (b01_lib) {
  delay_model : table_lookup;
  time_unit : "1ns";
  voltage_unit : "1V";
  current_unit : "1mA";
  pulling_resistance_unit : "1kohm";
  capacitive_load_unit (1, pf);
  leakage_power_unit : "1nW";
  nom_process : 1; nom_temperature : 25; nom_voltage : 1.0;
  slew_lower_threshold_pct_rise : 20; slew_upper_threshold_pct_rise : 80;
  slew_lower_threshold_pct_fall : 20; slew_upper_threshold_pct_fall : 80;
  input_threshold_pct_rise : 50; input_threshold_pct_fall : 50;
  output_threshold_pct_rise : 50; output_threshold_pct_fall : 50;
  lu_table_template (t2x2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.005, 0.200");
    index_2 ("0.001, 0.100");
  }
  lu_table_template (c2x2) {
    variable_1 : constrained_pin_transition;
    variable_2 : related_pin_transition;
    index_1 ("0.005, 0.200");
    index_2 ("0.005, 0.200");
  }
  cell (OAI22X1) {
    area : 1.2; cell_leakage_power : 20.0;
    pin (A0) { direction : input; capacitance : 0.003; }
    pin (A1) { direction : input; capacitance : 0.003; }
    pin (B0) { direction : input; capacitance : 0.003; }
    pin (B1) { direction : input; capacitance : 0.003; }
    pin (Y) {
      direction : output; function : "(!A0 * !A1) + (!B0 * !B1)";
      max_capacitance : 0.200; max_transition : 0.500;
      timing () {
        related_pin : "A0"; timing_sense : negative_unate;
        cell_rise (t2x2) { values ("0.120, 0.140", "0.130, 0.150"); }
        cell_fall (t2x2) { values ("0.120, 0.140", "0.130, 0.150"); }
        rise_transition (t2x2) { values ("0.020, 0.040", "0.025, 0.045"); }
        fall_transition (t2x2) { values ("0.020, 0.040", "0.025, 0.045"); }
      }
      timing () {
        related_pin : "A1"; timing_sense : negative_unate;
        cell_rise (t2x2) { values ("0.120, 0.140", "0.130, 0.150"); }
        cell_fall (t2x2) { values ("0.120, 0.140", "0.130, 0.150"); }
        rise_transition (t2x2) { values ("0.020, 0.040", "0.025, 0.045"); }
        fall_transition (t2x2) { values ("0.020, 0.040", "0.025, 0.045"); }
      }
      timing () {
        related_pin : "B0"; timing_sense : negative_unate;
        cell_rise (t2x2) { values ("0.020, 0.030", "0.022, 0.035"); }
        cell_fall (t2x2) { values ("0.020, 0.030", "0.022, 0.035"); }
        rise_transition (t2x2) { values ("0.015, 0.030", "0.018, 0.035"); }
        fall_transition (t2x2) { values ("0.015, 0.030", "0.018, 0.035"); }
      }
      timing () {
        related_pin : "B1"; timing_sense : negative_unate;
        cell_rise (t2x2) { values ("0.020, 0.030", "0.022, 0.035"); }
        cell_fall (t2x2) { values ("0.020, 0.030", "0.022, 0.035"); }
        rise_transition (t2x2) { values ("0.015, 0.030", "0.018, 0.035"); }
        fall_transition (t2x2) { values ("0.015, 0.030", "0.018, 0.035"); }
      }
    }
  }
  cell (AOI22X1) {
    area : 1.2; cell_leakage_power : 20.0;
    pin (A0) { direction : input; capacitance : 0.003; }
    pin (A1) { direction : input; capacitance : 0.003; }
    pin (B0) { direction : input; capacitance : 0.003; }
    pin (B1) { direction : input; capacitance : 0.003; }
    pin (Y) {
      direction : output; function : "!((A0 * A1) + (B0 * B1))";
      max_capacitance : 0.200; max_transition : 0.500;
      timing () {
        related_pin : "A0"; timing_sense : negative_unate;
        cell_rise (t2x2) { values ("0.120, 0.140", "0.130, 0.150"); }
        cell_fall (t2x2) { values ("0.120, 0.140", "0.130, 0.150"); }
        rise_transition (t2x2) { values ("0.020, 0.040", "0.025, 0.045"); }
        fall_transition (t2x2) { values ("0.020, 0.040", "0.025, 0.045"); }
      }
      timing () {
        related_pin : "A1"; timing_sense : negative_unate;
        cell_rise (t2x2) { values ("0.120, 0.140", "0.130, 0.150"); }
        cell_fall (t2x2) { values ("0.120, 0.140", "0.130, 0.150"); }
        rise_transition (t2x2) { values ("0.020, 0.040", "0.025, 0.045"); }
        fall_transition (t2x2) { values ("0.020, 0.040", "0.025, 0.045"); }
      }
      timing () {
        related_pin : "B0"; timing_sense : negative_unate;
        cell_rise (t2x2) { values ("0.020, 0.030", "0.022, 0.035"); }
        cell_fall (t2x2) { values ("0.020, 0.030", "0.022, 0.035"); }
        rise_transition (t2x2) { values ("0.015, 0.030", "0.018, 0.035"); }
        fall_transition (t2x2) { values ("0.015, 0.030", "0.018, 0.035"); }
      }
      timing () {
        related_pin : "B1"; timing_sense : negative_unate;
        cell_rise (t2x2) { values ("0.020, 0.030", "0.022, 0.035"); }
        cell_fall (t2x2) { values ("0.020, 0.030", "0.022, 0.035"); }
        rise_transition (t2x2) { values ("0.015, 0.030", "0.018, 0.035"); }
        fall_transition (t2x2) { values ("0.015, 0.030", "0.018, 0.035"); }
      }
    }
  }
  cell (DFFX1) {
    area : 1.6; cell_leakage_power : 50.0;
    ff (IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin (CK) { direction : input; clock : true; capacitance : 0.003; }
    pin (D) {
      direction : input; capacitance : 0.002;
      timing () {
        related_pin : "CK"; timing_type : setup_rising;
        rise_constraint (c2x2) { values ("0.020, 0.020", "0.020, 0.020"); }
        fall_constraint (c2x2) { values ("0.020, 0.020", "0.020, 0.020"); }
      }
      timing () {
        related_pin : "CK"; timing_type : hold_rising;
        rise_constraint (c2x2) { values ("0.005, 0.005", "0.005, 0.005"); }
        fall_constraint (c2x2) { values ("0.005, 0.005", "0.005, 0.005"); }
      }
    }
    pin (Q) {
      direction : output; function : "IQ"; max_capacitance : 0.200; max_transition : 0.500;
      timing () {
        related_pin : "CK"; timing_type : rising_edge;
        cell_rise (t2x2) { values ("0.030, 0.045", "0.035, 0.050"); }
        cell_fall (t2x2) { values ("0.030, 0.045", "0.035, 0.050"); }
        rise_transition (t2x2) { values ("0.015, 0.030", "0.018, 0.035"); }
        fall_transition (t2x2) { values ("0.015, 0.030", "0.018, 0.035"); }
      }
    }
  }
}
)LIB");
        writeText(b01_def, R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN b01_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 20000 8000 ) ;
ROW r0 core 2000 1000 N DO 80 BY 1 STEP 200 0 ;
ROW r1 core 2000 2000 FS DO 80 BY 1 STEP 200 0 ;
ROW r2 core 2000 3000 N DO 80 BY 1 STEP 200 0 ;
ROW r3 core 2000 4000 FS DO 80 BY 1 STEP 200 0 ;

PINS 8 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + FIXED ( 0 4000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- oai_a0 + NET oai_a0 + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 1000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- aoi_a0 + NET aoi_a0 + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 1500 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- in_a1 + NET in_a1 + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 2000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- in_b0 + NET in_b0 + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 3000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- in_b1 + NET in_b1 + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 5000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- out_oai + NET out_oai + DIRECTION OUTPUT + USE SIGNAL + FIXED ( 20000 2000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- out_aoi + NET out_aoi + DIRECTION OUTPUT + USE SIGNAL + FIXED ( 20000 3000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
END PINS

COMPONENTS 5 ;
- u_oai OAI22X1 + PLACED ( 6000 2000 ) FS ;
- u_aoi AOI22X1 + PLACED ( 6000 3000 ) N ;
- ff_oai DFFX1 + PLACED ( 10000 2000 ) FS ;
- ff_aoi DFFX1 + PLACED ( 10000 3000 ) N ;
- ff_r2r DFFX1 + PLACED ( 14000 2000 ) FS ;
END COMPONENTS

NETS 11 ;
- clk ( PIN clk ) ( ff_oai CK ) ( ff_aoi CK ) ( ff_r2r CK ) + USE CLOCK ;
- oai_a0 ( PIN oai_a0 ) ( u_oai A0 ) ;
- aoi_a0 ( PIN aoi_a0 ) ( u_aoi A0 ) ;
- in_a1 ( PIN in_a1 ) ( u_oai A1 ) ( u_aoi A1 ) ;
- in_b0 ( PIN in_b0 ) ( u_oai B0 ) ( u_aoi B0 ) ;
- in_b1 ( PIN in_b1 ) ( u_oai B1 ) ( u_aoi B1 ) ;
- n_oai ( u_oai Y ) ( ff_oai D ) ;
- n_aoi ( u_aoi Y ) ( ff_aoi D ) ;
- n_r2r ( ff_oai Q ) ( ff_r2r D ) ;
- out_oai ( ff_r2r Q ) ( PIN out_oai ) ;
- out_aoi ( ff_aoi Q ) ( PIN out_aoi ) ;
END NETS
END DESIGN
)DEF");
        // Make oai_a0/aoi_a0 late (0.100ns arrival) vs in_a1/b0/b1 early (0.010ns arrival), period 0.200ns:
        // OAI22/AOI22 A0 path = 0.100 + 0.120 + 0.020 = 0.240ns (in2reg slack -40ps).
        // Meanwhile reg2reg path ff_oai -> ff_r2r = 0.035 + 0.020 = 0.055ns (reg2reg slack +145ps)!
        // Swapping (A0,A1) <-> (B0,B1) moves oai_a0/aoi_a0 onto fast B0 (0.020ns), saving +90ps!
        writeText(b01_sdc, R"SDC(
create_clock -name clk -period 0.200 [get_ports clk]
set_input_delay 0.100 -clock clk [get_ports oai_a0]
set_input_delay 0.100 -clock clk [get_ports aoi_a0]
set_input_delay 0.010 -clock clk [get_ports in_a1]
set_input_delay 0.010 -clock clk [get_ports in_b0]
set_input_delay 0.010 -clock clk [get_ports in_b1]
set_output_delay 0.010 -clock clk [get_ports out_oai]
set_output_delay 0.010 -clock clk [get_ports out_aoi]
)SDC");
        writeText(b01_cfg, std::string("{\"INPUT\":{\"tech_lef_path\":\"") + tech_lef.string() +
                               "\",\"lef_paths\":[\"" + b01_lef.string() + "\"]}}");
        ecc_placeopt_native::resetData();
        check(ecc_placeopt_native::initConfig({b01_cfg, "", ""}), "b01 initConfig");
        check(ecc_placeopt_native::initTechLef(tech_lef), "b01 initTechLef");
        check(ecc_placeopt_native::initLef({b01_lef}), "b01 initLef");
        check(ecc_placeopt_native::readDef(b01_def), "b01 readDef");

        ieco::EcoSession b01_session;
        check(b01_session.design().attachFromCurrentIdm(), "b01 attach IDM");
        ieco::OpenStaAttachConfig ocfg;
        ocfg.max_lib_paths = {b01_lib.string()};
        ocfg.min_lib_paths = {b01_lib.string()};
        ocfg.sdc_path = b01_sdc.string();
        ocfg.top_module_name = "b01_top";
        ocfg.propagate_all_clocks = false;
        ocfg.thread_count = 2;
        check(b01_session.timing().attachFromOpenSta(ocfg), "b01 attach OpenSTA");
        auto& bdv = b01_session.design();
        auto& btv = b01_session.timing();
        ecc_placeopt::analysis::ParasiticEstimator b01_est(bdv, btv, nullptr);
        b01_est.estimateAllPlacementRc();
        btv.updateIncremental();

        // reg2reg check: in2reg WNS is negative (~-40ps), while reg2reg (ff_oai->ff_r2r) is positive
        // (~+140ps). computeRawReg2RegSetupWns MUST use O(1) groupMetrics().reg2reg and NOT be
        // polluted by the negative in2reg paths terminating at ff_oai/ff_aoi!
        const auto b06_gm = btv.globalMetrics();
        const float b06_r2r = ecc_placeopt::opt::detail::computeRawReg2RegSetupWns(bdv, btv);
        check(b06_gm.setup_wns < -10e-12f && b06_r2r > 50e-12f,
              "computeRawReg2RegSetupWns must return positive reg2reg WNS unpolluted by in2reg");

        ecc_placeopt::opt::CellCandidates b01_cands;
        b01_cands.build(bdv, btv, /*respect_dont_use=*/true);
        ecc_placeopt::analysis::LocalConeEvaluator b01_eval(b01_session, b01_est, nullptr);

        auto verifyCompoundSwap = [&](const char* inst_name, bool is_oai22) {
          const ieco::InstId inst = bdv.findInst(inst_name);
          check(inst != ieco::kInvalidId, std::string("findInst ") + inst_name);
          auto netByTerm = [&](std::string_view t) -> ieco::NetId {
            for (ieco::PinId p : bdv.instPins(inst)) {
              if (bdv.isPinAlive(p) && bdv.pinTermName(p) == t) return bdv.pinNet(p);
            }
            return ieco::kInvalidId;
          };
          const ieco::NetId orig_a0 = netByTerm("A0");
          const ieco::NetId orig_a1 = netByTerm("A1");
          const ieco::NetId orig_b0 = netByTerm("B0");
          const ieco::NetId orig_b1 = netByTerm("B1");

          ecc_placeopt::opt::SetupOpOptions sopts;
          sopts.dry_run = true;
          sopts.unlock_aggressive_ops = true;
          sopts.check_hold = false;
          const auto out = ecc_placeopt::opt::trySwapEquivalentPins(inst, b01_eval, sopts, &b01_cands);
          check(!out.committed, "dry_run pin swap must not commit");
          check(out.pin_perm.pair_count == 2u,
                std::string(inst_name) + " dry_run must capture BOTH pairs");
          // Verify dry_run rolled back to exact original wiring
          check(netByTerm("A0") == orig_a0 && netByTerm("A1") == orig_a1 &&
                    netByTerm("B0") == orig_b0 && netByTerm("B1") == orig_b1,
                "dry_run must restore original wiring");

          // Verify atomic rollback when 2nd pair is invalid (first pair must NOT stay swapped!)
          ecc_placeopt::opt::detail::PinPermutation bad_perm = out.pin_perm;
          bad_perm.pairs[1].second = ieco::kInvalidId;
          check(!ecc_placeopt::opt::detail::applyPinPermutationAtomic(bdv, inst, bad_perm),
                "applyPinPermutationAtomic must reject invalid second pair");
          check(netByTerm("A0") == orig_a0 && netByTerm("A1") == orig_a1 &&
                    netByTerm("B0") == orig_b0 && netByTerm("B1") == orig_b1,
                "failed atomic permutation must leave original wiring untouched");

          // Replay full 2-pair permutation atomically
          std::vector<ieco::NetId> swapped_nets;
          check(ecc_placeopt::opt::detail::applyPinPermutationAtomic(bdv, inst, out.pin_perm,
                                                                     &swapped_nets),
                "applyPinPermutationAtomic must succeed on valid 2-pair permutation");
          check(swapped_nets.size() == 4u, "2-pair swap must report all 4 affected nets");

          const ieco::NetId new_a0 = netByTerm("A0");
          const ieco::NetId new_a1 = netByTerm("A1");
          const ieco::NetId new_b0 = netByTerm("B0");
          const ieco::NetId new_b1 = netByTerm("B1");
          check(new_a0 != orig_a0 && new_a1 != orig_a1,
                "BOTH pairs must have swapped on replay (never single-pair A0<->B0!)");

          // Exhaustive 16-assignment Boolean equivalence proof:
          // Map each original net to a bit index 0..3 and evaluate gate truth table before vs after!
          auto bitOf = [&](ieco::NetId n, int mask) -> bool {
            if (n == orig_a0) return (mask & 1) != 0;
            if (n == orig_a1) return (mask & 2) != 0;
            if (n == orig_b0) return (mask & 4) != 0;
            if (n == orig_b1) return (mask & 8) != 0;
            throw std::runtime_error("unexpected net after pin swap");
          };
          auto evalGate = [&](bool a0, bool a1, bool b0, bool b1) -> bool {
            if (is_oai22) return (!a0 && !a1) || (!b0 && !b1);
            return !((a0 && a1) || (b0 && b1));
          };
          for (int mask = 0; mask < 16; ++mask) {
            const bool y_orig = evalGate(bitOf(orig_a0, mask), bitOf(orig_a1, mask),
                                         bitOf(orig_b0, mask), bitOf(orig_b1, mask));
            const bool y_new = evalGate(bitOf(new_a0, mask), bitOf(new_a1, mask),
                                        bitOf(new_b0, mask), bitOf(new_b1, mask));
            check(y_orig == y_new,
                  std::string(inst_name) + " Boolean equivalence failed at mask=" +
                      std::to_string(mask));
          }
        };
        verifyCompoundSwap("u_oai", /*is_oai22=*/true);
        verifyCompoundSwap("u_aoi", /*is_oai22=*/false);
        b01_session.flushAllAndDetach();

        // (a2) E2E non-Bonn (`enable_bonn_roi=false`) runRepairSetup &
        // runZeroDispSetupPolish replay truth-table proofs (both legacy PendingGateEdit paths!)
        auto runNonBonnPinSwapE2e = [&](bool use_polish_path) {
          ecc_placeopt_native::resetData();
          check(ecc_placeopt_native::initConfig({b01_cfg, "", ""}), "f01 initConfig");
          check(ecc_placeopt_native::initTechLef(tech_lef), "f01 initTechLef");
          check(ecc_placeopt_native::initLef({b01_lef}), "f01 initLef");
          check(ecc_placeopt_native::readDef(b01_def), "f01 readDef");

          ieco::EcoSession f01_session;
          check(f01_session.design().attachFromCurrentIdm(), "f01 attach IDM");
          check(f01_session.timing().attachFromOpenSta(ocfg), "f01 attach OpenSTA");
          auto& fdv = f01_session.design();
          auto& ftv = f01_session.timing();
          ecc_placeopt::analysis::ParasiticEstimator f01_est(fdv, ftv, nullptr);
          f01_est.estimateAllPlacementRc();
          ftv.updateIncremental();

          auto snapshotTerms = [&](const char* iname) {
            const ieco::InstId inst = fdv.findInst(iname);
            check(inst != ieco::kInvalidId, std::string("f01 findInst ") + iname);
            auto netByTerm = [&](std::string_view t) -> ieco::NetId {
              for (ieco::PinId p : fdv.instPins(inst)) {
                if (fdv.isPinAlive(p) && fdv.pinTermName(p) == t) return fdv.pinNet(p);
              }
              return ieco::kInvalidId;
            };
            return std::array<ieco::NetId, 4>{netByTerm("A0"), netByTerm("A1"), netByTerm("B0"),
                                              netByTerm("B1")};
          };
          const auto orig_oai = snapshotTerms("u_oai");
          const auto orig_aoi = snapshotTerms("u_aoi");

          ecc_placeopt::opt::CellCandidates f01_cands;
          f01_cands.build(fdv, ftv, /*respect_dont_use=*/true);
          ecc_placeopt::analysis::LocalConeEvaluator f01_eval(f01_session, f01_est, nullptr);
          const auto f01_scale = ecc_placeopt::analysis::TechDesignScale::calibrate(fdv, ftv);

          ecc_placeopt::opt::RepairSetupOptions rs_opts;
          rs_opts.enable_bonn_roi = false;
          rs_opts.allow_pin_swap = true;
          rs_opts.allow_unbuffer = false;
          rs_opts.allow_logic_restructure = false;
          rs_opts.allow_load_downsize = false;
          rs_opts.allow_vg_rebuffer = false;
          rs_opts.zero_displacement_only = true;
          rs_opts.unlock_aggressive_ops = true;
          rs_opts.check_hold = false;
          rs_opts.max_passes = 2;

          if (!use_polish_path) {
            const auto rs_res = ecc_placeopt::opt::runRepairSetup(
                f01_eval, f01_scale, f01_cands, nullptr, rs_opts);
            check(rs_res.pin_swaps >= 2u,
                  "non-Bonn runRepairSetup must commit both 2-pair pin swaps");
          } else {
            const auto pol_res = ecc_placeopt::opt::runZeroDispSameFootprintPolish(
                f01_eval, f01_cands, /*hold_margin_s=*/-1.0f, /*max_swaps=*/64u,
                /*slack_cutoff_s=*/0.0f, /*vt_only_pin_identical=*/false,
                /*enforce_local_hold_floor=*/false);
            (void)pol_res;
          }

          auto check16Rows = [&](const char* iname, bool is_oai22,
                                 const std::array<ieco::NetId, 4>& orig) {
            const auto cur = snapshotTerms(iname);
            if (!use_polish_path) {
              check(cur[0] != orig[0] && cur[1] != orig[1],
                    std::string("pin-swap ") + iname + " must swap BOTH pairs in E2E replay");
            }
            auto bitOf = [&](ieco::NetId n, int mask) -> bool {
              if (n == orig[0]) return (mask & 1) != 0;
              if (n == orig[1]) return (mask & 2) != 0;
              if (n == orig[2]) return (mask & 4) != 0;
              if (n == orig[3]) return (mask & 8) != 0;
              throw std::runtime_error("unexpected net after E2E pin swap");
            };
            auto evalGate = [&](bool a0, bool a1, bool b0, bool b1) -> bool {
              if (is_oai22) return (!a0 && !a1) || (!b0 && !b1);
              return !((a0 && a1) || (b0 && b1));
            };
            for (int mask = 0; mask < 16; ++mask) {
              const bool y0 = evalGate(bitOf(orig[0], mask), bitOf(orig[1], mask),
                                       bitOf(orig[2], mask), bitOf(orig[3], mask));
              const bool y1 = evalGate(bitOf(cur[0], mask), bitOf(cur[1], mask),
                                       bitOf(cur[2], mask), bitOf(cur[3], mask));
              check(y0 == y1, std::string("E2E Boolean mismatch on ") + iname);
            }
          };
          check16Rows("u_oai", /*is_oai22=*/true, orig_oai);
          check16Rows("u_aoi", /*is_oai22=*/false, orig_aoi);
          f01_session.flushAllAndDetach();
        };
        runNonBonnPinSwapE2e(/*use_polish_path=*/false);
        runNonBonnPinSwapE2e(/*use_polish_path=*/true);
        std::cout << "[PASS] Compound pin-swap OAI22/AOI22 truth tables\n";
      } else {
        std::cout << "[SKIP] Compound pin-swap replay (OpenSTA not built)\n";
      }

      // (b) R05: Adaptive bisectTransactionalNetWave covers N=2365 nets within 24 trials
      {
        std::vector<ieco::NetId> big_nets;
        big_nets.reserve(2365u);
        for (ieco::NetId i = 1; i <= 2365; ++i) big_nets.push_back(i);
        constexpr ieco::NetId kBigCulprit = 1777;
        uint32_t trials = 0;
        bool saw_culprit_committed = false;
        const auto [ok_cnt, skip_cnt] = ecc_placeopt::flows::bisectTransactionalNetWave(
            big_nets,
            [&](const std::vector<ieco::NetId>& sub) -> bool {
              ++trials;
              for (ieco::NetId n : sub) {
                if (n == kBigCulprit) return false;
              }
              for (ieco::NetId n : sub) {
                if (n == kBigCulprit) saw_culprit_committed = true;
              }
              return true;
            },
            /*max_trials=*/24u, /*max_initial_chunk=*/32u, /*min_chunk=*/1u);
        check(!saw_culprit_committed, "culprit net must never be committed");
        check(ok_cnt >= 2300u && trials <= 24u,
              "adaptive bisection must cover >2300/2365 nets within 24 trials (not stuck at 768!)");
      }

      // (c) safe probe limit scaling & strict weak ordering quantized buckets
      {
        auto scaleProbeLimitSafe = [](uint32_t cone_n, uint32_t base_limit, uint32_t divisor,
                                      uint32_t max_lim) -> uint32_t {
          if (base_limit == 0u) return 0u;
          return std::max(base_limit, std::min(cone_n / std::max<uint32_t>(1u, divisor), max_lim));
        };
        check(scaleProbeLimitSafe(1000u, 128u, 64u, 40u) == 128u,
              "base_limit > max_lim must return base_limit without std::clamp UB");
        check(scaleProbeLimitSafe(1000u, 48u, 96u, 28u) == 48u,
              "48 > 28 must return 48 cleanly");

        struct SItem { float slack; int dist; size_t id; };
        std::vector<SItem> items{{0.0e-12f, 3, 0}, {1.5e-12f, 2, 1}, {3.0e-12f, 1, 2}};
        auto cmp = [](const SItem& a, const SItem& b) {
          const int64_t ba = static_cast<int64_t>(std::floor(static_cast<double>(a.slack) / 2.0e-12));
          const int64_t bb = static_cast<int64_t>(std::floor(static_cast<double>(b.slack) / 2.0e-12));
          if (ba != bb) return ba > bb;
          if (a.dist != b.dist) return a.dist > b.dist;
          return a.id < b.id;
        };
        // Verify irreflexivity, asymmetry, and transitivity across all 3! pairs
        for (size_t i = 0; i < 3; ++i) {
          check(!cmp(items[i], items[i]), "comparator must be irreflexive");
          for (size_t j = 0; j < 3; ++j) {
            if (cmp(items[i], items[j])) check(!cmp(items[j], items[i]), "asymmetry");
            for (size_t k = 0; k < 3; ++k) {
              if (cmp(items[i], items[j]) && cmp(items[j], items[k])) {
                check(cmp(items[i], items[k]), "comparator must be transitive");
              }
            }
          }
        }
      }
      std::cout << "[PASS] R05_adaptive_2365_bisect + B10_B11_invariants\n";
    }

    // -------------------------------------------------------------------------
    // Test 10: RepairDesign live input-net parent-guard verification
    //          guard invalidation after applyBufferTree in risk-sorted mode) +
    //          Real negative hold tier-retry closure past 4 failing DLY tiers!
    // -------------------------------------------------------------------------
    if (ieco::TimingView::isOpenStaAvailable()) {
      // (a) Upstream net `n_up` (strong driver max_cap=0.200pF, long wire) is
      // buffered FIRST in risk-sorted mode by weak buffer `BUF_WEAK` (max_cap=0.030pF),
      // moving `u_down/A` onto new buffer net `N1`. Downstream `u_down` (`INV_X1` ->
      // `INV_X4`, Cin 0.002 -> 0.050pF) MUST validate against live `N1` (rejecting
      // `INV_X4` because 0.050 > 0.030) instead of stale frozen `n_up`!
      {
        const fs::path f04_lib = tmp / "f04_cells.lib";
        const fs::path f04_lef = tmp / "f04_cells.lef";
        const fs::path f04_def = tmp / "f04_design.def";
        const fs::path f04_sdc = tmp / "f04_design.sdc";
        const fs::path f04_cfg = tmp / "f04_cfg.json";
        writeText(f04_lib, R"LIB(
library(f04_lib) {
  delay_model : table_lookup;
  time_unit : "1ns";
  voltage_unit : "1V";
  current_unit : "1mA";
  pulling_resistance_unit : "1kohm";
  capacitive_load_unit(1, pf);
  nom_process : 1.0; nom_temperature : 25.0; nom_voltage : 1.0;
  slew_lower_threshold_pct_fall : 20.0; slew_upper_threshold_pct_fall : 80.0;
  slew_lower_threshold_pct_rise : 20.0; slew_upper_threshold_pct_rise : 80.0;
  input_threshold_pct_fall : 50.0; input_threshold_pct_rise : 50.0;
  output_threshold_pct_fall : 50.0; output_threshold_pct_rise : 50.0;
  default_max_transition : 1.0;
  lu_table_template(d2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.01, 0.50");
    index_2 ("0.002, 0.250");
  }
  cell(NAND2_BIG) {
    area : 4.0;
    pin(A) { direction : input; capacitance : 0.002; }
    pin(B) { direction : input; capacitance : 0.002; }
    pin(Y) {
      direction : output; function : "!(A & B)"; max_capacitance : 0.120;
      timing() {
        related_pin : "A"; timing_sense : negative_unate;
        cell_rise(d2) { values("0.02, 0.05", "0.03, 0.06"); }
        cell_fall(d2) { values("0.02, 0.05", "0.03, 0.06"); }
        rise_transition(d2) { values("0.01, 0.04", "0.02, 0.05"); }
        fall_transition(d2) { values("0.01, 0.04", "0.02, 0.05"); }
      }
      timing() {
        related_pin : "B"; timing_sense : negative_unate;
        cell_rise(d2) { values("0.02, 0.05", "0.03, 0.06"); }
        cell_fall(d2) { values("0.02, 0.05", "0.03, 0.06"); }
        rise_transition(d2) { values("0.01, 0.04", "0.02, 0.05"); }
        fall_transition(d2) { values("0.01, 0.04", "0.02, 0.05"); }
      }
    }
  }
  cell(BUF_WEAK) {
    area : 1.0;
    pin(A) { direction : input; capacitance : 0.002; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.054;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2) { values("0.03, 0.12", "0.04, 0.14"); }
        cell_fall(d2) { values("0.03, 0.12", "0.04, 0.14"); }
        rise_transition(d2) { values("0.02, 0.10", "0.03, 0.12"); }
        fall_transition(d2) { values("0.02, 0.10", "0.03, 0.12"); }
      }
    }
  }
  cell(INV_X1) {
    area : 1.0;
    pin(A) { direction : input; capacitance : 0.002; }
    pin(Y) {
      direction : output; function : "!A"; max_capacitance : 0.026;
      timing() {
        related_pin : "A"; timing_sense : negative_unate;
        cell_rise(d2) { values("0.03, 0.25", "0.04, 0.28"); }
        cell_fall(d2) { values("0.03, 0.25", "0.04, 0.28"); }
        rise_transition(d2) { values("0.02, 0.20", "0.03, 0.24"); }
        fall_transition(d2) { values("0.02, 0.20", "0.03, 0.24"); }
      }
    }
  }
  cell(INV_X4) {
    area : 4.0;
    pin(A) { direction : input; capacitance : 0.055; }
    pin(Y) {
      direction : output; function : "!A"; max_capacitance : 0.200;
      timing() {
        related_pin : "A"; timing_sense : negative_unate;
        cell_rise(d2) { values("0.02, 0.05", "0.03, 0.06"); }
        cell_fall(d2) { values("0.02, 0.05", "0.03, 0.06"); }
        rise_transition(d2) { values("0.01, 0.04", "0.02, 0.05"); }
        fall_transition(d2) { values("0.01, 0.04", "0.02, 0.05"); }
      }
    }
  }
  cell(DFFX1) {
    area : 4.0;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.002; }
    pin(D) {
      direction : input; capacitance : 0.002;
      timing() {
        related_pin : "CK"; timing_type : setup_rising;
        rise_constraint(scalar) { values("0.020"); }
        fall_constraint(scalar) { values("0.020"); }
      }
      timing() {
        related_pin : "CK"; timing_type : hold_rising;
        rise_constraint(scalar) { values("0.005"); }
        fall_constraint(scalar) { values("0.005"); }
      }
    }
    pin(Q) {
      direction : output; function : "IQ"; max_capacitance : 0.100;
      timing() {
        related_pin : "CK"; timing_type : rising_edge;
        cell_rise(d2) { values("0.03, 0.06", "0.04, 0.07"); }
        cell_fall(d2) { values("0.03, 0.06", "0.04, 0.07"); }
        rise_transition(d2) { values("0.01, 0.04", "0.02, 0.05"); }
        fall_transition(d2) { values("0.01, 0.04", "0.02, 0.05"); }
      }
    }
  }
}
)LIB");
        writeText(f04_lef, R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
MACRO NAND2_BIG
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.8 BY 1.0 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.0 0.0 0.1 0.1 ; END END A
  PIN B DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.2 0.0 0.3 0.1 ; END END B
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.6 0.0 0.7 0.1 ; END END Y
END NAND2_BIG
MACRO BUF_WEAK
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.2 BY 1.0 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.0 0.0 0.1 0.1 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.1 0.0 0.2 0.1 ; END END Y
END BUF_WEAK
MACRO INV_X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.2 BY 1.0 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.0 0.0 0.1 0.1 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.1 0.0 0.2 0.1 ; END END Y
END INV_X1
MACRO INV_X4
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.8 BY 1.0 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.0 0.0 0.1 0.1 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.6 0.0 0.7 0.1 ; END END Y
END INV_X4
MACRO DFFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.8 BY 1.0 ; SYMMETRY X Y ; SITE core ;
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.0 0.0 0.1 0.1 ; END END CK
  PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.2 0.0 0.3 0.1 ; END END D
  PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.6 0.0 0.7 0.1 ; END END Q
END DFFX1
END LIBRARY
)LEF");
        // n_up spans 600um (~0.120pF wire cap < 0.200pF raw_max_cap, so frozen parent guard
        // allows +0.070pF, while wire-fraction risk triggers applyBufferTree() FIRST!).
        // n_down spans 120um (~0.024pF > 0.020pF INV_X1 max_cap, lower risk_ratio than n_up).
        writeText(f04_def, R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN f04_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 1100000 10000 ) ;
ROW r0 core 2000 1000 N DO 5400 BY 1 STEP 200 0 ;
ROW r1 core 2000 2000 FS DO 5400 BY 1 STEP 200 0 ;
ROW r2 core 2000 3000 N DO 5400 BY 1 STEP 200 0 ;
ROW r3 core 2000 4000 FS DO 5400 BY 1 STEP 200 0 ;

PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + FIXED ( 0 4000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- in0 + NET in0 + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 1000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- out0 + NET out0 + DIRECTION OUTPUT + USE SIGNAL + FIXED ( 1100000 2000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
END PINS

COMPONENTS 4 ;
- ff_in DFFX1 + PLACED ( 2000 2000 ) FS ;
- u_parent NAND2_BIG + PLACED ( 4000 2000 ) FS ;
- u_down INV_X1 + PLACED ( 454000 2000 ) FS ;
- ff_out DFFX1 + PLACED ( 544000 2000 ) FS ;
END COMPONENTS

NETS 6 ;
- clk ( PIN clk ) ( ff_in CK ) ( ff_out CK ) + USE CLOCK ;
- in0 ( PIN in0 ) ( ff_in D ) ;
- n_in ( ff_in Q ) ( u_parent A ) ( u_parent B ) ;
- n_up ( u_parent Y ) ( u_down A ) ;
- n_down ( u_down Y ) ( ff_out D ) ;
- out0 ( ff_out Q ) ( PIN out0 ) ;
END NETS
END DESIGN
)DEF");
        writeText(f04_sdc, R"SDC(
create_clock -name clk -period 5.0 [get_ports clk]
set_input_delay 0.1 -clock clk [get_ports in0]
set_output_delay 0.1 -clock clk [get_ports out0]
)SDC");
        writeText(f04_cfg, std::string("{\"INPUT\":{\"tech_lef_path\":\"") + tech_lef.string() +
                               "\",\"lef_paths\":[\"" + f04_lef.string() + "\"]}}");
        ecc_placeopt_native::resetData();
        check(ecc_placeopt_native::initConfig({f04_cfg, "", ""}), "f04 initConfig");
        check(ecc_placeopt_native::initTechLef(tech_lef), "f04 initTechLef");
        check(ecc_placeopt_native::initLef({f04_lef}), "f04 initLef");
        check(ecc_placeopt_native::readDef(f04_def), "f04 readDef");

        ieco::EcoSession f04_session;
        check(f04_session.design().attachFromCurrentIdm(), "f04 attach IDM");
        ieco::OpenStaAttachConfig f04_ocfg;
        f04_ocfg.max_lib_paths = {f04_lib.string()};
        f04_ocfg.min_lib_paths = {f04_lib.string()};
        f04_ocfg.sdc_path = f04_sdc.string();
        f04_ocfg.top_module_name = "f04_top";
        f04_ocfg.propagate_all_clocks = false;
        f04_ocfg.thread_count = 2;
        check(f04_session.timing().attachFromOpenSta(f04_ocfg), "f04 attach OpenSTA");
        auto& fdv = f04_session.design();
        auto& ftv = f04_session.timing();
        ecc_placeopt::analysis::ParasiticEstimator f04_est(fdv, ftv, nullptr);
        f04_est.estimateAllPlacementRc();
        ftv.updateIncremental();

        const ieco::InstId u_down = fdv.findInst("u_down");
        check(u_down != ieco::kInvalidId, "f04 findInst u_down");
        const ieco::NetId orig_up_net = fdv.findNet("n_up");
        const float orig_up_cap = ftv.netTotalCap(orig_up_net, ieco::CornerMode::kLate);
        const ieco::NetId orig_dn_net = fdv.findNet("n_down");
        const float orig_dn_cap = ftv.netTotalCap(orig_dn_net, ieco::CornerMode::kLate);
        const ieco::MasterId inv_x1 = fdv.instMaster(u_down);

        const auto f04_scale = ecc_placeopt::analysis::TechDesignScale::calibrate(fdv, ftv);
        ecc_placeopt::opt::RepairDesignOptions rd_opts;
        rd_opts.max_passes = 1;
        rd_opts.max_buffers = 16;
        rd_opts.allow_buffering = true;
        rd_opts.enable_wire_fraction_risk = true;
        rd_opts.wire_risk_k = 2.5f;
        rd_opts.min_wire_fraction = 0.50f;
        rd_opts.max_nets_to_edit = 16;
        rd_opts.max_utilization = 0.98;
        const auto rd_res = ecc_placeopt::opt::runRepairDesign(
            f04_session, f04_est, f04_scale, nullptr, rd_opts);
        check(rd_res.inserted_buffers > 0u,
              "setup must buffer upstream n_up first (up=" +
                  std::to_string(orig_up_cap * 1e15f) + "fF dn=" +
                  std::to_string(orig_dn_cap * 1e15f) + "fF)");

        // Find live input net of u_down after buffering
        ieco::NetId live_in_net = ieco::kInvalidId;
        for (ieco::PinId p : fdv.instPins(u_down)) {
          if (fdv.isPinAlive(p) && fdv.pinDir(p) == ieco::PinDir::kInput) {
            live_in_net = fdv.pinNet(p);
            break;
          }
        }
        check(live_in_net != ieco::kInvalidId && live_in_net != orig_up_net,
              "applyBufferTree must move u_down/A onto a new buffer net N1 (up=" +
                  std::to_string(orig_up_cap * 1e15f) + "fF dn=" +
                  std::to_string(orig_dn_cap * 1e15f) + "fF bufs=" +
                  std::to_string(rd_res.inserted_buffers) + " resz=" +
                  std::to_string(rd_res.resized_drivers) + ")");
        // Because live N1 is driven by BUF_WEAK (max_cap=0.030pF), u_down MUST NOT have
        // been upsized to INV_X4 (Cin=0.050pF > 0.030pF) using stale frozen n_up guard!
        check(fdv.instMaster(u_down) == inv_x1,
              "u_down must respect live N1 BUF_WEAK cap guard and reject INV_X4");
        ftv.updateIncremental();
        const float n1_cap = ftv.netTotalCap(live_in_net, ieco::CornerMode::kLate);
        const float n1_lim = ftv.pinMaxCapLimit(fdv.netDriverPin(live_in_net));
        check(std::isfinite(n1_cap) && std::isfinite(n1_lim) && n1_cap <= n1_lim,
              "live buffered net N1 must have zero cap violation (cap=" +
                  std::to_string(n1_cap * 1e15f) + "fF lim=" + std::to_string(n1_lim * 1e15f) +
                  "fF bufs=" + std::to_string(rd_res.inserted_buffers) +
                  " resz=" + std::to_string(rd_res.resized_drivers) + ")");
        f04_session.flushAllAndDetach();
      }

      // (b) Real negative hold tier-retry closure: 4 DLY* tiers fail setup rollback,
      //     followed by a narrower/smaller-d_late BUF tier at index >= 4. Real negative
      //     hold (< 0) MUST NOT abort at 4 retries and MUST reach BUF_SMALL to close hold!
      {
        const fs::path hr_lib = tmp / "hr_tiers.lib";
        const fs::path hr_lef = tmp / "hr_tiers.lef";
        const fs::path hr_def = tmp / "hr_tiers.def";
        const fs::path hr_sdc = tmp / "hr_tiers.sdc";
        const fs::path hr_cfg = tmp / "hr_tiers.json";
        writeText(hr_lib, R"LIB(
library(hr_tiers_lib) {
  delay_model : table_lookup;
  time_unit : "1ns";
  voltage_unit : "1V";
  current_unit : "1mA";
  pulling_resistance_unit : "1kohm";
  capacitive_load_unit(1, pf);
  nom_process : 1.0; nom_temperature : 25.0; nom_voltage : 1.0;
  slew_lower_threshold_pct_fall : 20.0; slew_upper_threshold_pct_fall : 80.0;
  slew_lower_threshold_pct_rise : 20.0; slew_upper_threshold_pct_rise : 80.0;
  input_threshold_pct_fall : 50.0; input_threshold_pct_rise : 50.0;
  output_threshold_pct_fall : 50.0; output_threshold_pct_rise : 50.0;
  default_max_transition : 0.8;
  lu_table_template(d2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.01, 0.30");
    index_2 ("0.002, 0.080");
  }
  cell(DLY1X1) {
    area : 1.5;
    pin(A) { direction : input; capacitance : 0.025; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.100;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2) { values("0.090, 0.100", "0.095, 0.110"); }
        cell_fall(d2) { values("0.090, 0.100", "0.095, 0.110"); }
        rise_transition(d2) { values("0.015, 0.030", "0.020, 0.040"); }
        fall_transition(d2) { values("0.015, 0.030", "0.020, 0.040"); }
      }
    }
  }
  cell(DLY2X1) {
    area : 1.8;
    pin(A) { direction : input; capacitance : 0.026; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.100;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2) { values("0.092, 0.102", "0.097, 0.112"); }
        cell_fall(d2) { values("0.092, 0.102", "0.097, 0.112"); }
        rise_transition(d2) { values("0.015, 0.030", "0.020, 0.040"); }
        fall_transition(d2) { values("0.015, 0.030", "0.020, 0.040"); }
      }
    }
  }
  cell(DLY3X1) {
    area : 2.1;
    pin(A) { direction : input; capacitance : 0.027; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.100;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2) { values("0.094, 0.104", "0.099, 0.114"); }
        cell_fall(d2) { values("0.094, 0.104", "0.099, 0.114"); }
        rise_transition(d2) { values("0.015, 0.030", "0.020, 0.040"); }
        fall_transition(d2) { values("0.015, 0.030", "0.020, 0.040"); }
      }
    }
  }
  cell(DLY4X1) {
    area : 2.4;
    pin(A) { direction : input; capacitance : 0.028; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.100;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2) { values("0.096, 0.106", "0.101, 0.116"); }
        cell_fall(d2) { values("0.096, 0.106", "0.101, 0.116"); }
        rise_transition(d2) { values("0.015, 0.030", "0.020, 0.040"); }
        fall_transition(d2) { values("0.015, 0.030", "0.020, 0.040"); }
      }
    }
  }
  cell(BUF_SMALL) {
    area : 1.0;
    pin(A) { direction : input; capacitance : 0.002; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.100;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2) { values("0.045, 0.055", "0.050, 0.060"); }
        cell_fall(d2) { values("0.045, 0.055", "0.050, 0.060"); }
        rise_transition(d2) { values("0.012, 0.025", "0.015, 0.030"); }
        fall_transition(d2) { values("0.012, 0.025", "0.015, 0.030"); }
      }
    }
  }
  cell(DFFX1) {
    area : 4.0;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.002; }
    pin(D) {
      direction : input; capacitance : 0.002;
      timing() {
        related_pin : "CK"; timing_type : setup_rising;
        rise_constraint(scalar) { values("0.020"); }
        fall_constraint(scalar) { values("0.020"); }
      }
      timing() {
        related_pin : "CK"; timing_type : hold_rising;
        rise_constraint(scalar) { values("0.110"); }
        fall_constraint(scalar) { values("0.110"); }
      }
    }
    pin(Q) {
      direction : output; function : "IQ"; max_capacitance : 0.100;
      timing() {
        related_pin : "CK"; timing_type : rising_edge;
        cell_rise(d2) { values("0.030, 0.250", "0.035, 0.260"); }
        cell_fall(d2) { values("0.030, 0.250", "0.035, 0.260"); }
        rise_transition(d2) { values("0.010, 0.040", "0.015, 0.050"); }
        fall_transition(d2) { values("0.010, 0.040", "0.015, 0.050"); }
      }
    }
  }
}
)LIB");
        writeText(hr_lef, R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
MACRO DLY1X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.25 BY 1.0 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.0 0.0 0.1 0.1 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.1 0.0 0.2 0.1 ; END END Y
END DLY1X1
MACRO DLY2X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.30 BY 1.0 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.0 0.0 0.1 0.1 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.1 0.0 0.2 0.1 ; END END Y
END DLY2X1
MACRO DLY3X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.35 BY 1.0 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.0 0.0 0.1 0.1 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.1 0.0 0.2 0.1 ; END END Y
END DLY3X1
MACRO DLY4X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.40 BY 1.0 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.0 0.0 0.1 0.1 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.1 0.0 0.2 0.1 ; END END Y
END DLY4X1
MACRO BUF_SMALL
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.2 BY 1.0 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.0 0.0 0.1 0.1 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.1 0.0 0.2 0.1 ; END END Y
END BUF_SMALL
MACRO DFFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.8 BY 1.0 ; SYMMETRY X Y ; SITE core ;
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.0 0.0 0.1 0.1 ; END END CK
  PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.2 0.0 0.3 0.1 ; END END D
  PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.6 0.0 0.7 0.1 ; END END Q
END DFFX1
END LIBRARY
)LEF");
        // ff_launch -> ff_hold has hold slack ~ -80ps (0.030 - 0.110) and setup slack ~ +135ps
        // (period 0.185ns: 0.030 + 0.020 = 0.050 -> +135ps).
        // DLY1..DLY4 have Cin=0.015..0.018pF (adding +40ps to DFFX1/Q!) + cell delay 0.090..0.096ns
        // => total +135..150ps > +135ps setup slack, so ALL 4 DLY tiers fail setup rollback!
        // BUF_SMALL has Cin=0.002pF (0 extra Q load!) + cell delay 0.045ns => 2x BUF_SMALL closes
        // -80ps hold cleanly with +45ps setup slack remaining!
        writeText(hr_def, R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN hr_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 20000 8000 ) ;
ROW r0 core 2000 1000 N DO 80 BY 1 STEP 200 0 ;
ROW r1 core 2000 2000 FS DO 80 BY 1 STEP 200 0 ;
ROW r2 core 2000 3000 N DO 80 BY 1 STEP 200 0 ;
ROW r3 core 2000 4000 FS DO 80 BY 1 STEP 200 0 ;

PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + FIXED ( 0 4000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- in0 + NET in0 + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 1000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- out0 + NET out0 + DIRECTION OUTPUT + USE SIGNAL + FIXED ( 20000 2000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
END PINS

COMPONENTS 2 ;
- ff_launch DFFX1 + PLACED ( 4000 2000 ) FS ;
- ff_hold DFFX1 + PLACED ( 6000 2000 ) FS ;
END COMPONENTS

NETS 4 ;
- clk ( PIN clk ) ( ff_launch CK ) ( ff_hold CK ) + USE CLOCK ;
- in0 ( PIN in0 ) ( ff_launch D ) ;
- n_short ( ff_launch Q ) ( ff_hold D ) ;
- out0 ( ff_hold Q ) ( PIN out0 ) ;
END NETS
END DESIGN
)DEF");
        writeText(hr_sdc, R"SDC(
create_clock -name clk -period 0.185 [get_ports clk]
set_input_delay 0.020 -clock clk [get_ports in0]
set_output_delay 0.020 -clock clk [get_ports out0]
)SDC");
        writeText(hr_cfg, std::string("{\"INPUT\":{\"tech_lef_path\":\"") + tech_lef.string() +
                              "\",\"lef_paths\":[\"" + hr_lef.string() + "\"]}}");
        ecc_placeopt_native::resetData();
        check(ecc_placeopt_native::initConfig({hr_cfg, "", ""}), "hr initConfig");
        check(ecc_placeopt_native::initTechLef(tech_lef), "hr initTechLef");
        check(ecc_placeopt_native::initLef({hr_lef}), "hr initLef");
        check(ecc_placeopt_native::readDef(hr_def), "hr readDef");

        ieco::EcoSession hr_session;
        check(hr_session.design().attachFromCurrentIdm(), "hr attach IDM");
        ieco::OpenStaAttachConfig hr_ocfg;
        hr_ocfg.max_lib_paths = {hr_lib.string()};
        hr_ocfg.min_lib_paths = {hr_lib.string()};
        hr_ocfg.sdc_path = hr_sdc.string();
        hr_ocfg.top_module_name = "hr_top";
        hr_ocfg.propagate_all_clocks = false;
        hr_ocfg.thread_count = 2;
        check(hr_session.timing().attachFromOpenSta(hr_ocfg), "hr attach OpenSTA");
        auto& hdv = hr_session.design();
        auto& htv = hr_session.timing();
        ecc_placeopt::analysis::ParasiticEstimator hr_est(hdv, htv, nullptr);
        hr_est.estimateAllPlacementRc();
        htv.updateIncremental();

        const auto h_before_det = htv.globalMetricsDetailed();
        check(h_before_det.metrics.hold_wns < -60e-12f,
              "hr fixture must start with deep negative hold");
        check(h_before_det.raw_setup_wns > 100e-12f,
              "hr fixture must start with positive raw setup slack");

        const auto hr_scale = ecc_placeopt::analysis::TechDesignScale::calibrate(hdv, htv);
        ecc_placeopt::opt::RepairHoldOptions h_opts;
        h_opts.zero_area_first = false;
        h_opts.hold_margin_s = 0.0f;
        h_opts.setup_margin_s = 0.0f;
        h_opts.max_passes = 2;
        h_opts.max_iters_per_pass = 6;
        h_opts.include_wider_hold_buffers = true;
        const auto h_res =
            ecc_placeopt::opt::runRepairHold(hr_session, hr_est, hr_scale, nullptr, h_opts);
        check(h_res.hold_tiers.size() >= 5u,
              "hr fixture must populate >= 5 hold tiers (4 DLY + BUF_SMALL)");
        check(h_res.setup_rollbacks >= 1u && h_res.tier_fallbacks >= 1u,
              "hr fixture must exercise setup rollback -> tier fallback past DLY tiers");
        check(h_res.inserted_buffers >= 1u,
              "Real negative hold must reach BUF_SMALL fallback past failing DLY tiers");
        check(h_res.hold_wns_after_s >= -1e-12f,
              "Real negative hold must close cleanly to >= 0ps (not stall at -80ps!)");
        check(h_res.setup_wns_after_s >= -1e-12f,
              "Real negative hold fallback must preserve non-negative setup WNS");
        hr_session.flushAllAndDetach();
      }

      // (c) Macro-obstructed wire repeater boundedness: fixed weak driver inside/adjacent to
      //     a large placement blockage driving a far sink across the blockage with active
      //     IncrementalAbacus and macro-crossing guard. RepairDesign must bound repeater count
      //     and update OpenSTA incrementally without runaway series chains or stack overflow.
      {
        const fs::path mb_lib = tmp / "mb_guard.lib";
        const fs::path mb_lef = tmp / "mb_guard.lef";
        const fs::path mb_def = tmp / "mb_guard.def";
        const fs::path mb_sdc = tmp / "mb_guard.sdc";
        const fs::path mb_cfg = tmp / "mb_guard.json";
        writeText(mb_lib, R"LIB(
library(mb_guard_lib) {
  delay_model : table_lookup;
  time_unit : "1ns";
  voltage_unit : "1V";
  current_unit : "1mA";
  capacitive_load_unit (1, pf);
  slew_lower_threshold_pct_rise : 20;
  slew_upper_threshold_pct_rise : 80;
  slew_lower_threshold_pct_fall : 20;
  slew_upper_threshold_pct_fall : 80;
  input_threshold_pct_rise : 50;
  input_threshold_pct_fall : 50;
  output_threshold_pct_rise : 50;
  output_threshold_pct_fall : 50;
  default_max_transition : 0.08;
  lu_table_template(d2x2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.01, 0.20");
    index_2 ("0.002, 0.100");
  }
  cell(BUF_S) {
    area : 2.0;
    pin(A) { direction : input; capacitance : 0.004; max_transition : 0.08; }
    pin(Y) {
      direction : output;
      function : "A";
      max_capacitance : 0.025;
      max_transition : 0.08;
      timing() {
        related_pin : "A";
        cell_rise(d2x2) { values("0.020, 0.080", "0.030, 0.095"); }
        cell_fall(d2x2) { values("0.020, 0.080", "0.030, 0.095"); }
        rise_transition(d2x2) { values("0.015, 0.120", "0.025, 0.140"); }
        fall_transition(d2x2) { values("0.015, 0.120", "0.025, 0.140"); }
      }
    }
  }
  cell(BUF_L) {
    area : 6.0;
    pin(A) { direction : input; capacitance : 0.012; max_transition : 0.08; }
    pin(Y) {
      direction : output;
      function : "A";
      max_capacitance : 0.080;
      max_transition : 0.08;
      timing() {
        related_pin : "A";
        cell_rise(d2x2) { values("0.018, 0.045", "0.025, 0.055"); }
        cell_fall(d2x2) { values("0.018, 0.045", "0.025, 0.055"); }
        rise_transition(d2x2) { values("0.012, 0.055", "0.018, 0.070"); }
        fall_transition(d2x2) { values("0.012, 0.055", "0.018, 0.070"); }
      }
    }
  }
  cell(MACRO_DRV) {
    area : 1000.0;
    pin(A) { direction : input; capacitance : 0.005; }
    pin(Q) {
      direction : output;
      function : "A";
      max_capacitance : 0.015;
      max_transition : 0.08;
      timing() {
        related_pin : "A";
        cell_rise(d2x2) { values("0.050, 0.250", "0.070, 0.280"); }
        cell_fall(d2x2) { values("0.050, 0.250", "0.070, 0.280"); }
        rise_transition(d2x2) { values("0.030, 0.350", "0.050, 0.400"); }
        fall_transition(d2x2) { values("0.030, 0.350", "0.050, 0.400"); }
      }
    }
  }
}
)LIB");
        writeText(mb_lef, R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
MACRO BUF_S
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.8 BY 1.0 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.1 0.1 0.3 0.3 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.5 0.1 0.7 0.3 ; END END Y
END BUF_S
MACRO BUF_L
  CLASS CORE ; ORIGIN 0 0 ; SIZE 2.4 BY 1.0 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.1 0.1 0.3 0.3 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 2.0 0.1 2.2 0.3 ; END END Y
END BUF_L
MACRO MACRO_DRV
  CLASS BLOCK ; ORIGIN 0 0 ; SIZE 250.0 BY 40.0 ; SYMMETRY X Y ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 10.0 10.0 10.2 10.2 ; END END A
  PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 20.0 10.0 20.2 10.2 ; END END Q
END MACRO_DRV
END LIBRARY
)LEF");
        writeText(mb_def, R"DEF(
VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN mb_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 500000 60000 ) ;
ROW r0 core 260000 10000 N DO 1100 BY 1 STEP 200 0 ;
ROW r1 core 260000 11000 FS DO 1100 BY 1 STEP 200 0 ;
ROW r2 core 260000 12000 N DO 1100 BY 1 STEP 200 0 ;
ROW r3 core 260000 13000 FS DO 1100 BY 1 STEP 200 0 ;
ROW r4 core 260000 14000 N DO 1100 BY 1 STEP 200 0 ;

PINS 2 ;
- in0 + NET in0 + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 10000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- out0 + NET out0 + DIRECTION OUTPUT + USE SIGNAL + FIXED ( 480000 12000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
END PINS

COMPONENTS 2 ;
- u_macro MACRO_DRV + FIXED ( 0 0 ) N ;
- u_sink BUF_S + PLACED ( 460000 12000 ) N ;
END COMPONENTS

NETS 3 ;
- in0 ( PIN in0 ) ( u_macro A ) ;
- n_cross ( u_macro Q ) ( u_sink A ) ;
- out0 ( u_sink Y ) ( PIN out0 ) ;
END NETS
END DESIGN
)DEF");
        writeText(mb_sdc, R"SDC(
set_input_delay 0.010 [get_ports in0]
set_output_delay 0.010 [get_ports out0]
)SDC");
        writeText(mb_cfg, std::string("{\"INPUT\":{\"tech_lef_path\":\"") + tech_lef.string() +
                              "\",\"lef_paths\":[\"" + mb_lef.string() + "\"]}}");
        ecc_placeopt_native::resetData();
        check(ecc_placeopt_native::initConfig({mb_cfg, "", ""}), "mb initConfig");
        check(ecc_placeopt_native::initTechLef(tech_lef), "mb initTechLef");
        check(ecc_placeopt_native::initLef({mb_lef}), "mb initLef");
        check(ecc_placeopt_native::readDef(mb_def), "mb readDef");

        ieco::EcoSession mb_session;
        check(mb_session.design().attachFromCurrentIdm(), "mb attach IDM");
        ieco::OpenStaAttachConfig mb_ocfg;
        mb_ocfg.max_lib_paths = {mb_lib.string()};
        mb_ocfg.min_lib_paths = {mb_lib.string()};
        mb_ocfg.sdc_path = mb_sdc.string();
        mb_ocfg.top_module_name = "mb_top";
        mb_ocfg.propagate_all_clocks = false;
        mb_ocfg.thread_count = 2;
        check(mb_session.timing().attachFromOpenSta(mb_ocfg), "mb attach OpenSTA");
        auto& mdv = mb_session.design();
        auto& mtv = mb_session.timing();
        ecc_placeopt::analysis::ParasiticEstimator mb_est(mdv, mtv, nullptr);
        mb_est.estimateAllPlacementRc();
        mtv.updateIncremental();

        ecc_placeopt::legalizer::IncrementalAbacus mb_abacus;
        check(mb_abacus.init(mdv), "mb abacus init");
        const auto mb_scale = ecc_placeopt::analysis::TechDesignScale::calibrate(mdv, mtv);
        ecc_placeopt::opt::RepairDesignOptions mb_opts;
        mb_opts.pre_placement = false;
        mb_opts.enable_macro_crossing_guard = true;
        mb_opts.allow_buffering = true;
        mb_opts.use_gr_routes = false;
        mb_opts.max_passes = 2;
        mb_opts.max_buffers = 5000;
        mb_opts.max_utilization = 0.98;
        const auto mb_res = ecc_placeopt::opt::runRepairDesign(
            mb_session, mb_est, mb_scale, &mb_abacus, mb_opts);
        mtv.updateIncremental();
        check(mb_res.inserted_buffers >= 1u && mb_res.inserted_buffers <= 32u,
              "macro-obstructed wire repair must insert >=1 repeater and stay strictly bounded (got " +
                  std::to_string(mb_res.inserted_buffers) + " buffers, reloc=" +
                  std::to_string(mb_res.macro_guard_relocations) + ")");
        mb_session.flushAllAndDetach();
      }
      std::cout << "[PASS] RepairDesign live parent-guard suite: live_parent_guard + "
                   "neg_hold_tier_retry_closure + macro_obstructed_wire_progress_guard\n";
    } else {
      std::cout << "[SKIP] RepairDesign parent guard and hold tier retry (OpenSTA not built)\n";
    }

    // -------------------------------------------------------------------------
    // Test 11: Balanced split_budget, fb_full plateau guard, and bisect wall-clock cap
    // -------------------------------------------------------------------------
    {
      // (a) splitBalancedBudget: strictly bounded total splits (<= initial budget),
      //     no exponential 2^k blow-up, and unused left budget flows to right half.
      auto simulateBalancedSplits = [](uint32_t init_budget, size_t n, size_t good_idx) {
        uint32_t total_splits = 0;
        uint32_t total_evals = 0;
        uint32_t committed = 0;
        std::function<void(size_t, size_t, uint32_t&)> rec =
            [&](size_t lo, size_t hi, uint32_t& budget) {
              if (lo >= hi) return;
              ++total_evals;
              const size_t len = hi - lo;
              if (len == 1u && lo == good_idx) {
                ++committed;
                return;
              }
              if (len <= 1u || budget == 0u) return;
              auto [lb, rb] = ecc_placeopt::opt::detail::splitBalancedBudget(budget);
              ++total_splits;
              const size_t mid = lo + len / 2u;
              rec(lo, mid, lb);
              rb += lb;
              rec(mid, hi, rb);
              budget = rb;
            };
        uint32_t b = init_budget;
        rec(0u, n, b);
        return std::tuple<uint32_t, uint32_t, uint32_t>{total_splits, total_evals, committed};
      };
      const auto [s4, e4, c4] = simulateBalancedSplits(4u, 64u, 999u);
      check(s4 == 4u && e4 == 9u && c4 == 0u,
            "balanced split_budget=4 on all-failing wave must perform exactly 4 splits (9 evals)");
      const auto [s2, e2, c2] = simulateBalancedSplits(2u, 32u, 999u);
      check(s2 == 2u && e2 == 5u && c2 == 0u,
            "balanced split_budget=2 on all-failing wave must perform exactly 2 splits (5 evals)");

      // (b) shouldStopOnFallbackFullExplosion: stops on fb_full storm with negligible gain,
      //     but allows meaningful WNS/TNS gains or low fb_full counts to continue.
      check(ecc_placeopt::opt::detail::shouldStopOnFallbackFullExplosion(
                260u, 1000u, 0.5e-12f, 0.001, 25e-12f),
            "fb_full >= 256 with negligible WNS/TNS gain must trigger early plateau stop");
      check(ecc_placeopt::opt::detail::shouldStopOnFallbackFullExplosion(
                80u, 120u, 1.0e-12f, 0.002, 25e-12f),
            "dominant fb_full >= 64 (>=50% trials) with negligible gain must stop");
      check(!ecc_placeopt::opt::detail::shouldStopOnFallbackFullExplosion(
                300u, 400u, 10.0e-12f, 0.001, 25e-12f),
            "meaningful WNS gain must NOT trigger fb_full early stop");
      check(!ecc_placeopt::opt::detail::shouldStopOnFallbackFullExplosion(
                300u, 400u, 0.0f, 0.02, 25e-12f),
            "meaningful TNS gain must NOT trigger fb_full early stop");
      check(!ecc_placeopt::opt::detail::shouldStopOnFallbackFullExplosion(
                20u, 200u, 0.0f, 0.0, 25e-12f),
            "low fb_full count must NOT trigger fb_full early stop");

      // (c) bisectTransactionalNetWave wall-clock cap (enabled vs disabled <= 0).
      std::vector<ieco::NetId> wall_nets;
      for (ieco::NetId i = 1; i <= 64; ++i) wall_nets.push_back(i);
      uint32_t capped_trials = 0;
      const auto [w_ok, w_skip] = ecc_placeopt::flows::bisectTransactionalNetWave(
          wall_nets,
          [&](const std::vector<ieco::NetId>&) -> bool {
            ++capped_trials;
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            return false;
          },
          /*max_trials=*/24u, /*max_initial_chunk=*/16u, /*min_chunk=*/1u,
          /*max_wall_s=*/0.025);
      check(w_ok == 0u && w_skip == 64u && capped_trials >= 1u && capped_trials < 24u,
            "bisectTransactionalNetWave must honor max_wall_s cap and skip remaining nets");
      uint32_t uncapped_trials = 0;
      const auto [u_ok, u_skip] = ecc_placeopt::flows::bisectTransactionalNetWave(
          wall_nets,
          [&](const std::vector<ieco::NetId>&) -> bool {
            ++uncapped_trials;
            return true;
          },
          /*max_trials=*/24u, /*max_initial_chunk=*/16u, /*min_chunk=*/1u,
          /*max_wall_s=*/0.0);
      check(u_ok == 64u && u_skip == 0u && uncapped_trials == 4u,
            "bisectTransactionalNetWave with max_wall_s<=0 must disable wall-clock cap");
      std::cout << "[PASS] Test 11: balanced split_budget + fb_full plateau + bisect wall-clock cap\n";
    }

    ecc_placeopt_native::resetData();
    fs::remove_all(tmp);
    std::cout << "ALL WAVE 6 FIELD-COUPLED FLOW TESTS PASSED!\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    ecc_placeopt_native::resetData();
    return 1;
  }
}
