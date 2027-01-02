// SPDX-License-Identifier: MIT
// Exercise sequential setup probes against an in-memory OpenSTA design.
#include <exception>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_set>
#include <unistd.h>

#include "PlaceoptSession.h"
#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/flows/route_opt_unified.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/repair/clock_protection.hpp"
#include "ecc_placeopt/opt/repair/cone_opt.hpp"
#include "ecc_placeopt/opt/repair/repair_hold.hpp"
#include "ecc_placeopt/opt/repair/repair_setup.hpp"
#include "ecc_placeopt/opt/repair/setup_ops.hpp"
#include "ieco/eco_session.hpp"

namespace {

namespace fs = std::filesystem;
using namespace ecc_placeopt;

void check(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

struct TempDirGuard {
  const fs::path root = fs::temp_directory_path() / ("ecc_seq_trials_" + std::to_string(::getpid()));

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

// All FFs have identical setup constraints. Ideal input ports keep capture slack
// constant even when D capacitance changes. X2 has the smallest D cap, X8 the
// strongest drive. Only X2 is narrow enough to fit the positive-slack sites.
void writeCells(const fs::path& root) {
  std::ostringstream lef, lib;
  lef << "VERSION 5.8 ;\n";
  lib << "library(seq_trials) {" << kLibertyTables;
  auto macro = [&](const std::string& name, double width) {
    lef << "MACRO " << name << "\n CLASS CORE ; ORIGIN 0 0 ; SIZE " << width
        << R"LEF( BY 1.000 ; SYMMETRY X Y ; SITE core ;
 PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.1 0.4 0.2 0.6 ; END END CK
 PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.3 0.4 0.4 0.6 ; END END D
 PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.6 0.4 0.7 0.6 ; END END Q
END )LEF" << name << "\n";
  };
  for (int i = 1; i <= 8; ++i) {
    const auto name = "DFFX" + std::to_string(i);
    macro(name, i == 2 ? 1.2 : 1.6);
    const int slew = 110 - 10 * i;
    lib << "  cell(" << name << R"LIB() { area : 1.6;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.004; }
    pin(D) { direction : input; capacitance : )LIB" << (i == 1 ? 0.009 : 0.001 * (i - 1))
        << R"LIB(;
      timing() { related_pin : "CK"; timing_type : setup_rising;
        rise_constraint(check2) { values("30, 30", "30, 30"); }
        fall_constraint(check2) { values("30, 30", "30, 30"); }
      }
    }
    pin(Q) { direction : output; function : "IQ"; max_capacitance : 0.1;
      timing() { related_pin : "CK"; timing_type : rising_edge;
        cell_rise(delay2) { values("40, 80", "45, 85"); }
        cell_fall(delay2) { values("40, 80", "45, 85"); }
)LIB";
    for (const char* table : {"rise_transition", "fall_transition"}) {
      lib << "        " << table << "(delay2) { values(\"15, " << slew << "\", \"20, "
          << slew + 5 << "\"); }\n";
    }
    lib << "      }\n    }\n  }\n";
  }
  macro("MEM", 1.6);
  macro("ICG", 1.6);
  lib << R"LIB(  cell(MEM) { area : 1.6; is_macro_cell : true;
    pin(CK) { direction : input; clock : true; }
    pin(D) { direction : input; }
    pin(Q) { direction : output; }
  }
  cell(ICG) { area : 1.6; clock_gating_integrated_cell : latch_posedge;
    pin(CK) { direction : input; clock : true; clock_gate_clock_pin : true; }
    pin(D) { direction : input; clock_gate_enable_pin : true; }
    pin(Q) { direction : output; clock_gate_out_pin : true; function : "CK & D"; }
  }
}
)LIB";
  lef << "END LIBRARY\n";
  writeText(root / "cells.lef", lef.str());
  writeText(root / "cells.lib", lib.str());
}

void loadDesign(const fs::path& root, ieco::EcoSession& session) {
  writeText(root / "tech.lef", kTech);
  writeCells(root);
  constexpr int kPositive = 12;
  constexpr int kTotal = kPositive + 80;
  std::ostringstream def, clock, early, late;
  def << R"DEF(VERSION 5.8 ;
DESIGN seq_trials ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 200000 4000 ) ;
ROW row0 core 1000 1000 N DO 990 BY 1 STEP 200 0 ;
COMPONENTS )DEF" << kTotal + 1 << " ;\n";
  for (int i = 0; i < kTotal; ++i) {
    const bool positive = i < kPositive;
    def << "- ff" << i << (positive ? " DFFX2" : " DFFX1") << " + PLACED ( "
        << 2000 + 2000 * i << " 1000 ) N ;\n";
    clock << " ( ff" << i << " CK )";
    (positive ? early : late) << " ( ff" << i << " D )";
  }
  def << R"DEF(- divider DFFX1 + PLACED ( 190000 1000 ) N ;
END COMPONENTS
PINS 5 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + FIXED ( 0 1000 ) N ;
- good + NET good + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 2000 ) N ;
- bad + NET bad + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 3000 ) N ;
- worst + NET worst + DIRECTION INPUT + USE SIGNAL + FIXED ( 200000 2000 ) N ;
- divided + NET divided + DIRECTION OUTPUT + USE CLOCK + FIXED ( 200000 1000 ) N ;
END PINS
NETS 5 ;
- clk ( PIN clk ) ( divider CK ))DEF" << clock.str() << " + USE CLOCK ;\n"
      << "- good ( PIN good )" << early.str() << " ;\n"
      << "- bad ( PIN bad )" << late.str() << R"DEF( ;
- worst ( PIN worst ) ( divider D ) ;
- divided ( divider Q ) ( PIN divided ) + USE CLOCK ;
END NETS
END DESIGN
)DEF";
  writeText(root / "design.def", def.str());
  writeText(root / "design.sdc", R"SDC(create_clock -name clk -period 200 [get_ports clk]
set_input_delay -clock clk 120 [get_ports good]
set_input_delay -clock clk 200 [get_ports bad]
set_input_delay -clock clk 260 [get_ports worst]
)SDC");
  check(ecc_placeopt_native::initConfig({{}, root / "out", root / "feat"}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(root / "tech.lef"), "initTechLef failed");
  check(ecc_placeopt_native::initLef({root / "cells.lef"}), "initLef failed");
  check(ecc_placeopt_native::readDef(root / "design.def"), "readDef failed");
  auto& design = session.design();
  check(design.attachFromCurrentIdm(), "DesignView attach failed");
  design.setClockNet(design.findNet("divided"), true);
  ieco::OpenStaAttachConfig config;
  config.max_lib_paths = {(root / "cells.lib").string()};
  config.sdc_path = (root / "design.sdc").string();
  config.thread_count = 1;
  check(session.timing().attachFromOpenSta(config), "OpenSTA attach failed");
  session.timing().updateIncremental();
}

void checkOperators(analysis::LocalConeEvaluator& eval, const opt::CellCandidates& cells) {
  auto& design = eval.design();
  auto& timing = eval.timing();
  const auto divider = design.findInst("divider");
  const auto data = design.findInst("ff12");
  const auto d = design.findInstPin(data, "D");
  const auto div_d = design.findInstPin(divider, "D");
  check(design.isInstSequential(data) && design.isInstSequential(divider) &&
            design.isClockNet(design.pinNet(design.findInstPin(divider, "Q"))) &&
            timing.isClockPin(design.findInstPin(data, "CK")), "Missing FF or clock role");
  check(opt::detail::isClockDrivingSequential(design, timing, divider) &&
            opt::detail::isProtectedClockComb(design, timing, divider), "Unprotected divider");
  check(!opt::detail::isClockDrivingSequential(design, timing, data) &&
            !opt::detail::isProtectedClockComb(design, timing, data), "Ordinary FF excluded");
  const auto mid = design.instMaster(data);
  const auto pool = cells.endpointFfCandidates(mid, design, timing, "D", true, 20);
  check(pool.size() == 5 && std::unordered_set<ieco::MasterId>(pool.begin(), pool.end()).size() == 5 &&
            pool[0] == design.findMaster("DFFX2") && pool[1] == design.findMaster("DFFX8"),
        "Expected five distinct FF options with D-cap and drive coverage");
  check(cells.endpointFfCandidates(mid, design, timing, "D", true, 0).empty() &&
            cells.endpointFfCandidates(mid, design, timing, "D", true, 1).size() == 1,
        "Caller candidate limit ignored");
  const auto narrow = design.findMaster("DFFX2");
  check(cells.endpointFfCandidates(narrow, design, timing, "D", true).empty(),
        "Positive-slack FF has an unexpected replacement");
  const auto mem = design.findMaster("MEM");
  const auto icg = design.findMaster("ICG");
  check(timing.isMasterMacro(mem) && timing.isMasterClockGating(icg) &&
            cells.endpointFfCandidates(mem, design, timing, "D").empty() &&
            cells.endpointFfCandidates(icg, design, timing, "D").empty(),
        "Macro or clock gate admitted as an endpoint FF");

  opt::SetupOpOptions opts;
  opts.dry_run = true;
  opts.check_hold = false;
  opts.zero_displacement_only = true;
  const auto start = eval.trialEvaluations();
  opt::tryEndpointFFMove(divider, div_d, eval, cells, nullptr, opts);
  opt::tryUpsizeInst(divider, eval, cells, nullptr, opts);
  const auto isolated = opt::runZeroDispSameFootprintPolish(eval, cells, -1.0f, 100, -60e-12f);
  check(timing.pinWorstSlack(div_d, ieco::CornerMode::kLate) < -60e-12f &&
            isolated.ep_ff_probes == 0 && isolated.queue_probes == 0 &&
            eval.trialEvaluations() == start, "A divider reached setup probing");
  opt::tryUpsizeInst(data, eval, cells, nullptr, opts);
  const auto before = eval.trialEvaluations();
  check(before > start, "Ordinary data FF never reached upsize trials");

  // S1-10: Fixed instances must be skipped cleanly by tryUpsizeInst (zero trials).
  check(design.moveInst(data, design.instLocation(data), design.instOrient(data),
                        ieco::PlacementStatus::kFixed),
        "Failed to mark data FF fixed for S1-10 test");
  check(design.isInstFixed(data), "Data FF must report isInstFixed");
  const auto fixed_before = eval.trialEvaluations();
  const auto fixed_out = opt::tryUpsizeInst(data, eval, cells, nullptr, opts);
  check(fixed_out.chosen_master == ieco::kInvalidId && eval.trialEvaluations() == fixed_before &&
            design.instMaster(data) == mid,
        "S1-10: tryUpsizeInst must skip FIXED instances without running trials");
  check(design.moveInst(data, design.instLocation(data), design.instOrient(data),
                        ieco::PlacementStatus::kPlaced),
        "Failed to restore data FF placed status");

  opt::detail::RejectedTrialCache cache;
  opts.rejected_trial_cache = &cache;
  const auto first = opt::tryEndpointFFMove(data, d, eval, cells, nullptr, opts);
  const auto after = eval.trialEvaluations();
  check(!first.rejected_by_theta_only && first.chosen_master == ieco::kInvalidId &&
            after - before == pool.size() && cache.stores == pool.size(),
        "Zero-gain capture replacements must be cached as hard failures");
  opt::tryEndpointFFMove(data, d, eval, cells, nullptr, opts);
  check(cache.hits == pool.size() && eval.trialEvaluations() == after &&
            design.instMaster(data) == mid, "Repeated endpoint search ran redundant trials");
}

void checkBudgets(analysis::LocalConeEvaluator& eval, const opt::CellCandidates& cells) {
  auto& timing = eval.timing();
  const auto scale = analysis::TechDesignScale::calibrate(eval.design(), timing);
  int negative = 0, positive = 0;
  for (const auto& path : timing.findPathEnds(ieco::CornerMode::kLate, 250)) {
    if (path.slack_s < 0.0f) ++negative;
    else if (path.slack_s < 100e-12f) ++positive;
  }
  check(negative > 70 && positive > 0, "Expected mixed setup slack on the data endpoints");
  const auto polish = opt::runZeroDispSameFootprintPolish(eval, cells, -1.0f, 100, 100e-12f);
  check(!polish.swapped && !polish.pin_swapped && polish.ep_ff_probes == 24 &&
            polish.queue_probes == 64, "Polish miss limits were not respected");

  opt::ConeOptOptions cone;
  cone.run_zero_disp_prepass = false;
  cone.enable_lr_sizing = false;
  cone.run_wide_band = false;
  cone.run_tns_band = false;
  cone.allow_tree_rebuffer = false;
  cone.run_wns_focus = false;
  const auto before = eval.trialEvaluations();
  const auto stalled = opt::runConeOpt(eval, scale, cells, nullptr, cone);
  check(stalled.wns_before_s < 0 && !stalled.polish_commits && eval.trialEvaluations() == before,
        "Phase 4 probed a stalled negative-WNS design");

  opt::RepairSetupOptions opts;
  opts.check_hold = false;
  opts.zero_displacement_only = true;
  opts.max_passes = 1;
  opts.max_eval_trials_per_pass = 2;
  opts.max_full_trials_per_pass = 0;
  for (bool bonn : {true, false}) {
    opts.enable_bonn_roi = bonn;
    const auto start = eval.trialEvaluations();
    opt::runRepairSetup(eval, scale, cells, nullptr, opts);
    check(eval.trialEvaluations() - start == 2, "Pass limit must stop inside a five-candidate FF");
  }

  // Deterministic trial-count budget stops polish after 12 trials (3 negative endpoints first).
  const auto start = eval.trialEvaluations();
  const auto stopped = opt::runZeroDispSameFootprintPolish(
      eval, cells, -1.0f, 100, 100e-12f, /*vt_only_pin_identical=*/false,
      /*enforce_local_hold_floor=*/false, /*max_eval_trials=*/12u);
  check(eval.trialEvaluations() - start == 12 && stopped.ep_ff_probes == 3 &&
            stopped.queue_probes == 0, "Polish priority or deterministic trial budget failed");

  // Full-incremental evaluations must increment fullTrialEvaluations deterministically,
  // while local/Steiner evaluations only increment trialEvaluations.
  const auto data = eval.design().findInst("ff12");
  check(data != ieco::kInvalidId && eval.design().isInstAlive(data),
        "Expected live ff12 instance for full-trial counter test");
  const auto full_before = eval.fullTrialEvaluations();
  const auto trials_before_full = eval.trialEvaluations();
  {
    analysis::LocalConeEvaluator::TrialScope scope(eval, {&data, 1});
    (void)scope.evaluateFullIncremental({}, {});
  }
  check(eval.fullTrialEvaluations() == full_before + 1 &&
            eval.trialEvaluations() == trials_before_full + 1,
        "evaluateFullIncremental did not update deterministic trial counters");
  const auto full_before_steiner = eval.fullTrialEvaluations();
  const auto trials_before_steiner = eval.trialEvaluations();
  {
    analysis::LocalConeEvaluator::TrialScope scope(eval, {&data, 1});
    (void)scope.evaluateSteinerBaseline({}, {});
  }
  check(eval.fullTrialEvaluations() == full_before_steiner &&
            eval.trialEvaluations() == trials_before_steiner + 1,
        "evaluateSteinerBaseline must count as a trial without bumping fullTrialEvaluations");
}

void checkVtHoldPolishGuards(const fs::path& root) {
  const fs::path sub = root / "vt_hold_polish";
  check(fs::create_directory(sub), "Cannot create " + sub.string());
  writeText(sub / "tech.lef", kTech);

  std::ostringstream lef;
  lef << "VERSION 5.8 ;\n";
  auto writeDffVariant = [&](const std::string& lib_name, const std::string& cell_name,
                             const std::string& lib_file, int ckq_ps, double leakage) {
    lef << "MACRO " << cell_name << R"LEF(
 CLASS CORE ; ORIGIN 0 0 ; SIZE 1.2 BY 1.000 ; SYMMETRY X Y ; SITE core ;
 PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.1 0.4 0.2 0.6 ; END END CK
 PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.3 0.4 0.4 0.6 ; END END D
 PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.6 0.4 0.7 0.6 ; END END Q
END )LEF" << cell_name << "\n";
    std::ostringstream lib;
    lib << "library(" << lib_name << ") {" << kLibertyTables
        << "  cell(" << cell_name << ") { area : 1.2; cell_leakage_power : " << leakage << R"LIB(;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.004; }
    pin(D) { direction : input; capacitance : 0.002;
      timing() { related_pin : "CK"; timing_type : setup_rising;
        rise_constraint(check2) { values("30, 30", "30, 30"); }
        fall_constraint(check2) { values("30, 30", "30, 30"); }
      }
      timing() { related_pin : "CK"; timing_type : hold_rising;
        rise_constraint(check2) { values("60, 60", "60, 60"); }
        fall_constraint(check2) { values("60, 60", "60, 60"); }
      }
    }
    pin(Q) { direction : output; function : "IQ"; max_capacitance : 0.1;
      timing() { related_pin : "CK"; timing_type : rising_edge;
        cell_rise(delay2) { values(")LIB" << ckq_ps << ", " << ckq_ps + 5 << "\", \""
        << ckq_ps + 2 << ", " << ckq_ps + 7 << R"LIB("); }
        cell_fall(delay2) { values(")LIB" << ckq_ps << ", " << ckq_ps + 5 << "\", \""
        << ckq_ps + 2 << ", " << ckq_ps + 7 << R"LIB("); }
        rise_transition(delay2) { values("15, 25", "20, 30"); }
        fall_transition(delay2) { values("15, 25", "20, 30"); }
      }
    }
  }
}
)LIB";
    writeText(sub / lib_file, lib.str());
  };
  writeDffVariant("vt_lvt", "DFFX1_LVT", "lvt.lib", 25, 100.0);
  writeDffVariant("vt_rvt", "DFFX1_RVT", "rvt.lib", 70, 10.0);
  writeDffVariant("vt_hvt", "DFFX1_HVT", "hvt.lib", 90, 1.0);
  lef << "END LIBRARY\n";
  writeText(sub / "cells.lef", lef.str());

  constexpr int kDataPaths = 6;
  std::ostringstream def, ck_conns, in_conns;
  def << R"DEF(VERSION 5.8 ;
DESIGN vt_hold_trials ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 80000 4000 ) ;
ROW row0 core 1000 1000 N DO 390 BY 1 STEP 200 0 ;
COMPONENTS )DEF" << (2 + 2 * kDataPaths) << " ;\n";
  def << "- div_ff DFFX1_LVT + PLACED ( 2000 1000 ) N ;\n";
  def << "- div_cap DFFX1_LVT + PLACED ( 4000 1000 ) N ;\n";
  ck_conns << " ( div_ff CK ) ( div_cap CK )";
  for (int i = 0; i < kDataPaths; ++i) {
    def << "- launch" << i << " DFFX1_LVT + PLACED ( " << 8000 + 4000 * i << " 1000 ) N ;\n";
    def << "- cap" << i << " DFFX1_LVT + PLACED ( " << 10000 + 4000 * i << " 1000 ) N ;\n";
    ck_conns << " ( launch" << i << " CK ) ( cap" << i << " CK )";
    in_conns << " ( launch" << i << " D )";
  }
  def << R"DEF(END COMPONENTS
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + FIXED ( 0 1000 ) N ;
- din + NET din + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 2000 ) N ;
- div_in + NET div_in + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 3000 ) N ;
END PINS
NETS )DEF" << (4 + kDataPaths) << " ;\n";
  def << "- clk ( PIN clk )" << ck_conns.str() << " + USE CLOCK ;\n";
  def << "- din ( PIN din )" << in_conns.str() << " ;\n";
  def << "- div_in ( PIN div_in ) ( div_ff D ) ;\n";
  def << "- div_net ( div_ff Q ) ( div_cap D ) + USE CLOCK ;\n";
  for (int i = 0; i < kDataPaths; ++i) {
    def << "- dnet" << i << " ( launch" << i << " Q ) ( cap" << i << " D ) ;\n";
  }
  def << "END NETS\nEND DESIGN\n";
  writeText(sub / "design.def", def.str());
  writeText(sub / "design.sdc", R"SDC(create_clock -name clk -period 1000 [get_ports clk]
set_input_delay -clock clk 20 [get_ports din]
set_input_delay -clock clk 200 [get_ports div_in]
)SDC");

  ecc_placeopt_native::resetData();
  ieco::EcoSession session;
  check(ecc_placeopt_native::initConfig({{}, sub / "out", sub / "feat"}), "vt initConfig failed");
  check(ecc_placeopt_native::initTechLef(sub / "tech.lef"), "vt initTechLef failed");
  check(ecc_placeopt_native::initLef({sub / "cells.lef"}), "vt initLef failed");
  check(ecc_placeopt_native::readDef(sub / "design.def"), "vt readDef failed");
  auto& design = session.design();
  check(design.attachFromCurrentIdm(), "vt DesignView attach failed");
  design.setClockNet(design.findNet("div_net"), true);
  ieco::OpenStaAttachConfig config;
  config.max_lib_paths = {(sub / "lvt.lib").string(), (sub / "rvt.lib").string(),
                          (sub / "hvt.lib").string()};
  config.min_lib_paths = config.max_lib_paths;
  config.sdc_path = (sub / "design.sdc").string();
  config.thread_count = 1;
  check(session.timing().attachFromOpenSta(config), "vt OpenSTA attach failed");
  session.timing().updateIncremental();

  analysis::ParasiticEstimator parasitics(design, session.timing());
  analysis::LocalConeEvaluator eval(session, parasitics);
  opt::CellCandidates cells;
  cells.build(design, session.timing());
  const auto scale = analysis::TechDesignScale::calibrate(design, session.timing());

  const auto lvt = design.findMaster("DFFX1_LVT");
  const auto* lvt_info = cells.info(lvt);
  check(lvt_info != nullptr, "Missing LVT FF candidate info");
  bool has_slower_vt = false;
  for (ieco::MasterId cm : cells.sameDriveVtCandidates(lvt)) {
    const auto* ci = cells.info(cm);
    if (ci && ci->vt_rank < lvt_info->vt_rank) has_slower_vt = true;
  }
  check(has_slower_vt, "Expected at least one slower same-drive VT candidate for DFFX1_LVT");

  const auto div_ff = design.findInst("div_ff");
  check(opt::detail::isProtectedClockComb(design, session.timing(), div_ff),
        "Clock-driving divider FF must be protected");

  // 1. S1-10: Mark launch0 FIXED and verify runZeroDispVtHoldPolish skips it cleanly
  //    while respecting deterministic max_eval_trials cap.
  const auto launch0 = design.findInst("launch0");
  check(design.moveInst(launch0, design.instLocation(launch0), design.instOrient(launch0),
                        ieco::PlacementStatus::kFixed),
        "Failed to mark launch0 fixed for S1-10 test");
  const uint64_t eval_before = eval.trialEvaluations();
  const uint32_t capped_swaps = flows::runZeroDispVtHoldPolish(
      session, eval, cells, /*hold_margin_s=*/45e-12f, scale.d_fo4, /*max_swaps=*/64u,
      /*setup_margin_s=*/0.0f, /*max_eval_trials=*/2u, /*max_full_trials=*/0u);
  check(eval.trialEvaluations() - eval_before == 2u && capped_swaps >= 1u && capped_swaps <= 2u &&
            design.instMaster(div_ff) == lvt && design.instMaster(launch0) == lvt,
        "runZeroDispVtHoldPolish max_eval_trials cap or fixed/divider guard failed");

  // 2. With ample budget, remaining placed data launch FFs swap to slower VT while
  //    FIXED launch0 and divider FF stay LVT.
  const uint32_t rest_swaps = flows::runZeroDispVtHoldPolish(
      session, eval, cells, /*hold_margin_s=*/45e-12f, scale.d_fo4, /*max_swaps=*/64u,
      /*setup_margin_s=*/0.0f, /*max_eval_trials=*/1024u, /*max_full_trials=*/16u);
  check(capped_swaps + rest_swaps >= static_cast<uint32_t>(kDataPaths - 1),
        "Normal data launch FFs should still be swapped when budget allows");
  check(design.instMaster(div_ff) == lvt && design.instMaster(launch0) == lvt,
        "Divider or FIXED launch0 FF was illegally swapped by runZeroDispVtHoldPolish");
  for (int i = 1; i < kDataPaths; ++i) {
    const auto li = design.findInst("launch" + std::to_string(i));
    check(design.instMaster(li) != lvt,
          "Data launch FF launch" + std::to_string(i) + " was not slowed down");
  }
  check(design.moveInst(launch0, design.instLocation(launch0), design.instOrient(launch0),
                        ieco::PlacementStatus::kPlaced),
        "Failed to restore launch0 placed status");

  // 3. S1-13: Pure RC-only edit committed through LocalConeEvaluator::TrialScope::commit()
  //    must mark timing_scope_ committed before destroying it (must NOT roll back RC!).
  {
    const auto dnet0 = design.findNet("dnet0");
    const auto l0_q = design.findInstPin(launch0, "Q");
    const auto c0_d = design.findInstPin(design.findInst("cap0"), "D");
    const float base_elm =
        session.timing().elmoreDelay(c0_d, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const float base_arr =
        session.timing().pinArrival(c0_d, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    ieco::NetRcTree heavy_rc;
    heavy_rc.net = dnet0;
    heavy_rc.node_pins = {l0_q, c0_d};
    heavy_rc.node_cap_f = {10e-15, 25e-15};
    heavy_rc.segments = {{0, 1, 2000.0, 20e-15}};
    {
      analysis::LocalConeEvaluator::TrialScope scope(eval, {&launch0, 1}, {&dnet0, 1});
      session.timing().setNetRcTree(heavy_rc);
      (void)scope.evaluateTrial({&c0_d, 1}, {&dnet0, 1});
      scope.commit();
    }
    const float after_elm =
        session.timing().elmoreDelay(c0_d, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const float after_arr =
        session.timing().pinArrival(c0_d, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    check(after_elm > base_elm + 20e-12f && after_arr > base_arr + 20e-12f,
          "S1-13: LocalConeEvaluator::TrialScope::commit() lost committed RC edit!");
    session.timing().clearNetParasitics(dnet0);
    session.timing().updateIncremental();
  }

  // 4. Positive-hold cushion endpoints (now at RVT) respect deterministic max_full_trials
  //    through the full-incremental confirmation path when hold_margin exceeds current cushion.
  const auto rvt = design.findMaster("DFFX1_RVT");
  for (int i = 0; i < kDataPaths; ++i) {
    const auto li = design.findInst("launch" + std::to_string(i));
    check(design.replaceMaster(li, rvt), "Failed to set launch FF to RVT for cushion test");
    session.timing().markDirtyInst(li);
  }
  session.timing().updateIncremental();
  const uint64_t cushion_full_before = eval.fullTrialEvaluations();
  const uint32_t cushion_swaps = flows::runZeroDispVtHoldPolish(
      session, eval, cells, /*hold_margin_s=*/45e-12f, scale.d_fo4, /*max_swaps=*/64u,
      /*setup_margin_s=*/0.0f, /*max_eval_trials=*/1024u, /*max_full_trials=*/2u);
  const uint64_t cushion_full_used = eval.fullTrialEvaluations() - cushion_full_before;
  check(cushion_full_used == 2u && cushion_swaps >= 1u && cushion_swaps <= 2u &&
            design.instMaster(div_ff) == lvt,
        "Cushion-only full-incremental VT hold polish did not respect deterministic max_full_trials (used=" +
            std::to_string(cushion_full_used) + ", swaps=" + std::to_string(cushion_swaps) +
            ", rvt_cands=" + std::to_string(cells.sameDriveVtCandidates(rvt).size()) + ")");

  // 5. runZeroAreaHoldClosure: deterministic full_eval cap + clock-driving divider protection.
  for (int i = 0; i < kDataPaths; ++i) {
    const auto li = design.findInst("launch" + std::to_string(i));
    check(design.replaceMaster(li, lvt), "Failed to reset launch FF to LVT for ZA test");
    session.timing().markDirtyInst(li);
  }
  session.timing().updateIncremental();
  {
    opt::RepairHoldOptions za_capped;
    za_capped.hold_margin_s = 45e-12f;
    za_capped.max_zero_area_full_evals = 2u;
    const auto r_cap = opt::runZeroAreaHoldClosure(session, parasitics, scale, nullptr, za_capped);
    check(r_cap.full_evals == 2u && r_cap.aborted && !r_cap.converged &&
              r_cap.swaps >= 1u && r_cap.swaps <= 2u && design.instMaster(div_ff) == lvt,
          "runZeroAreaHoldClosure max_zero_area_full_evals cap or divider guard failed");
    check(opt::detail::zeroAreaHoldExhausted(true, r_cap, -10e-12f),
          "Aborted zero-area hold wave must mark zeroAreaHoldExhausted");
  }
  {
    opt::RepairHoldOptions za_full;
    za_full.hold_margin_s = 45e-12f;
    const auto r_full = opt::runZeroAreaHoldClosure(session, parasitics, scale, nullptr, za_full);
    check(!r_full.aborted && design.instMaster(div_ff) == lvt,
          "runZeroAreaHoldClosure illegally swapped clock-driving divider FF");
    for (int i = 0; i < kDataPaths; ++i) {
      const auto li = design.findInst("launch" + std::to_string(i));
      check(design.instMaster(li) != lvt,
            "runZeroAreaHoldClosure did not slow down launch" + std::to_string(i));
    }
  }
  session.flushAllAndDetach();
}

void checkZeroAreaBisectAndMaskedNegativeR2r(const fs::path& root) {
  // 1. Unit-test deterministic binary-bisect chunk replay helper directly.
  {
    constexpr size_t kN = 32u;
    constexpr size_t kCulprit = 23u;
    opt::detail::HoldBisectReplayBudget budget{/*max_failed_attempts=*/8u,
                                               /*max_failed_gr_attempts=*/4u};
    std::vector<size_t> committed_indices;
    auto tryRange = [&](size_t lo, size_t hi, uint32_t& committed_out) {
      if (lo <= kCulprit && kCulprit < hi) return opt::detail::HoldBisectAttemptResult::kFailedSta;
      for (size_t i = lo; i < hi; ++i) committed_indices.push_back(i);
      committed_out = static_cast<uint32_t>(hi - lo);
      return opt::detail::HoldBisectAttemptResult::kCommitted;
    };
    const uint32_t replayed = opt::detail::bisectReplayHoldRange(
        0u, kN, /*skip_full_range=*/true, budget, tryRange);
    check(replayed == 31u && budget.failed_attempts == 5u && budget.attempts == 10u &&
              committed_indices.size() == 31u &&
              std::find(committed_indices.begin(), committed_indices.end(), kCulprit) ==
                  committed_indices.end(),
          "bisectReplayHoldRange must isolate 1 culprit in 32 edits in 5 failures / 10 attempts");

    opt::detail::HoldBisectReplayBudget gr_budget{/*max_failed_attempts=*/8u,
                                                  /*max_failed_gr_attempts=*/4u};
    auto alwaysFailGr = [&](size_t, size_t, uint32_t&) {
      return opt::detail::HoldBisectAttemptResult::kFailedGr;
    };
    const uint32_t gr_replayed = opt::detail::bisectReplayHoldRange(
        0u, kN, /*skip_full_range=*/true, gr_budget, alwaysFailGr);
    check(gr_replayed == 0u && gr_budget.failed_gr_attempts == 4u && gr_budget.attempts == 4u,
          "bisectReplayHoldRange must stop systematically failing GR chunks at 4 attempts");
  }

  // 2. Masked-negative reg2reg design (like e203: deep negative IO WNS masking negative reg2reg
  //    WNS): runZeroAreaHoldClosure must NOT trigger per-candidate full-STA storms, must preserve
  //    reg2reg setup WNS and divider FF, and must close hold on safe data launch FFs.
  const fs::path sub = root / "za_masked_neg_r2r";
  check(fs::create_directory(sub), "Cannot create " + sub.string());
  writeText(sub / "tech.lef", kTech);

  std::ostringstream lef;
  lef << "VERSION 5.8 ;\n";
  auto writeDff = [&](const std::string& lib_name, const std::string& cell_name,
                      const std::string& lib_file, int ckq_ps, double leakage) {
    lef << "MACRO " << cell_name << R"LEF(
 CLASS CORE ; ORIGIN 0 0 ; SIZE 1.2 BY 1.000 ; SYMMETRY X Y ; SITE core ;
 PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.1 0.4 0.2 0.6 ; END END CK
 PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.3 0.4 0.4 0.6 ; END END D
 PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.6 0.4 0.7 0.6 ; END END Q
END )LEF" << cell_name << "\n";
    std::ostringstream lib;
    lib << "library(" << lib_name << ") {" << kLibertyTables
        << "  cell(" << cell_name << ") { area : 1.2; cell_leakage_power : " << leakage << R"LIB(;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.004; }
    pin(D) { direction : input; capacitance : 0.002;
      timing() { related_pin : "CK"; timing_type : setup_rising;
        rise_constraint(check2) { values("30, 30", "30, 30"); }
        fall_constraint(check2) { values("30, 30", "30, 30"); }
      }
      timing() { related_pin : "CK"; timing_type : hold_rising;
        rise_constraint(check2) { values("60, 60", "60, 60"); }
        fall_constraint(check2) { values("60, 60", "60, 60"); }
      }
    }
    pin(Q) { direction : output; function : "IQ"; max_capacitance : 0.1;
      timing() { related_pin : "CK"; timing_type : rising_edge;
        cell_rise(delay2) { values(")LIB" << ckq_ps << ", " << ckq_ps + 5 << "\", \""
        << ckq_ps + 2 << ", " << ckq_ps + 7 << R"LIB("); }
        cell_fall(delay2) { values(")LIB" << ckq_ps << ", " << ckq_ps + 5 << "\", \""
        << ckq_ps + 2 << ", " << ckq_ps + 7 << R"LIB("); }
        rise_transition(delay2) { values("15, 25", "20, 30"); }
        fall_transition(delay2) { values("15, 25", "20, 30"); }
      }
    }
  }
}
)LIB";
    writeText(sub / lib_file, lib.str());
  };
  writeDff("mn_lvt", "DFFX1_LVT", "lvt.lib", 25, 100.0);
  writeDff("mn_hvt", "DFFX1_HVT", "hvt.lib", 95, 1.0);
  lef << R"LEF(MACRO BUF_SLOW
 CLASS CORE ; ORIGIN 0 0 ; SIZE 1.2 BY 1.000 ; SYMMETRY X Y ; SITE core ;
 PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.2 0.4 0.3 0.6 ; END END A
 PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.6 0.4 0.7 0.6 ; END END Y
END BUF_SLOW
END LIBRARY
)LEF";
  writeText(sub / "cells.lef", lef.str());
  writeText(sub / "buf.lib", std::string("library(mn_buf) {") + kLibertyTables + R"LIB(
  cell(BUF_SLOW) { area : 1.2; cell_leakage_power : 1.0;
    pin(A) { direction : input; capacitance : 0.002; }
    pin(Y) { direction : output; function : "A"; max_capacitance : 0.1;
      timing() { related_pin : "A"; timing_sense : positive_unate;
        cell_rise(delay2) { values("450, 455", "452, 457"); }
        cell_fall(delay2) { values("450, 455", "452, 457"); }
        rise_transition(delay2) { values("20, 30", "25, 35"); }
        fall_transition(delay2) { values("20, 30", "25, 35"); }
      }
    }
  }
}
)LIB");

  // Period = 400ps:
  // - io_in -> io_ff (input_delay=550ps -> setup ~ -180ps, global WNS ~ -180ps)
  // - crit_l -> slow_buf (450ps) -> crit_c (reg2reg setup ~ -105ps, masked by -180ps IO WNS!)
  // - div_ff -> div_cap on clock net div_net (protected clock-driving FF)
  // - hold_l0..hold_l3 -> hold_c0..hold_c3 (hold ~ -35ps, plenty of setup slack ~ +340ps)
  writeText(sub / "design.def", R"DEF(VERSION 5.8 ;
DESIGN za_masked_neg_r2r ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 80000 4000 ) ;
ROW row0 core 1000 1000 N DO 390 BY 1 STEP 200 0 ;
COMPONENTS 14 ;
- io_ff DFFX1_LVT + PLACED ( 2000 1000 ) N ;
- crit_l DFFX1_LVT + PLACED ( 4000 1000 ) N ;
- slow_buf BUF_SLOW + PLACED ( 6000 1000 ) N ;
- crit_c DFFX1_LVT + PLACED ( 8000 1000 ) N ;
- div_ff DFFX1_LVT + PLACED ( 10000 1000 ) N ;
- div_cap DFFX1_LVT + PLACED ( 12000 1000 ) N ;
- hold_l0 DFFX1_LVT + PLACED ( 16000 1000 ) N ;
- hold_c0 DFFX1_LVT + PLACED ( 18000 1000 ) N ;
- hold_l1 DFFX1_LVT + PLACED ( 22000 1000 ) N ;
- hold_c1 DFFX1_LVT + PLACED ( 24000 1000 ) N ;
- hold_l2 DFFX1_LVT + PLACED ( 28000 1000 ) N ;
- hold_c2 DFFX1_LVT + PLACED ( 30000 1000 ) N ;
- hold_l3 DFFX1_LVT + PLACED ( 34000 1000 ) N ;
- hold_c3 DFFX1_LVT + PLACED ( 36000 1000 ) N ;
END COMPONENTS
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + FIXED ( 0 1000 ) N ;
- io_in + NET io_in + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 2000 ) N ;
- safe_in + NET safe_in + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 3000 ) N ;
END PINS
NETS 10 ;
- clk ( PIN clk ) ( io_ff CK ) ( crit_l CK ) ( crit_c CK ) ( div_ff CK ) ( div_cap CK ) ( hold_l0 CK ) ( hold_c0 CK ) ( hold_l1 CK ) ( hold_c1 CK ) ( hold_l2 CK ) ( hold_c2 CK ) ( hold_l3 CK ) ( hold_c3 CK ) + USE CLOCK ;
- io_in ( PIN io_in ) ( io_ff D ) ;
- safe_in ( PIN safe_in ) ( crit_l D ) ( div_ff D ) ( hold_l0 D ) ( hold_l1 D ) ( hold_l2 D ) ( hold_l3 D ) ;
- crit_n0 ( crit_l Q ) ( slow_buf A ) ;
- crit_n1 ( slow_buf Y ) ( crit_c D ) ;
- div_net ( div_ff Q ) ( div_cap D ) + USE CLOCK ;
- hn0 ( hold_l0 Q ) ( hold_c0 D ) ;
- hn1 ( hold_l1 Q ) ( hold_c1 D ) ;
- hn2 ( hold_l2 Q ) ( hold_c2 D ) ;
- hn3 ( hold_l3 Q ) ( hold_c3 D ) ;
END NETS
END DESIGN
)DEF");
  writeText(sub / "design.sdc", R"SDC(create_clock -name clk -period 400 [get_ports clk]
set_input_delay -clock clk 550 [get_ports io_in]
set_input_delay -clock clk 80 [get_ports safe_in]
)SDC");

  ecc_placeopt_native::resetData();
  ieco::EcoSession session;
  check(ecc_placeopt_native::initConfig({{}, sub / "out", sub / "feat"}), "mn initConfig failed");
  check(ecc_placeopt_native::initTechLef(sub / "tech.lef"), "mn initTechLef failed");
  check(ecc_placeopt_native::initLef({sub / "cells.lef"}), "mn initLef failed");
  check(ecc_placeopt_native::readDef(sub / "design.def"), "mn readDef failed");
  auto& design = session.design();
  check(design.attachFromCurrentIdm(), "mn DesignView attach failed");
  design.setClockNet(design.findNet("div_net"), true);
  ieco::OpenStaAttachConfig config;
  config.max_lib_paths = {(sub / "lvt.lib").string(), (sub / "hvt.lib").string(),
                          (sub / "buf.lib").string()};
  config.min_lib_paths = config.max_lib_paths;
  config.sdc_path = (sub / "design.sdc").string();
  config.thread_count = 1;
  check(session.timing().attachFromOpenSta(config), "mn OpenSTA attach failed");
  session.timing().updateIncremental();

  analysis::ParasiticEstimator parasitics(design, session.timing());
  const auto scale = analysis::TechDesignScale::calibrate(design, session.timing());
  const auto m0 = session.timing().globalMetricsDetailed();
  const float r2r_before = opt::detail::computeRawReg2RegSetupWns(design, session.timing());
  check(m0.raw_setup_wns < -100e-12f && r2r_before < -40e-12f &&
            opt::detail::hasReg2RegSetupGuard(r2r_before, m0.metrics.setup_wns),
        "Masked-negative r2r fixture must have negative IO WNS masking negative r2r WNS");

  opt::RepairHoldOptions opts;
  opts.hold_margin_s = 30e-12f;
  const auto res = opt::runZeroAreaHoldClosure(session, parasitics, scale, nullptr, opts);
  const float r2r_after = opt::detail::computeRawReg2RegSetupWns(design, session.timing());
  const auto lvt = design.findMaster("DFFX1_LVT");
  const auto hvt = design.findMaster("DFFX1_HVT");
  check(res.full_evals == 0u && res.swaps == 4u && res.ff_swaps == 4u && !res.aborted,
        "Masked-negative r2r ZA must close all 4 data paths without per-candidate full STA");
  check(design.instMaster(design.findInst("div_ff")) == lvt &&
            design.instMaster(design.findInst("crit_l")) == lvt,
        "ZA must protect both clock-driving div_ff and negative-setup crit_l");
  for (int i = 0; i < 4; ++i) {
    check(design.instMaster(design.findInst("hold_l" + std::to_string(i))) == hvt,
          "Data hold_l" + std::to_string(i) + " must swap to HVT");
  }
  check(r2r_after >= r2r_before - 2e-12f,
        "Masked-negative r2r setup WNS must not regress");
  session.flushAllAndDetach();
}

}  // namespace

int main() {
  try {
    const TempDirGuard temp;
    {
      ieco::EcoSession session;
      loadDesign(temp.root, session);
      analysis::ParasiticEstimator parasitics(session.design(), session.timing());
      analysis::LocalConeEvaluator eval(session, parasitics);
      opt::CellCandidates cells;
      cells.build(session.design(), session.timing());
      checkOperators(eval, cells);
      checkBudgets(eval, cells);
    }
    checkVtHoldPolishGuards(temp.root);
    checkZeroAreaBisectAndMaskedNegativeR2r(temp.root);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "seq_trial_guards failed: " << e.what() << '\n';
    return 1;
  }
}
