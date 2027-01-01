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
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/repair/clock_protection.hpp"
#include "ecc_placeopt/opt/repair/cone_opt.hpp"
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
  eval.setSlowTrialThresholdMs(std::numeric_limits<double>::infinity());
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
  opts.max_slow_trials_per_pass = 0;
  for (bool bonn : {true, false}) {
    opts.enable_bonn_roi = bonn;
    const auto start = eval.trialEvaluations();
    opt::runRepairSetup(eval, scale, cells, nullptr, opts);
    check(eval.trialEvaluations() - start == 2, "Pass limit must stop inside a five-candidate FF");
  }

  eval.setSlowTrialThresholdMs(0.0);
  opts.enable_bonn_roi = true;
  opts.max_passes = 4;
  opts.max_eval_trials_per_pass = 0;
  opts.max_slow_trials_per_pass = 3;
  opt::SetupProgress progress;
  opts.progress = &progress;
  const auto slow = eval.slowTrialEvaluations();
  opt::runRepairSetup(eval, scale, cells, nullptr, opts);
  check(eval.slowTrialEvaluations() - slow == 3 && progress.passes == 1,
        "Slow setup trials must stop the outer pass loop");

  // The lower-ID positive endpoints have no legal replacements. Reaching 12
  // trials in three probes requires the negative endpoints to go first.
  const auto start = eval.trialEvaluations();
  const auto stopped = opt::runZeroDispSameFootprintPolish(eval, cells, -1.0f, 100, 100e-12f);
  check(eval.trialEvaluations() - start == 12 && stopped.ep_ff_probes == 3 &&
            stopped.queue_probes == 0, "Polish priority or slow breaker failed");

  // Full-incremental and Steiner-baseline evaluations must also increment slowTrialEvaluations.
  const auto data = eval.design().findInst("ff12");
  check(data != ieco::kInvalidId && eval.design().isInstAlive(data),
        "Expected live ff12 instance for slow-trial counter test");
  const auto slow_before_full = eval.slowTrialEvaluations();
  {
    analysis::LocalConeEvaluator::TrialScope scope(eval, {&data, 1});
    (void)scope.evaluateFullIncremental({}, {});
  }
  check(eval.slowTrialEvaluations() == slow_before_full + 1,
        "evaluateFullIncremental did not update slowTrialEvaluations");
  const auto slow_before_steiner = eval.slowTrialEvaluations();
  {
    analysis::LocalConeEvaluator::TrialScope scope(eval, {&data, 1});
    (void)scope.evaluateSteinerBaseline({}, {});
  }
  check(eval.slowTrialEvaluations() == slow_before_steiner + 1,
        "evaluateSteinerBaseline did not update slowTrialEvaluations");
}

}  // namespace

int main() {
  try {
    const TempDirGuard temp;
    ieco::EcoSession session;
    loadDesign(temp.root, session);
    analysis::ParasiticEstimator parasitics(session.design(), session.timing());
    analysis::LocalConeEvaluator eval(session, parasitics);
    opt::CellCandidates cells;
    cells.build(session.design(), session.timing());
    checkOperators(eval, cells);
    checkBudgets(eval, cells);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "seq_trial_guards failed: " << e.what() << '\n';
    return 1;
  }
}
