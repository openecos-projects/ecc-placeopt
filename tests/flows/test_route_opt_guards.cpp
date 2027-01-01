// SPDX-License-Identifier: MIT
// Regression tests for Post-GR overflow-cliff guards, wire-fraction risk wave
// guards, bisect budget scaling, and hold-safe wire-risk driver filtering.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "PlaceoptSession.h"
#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/clock/cts_driver.hpp"
#include "ecc_placeopt/flows/route_opt_unified.hpp"
#include "ecc_placeopt/opt/repair/repair_design.hpp"
#include "ieco/eco_session.hpp"

namespace {

namespace fs = std::filesystem;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("FAIL: " + msg);
  }
}

void writeText(const fs::path& p, const std::string& content) {
  std::ofstream out(p);
  check(static_cast<bool>(out), "failed to write " + p.string());
  out << content;
}

void testPostGrDrvOverflowCliff() {
  using ecc_placeopt::flows::defaultRd72OverflowGuardConfig;
  using ecc_placeopt::flows::defaultRd77bOverflowGuardConfig;
  using ecc_placeopt::flows::evaluatePostGrDrvOverflowCliff;

  const auto rd72_cfg = defaultRd72OverflowGuardConfig();
  const auto rd77b_cfg = defaultRd77bOverflowGuardConfig();

  // 1. Catastrophic overflow explosion from a clean baseline MUST be rejected
  //    even when DRV violations drop by >50% or 100%.
  {
    const auto d = evaluatePostGrDrvOverflowCliff(
        /*routing_attached=*/true, /*base_ovf=*/5.0, /*post_ovf=*/7854.0,
        /*base_drv=*/2483u, /*post_drv=*/617u, rd72_cfg);
    check(d.ovf_cliff && d.hard_cliff && !d.invalid_ovf,
          "rd72 must reject 5->7854 overflow explosion despite >50% DRV drop");
    check(d.hard_ovf_cap <= 500.0, "rd72 hard cap from clean baseline must stay bounded");
  }
  {
    const auto d = evaluatePostGrDrvOverflowCliff(
        true, 0.0, 500.0, 1000u, 0u, rd72_cfg);
    check(d.ovf_cliff && d.hard_cliff,
          "rd72 must reject 0->500 overflow explosion even on 100% DRV closure");
  }
  {
    const auto d = evaluatePostGrDrvOverflowCliff(
        true, 2.0, 5224.0, 821u, 180u, rd72_cfg);
    check(d.ovf_cliff && d.hard_cliff,
          "rd72 must reject 2->5224 overflow explosion despite >50% DRV drop");
  }
  {
    const auto d = evaluatePostGrDrvOverflowCliff(
        true, 26.0, 50351.0, 2585u, 468u, rd72_cfg);
    check(d.ovf_cliff && d.hard_cliff,
          "rd72 must reject 26->50351 overflow explosion despite >50% DRV drop");
  }
  {
    const auto d = evaluatePostGrDrvOverflowCliff(
        true, 153.0, 53623.0, 2268u, 448u, rd77b_cfg);
    check(d.ovf_cliff && d.hard_cliff,
          "rd77b must reject 153->53623 low-baseline explosion despite >50% DRV drop");
  }
  {
    const auto d = evaluatePostGrDrvOverflowCliff(
        true, 5.0, 400.0, 100u, 0u, rd77b_cfg);
    check(d.ovf_cliff && d.hard_cliff,
          "rd77b must reject 5->400 overflow jump even on 100% DRV closure");
  }

  // 2. Modest safe overflow growth during genuine DRV repair MUST still commit.
  {
    const auto d1 = evaluatePostGrDrvOverflowCliff(true, 5.0, 25.0, 200u, 20u, rd72_cfg);
    check(!d1.ovf_cliff && !d1.hard_cliff && !d1.soft_cliff,
          "rd72 must allow modest 5->25 overflow during DRV repair");
    const auto d2 = evaluatePostGrDrvOverflowCliff(true, 5.0, 250.0, 200u, 150u, rd72_cfg);
    check(!d2.ovf_cliff, "rd72 must allow overflow within soft_ovf_cap");
    const auto d3 = evaluatePostGrDrvOverflowCliff(true, 5.0, 350.0, 200u, 20u, rd72_cfg);
    check(!d3.ovf_cliff,
          "rd72 must allow bounded 5->350 overflow when >=50% DRVs are repaired from clean baseline");
    const auto d4 = evaluatePostGrDrvOverflowCliff(true, 5.0, 250.0, 100u, 10u, rd77b_cfg);
    check(!d4.ovf_cliff,
          "rd77b must allow bounded 5->250 overflow when >=50% DRVs are repaired from clean baseline");
  }

  // 3. Soft cliff still rejects >soft_ovf_cap when DRV cut is <50% or base_drv==0.
  {
    const auto d_modest = evaluatePostGrDrvOverflowCliff(true, 5.0, 300.0, 200u, 150u, rd72_cfg);
    check(d_modest.ovf_cliff && d_modest.soft_cliff && !d_modest.hard_cliff,
          "rd72 must reject 5->300 when DRV drop is <50%");
    const auto d_zero = evaluatePostGrDrvOverflowCliff(true, 5.0, 300.0, 0u, 0u, rd72_cfg);
    check(d_zero.ovf_cliff && d_zero.soft_cliff,
          "rd72 must reject 5->300 when base_drv is 0");
    const auto d_77b = evaluatePostGrDrvOverflowCliff(true, 5.0, 200.0, 100u, 80u, rd77b_cfg);
    check(d_77b.ovf_cliff && d_77b.soft_cliff && !d_77b.hard_cliff,
          "rd77b must reject 5->200 when DRV drop is <50%");
  }

  // 4. Already-congested baselines (>=200, >=2000) enforce tiered caps unconditionally.
  {
    const auto d_ok = evaluatePostGrDrvOverflowCliff(true, 206.5, 341.5, 262u, 34u, rd72_cfg);
    check(!d_ok.ovf_cliff, "already-congested 206.5->341.5 within cap must be allowed");
    const auto d_bad = evaluatePostGrDrvOverflowCliff(true, 250.0, 550.0, 500u, 100u, rd72_cfg);
    check(d_bad.ovf_cliff && d_bad.hard_cliff && d_bad.soft_cliff,
          "already-congested 250->550 must reject even on >50% DRV cut");
    const auto d_hi_ok = evaluatePostGrDrvOverflowCliff(true, 2500.0, 2700.0, 500u, 100u, rd72_cfg);
    check(!d_hi_ok.ovf_cliff, "high-ovf 2500->2700 within 1.10x cap must be allowed");
    const auto d_hi_bad = evaluatePostGrDrvOverflowCliff(true, 2500.0, 2800.0, 500u, 0u, rd72_cfg);
    check(d_hi_bad.ovf_cliff && d_hi_bad.hard_cliff,
          "high-ovf 2500->2800 above 1.10x cap must reject unconditionally");
  }

  // 5. Robustness edge cases: NaN/Inf, detached routing, uint32 wraparound.
  {
    const auto d_nan = evaluatePostGrDrvOverflowCliff(
        true, 5.0, std::numeric_limits<double>::quiet_NaN(), 100u, 0u, rd72_cfg);
    check(d_nan.ovf_cliff && d_nan.invalid_ovf, "NaN post_ovf must reject");
    const auto d_inf = evaluatePostGrDrvOverflowCliff(
        true, 5.0, std::numeric_limits<double>::infinity(), 100u, 0u, rd72_cfg);
    check(d_inf.ovf_cliff && d_inf.invalid_ovf, "Inf post_ovf must reject");
    const auto d_det = evaluatePostGrDrvOverflowCliff(false, 5.0, 99999.0, 100u, 0u, rd72_cfg);
    check(!d_det.ovf_cliff, "detached routing must not trip overflow cliff");
    const auto d_wrap = evaluatePostGrDrvOverflowCliff(
        true, 5.0, 300.0, 0xA0000000u, 0x90000000u, rd72_cfg);
    check(d_wrap.ovf_cliff && d_wrap.soft_cliff,
          "large uint32 post_drv*2 must not wrap around into a false strong_drv_win");
  }
}

void testPostGrRisk77cGuardAndBudget() {
  using ecc_placeopt::flows::computePostGrRisk77cBisectBudget;
  using ecc_placeopt::flows::evaluatePostGrRisk77cGuard;
  using ecc_placeopt::flows::PostGrRisk77cGuardMetrics;

  // 1. Entry-baseline hold anchoring: prior-stage hold drift below hold_margin
  //    or negative hold_wns MUST NOT force impossible rollbacks when 7.7c preserves hold.
  {
    PostGrRisk77cGuardMetrics m;
    m.util_before = 0.45;
    m.util_after = 0.451;
    m.util_cap = 0.945;
    m.ovf_before = 0.0;
    m.ovf_after = 0.0;
    m.setup_wns_before_s = 0.0;
    m.setup_wns_after_s = 0.0;
    m.hold_wns_before_s = 0.0;
    m.hold_wns_after_s = 0.0;
    m.raw_hold_before_s = 70e-12;
    m.raw_hold_after_s = 69e-12;
    m.hold_margin_s = 100e-12;
    const auto d = evaluatePostGrRisk77cGuard(m);
    check(d.accept && !d.hold_regressed,
          "risk77c must accept when prior stage drifted raw_hold below margin and 7.7c holds steady");
  }
  {
    PostGrRisk77cGuardMetrics m;
    m.util_before = 0.23;
    m.util_after = 0.231;
    m.hold_wns_before_s = -5.4e-12;
    m.hold_wns_after_s = -5.4e-12;
    m.raw_hold_before_s = -5.4e-12;
    m.raw_hold_after_s = -5.4e-12;
    m.hold_margin_s = 100e-12;
    const auto d = evaluatePostGrRisk77cGuard(m);
    check(d.accept && !d.hold_regressed,
          "risk77c must accept hold-neutral edits even when entering with pre-existing -5.4ps hold");
  }

  // 2. Active regressions introduced by 7.7c MUST still be rejected cleanly.
  {
    PostGrRisk77cGuardMetrics base;
    base.util_before = 0.45;
    base.util_after = 0.451;
    base.ovf_before = 10.0;
    base.ovf_after = 12.0;
    base.setup_wns_before_s = 0.0;
    base.setup_wns_after_s = 0.0;
    base.hold_wns_before_s = 0.0;
    base.hold_wns_after_s = 0.0;
    base.raw_hold_before_s = 100.1e-12;
    base.raw_hold_after_s = 100.0e-12;
    base.hold_margin_s = 100e-12;
    base.drv_before = 0;
    base.drv_after = 0;
    check(evaluatePostGrRisk77cGuard(base).accept, "clean risk77c wave must accept");

    auto m_hold = base;
    m_hold.raw_hold_after_s = 92e-12;
    const auto d_hold = evaluatePostGrRisk77cGuard(m_hold);
    check(!d_hold.accept && d_hold.hold_regressed,
          "risk77c must reject >5ps raw_hold erosion below entry baseline");

    auto m_neg_hold = base;
    m_neg_hold.hold_wns_after_s = -2.0e-12;
    const auto d_neg_hold = evaluatePostGrRisk77cGuard(m_neg_hold);
    check(!d_neg_hold.accept && d_neg_hold.hold_regressed,
          "risk77c must reject turning non-negative hold_wns negative");

    auto m_ovf = base;
    m_ovf.ovf_after = 60.0;
    const auto d_ovf = evaluatePostGrRisk77cGuard(m_ovf);
    check(!d_ovf.accept && d_ovf.ovf_exploded,
          "risk77c must reject overflow exceeding max(ovf+40, 1.15*ovf)");

    auto m_wns = base;
    m_wns.setup_wns_after_s = -20e-12;
    const auto d_wns = evaluatePostGrRisk77cGuard(m_wns);
    check(!d_wns.accept && d_wns.setup_regressed,
          "risk77c must reject >15ps setup WNS drop");

    auto m_drv = base;
    m_drv.drv_after = 1;
    const auto d_drv = evaluatePostGrRisk77cGuard(m_drv);
    check(!d_drv.accept && d_drv.drv_regressed,
          "risk77c must reject any new DRV");

    auto m_r2r = base;
    m_r2r.guard_r2r = true;
    m_r2r.raw_r2r_before_s = 10e-12;
    m_r2r.raw_r2r_after_s = -3e-12;
    const auto d_r2r = evaluatePostGrRisk77cGuard(m_r2r);
    check(!d_r2r.accept && d_r2r.r2r_regressed,
          "risk77c must reject turning positive reg2reg negative");
  }

  // 3. Speculative 7.7c bisect budget scales down cleanly on large netlists.
  {
    const auto small = computePostGrRisk77cBisectBudget(5000u);
    const auto med = computePostGrRisk77cBisectBudget(50000u);
    const auto large = computePostGrRisk77cBisectBudget(212252u);
    check(small.max_trials == 24u && small.min_chunk == 1u,
          "small netlist retains full 24-trial bisect budget");
    check(med.max_trials == 12u && med.min_chunk == 2u,
          "medium netlist uses 12-trial bisect budget");
    check(large.max_trials == 10u && large.min_chunk == 4u,
          "large netlist caps speculative risk77c bisect at 10 trials and min_chunk=4");
  }
}

void testWireSlewRiskAndBreadthFirstRetries() {
  using ecc_placeopt::opt::detail::isWireDominatedSlewRisk;
  const float inf = std::numeric_limits<float>::infinity();
  check(isWireDominatedSlewRisk(0.50f, 0.50f, 0.80f, 0.72f) &&
            !isWireDominatedSlewRisk(0.49f, 0.50f, 0.80f, 0.72f) &&
            !isWireDominatedSlewRisk(0.90f, 0.50f, 0.72f, 0.72f) &&
            !isWireDominatedSlewRisk(inf, 0.50f, 0.80f, 0.72f) &&
            !isWireDominatedSlewRisk(0.90f, 0.50f, inf, 0.72f) &&
            !isWireDominatedSlewRisk(0.90f, 0.50f, 0.80f, 0.0f) &&
            !isWireDominatedSlewRisk(0.90f, 0.50f, 1.10f, 1.0f),
        "wire risk requires a finite wire-dominated load above an enabled threshold");

  std::vector<ieco::NetId> nets(64);
  std::iota(nets.begin(), nets.end(), 0u);
  uint32_t trials = 0;
  const auto [committed, skipped] = ecc_placeopt::flows::bisectTransactionalNetWave(
      nets, [&](const auto& subset) {
        if (trials < 4) {
          check(subset.size() == 16 && subset.front() == trials * 16,
                "all initial chunks must run before any retries");
        }
        ++trials;
        return std::none_of(subset.begin(), subset.end(), [](auto n) { return n == 1 || n == 9; });
      }, 12, 16, 2);
  check(trials == 12 && committed >= 56 && committed + skipped == nets.size(),
        "two early culprits must leave at least 56 clean repairs within budget");
}

void testWireFractionRiskRespectsHoldPrefilter() {
  const fs::path tmp =
      fs::temp_directory_path() / "ecc_test_route_opt_guards_wire_risk_hold";
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  const fs::path tech_lef = tmp / "tech.lef";
  const fs::path cell_lef = tmp / "cells.lef";
  const fs::path slow_lib = tmp / "slow.lib";
  const fs::path fast_lib = tmp / "fast.lib";
  const fs::path def_path = tmp / "design.def";
  const fs::path sdc_path = tmp / "design.sdc";
  const fs::path cfg_path = tmp / "db.json";

  writeText(tech_lef, R"LEF(VERSION 5.8 ;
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
)LEF");

  auto makeLib = [](const char* lib_name, double scale) {
    auto s = [scale](double v) {
      char buf[32];
      std::snprintf(buf, sizeof(buf), "%.4f", v * scale);
      return std::string(buf);
    };
    return std::string("library(") + lib_name + R"LIB() {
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
  lu_table_template(d2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.01, 0.20");
    index_2 ("0.002, 0.120");
  }
  cell(BUF_X2) {
    area : 2.0;
    pin(A) { direction : input; capacitance : 0.003; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.150;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2) { values(")LIB" +
           s(0.030) + ", " + s(0.090) + "\", \"" + s(0.040) + ", " + s(0.110) + R"LIB("); }
        cell_fall(d2) { values(")LIB" +
           s(0.030) + ", " + s(0.090) + "\", \"" + s(0.040) + ", " + s(0.110) + R"LIB("); }
        rise_transition(d2) { values(")LIB" +
           s(0.020) + ", " + s(0.080) + "\", \"" + s(0.030) + ", " + s(0.100) + R"LIB("); }
        fall_transition(d2) { values(")LIB" +
           s(0.020) + ", " + s(0.080) + "\", \"" + s(0.030) + ", " + s(0.100) + R"LIB("); }
      }
    }
  }
  cell(INV_X1) {
    area : 1.0;
    pin(A) { direction : input; capacitance : 0.002; }
    pin(Y) {
      direction : output; function : "!A"; max_capacitance : 0.085;
      timing() {
        related_pin : "A"; timing_sense : negative_unate;
        cell_rise(d2) { values(")LIB" +
           s(0.040) + ", " + s(0.160) + "\", \"" + s(0.050) + ", " + s(0.180) + R"LIB("); }
        cell_fall(d2) { values(")LIB" +
           s(0.040) + ", " + s(0.160) + "\", \"" + s(0.050) + ", " + s(0.180) + R"LIB("); }
        rise_transition(d2) { values(")LIB" +
           s(0.025) + ", " + s(0.140) + "\", \"" + s(0.035) + ", " + s(0.160) + R"LIB("); }
        fall_transition(d2) { values(")LIB" +
           s(0.025) + ", " + s(0.140) + "\", \"" + s(0.035) + ", " + s(0.160) + R"LIB("); }
      }
    }
  }
  cell(INV_X4) {
    area : 2.5;
    pin(A) { direction : input; capacitance : 0.006; }
    pin(Y) {
      direction : output; function : "!A"; max_capacitance : 0.250;
      timing() {
        related_pin : "A"; timing_sense : negative_unate;
        cell_rise(d2) { values(")LIB" +
           s(0.015) + ", " + s(0.045) + "\", \"" + s(0.020) + ", " + s(0.055) + R"LIB("); }
        cell_fall(d2) { values(")LIB" +
           s(0.015) + ", " + s(0.045) + "\", \"" + s(0.020) + ", " + s(0.055) + R"LIB("); }
        rise_transition(d2) { values(")LIB" +
           s(0.010) + ", " + s(0.035) + "\", \"" + s(0.015) + ", " + s(0.045) + R"LIB("); }
        fall_transition(d2) { values(")LIB" +
           s(0.010) + ", " + s(0.035) + "\", \"" + s(0.015) + ", " + s(0.045) + R"LIB("); }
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
        rise_constraint(scalar) { values("0.030"); }
        fall_constraint(scalar) { values("0.030"); }
      }
    }
    pin(Q) {
      direction : output; function : "IQ"; max_capacitance : 0.150;
      timing() {
        related_pin : "CK"; timing_type : rising_edge;
        cell_rise(d2) { values(")LIB" +
           s(0.025) + ", " + s(0.055) + "\", \"" + s(0.035) + ", " + s(0.065) + R"LIB("); }
        cell_fall(d2) { values(")LIB" +
           s(0.025) + ", " + s(0.055) + "\", \"" + s(0.035) + ", " + s(0.065) + R"LIB("); }
        rise_transition(d2) { values(")LIB" +
           s(0.015) + ", " + s(0.040) + "\", \"" + s(0.020) + ", " + s(0.050) + R"LIB("); }
        fall_transition(d2) { values(")LIB" +
           s(0.015) + ", " + s(0.040) + "\", \"" + s(0.020) + ", " + s(0.050) + R"LIB("); }
      }
    }
  }
}
)LIB";
  };

  writeText(slow_lib, makeLib("wire_risk_slow", 1.0));
  writeText(fast_lib, makeLib("wire_risk_fast", 0.5));
  writeText(cell_lef, R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
MACRO BUF_X2
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.4 BY 1.0 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.0 0.0 0.1 0.1 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.3 0.0 0.4 0.1 ; END END Y
END BUF_X2
MACRO INV_X1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.2 BY 1.0 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.0 0.0 0.1 0.1 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.1 0.0 0.2 0.1 ; END END Y
END INV_X1
MACRO INV_X4
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.6 BY 1.0 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.0 0.0 0.1 0.1 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.5 0.0 0.6 0.1 ; END END Y
END INV_X4
MACRO DFFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.8 BY 1.0 ; SYMMETRY X Y ; SITE core ;
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.0 0.0 0.1 0.1 ; END END CK
  PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.2 0.0 0.3 0.1 ; END END D
  PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.6 0.0 0.7 0.1 ; END END Q
END DFFX1
END LIBRARY
)LEF");
  // u_drv -> ff_out spans 260um (~0.055pF wire cap < 0.090pF raw max_cap),
  // so it is strictly GR-clean raw, yet triggers wire-fraction risk with wire_risk_k=2.5.
  writeText(def_path, R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN wire_risk_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 400000 10000 ) ;
ROW r0 core 2000 1000 N DO 1900 BY 1 STEP 200 0 ;
ROW r1 core 2000 2000 FS DO 1900 BY 1 STEP 200 0 ;
ROW r2 core 2000 3000 N DO 1900 BY 1 STEP 200 0 ;
ROW r3 core 2000 4000 FS DO 1900 BY 1 STEP 200 0 ;

PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + FIXED ( 0 4000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- in0 + NET in0 + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 1000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- out0 + NET out0 + DIRECTION OUTPUT + USE SIGNAL + FIXED ( 400000 2000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
END PINS

COMPONENTS 3 ;
- ff_in DFFX1 + PLACED ( 2000 2000 ) FS ;
- u_drv INV_X1 + PLACED ( 4000 2000 ) FS ;
- ff_out DFFX1 + PLACED ( 344000 2000 ) FS ;
END COMPONENTS

NETS 5 ;
- clk ( PIN clk ) ( ff_in CK ) ( ff_out CK ) + USE CLOCK ;
- in0 ( PIN in0 ) ( ff_in D ) ;
- n_in ( ff_in Q ) ( u_drv A ) ;
- n_long ( u_drv Y ) ( ff_out D ) ;
- out0 ( ff_out Q ) ( PIN out0 ) ;
END NETS
END DESIGN
)DEF");
  writeText(sdc_path, R"SDC(
create_clock -name clk -period 5.0 [get_ports clk]
set_input_delay 0.1 -clock clk [get_ports in0]
set_output_delay 0.1 -clock clk [get_ports out0]
)SDC");
  writeText(cfg_path, std::string("{\"INPUT\":{\"tech_lef_path\":\"") + tech_lef.string() +
                          "\",\"lef_paths\":[\"" + cell_lef.string() + "\"]}}");

  float reference_slew = 0.0f;
  auto runScenario = [&](bool check_hold, bool slew_only = false) {
    ecc_placeopt_native::resetData();
    check(ecc_placeopt_native::initConfig({cfg_path, "", ""}), "initConfig");
    check(ecc_placeopt_native::initTechLef(tech_lef), "initTechLef");
    check(ecc_placeopt_native::initLef({cell_lef}), "initLef");
    check(ecc_placeopt_native::readDef(def_path), "readDef");

    ieco::EcoSession session;
    check(session.design().attachFromCurrentIdm(), "attach IDM");
    ieco::OpenStaAttachConfig ocfg;
    ocfg.max_lib_paths = {slow_lib.string()};
    ocfg.min_lib_paths = {fast_lib.string()};
    ocfg.sdc_path = sdc_path.string();
    ocfg.top_module_name = "wire_risk_top";
    ocfg.propagate_all_clocks = false;
    ocfg.thread_count = 2;
    check(session.timing().attachFromOpenSta(ocfg), "attach dual-corner OpenSTA");

    auto& dv = session.design();
    auto& tv = session.timing();
    ecc_placeopt::analysis::ParasiticEstimator est(dv, tv, nullptr);
    est.estimateAllPlacementRc();
    tv.updateIncremental();

    const ieco::InstId u_drv = dv.findInst("u_drv");
    const ieco::NetId n_long = dv.findNet("n_long");
    check(u_drv != ieco::kInvalidId && n_long != ieco::kInvalidId, "find u_drv and n_long");
    const ieco::MasterId orig_mid = dv.instMaster(u_drv);
    const ieco::PinId drv_pin = dv.netDriverPin(n_long);
    const float raw_cap = tv.netTotalCap(n_long, ieco::CornerMode::kLate);
    const float max_cap = tv.pinMaxCapLimit(drv_pin);
    check(std::isfinite(raw_cap) && std::isfinite(max_cap) && raw_cap < max_cap,
          "test net must be strictly GR-clean raw (cap=" + std::to_string(raw_cap * 1e15f) +
              "fF < lim=" + std::to_string(max_cap * 1e15f) + "fF)");
    const float early_slack = tv.pinWorstSlack(drv_pin, ieco::CornerMode::kEarly);
    check(std::isfinite(early_slack), "driver early hold slack must be finite");

    const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
    ecc_placeopt::opt::RepairDesignOptions opts;
    opts.pre_placement = false;
    opts.max_passes = 1;
    opts.max_buffers = 16;
    opts.max_nets_to_edit = 16;
    opts.allow_buffering = true;
    opts.enable_wire_fraction_risk = true;
    opts.wire_risk_k = slew_only ? 1.0f : 2.5f;
    opts.min_wire_fraction = 0.50f;
    opts.check_hold = check_hold;
    // Set hold floor strictly above the driver's early slack to emulate a tight-hold path.
    opts.hold_floor_s = early_slack + 50e-12f;
    opts.max_utilization = 0.95;

    const auto load = dv.findInstPin(dv.findInst("ff_out"), "D");
    const float slew = std::max(tv.pinSlew(load, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                                tv.pinSlew(load, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
    if (slew_only) {
      check(std::abs(slew / tv.pinMaxSlewLimit(load) - 0.80f) < 0.001f &&
                tv.pinInputCap(load, ieco::CornerMode::kLate) < raw_cap * 0.5f,
            "fixture must have 80% load slew and majority wire capacitance");
      opts.enable_driver_after_buffer = false;
      opts.wire_slew_risk_ratio = 0.0f;
      const auto control = ecc_placeopt::opt::runRepairDesign(session, est, scale, nullptr, opts);
      check(!control.inserted_buffers && !control.resized_drivers,
            "cap and raw slew must pass without the wire slew trigger");
      opts.wire_slew_risk_ratio = 0.72f;
    } else {
      reference_slew = slew;
    }
    const auto res = ecc_placeopt::opt::runRepairDesign(session, est, scale, nullptr, opts);
    if (slew_only) {
      const auto output = dv.netDriverPin(dv.pinNet(load));
      check(dv.pinNet(load) != n_long && dv.isPinAlive(output) &&
                dv.pinLocation(output).x > dv.pinLocation(drv_pin).x &&
                dv.pinLocation(output).x < dv.pinLocation(load).x,
            "the repeater must split the long wire between the driver and load");
    }
    const bool master_unchanged = (dv.instMaster(u_drv) == orig_mid);
    session.flushAllAndDetach();
    return std::pair<ecc_placeopt::opt::RepairDesignResult, bool>{res, master_unchanged};
  };

  // Control: with check_hold=false, wire-risk pass upsizes u_drv to INV_X4.
  const auto [res_no_hold, unchanged_no_hold] = runScenario(/*check_hold=*/false);
  check(res_no_hold.resized_drivers > 0u && !unchanged_no_hold,
        "control scenario with check_hold=false must upsize u_drv (resz=" +
            std::to_string(res_no_hold.resized_drivers) +
            " bufs=" + std::to_string(res_no_hold.inserted_buffers) + ")");

  // Guarded: with check_hold=true, wire-risk pass MUST skip upsizing the hold-tight
  // driver while still inserting a hold-safe repeater buffer to split the wire cap.
  const auto [res_with_hold, unchanged_with_hold] = runScenario(/*check_hold=*/true);
  check(res_with_hold.resized_drivers == 0u && unchanged_with_hold,
        "wire-risk pass with check_hold=true must skip upsizing hold-tight driver (resz=" +
            std::to_string(res_with_hold.resized_drivers) +
            " bufs=" + std::to_string(res_with_hold.inserted_buffers) + ")");
  check(res_with_hold.inserted_buffers > 0u,
        "wire-risk pass with check_hold=true must still insert hold-safe repeater buffer (resz=" +
            std::to_string(res_with_hold.resized_drivers) +
            " bufs=" + std::to_string(res_with_hold.inserted_buffers) + ")");

  // Set only the sink limit from the measured slew so driver sizing and
  // ordinary cap repair cannot account for the new repeater.
  check(reference_slew > 0 && std::isfinite(reference_slew), "missing reference slew");
  auto lib = makeLib("wire_risk_slow", 1.0);
  lib.insert(lib.find("direction : input", lib.find("pin(D)")),
             "max_transition : " + std::to_string(reference_slew * 1e9 / 0.80) + "; ");
  writeText(slow_lib, lib);
  const auto [slew_risk, unchanged] = runScenario(true, true);
  check(unchanged && slew_risk.resized_drivers == 0 && slew_risk.inserted_buffers > 0,
        "slew-only risk must split the wire without upsizing the hold-tight driver");

  fs::remove_all(tmp);
}

void testIctsCaptabCompatibilityGate() {
  using ecc_placeopt::clock::isIctsCompatibleOpenCapTabFile;
  const fs::path tmp = fs::temp_directory_path() / "ecc_test_icts_captab_gate";
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  const fs::path legacy_8col = tmp / "legacy_8col.captab";
  writeText(legacy_8col, R"(
FORMAT   OPEN_CAPTAB 1.0
PROCESS  TEST_PROC
TEMP_C   25.0
BEGIN LAYER_RC
  METAL M1 0.100 0.100 0.160 0.070 0.080 3.0e-3 5.0e-6
END LAYER_RC
BEGIN PREROUTE_CAP_TABLE
  LAYER M1
    OPEN 0.100 inf 0.050 0.0 0.0 0.0
  END LAYER
END PREROUTE_CAP_TABLE
)");
  check(!isIctsCompatibleOpenCapTabFile(legacy_8col),
        "legacy 8-column OPEN_CAPTAB 1.0 must NOT be forwarded to strict iCTS RcModelProvider");

  const fs::path nine_col = tmp / "modern_9col.captab";
  writeText(nine_col, R"(
FORMAT   OPEN_CAPTAB
PROCESS  TEST_PROC
TEMP_C   25.0
BEGIN LAYER_RC
  METAL M1 0.100 0.100 0.160 0.070 0.080 3.0e-3 5.0e-6 0.005
END LAYER_RC
BEGIN PREROUTE_CAP_TABLE
  LAYER M1
    OPEN 0.100 inf 0.050 0.0 0.0 0.0
  END LAYER
END PREROUTE_CAP_TABLE
)");
  check(isIctsCompatibleOpenCapTabFile(nine_col),
        "versionless 9-column OPEN_CAPTAB must be accepted for iCTS RcModelProvider forwarding");

  const fs::path bin_signoff = tmp / "signoff.captab";
  writeText(bin_signoff, "IRCX_CAPTAB\x00\x01\x02\x03\x04");
  check(!isIctsCompatibleOpenCapTabFile(bin_signoff),
        "standalone binary IRCX_CAPTAB without paired ITF must NOT be forwarded");

  const fs::path gz_signoff = tmp / "signoff.captab.gz";
  {
    std::ofstream gz(gz_signoff, std::ios::binary);
    const unsigned char hdr[4] = {0x1Fu, 0x8Bu, 0x08u, 0x00u};
    gz.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
  }
  check(!isIctsCompatibleOpenCapTabFile(gz_signoff),
        "standalone gzip signoff captab without paired ITF must NOT be forwarded");

  check(!isIctsCompatibleOpenCapTabFile(tmp / "missing.captab"),
        "missing captab file must return false");

  fs::remove_all(tmp);
}

}  // namespace

int main() {
  testPostGrDrvOverflowCliff();
  testPostGrRisk77cGuardAndBudget();
  testWireSlewRiskAndBreadthFirstRetries();
  testWireFractionRiskRespectsHoldPrefilter();
  testIctsCaptabCompatibilityGate();
  std::cout << "test_route_opt_guards: PASS\n";
  return 0;
}
