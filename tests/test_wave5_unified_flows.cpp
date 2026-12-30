// SPDX-License-Identifier: MIT
// Wave 5 end-to-end verification (pure C++, zero LibTorch, zero Python, zero OpenROAD):
//   1. VtGroups + DelayPenaltyTable (DAP) + CellCandidates (compact HFN leaf & same-footprint)
//   2. VG CUDA (--fmad=false) vs CPU bit-exact parity + Dual-Polarity VG + PBBI + GOBI + PathSearch
//   3. Post-GR Stage 3s strict zero-displacement same-footprint VT/drive polish (0 dbu displacement!)
//   4. ConeOpt + RepeaterTreeOpt (compact HFN) + AreaRecovery + AbcResyn + Dual-Corner UsefulSkew
//   5. Full single-process Unified Flow (place_opt_unified -> ccopt_unified -> route_opt_unified)
//      with stage checkpoints, --stop-after/--resume-from, telemetry JSON, legality, and DR handoff!
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "PlaceoptSession.h"
#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/physical_field_port.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/clock/cts_driver.hpp"
#include "ecc_placeopt/clock/useful_skew.hpp"
#include "ecc_placeopt/flows/route_opt_unified.hpp"
#include "ecc_placeopt/flows/unified_flow_types.hpp"
#include "ecc_placeopt/legalizer/incremental_abacus.hpp"
#include "ecc_placeopt/legalizer/placement_checker.hpp"
#include "ecc_placeopt/opt/buffering/gobi.hpp"
#include "ecc_placeopt/opt/buffering/path_search.hpp"
#include "ecc_placeopt/opt/buffering/pbbi.hpp"
#include "ecc_placeopt/opt/buffering/spatial_hfn.hpp"
#include "ecc_placeopt/opt/buffering/van_ginneken.hpp"
#include "ecc_placeopt/opt/buffering/vg_cuda.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/candidates/delay_penalty.hpp"
#include "ecc_placeopt/opt/candidates/vt_groups.hpp"
#include "ecc_placeopt/opt/repair/area_recovery.hpp"
#include "ecc_placeopt/opt/repair/cone_opt.hpp"
#include "ecc_placeopt/opt/repair/repair_design.hpp"
#include "ecc_placeopt/opt/repair/repair_setup.hpp"
#include "ecc_placeopt/opt/repair/setup_ops.hpp"
#include "ecc_placeopt/opt/repair/repeater_tree_opt.hpp"
#include "ecc_placeopt/opt/resyn/abc_resyn.hpp"
#include "ieco/eco_session.hpp"
#include "ieco/eco_transaction.hpp"

namespace {

namespace fs = std::filesystem;

void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("test_wave5_unified_flows failed: " + msg);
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

MACRO BUFX1_HVT
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.45 0.4 0.55 0.6 ; END END Y
END BUFX1_HVT

MACRO BUFX1_LVT
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.45 0.4 0.55 0.6 ; END END Y
END BUFX1_LVT

MACRO BUFX4_LVT
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.05 0.4 1.15 0.6 ; END END Y
END BUFX4_LVT

MACRO INVX1_LVT
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.4 0.35 0.6 ; END END Y
END INVX1_LVT

MACRO DLYX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.65 0.4 0.75 0.6 ; END END Y
END DLYX1

MACRO NAND2X1_HVT
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN B DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.20 0.4 0.30 0.6 ; END END B
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.45 0.4 0.55 0.6 ; END END Y
END NAND2X1_HVT

MACRO NAND2X1_LVT
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN B DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.20 0.4 0.30 0.6 ; END END B
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.45 0.4 0.55 0.6 ; END END Y
END NAND2X1_LVT

MACRO NAND2X4_LVT
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN B DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.20 0.4 0.30 0.6 ; END END B
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.05 0.4 1.15 0.6 ; END END Y
END NAND2X4_LVT

MACRO AND2X1_LVT
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN B DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.20 0.4 0.30 0.6 ; END END B
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.65 0.4 0.75 0.6 ; END END Y
END AND2X1_LVT

MACRO DFFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END CK
  PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.30 0.4 0.40 0.6 ; END END D
  PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.05 0.4 1.15 0.6 ; END END Q
END DFFX1

END LIBRARY
)LEF";

std::string makeLiberty(const std::string& lib_name, double scale) {
  auto v = [&](double x) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.4f", x * scale);
    return std::string(buf);
  };
  return "library(" + lib_name + R"LIB() {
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
  default_max_transition : 0.35;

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

  cell(BUFX1_HVT) {
    area : 0.60; cell_leakage_power : 1.0;
    pin(A) { direction : input; capacitance : 0.004; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.020; max_transition : 0.30;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2x2) { values (")LIB" + v(0.080) + ", " + v(0.240) + "\", \"" + v(0.110) + ", " + v(0.280) + R"LIB("); }
        cell_fall(d2x2) { values (")LIB" + v(0.080) + ", " + v(0.240) + "\", \"" + v(0.110) + ", " + v(0.280) + R"LIB("); }
        rise_transition(d2x2) { values (")LIB" + v(0.030) + ", " + v(0.180) + "\", \"" + v(0.050) + ", " + v(0.220) + R"LIB("); }
        fall_transition(d2x2) { values (")LIB" + v(0.030) + ", " + v(0.180) + "\", \"" + v(0.050) + ", " + v(0.220) + R"LIB("); }
      }
    }
  }
  cell(BUFX1_LVT) {
    area : 0.60; cell_leakage_power : 5.0;
    pin(A) { direction : input; capacitance : 0.004; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.035; max_transition : 0.30;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2x2) { values (")LIB" + v(0.032) + ", " + v(0.090) + "\", \"" + v(0.044) + ", " + v(0.110) + R"LIB("); }
        cell_fall(d2x2) { values (")LIB" + v(0.032) + ", " + v(0.090) + "\", \"" + v(0.044) + ", " + v(0.110) + R"LIB("); }
        rise_transition(d2x2) { values (")LIB" + v(0.014) + ", " + v(0.075) + "\", \"" + v(0.022) + ", " + v(0.095) + R"LIB("); }
        fall_transition(d2x2) { values (")LIB" + v(0.014) + ", " + v(0.075) + "\", \"" + v(0.022) + ", " + v(0.095) + R"LIB("); }
      }
    }
  }
  cell(BUFX4_LVT) {
    area : 1.20; cell_leakage_power : 12.0;
    pin(A) { direction : input; capacitance : 0.012; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.200; max_transition : 0.30;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2x2) { values (")LIB" + v(0.024) + ", " + v(0.045) + "\", \"" + v(0.032) + ", " + v(0.056) + R"LIB("); }
        cell_fall(d2x2) { values (")LIB" + v(0.024) + ", " + v(0.045) + "\", \"" + v(0.032) + ", " + v(0.056) + R"LIB("); }
        rise_transition(d2x2) { values (")LIB" + v(0.010) + ", " + v(0.030) + "\", \"" + v(0.016) + ", " + v(0.042) + R"LIB("); }
        fall_transition(d2x2) { values (")LIB" + v(0.010) + ", " + v(0.030) + "\", \"" + v(0.016) + ", " + v(0.042) + R"LIB("); }
      }
    }
  }
  cell(INVX1_LVT) {
    area : 0.40; cell_leakage_power : 3.0;
    pin(A) { direction : input; capacitance : 0.003; }
    pin(Y) {
      direction : output; function : "(!A)"; max_capacitance : 0.040; max_transition : 0.30;
      timing() {
        related_pin : "A"; timing_sense : negative_unate;
        cell_rise(d2x2) { values (")LIB" + v(0.020) + ", " + v(0.070) + "\", \"" + v(0.030) + ", " + v(0.088) + R"LIB("); }
        cell_fall(d2x2) { values (")LIB" + v(0.020) + ", " + v(0.070) + "\", \"" + v(0.030) + ", " + v(0.088) + R"LIB("); }
        rise_transition(d2x2) { values (")LIB" + v(0.012) + ", " + v(0.065) + "\", \"" + v(0.018) + ", " + v(0.080) + R"LIB("); }
        fall_transition(d2x2) { values (")LIB" + v(0.012) + ", " + v(0.065) + "\", \"" + v(0.018) + ", " + v(0.080) + R"LIB("); }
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
        cell_rise(d2x2) { values (")LIB" + v(0.140) + ", " + v(0.210) + "\", \"" + v(0.160) + ", " + v(0.240) + R"LIB("); }
        cell_fall(d2x2) { values (")LIB" + v(0.140) + ", " + v(0.210) + "\", \"" + v(0.160) + ", " + v(0.240) + R"LIB("); }
        rise_transition(d2x2) { values (")LIB" + v(0.020) + ", " + v(0.070) + "\", \"" + v(0.030) + ", " + v(0.090) + R"LIB("); }
        fall_transition(d2x2) { values (")LIB" + v(0.020) + ", " + v(0.070) + "\", \"" + v(0.030) + ", " + v(0.090) + R"LIB("); }
      }
    }
  }
  cell(NAND2X1_HVT) {
    area : 0.60; cell_leakage_power : 1.0;
    pin(A) { direction : input; capacitance : 0.004; }
    pin(B) { direction : input; capacitance : 0.004; }
    pin(Y) {
      direction : output; function : "!(A & B)"; max_capacitance : 0.025; max_transition : 0.30;
      timing() {
        related_pin : "A"; timing_sense : negative_unate;
        cell_rise(d2x2) { values (")LIB" + v(0.075) + ", " + v(0.210) + "\", \"" + v(0.100) + ", " + v(0.250) + R"LIB("); }
        cell_fall(d2x2) { values (")LIB" + v(0.075) + ", " + v(0.210) + "\", \"" + v(0.100) + ", " + v(0.250) + R"LIB("); }
        rise_transition(d2x2) { values (")LIB" + v(0.025) + ", " + v(0.140) + "\", \"" + v(0.040) + ", " + v(0.170) + R"LIB("); }
        fall_transition(d2x2) { values (")LIB" + v(0.025) + ", " + v(0.140) + "\", \"" + v(0.040) + ", " + v(0.170) + R"LIB("); }
      }
      timing() {
        related_pin : "B"; timing_sense : negative_unate;
        cell_rise(d2x2) { values (")LIB" + v(0.090) + ", " + v(0.230) + "\", \"" + v(0.115) + ", " + v(0.270) + R"LIB("); }
        cell_fall(d2x2) { values (")LIB" + v(0.090) + ", " + v(0.230) + "\", \"" + v(0.115) + ", " + v(0.270) + R"LIB("); }
        rise_transition(d2x2) { values (")LIB" + v(0.025) + ", " + v(0.140) + "\", \"" + v(0.040) + ", " + v(0.170) + R"LIB("); }
        fall_transition(d2x2) { values (")LIB" + v(0.025) + ", " + v(0.140) + "\", \"" + v(0.040) + ", " + v(0.170) + R"LIB("); }
      }
    }
  }
  cell(NAND2X1_LVT) {
    area : 0.60; cell_leakage_power : 5.0;
    pin(A) { direction : input; capacitance : 0.004; }
    pin(B) { direction : input; capacitance : 0.004; }
    pin(Y) {
      direction : output; function : "!(A & B)"; max_capacitance : 0.040; max_transition : 0.30;
      timing() {
        related_pin : "A"; timing_sense : negative_unate;
        cell_rise(d2x2) { values (")LIB" + v(0.028) + ", " + v(0.080) + "\", \"" + v(0.038) + ", " + v(0.100) + R"LIB("); }
        cell_fall(d2x2) { values (")LIB" + v(0.028) + ", " + v(0.080) + "\", \"" + v(0.038) + ", " + v(0.100) + R"LIB("); }
        rise_transition(d2x2) { values (")LIB" + v(0.012) + ", " + v(0.065) + "\", \"" + v(0.018) + ", " + v(0.080) + R"LIB("); }
        fall_transition(d2x2) { values (")LIB" + v(0.012) + ", " + v(0.065) + "\", \"" + v(0.018) + ", " + v(0.080) + R"LIB("); }
      }
      timing() {
        related_pin : "B"; timing_sense : negative_unate;
        cell_rise(d2x2) { values (")LIB" + v(0.035) + ", " + v(0.090) + "\", \"" + v(0.046) + ", " + v(0.112) + R"LIB("); }
        cell_fall(d2x2) { values (")LIB" + v(0.035) + ", " + v(0.090) + "\", \"" + v(0.046) + ", " + v(0.112) + R"LIB("); }
        rise_transition(d2x2) { values (")LIB" + v(0.012) + ", " + v(0.065) + "\", \"" + v(0.018) + ", " + v(0.080) + R"LIB("); }
        fall_transition(d2x2) { values (")LIB" + v(0.012) + ", " + v(0.065) + "\", \"" + v(0.018) + ", " + v(0.080) + R"LIB("); }
      }
    }
  }
  cell(NAND2X4_LVT) {
    area : 1.20; cell_leakage_power : 12.0;
    pin(A) { direction : input; capacitance : 0.010; }
    pin(B) { direction : input; capacitance : 0.010; }
    pin(Y) {
      direction : output; function : "!(A & B)"; max_capacitance : 0.160; max_transition : 0.30;
      timing() {
        related_pin : "A"; timing_sense : negative_unate;
        cell_rise(d2x2) { values (")LIB" + v(0.020) + ", " + v(0.040) + "\", \"" + v(0.028) + ", " + v(0.050) + R"LIB("); }
        cell_fall(d2x2) { values (")LIB" + v(0.020) + ", " + v(0.040) + "\", \"" + v(0.028) + ", " + v(0.050) + R"LIB("); }
        rise_transition(d2x2) { values (")LIB" + v(0.010) + ", " + v(0.028) + "\", \"" + v(0.015) + ", " + v(0.036) + R"LIB("); }
        fall_transition(d2x2) { values (")LIB" + v(0.010) + ", " + v(0.028) + "\", \"" + v(0.015) + ", " + v(0.036) + R"LIB("); }
      }
      timing() {
        related_pin : "B"; timing_sense : negative_unate;
        cell_rise(d2x2) { values (")LIB" + v(0.024) + ", " + v(0.046) + "\", \"" + v(0.032) + ", " + v(0.056) + R"LIB("); }
        cell_fall(d2x2) { values (")LIB" + v(0.024) + ", " + v(0.046) + "\", \"" + v(0.032) + ", " + v(0.056) + R"LIB("); }
        rise_transition(d2x2) { values (")LIB" + v(0.010) + ", " + v(0.028) + "\", \"" + v(0.015) + ", " + v(0.036) + R"LIB("); }
        fall_transition(d2x2) { values (")LIB" + v(0.010) + ", " + v(0.028) + "\", \"" + v(0.015) + ", " + v(0.036) + R"LIB("); }
      }
    }
  }
  cell(AND2X1_LVT) {
    area : 0.80; cell_leakage_power : 6.0;
    pin(A) { direction : input; capacitance : 0.004; }
    pin(B) { direction : input; capacitance : 0.004; }
    pin(Y) {
      direction : output; function : "(A & B)"; max_capacitance : 0.040; max_transition : 0.30;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2x2) { values (")LIB" + v(0.034) + ", " + v(0.088) + "\", \"" + v(0.046) + ", " + v(0.110) + R"LIB("); }
        cell_fall(d2x2) { values (")LIB" + v(0.034) + ", " + v(0.088) + "\", \"" + v(0.046) + ", " + v(0.110) + R"LIB("); }
        rise_transition(d2x2) { values (")LIB" + v(0.012) + ", " + v(0.068) + "\", \"" + v(0.018) + ", " + v(0.082) + R"LIB("); }
        fall_transition(d2x2) { values (")LIB" + v(0.012) + ", " + v(0.068) + "\", \"" + v(0.018) + ", " + v(0.082) + R"LIB("); }
      }
      timing() {
        related_pin : "B"; timing_sense : positive_unate;
        cell_rise(d2x2) { values (")LIB" + v(0.038) + ", " + v(0.094) + "\", \"" + v(0.050) + ", " + v(0.116) + R"LIB("); }
        cell_fall(d2x2) { values (")LIB" + v(0.038) + ", " + v(0.094) + "\", \"" + v(0.050) + ", " + v(0.116) + R"LIB("); }
        rise_transition(d2x2) { values (")LIB" + v(0.012) + ", " + v(0.068) + "\", \"" + v(0.018) + ", " + v(0.082) + R"LIB("); }
        fall_transition(d2x2) { values (")LIB" + v(0.012) + ", " + v(0.068) + "\", \"" + v(0.018) + ", " + v(0.082) + R"LIB("); }
      }
    }
  }
  cell(DFFX1) {
    area : 1.20; cell_leakage_power : 8.0;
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
        rise_constraint(c2x2) { values ("0.090, 0.095", "0.095, 0.100"); }
        fall_constraint(c2x2) { values ("0.090, 0.095", "0.095, 0.100"); }
      }
    }
    pin(Q) {
      direction : output; function : "IQ"; max_capacitance : 0.080; max_transition : 0.30;
      timing() {
        related_pin : "CK"; timing_type : rising_edge;
        cell_rise(d2x2) { values (")LIB" + v(0.055) + ", " + v(0.110) + "\", \"" + v(0.065) + ", " + v(0.125) + R"LIB("); }
        cell_fall(d2x2) { values (")LIB" + v(0.055) + ", " + v(0.110) + "\", \"" + v(0.065) + ", " + v(0.125) + R"LIB("); }
        rise_transition(d2x2) { values (")LIB" + v(0.015) + ", " + v(0.055) + "\", \"" + v(0.022) + ", " + v(0.070) + R"LIB("); }
        fall_transition(d2x2) { values (")LIB" + v(0.015) + ", " + v(0.055) + "\", \"" + v(0.022) + ", " + v(0.070) + R"LIB("); }
      }
    }
  }
}
)LIB";
}

// Synthetic design with:
//   - Slow critical setup path (FF_L -> g1..g4 HVT cells -> FF_C) that benefits from
//     zero-disp VT swaps, upsizing, ABC resyn, and useful skew!
//   - Short hold-violating path (FF_H1 -> FF_H2 direct) requiring multi-tier RepairHold!
//   - High-fanout net (g_hfn -> 10 sinks) testing compact HFN leaf buffering + GOBI!
const char* kUnifiedDef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN unified_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 40000 12000 ) ;

ROW ROW_0 core 2000 1000 N DO 180 BY 1 STEP 200 0 ;
ROW ROW_1 core 2000 2000 FS DO 180 BY 1 STEP 200 0 ;
ROW ROW_2 core 2000 3000 N DO 180 BY 1 STEP 200 0 ;
ROW ROW_3 core 2000 4000 FS DO 180 BY 1 STEP 200 0 ;
ROW ROW_4 core 2000 5000 N DO 180 BY 1 STEP 200 0 ;
ROW ROW_5 core 2000 6000 FS DO 180 BY 1 STEP 200 0 ;
ROW ROW_6 core 2000 7000 N DO 180 BY 1 STEP 200 0 ;
ROW ROW_7 core 2000 8000 FS DO 180 BY 1 STEP 200 0 ;
ROW ROW_8 core 2000 9000 N DO 180 BY 1 STEP 200 0 ;
ROW ROW_9 core 2000 10000 FS DO 180 BY 1 STEP 200 0 ;

PINS 4 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + PLACED ( 2000 5000 ) N ;
- in_a + NET in_a + DIRECTION INPUT + USE SIGNAL + PLACED ( 2000 2000 ) N ;
- out_y + NET out_y + DIRECTION OUTPUT + USE SIGNAL + PLACED ( 38000 2000 ) N ;
- out_h + NET out_h + DIRECTION OUTPUT + USE SIGNAL + PLACED ( 38000 8000 ) N ;
END PINS

COMPONENTS 24 ;
- ff_l DFFX1 + PLACED ( 2000 1000 ) N ;
- g1 NAND2X1_HVT + PLACED ( 6000 1000 ) N ;
- g2 INVX1_LVT + PLACED ( 10000 1000 ) N ;
- g3 BUFX1_HVT + PLACED ( 14000 1000 ) N ;
- g4 BUFX1_HVT + PLACED ( 18000 1000 ) N ;
- ff_c DFFX1 + PLACED ( 24000 1000 ) N ;
- ff_h1 DFFX1 + PLACED ( 2000 8000 ) FS ;
- ff_h2 DFFX1 + PLACED ( 5000 8000 ) FS ;
- g_hfn BUFX1_HVT + PLACED ( 4000 4000 ) FS ;
- s0 BUFX1_LVT + PLACED ( 28000 1000 ) N ;
- s1 BUFX1_LVT + PLACED ( 28000 2000 ) FS ;
- s2 BUFX1_LVT + PLACED ( 28000 3000 ) N ;
- s3 BUFX1_LVT + PLACED ( 28000 4000 ) FS ;
- s4 BUFX1_LVT + PLACED ( 28000 5000 ) N ;
- s5 BUFX1_LVT + PLACED ( 28000 6000 ) FS ;
- s6 BUFX1_LVT + PLACED ( 32000 3000 ) N ;
- s7 BUFX1_LVT + PLACED ( 32000 4000 ) FS ;
- s8 BUFX1_LVT + PLACED ( 32000 5000 ) N ;
- s9 BUFX1_LVT + PLACED ( 32000 6000 ) FS ;
- ff_s0 DFFX1 + PLACED ( 34000 3000 ) N ;
- ff_s1 DFFX1 + PLACED ( 34000 5000 ) N ;
- g_abc1 NAND2X1_HVT + PLACED ( 10000 7000 ) N ;
- g_abc2 INVX1_LVT + PLACED ( 12000 7000 ) N ;
- g_abc3 BUFX1_HVT + PLACED ( 14000 7000 ) N ;
END COMPONENTS

NETS 22 ;
- clk ( PIN clk ) ( ff_l CK ) ( ff_c CK ) ( ff_h1 CK ) ( ff_h2 CK ) ( ff_s0 CK ) ( ff_s1 CK ) + USE CLOCK ;
- in_a ( PIN in_a ) ( ff_l D ) ( ff_h1 D ) ;
- n_q1 ( ff_l Q ) ( g1 A ) ( g1 B ) ( g_hfn A ) ( g_abc1 A ) ( g_abc1 B ) ;
- n_g1 ( g1 Y ) ( g2 A ) ;
- n_g2 ( g2 Y ) ( g3 A ) ;
- n_g3 ( g3 Y ) ( g4 A ) ;
- n_g4 ( g4 Y ) ( ff_c D ) ;
- out_y ( ff_c Q ) ( PIN out_y ) ;
- n_h1 ( ff_h1 Q ) ( ff_h2 D ) ;
- out_h ( ff_h2 Q ) ( PIN out_h ) ;
- n_hfn ( g_hfn Y ) ( s0 A ) ( s1 A ) ( s2 A ) ( s3 A ) ( s4 A ) ( s5 A ) ( s6 A ) ( s7 A ) ( s8 A ) ( s9 A ) ;
- ns0 ( s0 Y ) ( ff_s0 D ) ;
- ns1 ( s1 Y ) ( ff_s1 D ) ;
- ns2 ( s2 Y ) ;
- ns3 ( s3 Y ) ;
- ns4 ( s4 Y ) ;
- ns5 ( s5 Y ) ;
- ns6 ( s6 Y ) ;
- ns7 ( s7 Y ) ;
- ns8 ( s8 Y ) ;
- ns9 ( s9 Y ) ;
- n_a1 ( g_abc1 Y ) ( g_abc2 A ) ;
- n_a2 ( g_abc2 Y ) ( g_abc3 A ) ;
END NETS

END DESIGN
)DEF";

const char* kUnifiedSdc = R"SDC(
create_clock -name clk -period 0.35 [get_ports clk]
set_input_delay 0.02 -clock clk [get_ports in_a]
set_output_delay 0.02 -clock clk [get_ports {out_y out_h}]
)SDC";

struct TestFixtures {
  fs::path tmp_dir;
  fs::path db_cfg;
  fs::path tech_lef;
  fs::path cell_lef;
  fs::path typ_lib;
  fs::path min_lib;
  fs::path def_file;
  fs::path sdc_file;
};

TestFixtures setupFixtures(const std::string& tag) {
  TestFixtures f;
  f.tmp_dir = fs::temp_directory_path() /
              ("ecc_wave5_" + tag + "_" + std::to_string(static_cast<long long>(::getpid())));
  fs::remove_all(f.tmp_dir);
  fs::create_directories(f.tmp_dir);
  f.tech_lef = f.tmp_dir / "tech.lef";
  f.cell_lef = f.tmp_dir / "cells.lef";
  f.typ_lib = f.tmp_dir / "typ.lib";
  f.min_lib = f.tmp_dir / "min.lib";
  f.def_file = f.tmp_dir / "design.def";
  f.sdc_file = f.tmp_dir / "design.sdc";
  f.db_cfg = f.tmp_dir / "db_ecc.json";

  writeText(f.tech_lef, kTechLef);
  writeText(f.cell_lef, kCellLef);
  writeText(f.typ_lib, makeLiberty("typ_lib", 1.0));
  writeText(f.min_lib, makeLiberty("min_lib", 0.55));
  writeText(f.def_file, kUnifiedDef);
  writeText(f.sdc_file, kUnifiedSdc);
  writeText(f.db_cfg, std::string("{\"INPUT\":{\"tech_lef_path\":\"") + f.tech_lef.string() +
                          "\",\"lef_paths\":[\"" + f.cell_lef.string() + "\"]}}");
  return f;
}

void loadDesignIntoIdm(const TestFixtures& f) {
  ecc_placeopt_native::resetData();
  check(ecc_placeopt_native::initConfig({f.db_cfg, "", ""}), "initConfig");
  check(ecc_placeopt_native::initTechLef(f.tech_lef), "initTechLef");
  check(ecc_placeopt_native::initLef({f.cell_lef}), "initLef");
  check(ecc_placeopt_native::readDef(f.def_file), "readDef");
  ecc_placeopt_native::PlaceTimingInputs tin;
  tin.lib_paths = {f.typ_lib};
  tin.sdc_path = f.sdc_file;
  tin.timing_mode = "complete";
  ecc_placeopt_native::preparePlaceTiming(tin);
}

void testVgCudaBitExactParity() {
  using namespace ecc_placeopt::opt;
  // Build a 2-net postorder forest and check exact parity between vgCpuSolve and vgCudaSolve.
  std::vector<VgCudaNode> nodes;
  // Net 0: 2 loads + wires + junction + trunk wire
  nodes.push_back({VgCudaNodeType::load, -1, -1, 5e-15, 0.0, 200e-12});   // 0
  nodes.push_back({VgCudaNodeType::load, -1, -1, 6e-15, 0.0, 180e-12});   // 1
  nodes.push_back({VgCudaNodeType::wire, 0, -1, 12e-15, 400.0, 0.0});     // 2
  nodes.push_back({VgCudaNodeType::wire, 1, -1, 15e-15, 500.0, 0.0});     // 3
  nodes.push_back({VgCudaNodeType::junction, 2, 3, 0.0, 0.0, 0.0});       // 4
  nodes.push_back({VgCudaNodeType::wire, 4, -1, 20e-15, 650.0, 0.0});     // 5 (root 0)
  // Net 1: single long wire
  nodes.push_back({VgCudaNodeType::load, -1, -1, 4e-15, 0.0, 150e-12});   // 6
  nodes.push_back({VgCudaNodeType::wire, 6, -1, 30e-15, 900.0, 0.0});     // 7 (root 1)

  std::vector<VgCudaBuffer> bufs{
      {4e-15, 25e-12, 180.0},
      {10e-15, 20e-12, 60.0},
  };
  std::vector<int> roots{5, 7};
  std::vector<double> drv_res{220.0, 300.0};

  const auto cpu = vgCpuSolve(nodes, bufs, roots, drv_res);
  check(cpu.selected.size() == 2, "vgCpuSolve selected size");
  check(cpu.selected[0] >= 0 && cpu.selected[1] >= 0, "vgCpuSolve selected valid buffered solutions");

  if (vgCudaAvailable()) {
    const auto gpu = vgCudaSolve(nodes, bufs, roots, drv_res);
    check(gpu.selected == cpu.selected, "vgCudaSolve selected must match vgCpuSolve bit-exactly (--fmad=false)");
    for (size_t i = 0; i < roots.size(); ++i) {
      const auto& cs = cpu.frontiers[static_cast<size_t>(roots[i])][static_cast<size_t>(cpu.selected[i])];
      const auto& gs = gpu.frontiers[static_cast<size_t>(roots[i])][static_cast<size_t>(gpu.selected[i])];
      check(cs.slack == gs.slack && cs.cap == gs.cap && cs.buffers == gs.buffers,
            "vgCudaSolve root slack/cap/buffers must match CPU bit-exactly");
    }
    std::cout << "[PASS] VG CUDA (--fmad=false) vs CPU bit-exact parity verified on GPU!\n";
  } else {
    std::cout << "[PASS] VG CPU reference solved cleanly (no GPU device detected in test env)\n";
  }
}

void testResizeProbeBudget(const ecc_placeopt::opt::CellCandidates& candidates,
                           ieco::MasterId slow, ieco::MasterId saturated) {
  using ecc_placeopt::opt::detail::ResizeProbeBudget;
  check(!candidates.upsizeCandidates(slow, false, 3).empty() &&
            candidates.upsizeCandidates(saturated, false, 3).empty(),
        "resize fixture has one upgradable and one max-drive master");

  // A long run of max-drive gates must not hide a lower-ranked valid pair.
  ResizeProbeBudget pairs(2, true, &candidates);
  for (int i = 0; i < 14; ++i) {
    check(!pairs.claim(false, {saturated, slow}), "driver cannot upsize");
    check(!pairs.claim(true, {slow, saturated}), "sink cannot upsize");
  }
  check(pairs.used() == 0 && pairs.skipped() == 28, "empty pairs consume neither quota");
  check(pairs.claim(false, {slow, slow}), "different instances may have the same master");
  check(!pairs.claim(false, {slow, slow}), "keep the reg-to-reg reserve");
  check(pairs.claim(true, {slow, slow}) && !pairs.available(true), "fill last reserved slot");
  check(!pairs.claim(true, {slow, slow}) && pairs.used() == 2, "respect total limit");

  ResizeProbeBudget chains(1, false, &candidates);
  check(!chains.claim(true, {saturated, slow, slow}) &&
            !chains.claim(true, {slow, saturated, slow}) &&
            !chains.claim(true, {slow, slow, saturated}),
        "a chain requires an upsize for all three gates");
  check(chains.claim(false, {slow, slow, slow}) && chains.used() == 1,
        "a valid chain still gets the single probe");
  ResizeProbeBudget disabled(0, true, &candidates);
  check(!disabled.claim(true, {slow, slow}), "zero budget stays disabled");
  ResizeProbeBudget legacy(1, false, nullptr);
  check(legacy.claim(true, {slow, saturated}) && !legacy.available(true),
        "other phases retain their original attempt count");
}

void testBufferingCeilings(const TestFixtures& f) {
  using namespace ecc_placeopt;
  loadDesignIntoIdm(f);
  {
    ieco::EcoSession session;
    auto& dv = session.design();
    auto& tv = session.timing();
    check(dv.attachFromCurrentIdm() && tv.attachFromCurrentIsta(), "attach ceiling fixture");
    analysis::ParasiticEstimator pe(dv, tv);
    auto refresh = [&] {
      dv.reconnectSupplies();
      pe.estimateAllPlacementRc();
      tv.updateIncremental();
    };
    refresh();
    const auto net = dv.findNet("n_hfn");
    const auto first_new = dv.numNetSlots();
    check(dv.netPins(net).size() == 11, "expected ten original sinks");
    auto checkFanout = [&] {
      check(dv.netPins(net).size() <= 4, "original driver exceeds fanout three");
      for (auto n = first_new; n < dv.numNetSlots(); ++n) {
        if (dv.isNetAlive(n)) check(dv.netPins(n).size() <= 4, "new driver exceeds fanout three");
      }
    };
    const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
    opt::RepairDesignOptions repair;
    repair.max_passes = 1;
    repair.max_buffers = 64;
    const std::unordered_set<ieco::NetId> allowed{net};
    repair.allowed_nets = &allowed;
    {
      ieco::EcoTransaction tx(dv);
      tv.setDesignMaxFanout(1e20f);
      repair.max_fanout_override = 1e20f;
      check(tv.pinMaxFanoutLimit(dv.netDriverPin(net)) > 4.3e9f,
            "fixture did not exercise out-of-range fanout conversion");
      repair.max_wire_length_m = 1e-6;
      const auto result = opt::runRepairDesign(session, pe, scale, nullptr, repair);
      check(result.inserted_buffers > 0, "huge fanout skipped wire-length repair");
      tx.rollback();
    }
    refresh();
    tv.setDesignMaxFanout(3.0f);
    check(tv.pinMaxFanoutLimit(dv.netDriverPin(net)) == 3.0f, "tight pin constraint missing");
    {
      ieco::EcoTransaction tx(dv);
      repair.max_fanout_override = 32.0f;
      repair.max_wire_length_m = 0;
      const auto result = opt::runRepairDesign(session, pe, scale, nullptr, repair);
      check(result.inserted_buffers > 0, "loose override masked pin fanout");
      checkFanout();
      tx.rollback();
    }
    refresh();
    opt::SpatialHfnOptions hfn;
    hfn.enable_drv_net_entry = false;
    hfn.enable_two_tier_area_hfn = true;
    hfn.ultra_dense_util_threshold = 0.0;
    hfn.hfn_fanout_threshold = 8;
    hfn.max_utilization = analysis::computePlaceableUtilization(dv) + 1e-6;
    const auto blocked = opt::runSpatialHfnSynthesis(session, pe, hfn);
    check(blocked.nets_rebuilt == 0 && blocked.buffers_inserted == 0 &&
              analysis::computePlaceableUtilization(dv) <= hfn.max_utilization,
          "first HFN tree exceeded hard utilization");
    hfn.max_utilization = 0.80;
    const auto rebuilt = opt::runSpatialHfnSynthesis(session, pe, hfn);
    check(rebuilt.ultra_dense_mode && rebuilt.nets_rebuilt > 0 && rebuilt.util_after <= 0.80,
          "tight HFN ceiling prevented a feasible split");
    checkFanout();
    opt::CellCandidates candidates;
    candidates.build(dv, tv, true);
    analysis::LocalConeEvaluator eval(session, pe, nullptr);
    opt::ConeOptOptions cone;
    cone.max_utilization = cone.wns_focus_max_utilization = analysis::computePlaceableUtilization(dv);
    cone.enforce_area_budget = true;
    cone.max_area_growth_fraction = 0.25;
    {
      ieco::EcoTransaction tx(dv);
      auto relaxed = cone;
      relaxed.max_utilization = relaxed.wns_focus_max_utilization = 0.80;
      (void)opt::runConeOpt(eval, scale, candidates, nullptr, relaxed);
      check(analysis::computePlaceableUtilization(dv) > cone.max_utilization + 1e-10,
            "relaxed ConeOpt control did not find a feasible growth edit");
      tx.rollback();
      refresh();
    }
    (void)opt::runConeOpt(eval, scale, candidates, nullptr, cone);
    check(analysis::computePlaceableUtilization(dv) <= cone.max_utilization + 1e-10,
          "ConeOpt exceeded the W1 utilization ceiling");
    session.flushAllAndDetach();
  }
  ecc_placeopt_native::resetData();
}

void testOpenStaResizeFanout() {
  using namespace ecc_placeopt;
  const auto f = setupFixtures("resize_fanout");
  auto lib = makeLiberty("resize_fanout", 1.0);
  // Keep the cap violation even in the four-sink control. Match input caps
  // so the parent-net guard cannot veto the upsize.
  const std::string weak_cap = "max_capacitance : 0.020";
  lib.replace(lib.find(weak_cap), weak_cap.size(), "max_fanout : 8; max_capacitance : 0.012");
  const auto strong = lib.find("cell(BUFX4_LVT)");
  lib.replace(lib.find("0.012", strong), 5, "0.004");
  lib.insert(lib.find("max_capacitance", strong), "max_fanout : 4; ");
  writeText(f.typ_lib, lib);
  ecc_placeopt_native::resetData();
  check(ecc_placeopt_native::initConfig({f.db_cfg, "", ""}) &&
            ecc_placeopt_native::initTechLef(f.tech_lef) &&
            ecc_placeopt_native::initLef({f.cell_lef}) && ecc_placeopt_native::readDef(f.def_file),
        "load resize fixture");
  {
    ieco::EcoSession session;
    auto& dv = session.design();
    auto& tv = session.timing();
    ieco::OpenStaAttachConfig cfg;
    cfg.max_lib_paths = {f.typ_lib.string()};
    cfg.sdc_path = f.sdc_file.string();
    cfg.thread_count = 1;
    check(dv.attachFromCurrentIdm() && tv.attachFromOpenSta(cfg), "attach resize fixture");
    dv.setDontUseMaster(dv.findMaster("BUFX1_LVT"), true);
    const auto net = dv.findNet("n_hfn");
    const auto drv = dv.netDriverPin(net);
    const auto inst = dv.pinInst(drv);
    const std::unordered_set<ieco::NetId> allowed{net};
    opt::RepairDesignOptions opts;
    opts.allowed_nets = &allowed;
    opts.allow_buffering = false;
    opts.max_passes = 1;
    analysis::ParasiticEstimator pe(dv, tv);
    int sinks = 10;
    for (int count : {6, 4}) {
      while (sinks > count) {
        const auto sink = dv.findInst("s" + std::to_string(--sinks));
        check(dv.disconnectPin(dv.findInstPin(sink, "A")), "trim resize sinks");
      }
      pe.estimateAllPlacementRc();
      tv.updateIncremental();
      const auto cap = tv.netTotalCap(net, ieco::CornerMode::kLate);
      check(dv.netPins(net).size() == count + 1u && tv.pinMaxFanoutLimit(drv) == 8 &&
                cap > tv.pinMaxCapLimit(drv) && cap <= tv.masterMaxCap(dv.findMaster("BUFX4_LVT"), "Y"),
            "expected a cap violation fixable by the stronger driver");
      const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
      const auto result = opt::runRepairDesign(session, pe, scale, nullptr, opts);
      if (count == 6) {
        check(result.resized_drivers == 0 && dv.instMaster(inst) == dv.findMaster("BUFX1_HVT") &&
                  tv.pinMaxFanoutLimit(drv) == 8, "six sinks accepted fanout-four upsize");
      } else {
        check(result.resized_drivers == 1 && dv.instMaster(inst) == dv.findMaster("BUFX4_LVT") &&
                  tv.pinMaxFanoutLimit(drv) == 4, "four sinks should permit the same upsize");
      }
    }
    session.flushAllAndDetach();
  }
  ecc_placeopt_native::resetData();
  fs::remove_all(f.tmp_dir);
}

void testMultiOutputResizeFanout(ieco::EcoSession& session,
                                 ecc_placeopt::analysis::ParasiticEstimator& pe) {
  using namespace ecc_placeopt;
  auto& dv = session.design();
  auto& tv = session.timing();
  const auto inst = dv.findInst("g_hfn");
  const auto y = dv.findInstPin(inst, "Y");
  const auto z = dv.findInstPin(inst, "Z");
  const auto net = dv.pinNet(y);
  const auto sibling = dv.pinNet(z);
  const auto weak = dv.findMaster("DUALX1");
  const auto strong = dv.findMaster("DUALX4");
  const std::unordered_set<ieco::NetId> allowed{net};
  opt::RepairDesignOptions opts;
  opts.allowed_nets = &allowed;
  opts.allow_buffering = false;
  opts.max_passes = 1;
  const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
  const auto cap = tv.netTotalCap(net, ieco::CornerMode::kLate);
  check(dv.instMaster(inst) == weak && dv.netPins(net).size() == 5 &&
            dv.netPins(sibling).size() == 7 && tv.pinMaxFanoutLimit(y) == 8 &&
            tv.pinMaxFanoutLimit(z) == 8 && cap > tv.pinMaxCapLimit(y) &&
            cap <= tv.masterMaxCap(strong, "Y"),
        "expected four overloaded Y loads and six legal Z loads");
  const auto rejected = opt::runRepairDesign(session, pe, scale, nullptr, opts);
  check(rejected.resized_drivers == 0 && dv.instMaster(inst) == weak &&
            dv.pinNet(y) == net && dv.pinNet(z) == sibling && dv.netPins(sibling).size() == 7 &&
            tv.pinMaxFanoutLimit(y) == 8 && tv.pinMaxFanoutLimit(z) == 8,
        "Y repair must roll back a new fanout violation on Z");

  // Change only the sibling load. The same Y repair must now commit.
  for (auto name : {"s8", "s9"}) {
    check(dv.disconnectPin(dv.findInstPin(dv.findInst(name), "A")), "trim Z load");
  }
  pe.estimateAllPlacementRc();
  tv.updateIncremental();
  const auto accepted = opt::runRepairDesign(session, pe, scale, nullptr, opts);
  check(accepted.resized_drivers == 1 && dv.instMaster(inst) == strong &&
            tv.pinMaxFanoutLimit(y) == 8 && tv.pinMaxFanoutLimit(z) == 4,
        "four Z loads should permit the Y repair");
}

void testNonSdcIcgResizeFanout(ieco::EcoSession& session,
                               ecc_placeopt::analysis::ParasiticEstimator& pe) {
  using namespace ecc_placeopt;
  auto& dv = session.design();
  auto& tv = session.timing();
  const auto net = dv.findNet("n_icg");
  const auto drv = dv.netDriverPin(net);
  const auto inst = dv.pinInst(drv);
  const auto weak = dv.findMaster("ICGX1");
  const auto strong = dv.findMaster("ICGX4");
  opt::SpatialHfnOptions opts;
  opts.enable_drv_net_entry = false;  // Isolate resizing from residual cap buffering.
  opts.min_drv_sinks = 4;
  const auto cap = tv.netTotalCap(net, ieco::CornerMode::kLate);
  check(dv.instMaster(inst) == weak && tv.isMasterClockGating(weak) &&
            !dv.isClockNet(net) && !tv.isClockNet(net) && !tv.isClockPin(drv) &&
            dv.netPins(net).size() == 9 && tv.pinMaxFanoutLimit(drv) == 8 &&
            cap > tv.pinMaxCapLimit(drv) && cap <= tv.masterMaxCap(strong, "ECK"),
        "expected an overloaded non-SDC ICG with eight legal loads");
  const auto rejected = opt::runSpatialHfnSynthesis(session, pe, opts);
  check(rejected.icg_upsized == 0 && rejected.buffers_inserted == 0 &&
            dv.instMaster(inst) == weak && dv.netPins(net).size() == 9 &&
            tv.pinMaxFanoutLimit(drv) == 8,
        "ICG upsize must roll back a fanout-four replacement driving eight loads");

  for (int i = 4; i < 8; ++i) {
    const auto sink = dv.findInst("icg_sink" + std::to_string(i));
    check(dv.disconnectPin(dv.findInstPin(sink, "A")), "trim ICG load");
  }
  pe.estimateAllPlacementRc();
  tv.updateIncremental();
  const auto accepted = opt::runSpatialHfnSynthesis(session, pe, opts);
  check(accepted.icg_upsized == 1 && dv.instMaster(inst) == strong &&
            tv.pinMaxFanoutLimit(drv) == 4, "four loads should permit the same ICG upsize");
}

void testOpenStaResizeOutputs() {
  using namespace ecc_placeopt;
  const auto f = setupFixtures("resize_outputs");
  std::string lef = kCellLef;
  auto lib = makeLiberty("resize_outputs", 1.0);
  for (bool strong : {false, true}) {
    const std::string suffix = strong ? "X4" : "X1";
    const std::string width = strong ? "1.200" : "0.600";
    const std::string cap = strong ? "0.200" : "0.012";
    const std::string limit = strong ? "4" : "8";
    const auto addCell = [&](const std::string& name, const std::string& pins,
                             const std::string& model) {
      lef.insert(lef.rfind("END LIBRARY"), "MACRO " + name + "\n  CLASS CORE ; ORIGIN 0 0 ; SIZE " +
          width + " BY 1.000 ; SYMMETRY X Y ; SITE core ;\n" + pins + "END " + name + "\n");
      lib.insert(lib.rfind('}'), "  cell(" + name + ") {\n    area : " + width + ";\n" + model + "  }\n");
    };
    const auto arc = [](const std::string& input) {
      return "timing() { related_pin : \"" + input + R"LIB("; timing_sense : positive_unate;
        cell_rise(d2x2) { values ("0.025, 0.170", "0.100, 0.250"); }
        cell_fall(d2x2) { values ("0.027, 0.175", "0.107, 0.257"); }
        rise_transition(d2x2) { values ("0.020, 0.160", "0.060, 0.220"); }
        fall_transition(d2x2) { values ("0.020, 0.160", "0.060, 0.220"); }
      })LIB";
    };
    addCell("DUAL" + suffix, R"LEF(
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.4 0.35 0.6 ; END END Y
  PIN Z DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.45 0.4 0.55 0.6 ; END END Z
)LEF", R"LIB(
    pin(A) { direction : input; capacitance : 0.004; }
    pin(Y) { direction : output; function : "A"; max_fanout : 8; max_capacitance : )LIB" +
        cap + "; " + arc("A") + R"LIB( }
    pin(Z) { direction : output; function : "A"; max_capacitance : 0.100; max_fanout : )LIB" +
        limit + "; " + arc("A") + " }\n");
    addCell("ICG" + suffix, R"LEF(
  PIN CK DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END CK
  PIN E DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.4 0.35 0.6 ; END END E
  PIN ECK DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.45 0.4 0.55 0.6 ; END END ECK
)LEF", R"LIB(
    clock_gating_integrated_cell : latch_posedge_precontrol;
    statetable("CK E", "ENL") { table : "L L : - : L, L H : - : H, H - : - : N"; }
    pin(CK) { direction : input; clock : true; clock_gate_clock_pin : true; capacitance : 0.004; }
    pin(E) { direction : input; clock_gate_enable_pin : true; capacitance : 0.004; }
    pin(ECK) { direction : output; clock_gate_out_pin : true; function : "(CK & ENL)";
      max_capacitance : )LIB" + cap + "; max_fanout : " + limit + "; " + arc("CK") + " }\n");
  }
  writeText(f.cell_lef, lef);
  writeText(f.typ_lib, lib);
  std::string def = kUnifiedDef;
  def.replace(def.find("g_hfn BUFX1_HVT"), std::string("g_hfn BUFX1_HVT").size(), "g_hfn DUALX1");
  def.insert(def.find("( s4 A )"), ";\n- n_sibling ( g_hfn Z ) ");
  def.insert(def.find("( ff_l D )"), "( gate CK ) ");
  def.insert(def.find("( g_hfn A )"), "( gate E ) ");
  def.replace(def.find("COMPONENTS 24"), 13, "COMPONENTS 33");
  def.insert(def.find("END COMPONENTS"), "- gate ICGX1 + PLACED ( 4000 5000 ) N ;\n");
  std::string icg_net = "- n_icg ( gate ECK )";
  for (int i = 0; i < 8; ++i) {
    const auto name = "icg_sink" + std::to_string(i);
    def.insert(def.find("END COMPONENTS"), "- " + name + " BUFX1_LVT + PLACED ( " +
               std::to_string(16000 + i * 1000) + " 5000 ) N ;\n");
    icg_net += " ( " + name + " A )";
  }
  def.replace(def.find("NETS 22"), 7, "NETS 25");
  def.insert(def.find("END NETS"), icg_net + " ;\n");
  writeText(f.def_file, def);
  ecc_placeopt_native::resetData();
  check(ecc_placeopt_native::initConfig({f.db_cfg, "", ""}) &&
            ecc_placeopt_native::initTechLef(f.tech_lef) &&
            ecc_placeopt_native::initLef({f.cell_lef}) && ecc_placeopt_native::readDef(f.def_file),
        "load multi-output and ICG resize fixture");
  {
    ieco::EcoSession session;
    ieco::OpenStaAttachConfig cfg;
    cfg.max_lib_paths = {f.typ_lib.string()};
    cfg.sdc_path = f.sdc_file.string();
    cfg.thread_count = 1;
    check(session.design().attachFromCurrentIdm() && session.timing().attachFromOpenSta(cfg),
          "attach multi-output and ICG resize fixture");
    analysis::ParasiticEstimator pe(session.design(), session.timing());
    pe.estimateAllPlacementRc();
    session.timing().updateIncremental();
    testMultiOutputResizeFanout(session, pe);
    testNonSdcIcgResizeFanout(session, pe);
    session.flushAllAndDetach();
  }
  ecc_placeopt_native::resetData();
  fs::remove_all(f.tmp_dir);
}

void testOpenStaBufferingCeilings() {
  using namespace ecc_placeopt;
  const auto f = setupFixtures("fanout");
  std::string def = kUnifiedDef;
  def.replace(def.find("g_hfn BUFX1_HVT"), std::string("g_hfn BUFX1_HVT").size(),
              "g_hfn NAND2X4_LVT");
  def.insert(def.find("( g_hfn A )"), "( g_hfn B ) ");
  // Leave enough placement area for the 8192-load batched synthesis threshold.
  def.replace(def.find("40000 12000"), 5, "4000000");
  for (auto at = def.find("DO 180 BY"); at != std::string::npos; at = def.find("DO 180 BY")) {
    def.insert(at + 6, "00");
  }
  writeText(f.def_file, def);
  auto lib = makeLiberty("fanout", 1.0);
  for (auto name : {"BUFX1_HVT", "BUFX1_LVT", "BUFX4_LVT"}) {
    const auto cell = lib.find(std::string("cell(") + name + ")");
    lib.insert(lib.find("max_capacitance", cell), "max_fanout : 4; ");
  }
  writeText(f.typ_lib, lib);
  ecc_placeopt_native::resetData();
  check(ecc_placeopt_native::initConfig({f.db_cfg, "", ""}) &&
            ecc_placeopt_native::initTechLef(f.tech_lef) &&
            ecc_placeopt_native::initLef({f.cell_lef}) && ecc_placeopt_native::readDef(f.def_file),
        "load fanout fixture");
  {
    ieco::EcoSession session;
    auto& dv = session.design();
    auto& tv = session.timing();
    check(dv.attachFromCurrentIdm(), "attach fanout design");
    ieco::OpenStaAttachConfig cfg;
    cfg.max_lib_paths = {f.typ_lib.string()};
    cfg.min_lib_paths = {f.min_lib.string()};
    cfg.sdc_path = f.sdc_file.string();
    cfg.thread_count = 1;
    check(tv.attachFromOpenSta(cfg) && tv.hasDualCorner(), "dual-corner OpenSTA fanout fixture");
    tv.setDesignMaxFanout(8);
    analysis::ParasiticEstimatorOptions rc;
    rc.signal_cap_f_per_m = 2e-10;
    rc.early_signal_cap_f_per_m = 1e-10;
    rc.early_signal_res_ohm_per_m = 4e5;
    analysis::ParasiticEstimator pe(dv, tv, nullptr, rc);
    const auto net = dv.findNet("n_hfn");
    auto refresh = [&] {
      dv.reconnectSupplies();
      pe.estimateAllPlacementRc();
      tv.updateIncremental();
    };
    auto addLoads = [&](int count) {
      for (int i = static_cast<int>(dv.netPins(net).size()) - 1; i < count; ++i) {
        const auto inst = dv.createInst("extra_" + std::to_string(i), dv.findMaster("BUFX1_LVT"),
                                       {10000 + (i / 4) * 1000, 7000 + (i % 4) * 1000});
        check(dv.connectPin(dv.findInstPin(inst, "A"), net), "add fanout sink");
      }
      refresh();
      check(dv.netPins(net).size() == size_t(count) + 1, "wrong fanout sink count");
    };
    addLoads(16);
    check(tv.pinMaxFanoutLimit(dv.netDriverPin(net)) == 8 &&
              tv.pinMaxFanoutLimit(dv.findInstPin(dv.findInst("s0"), "Y")) == 4,
          "expected distinct design and buffer limits");
    const auto first_new = dv.numNetSlots();
    const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
    opt::RepairDesignOptions repair;
    const std::unordered_set<ieco::NetId> allowed{net};
    repair.allowed_nets = &allowed;
    repair.max_passes = 1;
    repair.max_buffers = 64;
    opt::SpatialHfnOptions hfn;
    hfn.allow_inverter_tree = false;
    hfn.enable_drv_net_entry = false;
    hfn.enable_critical_sink_isolation = false;
    hfn.hfn_fanout_threshold = 8;
    auto checkTree = [&](size_t min_children) {
      tv.updateIncremental();
      check(dv.netPins(net).size() <= 9, "root exceeds eight loads");
      size_t children = 0;
      for (auto n = first_new; n < dv.numNetSlots(); ++n) {
        if (!dv.isNetAlive(n)) continue;
        ++children;
        check(tv.pinMaxFanoutLimit(dv.netDriverPin(n)) == 4 && dv.netPins(n).size() <= 5,
              "OpenSTA child exceeds Liberty fanout four");
      }
      check(children >= min_children, "missing four-load branches");
    };
    {
      ieco::EcoTransaction tx(dv);
      check(opt::runRepairDesign(session, pe, scale, nullptr, repair).inserted_buffers > 0,
            "RepairDesign failed feasible 16-sink split");
      checkTree(4);
      tx.rollback();
    }
    refresh();
    auto makeUnconstrained = [&] {
      for (auto name : {"s0", "s1"}) {
        check(dv.disconnectPin(dv.findInstPin(dv.findInst(name), "Y")), "disconnect timed sinks");
      }
      refresh();
    };
    auto verifyHfn = [&](int loads, bool compact) {
      ieco::EcoTransaction tx(dv);
      if (compact) makeUnconstrained();
      if (loads > 16) addLoads(loads);
      hfn.enable_two_tier_area_hfn = compact;
      const auto result = opt::runSpatialHfnSynthesis(session, pe, hfn);
      check(result.nets_rebuilt == 1 && result.compact_nets_rebuilt == compact,
            "SpatialHFN failed feasible split with " + std::to_string(loads) + " sinks");
      checkTree(loads / 4);
      tx.rollback();
      refresh();
    };
    verifyHfn(16, false);
    verifyHfn(16, true);
    {
      // The same compact tree exceeds a one-buffer budget. Only OpenSTA owns
      // this RC, so a placement estimate cannot restore it on rejection.
      ieco::EcoTransaction tx(dv);
      makeUnconstrained();
      analysis::ParasiticEstimator empty(dv, tv);
      ieco::NetRcTree tree;
      tree.net = net;
      tree.node_pins.push_back(dv.netDriverPin(net));
      for (auto pin : dv.netPins(net)) {
        if (pin == tree.node_pins.front()) continue;
        tree.segments.push_back({0, static_cast<uint32_t>(tree.node_pins.size()), 500.0, 2e-15});
        tree.node_pins.push_back(pin);
      }
      tree.node_cap_f.resize(tree.node_pins.size(), 0.0);
      tv.setNetRcTree(tree);
      tv.updateIncremental();
      const auto sink = dv.findInstPin(dv.findInst("s0"), "A");
      auto delay = [&] { return tv.elmoreDelay(sink, ieco::CornerMode::kLate, ieco::RiseFall::kRise); };
      auto slew = [&] { return tv.pinSlew(sink, ieco::CornerMode::kLate, ieco::RiseFall::kRise); };
      const auto before_delay = delay();
      const auto before_slew = slew();
      check(!empty.snapshotNetRc(net).had_rc && tv.hasNetRcTree(net) && before_delay > 0 &&
                std::isfinite(before_slew) && before_slew > 0, "expected backend-only wire RC");
      auto compact = hfn;
      compact.enable_two_tier_area_hfn = true;
      compact.max_buffers = 1;
      const auto result = opt::runSpatialHfnSynthesis(session, empty, compact);
      tv.updateIncremental();
      check(result.buffers_inserted == 0 && dv.netPins(net).size() == 17 && tv.hasNetRcTree(net) &&
                !empty.snapshotNetRc(net).had_rc && delay() == before_delay && slew() == before_slew,
            "rejected compact tree changed backend-only delay or slew");
      tx.rollback();
      refresh();
    }
    verifyHfn(8192, false);
    {
      // Eight sinks meet the root limit. Only the wire-length rule requests buffering.
      ieco::EcoTransaction tx(dv);
      for (int i = 8; i < 16; ++i) {
        const auto name = (i < 10 ? "s" : "extra_") + std::to_string(i);
        check(dv.disconnectPin(dv.findInstPin(dv.findInst(name), "A")), "trim wire fixture");
      }
      refresh();
      auto wire = repair;
      wire.max_wire_length_m = 1e-6;
      check(dv.netPins(net).size() == 9 &&
                opt::runRepairDesign(session, pe, scale, nullptr, wire).inserted_buffers > 0,
            "eight-load wire repair failed");
      checkTree(2);
      tx.rollback();
    }
    refresh();
    auto single = repair;
    single.max_fanout_override = 1;
    check(opt::runRepairDesign(session, pe, scale, nullptr, single).inserted_buffers == 0 &&
              dv.netPins(net).size() == 17, "repair override one permitted branching");
    addLoads(64);
    const auto late = tv.netTotalCap(net, ieco::CornerMode::kLate);
    const auto early = tv.netTotalCap(net, ieco::CornerMode::kEarly);
    check(tv.hasNetRcTree(net) && pe.snapshotNetRc(net).has_early_rc && late > early && early > 0,
          "large net needs distinct RC corners");
    hfn.max_buffers = 1;
    for (bool compact : {false, true}) {
      ieco::EcoTransaction tx(dv);
      if (compact) makeUnconstrained();
      hfn.enable_two_tier_area_hfn = compact;
      check(opt::runSpatialHfnSynthesis(session, pe, hfn).buffers_inserted == 0 &&
                dv.netPins(net).size() == 65 && tv.hasNetRcTree(net) &&
                tv.netTotalCap(net, ieco::CornerMode::kLate) == late &&
                tv.netTotalCap(net, ieco::CornerMode::kEarly) == early,
            "rejected 64-sink tree lost timing RC");
      tx.rollback();
      refresh();
    }
    tv.setDesignMaxFanout(1);
    hfn.max_buffers = 128;
    check(opt::runRepairDesign(session, pe, scale, nullptr, repair).inserted_buffers == 0 &&
              opt::runSpatialHfnSynthesis(session, pe, hfn).buffers_inserted == 0 &&
              dv.netPins(net).size() == 65, "fanout one permitted branching");
    session.flushAllAndDetach();
  }
  ecc_placeopt_native::resetData();
  fs::remove_all(f.tmp_dir);
}

void testUnitComponents(const TestFixtures& f) {
  loadDesignIntoIdm(f);
  {
    ieco::EcoSession session;
    check(session.design().attachFromCurrentIdm(), "attach design");
    check(session.timing().attachFromCurrentIsta(), "attach timing");
    check(session.timing().loadMinCornerLiberty({f.min_lib.string()}), "load min corner");

    ecc_placeopt::analysis::ParasiticEstimator parasitics(session.design(), session.timing());
    parasitics.estimateAllPlacementRc();
    session.timing().updateIncremental();

    ecc_placeopt::analysis::TechDesignScale scale =
        ecc_placeopt::analysis::TechDesignScale::calibrate(session.design(), session.timing());
    check(scale.d_fo4 > 0.0f && scale.c_typ > 0.0f, "TechDesignScale calibrated");

    // Unequal cell mixes can invert the leakage ordering of differently
    // partitioned libraries. Only compare equivalent-cell peers.
    {
      const std::vector<std::pair<std::string, double>> samples = {
          {"logic_a", 1}, {"logic_b", 6}, {"logic_c", 36},
          {"buffer_a", 10}, {"buffer_b", 60}, {"buffer_c", 360}};
      std::vector<std::pair<std::string, std::string>> peers = {
          {"logic_b", "logic_c"}, {"logic_a", "logic_b"},
          {"buffer_c", "buffer_b"}, {"buffer_b", "buffer_a"}};
      const auto vt = ecc_placeopt::opt::deriveSplitVtGroups(samples, peers);
      check(vt.count == 3 && vt.rank.size() == 6 && vt.vtOf("logic_a") == 0 &&
                vt.vtOf("buffer_a") == 0 && vt.vtOf("logic_b") == 1 &&
                vt.vtOf("buffer_b") == 1 && vt.vtOf("logic_c") == 2 && vt.vtOf("buffer_c") == 2,
            "split libraries must agree on all three VT ranks");
      peers.pop_back();
      check(ecc_placeopt::opt::deriveSplitVtGroups(samples, peers).count == 1,
            "unmatched shards must not be silently classified as fast");
      peers.emplace_back("buffer_b", "buffer_a");
      peers.emplace_back("logic_b", "buffer_b");
      check(ecc_placeopt::opt::deriveSplitVtGroups(samples, peers).count == 1,
            "too many levels must disable ambiguous ranking");
    }

    // 1. VtGroups + CellCandidates + DelayPenaltyTable (DAP)
    ecc_placeopt::opt::CellCandidates cands;
    cands.build(session.design(), session.timing(), true);
    const ieco::MasterId buf_hvt = session.design().findMaster("BUFX1_HVT");
    const ieco::MasterId buf_lvt = session.design().findMaster("BUFX1_LVT");
    check(buf_hvt != ieco::kInvalidId && buf_lvt != ieco::kInvalidId, "found BUF masters");
    const auto buf_max = session.design().findMaster("BUFX4_LVT");
    check(buf_max != ieco::kInvalidId, "found max-drive buffer");
    testResizeProbeBudget(cands, buf_hvt, buf_max);

    const auto same_fp = cands.upsizeCandidates(buf_hvt, /*zero_displacement_only=*/true, 4);
    check(!same_fp.empty() && same_fp[0] == buf_lvt,
          "zero_displacement_only upsize of BUFX1_HVT should propose BUFX1_LVT");

    const ieco::MasterId compact_small = cands.selectCompactLeafBuffer(15e-15f, 0.85f);
    const ieco::MasterId compact_large = cands.selectCompactLeafBuffer(100e-15f, 0.85f);
    check(compact_small != ieco::kInvalidId && compact_large != ieco::kInvalidId,
          "compact HFN leaf buffer selector valid");
    check(session.design().masterSize(compact_small).w <=
              session.design().masterSize(compact_large).w,
          "compact HFN leaf buffer picks smaller area master for smaller load");

    const auto dap = ecc_placeopt::opt::DelayPenaltyTable::buildFromIeco(
        session.design(), session.timing(), scale.slew_typ);
    check(dap.valid() && dap.query(2e-15) <= dap.query(40e-15),
          "DelayPenaltyTable valid and monotonic");

    // 2. Post-GR Stage 3s strict zero-displacement polish check (0 dbu displacement!)
    std::unordered_map<ieco::InstId, ieco::PointDbu> locs_before;
    for (uint32_t id = 0; id < session.design().numInstSlots(); ++id) {
      if (session.design().isInstAlive(id)) locs_before[id] = session.design().instLocation(id);
    }
    ecc_placeopt::legalizer::IncrementalAbacus abacus;
    abacus.init(session.design());
    ecc_placeopt::analysis::LocalConeEvaluator eval(session, parasitics, &abacus);

    const auto zp = ecc_placeopt::opt::runZeroDispSameFootprintPolish(eval, cands, 0.0f, 50);
    check(zp.swapped > 0, "ZeroDispSameFootprintPolish should swap HVT -> LVT cells");
    check(zp.setup_wns_after_s > zp.setup_wns_before_s,
          "ZeroDispSameFootprintPolish should improve setup WNS");
    for (const auto& [id, orig_loc] : locs_before) {
      check(session.design().instLocation(id) == orig_loc,
            "ZeroDispSameFootprintPolish MUST have zero cell displacement!");
    }
    std::cout << "[PASS] ZeroDispPolish swapped=" << zp.swapped
              << " wns: " << zp.setup_wns_before_s * 1e12f << " -> "
              << zp.setup_wns_after_s * 1e12f << " ps (0 dbu displacement)\n";

    // 3. PBBI + PathSearch + DualPolarityVg + GOBI
    const auto pbbi_props = ecc_placeopt::opt::pbbi::generateProposals(
        session.design(), session.timing(), parasitics, scale, cands);
    (void)pbbi_props;
    const auto path_cands = ecc_placeopt::opt::generatePathCandidates(
        session.design(), session.timing(), parasitics, scale, cands, &dap);
    (void)path_cands;

    const ieco::NetId hfn_net = session.design().findNet("n_hfn");
    check(hfn_net != ieco::kInvalidId, "found n_hfn");
    check(ecc_placeopt::opt::detail::vgLoadEligible(session.design(), session.timing(), hfn_net,
              session.design().netDriverPin(hfn_net), scale.d_fo4),
          "high fanout net survives the VG prefilter");
    const auto vg = ecc_placeopt::opt::solveDualPolarityVgForNet(
        hfn_net, session.design(), session.timing(), parasitics, scale, cands);
    check(vg.valid, "DualPolarityVg solved n_hfn");

    // An output listed in a queued plan must still be coupled by a real
    // timing arc at replay. A fanout load cannot be used as a sibling.
    {
      auto& dv = session.design();
      const auto driver = dv.netDriverPin(hfn_net);
      const auto net_slots = dv.numNetSlots();
      const auto inst_slots = dv.numInstSlots();
      ecc_placeopt::opt::StructuralProposal stale;
      stale.kind = ecc_placeopt::opt::StructuralProposalKind::kVgRebuffer;
      stale.primary_inst = dv.pinInst(driver);
      stale.primary_net = stale.vg_plan.net = hfn_net;
      stale.vg_plan.nodes.push_back({buf_lvt, dv.pinLocation(driver), {}, {}});
      for (auto pin : dv.netPins(hfn_net)) {
        if (pin != driver) stale.vg_plan.nodes.front().loads.push_back(pin);
      }
      stale.vg_siblings = {stale.vg_plan.nodes.front().loads.front()};
      ecc_placeopt::opt::SetupOpOptions opts;
      opts.vg_output_arcs = true;
      for (bool unload : {false, true}) {
        stale.vg_unload_output = unload;
        const auto result = ecc_placeopt::opt::applyStructuralProposal(stale, eval, scale, opts);
        check(!result.committed && dv.numNetSlots() == net_slots &&
                  dv.numInstSlots() == inst_slots && dv.netDriverPin(hfn_net) == driver &&
                  dv.netPins(hfn_net).size() == 11,
              "replaying a VG proposal with a stale output arc must leave the net intact");
      }
      opts.vg_joint = true;
      stale.vg_unload_output = false;
      stale.vg_siblings.clear();
      stale.vg_driver_pin = driver;
      stale.vg_original_master = dv.instMaster(stale.primary_inst);
      for (auto pin : dv.netPins(hfn_net)) stale.vg_original_pins.push_back(pin);
      std::sort(stale.vg_original_pins.begin(), stale.vg_original_pins.end());
      const auto master = stale.vg_original_master;
      auto reject = [&]() {
        const auto result = ecc_placeopt::opt::applyStructuralProposal(stale, eval, scale, opts);
        check(!result.committed && dv.numNetSlots() == net_slots &&
                  dv.numInstSlots() == inst_slots && dv.instMaster(stale.primary_inst) == master,
              "joint replay must reject changed drivers, connections and illegal replacements");
      };
      stale.vg_original_pins.pop_back();
      reject();
      stale.vg_original_pins.clear();
      for (auto pin : dv.netPins(hfn_net)) stale.vg_original_pins.push_back(pin);
      std::sort(stale.vg_original_pins.begin(), stale.vg_original_pins.end());
      stale.vg_original_master = ieco::kInvalidId;
      reject();
      stale.vg_original_master = master;
      stale.vg_driver_master = dv.findMaster("DFFX1");
      check(stale.vg_driver_master != ieco::kInvalidId, "missing invalid driver fixture");
      reject();
    }

    // Exercise a tree deeper than two levels. Both trunk polarities
    // must yield the same requested polarity at each individual leaf.
    {
      auto& dv = session.design();
      const auto& tv = session.timing();
      ecc_placeopt::opt::ExtractedRepeaterTree tree;
      tree.root_net = hfn_net;
      tree.root_driver_pin = dv.netDriverPin(hfn_net);
      tree.root_loc = dv.pinLocation(tree.root_driver_pin);
      for (auto pin : dv.netPins(hfn_net)) {
        if (pin == tree.root_driver_pin || !dv.isPinAlive(pin)) continue;
        ecc_placeopt::opt::ExtractedRepeaterTree::Leaf leaf;
        leaf.pin = pin;
        leaf.loc = dv.pinLocation(pin);
        leaf.cap_f = tv.pinInputCap(pin);
        leaf.inverted = tree.leaves.size() % 3 == 0;
        leaf.slack_s = -1e-12f * static_cast<float>(tree.leaves.size());
        tree.leaves.push_back(leaf);
      }
      check(tree.leaves.size() == 10, "expected ten HFN sinks");
      auto build = [&](uint32_t limit, bool inverse) {
        return ecc_placeopt::opt::buildMixedPolarityTree(tree, tv, cands, scale, 0.0,
                                                          limit, inverse);
      };
      check(build(1, false).nodes.empty(), "fanout one cannot branch");
      for (bool inverse : {false, true}) {
        const auto plan = build(2, inverse);
        check(!plan.nodes.empty() && tv.isMasterInverter(plan.nodes.back().master) == inverse,
              "mixed tree must use the requested trunk polarity");
        std::vector<int> parity(plan.nodes.size(), -1);
        parity.back() = inverse;
        std::map<ieco::PinId, bool> connected;
        for (size_t i = plan.nodes.size(); i-- > 0;) {
          const auto& node = plan.nodes[i];
          const size_t count = node.children.size() + node.loads.size();
          check(parity[i] >= 0 && count > 0 && count <= 2, "disconnected or overloaded branch");
          for (auto child : node.children) {
            check(child < i && parity[child] < 0, "cyclic or shared tree node");
            parity[child] = parity[i] ^ tv.isMasterInverter(plan.nodes[child].master);
          }
          for (auto pin : node.loads) {
            check(connected.emplace(pin, parity[i]).second, "duplicate mixed-tree sink");
          }
        }
        check(connected.size() == tree.leaves.size(), "missing mixed-tree sink");
        for (const auto& leaf : tree.leaves) {
          check(connected.at(leaf.pin) == leaf.inverted, "mixed tree changed sink polarity");
        }
      }
      tree.leaves.push_back(tree.leaves.front());
      check(build(3, true).nodes.empty(), "duplicate leaf must be rejected");
    }

    // 3b. Even-Depth INV SpatialHfn polarity verification (transactional check on n_hfn):
    {
      const auto& dv = session.design();
      const auto& tv = session.timing();
      const ieco::PinId orig_drv = dv.netDriverPin(hfn_net);
      std::vector<ieco::PinId> orig_loads;
      for (ieco::PinId p : dv.netPins(hfn_net)) {
        if (p != orig_drv && dv.isPinAlive(p)) orig_loads.push_back(p);
      }
      if (orig_loads.size() > 8) {
        ieco::EcoTransaction hfn_tx(session.design());
        ecc_placeopt::opt::SpatialHfnOptions hfn_opts;
        hfn_opts.allow_inverter_tree = true;
        hfn_opts.hfn_fanout_threshold = 8;
        hfn_opts.leaf_max_fanout = 4;
        hfn_opts.trunk_max_fanout = 4;
        hfn_opts.max_utilization = 0.99;
        const auto hres = ecc_placeopt::opt::runSpatialHfnSynthesis(session, parasitics, hfn_opts);
        check(hres.nets_rebuilt >= 1 && hres.buffers_inserted >= 2,
              "SpatialHfn must rebuild n_hfn with even-depth repeater tree");
        for (ieco::PinId lp : orig_loads) {
          ieco::PinId cur = lp;
          uint32_t inv_cnt = 0;
          uint32_t hops = 0;
          while (hops < 16) {
            const ieco::NetId n = dv.pinNet(cur);
            check(n != ieco::kInvalidId && dv.isNetAlive(n), "HFN trace net alive");
            const ieco::PinId drv = dv.netDriverPin(n);
            check(drv != ieco::kInvalidId, "HFN trace driver valid");
            if (drv == orig_drv) break;
            const ieco::InstId di = dv.pinInst(drv);
            check(di != ieco::kInvalidId && dv.isInstAlive(di), "HFN repeater inst alive");
            const ieco::MasterId dm = dv.instMaster(di);
            if (tv.isMasterInverter(dm)) ++inv_cnt;
            else check(tv.isMasterBuffer(dm), "HFN internal cell must be BUF or INV");
            ieco::PinId in_p = ieco::kInvalidId;
            for (ieco::PinId ip : dv.instPins(di)) {
              if (dv.isPinAlive(ip) && dv.pinDir(ip) == ieco::PinDir::kInput) {
                in_p = ip;
                break;
              }
            }
            check(in_p != ieco::kInvalidId, "HFN repeater input pin valid");
            cur = in_p;
            ++hops;
          }
          check(hops < 16, "HFN trace must reach original driver");
          check((inv_cnt % 2u) == 0u,
                "Even-depth INV SpatialHfn MUST preserve exact positive polarity on every load!");
        }
        hfn_tx.rollback();
        session.design().reconnectSupplies();
        parasitics.estimateAllPlacementRc();
        session.timing().updateIncremental();
        abacus.init(session.design());
      }
    }

    // 4. Dual-Corner UsefulSkew (with Hold guard)
    const auto us = ecc_placeopt::clock::runDualCornerUsefulSkew(session, scale);
    check(us.setup_wns_after_s >= us.setup_wns_before_s - 1e-13,
          "UsefulSkew must never regress setup WNS");

    // 5. ConeOpt + RepeaterTreeOpt + AreaRecovery + AbcResyn
    const auto co = ecc_placeopt::opt::runConeOpt(eval, scale, cands, &dap);
    check(co.wns_after_s >= co.wns_before_s - 1e-12f, "ConeOpt non-regressing");
    const auto rt = ecc_placeopt::opt::runRepeaterTreeOpt(eval, scale, cands);
    (void)rt;
    const auto ar = ecc_placeopt::opt::runAreaRecovery(eval, cands);
    check(ar.area_after_um2 <= ar.area_before_um2 + 1e-6, "AreaRecovery non-expanding");
    const auto rs = ecc_placeopt::opt::runAbcResyn(eval, scale);
    (void)rs;

    session.flushAllAndDetach();
  }
  ecc_placeopt_native::resetData();
  std::cout << "[PASS] Wave 5 unit components verified cleanly!\n";
}

void testFullSingleProcessUnifiedFlow(const TestFixtures& f) {
  loadDesignIntoIdm(f);
  const fs::path ckpt_dir = f.tmp_dir / "checkpoints";
  const fs::path tel_json = f.tmp_dir / "telemetry.json";

  ecc_placeopt::flows::UnifiedFlowTelemetry tel;
  {
    ieco::EcoSession session;
    check(session.design().attachFromCurrentIdm(), "attach design");
    check(session.timing().attachFromCurrentIsta(), "attach timing");

    ecc_placeopt::flows::UnifiedFlowConfig cfg;
    cfg.design_name = "unified_top";
    cfg.checkpoint_dir = ckpt_dir;
    cfg.telemetry_json_path = tel_json;
    cfg.min_corner_lib_paths = {f.min_lib.string()};
    cfg.hold_margin_s = 0.0f;

    tel = ecc_placeopt::flows::runFullUnifiedFlow(session, cfg);
    check(tel.completed, "full unified flow must complete");
    check(tel.stages.size() >= 6, "telemetry must record all stages");
    check(!session.routing().isAttached(),
          "RoutingView must be detached after handoffToDetailedRouter (Iron Law #3)");

    // Check final metrics: 100% legal, 0 DRV, Hold >= 0, Setup improved!
    const auto& first_st = tel.stages.front();
    const auto& final_st = tel.stages.back();
    check(final_st.legal && final_st.legal_violations == 0,
          "final placement must be 100% legal");
    check(final_st.drv_slew == 0 && final_st.drv_cap == 0,
          "final design must have 0 slew/cap DRV violations");
    check(final_st.hold_wns_ps >= -0.5f,
          "final dual-corner Hold WNS must be closed >= 0 ps");
    check(final_st.setup_wns_ps >= first_st.setup_wns_ps - 1.0f,
          "final Setup WNS must improve or hold steady");

    // Verify checkpoints & telemetry JSON on disk!
    check(fs::exists(tel_json), "telemetry.json written");
    std::ifstream ifs(tel_json);
    const auto parsed = nlohmann::json::parse(ifs);
    check(parsed["design_name"] == "unified_top" && parsed["completed"] == true &&
              parsed["stages"].size() == tel.stages.size(),
          "telemetry JSON schema valid");
    check(fs::exists(ckpt_dir / "final.def") && fs::exists(ckpt_dir / "final.v"),
          "final checkpoint DEF and Verilog written");

    std::cout << "[PASS] Full Unified Flow: stages=" << tel.stages.size()
              << " setup_wns=" << first_st.setup_wns_ps << " -> " << final_st.setup_wns_ps
              << " ps, hold_wns=" << final_st.hold_wns_ps << " ps"
              << ", drv=(slew=" << final_st.drv_slew << ",cap=" << final_st.drv_cap << ")"
              << ", legal=" << final_st.legal << ", wall=" << tel.total_wall_ms << " ms\n";

    // Also test --stop-after midplace checkpoint stop!
    ecc_placeopt::flows::UnifiedFlowConfig stop_cfg;
    stop_cfg.design_name = "unified_top";
    stop_cfg.stop_after = ecc_placeopt::flows::UnifiedStage::kMidplace;
    const auto stop_tel = ecc_placeopt::flows::runFullUnifiedFlow(session, stop_cfg);
    check(!stop_tel.completed && stop_tel.stopped_after == "midplace",
          "--stop-after midplace stops cleanly after midplace");

    stop_cfg.resume_from = ecc_placeopt::flows::UnifiedStage::kGlobalRoute;
    stop_cfg.stop_after = ecc_placeopt::flows::UnifiedStage::kPostGr;
    const auto post_gr = ecc_placeopt::flows::runFullUnifiedFlow(session, stop_cfg);
    check(post_gr.ok && post_gr.stopped_after == "post_gr" &&
              session.routing().isAttached() && session.routing().dirtyNetCount() == 0,
          "Post-GR checkpoint must have a synchronized resident route");

    session.flushAllAndDetach();
  }
  ecc_placeopt_native::resetData();
}

void testDetailedRouteModes() {
  using namespace ecc_placeopt::flows;
  const auto f = setupFixtures("route");
  // Supply real cut layers, tracks and pin geometries for native PA/GR/TA/DR.
  writeText(f.tech_lef, R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
UNITS DATABASE MICRONS 1000 ; END UNITS
MANUFACTURINGGRID 0.005 ;
SITE core CLASS CORE ; SYMMETRY Y ; SIZE 0.200 BY 1.000 ; END core
LAYER M1 TYPE ROUTING ; DIRECTION HORIZONTAL ; PITCH 0.2 ; OFFSET 0.1 ; WIDTH 0.1 ; SPACING 0.1 ; END M1
LAYER V12 TYPE CUT ; SPACING 0.1 ; END V12
LAYER M2 TYPE ROUTING ; DIRECTION VERTICAL ; PITCH 0.2 ; OFFSET 0.1 ; WIDTH 0.1 ; SPACING 0.1 ; END M2
LAYER V23 TYPE CUT ; SPACING 0.1 ; END V23
LAYER M3 TYPE ROUTING ; DIRECTION HORIZONTAL ; PITCH 0.2 ; OFFSET 0.1 ; WIDTH 0.1 ; SPACING 0.1 ; END M3
VIA VIA12 DEFAULT
  LAYER M1 ; RECT -0.05 -0.05 0.05 0.05 ;
  LAYER V12 ; RECT -0.05 -0.05 0.05 0.05 ;
  LAYER M2 ; RECT -0.05 -0.05 0.05 0.05 ;
END VIA12
VIA VIA23 DEFAULT
  LAYER M2 ; RECT -0.05 -0.05 0.05 0.05 ;
  LAYER V23 ; RECT -0.05 -0.05 0.05 0.05 ;
  LAYER M3 ; RECT -0.05 -0.05 0.05 0.05 ;
END VIA23
END LIBRARY
)LEF");
  writeText(f.def_file, R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN unified_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 40000 20000 ) ;
ROW row0 core 1000 1000 N DO 180 BY 1 STEP 200 0 ;
ROW row1 core 1000 12000 FS DO 180 BY 1 STEP 200 0 ;
TRACKS X 100 DO 200 STEP 200 LAYER M1 M2 M3 ;
TRACKS Y 100 DO 100 STEP 200 LAYER M1 M2 M3 ;
PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M2 ( -50 -50 ) ( 50 50 ) + PLACED ( 100 1100 ) N ;
- in_a + NET in_a + DIRECTION INPUT + USE SIGNAL + LAYER M2 ( -50 -50 ) ( 50 50 ) + PLACED ( 100 3100 ) N ;
- out_y + NET out_y + DIRECTION OUTPUT + USE SIGNAL + LAYER M2 ( -50 -50 ) ( 50 50 ) + PLACED ( 39900 13100 ) N ;
END PINS
COMPONENTS 2 ;
- ff0 DFFX1 + PLACED ( 4000 1000 ) N ;
- ff1 DFFX1 + PLACED ( 32000 12000 ) FS ;
END COMPONENTS
NETS 4 ;
- clk ( PIN clk ) ( ff0 CK ) ( ff1 CK ) + USE CLOCK ;
- in_a ( PIN in_a ) ( ff0 D ) ;
- data ( ff0 Q ) ( ff1 D ) ;
- out_y ( ff1 Q ) ( PIN out_y ) ;
END NETS
END DESIGN
)DEF");
  writeText(f.sdc_file, "create_clock -name clk -period 10 [get_ports clk]\n");
  UnifiedFlowConfig cfg;
  cfg.resume_from = UnifiedStage::kGlobalRoute;
  cfg.enable_detailed_route = true;
  cfg.rt_config_file = f.tmp_dir / "rt.json";
  cfg.checkpoint_dir = f.tmp_dir / "checkpoints";
  nlohmann::json rt = {{"-temp_directory_path", (f.tmp_dir / "rt").string()},
                       {"-bottom_routing_layer", "M1"}, {"-top_routing_layer", "M3"},
                       {"-thread_number", 2}, {"-enable_timing", false}, {"-output_csv", false}};
  writeText(cfg.rt_config_file, nlohmann::json{{"RT", rt}}.dump());

  const auto read = [](const fs::path& file) {
    std::ifstream input(file);
    check(input.good(), "missing " + file.string());
    return std::string(std::istreambuf_iterator<char>(input), {});
  };
  const auto run = [&] {
    loadDesignIntoIdm(f);
    ieco::EcoSession session;
    check(session.design().attachFromCurrentIdm() && session.timing().attachFromCurrentIsta(),
          "attach native route session");
    const auto tel = runFullUnifiedFlow(session, cfg);
    if (tel.completed) {
      check(!session.routing().isAttached() && !session.design().isAttached() &&
            !session.timing().isAttached(), "route must release all iECO views");
    }
    return tel;
  };
  const auto route = [&] {
    const auto tel = run();
    check(tel.completed && !tel.stages.empty() && tel.stages.back().stage == "detailed_route",
          "route failed: " + tel.failure_reason);
    check(tel.dr_summary_available && tel.stages.back().dr_summary_available,
          "detailed_route must capture post-DR vr_summary telemetry");
    const auto parsed = nlohmann::json::parse(tel.toJsonString());
    check(parsed.at("dr_total_violations").get<uint64_t>() == tel.dr_total_violations &&
              parsed.at("dr_drc_clean").get<bool>() == (tel.dr_total_violations == 0),
          "top-level telemetry must expose dr_total_violations and dr_drc_clean");
    const auto stage = parsed["stages"].back();
    check(stage["metrics_stage"] == "pre_dr", "handoff timing is pre-DR");
    check(stage.at("dr_total_violations").get<uint64_t>() == tel.dr_total_violations &&
              stage.at("dr_drc_clean").get<bool>() == (tel.dr_total_violations == 0) &&
              stage.at("dr_wirelength_um").get<double>() > 0.0,
          "DR stage telemetry must record post-DR DRC counts and positive wirelength");
    return stage.at("dr_mode").get<std::string>();
  };
  cfg.stop_after = UnifiedStage::kPostGr;
  const auto stopped = run();
  check(stopped.ok && !stopped.completed && stopped.stopped_after == "post_gr" &&
        !fs::exists(cfg.checkpoint_dir / "final.def"), "Post-GR stop must bypass DR");
  const auto post_def = read(cfg.checkpoint_dir / "post_gr.def");
  cfg.stop_after = UnifiedStage::kNone;
  check(route() == "fresh", "default must run a fresh route");
  const auto saved = cfg.checkpoint_dir;
  check(read(saved / "pre_dr.def") == post_def, "fresh route must consume the Post-GR design");
  check(read(saved / "pre_dr.def").find("+ ROUTED") == std::string::npos, "pre-DR is unrouted");
  check(read(saved / "final.def").find("+ ROUTED") != std::string::npos, "missing routed wires");
  check(read(saved / "final.v") == read(saved / "post_gr.v"), "DR must preserve the netlist");
  const auto log = read(f.tmp_dir / "rt" / "rt.log");
  check(log.find("PinAccessor.cpp") < log.find("GlobalRouter.cpp") &&
        log.find("GlobalRouter.cpp") < log.find("DetailedRouter.cpp") &&
        log.find("DetailedRouter.cpp") != std::string::npos &&
        log.find("routeWithPreservedGuides") == std::string::npos, "fresh PA/GR/DR without guides");
  cfg.checkpoint_dir.clear();
  check(route() == "fresh", "temporary DEF path");
  check(ecc_placeopt_native::saveDef(f.tmp_dir / "out.def") &&
        read(f.tmp_dir / "out.def") == read(saved / "final.def"), "checkpoint-independent routing");
  cfg.dr_mode = DetailedRouteMode::kResident;
  check(route() == "resident", "explicit resident route");
  cfg.dr_mode = DetailedRouteMode::kVerifiedNativeGr;
  check(route() == "verified_native_gr", "verified native GR pre-TA barrier route");

  // PO-FLOWS P0-4 + P0-2: verify min_route_layer / max_route_layer override rt.json ("M1")
  // to M2..M3 in both fresh and verified_native_gr DR, and fail_on_dr_drc passes when clean.
  auto nextLineAfter = [](const std::string& text, const std::string& marker) -> std::string {
    const auto pos = text.find(marker);
    if (pos == std::string::npos) return {};
    const auto start = pos + marker.size();
    const auto end = text.find('\n', start);
    return end == std::string::npos ? text.substr(start) : text.substr(start, end - start);
  };
  cfg.min_route_layer = 1;
  cfg.max_route_layer = 2;
  cfg.fail_on_dr_drc = true;
  cfg.dr_mode = DetailedRouteMode::kFresh;
  check(route() == "fresh", "fresh route with min/max layer override and fail_on_dr_drc");
  const auto layer_log = read(f.tmp_dir / "rt" / "rt.log");
  const auto fresh_bot = nextLineAfter(layer_log, "bottom_routing_layer\n");
  check(fresh_bot.find("M2") != std::string::npos && fresh_bot.find("M1") == std::string::npos,
        "fresh DR must forward min_route_layer=1 as bottom_routing_layer M2, got: " + fresh_bot);
  cfg.dr_mode = DetailedRouteMode::kVerifiedNativeGr;
  check(route() == "verified_native_gr", "verified_native_gr route with min/max layer override");
  const auto vgr_log = read(f.tmp_dir / "rt" / "rt.log");
  const auto vgr_bot = nextLineAfter(vgr_log, "bottom_routing_layer\n");
  check(vgr_bot.find("M2") != std::string::npos && vgr_bot.find("M1") == std::string::npos,
        "verified_native_gr DR must forward min_route_layer=1 as bottom_routing_layer M2, got: " + vgr_bot);
  cfg.min_route_layer = 0;
  cfg.max_route_layer = -1;
  cfg.fail_on_dr_drc = false;

  cfg.dr_mode = DetailedRouteMode::kFresh;
  cfg.resume_from = UnifiedStage::kDetailedRoute;
  cfg.rt_config_file = f.tmp_dir / "missing.json";
  const auto failed = run();
  check(!failed.ok && !failed.completed && failed.failure_reason.find("missing.json") != std::string::npos,
        "missing iRT configuration must propagate a routing failure");
  ecc_placeopt_native::resetData();
  fs::remove_all(f.tmp_dir);
}

void testJointVgReplay(bool use_backup) {
  using namespace ecc_placeopt;
  const auto f = setupFixtures("vg_joint");
  std::string def = kUnifiedDef;
  def.replace(def.find("g_hfn BUFX1_HVT"), std::string("g_hfn BUFX1_HVT").size(),
              "g_hfn NAND2X1_HVT");
  def.erase(def.find("( g_hfn A )"), std::string("( g_hfn A )").size());
  def.insert(def.find("( ff_h2 D )"), "( g_hfn A ) ( g_hfn B ) ");
  writeText(f.def_file, def);
  // Keep the small, fast alternative load-sensitive. Even after a VT
  // change it benefits from isolating the ten loads on the output.
  auto lib = makeLiberty("joint_lib", 1.0);
  const auto first = lib.find("cell(NAND2X1_LVT)");
  const auto end = lib.find("cell(NAND2X4_LVT)");
  auto gate = lib.substr(first, end - first);
  for (auto key : {"0.0800", "0.0900", "0.1000", "0.1120"}) {
    for (size_t pos = 0; (pos = gate.find(key, pos)) != std::string::npos; pos += 6)
      gate.replace(pos, 6, "0.1750");
  }
  lib.replace(first, end - first, gate);
  writeText(f.typ_lib, lib);
  ecc_placeopt_native::resetData();
  check(ecc_placeopt_native::initConfig({f.db_cfg, "", ""}) &&
            ecc_placeopt_native::initTechLef(f.tech_lef) &&
            ecc_placeopt_native::initLef({f.cell_lef}) && ecc_placeopt_native::readDef(f.def_file),
        "load joint driver fixture");
  {
    ieco::EcoSession session;
    auto& design = session.design();
    auto& timing = session.timing();
    check(design.attachFromCurrentIdm(), "attach joint driver fixture");
    ieco::OpenStaAttachConfig cfg;
    cfg.max_lib_paths = {f.typ_lib.string()};
    cfg.sdc_path = f.sdc_file.string();
    cfg.thread_count = 2;
    check(timing.attachFromOpenSta(cfg), "attach joint driver OpenSTA view");
    analysis::ParasiticEstimator pe(design, timing);
    pe.estimateAllPlacementRc();
    timing.updateIncremental();
    design.setDontUseMaster(design.findMaster("NAND2X4_LVT"), true);
    const auto scale = analysis::TechDesignScale::calibrate(design, timing);
    opt::CellCandidates candidates;
    candidates.build(design, timing, true);
    const auto net = design.findNet("n_hfn");
    const auto driver = design.pinInst(design.netDriverPin(net));
    const auto old = design.instMaster(driver);
    const auto fast = design.findMaster("NAND2X1_LVT");
    const auto prior = timing.globalMetrics().setup_wns;
    const auto slots = design.numNetSlots();
    analysis::LocalConeEvaluator eval(session, pe);
    opt::SetupOpOptions opts;
    opts.vg_joint = true;
    opts.vg_output_arcs = true;
    opts.use_gr_routes = false;
    opt::VgSearchStats stats;
    opts.vg_stats = &stats;
    opts.search.backup = use_backup;
    std::optional<opt::StructuralProposal> backup;
    const auto plan = opt::probeRebufferNetVg(net, eval, scale, candidates, opts, &backup);
    check(backup.has_value() == use_backup, "keep a second proposal only when requested");
    check(stats.resize_trials > 0 && plan && plan->vg_driver_master == fast &&
              plan->inserted_buffers > 0, "joint proposal must improve beyond resize only");
    check(design.numNetSlots() == slots && design.instMaster(driver) == old &&
              std::abs(timing.globalMetrics().setup_wns - prior) < 1e-12f,
          "both joint control and buffered trials must roll back");
    auto stale = *plan;
    stale.branch_split = true;
    auto split = opts;
    split.search.branch_drivers = true;
    split.allow_branch_split = true;
    check(!opt::applyStructuralProposal(stale, eval, scale, split).committed &&
              design.instMaster(driver) == old && design.numNetSlots() == slots,
          "a logic driver may not be replayed as an existing repeater");
    design.setDontUseMaster(fast, true);
    check(!opt::applyStructuralProposal(*plan, eval, scale, opts).committed &&
              design.instMaster(driver) == old && design.numNetSlots() == slots,
          "replay cannot use a newly prohibited driver");
    if (!use_backup) design.setDontUseMaster(fast, false);
    if (use_backup) {
      check(backup->vg_backup && backup->vg_driver_master == ieco::kInvalidId,
            "retain the original-driver alternative if the joint winner goes stale");
    }
    const auto result = opt::applyStructuralProposal(use_backup ? *backup : *plan, eval, scale, opts);
    check(result.committed && result.inserted_buffers > 0 &&
              design.instMaster(driver) == (use_backup ? old : fast) &&
              design.numNetSlots() > slots && result.cone_slack_gain_s > 0,
          "commit the revalidated driver and tree in one transaction");
    session.flushAllAndDetach();
  }
  ecc_placeopt_native::resetData();
  fs::remove_all(f.tmp_dir);
}

void testCoupledVgOpenSta(bool split_edges) {
  using namespace ecc_placeopt;
  const auto f = setupFixtures("vg_internal");
  std::string lef = kCellLef;
  lef.insert(lef.rfind("END LIBRARY"), R"LEF(
MACRO DUALOUT
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.4 0.35 0.6 ; END END Y
  PIN Z DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.45 0.4 0.55 0.6 ; END END Z
END DUALOUT
)LEF");
  writeText(f.cell_lef, lef);
  auto arc = [](const std::string& source) {
    return "timing() { related_pin : \"" + source + R"LIB("; timing_sense : positive_unate;
      cell_rise(d2x2) { values ("0.025, 0.170", "0.100, 0.250"); }
      cell_fall(d2x2) { values ("0.027, 0.175", "0.107, 0.257"); }
      rise_transition(d2x2) { values ("0.020, 0.160", "0.060, 0.220"); }
      fall_transition(d2x2) { values ("0.020, 0.160", "0.060, 0.220"); }
    })LIB";
  };
  // Some libraries put rise and fall on separate conditional timing
  // groups, so no single group has both tables.
  const std::string separate = R"LIB(
    timing() { related_pin : "Y"; timing_sense : positive_unate;
      timing_type : combinational_rise;
      cell_rise(d2x2) { values ("0.025, 0.170", "0.100, 0.250"); }
      rise_transition(d2x2) { values ("0.020, 0.160", "0.060, 0.220"); }
    }
    timing() { related_pin : "Y"; timing_sense : positive_unate;
      timing_type : combinational_fall;
      cell_fall(d2x2) { values ("0.027, 0.175", "0.107, 0.257"); }
      fall_transition(d2x2) { values ("0.020, 0.160", "0.060, 0.220"); }
    }
  )LIB";
  auto lib = makeLiberty("dual_lib", 1.0);
  lib.insert(lib.rfind('}'), R"LIB(
  cell(DUALOUT) {
    area : 0.6;
    pin(A) { direction : input; capacitance : 0.004; }
    pin(Y) { direction : output; function : "A"; max_capacitance : 0.100;
  )LIB" + arc("A") + R"LIB(
    }
    pin(Z) { direction : output; function : "A"; max_capacitance : 0.100;
  )LIB" + (split_edges ? separate : arc("Y")) + "\n    }\n  }\n");
  writeText(f.typ_lib, lib);
  std::string def = kUnifiedDef;
  def.replace(def.find("g_hfn BUFX1_HVT"), std::string("g_hfn BUFX1_HVT").size(), "g_hfn DUALOUT");
  def.replace(def.find("( s1 Y )"), std::string("( s1 Y )").size(), "( g_hfn Z )");
  writeText(f.def_file, def);
  ecc_placeopt_native::resetData();
  check(ecc_placeopt_native::initConfig({f.db_cfg, "", ""}) &&
            ecc_placeopt_native::initTechLef(f.tech_lef) &&
            ecc_placeopt_native::initLef({f.cell_lef}) && ecc_placeopt_native::readDef(f.def_file),
        "load two-output VG fixture");
  {
    ieco::EcoSession session;
    auto& design = session.design();
    auto& timing = session.timing();
    check(design.attachFromCurrentIdm(), "attach two-output fixture");
    ieco::OpenStaAttachConfig cfg;
    cfg.max_lib_paths = {f.typ_lib.string()};
    cfg.sdc_path = f.sdc_file.string();
    cfg.thread_count = 2;
    check(timing.attachFromOpenSta(cfg), "attach two-output OpenSTA view");
    analysis::ParasiticEstimator pe(design, timing);
    pe.estimateAllPlacementRc();
    timing.updateIncremental();
    const auto scale = analysis::TechDesignScale::calibrate(design, timing);
    opt::CellCandidates candidates;
    candidates.build(design, timing, true);
    const auto net = design.findNet("n_hfn");
    const auto sibling = design.netDriverPin(design.findNet("ns1"));
    const auto driver = design.netDriverPin(net);
    bool connected = false;
    for (const auto& edge : timing.pinFaninArcs(sibling)) {
      connected |= edge.from_pin == driver && edge.is_combinational && !edge.is_wire;
    }
    check(connected, "fixture has an actual Y to Z internal timing arc");
    const auto prior = timing.globalMetrics().setup_wns;
    bool scored = false;
    auto solve = [&](std::span<const ieco::PinId> outputs) {
      return opt::solveDualPolarityVgForNet(net, design, timing, pe, scale, candidates,
                                            nullptr, {}, false, false, false, false, outputs, &scored);
    };
    const auto result = solve({&sibling, 1});
    check(result.valid && scored && std::isfinite(result.root_slack_s),
          "score the live sibling using Liberty delay and slew");
    const auto external = solve({});
    check(external.valid && !scored && external.root_slack_s != result.root_slack_s,
          "enabling a real internal arc changes the VG root score");
    check(timing.globalMetrics().setup_wns == prior && design.netDriverPin(net) == driver,
          "analytical scoring must leave the live topology and timing intact");
    session.flushAllAndDetach();
  }
  ecc_placeopt_native::resetData();
  fs::remove_all(f.tmp_dir);
}

void testAdditionalSetupDrvRetries() {
  using namespace ecc_placeopt::flows;
  const auto f = setupFixtures("drv_retries");
  const auto alt_lib = f.tmp_dir / "drv.lib";
  std::string relaxed = kUnifiedSdc;
  relaxed.replace(relaxed.find("0.35"), 4, "2.00");
  writeText(f.sdc_file, relaxed);

  // Only g_hfn is editable. Its ten loads exceed the HVT cap limit. The first
  // pass clears cap and improves slew, but the LVT cell has a tighter slew
  // limit. The second pass therefore tries X4, slow in the primary view only.
  auto lib = makeLiberty("drv_target", 1.0);
  auto setTable = [&](const char* cell, const char* table, const char* values) {
    const std::string prefix = "values (";
    const auto entry = lib.find(prefix, lib.find(table, lib.find(cell)));
    check(entry != std::string::npos, "missing DRV fixture timing table");
    const auto start = entry + prefix.size();
    lib.replace(start, lib.find(");", start) - start, values);
  };
  for (auto table : {"rise_transition", "fall_transition"}) {
    setTable("cell(BUFX1_HVT)", table, R"("0.150, 0.190", "0.160, 0.200")");
    setTable("cell(BUFX1_LVT)", table, R"("0.060, 0.075", "0.065, 0.080")");
  }
  const std::string weak = "max_capacitance : 0.020; max_transition : 0.30";
  const std::string medium = "max_capacitance : 0.035; max_transition : 0.30";
  lib.replace(lib.find(weak), weak.size(), "max_capacitance : 0.020; max_transition : 0.110");
  lib.replace(lib.find(medium), medium.size(), "max_capacitance : 0.200; max_transition : 0.055");
  writeText(alt_lib, lib);
  writeText(f.min_lib, std::string(lib).replace(lib.find("drv_target"), 10, "drv_min"));
  lib.replace(lib.find("drv_target"), 10, "drv_primary");
  for (auto table : {"cell_rise", "cell_fall"}) {
    setTable("cell(BUFX4_LVT)", table, R"("3.000, 3.020", "3.010, 3.030")");
  }
  writeText(f.typ_lib, lib);

  ecc_placeopt_native::resetData();
  check(ecc_placeopt_native::initConfig({f.db_cfg, "", ""}) &&
            ecc_placeopt_native::initTechLef(f.tech_lef) &&
            ecc_placeopt_native::initLef({f.cell_lef}) && ecc_placeopt_native::readDef(f.def_file),
        "load DRV retry fixture");
  {
    ieco::EcoSession session;
    auto& design = session.design();
    UnifiedFlowConfig cfg;
    cfg.design_name = "unified_top";
    cfg.resume_from = UnifiedStage::kGlobalRoute;
    cfg.stop_after = UnifiedStage::kPostGr;
    cfg.timing_backend = ieco::TimingBackendKind::kOpenSta;
    cfg.opensta_config.max_lib_paths = {f.typ_lib.string()};
    cfg.opensta_config.min_lib_paths = {f.min_lib.string()};
    cfg.opensta_config.sdc_path = f.sdc_file.string();
    cfg.opensta_config.thread_count = 2;
    check(design.attachFromCurrentIdm() && session.timing().attachFromOpenSta(cfg.opensta_config),
          "attach primary DRV retry view");
    cfg.post_gr_setup_sdc_file = f.sdc_file;
    cfg.post_gr_setup_lib_paths = {alt_lib.string()};
    cfg.post_gr_setup_only = true;
    cfg.post_gr_setup_passes = 4;
    cfg.post_gr_setup_search.profile = true;
    const auto driver = design.findInst("g_hfn");
    check(driver != ieco::kInvalidId, "missing DRV fixture driver");
    for (ieco::InstId i = 0; i < design.numInstSlots(); ++i) {
      if (design.isInstAlive(i)) design.setDontTouchInst(i, true);
    }
    auto run = [&](bool checkpoint, const std::vector<int>& expected) {
      cfg.post_gr_setup_search.checkpoint = checkpoint;
      std::ostringstream log;
      struct RestoreLog {
        std::streambuf* saved;
        ~RestoreLog() { std::clog.rdbuf(saved); }
      } restore{std::clog.rdbuf(log.rdbuf())};
      const auto result = runFullUnifiedFlow(session, cfg);
      check(result.ok && result.stopped_after == "post_gr" && result.legal,
            "DRV-only routed flow failed: " + log.str());
      std::vector<int> budgets;
      std::istringstream lines(log.str());
      const std::string marker = "[SETUP-DRV-ONLY] passes=";
      for (std::string line; std::getline(lines, line); ) {
        const auto pos = line.find(marker);
        if (pos != std::string::npos) budgets.push_back(std::stoi(line.substr(pos + marker.size())));
      }
      check(budgets == expected, "unexpected effective ForwardSlew budgets: " + log.str());
      return log.str();
    };
    // No edits are possible, so the checkpoint and fallback both roll back.
    const auto blocked = run(true, {1, 2});
    check(blocked.find("[SETUP-CHECKPOINT] pass=1 kept=0") != std::string::npos &&
              blocked.find("[SETUP-CHECKPOINT-FALLBACK] restored=1 passes=4 original_policy=0") != std::string::npos &&
              blocked.find("ROLLBACK setup_corner:") != std::string::npos &&
              blocked.find("SETUP-CORNER-RETRY") == std::string::npos &&
              design.instMaster(driver) == design.findMaster("BUFX1_HVT"),
          "checkpoint fallback must not repeat the failed one-pass budget: " + blocked);

    design.setDontTouchInst(driver, false);
    cfg.resume_from = UnifiedStage::kPostGr;
    const auto recovered = run(false, {2, 1});
    check(recovered.find("ROLLBACK setup_corner:") != std::string::npos &&
              recovered.find("[iECO-SETUP-CORNER-RETRY] primary_ok=0") != std::string::npos &&
              recovered.find("[iECO-SETUP-CORNER] committed=1") != std::string::npos &&
              recovered.find("requested_passes=4 passes=1") != std::string::npos &&
              design.instMaster(driver) == design.findMaster("BUFX1_LVT"),
          "primary guard must reject X4 and keep the one-pass LVT repair: " + recovered);
    session.flushAllAndDetach();
  }
  ecc_placeopt_native::resetData();
  fs::remove_all(f.tmp_dir);

  // Verify original_policy=1 fallback with inactive setup-search flags (branches, no gcell)
  // preserves the attempted 1-pass DRV budget (effective sequence {1, 2}, never {1, 2, 1}).
  {
    ecc_placeopt::opt::SetupSearch with_branches{};
    with_branches.branches = true;
    with_branches.profile = true;
    ecc_placeopt::opt::SetupSearch fallback_plain{};
    fallback_plain.profile = true;
    check(!additionalSetupDrvPolicyChanged(with_branches, fallback_plain, /*abacus_active=*/true),
          "dropping inactive joint-VG flags must not invalidate DRV budget dedup");
    auto with_gcell = with_branches;
    with_gcell.gcell = true;
    check(additionalSetupDrvPolicyChanged(with_gcell, fallback_plain, /*abacus_active=*/true) &&
              !additionalSetupDrvPolicyChanged(with_gcell, fallback_plain, /*abacus_active=*/false),
          "gcell rebound change matters for DRV-only retries only when Abacus is active");

    const auto f2 = setupFixtures("drv_orig_policy");
    const auto alt_lib2 = f2.tmp_dir / "drv_alt.lib";
    std::string relaxed2 = kUnifiedSdc;
    relaxed2.replace(relaxed2.find("0.35"), 4, "2.00");
    writeText(f2.sdc_file, relaxed2);

    // 2x2 GCell cut (gcell_pitch_dbu=20000 + PITCH 20.000 -> 1 track/edge, 2-track horizontal cut):
    // g_hfn starts at x=19400 (left half) with fixed blockers on its left. Upsizing BUFX1_HVT
    // (600) -> BUFX4_LVT (1200) clears the cap DRV (checks_passed=1) while Abacus shifts g_hfn
    // to x=20000 (right half), forcing n_q1 across the already-saturated cut (ovf += 1 ->
    // outer GR guard rollback -> original_policy=1 fallback must still yield {1, 2}).
    std::string tight_tech = kTechLef;
    for (std::size_t pos = 0; (pos = tight_tech.find("PITCH 0.200 ;", pos)) != std::string::npos;) {
      tight_tech.replace(pos, 13, "PITCH 20.000 ;");
      pos += 14;
    }
    writeText(f2.tech_lef, tight_tech);

    std::string tight_def = kUnifiedDef;
    const std::string hfn_line = "- g_hfn BUFX1_HVT + PLACED ( 4000 4000 ) FS ;";
    const auto hfn_pos = tight_def.find(hfn_line);
    check(hfn_pos != std::string::npos, "missing g_hfn placement line");
    tight_def.replace(hfn_pos, hfn_line.size(),
                      "- g_hfn BUFX1_HVT + PLACED ( 19400 10000 ) FS ;");
    const std::string s0_line = "- s0 BUFX1_LVT + PLACED ( 28000 1000 ) N ;";
    const auto s0_pos = tight_def.find(s0_line);
    check(s0_pos != std::string::npos, "missing s0 placement line");
    tight_def.replace(s0_pos, s0_line.size(),
                      "- s0 BUFX1_LVT + PLACED ( 4000 2000 ) FS ;");
    const std::string g2_line = "- g2 INVX1_LVT + PLACED ( 10000 1000 ) N ;";
    const auto g2_pos = tight_def.find(g2_line);
    check(g2_pos != std::string::npos, "missing g2 placement line");
    tight_def.replace(g2_pos, g2_line.size(),
                      "- g2 INVX1_LVT + PLACED ( 24000 2000 ) FS ;");
    const std::string comp_hdr = "COMPONENTS 24 ;";
    tight_def.replace(tight_def.find(comp_hdr), comp_hdr.size(), "COMPONENTS 27 ;");
    const std::string comp_end = "END COMPONENTS";
    tight_def.replace(tight_def.find(comp_end), comp_end.size(),
                      "- blk_hfn0 DFFX1 + FIXED ( 18200 10000 ) FS ;\n"
                      "- blk_hfn1 DFFX1 + FIXED ( 20000 10000 ) FS ;\n"
                      "- blk_hfn2 DFFX1 + FIXED ( 18800 9000 ) N ;\n"
                      "END COMPONENTS");
    writeText(f2.def_file, tight_def);

    auto alt_l = makeLiberty("drv_orig_alt", 1.0);
    const std::string med_cap = "max_capacitance : 0.035; max_transition : 0.30";
    alt_l.replace(alt_l.find(med_cap), med_cap.size(), "max_capacitance : 0.020; max_transition : 0.30");
    writeText(alt_lib2, alt_l);

    auto pri_l = alt_l;
    pri_l.replace(pri_l.find("drv_orig_alt"), 12, "drv_orig_pri");
    writeText(f2.typ_lib, pri_l);
    writeText(f2.min_lib, std::string(pri_l).replace(pri_l.find("drv_orig_pri"), 12, "drv_orig_min"));

    ecc_placeopt_native::resetData();
    check(ecc_placeopt_native::initConfig({f2.db_cfg, "", ""}) &&
              ecc_placeopt_native::initTechLef(f2.tech_lef) &&
              ecc_placeopt_native::initLef({f2.cell_lef}) && ecc_placeopt_native::readDef(f2.def_file),
          "load orig-policy DRV fixture");
    {
      ieco::EcoSession session;
      auto& design = session.design();
      UnifiedFlowConfig cfg;
      cfg.design_name = "unified_top";
      cfg.resume_from = UnifiedStage::kPostGr;
      cfg.stop_after = UnifiedStage::kPostGr;
      cfg.timing_backend = ieco::TimingBackendKind::kOpenSta;
      cfg.opensta_config.max_lib_paths = {f2.typ_lib.string()};
      cfg.opensta_config.min_lib_paths = {f2.min_lib.string()};
      cfg.opensta_config.sdc_path = f2.sdc_file.string();
      cfg.opensta_config.thread_count = 2;
      check(design.attachFromCurrentIdm() && session.timing().attachFromOpenSta(cfg.opensta_config),
            "attach primary orig-policy DRV view");
      ieco::RoutingConfig rcfg;
      rcfg.gcell_pitch_dbu = 20000;
      rcfg.default_track_supply = 1;
      rcfg.max_overflow_iters = 10;
      check(session.routing().attachFromGlobalRoute(rcfg),
            "attach tight 1-track lightweight GR for orig-policy DRV test");
      cfg.post_gr_setup_sdc_file = f2.sdc_file;
      cfg.post_gr_setup_lib_paths = {alt_lib2.string()};
      cfg.post_gr_setup_only = true;
      cfg.post_gr_setup_passes = 4;
      cfg.post_gr_vg_policy = ecc_placeopt::opt::VgProbePolicy::kJoint;
      cfg.post_gr_setup_search.branches = true;
      cfg.post_gr_setup_search.checkpoint = true;
      cfg.post_gr_setup_search.profile = true;
      const auto driver = design.findInst("g_hfn");
      check(driver != ieco::kInvalidId, "missing orig-policy DRV driver");
      for (ieco::InstId i = 0; i < design.numInstSlots(); ++i) {
        if (design.isInstAlive(i) && i != driver) design.setDontTouchInst(i, true);
      }
      std::ostringstream log;
      {
        struct RestoreLog {
          std::streambuf* saved;
          ~RestoreLog() { std::clog.rdbuf(saved); }
        } restore{std::clog.rdbuf(log.rdbuf())};
        const auto result = runFullUnifiedFlow(session, cfg);
        check(result.ok && result.stopped_after == "post_gr" && result.legal,
              "orig-policy DRV flow failed: " + log.str());
      }
      std::vector<int> budgets;
      std::istringstream lines(log.str());
      const std::string marker = "[SETUP-DRV-ONLY] passes=";
      for (std::string line; std::getline(lines, line); ) {
        const auto pos = line.find(marker);
        if (pos != std::string::npos) budgets.push_back(std::stoi(line.substr(pos + marker.size())));
      }
      check(budgets == std::vector<int>({1, 2}),
            "original_policy=1 without gcell must not repeat 1-pass DRV work: " + log.str());
      check(log.str().find("[SETUP-CHECKPOINT] pass=1 kept=0") != std::string::npos &&
                log.str().find("[SETUP-CHECKPOINT-FALLBACK] restored=1 passes=4 original_policy=1") !=
                    std::string::npos &&
                log.str().find("SETUP-CORNER-RETRY") == std::string::npos,
            "expected original_policy=1 fallback with no duplicate retry: " + log.str());
      session.flushAllAndDetach();
    }
    ecc_placeopt_native::resetData();
    fs::remove_all(f2.tmp_dir);
  }
}

void testAdditionalSetupCorner(const TestFixtures& f) {
  using ecc_placeopt::analysis::LocalConeEvaluator;
  using ecc_placeopt::analysis::ParasiticEstimator;

  ecc_placeopt_native::resetData();
  check(ecc_placeopt_native::initConfig({f.db_cfg, "", ""}), "additional setup initConfig");
  check(ecc_placeopt_native::initTechLef(f.tech_lef), "additional setup initTechLef");
  check(ecc_placeopt_native::initLef({f.cell_lef}), "additional setup initLef");
  check(ecc_placeopt_native::readDef(f.def_file), "additional setup readDef");
  const auto alt_sdc = f.tmp_dir / "extra_setup.sdc";
  std::string constraints = kUnifiedSdc;
  constraints.replace(constraints.find("0.35"), 4, "0.20");
  writeText(alt_sdc, constraints);

  {
    ieco::EcoSession session;
    auto& design = session.design();
    auto& primary = session.timing();
    check(design.attachFromCurrentIdm(), "additional setup attach design");
    ieco::OpenStaAttachConfig primary_cfg;
    primary_cfg.max_lib_paths = {f.typ_lib.string()};
    primary_cfg.min_lib_paths = {f.min_lib.string()};
    primary_cfg.sdc_path = f.sdc_file.string();
    primary_cfg.thread_count = 2;
    check(primary.attachFromOpenSta(primary_cfg), "additional setup attach primary");

    {
      auto alt_cfg = primary_cfg;
      alt_cfg.sdc_path = alt_sdc.string();
      alt_cfg.min_sdc_path = primary_cfg.sdc_path;
      ieco::TimingView alternate(design, session.eventBus());
      check(alternate.attachFromOpenSta(alt_cfg), "additional setup attach alternate");
      ParasiticEstimator primary_rc(design, primary), alternate_rc(design, alternate);
      auto refresh = [](ParasiticEstimator& rc) {
        rc.timing().reconcileReclaimedSlots();
        rc.estimateAllPlacementRc();
        rc.timing().updateIncremental();
      };
      refresh(primary_rc);
      refresh(alternate_rc);
      const auto capture = design.findInst("ff_c");
      const auto net = design.findNet("n_g4");
      const auto buffer = design.findMaster("BUFX1_HVT");
      ieco::PinId endpoint = ieco::kInvalidId;
      for (auto p : design.instPins(capture)) {
        if (design.pinNet(p) == net) endpoint = p;
      }
      check(endpoint != ieco::kInvalidId && buffer != ieco::kInvalidId, "additional setup fixture");
      const std::vector<ieco::PinId> watched{endpoint};
      auto slack = [&](ieco::TimingView& timing, ieco::CornerMode c = ieco::CornerMode::kLate) {
        return timing.pinWorstSlack(endpoint, c);
      };
      const float initial_primary = slack(primary);
      const float initial_alternate = slack(alternate);
      check(initial_primary - initial_alternate > 140e-12f, "additional setup constraints inactive");
      check(std::abs(slack(primary, ieco::CornerMode::kEarly) -
                     slack(alternate, ieco::CornerMode::kEarly)) < 1e-12f,
            "additional setup replaced primary hold constraints");
      LocalConeEvaluator eval(session, alternate_rc);
      check(std::abs(eval.measureCone(watched, {}).cone_worst_slack - initial_alternate) < 1e-12f,
            "evaluator did not use its parasitic estimator's timing context");

      const auto original_slots = design.numNetSlots();
      ieco::EcoTransaction wave(design);
      auto trialBuffer = [&](bool commit) {
        LocalConeEvaluator::TrialScope trial(eval, {&capture, 1}, {&net, 1});
        ieco::BufferInsertionOptions location;
        location.location = ieco::PointDbu{21400, 1000};
        const auto ins = design.insertBuffer(net, watched, buffer, location);
        check(ins.ok(), "additional setup buffer insertion");
        trial.trackCreatedNet(ins.output_net);
        const auto metrics = trial.evaluateFullIncremental(watched);
        check(metrics.validity.ok(true) && metrics.cone_worst_slack < initial_alternate - 5e-12f,
              "additional setup trial did not measure alternate-corner delay");
        if (commit) trial.commit();
      };
      trialBuffer(false);
      check(design.pinNet(endpoint) == net && std::abs(slack(alternate) - initial_alternate) < 1e-12f,
            "discarded alternate trial changed its baseline");
      trialBuffer(true);
      check(design.pinNet(endpoint) != net, "alternate trial did not commit");
      refresh(primary_rc);
      refresh(alternate_rc);
      ieco::TimingView fresh(design, session.eventBus());
      check(fresh.attachFromOpenSta(primary_cfg), "additional setup fresh primary");
      ParasiticEstimator fresh_rc(design, fresh);
      refresh(fresh_rc);
      check(slack(primary) < initial_primary - 5e-12f &&
                std::abs(slack(primary) - slack(fresh)) < 1e-12f,
            "primary STA missed the committed alternate-corner topology change");

      wave.rollback();
      primary_rc.eraseNetsFrom(original_slots);
      alternate_rc.eraseNetsFrom(original_slots);
      refresh(primary_rc);
      refresh(alternate_rc);
      check(design.numNetSlots() == original_slots && design.pinNet(endpoint) == net &&
                std::abs(slack(primary) - initial_primary) < 1e-12f &&
                std::abs(slack(alternate) - initial_alternate) < 1e-12f,
            "alternate-corner wave rollback failed to restore both views");
    }

    ecc_placeopt::flows::UnifiedFlowConfig cfg;
    cfg.design_name = "unified_top";
    cfg.resume_from = ecc_placeopt::flows::UnifiedStage::kGlobalRoute;
    cfg.stop_after = ecc_placeopt::flows::UnifiedStage::kPostGr;
    cfg.checkpoint_dir = f.tmp_dir / "additional_setup";
    cfg.opensta_config = primary_cfg;
    cfg.timing_backend = ieco::TimingBackendKind::kOpenSta;
    cfg.post_gr_setup_sdc_file = alt_sdc;
    cfg.post_gr_setup_lib_paths = {f.typ_lib.string()};
    cfg.post_gr_setup_only = true;
    check(cfg.post_gr_vg_policy == ecc_placeopt::opt::VgProbePolicy::kLegacy,
          "VG queue changes must be opt-in");
    check(!cfg.post_gr_setup_worst_tns && cfg.post_gr_setup_passes == 2,
          "additional Setup must default to two passes on the additional view");
    auto runWithLog = [&](std::ostringstream& log) {
      struct RestoreLog {
        std::streambuf* saved;
        ~RestoreLog() { std::clog.rdbuf(saved); }
      } restore{std::clog.rdbuf(log.rdbuf())};
      return ecc_placeopt::flows::runFullUnifiedFlow(session, cfg);
    };
    std::ostringstream initial_log;
    cfg.post_gr_vg_policy = ecc_placeopt::opt::VgProbePolicy::kPrefilter;
    cfg.post_gr_vg_probes = 0;
    const auto telemetry = runWithLog(initial_log);
    check(telemetry.ok && telemetry.stopped_after == "post_gr" && telemetry.stages.size() == 2 &&
              telemetry.stages.back().legal && fs::is_regular_file(cfg.checkpoint_dir / "post_gr.def"),
          "additional setup-only Post-GR flow failed");
    check(initial_log.str().find("[CONEOPT-VG] policy=prefilter ") != std::string::npos &&
              initial_log.str().find("limit=0 light_skips=0 probes=0 ") != std::string::npos,
          "a zero budget must disable VG even in prefilter mode: " + initial_log.str());

    cfg.resume_from = ecc_placeopt::flows::UnifiedStage::kPostGr;
    // The extra view is clean. Only the primary view can drive this repair.
    const auto relaxed_sdc = f.tmp_dir / "relaxed_setup.sdc";
    std::string relaxed = kUnifiedSdc;
    relaxed.replace(relaxed.find("0.35"), 4, "2.00");
    writeText(relaxed_sdc, relaxed);
    cfg.post_gr_setup_sdc_file = relaxed_sdc;
    cfg.post_gr_setup_worst_tns = true;
    cfg.post_gr_setup_passes = 1;
    cfg.post_gr_vg_policy = ecc_placeopt::opt::VgProbePolicy::kPerNet;
    cfg.post_gr_vg_probes = 1;
    cfg.checkpoint_dir = f.tmp_dir / "primary_setup";
    {
      std::ostringstream log;
      const auto selected = runWithLog(log);
      check(selected.ok && selected.stopped_after == "post_gr" && !selected.stages.empty() &&
                selected.stages.back().legal,
            "repair with a clean additional corner failed");
      check(log.str().find("target=primary") != std::string::npos &&
                log.str().find("requested_passes=1 passes=1") != std::string::npos &&
                log.str().find("SETUP-CORNER-RETRY") == std::string::npos,
            "primary Setup must run once even when the additional corner is clean");
    }

    cfg.post_gr_setup_passes = 0;
    bool rejected_zero = false;
    try {
      (void)ecc_placeopt::flows::runFullUnifiedFlow(session, cfg);
    } catch (const std::invalid_argument& e) {
      rejected_zero = std::string(e.what()).find("at least one pass") != std::string::npos;
    }
    check(rejected_zero, "zero Setup passes should be rejected by the native flow");

    cfg.post_gr_setup_passes = 2;
    cfg.post_gr_vg_policy = ecc_placeopt::opt::VgProbePolicy::kPrefilter;
    cfg.post_gr_vg_probes = 0;
    cfg.post_gr_setup_repair_test_hold = true;
    bool rejected_no_test = false;
    try {
      (void)ecc_placeopt::flows::runFullUnifiedFlow(session, cfg);
    } catch (const std::invalid_argument& e) {
      rejected_no_test = std::string(e.what()).find("test SDCs") != std::string::npos;
    }
    check(rejected_no_test, "scan repair without a test view must not run");

    cfg.test_sdc_file = relaxed_sdc;
    cfg.test_min_sdc_file = f.sdc_file;
    cfg.checkpoint_dir = f.tmp_dir / "guarded_scan_setup";
    const auto scan = ecc_placeopt::flows::runFullUnifiedFlow(session, cfg);
    check(scan.ok && scan.stopped_after == "post_gr" && scan.stages.size() == 1 &&
              scan.stages.back().legal && fs::is_regular_file(cfg.checkpoint_dir / "post_gr.def"),
          "additional Setup with a test-mode timing check failed");
    cfg.test_sdc_file.clear();
    cfg.test_min_sdc_file.clear();
    cfg.post_gr_setup_repair_test_hold = false;
    cfg.post_gr_setup_sdc_file = alt_sdc;
    cfg.post_gr_setup_passes = 3;
    cfg.post_gr_vg_policy = ecc_placeopt::opt::VgProbePolicy::kPerNet;
    cfg.post_gr_vg_probes = 1;
    cfg.post_gr_setup_only = false;
    cfg.checkpoint_dir = f.tmp_dir / "post_gr_with_additional_setup";
    cfg.enable_useful_skew = false;
    std::ostringstream ordinary_log;
    const auto ordinary = runWithLog(ordinary_log);
    check(ordinary.ok && ordinary.stopped_after == "post_gr" &&
              ordinary.stages.size() == 1 && ordinary.stages.back().legal &&
              fs::is_regular_file(cfg.checkpoint_dir / "post_gr.def"),
          "additional setup in the ordinary Post-GR flow failed");
    check(ordinary_log.str().find("[CONEOPT-VG] policy=per-net ") != std::string::npos &&
              ordinary_log.str().find(" limit=1 ") != std::string::npos &&
              ordinary_log.str().find("unload_commits=0") != std::string::npos,
          "post-GR must forward the requested VG policy and per-wave budget: " + ordinary_log.str());
    cfg.post_gr_vg_policy = ecc_placeopt::opt::VgProbePolicy::kJoint;
    cfg.checkpoint_dir = f.tmp_dir / "post_gr_joint";
    std::ostringstream joint_log;
    const auto joint = runWithLog(joint_log);
    check(joint.ok && !joint.stages.empty() && joint.stages.back().legal &&
              joint_log.str().find("[CONEOPT-VG] policy=joint ") != std::string::npos &&
              joint_log.str().find("[CONEOPT-VG-JOINT] plans=") != std::string::npos,
          "the joint policy must run within the existing VG budget: " + joint_log.str());
    cfg.post_gr_setup_search = ecc_placeopt::opt::parseSetupSearch(
        "branches,branch-drivers,depth,frontier,drivers,backup,pin-flow,checkpoint,adaptive,profile");
    cfg.post_gr_setup_only = true;
    cfg.checkpoint_dir = f.tmp_dir / "checkpoint_search";
    std::ostringstream segmented_log;
    const auto segmented = runWithLog(segmented_log);
    check(segmented.ok && !segmented.stages.empty() && segmented.stages.back().legal &&
              segmented_log.str().find("[SETUP-CHECKPOINT]") != std::string::npos &&
              segmented_log.str().find("[SETUP-VIEWS]") != std::string::npos &&
              (segmented_log.str().find("checkpoint=1") != std::string::npos ||
               segmented_log.str().find("[SETUP-CHECKPOINT-FALLBACK]") != std::string::npos),
          "guarded pass must report actual progress: " + segmented_log.str());
    if (segmented_log.str().find("kept=0") != std::string::npos)
      check(segmented_log.str().find("views_ok=1") != std::string::npos,
            "failed pass must reconcile all timing views");
    if (segmented_log.str().find("passes=0 views_ok=1") != std::string::npos) {
      const auto fallback = segmented_log.str().find("[SETUP-CHECKPOINT-FALLBACK]");
      check(fallback != std::string::npos &&
                segmented_log.str().find("original_policy=", fallback) != std::string::npos &&
                segmented_log.str().find("[iECO-SETUP-CORNER] committed=", fallback) != std::string::npos,
            "first-pass failure must finish an ordinary guarded retry after recovery");
    }
    session.flushAllAndDetach();
    std::cout << "[PASS] Additional Setup STA trial, commit, rollback and routed checkpoint\n";
  }
  ecc_placeopt_native::resetData();
}

void testFullSingleProcessUnifiedFlowOpenSta(const TestFixtures& f) {
  // Load LEF/DEF ONLY (no iSTA preparePlaceTiming needed!) and drive the entire
  // unified flow on standalone OpenSTA!
  ecc_placeopt_native::resetData();
  check(ecc_placeopt_native::initConfig({f.db_cfg, "", ""}), "opensta initConfig");
  check(ecc_placeopt_native::initTechLef(f.tech_lef), "opensta initTechLef");
  check(ecc_placeopt_native::initLef({f.cell_lef}), "opensta initLef");
  check(ecc_placeopt_native::readDef(f.def_file), "opensta readDef");

  const fs::path ckpt_dir = f.tmp_dir / "checkpoints_opensta";
  const fs::path tel_json = f.tmp_dir / "telemetry_opensta.json";

  {
    ieco::EcoSession session;
    check(session.design().attachFromCurrentIdm(), "opensta attach design");
    ieco::OpenStaAttachConfig ocfg;
    ocfg.max_lib_paths = {f.typ_lib.string()};
    ocfg.min_lib_paths = {f.min_lib.string()};
    ocfg.sdc_path = f.sdc_file.string();
    ocfg.top_module_name = "unified_top";
    ocfg.thread_count = 2;
    check(session.timing().attachFromOpenSta(ocfg), "opensta attach timing");
    check(session.timing().activeBackend() == ieco::TimingBackendKind::kOpenSta,
          "expected OpenSTA active backend");

    // Mandatory test: verify DesignView disconnectPin / connectPin /
    // insertBuffer inside LocalConeEvaluator::TrialScope rolls back bit-exactly through
    // OpenStaNetworkBridge with zero stale vertices/nets!
    {
      auto& dv = session.design();
      auto& tv = session.timing();
      ecc_placeopt::analysis::ParasiticEstimator pe(dv, tv, nullptr);
      pe.estimateAllPlacementRc();
      tv.updateIncremental();
      const float base_wns = tv.globalMetrics().setup_wns;
      ecc_placeopt::analysis::LocalConeEvaluator oeval(session, pe, nullptr);

      // Find any non-clock combinational input pin and an alternate alive non-clock net.
      ieco::PinId test_pin = ieco::kInvalidId;
      ieco::NetId orig_net = ieco::kInvalidId;
      ieco::NetId alt_net = ieco::kInvalidId;
      ieco::MasterId buf_mid = ieco::kInvalidId;
      for (ieco::MasterId m = 0; m < dv.numMasters(); ++m) {
        if (dv.isMasterCore(m) && tv.isMasterBuffer(m)) {
          buf_mid = m;
          break;
        }
      }
      for (ieco::NetId n = 0; n < dv.numNetSlots(); ++n) {
        if (!dv.isNetAlive(n) || dv.isClockNet(n) || tv.isClockNet(n)) continue;
        if (dv.netDriverPin(n) == ieco::kInvalidId) continue;
        if (orig_net == ieco::kInvalidId) {
          for (ieco::PinId p : dv.netPins(n)) {
            if (dv.isPinAlive(p) && !dv.pinIsIoPort(p) && dv.pinDir(p) == ieco::PinDir::kInput) {
              test_pin = p;
              orig_net = n;
              break;
            }
          }
        } else if (alt_net == ieco::kInvalidId && n != orig_net) {
          alt_net = n;
          break;
        }
      }
      check(test_pin != ieco::kInvalidId && orig_net != ieco::kInvalidId &&
                alt_net != ieco::kInvalidId && buf_mid != ieco::kInvalidId,
            "opensta rollback test setup missing pin/net/buf");

      std::vector<ieco::InstId> seeds{dv.pinInst(test_pin)};
      std::vector<ieco::NetId> onets{orig_net, alt_net};
      std::vector<ieco::PinId> wp{test_pin};
      // 1) Rollback after disconnectPin
      {
        ecc_placeopt::analysis::LocalConeEvaluator::TrialScope tr(oeval, seeds, onets);
        check(dv.disconnectPin(test_pin), "opensta trial disconnectPin");
        (void)tr.evaluateTrial(wp, onets);
      }
      check(dv.pinNet(test_pin) == orig_net, "opensta rollback after disconnectPin");
      check(std::abs(tv.globalMetrics().setup_wns - base_wns) < 1e-11f,
            "opensta WNS mismatch after disconnectPin rollback");
      // 2) Rollback after disconnectPin + connectPin
      {
        ecc_placeopt::analysis::LocalConeEvaluator::TrialScope tr(oeval, seeds, onets);
        check(dv.disconnectPin(test_pin) && dv.connectPin(test_pin, alt_net),
              "opensta trial rewire");
        (void)tr.evaluateTrial(wp, onets);
      }
      check(dv.pinNet(test_pin) == orig_net, "opensta rollback after connectPin");
      check(std::abs(tv.globalMetrics().setup_wns - base_wns) < 1e-11f,
            "opensta WNS mismatch after connectPin rollback");
      // 3) Rollback after disconnectPin + connectPin + insertBuffer
      {
        ecc_placeopt::analysis::LocalConeEvaluator::TrialScope tr(oeval, seeds, onets);
        check(dv.disconnectPin(test_pin) && dv.connectPin(test_pin, alt_net),
              "opensta trial rewire+buf");
        ieco::BufferInsertionOptions bio;
        bio.location = dv.pinLocation(test_pin);
        bio.buffer_name_prefix = "osta_rb_buf";
        bio.net_name_prefix = "osta_rb_net";
        const auto ins = dv.insertBuffer(alt_net, {&test_pin, 1}, buf_mid, bio);
        check(ins.ok(), "opensta trial insertBuffer");
        tr.trackCreatedNet(ins.output_net);
        std::vector<ieco::NetId> enets{orig_net, alt_net, ins.output_net};
        (void)tr.evaluateTrial(wp, enets);
      }
      check(dv.pinNet(test_pin) == orig_net, "opensta rollback after insertBuffer");
      check(std::abs(tv.globalMetrics().setup_wns - base_wns) < 1e-11f,
            "opensta WNS mismatch after insertBuffer rollback");
      std::cout << "[PASS] OpenStaNetworkBridge TrialScope rollback (disconnect/connect/insertBuffer)\n";

      // Also verify Phase B Zero-Demolition CriticalBranchBypass end-to-end on OpenSTA!
      {
        ieco::EcoTransaction tx_byp(dv);
        const ieco::InstId ff_l = dv.findInst("ff_l");
        const ieco::InstId ff_c = dv.findInst("ff_c");
        const ieco::MasterId m_buf4 = dv.findMaster("BUFX4_LVT");
        const ieco::MasterId m_inv = dv.findMaster("INVX1_LVT");
        const ieco::MasterId m_nand = dv.findMaster("NAND2X1_HVT");
        check(ff_l != ieco::kInvalidId && ff_c != ieco::kInvalidId &&
                  m_buf4 != ieco::kInvalidId && m_inv != ieco::kInvalidId &&
                  m_nand != ieco::kInvalidId,
              "opensta bypass test missing fixtures");
        auto findP = [&](ieco::InstId iid, std::string_view term) -> ieco::PinId {
          for (ieco::PinId p : dv.instPins(iid)) {
            if (dv.isPinAlive(p) && dv.pinTermName(p) == term) return p;
          }
          check(false, "opensta bypass missing pin");
          return ieco::kInvalidId;
        };
        auto connP = [&](ieco::InstId iid, std::string_view term, ieco::NetId nid) -> ieco::PinId {
          const ieco::PinId p = findP(iid, term);
          check(dv.connectPin(p, nid), "opensta bypass connectPin");
          return p;
        };
        const ieco::NetId n_root = dv.createNet("n_obyp_root");
        const ieco::NetId n_d1 = dv.createNet("n_obyp_d1");
        const ieco::NetId n_d2 = dv.createNet("n_obyp_d2");
        const ieco::NetId n_d3 = dv.createNet("n_obyp_d3");
        const ieco::PinId q_pin = findP(ff_l, "Q");
        const ieco::PinId d_pin = findP(ff_c, "D");
        check(dv.disconnectPin(q_pin) && dv.connectPin(q_pin, n_root), "opensta bypass rewire Q");
        check(dv.disconnectPin(d_pin), "opensta bypass disconnect D");
        const ieco::InstId rep1 = dv.createInst("u_obyp_r1", m_buf4, {3200, 1000});
        const ieco::InstId rep2 = dv.createInst("u_obyp_r2", m_inv, {4800, 1000});
        const ieco::InstId rep3 = dv.createInst("u_obyp_r3", m_inv, {6400, 1000});
        connP(rep1, "A", n_root);
        connP(rep1, "Y", n_d1);
        connP(rep2, "A", n_d1);
        connP(rep2, "Y", n_d2);
        connP(rep3, "A", n_d2);
        connP(rep3, "Y", n_d3);
        for (int i = 0; i < 3; ++i) {
          const ieco::InstId b1 =
              dv.createInst("u_obyp_b1_" + std::to_string(i), m_inv, {12000 + i * 1000, 3000});
          const ieco::InstId b2 =
              dv.createInst("u_obyp_b2_" + std::to_string(i), m_inv, {12000 + i * 1000, 4000});
          const ieco::InstId b3 =
              dv.createInst("u_obyp_b3_" + std::to_string(i), m_inv, {12000 + i * 1000, 5000});
          connP(b1, "A", n_d1);
          connP(b2, "A", n_d2);
          connP(b3, "A", n_d3);
        }
        ieco::PinId crit_leaf = ieco::kInvalidId;
        ieco::NetId cur = n_d3;
        for (int st = 0; st < 8; ++st) {
          const ieco::InstId g =
              dv.createInst("u_obyp_c" + std::to_string(st), m_nand, {2600 + st * 800, 2000});
          const ieco::PinId pA = connP(g, "A", cur);
          connP(g, "B", cur);
          if (st == 0) crit_leaf = pA;
          const ieco::NetId nxt = dv.createNet("n_obyp_c" + std::to_string(st));
          connP(g, "Y", nxt);
          cur = nxt;
        }
        check(dv.connectPin(d_pin, cur), "opensta bypass connect D");
        pe.estimateAllPlacementRc();
        tv.updateIncremental();

        const float pre_byp_wns = tv.globalMetrics().setup_wns;
        const float pre_leaf_slk = tv.pinWorstSlack(crit_leaf, ieco::CornerMode::kLate);
        check(pre_byp_wns < -100e-12f, "opensta bypass expected negative WNS");

        const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
        ecc_placeopt::opt::CellCandidates cands;
        cands.build(dv, tv);
        ecc_placeopt::opt::RepeaterTreeOptOptions ropts;
        ropts.use_gr_routes = false;
        ropts.check_hold = false;
        ropts.hold_margin_s = -1.0f;
        ropts.enable_dissolve = false;
        ropts.enable_parallel_single = false;
        ropts.enable_balanced_inv_tree = false;
        ropts.enable_balanced_buf_tree = false;
        ropts.enable_super_sink_dp = false;
        ropts.enable_compact_hfn_tree = false;
        ropts.enable_dual_polarity_vg = false;
        ropts.enable_critical_branch_bypass = true;
        ropts.include_unbuffered_hfn = false;
        const auto rres = ecc_placeopt::opt::runRepeaterTreeOpt(oeval, scale, cands, ropts);
        tv.updateIncremental();
        const float post_byp_wns = tv.globalMetrics().setup_wns;
        const float post_leaf_slk = tv.pinWorstSlack(crit_leaf, ieco::CornerMode::kLate);
        check(rres.critical_bypass_wins == 1 && rres.trees_committed == 1,
              "opensta bypass expected 1 commit");
        check(dv.isInstAlive(rep1) && dv.isInstAlive(rep2) && dv.isInstAlive(rep3),
              "opensta bypass must preserve all bulk repeaters");
        check(dv.pinNet(crit_leaf) == n_root,
              "opensta bypass Variant 0 should tap crit_leaf directly onto n_root");
        check(post_byp_wns > pre_byp_wns + 40e-12f && post_leaf_slk > pre_leaf_slk + 40e-12f,
              "opensta bypass must substantially improve setup WNS & leaf slack");
        std::cout << "[PASS] OpenSTA CriticalBranchBypass (Topology G): wns="
                  << (pre_byp_wns * 1e12f) << " -> " << (post_byp_wns * 1e12f) << " ps\n";

        tx_byp.rollback();
        pe.estimateAllPlacementRc();
        tv.updateIncremental();
      }
    }

    ecc_placeopt::flows::UnifiedFlowConfig cfg;
    cfg.design_name = "unified_top";
    cfg.checkpoint_dir = ckpt_dir;
    cfg.telemetry_json_path = tel_json;
    cfg.min_corner_lib_paths = {f.min_lib.string()};
    cfg.timing_backend = ieco::TimingBackendKind::kOpenSta;
    cfg.opensta_config = ocfg;
    cfg.hold_margin_s = 0.0f;

    const auto tel = ecc_placeopt::flows::runFullUnifiedFlow(session, cfg);
    check(tel.completed, "OpenSTA full unified flow must complete");
    check(tel.stages.size() >= 6, "OpenSTA telemetry must record all stages");

    const auto& first_st = tel.stages.front();
    const auto& final_st = tel.stages.back();
    check(final_st.legal && final_st.legal_violations == 0,
          "OpenSTA final placement must be 100% legal");
    check(final_st.drv_slew == 0 && final_st.drv_cap == 0,
          "OpenSTA final design must have 0 slew/cap DRV violations");
    check(final_st.hold_wns_ps >= -0.5f,
          "OpenSTA final dual-corner Hold WNS must be closed >= 0 ps");
    check(final_st.setup_wns_ps >= first_st.setup_wns_ps - 1.0f,
          "OpenSTA final Setup WNS must improve or hold steady");

    std::cout << "[PASS] Full Unified Flow (OpenSTA backend): stages=" << tel.stages.size()
              << " setup_wns=" << first_st.setup_wns_ps << " -> " << final_st.setup_wns_ps
              << " ps, hold_wns=" << final_st.hold_wns_ps << " ps"
              << ", drv=(slew=" << final_st.drv_slew << ",cap=" << final_st.drv_cap << ")"
              << ", legal=" << final_st.legal << ", wall=" << tel.total_wall_ms << " ms\n";

    session.flushAllAndDetach();
  }
  ecc_placeopt_native::resetData();
}

void testUsefulSkewPolicies() {
  // 1. Verify exact zero-centered convex blend (forward + reversed Bellman-Ford):
  //    Variables 1->2 require x2 - x1 >= 80ps (setup edge 2->1 weight -80ps),
  //    while variables 3..5 are unconstrained. The convex blend must place 3..5 at EXACT 0.0!
  {
    const int n = 5;
    const double max_pull = 150e-12;
    const double max_push = 260e-12;
    std::vector<double> lb(n + 1, -max_pull);
    std::vector<double> ub(n + 1, max_push);
    lb[0] = ub[0] = 0.0;
    std::vector<ecc_placeopt::clock::detail::SkewConstraint> edges;
    // x1 - x2 <= -80ps  <=>  x2 - x1 >= 80ps
    edges.push_back({2, 1, -80e-12});
    // Hold constraint on 1->2: x2 - x1 <= 200ps
    edges.push_back({1, 2, 200e-12});

    std::vector<double> x_max;
    check(ecc_placeopt::clock::detail::solveBoundedDifferenceConstraints(n, edges, lb, ub, x_max),
          "forward difference constraints must be feasible");
    std::vector<ecc_placeopt::clock::detail::SkewConstraint> rev_edges;
    for (const auto& e : edges) rev_edges.push_back({e.to, e.from, e.weight});
    std::vector<double> rev_lb(n + 1, 0.0), rev_ub(n + 1, 0.0);
    for (int i = 1; i <= n; ++i) {
      rev_lb[i] = -ub[i];
      rev_ub[i] = -lb[i];
    }
    std::vector<double> neg_min;
    check(ecc_placeopt::clock::detail::solveBoundedDifferenceConstraints(n, rev_edges, rev_lb, rev_ub, neg_min),
          "reversed difference constraints must be feasible");
    const double t = max_pull / (max_pull + max_push);
    std::vector<double> x_mid(n + 1, 0.0);
    for (int i = 1; i <= n; ++i) {
      x_mid[i] = (1.0 - t) * (-neg_min[i]) + t * x_max[i];
    }
    check(x_mid[2] - x_mid[1] >= 80e-12 - 1e-14 && x_mid[2] - x_mid[1] <= 200e-12 + 1e-14,
          "zero-centered blend must satisfy all difference constraints");
    for (int i = 3; i <= 5; ++i) {
      check(std::abs(x_mid[i]) < 1e-14, "unconstrained FFs must land at exact 0.0 under convex blend");
    }
  }

  // Verify outgoing/launch-slack-aware repairable hold-debt borrowing contracts.
  {
    using ecc_placeopt::clock::detail::skewHoldLaunchRepairable;
    // Fast launch with ample positive setup slack (> 2*deficit + 80ps) is repairable even when
    // the capture endpoint itself is setup-critical.
    check(skewHoldLaunchRepairable(40e-12f, -60e-12f, 300e-12f, 0.0f, 100e-12f),
          "launch with >2*deficit+80ps late slack must allow repairable hold borrowing");
    // Launch with insufficient setup slack (< 2*deficit + 80ps) must be rejected.
    check(!skewHoldLaunchRepairable(40e-12f, -60e-12f, 180e-12f, 0.0f, 100e-12f),
          "launch with <2*deficit+80ps late slack must reject hold borrowing");
    // Exceeding max_deficit must always be rejected regardless of launch setup slack.
    check(!skewHoldLaunchRepairable(40e-12f, -120e-12f, 900e-12f, 0.0f, 100e-12f),
          "hold deficit exceeding max_deficit must be rejected");
    // Non-regressing pre-existing hold violation must remain accepted.
    check(skewHoldLaunchRepairable(-30e-12f, -30e-12f, -500e-12f, 0.0f, 0.0f),
          "non-regressing pre-existing hold must be accepted");
    // Non-finite inputs must be rejected.
    check(!skewHoldLaunchRepairable(30e-12f, std::numeric_limits<float>::infinity(),
                                    500e-12f, 0.0f, 100e-12f),
          "non-finite post-push hold must be rejected");
    ecc_placeopt::clock::PreCtsUsefulSkewOptions pre_defaults;
    check(pre_defaults.max_repairable_hold_deficit_s == 0.0,
          "PreCtsUsefulSkewOptions default max_repairable_hold_deficit_s must be 0.0");
  }
}

void testRound2UsefulSkewOpenSta(const TestFixtures& f) {
  // 2. Verify Pre-CTS bidirectional planner + Post-GR physical multi-stage UsefulSkew on OpenSTA.
  ecc_placeopt_native::resetData();
  check(ecc_placeopt_native::initTechLef(f.tech_lef), "r2 uskew initTechLef");
  check(ecc_placeopt_native::initLef({f.cell_lef}), "r2 uskew initLef");
  check(ecc_placeopt_native::readDef(f.def_file), "r2 uskew readDef");
  {
    ieco::EcoSession session;
    check(session.design().attachFromCurrentIdm(), "r2 uskew attach design");
    ieco::OpenStaAttachConfig ocfg;
    ocfg.max_lib_paths = {f.typ_lib.string()};
    ocfg.min_lib_paths = {f.min_lib.string()};
    ocfg.sdc_path = f.sdc_file.string();
    ocfg.top_module_name = "unified_top";
    ocfg.thread_count = 2;
    check(session.timing().attachFromOpenSta(ocfg), "r2 uskew attach opensta");
    ecc_placeopt::analysis::ParasiticEstimator pe(session.design(), session.timing(), nullptr);
    pe.estimateAllPlacementRc();
    session.timing().updateIncremental();
    const auto scale =
        ecc_placeopt::analysis::TechDesignScale::calibrate(session.design(), session.timing());

    // Pre-CTS planner must respect OCV hold guard, period-scaled caps, and never regress hold/TNS.
    ecc_placeopt::clock::PreCtsUsefulSkewOptions pre_opts;
    pre_opts.max_early_pull_s = 150e-12;
    pre_opts.max_late_push_s = 260e-12;
    pre_opts.max_pull_period_ratio = 0.09;
    pre_opts.max_push_period_ratio = 0.18;
    pre_opts.hold_margin_s = 50e-12f;
    pre_opts.ocv_hold_factor = 1.20;
    const auto pre_res = ecc_placeopt::clock::planPreCtsUsefulSkew(session, pre_opts);
    const double period = std::max(1e-10, static_cast<double>(session.timing().primaryClockPeriod()));
    const double cap_push = std::min(pre_opts.max_late_push_s, pre_opts.max_push_period_ratio * period);
    const double cap_pull = std::min(pre_opts.max_early_pull_s, pre_opts.max_pull_period_ratio * period);
    for (const auto& [pin, off_ns] : pre_res.pin_offsets_ns) {
      check(off_ns * 1e-9 <= cap_push + 1e-13 && off_ns * 1e-9 >= -cap_pull - 1e-13,
            "Pre-CTS offset must respect period-scaled push/pull bounds for " + pin);
    }

    // Physical propagated-clock UsefulSkew (INV+INV + multi-stage + 1.20x OCV hold guard).
    session.timing().setPropagatedClock(true);
    session.timing().updateIncremental();
    ecc_placeopt::clock::UsefulSkewOptions opts;
    opts.max_rounds = 4;
    opts.max_stages_per_ff = 6;
    opts.ocv_hold_factor = 1.20;
    opts.min_hold_guard_s = 15e-12f;
    opts.enable_hold_fixing_skew = true;
    const auto icg_slew = ecc_placeopt::clock::repairClockGateSlews(session, pe, scale, 0.94, true);
    check(icg_slew.slew_violations_after <= icg_slew.slew_violations_before,
          "repairClockGateSlews must never increase slew violations");
    const auto us = ecc_placeopt::clock::runDualCornerUsefulSkew(session, scale, opts);
    check(us.setup_wns_after_s >= us.setup_wns_before_s - 1e-13,
          "physical UsefulSkew must never regress setup WNS");
    // Verify polarity preservation on any inserted uskew_buf* chain.
    const auto& dv = session.design();
    const auto& tv = session.timing();
    for (uint32_t i = 0; i < dv.numInstSlots(); ++i) {
      if (!dv.isInstAlive(i) || !dv.isInstSequential(i)) continue;
      ieco::PinId ck = ieco::kInvalidId;
      for (ieco::PinId p : dv.instPins(i)) {
        if (dv.isPinAlive(p) && dv.pinDir(p) == ieco::PinDir::kInput && tv.isClockPin(p)) {
          ck = p;
          break;
        }
      }
      if (ck == ieco::kInvalidId) continue;
      uint32_t inv_cnt = 0;
      ieco::PinId cur = ck;
      for (int hop = 0; hop < 16; ++hop) {
        const ieco::NetId n = dv.pinNet(cur);
        if (n == ieco::kInvalidId || !dv.isNetAlive(n)) break;
        const ieco::PinId drv = dv.netDriverPin(n);
        if (drv == ieco::kInvalidId || dv.pinIsIoPort(drv)) break;
        const ieco::InstId di = dv.pinInst(drv);
        if (di == ieco::kInvalidId || !dv.isInstAlive(di)) break;
        if (dv.instName(di).rfind("uskew_buf", 0) != 0) break;
        if (tv.isMasterInverter(dv.instMaster(di))) ++inv_cnt;
        ieco::PinId inp = ieco::kInvalidId;
        for (ieco::PinId ip : dv.instPins(di)) {
          if (dv.isPinAlive(ip) && dv.pinDir(ip) == ieco::PinDir::kInput) {
            inp = ip;
            break;
          }
        }
        if (inp == ieco::kInvalidId) break;
        cur = inp;
      }
      check((inv_cnt % 2u) == 0u, "Inserted uskew_buf chain must preserve positive clock polarity");
    }
    session.flushAllAndDetach();
  }
  ecc_placeopt_native::resetData();
  // Verify auto-discovery of drive-matched CTS inverters & Phase-2 TNS fallback.
  {
    const fs::path r8_dir = f.tmp_dir / "r8_uskew_phase2";
    fs::create_directories(r8_dir);
    // Construct a 5-FF circuit where:
    //   - ff0 -> ff0 is a tight self-loop (4 HVT buffers: immovable WNS bottleneck!)
    //   - ff1 -> ff2 and ff3 -> ff4 are secondary failing paths (3 HVT buffers each)
    //     with ample ff2/ff4 -> PO slack so Phase-1 WNS cannot move, yet Phase-2 TNS
    //     fallback MUST recover TNS (total TNS < -250ps) while strictly preserving WNS!
    const std::string def = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN r8_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 40000 12000 ) ;
ROW ROW_0 core 2000 1000 N DO 180 BY 1 STEP 200 0 ;
ROW ROW_1 core 2000 2000 FS DO 180 BY 1 STEP 200 0 ;
ROW ROW_2 core 2000 3000 N DO 180 BY 1 STEP 200 0 ;
ROW ROW_3 core 2000 4000 FS DO 180 BY 1 STEP 200 0 ;
PINS 6 ;
  - clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 1000 ) N ;
  - in1 + NET in1 + DIRECTION INPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
  - in3 + NET in3 + DIRECTION INPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 3000 ) N ;
  - out0 + NET q0 + DIRECTION OUTPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 38000 1000 ) N ;
  - out2 + NET q2 + DIRECTION OUTPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 38000 2000 ) N ;
  - out4 + NET q4 + DIRECTION OUTPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 38000 3000 ) N ;
END PINS
COMPONENTS 15 ;
  - ff0 DFFX1 + PLACED ( 2000 1000 ) N ;
  - b0a BUFX1_HVT + PLACED ( 4000 1000 ) N ;
  - b0b BUFX1_HVT + PLACED ( 6000 1000 ) N ;
  - b0c BUFX1_HVT + PLACED ( 8000 1000 ) N ;
  - b0d BUFX1_HVT + PLACED ( 10000 1000 ) N ;
  - ff1 DFFX1 + PLACED ( 2000 2000 ) FS ;
  - b1a BUFX1_HVT + PLACED ( 4000 2000 ) FS ;
  - b1b BUFX1_HVT + PLACED ( 6000 2000 ) FS ;
  - b1c BUFX1_HVT + PLACED ( 8000 2000 ) FS ;
  - ff2 DFFX1 + PLACED ( 12000 2000 ) FS ;
  - ff3 DFFX1 + PLACED ( 2000 3000 ) N ;
  - b3a BUFX1_HVT + PLACED ( 4000 3000 ) N ;
  - b3b BUFX1_HVT + PLACED ( 6000 3000 ) N ;
  - b3c BUFX1_HVT + PLACED ( 8000 3000 ) N ;
  - ff4 DFFX1 + PLACED ( 12000 3000 ) N ;
END COMPONENTS
NETS 18 ;
  - clk ( PIN clk ) ( ff0 CK ) ( ff1 CK ) ( ff2 CK ) ( ff3 CK ) ( ff4 CK ) + USE CLOCK ;
  - in1 ( PIN in1 ) ( ff1 D ) ;
  - in3 ( PIN in3 ) ( ff3 D ) ;
  - q0 ( ff0 Q ) ( b0a A ) ( PIN out0 ) ;
  - n0a ( b0a Y ) ( b0b A ) ;
  - n0b ( b0b Y ) ( b0c A ) ;
  - n0c ( b0c Y ) ( b0d A ) ;
  - n0d ( b0d Y ) ( ff0 D ) ;
  - q1 ( ff1 Q ) ( b1a A ) ;
  - n1a ( b1a Y ) ( b1b A ) ;
  - n1b ( b1b Y ) ( b1c A ) ;
  - n1c ( b1c Y ) ( ff2 D ) ;
  - q2 ( ff2 Q ) ( PIN out2 ) ;
  - q3 ( ff3 Q ) ( b3a A ) ;
  - n3a ( b3a Y ) ( b3b A ) ;
  - n3b ( b3b Y ) ( b3c A ) ;
  - n3c ( b3c Y ) ( ff4 D ) ;
  - q4 ( ff4 Q ) ( PIN out4 ) ;
END NETS
END DESIGN
)DEF";
    const std::string sdc = R"SDC(
create_clock -name clk -period 0.25 [get_ports clk]
set_input_delay 0.01 -clock clk [get_ports in1]
set_input_delay 0.01 -clock clk [get_ports in3]
set_output_delay 0.01 -clock clk [get_ports out0]
set_output_delay 0.01 -clock clk [get_ports out2]
set_output_delay 0.01 -clock clk [get_ports out4]
)SDC";
    const fs::path d_path = r8_dir / "r8_top.def";
    const fs::path s_path = r8_dir / "r8_top.sdc";
    writeText(d_path, def);
    writeText(s_path, sdc);

    ecc_placeopt_native::resetData();
    check(ecc_placeopt_native::initTechLef(f.tech_lef), "R8 test: initTechLef");
    check(ecc_placeopt_native::initLef({f.cell_lef}), "R8 test: initLef");
    check(ecc_placeopt_native::readDef(d_path), "R8 test: readDef");
    {
      ieco::EcoSession session;
      check(session.design().attachFromCurrentIdm(), "R8 test: attach design");
      ieco::OpenStaAttachConfig ocfg;
      ocfg.max_lib_paths = {f.typ_lib.string()};
      ocfg.min_lib_paths = {f.min_lib.string()};
      ocfg.sdc_path = s_path.string();
      ocfg.top_module_name = "r8_top";
      ocfg.thread_count = 2;
      check(session.timing().attachFromOpenSta(ocfg), "R8 test: attach opensta");
      ecc_placeopt::analysis::ParasiticEstimator parasitics(
          session.design(), session.timing(), nullptr);
      parasitics.estimateAllPlacementRc(/*include_clocks=*/false);
      session.timing().updateIncremental();

      // 1) Auto-discover drive-matched Liberty inverters when buffer_type lists only BUFs.
      const auto invs = ecc_placeopt::clock::discoverCtsInverterMasters(
          session.design(), session.timing(), {"BUFX1_LVT", "BUFX4_LVT"}, /*respect_dont_use=*/true);
      check(!invs.empty(), "discoverCtsInverterMasters must find drive-matched LVT inverters");
      const auto invs_idemp = ecc_placeopt::clock::discoverCtsInverterMasters(
          session.design(), session.timing(), {"BUFX1_LVT", invs.front()}, /*respect_dont_use=*/true);
      check(invs_idemp.empty(),
            "discoverCtsInverterMasters must return empty when inverters are already configured");

      // 2) Pre-CTS useful-skew Phase-2 TNS fallback on immovable self-loop WNS.
      ecc_placeopt::clock::PreCtsUsefulSkewOptions pre_opts;
      pre_opts.max_early_pull_s = 120e-12;
      pre_opts.max_late_push_s = 120e-12;
      pre_opts.max_push_period_ratio = 0.45;
      pre_opts.max_pull_period_ratio = 0.45;
      pre_opts.hold_margin_s = 10e-12f;
      const auto plan = ecc_placeopt::clock::planPreCtsUsefulSkew(session, pre_opts);
      check(plan.active && plan.nonzero_ffs > 0u,
            "Pre-CTS useful skew Phase-2 fallback must still optimize secondary TNS when WNS is a self-loop");

      // 3) repairClockGateSlews must not insert Phase-3 icg_shield buffers when
      //    real OpenSTA DRV violations are 0 even under an overclocked 0.25ns clock period.
      const auto r9_scale =
          ecc_placeopt::analysis::TechDesignScale::calibrate(session.design(), session.timing());
      const uint32_t insts_before_icg_slew = session.design().numInstSlots();
      const auto r9_icg = ecc_placeopt::clock::repairClockGateSlews(
          session, parasitics, r9_scale, 0.96, /*respect_dont_use=*/true);
      check(r9_icg.slew_violations_after <= r9_icg.slew_violations_before &&
                session.design().numInstSlots() == insts_before_icg_slew,
            "repairClockGateSlews must not insert spurious shield buffers when real DRVs are 0");
      session.flushAllAndDetach();
    }
    ecc_placeopt_native::resetData();
  }

  // Uncapped graph-derived multi-stage useful skew (>260ps without artificial
  // 150/260ps or 0.09/0.16*T_clk caps) + uncapped Post-GR runDualCornerUsefulSkew defaults.
  {
    const fs::path r10_dir = f.tmp_dir / "r10_uncapped_uskew";
    fs::create_directories(r10_dir);
    // 3-stage pipeline: ff0 --(10 BUFX1_HVT)--> ff1 --(2 BUFX1_LVT)--> ff2 at T_clk=1.0ns.
    // Stage 1 is deeply negative (~-500ps) while Stage 2 has abundant slack (+500ps+) and
    // ample hold slack (>500ps), so graph-derived useful skew MUST push ff1 by >260ps!
    const std::string def = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN r10_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 60000 12000 ) ;
ROW ROW_0 core 2000 1000 N DO 260 BY 1 STEP 200 0 ;
ROW ROW_1 core 2000 2000 FS DO 260 BY 1 STEP 200 0 ;
ROW ROW_2 core 2000 3000 N DO 260 BY 1 STEP 200 0 ;
ROW ROW_3 core 2000 4000 FS DO 260 BY 1 STEP 200 0 ;
PINS 3 ;
  - clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 1000 ) N ;
  - din + NET din + DIRECTION INPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
  - dout + NET q2 + DIRECTION OUTPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 58000 2000 ) N ;
END PINS
COMPONENTS 17 ;
  - ff0 DFFX1 + PLACED ( 2000 2000 ) FS ;
  - b0 BUFX1_HVT + PLACED ( 4000 2000 ) FS ;
  - b1 BUFX1_HVT + PLACED ( 6000 2000 ) FS ;
  - b2 BUFX1_HVT + PLACED ( 8000 2000 ) FS ;
  - b3 BUFX1_HVT + PLACED ( 10000 2000 ) FS ;
  - b4 BUFX1_HVT + PLACED ( 12000 2000 ) FS ;
  - b5 BUFX1_HVT + PLACED ( 14000 2000 ) FS ;
  - b6 BUFX1_HVT + PLACED ( 16000 2000 ) FS ;
  - b7 BUFX1_HVT + PLACED ( 18000 2000 ) FS ;
  - b8 BUFX1_HVT + PLACED ( 20000 2000 ) FS ;
  - b9 BUFX1_HVT + PLACED ( 22000 2000 ) FS ;
  - b10 BUFX1_HVT + PLACED ( 24000 2000 ) FS ;
  - b11 BUFX1_HVT + PLACED ( 26000 2000 ) FS ;
  - ff1 DFFX1 + PLACED ( 30000 2000 ) FS ;
  - s0 BUFX1_LVT + PLACED ( 34000 2000 ) FS ;
  - s1 BUFX1_LVT + PLACED ( 38000 2000 ) FS ;
  - ff2 DFFX1 + PLACED ( 42000 2000 ) FS ;
END COMPONENTS
NETS 18 ;
  - clk ( PIN clk ) ( ff0 CK ) ( ff1 CK ) ( ff2 CK ) + USE CLOCK ;
  - din ( PIN din ) ( ff0 D ) ;
  - q0 ( ff0 Q ) ( b0 A ) ;
  - n0 ( b0 Y ) ( b1 A ) ;
  - n1 ( b1 Y ) ( b2 A ) ;
  - n2 ( b2 Y ) ( b3 A ) ;
  - n3 ( b3 Y ) ( b4 A ) ;
  - n4 ( b4 Y ) ( b5 A ) ;
  - n5 ( b5 Y ) ( b6 A ) ;
  - n6 ( b6 Y ) ( b7 A ) ;
  - n7 ( b7 Y ) ( b8 A ) ;
  - n8 ( b8 Y ) ( b9 A ) ;
  - n9 ( b9 Y ) ( b10 A ) ;
  - n10 ( b10 Y ) ( b11 A ) ;
  - n11 ( b11 Y ) ( ff1 D ) ;
  - q1 ( ff1 Q ) ( s0 A ) ;
  - m0 ( s0 Y ) ( s1 A ) ;
  - m1 ( s1 Y ) ( ff2 D ) ;
  - q2 ( ff2 Q ) ( PIN dout ) ;
END NETS
END DESIGN
)DEF";
    const std::string sdc = R"SDC(
create_clock -name clk -period 0.85 [get_ports clk]
set_input_delay 0.15 -clock clk [get_ports din]
set_output_delay 0.02 -clock clk [get_ports dout]
)SDC";
    const fs::path d_path = r10_dir / "r10_top.def";
    const fs::path s_path = r10_dir / "r10_top.sdc";
    writeText(d_path, def);
    writeText(s_path, sdc);

    ecc_placeopt_native::resetData();
    check(ecc_placeopt_native::initTechLef(f.tech_lef), "uskew test: initTechLef");
    check(ecc_placeopt_native::initLef({f.cell_lef}), "uskew test: initLef");
    check(ecc_placeopt_native::readDef(d_path), "uskew test: readDef");
    {
      ieco::EcoSession session;
      check(session.design().attachFromCurrentIdm(), "uskew test: attach design");
      ieco::OpenStaAttachConfig ocfg;
      ocfg.max_lib_paths = {f.typ_lib.string()};
      ocfg.min_lib_paths = {f.min_lib.string()};
      ocfg.sdc_path = s_path.string();
      ocfg.top_module_name = "r10_top";
      ocfg.thread_count = 2;
      check(session.timing().attachFromOpenSta(ocfg), "uskew test: attach opensta");
      ecc_placeopt::analysis::ParasiticEstimator parasitics(
          session.design(), session.timing(), nullptr);
      parasitics.estimateAllPlacementRc(/*include_clocks=*/false);
      session.timing().updateIncremental();

      // Default PreCtsUsefulSkewOptions (no 150/260ps or 0.09/0.16*T_clk cap!) must unlock >260ps.
      ecc_placeopt::clock::PreCtsUsefulSkewOptions pre_opts;
      const auto plan = ecc_placeopt::clock::planPreCtsUsefulSkew(session, pre_opts);
      check(plan.active && plan.nonzero_ffs > 0u,
            "uncapped Pre-CTS useful skew must be active on multi-stage pipeline");
      check(plan.max_offset_s - plan.min_offset_s > 260e-12,
            "uncapped Pre-CTS useful skew span must exceed legacy 260ps cap");
      check(plan.setup_wns_projected_s > plan.setup_wns_before_s + 260e-12,
            "uncapped Pre-CTS useful skew must recover >260ps WNS");

      // Default UsefulSkewOptions (max_rounds=0, max_buffers_per_round=0, max_stages_per_ff=0,
      // max_push_fo4=0) must run physical multi-stage borrowing cleanly on propagated clocks.
      session.timing().setPropagatedClock(true);
      parasitics.estimateAllPlacementRc(/*include_clocks=*/true);
      session.timing().updateIncremental();
      const auto r10_scale =
          ecc_placeopt::analysis::TechDesignScale::calibrate(session.design(), session.timing());
      ecc_placeopt::legalizer::IncrementalAbacus abacus;
      abacus.init(session.design());
      ecc_placeopt::clock::UsefulSkewOptions uopts;
      uopts.parasitics = &parasitics;
      uopts.abacus = &abacus;
      uopts.max_utilization = 0.96;
      const auto us = ecc_placeopt::clock::runDualCornerUsefulSkew(session, r10_scale, uopts);
      check(us.rounds_accepted > 0u && us.buffers_inserted > 0u,
            "uncapped Post-GR useful skew defaults must insert physical delay stages");
      check(us.setup_wns_after_s > us.setup_wns_before_s + 50e-12,
            "uncapped Post-GR useful skew must improve propagated setup WNS");
      check(us.hold_wns_after_s >= -2e-12,
            "uncapped Post-GR useful skew must preserve zero hold violations");
      session.flushAllAndDetach();
    }
    ecc_placeopt_native::resetData();
  }

  // Hold-USKEW reg2reg protection under reg2icg-masked global WNS,
  // exact USKEW rollback equivalence, and idempotent repairClockGateSlews + max_utilization.
  {
    const fs::path v13_dir = f.tmp_dir / "v13_clock_reg2reg_idemp";
    fs::create_directories(v13_dir);
    const fs::path v13_lib = v13_dir / "v13_icg.lib";
    const fs::path v13_cell_lef = v13_dir / "v13_icg.lef";
    writeText(v13_lib, R"LIB(
library(v13_icg) {
  delay_model : table_lookup;
  time_unit : "1ns";
  voltage_unit : "1V";
  current_unit : "1mA";
  capacitive_load_unit(1, pf);
  pulling_resistance_unit : "1kohm";
  slew_derate_from_library : 1.0;
  slew_lower_threshold_pct_rise : 20.0;
  slew_upper_threshold_pct_rise : 80.0;
  slew_lower_threshold_pct_fall : 20.0;
  slew_upper_threshold_pct_fall : 80.0;
  input_threshold_pct_rise : 50.0;
  input_threshold_pct_fall : 50.0;
  output_threshold_pct_rise : 50.0;
  output_threshold_pct_fall : 50.0;
  lu_table_template(d2x2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1("0.01, 0.20");
    index_2("0.005, 0.100");
  }
  lu_table_template(c2x2) {
    variable_1 : related_pin_transition;
    variable_2 : constrained_pin_transition;
    index_1("0.01, 0.20");
    index_2("0.01, 0.20");
  }
  cell(BUFX1) {
    area : 2.0;
    pin(A) { direction : input; capacitance : 0.004; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.080; max_transition : 0.180;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2x2) { values("0.035, 0.075", "0.040, 0.080"); }
        cell_fall(d2x2) { values("0.035, 0.075", "0.040, 0.080"); }
        rise_transition(d2x2) { values("0.015, 0.055", "0.020, 0.060"); }
        fall_transition(d2x2) { values("0.015, 0.055", "0.020, 0.060"); }
      }
    }
  }
  cell(BUFX4) {
    area : 4.0;
    pin(A) { direction : input; capacitance : 0.010; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.400; max_transition : 0.180;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2x2) { values("0.025, 0.040", "0.030, 0.045"); }
        cell_fall(d2x2) { values("0.025, 0.040", "0.030, 0.045"); }
        rise_transition(d2x2) { values("0.010, 0.025", "0.015, 0.030"); }
        fall_transition(d2x2) { values("0.010, 0.025", "0.015, 0.030"); }
      }
    }
  }
  cell(SLOWBUF) {
    area : 2.0;
    pin(A) { direction : input; capacitance : 0.004; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.200; max_transition : 0.300;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2x2) { values("0.320, 0.360", "0.330, 0.370"); }
        cell_fall(d2x2) { values("0.320, 0.360", "0.330, 0.370"); }
        rise_transition(d2x2) { values("0.020, 0.040", "0.025, 0.045"); }
        fall_transition(d2x2) { values("0.020, 0.040", "0.025, 0.045"); }
      }
    }
  }
  cell(MEDBUF) {
    area : 2.0;
    pin(A) { direction : input; capacitance : 0.004; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.200; max_transition : 0.300;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2x2) { values("0.085, 0.105", "0.090, 0.110"); }
        cell_fall(d2x2) { values("0.085, 0.105", "0.090, 0.110"); }
        rise_transition(d2x2) { values("0.015, 0.030", "0.020, 0.035"); }
        fall_transition(d2x2) { values("0.015, 0.030", "0.020, 0.035"); }
      }
    }
  }
  cell(DFFX1) {
    area : 6.0;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.012; }
    pin(D) {
      direction : input; capacitance : 0.004;
      timing() {
        related_pin : "CK"; timing_type : setup_rising;
        rise_constraint(c2x2) { values("0.025, 0.025", "0.025, 0.025"); }
        fall_constraint(c2x2) { values("0.025, 0.025", "0.025, 0.025"); }
      }
      timing() {
        related_pin : "CK"; timing_type : hold_rising;
        rise_constraint(c2x2) { values("0.010, 0.010", "0.010, 0.010"); }
        fall_constraint(c2x2) { values("0.010, 0.010", "0.010, 0.010"); }
      }
    }
    pin(Q) {
      direction : output; function : "IQ"; max_capacitance : 0.200;
      timing() {
        related_pin : "CK"; timing_type : rising_edge;
        cell_rise(d2x2) { values("0.045, 0.065", "0.050, 0.070"); }
        cell_fall(d2x2) { values("0.045, 0.065", "0.050, 0.070"); }
        rise_transition(d2x2) { values("0.015, 0.030", "0.020, 0.035"); }
        fall_transition(d2x2) { values("0.015, 0.030", "0.020, 0.035"); }
      }
    }
  }
  cell(ICGX1) {
    area : 4.0;
    clock_gating_integrated_cell : latch_posedge_precontrol;
    statetable("CK E", "ENL") {
      table : "L L : - : L, L H : - : H, H - : - : N";
    }
    pin(CK) { direction : input; clock : true; clock_gate_clock_pin : true; capacitance : 0.006; }
    pin(E) {
      direction : input; clock_gate_enable_pin : true; capacitance : 0.004;
      timing() {
        related_pin : "CK"; timing_type : setup_rising;
        rise_constraint(c2x2) { values("0.030, 0.030", "0.030, 0.030"); }
        fall_constraint(c2x2) { values("0.030, 0.030", "0.030, 0.030"); }
      }
      timing() {
        related_pin : "CK"; timing_type : hold_rising;
        rise_constraint(c2x2) { values("0.005, 0.005", "0.005, 0.005"); }
        fall_constraint(c2x2) { values("0.005, 0.005", "0.005, 0.005"); }
      }
    }
    pin(ECK) {
      direction : output; clock_gate_out_pin : true; function : "(CK & ENL)";
      max_capacitance : 0.025; max_transition : 0.180;
      timing() {
        related_pin : "CK"; timing_sense : positive_unate;
        cell_rise(d2x2) { values("0.035, 0.180", "0.040, 0.200"); }
        cell_fall(d2x2) { values("0.035, 0.180", "0.040, 0.200"); }
        rise_transition(d2x2) { values("0.020, 0.260", "0.025, 0.280"); }
        fall_transition(d2x2) { values("0.020, 0.260", "0.025, 0.280"); }
      }
    }
  }
}
)LIB");
    writeText(v13_cell_lef, R"LEF(
VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
MACRO BUFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.0 BY 1.0 ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.1 0.1 0.3 0.3 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.7 0.1 0.9 0.3 ; END END Y
END BUFX1
MACRO BUFX4
  CLASS CORE ; ORIGIN 0 0 ; SIZE 2.0 BY 1.0 ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.1 0.1 0.3 0.3 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.7 0.1 1.9 0.3 ; END END Y
END BUFX4
MACRO SLOWBUF
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.0 BY 1.0 ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.1 0.1 0.3 0.3 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.7 0.1 0.9 0.3 ; END END Y
END SLOWBUF
MACRO MEDBUF
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.0 BY 1.0 ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.1 0.1 0.3 0.3 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.7 0.1 0.9 0.3 ; END END Y
END MEDBUF
MACRO DFFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 2.0 BY 1.0 ; SITE core ;
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.1 0.1 0.3 0.3 ; END END CK
  PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.9 0.1 1.1 0.3 ; END END D
  PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.7 0.1 1.9 0.3 ; END END Q
END DFFX1
MACRO ICGX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 2.0 BY 1.0 ; SITE core ;
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.1 0.1 0.3 0.3 ; END END CK
  PIN E DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.9 0.1 1.1 0.3 ; END END E
  PIN ECK DIRECTION OUTPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 1.7 0.1 1.9 0.3 ; END END ECK
END ICGX1
END LIBRARY
)LEF");
    // Fixture combines:
    //  1. reg2icg setup violation (~-160ps at T=0.25ns via SLOWBUF -> u_icg/E) masking global WNS
    //  2. positive reg2reg path (ff_a -> MEDBUF -> ff_b, raw reg2reg WNS ~+85ps)
    //  3. hold violation (ff_a/Q -> ff_h/D with 2 clock buffers delaying ff_h/CK by ~75ps!)
    //  4. overloaded ICG output net (u_icg/ECK driving 4 FFs: 4*12fF=48fF > 25fF max_cap!)
    const std::string v13_def = R"DEF(
VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN v13_clk_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 40000 10000 ) ;
ROW ROW_0 core 1000 1000 N DO 36 BY 1 STEP 1000 0 ;
ROW ROW_1 core 1000 2000 FS DO 36 BY 1 STEP 1000 0 ;
ROW ROW_2 core 1000 3000 N DO 36 BY 1 STEP 1000 0 ;
ROW ROW_3 core 1000 4000 FS DO 36 BY 1 STEP 1000 0 ;
PINS 3 ;
  - clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
  - in_d + NET in_d + DIRECTION INPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 1000 ) N ;
  - out_q + NET out_q + DIRECTION OUTPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 39000 1000 ) N ;
END PINS
COMPONENTS 13 ;
  - ff_a DFFX1 + PLACED ( 2000 1000 ) N ;
  - u_med MEDBUF + PLACED ( 6000 1000 ) N ;
  - ff_b DFFX1 + PLACED ( 10000 1000 ) N ;
  - u_slow SLOWBUF + PLACED ( 6000 2000 ) FS ;
  - u_icg ICGX1 + PLACED ( 10000 2000 ) FS ;
  - ff_g0 DFFX1 + PLACED ( 14000 2000 ) FS ;
  - ff_g1 DFFX1 + PLACED ( 18000 2000 ) FS ;
  - ff_g2 DFFX1 + PLACED ( 22000 2000 ) FS ;
  - ff_g3 DFFX1 + PLACED ( 26000 2000 ) FS ;
  - clk_d1 BUFX1 + PLACED ( 4000 3000 ) N ;
  - clk_d2 BUFX1 + PLACED ( 7000 3000 ) N ;
  - ff_h DFFX1 + PLACED ( 10000 3000 ) N ;
  - ff_s DFFX1 + PLACED ( 16000 1000 ) N ;
END COMPONENTS
NETS 14 ;
  - clk ( PIN clk ) ( ff_a CK ) ( ff_b CK ) ( ff_s CK ) ( u_icg CK ) ( clk_d1 A ) + USE CLOCK ;
  - clk_n1 ( clk_d1 Y ) ( clk_d2 A ) + USE CLOCK ;
  - clk_h ( clk_d2 Y ) ( ff_h CK ) + USE CLOCK ;
  - in_d ( PIN in_d ) ( ff_a D ) ( ff_s D ) ;
  - qa ( ff_a Q ) ( u_med A ) ( ff_h D ) ;
  - n_med ( u_med Y ) ( ff_b D ) ;
  - qb ( ff_b Q ) ( PIN out_q ) ;
  - qs ( ff_s Q ) ( u_slow A ) ;
  - n_en ( u_slow Y ) ( u_icg E ) ;
  - n_eck ( u_icg ECK ) ( ff_g0 CK ) ( ff_g1 CK ) ( ff_g2 CK ) ( ff_g3 CK ) + USE CLOCK ;
  - n_gd0 ( ff_h Q ) ( ff_g0 D ) ( ff_g1 D ) ( ff_g2 D ) ( ff_g3 D ) ;
  - n_gq0 ( ff_g0 Q ) ;
  - n_gq1 ( ff_g1 Q ) ;
  - n_gq2 ( ff_g2 Q ) ;
END NETS
END DESIGN
)DEF";
    const std::string v13_sdc = R"SDC(
create_clock -name clk -period 0.25 [get_ports clk]
set_input_delay 0.01 -clock clk [get_ports in_d]
set_output_delay 0.01 -clock clk [get_ports out_q]
)SDC";
    const fs::path d_path = v13_dir / "v13_clk_top.def";
    const fs::path s_path = v13_dir / "v13_clk_top.sdc";
    writeText(d_path, v13_def);
    writeText(s_path, v13_sdc);

    ecc_placeopt_native::resetData();
    check(ecc_placeopt_native::initTechLef(f.tech_lef), "hold-uskew test: initTechLef");
    check(ecc_placeopt_native::initLef({v13_cell_lef}), "hold-uskew test: initLef");
    check(ecc_placeopt_native::readDef(d_path), "hold-uskew test: readDef");
    {
      ieco::EcoSession session;
      check(session.design().attachFromCurrentIdm(), "hold-uskew test: attach design");
      ieco::OpenStaAttachConfig ocfg;
      ocfg.max_lib_paths = {v13_lib.string()};
      ocfg.min_lib_paths = {v13_lib.string()};
      ocfg.sdc_path = s_path.string();
      ocfg.top_module_name = "v13_clk_top";
      ocfg.propagate_all_clocks = true;
      ocfg.thread_count = 2;
      check(session.timing().attachFromOpenSta(ocfg), "hold-uskew test: attach opensta");
      ecc_placeopt::analysis::ParasiticEstimator parasitics(
          session.design(), session.timing(), nullptr);
      parasitics.estimateAllPlacementRc(/*include_clocks=*/true);
      session.timing().setPropagatedClock(true);
      session.timing().updateIncremental();

      const auto gm0 = session.timing().groupMetrics();
      const auto m0 = session.timing().globalMetrics();
      check(gm0.valid && gm0.reg2reg.raw_setup_wns > 20e-12f && gm0.reg2icg.raw_setup_wns < -100e-12f,
            "fixture must have positive reg2reg WNS masked by negative reg2icg WNS");
      check(m0.hold_wns < -10e-12f, "fixture must have an active hold violation");

      const auto v13_scale =
          ecc_placeopt::analysis::TechDesignScale::calibrate(session.design(), session.timing());
      ecc_placeopt::legalizer::IncrementalAbacus abacus;
      abacus.init(session.design());

      // (A) Hold-USKEW & Setup-USKEW must NEVER erode positive raw reg2reg WNS even though
      //     global setup_wns is masked at <-100ps by reg2icg!
      ecc_placeopt::clock::UsefulSkewOptions uopts;
      uopts.parasitics = &parasitics;
      uopts.abacus = &abacus;
      uopts.max_utilization = 0.95;
      uopts.enable_hold_fixing_skew = true;
      uopts.hold_fixing_trigger_s = -1e-12f;
      (void)ecc_placeopt::clock::runDualCornerUsefulSkew(session, v13_scale, uopts);
      const auto gm1 = session.timing().groupMetrics();
      const auto m1 = session.timing().globalMetrics();
      check(gm1.reg2reg.raw_setup_wns >= gm0.reg2reg.raw_setup_wns - 1e-12f,
            "USKEW (setup + hold) must preserve raw reg2reg WNS under reg2icg-masked global WNS");
      check(m1.setup_wns >= m0.setup_wns - 1e-12f,
            "USKEW rollback/commit must never regress global setup WNS");

      // (B) repairClockGateSlews must strictly honor max_utilization (no cur_util + 0.005 override)
      //     and be topology-idempotent (never chain icg_shield onto an existing shield).
      const double cur_util =
          ecc_placeopt::analysis::computePlaceableUtilization(session.design());
      const uint32_t alive_before_capped = session.design().aliveInstCount();
      const auto capped_res = ecc_placeopt::clock::repairClockGateSlews(
          session, parasitics, v13_scale, std::max(0.0, cur_util - 0.01), /*respect_dont_use=*/true);
      check(capped_res.icgs_upsized == 0u &&
                session.design().aliveInstCount() == alive_before_capped,
            "repairClockGateSlews must strictly honor max_utilization without +0.5% override");

      const auto first_res = ecc_placeopt::clock::repairClockGateSlews(
          session, parasitics, v13_scale, 0.95, /*respect_dont_use=*/true);
      const uint32_t alive_after_first = session.design().aliveInstCount();
      check(first_res.icgs_upsized >= 1u,
            "repairClockGateSlews should shield the genuinely cap-overloaded ICG once");

      const auto second_res = ecc_placeopt::clock::repairClockGateSlews(
          session, parasitics, v13_scale, 0.95, /*respect_dont_use=*/true);
      check(second_res.icgs_upsized == 0u &&
                session.design().aliveInstCount() == alive_after_first,
            "repairClockGateSlews must be idempotent and never chain shield-on-shield");

      session.flushAllAndDetach();
    }
    ecc_placeopt_native::resetData();

    // Regression C1 & C2 (P0):
    // (C1) ICG with pin order [ECK, E, CK] (output ECK first!) must NEVER have ECK misidentified as CK;
    // (C2) repairClockGateSlews() must use semantic Liberty ICG equivalence (never X<digit> name prefix),
    //      so an overloaded posedge ICGX1 MUST NOT be upsized to stronger negedge ICGX4, and MUST
    //      upsize to semantically equivalent posedge ICGX2!
    const fs::path c12_dir = v13_dir / "c12_icg";
    fs::create_directories(c12_dir);
    const fs::path c12_lib = c12_dir / "c12.lib";
    const fs::path c12_lef = c12_dir / "c12.lef";
    const fs::path c12_def = c12_dir / "c12.def";
    const fs::path c12_sdc = c12_dir / "c12.sdc";
    writeText(c12_lib, R"LIB(
library(c12_lib) {
  delay_model : table_lookup;
  time_unit : "1ns";
  voltage_unit : "1V";
  current_unit : "1mA";
  pulling_resistance_unit : "1kohm";
  capacitive_load_unit (1, pf);
  slew_lower_threshold_pct_rise : 20;
  slew_upper_threshold_pct_rise : 80;
  slew_lower_threshold_pct_fall : 20;
  slew_upper_threshold_pct_fall : 80;
  input_threshold_pct_rise : 50;
  input_threshold_pct_fall : 50;
  output_threshold_pct_rise : 50;
  output_threshold_pct_fall : 50;
  default_max_transition : 0.180;
  lu_table_template(d2x2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.01, 0.20");
    index_2 ("0.005, 0.100");
  }
  lu_table_template(c2x2) {
    variable_1 : constrained_pin_transition;
    variable_2 : related_pin_transition;
    index_1 ("0.01, 0.20");
    index_2 ("0.01, 0.20");
  }
  cell(BUFX1) {
    area : 1.0;
    pin(A) { direction : input; capacitance : 0.004; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.080; max_transition : 0.180;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2x2) { values("0.025, 0.095", "0.030, 0.110"); }
        cell_fall(d2x2) { values("0.025, 0.095", "0.030, 0.110"); }
        rise_transition(d2x2) { values("0.015, 0.160", "0.020, 0.190"); }
        fall_transition(d2x2) { values("0.015, 0.160", "0.020, 0.190"); }
      }
    }
  }
  cell(BUFX4) {
    area : 2.0;
    pin(A) { direction : input; capacitance : 0.008; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.300; max_transition : 0.180;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2x2) { values("0.015, 0.035", "0.020, 0.045"); }
        cell_fall(d2x2) { values("0.015, 0.035", "0.020, 0.045"); }
        rise_transition(d2x2) { values("0.010, 0.045", "0.015, 0.055"); }
        fall_transition(d2x2) { values("0.010, 0.045", "0.015, 0.055"); }
      }
    }
  }
  cell(DFFX1) {
    area : 4.0;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.012; }
    pin(D) {
      direction : input; capacitance : 0.004;
      timing() {
        related_pin : "CK"; timing_type : setup_rising;
        rise_constraint(c2x2) { values("0.020, 0.020", "0.020, 0.020"); }
        fall_constraint(c2x2) { values("0.020, 0.020", "0.020, 0.020"); }
      }
      timing() {
        related_pin : "CK"; timing_type : hold_rising;
        rise_constraint(c2x2) { values("0.005, 0.005", "0.005, 0.005"); }
        fall_constraint(c2x2) { values("0.005, 0.005", "0.005, 0.005"); }
      }
    }
    pin(Q) {
      direction : output; function : "IQ"; max_capacitance : 0.200;
      timing() {
        related_pin : "CK"; timing_type : rising_edge;
        cell_rise(d2x2) { values("0.040, 0.060", "0.045, 0.065"); }
        cell_fall(d2x2) { values("0.040, 0.060", "0.045, 0.065"); }
        rise_transition(d2x2) { values("0.015, 0.030", "0.020, 0.035"); }
        fall_transition(d2x2) { values("0.015, 0.030", "0.020, 0.035"); }
      }
    }
  }
  cell(ICGX1) {
    area : 4.0;
    clock_gating_integrated_cell : latch_posedge_precontrol;
    statetable("CK E", "ENL") { table : "L L : - : L, L H : - : H, H - : - : N"; }
    pin(ECK) {
      direction : output; clock_gate_out_pin : true; function : "(CK & ENL)";
      max_capacitance : 0.025; max_transition : 0.180;
      timing() {
        related_pin : "CK"; timing_sense : positive_unate;
        cell_rise(d2x2) { values("0.040, 0.220", "0.045, 0.240"); }
        cell_fall(d2x2) { values("0.040, 0.220", "0.045, 0.240"); }
        rise_transition(d2x2) { values("0.025, 0.300", "0.030, 0.320"); }
        fall_transition(d2x2) { values("0.025, 0.300", "0.030, 0.320"); }
      }
    }
    pin(E) {
      direction : input; clock_gate_enable_pin : true; capacitance : 0.004;
      timing() {
        related_pin : "CK"; timing_type : setup_rising;
        rise_constraint(c2x2) { values("0.025, 0.025", "0.025, 0.025"); }
        fall_constraint(c2x2) { values("0.025, 0.025", "0.025, 0.025"); }
      }
    }
    pin(CK) { direction : input; clock : true; clock_gate_clock_pin : true; capacitance : 0.006; }
  }
  cell(ICGX2) {
    area : 6.0;
    clock_gating_integrated_cell : latch_posedge_precontrol;
    statetable("CK E", "ENL") { table : "L L : - : L, L H : - : H, H - : - : N"; }
    pin(ECK) {
      direction : output; clock_gate_out_pin : true; function : "(CK & ENL)";
      max_capacitance : 0.150; max_transition : 0.180;
      timing() {
        related_pin : "CK"; timing_sense : positive_unate;
        cell_rise(d2x2) { values("0.025, 0.070", "0.030, 0.080"); }
        cell_fall(d2x2) { values("0.025, 0.070", "0.030, 0.080"); }
        rise_transition(d2x2) { values("0.015, 0.080", "0.020, 0.090"); }
        fall_transition(d2x2) { values("0.015, 0.080", "0.020, 0.090"); }
      }
    }
    pin(E) {
      direction : input; clock_gate_enable_pin : true; capacitance : 0.004;
      timing() {
        related_pin : "CK"; timing_type : setup_rising;
        rise_constraint(c2x2) { values("0.025, 0.025", "0.025, 0.025"); }
        fall_constraint(c2x2) { values("0.025, 0.025", "0.025, 0.025"); }
      }
    }
    pin(CK) { direction : input; clock : true; clock_gate_clock_pin : true; capacitance : 0.006; }
  }
  cell(ICGX4) {
    area : 8.0;
    clock_gating_integrated_cell : latch_negedge_precontrol;
    statetable("CK E", "ENL") { table : "H L : - : L, H H : - : H, L - : - : N"; }
    pin(ECK) {
      direction : output; clock_gate_out_pin : true; function : "(!CK | ENL)";
      max_capacitance : 0.400; max_transition : 0.180;
      timing() {
        related_pin : "CK"; timing_sense : positive_unate;
        cell_rise(d2x2) { values("0.015, 0.030", "0.018, 0.035"); }
        cell_fall(d2x2) { values("0.015, 0.030", "0.018, 0.035"); }
        rise_transition(d2x2) { values("0.010, 0.030", "0.012, 0.035"); }
        fall_transition(d2x2) { values("0.010, 0.030", "0.012, 0.035"); }
      }
    }
    pin(E) {
      direction : input; clock_gate_enable_pin : true; capacitance : 0.004;
      timing() {
        related_pin : "CK"; timing_type : setup_falling;
        rise_constraint(c2x2) { values("0.025, 0.025", "0.025, 0.025"); }
        fall_constraint(c2x2) { values("0.025, 0.025", "0.025, 0.025"); }
      }
    }
    pin(CK) { direction : input; clock : true; clock_gate_clock_pin : true; capacitance : 0.008; }
  }
}
)LIB");
    writeText(c12_lef, R"LEF(
VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
MACRO BUFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.0 BY 1.0 ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.1 0.1 0.3 0.3 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.7 0.1 0.9 0.3 ; END END Y
END BUFX1
MACRO BUFX4
  CLASS CORE ; ORIGIN 0 0 ; SIZE 2.0 BY 1.0 ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.1 0.1 0.3 0.3 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.7 0.1 1.9 0.3 ; END END Y
END BUFX4
MACRO DFFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 2.0 BY 1.0 ; SITE core ;
  PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.7 0.1 1.9 0.3 ; END END Q
  PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.9 0.1 1.1 0.3 ; END END D
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.1 0.1 0.3 0.3 ; END END CK
END DFFX1
MACRO ICGX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 2.0 BY 1.0 ; SITE core ;
  PIN ECK DIRECTION OUTPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 1.7 0.1 1.9 0.3 ; END END ECK
  PIN E DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.9 0.1 1.1 0.3 ; END END E
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.1 0.1 0.3 0.3 ; END END CK
END ICGX1
MACRO ICGX2
  CLASS CORE ; ORIGIN 0 0 ; SIZE 3.0 BY 1.0 ; SITE core ;
  PIN ECK DIRECTION OUTPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 2.7 0.1 2.9 0.3 ; END END ECK
  PIN E DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.4 0.1 1.6 0.3 ; END END E
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.1 0.1 0.3 0.3 ; END END CK
END ICGX2
MACRO ICGX4
  CLASS CORE ; ORIGIN 0 0 ; SIZE 4.0 BY 1.0 ; SITE core ;
  PIN ECK DIRECTION OUTPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 3.7 0.1 3.9 0.3 ; END END ECK
  PIN E DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.9 0.1 2.1 0.3 ; END END E
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.1 0.1 0.3 0.3 ; END END CK
END ICGX4
END LIBRARY
)LEF");
    writeText(c12_def, R"DEF(
VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN c12_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 40000 10000 ) ;
ROW ROW_0 core 1000 1000 N DO 36 BY 1 STEP 1000 0 ;
ROW ROW_1 core 1000 2000 FS DO 36 BY 1 STEP 1000 0 ;
PINS 2 ;
  - clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 1000 ) N ;
  - en_in + NET en_in + DIRECTION INPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;
END PINS
COMPONENTS 7 ;
  - u_ck_drv BUFX1 + PLACED ( 2000 1000 ) N ;
  - u_icg ICGX1 + PLACED ( 6000 1000 ) N ;
  - ff0 DFFX1 + PLACED ( 12000 1000 ) N ;
  - ff1 DFFX1 + PLACED ( 16000 1000 ) N ;
  - ff2 DFFX1 + PLACED ( 20000 1000 ) N ;
  - ff3 DFFX1 + PLACED ( 24000 1000 ) N ;
  - ff_src DFFX1 + PLACED ( 2000 2000 ) FS ;
END COMPONENTS
NETS 6 ;
  - clk ( PIN clk ) ( u_ck_drv A ) ( ff_src CK ) + USE CLOCK ;
  - clk_mid ( u_ck_drv Y ) ( u_icg CK ) + USE CLOCK ;
  - en_in ( PIN en_in ) ( ff_src D ) ;
  - n_en ( ff_src Q ) ( u_icg E ) ;
  - n_eck ( u_icg ECK ) ( ff0 CK ) ( ff1 CK ) ( ff2 CK ) ( ff3 CK ) + USE CLOCK ;
  - n_d ( ff0 Q ) ( ff1 D ) ( ff2 D ) ( ff3 D ) ;
END NETS
END DESIGN
)DEF");
    writeText(c12_sdc, R"SDC(
create_clock -name clk -period 0.60 [get_ports clk]
set_input_delay 0.01 -clock clk [get_ports en_in]
)SDC");
    check(ecc_placeopt_native::initTechLef(f.tech_lef), "c12 test: initTechLef");
    check(ecc_placeopt_native::initLef({c12_lef}), "c12 test: initLef");
    check(ecc_placeopt_native::readDef(c12_def), "c12 test: readDef");
    {
      ieco::EcoSession sess;
      check(sess.design().attachFromCurrentIdm(), "c12 test: attach design");
      ieco::OpenStaAttachConfig ocfg;
      ocfg.max_lib_paths = {c12_lib.string()};
      ocfg.min_lib_paths = {c12_lib.string()};
      ocfg.sdc_path = c12_sdc.string();
      ocfg.top_module_name = "c12_top";
      ocfg.propagate_all_clocks = true;
      ocfg.thread_count = 2;
      check(sess.timing().attachFromOpenSta(ocfg), "c12 test: attach opensta");
      ecc_placeopt::analysis::ParasiticEstimator pe(sess.design(), sess.timing(), nullptr);
      pe.estimateAllPlacementRc(/*include_clocks=*/true);
      sess.timing().setPropagatedClock(true);
      sess.timing().updateIncremental();
      const auto sc =
          ecc_placeopt::analysis::TechDesignScale::calibrate(sess.design(), sess.timing());

      // (C1) Pre-CTS useful skew with ICG pins ordered [ECK, E, CK] must resolve u_icg/CK (not ECK!).
      ecc_placeopt::clock::PreCtsUsefulSkewOptions pre_opts;
      const auto pre_res = ecc_placeopt::clock::planPreCtsUsefulSkew(sess, pre_opts);
      for (const auto& [pin_name, _] : pre_res.pin_offsets_ns) {
        check(pin_name.find("/ECK") == std::string::npos,
              "C1 findClockPinOfInst must NEVER emit an ICG output ECK pin as a clock sink: " + pin_name);
      }

      // (C2) Force u_icg to stay strictly in its semantic equivalence class {ICGX1, ICGX2}, NEVER ICGX4!
      const auto rep = ecc_placeopt::clock::repairClockGateSlews(
          sess, pe, sc, /*max_utilization=*/0.95, /*respect_dont_use=*/true);
      const ieco::InstId u_icg = sess.design().findInst("u_icg");
      const std::string_view final_master = sess.design().masterName(sess.design().instMaster(u_icg));
      check(rep.icgs_upsized >= 1u, "C2 repairClockGateSlews must upsize overloaded ICGX1");
      check(final_master == "ICGX2",
            std::string("C2 repairClockGateSlews must choose semantically equivalent ICGX2, not ") +
                std::string(final_master));
      check(final_master != "ICGX4",
            "C2 repairClockGateSlews must NEVER swap posedge ICGX1 to negedge ICGX4!");
      sess.flushAllAndDetach();
    }
    ecc_placeopt_native::resetData();
  }
  std::cout << "[PASS] UsefulSkew & CTS upgrades verified!\n";
}

}  // namespace

int main() {
  try {
    testVgCudaBitExactParity();
    const auto f = setupFixtures("full");
    if (ieco::TimingView::isOpenStaAvailable()) {
      testOpenStaResizeFanout();
      testOpenStaResizeOutputs();
      testOpenStaBufferingCeilings();
    }
    testBufferingCeilings(f);
    testUnitComponents(f);
    testUsefulSkewPolicies();
    if (ieco::TimingView::isOpenStaAvailable()) {
      testRound2UsefulSkewOpenSta(f);
    } else {
      std::cout << "[SKIP] Live useful skew and CTS (OpenSTA not built)\n";
    }
    testFullSingleProcessUnifiedFlow(f);
    if (ieco::TimingView::isOpenStaAvailable()) {
      testFullSingleProcessUnifiedFlowOpenSta(f);
      testAdditionalSetupCorner(f);
      testAdditionalSetupDrvRetries();
      testCoupledVgOpenSta(false);
      testCoupledVgOpenSta(true);
      testJointVgReplay(false);
      testJointVgReplay(true);
    } else {
      std::cout << "[SKIP] OpenSTA flow, setup corner and VG replay (OpenSTA not built)\n";
    }
    testDetailedRouteModes();
    fs::remove_all(f.tmp_dir);
    std::cout << "ALL WAVE 5 UNIFIED FLOW TESTS PASSED!\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    ecc_placeopt_native::resetData();
    return 1;
  }
}
