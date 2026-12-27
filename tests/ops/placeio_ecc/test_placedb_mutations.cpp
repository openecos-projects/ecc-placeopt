// Stage 1 native PlaceDB / PlaceDBTiming / PlaceDBMutation / MacroPlaceDB contract test.
// Exercises clock-net geometry & timing exclusion, node_master_names, asymmetric
// out_rcaps/out_fcaps, SDC electrical limits, syncPlacementFromIdb, in-place
// applySizing geometry sync, nested applyBufferActions, and applyBufferRemovals
// (Liberty non-inverting check, downstream-first order, and IO-port survivor rule)
// with zero Python runtime dependency.

#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/flows/diff_sizing.h>
#include <ecc_placeopt/flows/flow_config.h>
#include <ecc_placeopt/flows/repair_buffering.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ieco/eco_session.hpp>
#include <ecc_placeopt/ops/discrete_gradient_topk/runtime_cells.h>
#include <ecc_placeopt/ops/gpugr/xplace_router.h>
#include <ecc_placeopt/params.h>
#include <ecc_placeopt/placer.h>
#include <ecc_placeopt/resource_paths.h>
#include <ecc_placeopt/timing_model.h>

#include "PlaceoptSession.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {

void check(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("test_placedb_mutations failed: " + msg);
  }
}

void write_text(const fs::path& path, const std::string& content) {
  std::ofstream out(path);
  check(static_cast<bool>(out), "cannot write " + path.string());
  out << content;
}

int find_index(const std::vector<std::string>& names, const std::string& target) {
  auto it = std::find(names.begin(), names.end(), target);
  check(it != names.end(), "missing name: " + target);
  return static_cast<int>(std::distance(names.begin(), it));
}

const char* kTechLef = R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
MANUFACTURINGGRID 0.005 ;

SITE core_site
  CLASS CORE ;
  SIZE 0.200 BY 1.400 ;
END core_site

LAYER M1
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 0.200 ;
  WIDTH 0.100 ;
  SPACING 0.100 ;
  RESISTANCE RPERSQ 0.5 ;
  CAPACITANCE CPERSQDIST 0.0002 ;
END M1

LAYER V1
  TYPE CUT ;
END V1

LAYER M2
  TYPE ROUTING ;
  DIRECTION VERTICAL ;
  PITCH 0.200 ;
  WIDTH 0.100 ;
  SPACING 0.100 ;
  RESISTANCE RPERSQ 0.4 ;
  CAPACITANCE CPERSQDIST 0.0002 ;
END M2

LAYER V2
  TYPE CUT ;
END V2

LAYER M3
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 0.200 ;
  WIDTH 0.100 ;
  SPACING 0.100 ;
  RESISTANCE RPERSQ 0.3 ;
  CAPACITANCE CPERSQDIST 0.0002 ;
END M3

END LIBRARY
)LEF";

const char* kCellLef = R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;

MACRO BUFX1
  CLASS CORE ;
  ORIGIN 0 0 ;
  FOREIGN BUFX1 0 0 ;
  SIZE 0.400 BY 1.400 ;
  SYMMETRY X Y ;
  SITE core_site ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.050 0.400 0.150 0.600 ;
    END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.250 0.400 0.350 0.600 ;
    END
  END Y
END BUFX1

MACRO BUFX2
  CLASS CORE ;
  ORIGIN 0 0 ;
  FOREIGN BUFX2 0 0 ;
  SIZE 0.800 BY 1.400 ;
  SYMMETRY X Y ;
  SITE core_site ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.050 0.400 0.150 0.600 ;
    END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.650 0.400 0.750 0.600 ;
    END
  END Y
END BUFX2

MACRO INVX1
  CLASS CORE ;
  ORIGIN 0 0 ;
  FOREIGN INVX1 0 0 ;
  SIZE 0.400 BY 1.400 ;
  SYMMETRY X Y ;
  SITE core_site ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.050 0.400 0.150 0.600 ;
    END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.250 0.400 0.350 0.600 ;
    END
  END Y
END INVX1

MACRO DFFX1
  CLASS CORE ;
  ORIGIN 0 0 ;
  FOREIGN DFFX1 0 0 ;
  SIZE 1.000 BY 1.400 ;
  SYMMETRY X Y ;
  SITE core_site ;
  PIN CK
    DIRECTION INPUT ;
    USE CLOCK ;
    PORT
      LAYER M1 ;
        RECT 0.050 0.200 0.150 0.400 ;
    END
  END CK
  PIN D
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.050 0.800 0.150 1.000 ;
    END
  END D
  PIN Q
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.850 0.600 0.950 0.800 ;
    END
  END Q
END DFFX1

END LIBRARY
)LEF";

const char* kLib = R"LIB(library (stage1_test_lib) {
  delay_model : table_lookup;
  time_unit : "1ps";
  voltage_unit : "1V";
  current_unit : "1mA";
  pulling_resistance_unit : "1kohm";
  capacitive_load_unit (1, pf);
  leakage_power_unit : "1nW";
  nom_process : 1.0;
  nom_temperature : 25.0;
  nom_voltage : 0.7;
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
  lu_table_template (check_2x2) {
    variable_1 : related_pin_transition;
    variable_2 : constrained_pin_transition;
    index_1 ("10.0, 100.0");
    index_2 ("10.0, 100.0");
  }

  cell (BUFX1) {
    area : 0.56;
    cell_footprint : "buf";
    cell_leakage_power : 1.0;
    pin (A) {
      direction : input;
      capacitance : 0.002;
      max_transition : 500.0;
    }
    pin (Y) {
      direction : output;
      function : "A";
      max_capacitance : 0.500;
      max_transition : 500.0;
      timing () {
        related_pin : "A";
        timing_sense : positive_unate;
        timing_type : combinational;
        cell_rise (lut_2x2) { values ("15.0, 35.0", "25.0, 55.0"); }
        cell_fall (lut_2x2) { values ("14.0, 34.0", "24.0, 54.0"); }
        rise_transition (lut_2x2) { values ("12.0, 30.0", "20.0, 45.0"); }
        fall_transition (lut_2x2) { values ("11.0, 28.0", "19.0, 42.0"); }
      }
    }
  }

  cell (BUFX2) {
    area : 1.12;
    cell_footprint : "buf";
    cell_leakage_power : 2.0;
    pin (A) {
      direction : input;
      capacitance : 0.004;
      max_transition : 500.0;
    }
    pin (Y) {
      direction : output;
      function : "A";
      max_capacitance : 0.800;
      max_transition : 500.0;
      timing () {
        related_pin : "A";
        timing_sense : positive_unate;
        timing_type : combinational;
        cell_rise (lut_2x2) { values ("10.0, 22.0", "16.0, 32.0"); }
        cell_fall (lut_2x2) { values ("9.5, 21.0", "15.5, 31.0"); }
        rise_transition (lut_2x2) { values ("8.0, 18.0", "13.0, 26.0"); }
        fall_transition (lut_2x2) { values ("7.5, 17.0", "12.5, 25.0"); }
      }
    }
  }

  cell (INVX1) {
    area : 0.56;
    cell_footprint : "inv";
    cell_leakage_power : 0.8;
    pin (A) {
      direction : input;
      capacitance : 0.002;
      max_transition : 500.0;
    }
    pin (Y) {
      direction : output;
      function : "!A";
      max_capacitance : 0.500;
      max_transition : 500.0;
      timing () {
        related_pin : "A";
        timing_sense : negative_unate;
        timing_type : combinational;
        cell_rise (lut_2x2) { values ("12.0, 30.0", "20.0, 46.0"); }
        cell_fall (lut_2x2) { values ("11.0, 29.0", "19.0, 44.0"); }
        rise_transition (lut_2x2) { values ("10.0, 26.0", "18.0, 40.0"); }
        fall_transition (lut_2x2) { values ("9.5, 25.0", "17.0, 38.0"); }
      }
    }
  }

  cell (DFFX1) {
    area : 1.40;
    cell_footprint : "dff";
    cell_leakage_power : 3.0;
    ff (IQ, IQN) {
      next_state : "D";
      clocked_on : "CK";
    }
    pin (CK) {
      direction : input;
      clock : true;
      capacitance : 0.003;
      max_transition : 500.0;
    }
    pin (D) {
      direction : input;
      capacitance : 0.002;
      max_transition : 500.0;
      timing () {
        related_pin : "CK";
        timing_type : setup_rising;
        rise_constraint (check_2x2) { values ("10.0, 15.0", "12.0, 18.0"); }
        fall_constraint (check_2x2) { values ("10.0, 15.0", "12.0, 18.0"); }
      }
      timing () {
        related_pin : "CK";
        timing_type : hold_rising;
        rise_constraint (check_2x2) { values ("5.0, 6.0", "6.0, 8.0"); }
        fall_constraint (check_2x2) { values ("5.0, 6.0", "6.0, 8.0"); }
      }
    }
    pin (Q) {
      direction : output;
      function : "IQ";
      max_capacitance : 0.500;
      max_transition : 500.0;
      timing () {
        related_pin : "CK";
        timing_sense : non_unate;
        timing_type : rising_edge;
        cell_rise (lut_2x2) { values ("25.0, 45.0", "35.0, 60.0"); }
        cell_fall (lut_2x2) { values ("24.0, 44.0", "34.0, 58.0"); }
        rise_transition (lut_2x2) { values ("14.0, 32.0", "22.0, 48.0"); }
        fall_transition (lut_2x2) { values ("13.0, 30.0", "21.0, 46.0"); }
      }
    }
  }
}
)LIB";

const char* kDef = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN stage1_top ;
UNITS DISTANCE MICRONS 1000 ;

DIEAREA ( 0 0 ) ( 20000 14000 ) ;

ROW ROW_0 core_site 2000 2000 N DO 80 BY 1 STEP 200 0 ;
ROW ROW_1 core_site 2000 3400 FS DO 80 BY 1 STEP 200 0 ;
ROW ROW_2 core_site 2000 4800 N DO 80 BY 1 STEP 200 0 ;
ROW ROW_3 core_site 2000 6200 FS DO 80 BY 1 STEP 200 0 ;

COMPONENTS 6 ;
  - u_ff0 DFFX1 + PLACED ( 2400 2000 ) N ;
  - u_drv BUFX1 + PLACED ( 4400 2000 ) N ;
  - u_inv INVX1 + PLACED ( 6400 2000 ) N ;
  - u_ff1 DFFX1 + PLACED ( 10400 2000 ) N ;
  - u_ff2 DFFX1 + PLACED ( 12400 3400 ) FS ;
  - u_port_buf BUFX1 + PLACED ( 14400 2000 ) N ;
END COMPONENTS

PINS 3 ;
  - clk + NET clk + DIRECTION INPUT + USE CLOCK
    + LAYER M2 ( -50 0 ) ( 50 100 ) + FIXED ( 1000 2000 ) N ;
  - in0 + NET in0 + DIRECTION INPUT + USE SIGNAL
    + LAYER M2 ( -50 0 ) ( 50 100 ) + FIXED ( 1000 3400 ) N ;
  - out0 + NET out0 + DIRECTION OUTPUT + USE SIGNAL
    + LAYER M2 ( -50 0 ) ( 50 100 ) + FIXED ( 19000 2000 ) N ;
END PINS

NETS 6 ;
  - clk ( PIN clk ) ( u_ff0 CK ) ( u_ff1 CK ) ( u_ff2 CK ) + USE CLOCK ;
  - in0 ( PIN in0 ) ( u_ff0 D ) ;
  - n_q0 ( u_ff0 Q ) ( u_drv A ) ;
  - n_mid ( u_drv Y ) ( u_inv A ) ( u_ff2 D ) ;
  - n_inv ( u_inv Y ) ( u_ff1 D ) ( u_port_buf A ) ;
  - out0 ( u_port_buf Y ) ( PIN out0 ) ;
END NETS

END DESIGN
)DEF";

const char* kSdc = R"SDC(
create_clock -name core_clk -period 500.0 [get_ports clk]
set_input_delay 20.0 -clock core_clk [get_ports in0]
set_output_delay 30.0 -clock core_clk [get_ports out0]
set_load -rise 0.015 [get_ports out0]
set_load -fall 0.035 [get_ports out0]
set_max_transition 240.0 [current_design]
set_max_capacitance 0.180 [current_design]
)SDC";

}  // namespace

int main() {
  const fs::path work_dir =
      fs::temp_directory_path() / ("ecc_placeopt_stage1_mutations_" + std::to_string(::getpid()));
  fs::remove_all(work_dir);
  fs::create_directories(work_dir);

  try {
    const fs::path tech_lef = work_dir / "tech.lef";
    const fs::path cell_lef = work_dir / "cells.lef";
    const fs::path lib_path = work_dir / "cells.lib";
    const fs::path def_path = work_dir / "design.def";
    const fs::path sdc_path = work_dir / "design.sdc";
    write_text(tech_lef, kTechLef);
    write_text(cell_lef, kCellLef);
    write_text(lib_path, kLib);
    write_text(def_path, kDef);
    write_text(sdc_path, kSdc);

    check(ecc_placeopt_native::initConfig({}), "initConfig failed");
    check(ecc_placeopt_native::initTechLef(tech_lef), "initTechLef failed");
    check(ecc_placeopt_native::initLef({cell_lef}), "initLef failed");
    check(ecc_placeopt_native::readDef(def_path), "readDef failed");

    // 1. PlaceDB default export: clock nets included with unit weight + node_master_names populated.
    python_interface::PlaceDB db = ecc_placeopt_native::buildPlaceDB({});
    check(db.num_nodes == 9, "expected 6 movable cells + 3 IO pins");
    check(db.node_master_names.size() == 9, "node_master_names size mismatch");
    const int u_drv_id = find_index(db.node_names, "u_drv");
    const int u_inv_id = find_index(db.node_names, "u_inv");
    const int out0_node_id = find_index(db.node_names, "out0");
    check(db.node_master_names[u_drv_id] == "BUFX1", "u_drv master should be BUFX1");
    check(db.node_master_names[u_inv_id] == "INVX1", "u_inv master should be INVX1");
    check(db.node_master_names[out0_node_id].empty(), "IO port master should be empty");
    const int clk_net_id = find_index(db.net_names, "clk");
    check(std::find(db.clock_net_names.begin(), db.clock_net_names.end(), "clk") != db.clock_net_names.end(),
          "clk missing from clock_net_names");
    check(db.net_weights[clk_net_id] == 1.0f, "clock net should export with unit weight");

    // 2. PlaceDBTiming export: asymmetric out_rcaps/out_fcaps, SDC electrical limits, clock arc exclusion.
    ecc_placeopt_native::PlaceTimingInputs timing_in;
    timing_in.lib_paths = {lib_path};
    timing_in.sdc_path = sdc_path;
    timing_in.work_dir = work_dir / "sta_work";
    timing_in.timing_mode = "complete";
    ecc_placeopt_native::preparePlaceTiming(timing_in);
    const python_interface::PlaceDBTiming t_export = ecc_placeopt_native::buildPlaceDBTiming(db, /*model_only=*/false);
    check(t_export.out_rcaps.size() == t_export.end_points.size(), "out_rcaps size mismatch");
    check(t_export.out_fcaps.size() == t_export.end_points.size(), "out_fcaps size mismatch");
    bool found_asymmetric_out_cap = false;
    for (std::size_t i = 0; i < t_export.end_points.size(); ++i) {
      if (std::abs(t_export.out_rcaps[i] - 0.015) < 1e-6 && std::abs(t_export.out_fcaps[i] - 0.035) < 1e-6) {
        found_asymmetric_out_cap = true;
      }
    }
    check(found_asymmetric_out_cap, "expected asymmetric set_load -rise 0.015 / -fall 0.035 on out0 endpoint");
    check(t_export.net2driver_pin_map.at(clk_net_id) == -1, "clock net driver pin must be -1 in timing export");
    check(t_export.net_flat_arcs_start.at(clk_net_id + 1) == t_export.net_flat_arcs_start.at(clk_net_id),
          "clock net must be excluded from net_flat_arcs");
    for (double slew_lim : t_export.flat_lib_pin_slew_limit) {
      if (std::isfinite(slew_lim) && slew_lim > 0.0) {
        check(slew_lim <= 240.0 + 1e-6, "SDC set_max_transition 240.0 must tighten exported slew limit");
      }
    }
    for (double cap_lim : t_export.flat_lib_pin_cap_limit) {
      if (std::isfinite(cap_lim) && cap_lim > 0.0) {
        check(cap_lim <= 0.180 + 1e-6, "SDC set_max_capacitance 0.180 must tighten exported cap limit");
      }
    }

    // 3. MacroPlaceDB + PlaceDataCollection clock-net weight policy & fields.
    ecc_placeopt::PlaceOptConfig cfg = ecc_placeopt::parse_placeopt_config_json(
        {{"place_io_engine", "ecc"},
         {"dtype", "float32"},
         {"sizing_parameterization", "logits"},
         {"with_sta", 1},
         {"zero_clock_net_weight_flag", 1},
         {"ignore_net_degree", 100},
         {"ignore_net_weight", 10},
         {"max_net_weight", 100.0},
         {"target_density", 0.7},
         {"num_bins_x", 16},
         {"num_bins_y", 16},
         {"num_threads", 1},
         {"unit_pin_capacity", 10.0},
         {"pin_density", 0.0},
         {"risa_weights", 0},
         {"macro_halo_x", 0.0},
         {"macro_halo_y", 0.0},
         {"macro_pin_halo_x", 0.0},
         {"macro_pin_halo_y", 0.0},
         {"cell_padding_x", 0.0},
         {"bndry_padding_x", 0.0},
         {"bndry_padding_y", 0.0},
         {"shift_factor", {0.0, 0.0}},
         {"scale_factor", 0.0},
         {"route_info_input", ""},
         {"enable_fillers", 0}});
    ecc_placeopt::PlaceOptConfig cfg_orig = cfg;
    ecc_placeopt::MacroPlaceDB placedb;
    placedb.init_db(cfg, db, &t_export);
    check(placedb.node_master_names == db.node_master_names, "MacroPlaceDB node_master_names mismatch");
    check(placedb.timing.has_value(), "MacroPlaceDB timing missing");
    check(placedb.timing->out_rcaps.size() == static_cast<int64_t>(t_export.out_rcaps.size()), "MacroPlaceDB out_rcaps");
    check(placedb.timing->out_fcaps.size() == static_cast<int64_t>(t_export.out_fcaps.size()), "MacroPlaceDB out_fcaps");
    check(placedb.net_weights[clk_net_id] == 0.0f, "zero_clock_net_weight_flag=1 should zero clock net weight");
    {
      auto pos = torch::zeros({placedb.num_nodes() * 2}, torch::kFloat32);
      ecc_placeopt::PlaceDataCollection dc(pos, cfg, placedb, torch::kCPU);
      check(dc.conn.net_mask_ignore_large_degrees[clk_net_id].item<uint8_t>() == 0,
            "zero_clock_net_weight_flag=1 should mask out clock net in net_mask_ignore_large_degrees");
      check(dc.timing.out_rcaps.defined() && dc.timing.out_fcaps.defined(),
            "PlaceDataCollection should expose out_rcaps/out_fcaps");
    }
    cfg.geometry.zero_clock_net_weight_flag = false;
    placedb.apply_clock_net_weight_policy(cfg, /*restore_default_if_enabled=*/true);
    check(placedb.net_weights[clk_net_id] == 1.0f, "restore_default_if_enabled should restore clock weight to 1.0");

    // 4. writePlacementBack + syncPlacementFromIdb in-place coordinate refresh.
    const int movable_n = db.num_nodes - db.num_terminals - db.num_terminal_NIs;
    std::vector<float> new_x(db.node_x.begin(), db.node_x.begin() + movable_n);
    std::vector<float> new_y(db.node_y.begin(), db.node_y.begin() + movable_n);
    new_x[u_drv_id] = 5200.0f;
    new_y[u_drv_id] = 3400.0f;
    ecc_placeopt_native::writePlacementBack(new_x, new_y);
    ecc_placeopt_native::syncPlacementFromIdb(db);
    check(db.node_x[u_drv_id] == 5200 && db.node_y[u_drv_id] == 3400, "syncPlacementFromIdb failed to update coords");

    // 5. Mutable applySizing with in-place PlaceDB geometry sync (BUFX1 -> BUFX2 doubles width from 400 to 800 DBU).
    const int old_width = db.node_size_x[u_drv_id];
    const auto sz_sum = ecc_placeopt_native::applySizing(db, {u_drv_id}, {"BUFX2"});
    check(sz_sum.ok && sz_sum.accepted_count == 1, "applySizing failed: " + sz_sum.message);
    check(db.node_master_names[u_drv_id] == "BUFX2", "applySizing did not sync node_master_names");
    check(db.node_size_x[u_drv_id] == 800 && old_width == 400, "applySizing did not sync node_size_x");

    // 5b. Same-family applySizing (BUFX1 -> BUFX2, shared LogicExpression main_id) allows
    //     master-only incremental refresh, whereas genuine cross-family swap (BUFX2 -> INVX1)
    //     declines it.
    {
      ecc_placeopt_native::syncPlacementFromIdb(db);
      check(placedb.can_refresh_sizing_masters_in_place(cfg),
            "same-family master swap (BUFX1 -> BUFX2) with shared main_id should allow master-only refresh");
      const auto cross_sz = ecc_placeopt_native::applySizing(db, {u_drv_id}, {"INVX1"});
      check(cross_sz.ok && cross_sz.accepted_count == 1, "cross-family applySizing failed: " + cross_sz.message);
      ecc_placeopt_native::syncPlacementFromIdb(db);
      check(!placedb.can_refresh_sizing_masters_in_place(cfg),
            "cross-family master swap (BUFX2 -> INVX1) without shared main_id must decline master-only refresh");
      const auto restore_sz = ecc_placeopt_native::applySizing(db, {u_drv_id}, {"BUFX2"});
      check(restore_sz.ok && restore_sz.accepted_count == 1, "restore BUFX2 failed: " + restore_sz.message);
      ecc_placeopt_native::syncPlacementFromIdb(db);
    }

    // 6. Nested 2-level applyBufferActions on n_mid (u_drv/Y -> buf_lvl0 -> buf_lvl1 -> u_ff2/D).
    python_interface::BufferAction act0;
    act0.net_name = "n_mid";
    act0.driver_pin_name = "u_drv/Y";
    act0.load_pin_names = {"u_inv/A", "u_ff2/D"};
    act0.buffer_master_name = "BUFX1";
    act0.x = 6000;
    act0.y = 2000;
    act0.segment_tree_depth = 0;

    python_interface::BufferAction act1;
    act1.net_name = "n_mid";
    act1.driver_pin_name = "u_drv/Y";
    act1.load_pin_names = {"u_ff2/D"};
    act1.buffer_master_name = "BUFX1";
    act1.x = 8000;
    act1.y = 3400;
    act1.segment_tree_depth = 1;

    // Pass descendant before ancestor in vector to verify ancestor-first ordering by segment_tree_depth.
    const auto buf_sum = ecc_placeopt_native::applyBufferActions({act1, act0});
    check(buf_sum.ok && buf_sum.accepted_count == 2, "applyBufferActions failed: " + buf_sum.message);
    check(buf_sum.committed_buffer_instance_names.size() == 2, "expected 2 committed buffer names");

    // 7. applyBufferRemovals:
    //    (a) Reject inverter removal (INVX1 has function "!A").
    {
      python_interface::BufferRemovalAction bad_inv;
      bad_inv.instance_name = "u_inv";
      const auto inv_rem = ecc_placeopt_native::applyBufferRemovals({bad_inv});
      check(!inv_rem.ok && inv_rem.rejected_actions.size() == 1 &&
                inv_rem.rejected_actions[0].reason == "buffer removal requires a noninverting Liberty buffer",
            "inverter removal must be rejected by Liberty function check");
    }
    //    (b) Remove both inserted buffers (passing upstream first; topological sort removes downstream first).
    {
      std::vector<python_interface::BufferRemovalAction> rem_actions(2);
      rem_actions[0].instance_name = buf_sum.committed_buffer_instance_names[0];
      rem_actions[1].instance_name = buf_sum.committed_buffer_instance_names[1];
      const auto rem_sum = ecc_placeopt_native::applyBufferRemovals(rem_actions);
      check(rem_sum.ok && rem_sum.removed_count == 2, "nested buffer removal failed: " + rem_sum.message);
    }
    //    (c) OpenROAD IO-port net survivor rule: u_port_buf connects internal n_inv to primary output port net out0;
    //        out0 must survive and n_inv must be removed.
    {
      python_interface::BufferRemovalAction port_rem;
      port_rem.instance_name = "u_port_buf";
      const auto port_sum = ecc_placeopt_native::applyBufferRemovals({port_rem});
      check(port_sum.ok && port_sum.removed_count == 1, "port buffer removal failed: " + port_sum.message);
      check(port_sum.survivor_net_names.size() == 1 && port_sum.survivor_net_names[0] == "out0",
            "IO-port net out0 must be kept as survivor net");
      check(port_sum.removed_net_names.size() == 1 && port_sum.removed_net_names[0] == "n_inv",
            "internal net n_inv must be removed when merged into IO-port net out0");
    }

    // Verify rebuilt PlaceDB after removals is clean and consistent.
    const python_interface::PlaceDB db_after = ecc_placeopt_native::buildPlaceDB({});
    check(db_after.num_nodes == 8, "expected 8 nodes after removing u_port_buf");
    check(std::find(db_after.net_names.begin(), db_after.net_names.end(), "out0") != db_after.net_names.end(),
          "out0 net must remain in rebuilt PlaceDB");
    check(std::find(db_after.net_names.begin(), db_after.net_names.end(), "n_inv") == db_after.net_names.end(),
          "n_inv net must be absent in rebuilt PlaceDB");

    ecc_placeopt_native::resetData();
    fs::remove_all(work_dir);

    // 8. Intra-family master-only incremental MacroPlaceDB refresh parity (multi-VT naming X<drive>_<VT>).
    {
      const fs::path sz_dir = work_dir / "intra_family";
      fs::create_directories(sz_dir);
      const fs::path sz_tech_lef = sz_dir / "tech.lef";
      const fs::path sz_cell_lef = sz_dir / "cells.lef";
      const fs::path sz_lib = sz_dir / "cells.lib";
      const fs::path sz_def = sz_dir / "design.def";
      const fs::path sz_sdc = sz_dir / "design.sdc";
      write_text(sz_tech_lef, kTechLef);
      write_text(sz_sdc, kSdc);
      write_text(sz_cell_lef, R"LEF(VERSION 5.8 ;
NAMESCASESENSITIVE ON ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;

MACRO BUFX1_LVT
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 0.400 BY 1.400 ;
  SYMMETRY X Y ;
  SITE core_site ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.050 0.400 0.150 0.600 ;
    END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.250 0.400 0.350 0.600 ;
    END
  END Y
END BUFX1_LVT

MACRO BUFX2_RVT
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 0.800 BY 1.400 ;
  SYMMETRY X Y ;
  SITE core_site ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.050 0.400 0.150 0.600 ;
    END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.650 0.400 0.750 0.600 ;
    END
  END Y
END BUFX2_RVT

MACRO DFFX1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 1.000 BY 1.400 ;
  SYMMETRY X Y ;
  SITE core_site ;
  PIN CK
    DIRECTION INPUT ;
    USE CLOCK ;
    PORT
      LAYER M1 ;
        RECT 0.050 0.200 0.150 0.400 ;
    END
  END CK
  PIN D
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.050 0.800 0.150 1.000 ;
    END
  END D
  PIN Q
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.850 0.600 0.950 0.800 ;
    END
  END Q
END DFFX1

END LIBRARY
)LEF");
      write_text(sz_lib, R"LIB(library (intra_family_lib) {
  delay_model : table_lookup;
  time_unit : "1ps";
  voltage_unit : "1V";
  current_unit : "1mA";
  pulling_resistance_unit : "1kohm";
  capacitive_load_unit (1, pf);
  leakage_power_unit : "1nW";
  nom_process : 1.0;
  nom_temperature : 25.0;
  nom_voltage : 0.7;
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
  lu_table_template (check_2x2) {
    variable_1 : related_pin_transition;
    variable_2 : constrained_pin_transition;
    index_1 ("10.0, 100.0");
    index_2 ("10.0, 100.0");
  }
  cell (BUFX1_LVT) {
    area : 0.56;
    cell_leakage_power : 1.0;
    pin (A) { direction : input; capacitance : 0.002; max_transition : 500.0; }
    pin (Y) {
      direction : output; function : "A"; max_capacitance : 0.500; max_transition : 500.0;
      timing () {
        related_pin : "A"; timing_sense : positive_unate; timing_type : combinational;
        cell_rise (lut_2x2) { values ("15.0, 35.0", "25.0, 55.0"); }
        cell_fall (lut_2x2) { values ("14.0, 34.0", "24.0, 54.0"); }
        rise_transition (lut_2x2) { values ("12.0, 30.0", "20.0, 45.0"); }
        fall_transition (lut_2x2) { values ("11.0, 28.0", "19.0, 42.0"); }
      }
    }
  }
  cell (BUFX2_RVT) {
    area : 1.12;
    cell_leakage_power : 3.5;
    pin (A) { direction : input; capacitance : 0.004; max_transition : 500.0; }
    pin (Y) {
      direction : output; function : "A"; max_capacitance : 0.800; max_transition : 500.0;
      timing () {
        related_pin : "A"; timing_sense : positive_unate; timing_type : combinational;
        cell_rise (lut_2x2) { values ("10.0, 22.0", "16.0, 32.0"); }
        cell_fall (lut_2x2) { values ("9.5, 21.0", "15.5, 31.0"); }
        rise_transition (lut_2x2) { values ("8.0, 18.0", "13.0, 26.0"); }
        fall_transition (lut_2x2) { values ("7.5, 17.0", "12.5, 25.0"); }
      }
    }
  }
  cell (DFFX1) {
    area : 1.40;
    cell_leakage_power : 2.0;
    ff (IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin (CK) { direction : input; clock : true; capacitance : 0.003; max_transition : 500.0; }
    pin (D) {
      direction : input; capacitance : 0.002; max_transition : 500.0;
      timing () {
        related_pin : "CK"; timing_type : setup_rising;
        rise_constraint (check_2x2) { values ("5.0, 8.0", "7.0, 10.0"); }
        fall_constraint (check_2x2) { values ("5.0, 8.0", "7.0, 10.0"); }
      }
      timing () {
        related_pin : "CK"; timing_type : hold_rising;
        rise_constraint (check_2x2) { values ("2.0, 3.0", "2.5, 3.5"); }
        fall_constraint (check_2x2) { values ("2.0, 3.0", "2.5, 3.5"); }
      }
    }
    pin (Q) {
      direction : output; function : "IQ"; max_capacitance : 0.500; max_transition : 500.0;
      timing () {
        related_pin : "CK"; timing_sense : non_unate; timing_type : rising_edge;
        cell_rise (lut_2x2) { values ("20.0, 40.0", "30.0, 60.0"); }
        cell_fall (lut_2x2) { values ("19.0, 38.0", "29.0, 58.0"); }
        rise_transition (lut_2x2) { values ("14.0, 32.0", "22.0, 48.0"); }
        fall_transition (lut_2x2) { values ("13.0, 30.0", "21.0, 46.0"); }
      }
    }
  }
}
)LIB");
      write_text(sz_def, R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN intra_family_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 20000 14000 ) ;
ROW ROW_0 core_site 2000 2000 N DO 80 BY 1 STEP 200 0 ;
ROW ROW_1 core_site 2000 3400 FS DO 80 BY 1 STEP 200 0 ;
COMPONENTS 3 ;
  - u_ff0 DFFX1 + PLACED ( 2400 2000 ) N ;
  - u_buf BUFX1_LVT + PLACED ( 4400 2000 ) N ;
  - u_ff1 DFFX1 + PLACED ( 10400 2000 ) N ;
END COMPONENTS
PINS 3 ;
  - clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M2 ( -50 0 ) ( 50 100 ) + FIXED ( 1000 2000 ) N ;
  - in0 + NET in0 + DIRECTION INPUT + USE SIGNAL + LAYER M2 ( -50 0 ) ( 50 100 ) + FIXED ( 1000 3400 ) N ;
  - out0 + NET out0 + DIRECTION OUTPUT + USE SIGNAL + LAYER M2 ( -50 0 ) ( 50 100 ) + FIXED ( 19000 2000 ) N ;
END PINS
NETS 5 ;
  - clk ( PIN clk ) ( u_ff0 CK ) ( u_ff1 CK ) + USE CLOCK ;
  - in0 ( PIN in0 ) ( u_ff0 D ) ;
  - n_q0 ( u_ff0 Q ) ( u_buf A ) ;
  - n_buf ( u_buf Y ) ( u_ff1 D ) ;
  - out0 ( PIN out0 ) ( u_ff1 Q ) ;
END NETS
END DESIGN
)DEF");
      check(ecc_placeopt_native::initConfig({}), "intra initConfig failed");
      check(ecc_placeopt_native::initTechLef(sz_tech_lef), "intra initTechLef failed");
      check(ecc_placeopt_native::initLef({sz_cell_lef}), "intra initLef failed");
      check(ecc_placeopt_native::readDef(sz_def), "intra readDef failed");

      ecc_placeopt::PlaceOptConfig sz_cfg = ecc_placeopt::parse_placeopt_config_json(
          {{"place_io_engine", "ecc"}, {"dtype", "float32"}, {"sizing_parameterization", "logits"},
           {"with_sta", 1}, {"zero_clock_net_weight_flag", 1}, {"ignore_net_degree", 100},
           {"ignore_net_weight", 10}, {"max_net_weight", 100.0}, {"target_density", 0.7},
           {"num_bins_x", 16}, {"num_bins_y", 16}, {"num_threads", 1}, {"unit_pin_capacity", 10.0},
           {"pin_density", 0.0}, {"risa_weights", 0}, {"macro_halo_x", 0.0}, {"macro_halo_y", 0.0},
           {"macro_pin_halo_x", 0.0}, {"macro_pin_halo_y", 0.0}, {"cell_padding_x", 0.0},
           {"bndry_padding_x", 0.0}, {"bndry_padding_y", 0.0}, {"shift_factor", {0.0, 0.0}},
           {"scale_factor", 0.0}, {"route_info_input", ""}, {"enable_fillers", 0},
           {"design_inputs", {{"lib_paths", {sz_lib.string()}}, {"sdc_path", sz_sdc.string()},
                              {"work_dir", (sz_dir / "sta_work").string()}, {"timing_mode", "model_only"}}}});
      python_interface::PlaceDB sz_raw = ecc_placeopt_native::buildPlaceDB({.with_sta = true});
      const bool sz_model_only = ecc_placeopt::prepare_place_timing(sz_cfg);
      python_interface::PlaceDBTiming sz_t = ecc_placeopt_native::buildPlaceDBTiming(sz_raw, sz_model_only);
      const int u_buf_id = find_index(sz_raw.node_names, "u_buf");

      ecc_placeopt::PlaceOptConfig sz_cfg_orig = sz_cfg;
      ecc_placeopt::MacroPlaceDB inc_db;
      inc_db.init_db(sz_cfg, sz_raw, &sz_t);

      const auto s_res = ecc_placeopt_native::applySizing(sz_raw, {u_buf_id}, {"BUFX2_RVT"});
      check(s_res.ok && s_res.accepted_count == 1, "intra-family applySizing failed: " + s_res.message);
      ecc_placeopt_native::syncPlacementFromIdb(sz_raw);
      check(inc_db.can_refresh_sizing_masters_in_place(sz_cfg),
            "intra-family resizing must enable master-only incremental refresh");
      const auto inc_rep = inc_db.refresh_sizing_masters_in_place(sz_cfg, sz_raw);
      check(inc_rep.value("effective_rebuild_mode", "") == "master_only_incremental",
            "expected master_only_incremental mode");
      check(inc_rep.value("changed_instance_count", int64_t{0}) == 1,
            "expected changed_instance_count == 1");

      ecc_placeopt::PlaceOptConfig ref_cfg = sz_cfg_orig;
      const auto ref_raw = ecc_placeopt_native::buildPlaceDB({.with_sta = true});
      const bool ref_model_only = ecc_placeopt::prepare_place_timing(ref_cfg);
      const auto ref_t = ecc_placeopt_native::buildPlaceDBTiming(ref_raw, ref_model_only);
      ecc_placeopt::MacroPlaceDB ref_db;
      ref_db.init_db(ref_cfg, ref_raw, &ref_t);

      check(inc_db.node_master_names == ref_db.node_master_names, "parity: node_master_names");
      check(inc_db.node_x == ref_db.node_x, "parity: node_x");
      check(inc_db.node_y == ref_db.node_y, "parity: node_y");
      check(inc_db.node_size_x == ref_db.node_size_x, "parity: node_size_x");
      check(inc_db.node_size_y == ref_db.node_size_y, "parity: node_size_y");
      std::unordered_map<std::string, std::size_t> ref_pin_index;
      for (std::size_t i = 0; i < ref_db.pin_names.size(); ++i) ref_pin_index.emplace(ref_db.pin_names[i], i);
      check(inc_db.pin_names.size() == ref_db.pin_names.size(), "parity: pin_names size");
      for (std::size_t i = 0; i < inc_db.pin_names.size(); ++i) {
        const auto it = ref_pin_index.find(inc_db.pin_names[i]);
        check(it != ref_pin_index.end(), "parity: missing pin_name " + inc_db.pin_names[i]);
        const std::size_t r_idx = it->second;
        check(inc_db.pin_offset_x[i] == ref_db.pin_offset_x[r_idx], "parity: pin_offset_x for " + inc_db.pin_names[i]);
        check(inc_db.pin_offset_y[i] == ref_db.pin_offset_y[r_idx], "parity: pin_offset_y for " + inc_db.pin_names[i]);
        check(inc_db.timing->pin_2_libpin_offset.data[i] == ref_db.timing->pin_2_libpin_offset.data[r_idx],
              "parity: pin_2_libpin_offset for " + inc_db.pin_names[i]);
      }
      check(std::abs(inc_db.total_movable_node_area - ref_db.total_movable_node_area) <= 1e-6,
            "parity: total_movable_node_area");
      check(std::abs(inc_db.total_movable_cell_area - ref_db.total_movable_cell_area) <= 1e-6f,
            "parity: total_movable_cell_area");
      check(inc_db.timing->inst_cell_id.data == ref_db.timing->inst_cell_id.data, "parity: inst_cell_id");
      check(inc_db.timing->inst_libcell_offset.data == ref_db.timing->inst_libcell_offset.data,
            "parity: inst_libcell_offset");
      check(inc_db.timing->inst_size_init.data == ref_db.timing->inst_size_init.data, "parity: inst_size_init");
      check(inc_db.timing->inst_leakage_init.data == ref_db.timing->inst_leakage_init.data,
            "parity: inst_leakage_init");
      check(inc_db.timing->inst_vt_init.data == ref_db.timing->inst_vt_init.data, "parity: inst_vt_init");
      auto normalize_arc_rows = [](const ecc_placeopt::MacroPlaceDB& pdb,
                                   const ecc_placeopt::MacroPlaceDBTiming::I32& tbl) {
        using RowKey = std::tuple<std::string, std::string, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t>;
        std::vector<RowKey> keys;
        const int64_t cols = tbl.shape.size() == 2 ? tbl.shape[1] : 0;
        const int64_t rows = cols > 0 ? static_cast<int64_t>(tbl.data.size()) / cols : 0;
        for (int64_t r = 0; r < rows; ++r) {
          const int32_t* p = tbl.data.data() + r * cols;
          keys.emplace_back(pdb.pin_names.at(p[0]), pdb.pin_names.at(p[1]),
                            p[2], p[3], p[4], p[5], p[6], p[7]);
        }
        std::sort(keys.begin(), keys.end());
        return keys;
      };
      auto inc_arcs = normalize_arc_rows(inc_db, inc_db.timing->flat_inst_arcs_by_level);
      auto ref_arcs = normalize_arc_rows(ref_db, ref_db.timing->flat_inst_arcs_by_level);
      if (inc_arcs != ref_arcs) {
        std::fprintf(stderr, "arc count inc=%zu ref=%zu\n", inc_arcs.size(), ref_arcs.size());
        for (std::size_t i = 0; i < std::min(inc_arcs.size(), ref_arcs.size()); ++i) {
          const auto& a = inc_arcs[i];
          const auto& b = ref_arcs[i];
          if (a != b) {
            std::fprintf(stderr, "arc[%zu] inc=(%s,%s,%d,%d,%d,%d,%d,%d) ref=(%s,%s,%d,%d,%d,%d,%d,%d)\n",
                         i, std::get<0>(a).c_str(), std::get<1>(a).c_str(), std::get<2>(a), std::get<3>(a),
                         std::get<4>(a), std::get<5>(a), std::get<6>(a), std::get<7>(a),
                         std::get<0>(b).c_str(), std::get<1>(b).c_str(), std::get<2>(b), std::get<3>(b),
                         std::get<4>(b), std::get<5>(b), std::get<6>(b), std::get<7>(b));
          }
        }
      }
      check(inc_arcs == ref_arcs, "parity: flat_inst_arcs_by_level");
      check(normalize_arc_rows(inc_db, inc_db.timing->endpoints_constraint_arcs)
                == normalize_arc_rows(ref_db, ref_db.timing->endpoints_constraint_arcs),
            "parity: endpoints_constraint_arcs");
      check(normalize_arc_rows(inc_db, inc_db.timing->endpoints_timing_check_arcs)
                == normalize_arc_rows(ref_db, ref_db.timing->endpoints_timing_check_arcs),
            "parity: endpoints_timing_check_arcs");
      check(inc_db.timing->flat_libcell_width.data == ref_db.timing->flat_libcell_width.data,
            "parity: flat_libcell_width");
      check(inc_db.timing->flat_lib_pin_offset_x.data == ref_db.timing->flat_lib_pin_offset_x.data,
            "parity: flat_lib_pin_offset_x");

      // End-to-end TimingModel STA parity across incremental vs full rebuild.
      sz_cfg.io.result_dir = (sz_dir / "inc_sta").string();
      sz_cfg.io.base_design_name = "intra";
      ref_cfg.io.result_dir = (sz_dir / "ref_sta").string();
      ref_cfg.io.base_design_name = "intra";
      ecc_placeopt::TimingModel inc_tm(sz_cfg, inc_db);
      ecc_placeopt::TimingModel ref_tm(ref_cfg, ref_db);
      const auto inc_sta = inc_tm.evaluate_sta_record(inc_db);
      const auto ref_sta = ref_tm.evaluate_sta_record(ref_db);
      for (const char* k : {"wns", "tns", "slew_violation", "cap_violation", "leakage"}) {
        check(std::abs(inc_sta.at(k).get<double>() - ref_sta.at(k).get<double>()) <= 1e-6,
              std::string("parity: STA metric ") + k);
      }

      // Regression: size-only in-place iECO resize (mutating iDB directly without applySizing)
      // must keep rawdb masters, DBU sizes, and pin offsets in sync so downstream
      // refresh_sizing_masters_in_place preserves exact movable area and cell widths.
      {
        ecc_placeopt::flows::SizeOnlyRawdbUpdate upd;
        {
          ieco::EcoSession eco_sess;
          check(eco_sess.design().attachFromCurrentIdm(), "size_only_inplace attachFromCurrentIdm");
          auto& dv = eco_sess.design();
          const ieco::InstId buf_inst = dv.findInst("u_buf");
          const ieco::MasterId m_x1 = dv.findMaster("BUFX1_LVT");
          check(buf_inst != ieco::kInvalidId && m_x1 != ieco::kInvalidId,
                "size_only_inplace missing u_buf or BUFX1_LVT");
          check(dv.replaceMaster(buf_inst, m_x1), "size_only_inplace replaceMaster BUFX1_LVT");
          const auto msize = dv.masterSize(m_x1);
          const bool rot90 = ieco::isRightAngleOrient(dv.instOrient(buf_inst));
          upd = {u_buf_id, "BUFX1_LVT", rot90 ? msize.h : msize.w, rot90 ? msize.w : msize.h};
          eco_sess.flushAllAndDetach();
        }
        ecc_placeopt::flows::apply_size_only_rawdb_updates(sz_raw, {upd}, /*sync_from_idb=*/true);
        check(sz_raw.node_master_names[static_cast<std::size_t>(u_buf_id)] == "BUFX1_LVT",
              "size_only_inplace rawdb master name synced");
        check(sz_raw.node_size_x[static_cast<std::size_t>(u_buf_id)] == upd.width_dbu &&
                  sz_raw.node_size_y[static_cast<std::size_t>(u_buf_id)] == upd.height_dbu,
              "size_only_inplace rawdb DBU size synced");

        const auto inc_rep2 = inc_db.refresh_sizing_masters_in_place(sz_cfg, sz_raw);
        check(inc_rep2.value("changed_instance_count", int64_t{0}) == 1,
              "size_only_inplace refresh must detect changed_instance_count == 1");

        ecc_placeopt::PlaceOptConfig ref2_cfg = sz_cfg_orig;
        const auto ref2_raw = ecc_placeopt_native::buildPlaceDB({.with_sta = true});
        const bool ref2_model_only = ecc_placeopt::prepare_place_timing(ref2_cfg);
        const auto ref2_t = ecc_placeopt_native::buildPlaceDBTiming(ref2_raw, ref2_model_only);
        ecc_placeopt::MacroPlaceDB ref2_db;
        ref2_db.init_db(ref2_cfg, ref2_raw, &ref2_t);

        check(inc_db.node_master_names == ref2_db.node_master_names,
              "size_only_inplace parity: node_master_names");
        check(inc_db.node_size_x == ref2_db.node_size_x, "size_only_inplace parity: node_size_x");
        check(inc_db.node_size_y == ref2_db.node_size_y, "size_only_inplace parity: node_size_y");
        check(std::abs(inc_db.total_movable_node_area - ref2_db.total_movable_node_area) <= 1e-6,
              "size_only_inplace parity: total_movable_node_area must match exact GP area");

        // Restore u_buf back to BUFX2_RVT so subsequent sub-tests see the expected baseline.
        const auto restore_res = ecc_placeopt_native::applySizing(sz_raw, {u_buf_id}, {"BUFX2_RVT"});
        check(restore_res.ok && restore_res.accepted_count == 1, "restore BUFX2_RVT failed");
        ecc_placeopt_native::syncPlacementFromIdb(sz_raw);
        (void)inc_db.refresh_sizing_masters_in_place(sz_cfg, sz_raw);
      }

      // End-to-end carrier_incremental refresh parity (simultaneous sizing + buffer commit)
      // through flows::refresh_from_ecc_backend vs fresh iSTA preparePlaceTiming + buildPlaceDBTiming.
      {
        ecc_placeopt::PlacementEngine eng(ref_cfg);
        eng.rawdb = ref_raw;
        eng.rawdb_timing = ref_t;
        eng.placedb.init_db(eng.cfg, eng.rawdb, &*eng.rawdb_timing);

        const int eng_buf_id = find_index(eng.rawdb.node_names, "u_buf");
        const auto s2 = ecc_placeopt_native::applySizing(eng.rawdb, {eng_buf_id}, {"BUFX1_LVT"});
        check(s2.ok && s2.accepted_count == 1, "carrier_incremental applySizing failed: " + s2.message);
        python_interface::BufferAction b_act;
        b_act.action_kind = "buffer_insert";
        b_act.net_name = "n_buf";
        b_act.driver_pin_name = "u_buf/Y";
        b_act.load_pin_names = {"u_ff1/D"};
        b_act.buffer_master_name = "BUFX2_RVT";
        b_act.x = 7400;
        b_act.y = 2000;
        const auto b_res = ecc_placeopt_native::applyBufferActions({b_act});
        check(b_res.ok && b_res.accepted_count == 1, "carrier_incremental applyBufferActions failed: " + b_res.message);

        const auto refresh_rep = ecc_placeopt::flows::refresh_from_ecc_backend(
            eng, /*sizing_promoted=*/true, /*buffer_commit_promoted=*/true);
        check(refresh_rep.value("status", "") == "ok", "native refresh status");
        const std::string rm = refresh_rep.value("refresh_mode", "");
        check(rm == "full_rebuild" || rm == "carrier_incremental",
              "expected full_rebuild or carrier_incremental refresh_mode, got " + rm);

        ecc_placeopt::PlaceOptConfig full_cfg = sz_cfg_orig;
        full_cfg.io.result_dir = (sz_dir / "carrier_ref_sta").string();
        full_cfg.io.base_design_name = "intra";
        const bool full_model_only = ecc_placeopt::prepare_place_timing(full_cfg);
        const auto full_raw = ecc_placeopt_native::buildPlaceDB({.with_sta = true});
        const auto full_t = ecc_placeopt_native::buildPlaceDBTiming(full_raw, full_model_only);
        ecc_placeopt::MacroPlaceDB full_db;
        full_db.init_db(full_cfg, full_raw, &full_t);

        check(eng.placedb.node_names == full_db.node_names, "carrier parity: node_names");
        check(eng.placedb.node_master_names == full_db.node_master_names, "carrier parity: node_master_names");
        check(eng.placedb.pin_names == full_db.pin_names, "carrier parity: pin_names");
        check(eng.placedb.net_names == full_db.net_names, "carrier parity: net_names");
        check(normalize_arc_rows(eng.placedb, eng.placedb.timing->flat_inst_arcs_by_level)
                  == normalize_arc_rows(full_db, full_db.timing->flat_inst_arcs_by_level),
              "carrier parity: flat_inst_arcs_by_level");
        check(normalize_arc_rows(eng.placedb, eng.placedb.timing->endpoints_constraint_arcs)
                  == normalize_arc_rows(full_db, full_db.timing->endpoints_constraint_arcs),
              "carrier parity: endpoints_constraint_arcs");
        check(normalize_arc_rows(eng.placedb, eng.placedb.timing->endpoints_timing_check_arcs)
                  == normalize_arc_rows(full_db, full_db.timing->endpoints_timing_check_arcs),
              "carrier parity: endpoints_timing_check_arcs");

        eng.cfg.io.result_dir = (sz_dir / "carrier_inc_sta").string();
        eng.cfg.io.base_design_name = "intra";
        ecc_placeopt::TimingModel c_inc_tm(eng.cfg, eng.placedb);
        ecc_placeopt::TimingModel c_ref_tm(full_cfg, full_db);
        const auto c_inc_sta = c_inc_tm.evaluate_sta_record(eng.placedb);
        const auto c_ref_sta = c_ref_tm.evaluate_sta_record(full_db);
        for (const char* k : {"wns", "tns", "slew_violation", "cap_violation", "leakage"}) {
          check(std::abs(c_inc_sta.at(k).get<double>() - c_ref_sta.at(k).get<double>()) <= 1e-6,
                std::string("carrier parity: STA metric ") + k);
        }
      }

      // Regression: setup/hold check-arc signature disambiguation in map_liberty_arc_transition_indices
      // and endpoints_timing_check_arcs synchronization in sync_timing_arc_lut_rows.
      {
        const std::vector<int32_t> arc_starts{0, 2, 4};
        const std::vector<int32_t> flat_info{
            0, 1, 0, 0, 0, 1,
            0, 1, 0, 1, 0, 1,
            0, 1, 1, 0, 0, 1,
            0, 1, 1, 1, 0, 1,
        };
        const std::vector<int32_t> check_types{1, 2, 2, 1};
        auto [mapped, collapsed] = ecc_placeopt::map_liberty_arc_transition_indices<int32_t>(
            0, 1, arc_starts.data(), 2, flat_info.data(), 6, check_types.data(),
            static_cast<int64_t>(check_types.size()));
        check(collapsed == 0 && mapped == std::vector<int64_t>({3, 2}),
              "map_liberty_arc_transition_indices swapped setup/hold arcs");

        ecc_placeopt::PlaceDataCollection d(
            torch::zeros({2 * inc_db.num_nodes()}, torch::kFloat32), sz_cfg, inc_db, torch::kCPU);
        d.conn.pin2node_map = torch::tensor({0, 0}, torch::kLong);
        d.sizing.inst_cell_id = torch::tensor({1}, torch::kLong);
        d.sizing.cell_id_2_arc_id_start = torch::tensor({0, 2, 4}, torch::kLong);
        d.sizing.flat_libarc_info = torch::tensor(flat_info, torch::kLong).reshape({4, 6});
        d.timing.flat_libarc_check_types = torch::tensor(check_types, torch::kLong);
        d.timing.flat_inst_arcs_by_level = torch::empty({0, 8}, torch::kLong);
        d.timing.endpoints_constraint_arcs = torch::empty({0, 8}, torch::kLong);
        d.timing.endpoints_timing_check_arcs = torch::tensor(
            std::vector<int32_t>{0, 1, 0, 0, 0, 1, 1, 0,
                                 0, 1, 0, 1, 0, 1, 2, 1},
            torch::kLong).reshape({2, 8});
        ecc_placeopt::ops::RuntimeArcCache arc_cache;
        const auto rep = ecc_placeopt::ops::sync_timing_arc_lut_rows(
            d, torch::tensor({0}, torch::kLong), arc_cache);
        check(rep.at("tables").at("endpoints_timing_check_arcs").at("updated_row_count").get<int64_t>() == 2,
              "sync_timing_arc_lut_rows did not update endpoints_timing_check_arcs");
        check(d.timing.endpoints_timing_check_arcs.index({0, 3}).item<int64_t>() == 3
                  && d.timing.endpoints_timing_check_arcs.index({0, 7}).item<int64_t>() == 1
                  && d.timing.endpoints_timing_check_arcs.index({1, 3}).item<int64_t>() == 2
                  && d.timing.endpoints_timing_check_arcs.index({1, 7}).item<int64_t>() == 0,
              "sync_timing_arc_lut_rows remapped setup/hold check arcs incorrectly");
      }

      ecc_placeopt_native::resetData();
      fs::remove_all(sz_dir);
    }

    // 9. Stage 4 in-memory Xplace adapter & master/coordinate sync parity vs DEF parsing.
    {
      const fs::path xp_dir = work_dir / "xplace_parity";
      fs::create_directories(xp_dir);
      const fs::path xp_tech = xp_dir / "tech.lef";
      const fs::path xp_cell = xp_dir / "cell.lef";
      const fs::path xp_def = xp_dir / "design.def";
      const fs::path xp_saved_def = xp_dir / "saved_after.def";
      write_text(xp_tech, kTechLef);
      write_text(xp_cell, R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
MACRO BUFX1
  CLASS CORE ;
  ORIGIN 0 0 ;
  FOREIGN BUFX1 0 0 ;
  SIZE 0.400 BY 1.400 ;
  SYMMETRY X Y ;
  SITE core_site ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.050 0.400 0.150 0.600 ;
    END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.250 0.400 0.350 0.600 ;
    END
  END Y
END BUFX1
MACRO BUFX2
  CLASS CORE ;
  ORIGIN 0 0 ;
  FOREIGN BUFX2 0 0 ;
  SIZE 0.800 BY 1.400 ;
  SYMMETRY X Y ;
  SITE core_site ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.080 0.400 0.180 0.600 ;
    END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.650 0.400 0.750 0.600 ;
    END
  END Y
END BUFX2
MACRO DFFX1
  CLASS CORE ;
  ORIGIN 0 0 ;
  FOREIGN DFFX1 0 0 ;
  SIZE 1.000 BY 1.400 ;
  SYMMETRY X Y ;
  SITE core_site ;
  PIN CK
    DIRECTION INPUT ;
    USE CLOCK ;
    PORT
      LAYER M1 ;
        RECT 0.050 0.200 0.150 0.400 ;
    END
  END CK
  PIN D
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.050 0.800 0.150 1.000 ;
    END
  END D
  PIN Q
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT
      LAYER M1 ;
        RECT 0.850 0.600 0.950 0.800 ;
    END
  END Q
END DFFX1
END LIBRARY
)LEF");
      write_text(xp_def, R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN xplace_parity_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 20000 14000 ) ;
ROW ROW_0 core_site 2000 2000 N DO 80 BY 1 STEP 200 0 ;
ROW ROW_1 core_site 2000 3400 FS DO 80 BY 1 STEP 200 0 ;
TRACKS X 100 DO 99 STEP 200 LAYER M2 ;
TRACKS Y 100 DO 69 STEP 200 LAYER M1 M3 ;
GCELLGRID X 0 DO 11 STEP 2000 ;
GCELLGRID Y 0 DO 8 STEP 2000 ;
COMPONENTS 3 ;
  - u_ff0 DFFX1 + PLACED ( 2400 2000 ) N ;
  - u_buf BUFX1 + PLACED ( 6000 2000 ) N ;
  - u_ff1 DFFX1 + PLACED ( 14000 3400 ) FS ;
END COMPONENTS
PINS 3 ;
  - clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M2 ( -50 0 ) ( 50 100 ) + FIXED ( 1000 2000 ) N ;
  - in0 + NET in0 + DIRECTION INPUT + USE SIGNAL + LAYER M2 ( -50 0 ) ( 50 100 ) + FIXED ( 1000 3400 ) N ;
  - out0 + NET out0 + DIRECTION OUTPUT + USE SIGNAL + LAYER M2 ( -50 0 ) ( 50 100 ) + FIXED ( 19000 3400 ) N ;
END PINS
SPECIALNETS 2 ;
  - VDD ( * VDD ) + USE POWER + ROUTED M1 200 + SHAPE FOLLOWPIN ( 2000 3400 ) ( 18000 * ) ;
  - VSS ( * VSS ) + USE GROUND + ROUTED M1 200 + SHAPE FOLLOWPIN ( 2000 2000 ) ( 18000 * ) ;
END SPECIALNETS
NETS 5 ;
  - clk ( PIN clk ) ( u_ff0 CK ) ( u_ff1 CK ) + USE CLOCK ;
  - in0 ( PIN in0 ) ( u_ff0 D ) ;
  - n_q0 ( u_ff0 Q ) ( u_buf A ) ;
  - n_buf ( u_buf Y ) ( u_ff1 D ) ;
  - out0 ( PIN out0 ) ( u_ff1 Q ) ;
END NETS
END DESIGN
)DEF");
      check(ecc_placeopt_native::initConfig({}), "xp initConfig failed");
      check(ecc_placeopt_native::initTechLef(xp_tech), "xp initTechLef failed");
      check(ecc_placeopt_native::initLef({xp_cell}), "xp initLef failed");
      check(ecc_placeopt_native::readDef(xp_def), "xp readDef failed");

      const fs::path lut_dir = ecc_placeopt::xplace_flute_lut_dir();
      ecc_placeopt::ops::XplaceRouteRequest req;
      req.lefs = {xp_tech.string(), xp_cell.string()};
      req.def_path = xp_def.string();
      req.powv_path = (lut_dir / "POWV9.dat").string();
      req.post_path = (lut_dir / "POST9.dat").string();
      req.threads = 1;
      req.route_xsize = 10;
      req.route_ysize = 7;
      req.rrr_iters = 0;
      req.backend = "cpu_pr_mt";
      req.clock_net_names = {"clk"};
      req.include_route_entries = true;
      req.include_timing_route_pack = true;

      auto ref_before = ecc_placeopt::ops::run_xplace_gpugr(req);
      ecc_placeopt::ops::XplaceParserCache cache;
      auto mem_before = cache.sync_from_idb_and_route(req);
      check(cache.has_cached_state(), "XplaceParserCache should populate cached state");
      check(mem_before.num_ovfl_nets == ref_before.num_ovfl_nets, "in-memory parity before: num_ovfl_nets");
      check(std::abs(mem_before.gr_wirelength - ref_before.gr_wirelength) <= 1e-6, "in-memory parity before: gr_wirelength");
      check(std::abs(mem_before.gr_num_vias - ref_before.gr_num_vias) <= 1e-6, "in-memory parity before: gr_num_vias");
      check(torch::allclose(mem_before.maps.capacity_map, ref_before.maps.capacity_map), "in-memory parity before: capacity_map");
      check(torch::allclose(mem_before.maps.wire_demand_map, ref_before.maps.wire_demand_map), "in-memory parity before: wire_demand_map");
      check(mem_before.timing_route_pack->pin_names == ref_before.timing_route_pack->pin_names, "in-memory parity before: pin_names");
      check(mem_before.timing_route_pack->pin_x_dbu == ref_before.timing_route_pack->pin_x_dbu, "in-memory parity before: pin_x_dbu");
      check(mem_before.timing_route_pack->pin_y_dbu == ref_before.timing_route_pack->pin_y_dbu, "in-memory parity before: pin_y_dbu");

      ecc_placeopt::ops::XplaceParserCache lshape_cache;
      python_interface::PlaceDB xp_pdb = ecc_placeopt_native::buildPlaceDB({.with_sta = false});
      const int movable_n = xp_pdb.num_nodes - xp_pdb.num_terminals - xp_pdb.num_terminal_NIs;
      std::vector<std::string> xp_movable_names(xp_pdb.node_names.begin(), xp_pdb.node_names.begin() + movable_n);
      auto xp_lpos = torch::empty({movable_n, 2}, torch::kFloat32);
      for (int i = 0; i < movable_n; ++i) {
        xp_lpos[i][0] = xp_pdb.node_x[i];
        xp_lpos[i][1] = xp_pdb.node_y[i];
      }
      (void)lshape_cache.run_from_idb(req, xp_movable_names, xp_lpos);
      check(lshape_cache.would_hit(xp_movable_names), "L-shape XplaceParserCache should hit when iDB is unchanged");

      // Mutate master (u_buf -> BUFX2) and movable coordinate in live iDB, then verify:
      // 1) L-shape would_hit() invalidates despite identical node_names;
      // 2) incremental sync_from_idb_and_route matches saveDef + run_xplace_gpugr!
      const int xp_buf_id = find_index(xp_pdb.node_names, "u_buf");
      const auto xp_sres = ecc_placeopt_native::applySizing(xp_pdb, {xp_buf_id}, {"BUFX2"});
      check(xp_sres.ok && xp_sres.accepted_count == 1, "xp applySizing failed");
      check(!lshape_cache.would_hit(xp_movable_names),
            "L-shape XplaceParserCache must invalidate when iDB master changes even with identical node_names");
      std::vector<float> new_x(xp_pdb.node_x.begin(), xp_pdb.node_x.begin() + movable_n);
      std::vector<float> new_y(xp_pdb.node_y.begin(), xp_pdb.node_y.begin() + movable_n);
      new_x[xp_buf_id] = 8800.0f;
      new_y[xp_buf_id] = 3400.0f;
      ecc_placeopt_native::writePlacementBack(new_x, new_y);
      check(ecc_placeopt_native::saveDef(xp_saved_def), "xp saveDef failed");

      ecc_placeopt::ops::XplaceRouteRequest ref_after_req = req;
      ref_after_req.def_path = xp_saved_def.string();
      auto ref_after = ecc_placeopt::ops::run_xplace_gpugr(ref_after_req);
      auto mem_after = cache.sync_from_idb_and_route(req);
      check(mem_after.num_ovfl_nets == ref_after.num_ovfl_nets, "in-memory parity after: num_ovfl_nets");
      check(std::abs(mem_after.gr_wirelength - ref_after.gr_wirelength) <= 1e-6, "in-memory parity after: gr_wirelength");
      check(std::abs(mem_after.gr_num_vias - ref_after.gr_num_vias) <= 1e-6, "in-memory parity after: gr_num_vias");
      check(torch::allclose(mem_after.maps.capacity_map, ref_after.maps.capacity_map), "in-memory parity after: capacity_map");
      check(torch::allclose(mem_after.maps.wire_demand_map, ref_after.maps.wire_demand_map), "in-memory parity after: wire_demand_map");
      auto normalize_pins = [](const ecc_placeopt::ops::XplaceTimingRoutePack& pack) {
        std::vector<std::tuple<std::string, int, int>> out;
        out.reserve(pack.pin_names.size());
        for (size_t i = 0; i < pack.pin_names.size(); ++i) {
          out.emplace_back(pack.pin_names[i], pack.pin_x_dbu.at(i), pack.pin_y_dbu.at(i));
        }
        std::sort(out.begin(), out.end());
        return out;
      };
      check(normalize_pins(*mem_after.timing_route_pack) == normalize_pins(*ref_after.timing_route_pack),
            "in-memory parity after: sorted (pin_name, pin_x_dbu, pin_y_dbu)");
      ecc_placeopt_native::resetData();
      fs::remove_all(xp_dir);
    }
    fs::remove_all(work_dir);
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "%s\n", ex.what());
    ecc_placeopt_native::resetData();
    fs::remove_all(work_dir);
    return 1;
  }
}
