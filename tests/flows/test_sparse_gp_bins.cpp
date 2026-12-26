#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/non_linear_place.h>

#include "PlaceoptSession.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace ecc_placeopt;
namespace fs = std::filesystem;

namespace {

void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("FAIL: " + msg);
}

void test_compute_auto_bin_counts() {
  // 1. Degenerate / zero-cell guard
  {
    const auto [bx, by] = MacroPlaceDB::compute_auto_bin_counts(0.0, 0, 0.85, 500.0, 500.0);
    check(bx == 4 && by == 4, "zero-cell fallback must be 4x4");
  }

  // 2. Sparse macro-dominated top-level design (187 tiny glue cells in 528x529 um core, util ~0.25%)
  //    Previously exploded to 256x256 (350 bins/cell); sparse cap selects 64x64.
  {
    const auto [bx, by] = MacroPlaceDB::compute_auto_bin_counts(650.0, 187, 0.85, 527.8, 529.2);
    check(bx == 64 && by == 64,
          "sparse 187-cell macro top must cap bins at 64x64, got " + std::to_string(bx) + "x" + std::to_string(by));
  }

  // 3. Extreme tiny glue wrapper (20 cells in 1000x1000 um die)
  {
    const auto [bx, by] = MacroPlaceDB::compute_auto_bin_counts(70.0, 20, 0.85, 1000.0, 1000.0);
    check(bx == 16 && by == 16,
          "tiny 20-cell wrapper must select 16x16, got " + std::to_string(bx) + "x" + std::to_string(by));
  }

  // 4. Rectangular sparse die (4:1 aspect ratio, 187 cells) preserves aspect ratio under cap
  {
    const auto [bx, by] = MacroPlaceDB::compute_auto_bin_counts(650.0, 187, 0.85, 1000.0, 250.0);
    check(bx == 128 && by == 32,
          "rectangular 4:1 sparse die must select 128x32, got " + std::to_string(bx) + "x" + std::to_string(by));
  }

  // 5. Normal & dense standard-cell blocks remain bit-identical to classic ePlace formula
  {
    const auto [b1x, b1y] = MacroPlaceDB::compute_auto_bin_counts(1400.0, 400, 0.85, 53.0, 53.0);
    check(b1x == 16 && b1y == 16, "400-cell 50%-util block must stay 16x16");

    const auto [b2x, b2y] = MacroPlaceDB::compute_auto_bin_counts(42000.0, 12000, 0.85, 245.0, 245.0);
    check(b2x == 64 && b2y == 64, "12k-cell 70%-util block must stay 64x64");

    const auto [b3x, b3y] = MacroPlaceDB::compute_auto_bin_counts(42000.0, 12000, 0.92, 214.0, 214.0);
    check(b3x == 64 && b3y == 64, "12k-cell 92%-util dense block must stay 64x64");

    const auto [b4x, b4y] = MacroPlaceDB::compute_auto_bin_counts(280000.0, 80000, 0.85, 683.0, 683.0);
    check(b4x == 256 && b4y == 256, "80k-cell 60%-util block must stay 256x256");

    const auto [b5x, b5y] = MacroPlaceDB::compute_auto_bin_counts(875000.0, 250000, 0.85, 1118.0, 1118.0);
    check(b5x == 512 && b5y == 512, "250k-cell 70%-util block must stay 512x512");
  }
}

void test_sparse_macro_top_gp_converges() {
  // Synthetic macro-dominated sparse top: 200x200 um core, 1 large fixed macro
  // occupying ~40% of the core, a full top-row fixed boundary strip, and 40 tiny
  // movable glue/tie cells pulled directly onto the top boundary by external IO pins.
  const fs::path work = fs::temp_directory_path() / "ecc_test_sparse_gp_bins";
  fs::remove_all(work);
  fs::create_directories(work);

  const fs::path tech_lef = work / "tech.lef";
  const fs::path cell_lef = work / "cells.lef";
  const fs::path def_file = work / "top.def";
  const fs::path db_json = work / "db.json";

  {
    std::ofstream ofs(tech_lef);
    ofs << "VERSION 5.8 ;\n"
        << "BUSBITCHARS \"[]\" ;\n"
        << "DIVIDERCHAR \"/\" ;\n"
        << "UNITS DATABASE MICRONS 1000 ; END UNITS\n"
        << "SITE CORE CLASS CORE ; SYMMETRY Y ; SIZE 0.2 BY 2.0 ; END CORE\n"
        << "LAYER M1 TYPE ROUTING ; DIRECTION HORIZONTAL ; PITCH 0.4 ; WIDTH 0.2 ; END M1\n"
        << "LAYER M2 TYPE ROUTING ; DIRECTION VERTICAL ; PITCH 0.4 ; WIDTH 0.2 ; END M2\n"
        << "END LIBRARY\n";
  }
  {
    std::ofstream ofs(cell_lef);
    ofs << "VERSION 5.8 ;\n"
        << "MACRO TIE1 CLASS CORE ; SIZE 0.6 BY 2.0 ; SITE CORE ;\n"
        << "  PIN Z DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 0.1 0.5 0.5 1.5 ; END END Z\n"
        << "END TIE1\n"
        << "MACRO BUF8 CLASS CORE ; SIZE 6.0 BY 2.0 ; SITE CORE ;\n"
        << "  PIN A DIRECTION INPUT ; PORT LAYER M1 ; RECT 0.2 0.5 0.6 1.5 ; END END A\n"
        << "  PIN Y DIRECTION OUTPUT ; PORT LAYER M1 ; RECT 5.4 0.5 5.8 1.5 ; END END Y\n"
        << "END BUF8\n"
        << "MACRO ENDCAP CLASS CORE ; SIZE 10.0 BY 2.0 ; SITE CORE ;\n"
        << "END ENDCAP\n"
        << "MACRO BIGBLK CLASS BLOCK ; SIZE 120.0 BY 120.0 ;\n"
        << "  PIN P0 DIRECTION INPUT ; PORT LAYER M2 ; RECT 10.0 118.0 12.0 120.0 ; END END P0\n"
        << "  PIN P1 DIRECTION OUTPUT ; PORT LAYER M2 ; RECT 100.0 118.0 102.0 120.0 ; END END P1\n"
        << "END BIGBLK\n"
        << "END LIBRARY\n";
  }
  {
    // Core: 0..200000 x 0..200000 (100 rows of height 2000, width 200000 = 1000 sites)
    // Fixed macro BIGBLK at (20000, 20000) - (140000, 140000)
    // Fixed top-row ENDCAP strip covering the entire top row y = 198000 (20 x 10000)
    // 30 TIE1 cells + 10 BUF8 cells = 40 movable cells (area = 30*1.2 + 10*12 = 156 um^2, util = 0.6%!)
    std::ofstream ofs(def_file);
    ofs << "VERSION 5.8 ;\n"
        << "DESIGN sparse_top ;\n"
        << "UNITS DISTANCE MICRONS 1000 ;\n"
        << "DIEAREA ( 0 0 ) ( 200000 220000 ) ;\n";
    for (int r = 0; r < 100; ++r) {
      ofs << "ROW ROW_" << r << " CORE 0 " << (r * 2000) << " N DO 1000 BY 1 STEP 200 0 ;\n";
    }
    const int num_endcaps = 20;
    const int num_ties = 30;
    const int num_bufs = 10;
    ofs << "COMPONENTS " << (1 + num_endcaps + num_ties + num_bufs) << " ;\n";
    ofs << "  - u_blk BIGBLK + FIXED ( 20000 20000 ) N ;\n";
    for (int i = 0; i < num_endcaps; ++i) {
      ofs << "  - u_cap_" << i << " ENDCAP + FIXED ( " << (i * 10000) << " 198000 ) N ;\n";
    }
    for (int i = 0; i < num_ties; ++i) {
      ofs << "  - u_tie_" << i << " TIE1 + PLACED ( 100000 100000 ) N ;\n";
    }
    for (int i = 0; i < num_bufs; ++i) {
      ofs << "  - u_buf_" << i << " BUF8 + PLACED ( 100000 100000 ) N ;\n";
    }
    ofs << "END COMPONENTS\n";
    ofs << "PINS " << (num_ties + 1) << " ;\n";
    for (int i = 0; i < num_ties; ++i) {
      // Cluster 6 tie pins at each of 5 external IO locations above the top boundary
      const int io_x = 30000 + (i / 6) * 35000;
      ofs << "  - io_tie_" << i << " + NET n_tie_" << i
          << " + DIRECTION OUTPUT + LAYER M2 ( 0 0 ) ( 200 200 ) + FIXED ( " << io_x << " 215000 ) N ;\n";
    }
    ofs << "  - io_out + NET n_out + DIRECTION OUTPUT + LAYER M2 ( 0 0 ) ( 200 200 ) + FIXED ( 195000 190000 ) N ;\n";
    ofs << "END PINS\n";
    ofs << "NETS " << (num_ties + num_bufs + 1) << " ;\n";
    for (int i = 0; i < num_ties; ++i) {
      ofs << "  - n_tie_" << i << " ( u_tie_" << i << " Z ) ( PIN io_tie_" << i << " ) ;\n";
    }
    ofs << "  - n_chain_0 ( u_blk P1 ) ( u_buf_0 A ) ;\n";
    for (int i = 1; i < num_bufs; ++i) {
      ofs << "  - n_chain_" << i << " ( u_buf_" << (i - 1) << " Y ) ( u_buf_" << i << " A ) ;\n";
    }
    ofs << "  - n_out ( u_buf_" << (num_bufs - 1) << " Y ) ( PIN io_out ) ;\n";
    ofs << "END NETS\n";
    ofs << "END DESIGN\n";
  }
  {
    std::ofstream ofs(db_json);
    ofs << "{\"INPUT\":{\"tech_lef_path\":\"" << tech_lef.string()
        << "\",\"lef_paths\":[\"" << cell_lef.string()
        << "\"],\"def_path\":\"" << def_file.string() << "\"}}";
  }

  check(ecc_placeopt_native::initConfig({db_json, "", ""}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(tech_lef), "initTechLef failed");
  check(ecc_placeopt_native::initLef({cell_lef}), "initLef failed");
  check(ecc_placeopt_native::readDef(def_file), "readDef failed");

  Params params;
  params.set("flow_kind", "placement");
  params.set("placement_sizing_mode", "place_only");
  params.set("auto_adjust_bins", 1);
  params.set("target_density", 0.85);
  params.set("enable_fillers", 0);
  params.set("stop_overflow", 0.1);
  params.set("global_place_flag", 1);
  params.set("legalize_flag", 1);
  params.set("detailed_place_flag", 0);
  params.set("deterministic_flag", 1);
  params.set("plot_flag", 0);
  params.set("with_sta", 0);
  params.set("routability_opt_flag", 0);

  PlaceOptConfig cfg = parse_placeopt_config(params);
  auto rawdb = ecc_placeopt_native::buildPlaceDB({});
  MacroPlaceDB placedb;
  placedb.init_db(cfg, rawdb);

  // 40 movable cells in 200x200 um core -> sparse cap picks 32x32 instead of 128x128
  check(placedb.num_bins_x <= 32 && placedb.num_bins_y <= 32,
        "expected sparse auto bins <= 32x32 for 40 movable cells, got " +
            std::to_string(placedb.num_bins_x) + "x" + std::to_string(placedb.num_bins_y));

  NonLinearPlace placer(cfg, placedb);
  const auto res = placer(cfg, placedb);
  check(res.status == "ok", "sparse macro-top GP + legalization must succeed, got status=" + res.status);
  check(std::isfinite(res.hpwl) && res.hpwl > 0.0, "final HPWL must be finite and positive");

  fs::remove_all(work);
}

}  // namespace

int main() {
  test_compute_auto_bin_counts();
  test_sparse_macro_top_gp_converges();
  std::cout << "PASS: test_sparse_gp_bins\n";
  return 0;
}
