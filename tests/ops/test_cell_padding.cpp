#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/cell_padding.h>
#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/legalizer.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/legality_check/legality_check.h>

#include "PlaceDB.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace ecc_placeopt;

namespace {

python_interface::PlaceDB make_two_cell_rawdb(int cell_w, int die_w) {
  python_interface::PlaceDB raw;
  raw.xl = 0;
  raw.yl = 0;
  raw.xh = die_w;
  raw.yh = 100;
  raw.site_width = 10;
  raw.row_height = 100;
  raw.dbu = 1000;
  raw.num_nodes = 2;
  raw.num_terminals = 0;
  raw.num_terminal_NIs = 0;
  raw.num_movable_pins = 2;
  raw.total_fixed_node_area = 0;
  raw.total_space_area = static_cast<double>(die_w) * 100.0;
  raw.node_names = {"c0", "c1"};
  raw.node_master_names = {"BUF", "BUF"};
  raw.node_x = {0, cell_w};
  raw.node_y = {0, 0};
  raw.node_size_x = {cell_w, cell_w};
  raw.node_size_y = {100, 100};
  raw.node_is_hard_macro = {false, false};
  raw.macro_writeback_candidate = {false, false};
  raw.node2orig_node_map = {0, 1};
  raw.pin_names = {"c0:A", "c1:B"};
  raw.pin_direct = {"OUTPUT", "INPUT"};
  raw.pin_offset_x = {5, 5};
  raw.pin_offset_y = {50, 50};
  raw.pin2node_map = {0, 1};
  raw.pin2net_map = {0, 0};
  raw.net_names = {"n0"};
  raw.net_weights = {1};
  raw.flat_net2pin_map = {0, 1};
  raw.flat_net2pin_start_map = {0, 2};
  raw.node2pin_map = {{0}, {1}};
  raw.flat_node2pin_map = {0, 1};
  raw.flat_node2pin_start_map = {0, 1, 2};
  raw.flat_region_boxes_start = {0};
  raw.node2fence_region_map = {2147483647, 2147483647};
  raw.rows = {{0, 0, die_w, 100}};
  return raw;
}

void check_single_side_vs_symmetric() {
  // MacroPlaceDB scales by 1 / site_width = 0.1 -> site_width = 1.0, cell_w = 2.0, pin_offset_x = 0.5.
  // 1. Symmetric padding (single_side = false): 2 * pad width, -pad origin, +pad pin offset.
  {
    auto raw = make_two_cell_rawdb(20, 200);
    auto cfg = parse_placeopt_config_json(
        {{"cell_padding_sites", 1}, {"single_side_cell_padding_flag", 0}, {"enable_fillers", 0},
         {"random_center_init_flag", 0}, {"auto_adjust_bins", false}, {"num_bins_x", 4}, {"num_bins_y", 4}},
        false);
    MacroPlaceDB db;
    db.init_db(cfg, raw, nullptr);
    TORCH_CHECK(std::abs(cfg.geometry.cell_padding_x - 1.0) < 1e-6);
    TORCH_CHECK(std::abs(total_cell_padding_width(cfg) - 2.0) < 1e-6);
    TORCH_CHECK(std::abs(left_cell_padding_offset(cfg) - 1.0) < 1e-6);
    TORCH_CHECK(std::abs(db.node_size_x[0] - 4.0f) < 1e-5f);
    TORCH_CHECK(std::abs(db.node_x[0] - (-1.0f)) < 1e-5f);
    TORCH_CHECK(std::abs(db.pin_offset_x[0] - 1.5f) < 1e-5f);

    BasicPlace bp(cfg, db);
    const double removed = recover_active_cell_padding(cfg, db, *bp.data_collections, bp.pos);
    TORCH_CHECK(std::abs(removed - 2.0) < 1e-6);
    TORCH_CHECK(std::abs(cfg.geometry.cell_padding_x) < 1e-12);
    TORCH_CHECK(std::abs(bp.data_collections->geom.node_size_x[0].item<double>() - 2.0) < 1e-5);
    TORCH_CHECK(std::abs(bp.data_collections->geom.pin_offset_x[0].item<double>() - 0.5) < 1e-5);
    TORCH_CHECK(std::abs(bp.pos[0].item<double>() - 0.0) < 1e-5);
    // Idempotent second call
    TORCH_CHECK(std::abs(recover_active_cell_padding(cfg, db, *bp.data_collections, bp.pos)) < 1e-12);
  }

  // 2. Single-sided padding (single_side = true): +1 * pad width on right, unshifted origin & pins.
  {
    auto raw = make_two_cell_rawdb(20, 200);
    auto cfg = parse_placeopt_config_json(
        {{"cell_padding_sites", 1}, {"single_side_cell_padding_flag", 1}, {"enable_fillers", 0},
         {"random_center_init_flag", 0}, {"auto_adjust_bins", false}, {"num_bins_x", 4}, {"num_bins_y", 4}},
        false);
    MacroPlaceDB db;
    db.init_db(cfg, raw, nullptr);
    TORCH_CHECK(std::abs(cfg.geometry.cell_padding_x - 1.0) < 1e-6);
    TORCH_CHECK(std::abs(total_cell_padding_width(cfg) - 1.0) < 1e-6);
    TORCH_CHECK(std::abs(left_cell_padding_offset(cfg)) < 1e-12);
    TORCH_CHECK(std::abs(db.node_size_x[0] - 3.0f) < 1e-5f);
    TORCH_CHECK(std::abs(db.node_x[0] - 0.0f) < 1e-5f);
    TORCH_CHECK(std::abs(db.pin_offset_x[0] - 0.5f) < 1e-5f);

    BasicPlace bp(cfg, db);
    const double removed = recover_active_cell_padding(cfg, db, *bp.data_collections, bp.pos);
    TORCH_CHECK(std::abs(removed - 1.0) < 1e-6);
    TORCH_CHECK(std::abs(bp.data_collections->geom.node_size_x[0].item<double>() - 2.0) < 1e-5);
    TORCH_CHECK(std::abs(bp.data_collections->geom.pin_offset_x[0].item<double>() - 0.5) < 1e-5);
    TORCH_CHECK(std::abs(bp.pos[0].item<double>() - 0.0) < 1e-5);
  }

  // 3. Area-limit degradation syncs cell_padding_sites (304d56c2).
  {
    // Two 40-wide cells in a 100-wide die (scaled: 4.0 each in 10.0 die; 99% limit = 9.9 -> 0.95/cell -> floor 0 sites).
    auto raw = make_two_cell_rawdb(40, 100);
    auto cfg = parse_placeopt_config_json(
        {{"cell_padding_sites", 3}, {"single_side_cell_padding_flag", 1}, {"enable_fillers", 0},
         {"random_center_init_flag", 0}, {"auto_adjust_bins", false}, {"num_bins_x", 4}, {"num_bins_y", 4}},
        false);
    MacroPlaceDB db;
    db.init_db(cfg, raw, nullptr);
    TORCH_CHECK(cfg.geometry.cell_padding_sites == 0, "area-limit degradation must sync cell_padding_sites");
    TORCH_CHECK(std::abs(cfg.geometry.cell_padding_x) < 1e-9);
  }
}

void check_legalize_fallback_and_keep_padding_in_dp() {
  // Single row width 10.0 (10 sites), two cells of width 4.0 with single-side padding 2.0 (6+6=12 > 10).
  // Fallback must degrade padding down to 1.0 (5+5=10) and then recover back to 4.0 after DP.
  auto raw = make_two_cell_rawdb(40, 100);
  auto cfg = parse_placeopt_config_json(
      {{"cell_padding_sites", 0}, {"single_side_cell_padding_flag", 1}, {"enable_fillers", 0},
       {"random_center_init_flag", 0}, {"auto_adjust_bins", false}, {"num_bins_x", 4}, {"num_bins_y", 4},
       {"global_place_flag", 0}, {"legalize_flag", 1}, {"detailed_place_flag", 1},
       {"detailed_place_with_padding_flag", 1}, {"detailed_place_iters", 2}},
      false);
  MacroPlaceDB db;
  db.init_db(cfg, raw, nullptr);
  PlacementLegalizer legalizer(cfg, db);
  set_active_cell_padding(cfg, db, *legalizer.data_collections, legalizer.pos, 2.0);
  legalizer.legality_check_op = make_legality_check(db, *legalizer.data_collections);
  auto res = legalizer.run(cfg, db, false);
  TORCH_CHECK(res.legal, "legalize fallback must degrade padding until legal");
  TORCH_CHECK(std::abs(cfg.geometry.cell_padding_x) < 1e-12, "padding must be recovered after detailed placement");
  TORCH_CHECK(std::abs(legalizer.data_collections->geom.node_size_x[0].item<double>() - 4.0) < 1e-5,
              "cell width must be restored to unpadded width after DP");
}

void check_legalization_only_utilization_limit() {
  // Two 4970-wide cells in a 10000-wide die -> 99.40% utilization:
  //   - Global placement (global_place_flag=1) keeps 0.99 headroom -> throws!
  //   - Legalization-only (global_place_flag=0) allows up to 1.00 -> succeeds!
  {
    auto raw = make_two_cell_rawdb(4970, 10000);
    auto gp_cfg = parse_placeopt_config_json(
        {{"cell_padding_sites", 0}, {"enable_fillers", 0}, {"random_center_init_flag", 0},
         {"auto_adjust_bins", false}, {"num_bins_x", 4}, {"num_bins_y", 4},
         {"global_place_flag", 1}},
        false);
    bool gp_threw = false;
    try {
      MacroPlaceDB db;
      db.init_db(gp_cfg, raw, nullptr);
    } catch (const std::runtime_error& e) {
      gp_threw = std::string(e.what()).find("99.00%") != std::string::npos;
    }
    TORCH_CHECK(gp_threw, "global placement must reject 99.40% utilization (> 99%)");

    auto leg_cfg = parse_placeopt_config_json(
        {{"cell_padding_sites", 0}, {"enable_fillers", 0}, {"random_center_init_flag", 0},
         {"auto_adjust_bins", false}, {"num_bins_x", 4}, {"num_bins_y", 4},
         {"global_place_flag", 0}, {"legalize_flag", 1}},
        false);
    MacroPlaceDB db;
    db.init_db(leg_cfg, raw, nullptr);
    TORCH_CHECK(db.num_movable_nodes() == 2);
  }

  // Exact 100.00% utilization accepted in legalization-only mode; 100.20% rejected!
  {
    auto raw100 = make_two_cell_rawdb(5000, 10000);
    auto leg_cfg = parse_placeopt_config_json(
        {{"cell_padding_sites", 0}, {"enable_fillers", 0}, {"random_center_init_flag", 0},
         {"auto_adjust_bins", false}, {"num_bins_x", 4}, {"num_bins_y", 4},
         {"global_place_flag", 0}, {"legalize_flag", 1}},
        false);
    MacroPlaceDB db;
    db.init_db(leg_cfg, raw100, nullptr);
    TORCH_CHECK(db.num_movable_nodes() == 2);
  }
  {
    auto raw_over = make_two_cell_rawdb(5010, 10000);
    auto leg_cfg = parse_placeopt_config_json(
        {{"cell_padding_sites", 0}, {"enable_fillers", 0}, {"random_center_init_flag", 0},
         {"auto_adjust_bins", false}, {"num_bins_x", 4}, {"num_bins_y", 4},
         {"global_place_flag", 0}, {"legalize_flag", 1}},
        false);
    bool over_threw = false;
    try {
      MacroPlaceDB db;
      db.init_db(leg_cfg, raw_over, nullptr);
    } catch (const std::runtime_error& e) {
      over_threw = std::string(e.what()).find("100.00%") != std::string::npos;
    }
    TORCH_CHECK(over_threw, "legalization-only mode must reject > 100.00% utilization");
  }
}

}  // namespace

int main() {
  try {
    check_single_side_vs_symmetric();
    check_legalize_fallback_and_keep_padding_in_dp();
    check_legalization_only_utilization_limit();
    std::cout << "test_cell_padding PASSED\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
