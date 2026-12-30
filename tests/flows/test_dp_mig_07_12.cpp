#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/flows/gr_sizing.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/gr_parasitics/gr_parasitics.h>
#include <ecc_placeopt/ops/routability/l_shape_routability.h>

#include "PlaceDB.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ecc_placeopt;

python_interface::PlaceDB make_synthetic_rawdb_with_blockages(const std::vector<int64_t>& node2orig) {
  python_interface::PlaceDB db;
  // 4 movable std cells (width=2, height=10) + 4 fixed terminals:
  //   id 4: real fixed hard macro (20x60)
  //   id 5: fixed small std cell (2x10)
  //   id 6: synthetic placement blockage (macro halo keepout, 20x60)
  //   id 7: synthetic placement blockage (channel keepout, 20x60)
  // + 1 IO pin (terminal_NI, id 8)
  db.num_nodes = 9;
  db.num_terminals = 4;
  db.num_terminal_NIs = 1;
  db.xl = 0;
  db.yl = 0;
  db.xh = 100;
  db.yh = 100;
  db.row_height = 10;
  db.site_width = 2;
  db.dbu = 1000;
  for (int y = 0; y < 100; y += 10) {
    db.rows.push_back({0, y, 100, y + 10});
  }
  db.node_names = {"c0", "c1", "c2", "c3", "sram0", "fix0", "blockage6", "blockage7", "io0"};
  db.node_master_names = {"M", "M", "M", "M", "SRAM", "FIX", "BLK", "BLK", "IO"};
  db.node_x = {2, 6, 10, 14, 0, 22, 40, 70, 0};
  db.node_y = {0, 0, 0, 0, 0, 0, 0, 0, 90};
  db.node_size_x = {2, 2, 2, 2, 20, 2, 20, 20, 1};
  db.node_size_y = {10, 10, 10, 10, 60, 10, 60, 60, 1};
  db.node_is_hard_macro = {false, false, false, false, true, false, false, false, false};
  db.macro_writeback_candidate = {false, false, false, false, false, false, false, false, false};
  db.node2orig_node_map = node2orig;

  // One trivial 2-pin net connecting c0 and c1.
  db.pin_names = {"c0:Y", "c1:A"};
  db.pin_direct = {"OUTPUT", "INPUT"};
  db.pin_offset_x = {1, 1};
  db.pin_offset_y = {5, 5};
  db.pin2node_map = {0, 1};
  db.pin2net_map = {0, 0};
  db.net_names = {"n0"};
  db.flat_net2pin_map = {0, 1};
  db.flat_net2pin_start_map = {0, 2};
  db.net_weights = {1};
  db.node2pin_map.resize(db.num_nodes);
  db.node2pin_map[0] = {0};
  db.node2pin_map[1] = {1};
  db.flat_node2pin_map = {0, 1};
  db.flat_node2pin_start_map = {0, 1, 2, 2, 2, 2, 2, 2, 2, 2};
  db.num_movable_pins = 2;
  db.total_fixed_node_area = 20 * 60 + 2 * 10 + 20 * 60 + 20 * 60;
  db.total_space_area = 100 * 100 - db.total_fixed_node_area;
  return db;
}

PlaceOptConfig make_minimal_cfg() {
  PlaceOptConfig cfg;
  cfg.io.place_io_engine = PlaceIoEngine::Ecc;
  cfg.io.dtype = "float32";
  cfg.gp.macro_only = false;
  cfg.gp.global_place_flag = true;
  cfg.geometry.enable_fillers = false;
  cfg.geometry.target_density = 0.8;
  cfg.geometry.num_bins_x = 10;
  cfg.geometry.num_bins_y = 10;
  cfg.geometry.auto_adjust_bins = false;
  cfg.routability.routability_opt_flag = false;
  cfg.timing.with_sta = false;
  return cfg;
}

void test_infer_trailing_ecc_place_blockages() {
  // 2 trailing synthetic placement blockages (node2orig_node_map == -1).
  auto raw = make_synthetic_rawdb_with_blockages({0, 1, 2, 3, 42, 43, -1, -1, -1});
  auto cfg = make_minimal_cfg();
  MacroPlaceDB placedb;
  placedb.init_db(cfg, raw, nullptr);

  TORCH_CHECK(placedb.num_terminals == 4, "expected 4 total terminals, got ", placedb.num_terminals);
  TORCH_CHECK(placedb.num_place_blockages == 2, "expected 2 inferred place blockages, got ",
              placedb.num_place_blockages);
  TORCH_CHECK(placedb.num_fixed_macros == 1, "expected exactly 1 real fixed macro, got ",
              placedb.num_fixed_macros);
  TORCH_CHECK(placedb.num_fixed_macro_excluded_place_blockages == 2,
              "expected 2 excluded macro-sized placement blockages, got ",
              placedb.num_fixed_macro_excluded_place_blockages);
  TORCH_CHECK(placedb.fixed_macro_mask == std::vector<bool>({true, false, false, false}),
              "only the real SRAM terminal should be marked as fixed macro");
  TORCH_CHECK(placedb.fixed_macro_idx == std::vector<int64_t>({4}),
              "fixed_macro_idx must contain only node 4");

  // Verify LShapeElectricPotential only rasterizes the real SRAM (x in [0, 20), y in [0, 60)),
  // leaving bins overlapping the synthetic placement blockages (x in [40, 60) and [70, 90)) at 0.
  ops::LShapeTargets targets;
  targets.supply_original_h = torch::full({10, 10}, 10.0f);
  targets.supply_original_v = torch::full({10, 10}, 10.0f);
  targets.fix_usage_map_h = torch::zeros({10, 10});
  targets.fix_usage_map_v = torch::zeros({10, 10});
  ops::LShapeElectricPotential pot(placedb, 10, 10, targets, /*deterministic=*/true);
  TORCH_CHECK(pot.macro_source_map.index({0, 0}).item<float>() > 0.99f,
              "real SRAM bin (0,0) must have macro source coverage");
  TORCH_CHECK(pot.macro_source_map.index({4, 0}).item<float>() == 0.0f &&
                  pot.macro_source_map.index({7, 0}).item<float>() == 0.0f,
              "synthetic placement blockages must NOT appear in L-shape macro_source_map");

  // Case 2: No trailing negative IDs -> 0 inferred blockages.
  auto raw_no_blk = make_synthetic_rawdb_with_blockages({0, 1, 2, 3, 42, 43, 44, 45, -1});
  auto cfg2 = make_minimal_cfg();
  MacroPlaceDB placedb2;
  placedb2.init_db(cfg2, raw_no_blk, nullptr);
  TORCH_CHECK(placedb2.num_place_blockages == 0, "expected 0 place blockages when all fixed terminals have orig IDs");
  TORCH_CHECK(placedb2.num_fixed_macros == 3, "expected 3 real large fixed macros");
  TORCH_CHECK(placedb2.num_fixed_macro_excluded_place_blockages == 0);

  // Case 3: Empty node2orig_node_map -> graceful 0 inferred blockages, no crash.
  auto raw_empty = make_synthetic_rawdb_with_blockages({});
  auto cfg3 = make_minimal_cfg();
  MacroPlaceDB placedb3;
  placedb3.init_db(cfg3, raw_empty, nullptr);
  TORCH_CHECK(placedb3.num_place_blockages == 0);
  TORCH_CHECK(placedb3.num_fixed_macros == 3);
}

void test_remap_gr_sizing_session_reuses_route() {
  ops::XplaceTimingRoutePack pack;
  pack.layer_names = {"M1", "M2"};
  pack.dbu_per_micron = 1000.0;
  pack.net_names = {"sig0", "clk0"};
  pack.net_status = {0, 4};
  pack.vertex_net = {0, 0};
  pack.vertex_layer = {1, 1};
  pack.vertex_x_dbu = {0, 10000};
  pack.vertex_y_dbu = {0, 0};
  pack.edge_from = {0};
  pack.edge_to = {1};
  pack.edge_kind = {0};
  pack.net_vertex_start = {0, 2, 2};
  pack.net_edge_start = {0, 1, 1};
  pack.pin_names = {"sink:A", "drv:Y", "clk"};
  pack.pin_net = {0, 0, 1};
  pack.pin_is_driver = {0, 1, 1};
  pack.pin_vertex = {1, 0, -1};
  pack.pin_access_layer = {1, 1, -1};
  pack.pin_physical_layer = {1, 1, -1};
  pack.pin_x_dbu = {10000, 0, 0};
  pack.pin_y_dbu = {0, 0, 0};

  ops::GRRCParameters rc;
  rc.layer_names = {"M1", "M2"};
  rc.resistance_per_um = {1.0, 2.0};
  rc.capacitance_per_um = {0.002, 0.004};
  rc.via_resistance = {3.0};

  ops::GRPinMapping mapping;
  mapping.pin_names = {{"sink:A", 0}, {"drv:Y", 1}, {"clk", 2}};
  mapping.net_names = {{"sig0", 0}, {"clk0", 1}};
  mapping.pin_net = {0, 0, 1};
  mapping.driver_pin = {1, 2};
  mapping.eligible_nets = {1, 1};

  auto tree = ops::prepare_gr_snapshot(pack, rc, mapping, torch::kFloat32);
  auto op = std::make_shared<ops::GRParasitics>(tree);
  flows::GRSizingSession opt_session;
  opt_session.op = op;
  opt_session.report = {{"router_calls", 1}, {"timing_rc_mode", "gr"}};
  opt_session.pin_names = mapping.pin_names;

  // Fresh terminal PlaceDB with permuted pin order: [clk, sink:A, drv:Y].
  MacroPlaceDB terminal_db;
  terminal_db.pin_names = {"clk", "sink:A", "drv:Y"};

  auto remapped = flows::remap_gr_sizing_session(opt_session, terminal_db);
  TORCH_CHECK(remapped && remapped->op, "remapped GR sizing session must be valid");
  TORCH_CHECK(remapped->report.at("router_calls").get<int>() == 0,
              "terminal remapped snapshot must report router_calls == 0");
  TORCH_CHECK(remapped->report.at("reused_optimization_lane_route").get<bool>(),
              "terminal remapped snapshot must set reused_optimization_lane_route == true");
  TORCH_CHECK(remapped->pin_names.at("clk") == 0 &&
                  remapped->pin_names.at("sink:A") == 1 &&
                  remapped->pin_names.at("drv:Y") == 2,
              "remapped pin_names must reflect terminal PlaceDB pin order");

  auto caps_opt = torch::tensor({0.01f, 0.0f, 0.003f}, torch::kFloat32);
  auto order = torch::tensor({2, 0, 1}, torch::kInt64);
  auto vals_opt = opt_session.op->forward(caps_opt, caps_opt, caps_opt);
  auto caps_term = caps_opt.index_select(0, order);
  auto vals_term = remapped->op->forward(caps_term, caps_term, caps_term);
  TORCH_CHECK(torch::allclose(vals_term.delays[0], vals_opt.delays[0].index_select(0, order)),
              "remapped GRParasitics delays must match optimization-lane snapshot under pin permutation");
  TORCH_CHECK(torch::allclose(vals_term.loads[0], vals_opt.loads[0].index_select(0, order)),
              "remapped GRParasitics loads must match optimization-lane snapshot under pin permutation");

  // Missing pin must fail closed.
  MacroPlaceDB missing_pin_db;
  missing_pin_db.pin_names = {"clk", "nonexistent:A", "drv:Y"};
  bool threw = false;
  try {
    (void)flows::remap_gr_sizing_session(opt_session, missing_pin_db);
  } catch (const std::out_of_range&) {
    threw = true;
  }
  TORCH_CHECK(threw, "remap_gr_sizing_session must throw on missing pin");
}

}  // namespace

int main() {
  torch::set_num_threads(2);
  test_infer_trailing_ecc_place_blockages();
  test_remap_gr_sizing_session_reuses_route();
  std::cout << "test_dp_mig_07_12 PASSED\n";
  return 0;
}
