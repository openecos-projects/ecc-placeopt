#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/adjust_node_area/adjust_node_area.h>
#include <ecc_placeopt/place_obj.h>

#include "PlaceDB.h"

#include <torch/torch.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace ecc_placeopt;

void test_average_multiplier_exact_and_edge_cases() {
  auto opts = torch::TensorOptions().dtype(torch::kFloat32);
  // 2x2 grid over [0, 20] x [0, 20], bin size 10x10.
  // util[x, y]: (0,0)=1.0, (0,1)=3.0, (1,0)=2.0, (1,1)=5.0.
  auto util = torch::tensor({{1.0f, 3.0f}, {2.0f, 5.0f}}, opts);

  // 4 cells:
  //   0: [8, 16] x [2, 6] -> width 8 (2 in x=0, 6 in x=1), height 4 in y=0 -> 0.25*1 + 0.75*2 = 1.75
  //   1: [5, 15] x [5, 15] -> 25% in each of the 4 bins -> (1 + 3 + 2 + 5)/4 = 2.75
  //   2: [25, 29] x [25, 29] -> out of grid bounds -> fallback 1.0
  //   3: [2, 2] x [2, 2] -> zero area -> fallback 1.0
  auto pos = torch::tensor({8.0f, 5.0f, 25.0f, 2.0f,
                            2.0f, 5.0f, 25.0f, 2.0f}, opts);
  auto sx = torch::tensor({8.0f, 10.0f, 4.0f, 0.0f}, opts);
  auto sy = torch::tensor({4.0f, 10.0f, 4.0f, 0.0f}, opts);

  ops::AdjustNodeArea::Options o;
  o.xl = 0.0;
  o.yl = 0.0;
  o.xh = 20.0;
  o.yh = 20.0;
  o.num_movable_nodes = 4;
  o.route_num_bins_x = 2;
  o.route_num_bins_y = 2;
  o.max_route_opt_adjust_rate = 5.0;
  ops::AdjustNodeArea op(o);

  auto mult = op.compute_average_multiplier(pos, sx, sy, util);
  TORCH_CHECK(mult.numel() == 4);
  TORCH_CHECK(std::abs(mult[0].item<float>() - 1.75f) < 1e-5f, "cell 0 expected 1.75, got ", mult[0].item<float>());
  TORCH_CHECK(std::abs(mult[1].item<float>() - 2.75f) < 1e-5f, "cell 1 expected 2.75, got ", mult[1].item<float>());
  TORCH_CHECK(std::abs(mult[2].item<float>() - 1.0f) < 1e-5f, "OOB cell 2 expected 1.0, got ", mult[2].item<float>());
  TORCH_CHECK(std::abs(mult[3].item<float>() - 1.0f) < 1e-5f, "zero-area cell 3 expected 1.0, got ", mult[3].item<float>());

  // Empty movable count must return empty tensor safely without crashing.
  o.num_movable_nodes = 0;
  ops::AdjustNodeArea empty_op(o);
  auto empty_mult = empty_op.compute_average_multiplier(
      torch::empty({0}, opts), torch::empty({0}, opts), torch::empty({0}, opts), util);
  TORCH_CHECK(empty_mult.numel() == 0);
}

void test_physical_reference_prevents_snowball_inflation() {
  auto opts = torch::TensorOptions().dtype(torch::kFloat32);
  // 2x2 routing grid over [0, 200] x [0, 200], bin size 100x100.
  // Bin (0,0)=1.0 (cold), (1,0)=2.0 (hot), (0,1)=1.0, (1,1)=1.0.
  auto route_map = torch::tensor({{1.0f, 1.0f}, {2.0f, 1.0f}}, opts);

  // Cell 0 is already inflated from physical 20x20 up to 80x80, centered at (70, 50):
  //   - Physical footprint: [60, 80] x [40, 60] -> 100% inside cold bin (0, 0) (util = 1.0)!
  //   - Inflated footprint: [30, 110] x [10, 90] -> spills 10 units into hot bin (1, 0) (util = 2.0)!
  // Cell 1 sits cleanly inside cold bin (0, 1) (util = 1.0).
  auto orig_sx = torch::tensor({20.0f, 20.0f}, opts);
  auto orig_sy = torch::tensor({20.0f, 20.0f}, opts);
  auto orig_area = orig_sx * orig_sy;

  auto run_case = [&](bool use_overlap_avg) {
    auto pos = torch::tensor({30.0f, 40.0f, 10.0f, 140.0f}, opts);
    auto sx = torch::tensor({80.0f, 20.0f}, opts);
    auto sy = torch::tensor({80.0f, 20.0f}, opts);
    auto pin_ox = torch::zeros({2}, opts);
    auto pin_oy = torch::zeros({2}, opts);
    auto td = torch::tensor({0.5f}, opts);

    ops::AdjustNodeArea::Options o;
    o.flat_node2pin_map = torch::tensor({0, 1}, torch::kInt32);
    o.flat_node2pin_start_map = torch::tensor({0, 1, 2}, torch::kInt32);
    o.pin_weights = torch::ones({2}, opts);
    o.original_node_area = orig_area.clone();
    o.original_node_size_x = orig_sx.clone();
    o.original_node_size_y = orig_sy.clone();
    o.use_overlap_average_reference = use_overlap_avg;
    o.xl = 0.0;
    o.yl = 0.0;
    o.xh = 200.0;
    o.yh = 200.0;
    o.num_movable_nodes = 2;
    o.num_filler_nodes = 0;
    o.route_num_bins_x = 2;
    o.route_num_bins_y = 2;
    o.pin_num_bins_x = 2;
    o.pin_num_bins_y = 2;
    o.total_place_area = 40000.0;
    o.total_whitespace_area = 40000.0 - 6800.0;
    o.max_route_opt_adjust_rate = 2.0;
    o.route_opt_adjust_exponent = 1.0;
    o.inflation_area_budget_ratio = 0.5;
    o.area_adjust_stop_ratio = 0.01;
    o.route_area_adjust_stop_ratio = 0.01;

    ops::AdjustNodeArea op(o);
    auto res = op.forward(pos, sx, sy, pin_ox, pin_oy, td, route_map, torch::Tensor(),
                          std::nullopt, torch::Tensor(), orig_area, orig_sx, orig_sy);
    return std::make_pair(std::get<0>(res), (sx * sy)[0].item<double>());
  };

  auto [legacy_applied, legacy_area0] = run_case(/*use_overlap_avg=*/false);
  auto [ref_avg_applied, ref_avg_area0] = run_case(/*use_overlap_avg=*/true);

  TORCH_CHECK(legacy_applied && legacy_area0 > 6400.0 + 100.0,
              "legacy maxScaling should snowball-inflate cell 0 from touching hot bin (1,0), got ", legacy_area0);
  TORCH_CHECK(!ref_avg_applied && std::abs(ref_avg_area0 - 6400.0) < 1e-3,
              "physical-reference overlap-averaged inflation must NOT re-inflate cell 0 whose real body sits in cold bin (0,0), got ",
              ref_avg_area0);
}

struct QuadRestartFixture {
  PlaceOptConfig cfg;
  MacroPlaceDB placedb;
  std::unique_ptr<BasicPlace> bp;
  std::unique_ptr<PlaceObj> model;

  explicit QuadRestartFixture(const std::string& sizing_mode) {
    cfg = parse_placeopt_config_json({
        {"place_io_engine", "ecc"},
        {"dtype", "float32"},
        {"placement_sizing_mode", sizing_mode},
        {"gpu", 0},
        {"num_threads", 1},
        {"random_seed", 42},
        {"deterministic_flag", 1},
        {"with_sta", 0},
        {"global_place_flag", 1},
        {"legalize_flag", 0},
        {"detailed_place_flag", 0},
        {"enable_fillers", 0},
        {"target_density", 0.5},
        {"density_weight", 1e-4},
        {"inflation_density_weight_scale", 0.1},
        {"stop_overflow", 0.10},
        {"num_bins_x", 8},
        {"num_bins_y", 8},
        {"routability_opt_flag", 0},
        {"l_shape_routability_flag", 0},
        {"global_place_stages", {{{"num_bins_x", 8}, {"num_bins_y", 8}, {"iteration", 5},
                                  {"learning_rate", 0.01}, {"learning_rate_decay", 1.0},
                                  {"wirelength", "weighted_average"}, {"optimizer", "nesterov"},
                                  {"Llambda_density_weight_iteration", 1}, {"Lsub_iteration", 1}}}},
        {"result_dir", "/tmp/ecc_placeopt_test_dp_mig_05"},
        {"base_design_name", "dp_mig_05_test"},
    });

    python_interface::PlaceDB g;
    g.dbu = 1;
    g.xl = 0;
    g.yl = 0;
    g.xh = 100;
    g.yh = 100;
    g.row_height = 10;
    g.site_width = 1;
    g.total_space_area = 10000.0;
    for (int y = 0; y < 100; y += 10) g.rows.push_back({0, y, 100, y + 10});

    const int num_mov = 8;
    g.num_nodes = num_mov;
    g.num_terminals = 0;
    g.num_terminal_NIs = 0;
    g.num_movable_pins = num_mov;
    g.flat_node2pin_start_map.push_back(0);
    g.flat_net2pin_start_map.push_back(0);
    for (int i = 0; i < num_mov; ++i) {
      g.node_names.push_back("u" + std::to_string(i));
      g.node_master_names.push_back("CELL");
      // Initially tightly clustered near (10, 10) so initial density energy is high.
      g.node_x.push_back(10.0f + static_cast<float>(i % 2) * 1.0f);
      g.node_y.push_back(10.0f + static_cast<float>(i / 2) * 1.0f);
      g.node_size_x.push_back(10.0f);
      g.node_size_y.push_back(10.0f);
      g.node_orient.push_back("R0");
      g.node2orig_node_map.push_back(i);
      g.node_is_hard_macro.push_back(false);
      g.macro_writeback_candidate.push_back(false);
      g.pin_names.push_back("p" + std::to_string(i));
      g.pin_direct.push_back(i % 2 == 0 ? "OUTPUT" : "INPUT");
      g.pin_offset_x.push_back(5.0f);
      g.pin_offset_y.push_back(5.0f);
      g.pin2node_map.push_back(i);
      g.pin2net_map.push_back(i / 2);
      g.node2pin_map.push_back({i});
      g.flat_node2pin_map.push_back(i);
      g.flat_node2pin_start_map.push_back(i + 1);
    }
    for (int n = 0; n < num_mov / 2; ++n) {
      g.net_names.push_back("n" + std::to_string(n));
      g.net_weights.push_back(1);
      g.net2pin_map.push_back({2 * n, 2 * n + 1});
      g.flat_net2pin_map.push_back(2 * n);
      g.flat_net2pin_map.push_back(2 * n + 1);
      g.flat_net2pin_start_map.push_back(2 * n + 2);
    }

    placedb.init_db(cfg, g, nullptr);
    bp = std::make_unique<BasicPlace>(cfg, placedb);
    model = std::make_unique<PlaceObj>(0.0, cfg, placedb, *bp->data_collections, bp->op_collections, cfg.gp.stages[0]);
  }

  void spread_cells() {
    torch::NoGradGuard no_grad;
    const int64_t nm = placedb.num_movable_nodes();
    const int64_t n = placedb.num_nodes();
    auto p = bp->data_collections->pos.detach();
    for (int64_t i = 0; i < nm; ++i) {
      p[i] = static_cast<float>(5.0 + (i % 4) * 22.0);
      p[n + i] = static_cast<float>(5.0 + (i / 4) * 45.0);
    }
  }
};

void test_preserve_quad_reference_on_restart() {
  // 1. PlaceOnly + quad_penalty=true: restart must preserve init_density,
  //    density_weight_grad_precond, and quad_penalty_coeff across multiple restarts.
  {
    QuadRestartFixture fx("place_only");
    fx.model->initialize_density_weight();
    auto init_d0 = fx.model->init_density.detach().clone();
    auto init_precond = fx.model->density_weight_grad_precond.detach().clone();
    auto init_quad = fx.model->quad_penalty_coeff.detach().clone();

    fx.model->quad_penalty = true;
    fx.spread_cells();

    for (int r = 0; r < 2; ++r) {
      auto w = fx.model->initialize_restart_density_weight();
      TORCH_CHECK(std::isfinite(w.item<double>()) && w.item<double>() > 0.0,
                  "restarted density weight must be positive and finite");
      TORCH_CHECK(torch::equal(fx.model->init_density, init_d0),
                  "restart with active quad_penalty in place_only must preserve init_density");
      TORCH_CHECK(torch::equal(fx.model->density_weight_grad_precond, init_precond),
                  "restart with active quad_penalty in place_only must preserve density_weight_grad_precond");
      TORCH_CHECK(torch::equal(fx.model->quad_penalty_coeff, init_quad),
                  "restart with active quad_penalty in place_only must preserve quad_penalty_coeff");
    }

    // Ordinary initialize_density_weight() must still refresh init_density.
    fx.model->initialize_density_weight();
    TORCH_CHECK(!torch::allclose(fx.model->init_density, init_d0),
                "ordinary initialize_density_weight must refresh init_density after cell spreading");
  }

  // 2. PlaceOnly + quad_penalty=false: restart refreshes init_density.
  {
    QuadRestartFixture fx("place_only");
    fx.model->initialize_density_weight();
    auto init_d0 = fx.model->init_density.detach().clone();
    fx.model->quad_penalty = false;
    fx.spread_cells();
    fx.model->initialize_restart_density_weight();
    TORCH_CHECK(!torch::allclose(fx.model->init_density, init_d0),
                "restart without quad_penalty should refresh init_density");
  }

  // 3. Non-PlaceOnly mode (e.g. SizeOnly/Joint) + quad_penalty=true: restart refreshes init_density.
  {
    QuadRestartFixture fx("place_only");
    fx.model->initialize_density_weight();
    auto init_d0 = fx.model->init_density.detach().clone();
    fx.model->quad_penalty = true;
    fx.cfg.discrete.placement_sizing_mode = PlacementSizingMode::Joint;
    fx.spread_cells();
    fx.model->initialize_restart_density_weight();
    TORCH_CHECK(!torch::allclose(fx.model->init_density, init_d0),
                "restart outside place_only mode should refresh init_density");
  }
}

}  // namespace

int main() {
  torch::set_num_threads(2);
  test_average_multiplier_exact_and_edge_cases();
  test_physical_reference_prevents_snowball_inflation();
  test_preserve_quad_reference_on_restart();
  std::cout << "test_dp_mig_05 PASSED\n";
  return 0;
}
