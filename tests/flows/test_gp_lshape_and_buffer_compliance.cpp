// Targeted deterministic oracle tests for GP L-shape weight-adaptation invariance
// across line-search / LR-probe evaluations and PDK-neutral buffer library discovery.

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/ops/buffer_insertion/buffer_state.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/ops/routability/l_shape_routability.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>
#include <ecc_placeopt/place_obj.h>

#include "PlaceDB.h"
#include "PlaceDBTiming.h"

#include <nlohmann/json.hpp>
#include <torch/torch.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace ecc_placeopt;
using namespace ecc_placeopt::ops;

void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("test_gp_lshape_and_buffer_compliance failed: " + msg);
}

python_interface::TimingLut makeLinearLut(double base_delay, double cap_slope) {
  python_interface::TimingLut lut;
  lut.axis1 = {10.0, 100.0};
  lut.axis2 = {0.002, 0.050};
  lut.dim = {2, 2};
  lut.values = {
      base_delay + cap_slope * 0.002,
      base_delay + cap_slope * 0.050,
      base_delay * 1.15 + cap_slope * 0.002,
      base_delay * 1.15 + cap_slope * 0.050,
  };
  return lut;
}

PlaceOptConfig makeLShapeConfig(const std::filesystem::path& rdir) {
  return parse_placeopt_config_json({
      {"place_io_engine", "ecc"},
      {"dtype", "float32"},
      {"sizing_parameterization", "logits"},
      {"placement_sizing_mode", "place_only"},
      {"gpu", 0},
      {"num_threads", 1},
      {"random_seed", 42},
      {"deterministic_flag", 1},
      {"with_sta", 0},
      {"global_place_flag", 1},
      {"legalize_flag", 0},
      {"detailed_place_flag", 0},
      {"enable_fillers", 0},
      {"random_center_init_flag", 0},
      {"gp_noise_ratio", 0.0},
      {"target_density", 0.70},
      {"stop_overflow", 0.10},
      {"num_bins_x", 4},
      {"num_bins_y", 4},
      {"auto_adjust_bins", 0},
      {"unit_pin_capacity", 10.0},
      {"pin_density", 0.0},
      {"risa_weights", 0},
      {"ignore_net_degree", 100},
      {"ignore_net_weight", 10},
      {"max_net_weight", 100.0},
      {"zero_clock_net_weight_flag", 0},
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
      {"overflow_reference_mode", "initial"},
      {"routability_opt_flag", 0},
      {"l_shape_routability_flag", 1},
      {"l_shape_capacity_al_enable", 0},
      {"l_shape_boundary_source_enable", 0},
      {"l_shape_use_ggr_topology", 0},
      {"soft_l_assignment", 0},
      {"l_shape_fast_mode", 0},
      {"l_shape_grad_target_ratio", 0.25},
      {"l_shape_weight_momentum", 0.2},
      {"l_shape_weight_min", 1e-12},
      {"l_shape_weight_max", 100.0},
      {"l_shape_weight_max_multiplier", 10.0},
      {"timing_opt_enabled", 0},
      {"wirelength", "weighted_average"},
      {"gamma", 4.0},
      {"density_weight", 8e-5},
      {"RePlAce_ref_hpwl", 350000.0},
      {"RePlAce_LOWER_PCOF", 0.95},
      {"RePlAce_UPPER_PCOF", 1.05},
      {"RePlAce_SKIP_ENERGY_FLAG", 0},
      {"quad_penalty_coeff", 2000},
      {"use_bb", 1},
      {"plot_flag", 0},
      {"global_place_stages", {
          {{"num_bins_x", 4},
           {"num_bins_y", 4},
           {"iteration", 5},
           {"learning_rate", 0.01},
           {"learning_rate_decay", 1.0},
           {"wirelength", "weighted_average"},
           {"optimizer", "nesterov"},
           {"Llambda_density_weight_iteration", 2},
           {"Lsub_iteration", 2}},
      }},
      {"result_dir", rdir.string()},
      {"base_design_name", "gp_lshape_compliance_test"},
  });
}

python_interface::PlaceDB makeLShapeCircuit() {
  python_interface::PlaceDB g;
  g.dbu = 1000;
  g.xl = 0;
  g.yl = 0;
  g.xh = 16000;
  g.yh = 16000;
  g.row_height = 2000;
  g.site_width = 200;
  g.total_space_area = 16000.0 * 16000.0;
  for (int y = 0; y < 16000; y += 2000) g.rows.push_back({0, y, 16000, y + 2000});

  g.num_nodes = 4;
  g.num_terminals = 0;
  g.num_terminal_NIs = 0;
  g.num_movable_pins = 6;
  g.node_names = {"c0", "c1", "c2", "c3"};
  g.node_master_names = {"CELL", "CELL", "CELL", "CELL"};
  g.node_x = {1000, 12000, 2000, 13000};
  g.node_y = {2000, 10000, 12000, 4000};
  g.node_size_x = {1000, 1000, 1000, 1000};
  g.node_size_y = {2000, 2000, 2000, 2000};
  g.node_orient = {"R0", "R0", "R0", "R0"};
  g.node2orig_node_map = {0, 1, 2, 3};
  g.node_is_hard_macro = {false, false, false, false};
  g.macro_writeback_candidate = {false, false, false, false};

  // 2 nets crossing diagonally across the 4x4 routing grid so L-shape gradients are non-zero.
  g.pin_names = {"c0:Y", "c1:A", "c2:A", "c1:Y", "c2:B", "c3:A"};
  g.net_names = {"n0", "n1"};
  g.net_weights = {1, 1};
  g.net2pin_map = {{0, 1, 2}, {3, 4, 5}};
  g.flat_net2pin_map = {0, 1, 2, 3, 4, 5};
  g.flat_net2pin_start_map = {0, 3, 6};
  g.pin2net_map = {0, 0, 0, 1, 1, 1};
  g.pin2node_map = {0, 1, 2, 1, 2, 3};
  g.pin_offset_x = {500, 500, 500, 500, 500, 500};
  g.pin_offset_y = {1000, 1000, 1000, 1000, 1000, 1000};
  g.pin_direct = {"OUTPUT", "INPUT", "INPUT", "OUTPUT", "INPUT", "INPUT"};
  g.node2pin_map = {{0}, {1, 3}, {2, 4}, {5}};
  g.flat_node2pin_map = {0, 1, 3, 2, 4, 5};
  g.flat_node2pin_start_map = {0, 1, 3, 5, 6};
  return g;
}

void testLShapeWeightOncePerOuterStepAndLrProbeInvariance() {
  const auto rdir =
      std::filesystem::temp_directory_path() / ("ecc_lshape_oracle_" + std::to_string(::getpid()));
  std::filesystem::remove_all(rdir);
  std::filesystem::create_directories(rdir);

  auto cfg = makeLShapeConfig(rdir);
  auto raw = makeLShapeCircuit();
  MacroPlaceDB db;
  db.init_db(cfg, raw);
  db.routing_grid_xl = db.xl;
  db.routing_grid_yl = db.yl;
  db.routing_grid_xh = db.xh;
  db.routing_grid_yh = db.yh;

  BasicPlace bp(cfg, db);
  PlaceObj model(cfg.gp.density_weight, cfg, db, *bp.data_collections, bp.op_collections,
                 cfg.gp.stages.at(0));
  model.initialize_density_weight();

  // Initialize SteinerTopo and LShapeRoutabilityOp on a 4x4 grid with congested central bins.
  if (!bp.op_collections.steiner_topo_op) {
    bp.op_collections.steiner_topo_op = std::make_shared<ops::SteinerTopo>(
        bp.data_collections->conn.flat_net2pin_map.cpu(),
        bp.data_collections->conn.flat_net2pin_start_map.cpu(),
        /*ignore_net_degree=*/100, "FLUTE", /*deterministic_flag=*/true);
  }
  auto pos = bp.pos.detach().clone().requires_grad_(true);
  auto pin_pos = (*bp.op_collections.pin_pos_op)(pos);
  bp.op_collections.steiner_topo_op->rebuild_tree(pin_pos.detach(), /*resolve_l_directions=*/false);
  if (bp.op_collections.steiner_topo_op->flat_pin_from.defined()) {
    bp.op_collections.steiner_topo_op->edge_l_directions =
        torch::zeros({bp.op_collections.steiner_topo_op->flat_pin_from.numel()}, torch::kUInt8);
  }

  LShapeTargets targets;
  targets.supply_original_h = torch::full({4, 4}, 0.5f, torch::kFloat32);
  targets.supply_original_v = torch::full({4, 4}, 0.5f, torch::kFloat32);
  targets.fix_usage_map_h = torch::full({4, 4}, 0.45f, torch::kFloat32);
  targets.fix_usage_map_v = torch::full({4, 4}, 0.45f, torch::kFloat32);
  model.init_l_shape_routability(/*wire_width=*/1.0, 4, 4, targets);
  model.start_l_shape_weight_controller(/*iteration=*/10);

  auto evalLShape = [&](const torch::Tensor& eval_pos, double wl_grad_scale) -> double {
    auto p = eval_pos.detach().clone().requires_grad_(true);
    p.mutable_grad() = torch::ones_like(p);
    auto base_obj = torch::tensor(1.0f, p.options());
    auto wl_grad_raw = torch::full_like(p, static_cast<float>(wl_grad_scale));
    (void)model.apply_l_shape_gradient(p, base_obj, wl_grad_raw);
    return model.l_shape_routability_weight.item<double>();
  };

  // Call 1 at outer iteration 10: auto-initializes weight from target_weight.
  const double w_iter10_call1 = evalLShape(pos, 1.0);
  check(model.l_shape_weight_initialized && w_iter10_call1 > 0.0,
        "first L-shape evaluation must initialize positive weight");

  // Calls 2 & 3 at the SAME outer iteration 10 with drastically different WL grad norms
  // (simulating Armijo backtracking line-search trials): weight MUST stay bit-exact invariant.
  const double w_iter10_call2 = evalLShape(pos, 4.0);
  const double w_iter10_call3 = evalLShape(pos, 0.25);
  check(w_iter10_call2 == w_iter10_call1 && w_iter10_call3 == w_iter10_call1,
        "L-shape weight mutated during repeated line-search probes in outer iteration 10: " +
            std::to_string(w_iter10_call1) + " -> " + std::to_string(w_iter10_call2) + " -> " +
            std::to_string(w_iter10_call3));

  // Advance to accepted outer iteration 11: call 1 adapts ONCE via EMA, calls 2-3 stay frozen.
  model.set_l_shape_outer_iteration(11);
  const double w_iter11_call1 = evalLShape(pos, 4.0);
  check(w_iter11_call1 != w_iter10_call1,
        "L-shape weight failed to adapt on new accepted outer iteration 11");
  const double w_iter11_call2 = evalLShape(pos, 0.25);
  const double w_iter11_call3 = evalLShape(pos, 8.0);
  check(w_iter11_call2 == w_iter11_call1 && w_iter11_call3 == w_iter11_call1,
        "L-shape weight mutated during repeated probes in outer iteration 11");

  // LR probe mode (no active outer iteration): estimate_initial_learning_rate performs two
  // obj_and_grad_fn probes with L-shape active and MUST leave l_shape_routability_weight bit-exact invariant.
  model.enable_l_shape_routability = true;
  model.set_l_shape_outer_iteration(std::nullopt);
  const double w_before_lr = model.l_shape_routability_weight.item<double>();
  auto lr_pos = pos.detach().clone().requires_grad_(true);
  const auto lr_est = model.estimate_initial_learning_rate(lr_pos, 0.01);
  check(std::isfinite(lr_est.item<double>()) && lr_est.item<double>() > 0.0,
        "estimate_initial_learning_rate must return finite positive LR");
  const double w_after_lr = model.l_shape_routability_weight.item<double>();
  check(w_after_lr == w_before_lr,
        "L-shape weight mutated during LR probe evaluation: " + std::to_string(w_before_lr) +
            " -> " + std::to_string(w_after_lr));

  // Uninitialized LR probe right after reset_l_shape_weight_state(): call 1 calibrates anchor,
  // call 2 (second finite-difference probe with null outer iteration) stays bit-exact frozen.
  model.reset_l_shape_weight_state();
  model.set_l_shape_outer_iteration(std::nullopt);
  const double w_lr_probe1 = evalLShape(pos, 1.0);
  const double w_lr_probe2 = evalLShape(pos, 5.0);
  check(w_lr_probe1 > 0.0 && w_lr_probe2 == w_lr_probe1,
        "uninitialized LR probes must share the exact same calibrated L-shape weight");

  std::filesystem::remove_all(rdir);
  std::cout << "[PASS] L-shape weight invariance oracle: bit-exact across line-search & LR probes "
            << "(iter10=" << w_iter10_call1 << ", iter11=" << w_iter11_call1 << ")\n";
}

python_interface::PlaceDBTiming makeGenericBufferTiming(bool include_plain_buffers) {
  python_interface::PlaceDBTiming t;
  t.buffer_main_type_index = -1;
  t.buffer_main_type_candidate_indices.clear();

  using ArcInfo = decltype(t.flat_libarc_info)::value_type;
  struct CellSpec {
    std::string name;
    int32_t main_id;
    int32_t size_idx;
    std::vector<std::string> pins;
    std::vector<double> caps;
    std::vector<ArcInfo> arcs;
    double base_delay;
    double cap_slope;
  };
  std::vector<CellSpec> specs;
  // Non-buffer / disallowed cells that must always be excluded:
  specs.push_back({"MY_INV_4X", 1, 4, {"A", "Y"}, {0.004, 0.0}, {{"A", "Y", 0, 0, -1, 0}}, 14.0, 220.0});
  specs.push_back({"MY_CLKBUF_4X", 2, 4, {"A", "Y"}, {0.004, 0.0}, {{"A", "Y", 0, 0, 1, 0}}, 15.0, 200.0});
  specs.push_back({"MY_TBUF_4X",
                   3,
                   4,
                   {"A", "EN", "Y"},
                   {0.004, 0.003, 0.0},
                   {{"A", "Y", 0, 0, 1, 0}, {"EN", "Y", 0, 1, 0, 0}},
                   20.0,
                   240.0});
  specs.push_back({"MY_DLY_4X", 4, 4, {"A", "Y"}, {0.004, 0.0}, {{"A", "Y", 0, 0, 1, 0}}, 90.0, 300.0});

  if (include_plain_buffers) {
    // 5 generic PDK-neutral buffers listed intentionally out of drive-strength order.
    // Smaller cap_slope => stronger output drive.
    specs.push_back({"MY_BUF_8X", 0, 8, {"A", "Y"}, {0.008, 0.0}, {{"A", "Y", 0, 0, 1, 0}}, 18.0, 140.0});
    specs.push_back({"MY_BUF_1X", 0, 1, {"A", "Y"}, {0.002, 0.0}, {{"A", "Y", 0, 0, 1, 0}}, 22.0, 900.0});
    specs.push_back({"MY_BUF_16X", 0, 16, {"A", "Y"}, {0.014, 0.0}, {{"A", "Y", 0, 0, 1, 0}}, 19.0, 75.0});
    specs.push_back({"MY_BUF_2X", 0, 2, {"A", "Y"}, {0.003, 0.0}, {{"A", "Y", 0, 0, 1, 0}}, 20.0, 480.0});
    specs.push_back({"MY_BUF_4X", 0, 4, {"A", "Y"}, {0.005, 0.0}, {{"A", "Y", 0, 0, 1, 0}}, 19.0, 260.0});
  }

  t.cell_id_2_libpin_id_start.push_back(0);
  t.cell_id_2_arc_id_start.push_back(0);
  for (size_t cid = 0; cid < specs.size(); ++cid) {
    const auto& s = specs[cid];
    t.flat_libcell_names.push_back(s.name);
    t.flat_libcell_info.push_back({s.name, s.main_id, s.size_idx, 0});
    t.flat_libcell_width.push_back(1000.0 * std::max(1, s.size_idx));
    t.flat_libcell_height.push_back(1000.0);
    for (size_t p = 0; p < s.pins.size(); ++p) {
      t.flat_lib_pin_names.push_back(s.pins[p]);
      t.flat_lib_pin_cap.push_back(s.caps[p]);
    }
    t.cell_id_2_libpin_id_start.push_back(static_cast<int32_t>(t.flat_lib_pin_names.size()));
    for (auto arc : s.arcs) {
      arc.cell_id = static_cast<int32_t>(cid);
      t.flat_libarc_info.push_back(arc);
      t.flat_libarc_check_types.push_back(0);
      t.flat_libarc_is_latch_data.push_back(false);
      t.r_delay_luts.push_back(makeLinearLut(s.base_delay, s.cap_slope));
      t.f_delay_luts.push_back(makeLinearLut(s.base_delay * 0.96, s.cap_slope * 0.95));
      t.r_trans_luts.push_back(makeLinearLut(s.base_delay * 0.6, s.cap_slope * 1.1));
      t.f_trans_luts.push_back(makeLinearLut(s.base_delay * 0.55, s.cap_slope * 1.05));
    }
    t.cell_id_2_arc_id_start.push_back(static_cast<int32_t>(t.flat_libarc_info.size()));
  }
  return t;
}

void testPdkNeutralBufferDriveLibraryDiscovery() {
  // 1) Structural Liberty discovery with empty table_path and zero PDK-specific names.
  const auto timing = makeGenericBufferTiming(/*include_plain_buffers=*/true);
  const auto auto_lib = build_drive_library(timing, {});
  check(auto_lib.drives.size() == 4u,
        "structural discovery over 5 generic buffers must pick 4 drive tiers, got " +
            std::to_string(auto_lib.drives.size()));
  for (size_t i = 0; i < auto_lib.drives.size(); ++i) {
    const auto& d = auto_lib.drives[i];
    check(d.drive_type_id == static_cast<int64_t>(i), "sequential drive_type_id expected");
    check(d.master_name.rfind("MY_BUF_", 0) == 0,
          "disallowed non-buffer cell admitted: " + d.master_name);
    check(d.input_cap > 0.0 && d.delay > 0.0 && d.output_slew > 0.0,
          "characterized drive metrics must be positive for " + d.master_name);
    if (i > 0) {
      check(d.size_value > auto_lib.drives[i - 1].size_value,
            "discovered drive tiers must be ordered by ascending drive strength");
    }
  }
  check(auto_lib.device_lut.delay_lut.size(0) == 4 &&
            auto_lib.device_lut.output_slew_lut.size(0) == 4 &&
            auto_lib.device_lut.input_cap_by_size.size(0) == 4,
        "resampled device_lut must contain all 4 discovered tiers");

  // 2) Explicit JSON table referencing generic PDK-neutral master names.
  const auto jpath =
      std::filesystem::temp_directory_path() / ("ecc_drive_tbl_oracle_" + std::to_string(::getpid()) + ".json");
  {
    nlohmann::json payload = {
        {"schema", "ecc.discrete_buffer_drive_strength.v1"},
        {"units", {{"capacitance", "pf"}, {"time", "ps"}}},
        {"buffers",
         {
             {{"drive_type_id", 0}, {"master_name", "MY_BUF_1X"}, {"drive_strength", 1.0}},
             {{"drive_type_id", 1}, {"master_name", "MY_BUF_2X"}, {"drive_strength", 2.0}},
             {{"drive_type_id", 2}, {"master_name", "MY_BUF_4X"}, {"drive_strength", 4.0}},
             {{"drive_type_id", 3}, {"master_name", "MY_BUF_8X"}, {"drive_strength", 8.0}},
         }},
    };
    std::ofstream ofs(jpath);
    ofs << payload.dump(2);
  }
  const auto table_lib = build_drive_library(timing, jpath);
  std::filesystem::remove(jpath);
  check(table_lib.drives.size() == 4u && table_lib.drives[0].master_name == "MY_BUF_1X" &&
            table_lib.drives[1].master_name == "MY_BUF_2X" &&
            table_lib.drives[2].master_name == "MY_BUF_4X" &&
            table_lib.drives[3].master_name == "MY_BUF_8X",
        "explicit generic JSON drive-strength table must load exact configured masters");

  // 3) Fail-closed when Liberty contains zero legal plain non-inverting buffers.
  const auto empty_timing = makeGenericBufferTiming(/*include_plain_buffers=*/false);
  bool threw_no_buffers = false;
  try {
    (void)build_drive_library(empty_timing, {});
  } catch (const std::invalid_argument&) {
    threw_no_buffers = true;
  }
  check(threw_no_buffers, "build_drive_library must fail closed when no legal buffers exist");

  std::cout << "[PASS] PDK-neutral buffer library discovery oracle (";
  for (size_t i = 0; i < auto_lib.drives.size(); ++i) {
    if (i > 0) std::cout << ", ";
    std::cout << auto_lib.drives[i].master_name;
  }
  std::cout << ") + generic JSON table + fail-closed empty check\n";
}

}  // namespace

int main(int argc, char** argv) {
  const std::string mode = (argc > 1) ? argv[1] : "all";
  if (mode == "all" || mode == "--lshape") {
    testLShapeWeightOncePerOuterStepAndLrProbeInvariance();
  }
  if (mode == "all" || mode == "--buffer") {
    testPdkNeutralBufferDriveLibraryDiscovery();
  }
  return 0;
}
