// Tests Stage 6.1/6.3 incremental sizing gate & VT/quad DiscreteTimingOwner:
// 1. diff_sizing_action_mask for quad, up, down, vt, vt_fast, vt_slow.
// 2. common_incremental_sta_skip_reason & fill_sizing_eval_policy_for_model.
// 3. DiscreteTimingOwner::run_sizing with IncrementalSizingGate (cpp_incremental_sta)
//    including accepted beneficial action & zero-accept early break ("no_accepted_action").

#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/flows/detailed_place_timing.h>
#include <ecc_placeopt/flows/discrete/sizing_filter.h>
#include <ecc_placeopt/flows/discrete_timing_owner.h>
#include <ecc_placeopt/flows/flow_config.h>
#include <ecc_placeopt/flows/star_tdp.h>
#include <ecc_placeopt/legalizer.h>
#include <ecc_placeopt/non_linear_place.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/ops/routability/fast_egr_adapter.h>

#include "PlaceoptSession.h"
#include "../tiny_timing_design.hpp"

#include <torch/torch.h>

#include <cmath>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

python_interface::TimingLut makeTimingLut(double base, double d_slew, double d_cap) {
  python_interface::TimingLut lut;
  lut.dim = {2, 2};
  lut.axis1 = {0.0, 200.0};
  lut.axis2 = {0.0, 0.2};
  lut.values = {
      base,
      base + d_cap * 0.2,
      base + d_slew * 200.0,
      base + d_slew * 200.0 + d_cap * 0.2,
  };
  return lut;
}

struct SizingTestCircuit {
  python_interface::PlaceDB geom;
  std::optional<python_interface::PlaceDBTiming> timing;
};

SizingTestCircuit makeCircuit() {
  SizingTestCircuit c;
  auto& g = c.geom;
  c.timing.emplace();
  auto& t = *c.timing;

  g.dbu = 1000;
  g.num_nodes = 4;  // u0, u1, IN, OUT
  g.num_terminals = 0;
  g.num_terminal_NIs = 2;
  g.num_movable_pins = 4;
  g.xl = 0;
  g.yl = 0;
  g.xh = 120000;
  g.yh = 120000;
  g.row_height = 1000;
  g.site_width = 200;
  g.total_space_area = 120000.0 * 120000.0;
  for (int y = 0; y < 120000; y += 1000) g.rows.push_back({0, y, 120000, y + 1000});

  g.node_names = {"u0", "u1", "IN", "OUT"};
  g.node_master_names = {"BUF_X1_HVT", "BUF_X1_HVT", "PI", "PO"};
  g.node_x = {10000, 100000, 0, 110000};
  g.node_y = {50000, 50000, 50000, 50000};
  g.node_size_x = {2000, 2000, 0, 0};
  g.node_size_y = {1000, 1000, 0, 0};
  g.node_orient = {"R0", "R0", "R0", "R0"};
  g.node2orig_node_map = {0, 1, 2, 3};
  g.node_is_hard_macro = {false, false, false, false};
  g.macro_writeback_candidate = {false, false, false, false};

  g.pin_names = {"u0:A", "u0:Y", "u1:A", "u1:Y", "IN:P", "OUT:P"};
  g.pin_direct = {"INPUT", "OUTPUT", "INPUT", "OUTPUT", "OUTPUT", "INPUT"};
  g.pin_offset_x = {0, 0, 0, 0, 0, 0};
  g.pin_offset_y = {0, 0, 0, 0, 0, 0};
  g.pin2node_map = {0, 0, 1, 1, 2, 3};
  g.pin2net_map = {0, 1, 1, 2, 0, 2};

  g.net_names = {"n_in", "n_long", "n_out"};
  g.net_weights = {1, 1, 1};
  g.net2pin_map = {{4, 0}, {1, 2}, {3, 5}};
  g.flat_net2pin_map = {4, 0, 1, 2, 3, 5};
  g.flat_net2pin_start_map = {0, 2, 4, 6};
  g.node2pin_map = {{0, 1}, {2, 3}, {4}, {5}};
  g.flat_node2pin_map = {0, 1, 2, 3, 4, 5};
  g.flat_node2pin_start_map = {0, 2, 4, 5, 6};

  t.timing_schema_version = 3;
  {
    auto& sp = t.timing_sparse;
    sp.present = true;
    sp.early = false;
    sp.domains = {"clk"};
    sp.tags = {"default"};
    sp.launch_tags = {"default"};
    auto add_i64 = [&](const char* name, std::vector<int64_t> v, int cols = 0) {
      sp.arrays.emplace_back(name, python_interface::SparseTimingArray{std::move(v), cols});
    };
    auto add_u8 = [&](const char* name, std::vector<uint8_t> v, int cols = 0) {
      sp.arrays.emplace_back(name, python_interface::SparseTimingArray{std::move(v), cols});
    };
    auto add_f64 = [&](const char* name, std::vector<double> v, int cols = 0) {
      sp.arrays.emplace_back(name, python_interface::SparseTimingArray{std::move(v), cols});
    };
    add_f64("pin_reference_cap", std::vector<double>(12, 0.0), 2);
    add_i64("pin_state_start", {0, 1, 2, 3, 4, 5, 6});
    add_i64("state_pin", {0, 1, 2, 3, 4, 5});
    add_i64("state_domain", {0, 0, 0, 0, 0, 0});
    add_i64("state_tag", {0, 0, 0, 0, 0, 0});
    add_i64("state_launch_tag", {0, 0, 0, 0, 0, 0});
    add_i64("state_source_type", {1, 1, 1, 1, 1, 1});
    add_i64("state_role", {0, 0, 0, 0, 0, 0});
    add_i64("state_level", {1, 2, 3, 4, 0, 5});
    add_i64("state_slew_group", {0, 1, 2, 3, 4, 5});
    add_u8("state_valid", {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, 2);
    add_u8("state_seed", {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0}, 2);
    add_f64("state_reference",
            {-2e8, -2e8, 0.0, 0.0, -2e8, -2e8, 0.0, 0.0, -2e8, -2e8, 0.0, 0.0,
             -2e8, -2e8, 0.0, 0.0, 0.0,  0.0,  10., 10., -2e8, -2e8, 0.0, 0.0},
            4);
    add_i64("net_edges", {0, 4, 0, 2, 1, 2, 5, 3, 5}, 3);
    add_i64("net_transition_mask", {9, 9, 9});
    add_f64("net_threshold_adjustments", {0., 0., 1., 1., 0., 0., 1., 1., 0., 0., 1., 1.}, 4);
    add_i64("cell_edges", {0, 0, 1, 1, 2, 3}, 3);
    add_i64("cell_transition_mask", {9, 9});
    add_i64("slew_only_cell_edges", {}, 3);
    add_i64("slew_only_cell_transition_mask", {});
    add_i64("check_index", {5, 0, -1, 0, -1, 0, 1}, 7);
    add_f64("check_values", {10.0, 0.0, 0.0, 10.0}, 4);
    add_i64("context_state", {});
  }
  t.r_unit = 5.0;
  t.c_unit = 1.0e-3;
  t.net2driver_pin_map = {4, 1, 3};
  // Four variants in one main_id ("BUF"):
  //   id 0: size=1, vt=0 (HVT - slowest, smallest)
  //   id 1: size=1, vt=1 (LVT - faster, higher leakage)
  //   id 2: size=4, vt=0 (HVT - strong drive, lower cap slope)
  //   id 3: size=4, vt=1 (LVT - fastest strong drive)
  t.flat_libcell_names = {"BUF_X1_HVT", "BUF_X1_LVT", "BUF_X4_HVT", "BUF_X4_LVT"};
  t.flat_libcell_info = {
      {"BUF_X1_HVT", 0, 1, 0},
      {"BUF_X1_LVT", 0, 1, 1},
      {"BUF_X4_HVT", 0, 4, 0},
      {"BUF_X4_LVT", 0, 4, 1},
  };
  t.flat_libcell_width = {2000.0, 2000.0, 4000.0, 4000.0};
  t.flat_libcell_height = {1000.0, 1000.0, 1000.0, 1000.0};
  t.flat_libcell_leakage = {1.0, 2.0, 4.0, 6.0};
  t.main_id_2_cell_id_start = {0, 4};
  t.flat_libcell_main_id2size_vt_limit = {{"BUF", 2, 2}};
  t.main_id_is_sizeable = {true};
  t.buffer_main_type_index = 0;
  t.buffer_main_type_status = "ok";
  t.buffer_main_type_candidate_indices = {0};

  t.cell_id_2_libpin_id_start = {0, 2, 4, 6, 8};
  t.cell_id_2_arc_id_start = {0, 1, 2, 3, 4};
  t.flat_lib_pin_names = {"A", "Y", "A", "Y", "A", "Y", "A", "Y"};
  t.flat_lib_pin_offset_x = {0, 0, 0, 0, 0, 0, 0, 0};
  t.flat_lib_pin_offset_y = {0, 0, 0, 0, 0, 0, 0, 0};
  t.flat_lib_pin_cap = {0.004, 0.0, 0.004, 0.0, 0.012, 0.0, 0.012, 0.0};
  t.flat_lib_pin_rcap = t.flat_lib_pin_cap;
  t.flat_lib_pin_fcap = t.flat_lib_pin_cap;
  t.flat_lib_pin_cap_limit = {0.0, 0.25, 0.0, 0.25, 0.0, 0.50, 0.0, 0.50};
  t.flat_lib_pin_slew_limit = {250.0, 250.0, 250.0, 250.0, 250.0, 250.0, 250.0, 250.0};
  t.outcaps = {0.02};
  t.out_rcaps = t.outcaps;
  t.out_fcaps = t.outcaps;
  t.inst_main_id = {0, 0, -1, -1};
  t.inst_libcell_offset = {0, 0, 0, 0};  // both start at BUF_X1_HVT
  t.pin_2_libpin_offset = {0, 1, 0, 1, -1, -1};

  t.flat_libarc_info = {
      {"A", "Y", 0, 0, 1, 0},
      {"A", "Y", 1, 0, 1, 0},
      {"A", "Y", 2, 0, 1, 0},
      {"A", "Y", 3, 0, 1, 0},
  };
  t.flat_libarc_check_types = {0, 0, 0, 0};
  t.flat_libarc_is_latch_data = {false, false, false, false};
  t.r_delay_luts = {
      makeTimingLut(40.0, 0.1, 400.0),  // X1_HVT: high delay & load slope
      makeTimingLut(25.0, 0.1, 300.0),  // X1_LVT: much faster
      makeTimingLut(28.0, 0.1, 80.0),   // X4_HVT: strong drive
      makeTimingLut(18.0, 0.08, 60.0),  // X4_LVT: fastest
  };
  t.f_delay_luts = t.r_delay_luts;
  t.r_trans_luts = {
      makeTimingLut(15.0, 0.2, 500.0),
      makeTimingLut(11.0, 0.2, 350.0),
      makeTimingLut(10.0, 0.2, 120.0),
      makeTimingLut(8.0, 0.15, 90.0),
  };
  t.f_trans_luts = t.r_trans_luts;
  t.r_check_luts = {makeTimingLut(5.0, 0.0, 0.0), makeTimingLut(5.0, 0.0, 0.0),
                    makeTimingLut(5.0, 0.0, 0.0), makeTimingLut(5.0, 0.0, 0.0)};
  t.f_check_luts = t.r_check_luts;

  t.start_points = {4};
  t.inrdelays = {0.0};
  t.infdelays = {0.0};
  t.inrtrans = {10.0};
  t.inftrans = {10.0};
  t.end_points = {5};
  t.endpoints_max = {{{true, true}, {0, 0}}};
  t.endpoints_rRAT = {10.0};  // Tight RAT so X1_HVT violates and sizing helps
  t.endpoints_fRAT = {10.0};
  t.backend_endpoint_rSlew = {20.0};
  t.backend_endpoint_fSlew = {20.0};

  t.flat_inst_arcs_by_level = {
      {0, 1, 0, 0, 1, 0, 0, 0},
      {2, 3, 0, 0, 1, 0, 0, 1},
  };
  t.flat_inst_arcs_by_level_start = {0, 0, 1, 2};
  t.net_flat_arcs = {{4, 0}, {1, 2}, {3, 5}};
  t.net_flat_arcs_start = {0, 1, 2, 3};
  t.inst_topo_start = {0, 0, 1, 2};
  t.inst_topo_ids = {0, 1};
  t.inst_flat_arcs_start = {0, 1, 2, 2, 2};
  t.inst_flat_arcs = {0, 1};
  t.pin_to_inst_id = {0, 0, 1, 1, -1, -1};
  t.pin_to_node_id = {0, 0, 1, 1, 2, 3};
  t.arc_src_pin = {0, 2, 4, 1, 3};
  t.arc_dst_pin = {1, 3, 0, 2, 5};
  t.arc_inst_id = {0, 1, -1, -1, -1};
  t.arc_libcell_id = {0, 0, -1, -1, -1};
  t.arc_libarc_id = {0, 0, -1, -1, -1};
  t.arc_sense = {1, 1, 0, 0, 0};
  t.arc_type = {0, 0, 0, 0, 0};
  t.arc_offset = {0, 0, -1, -1, -1};

  t.flat_pin_to_graph_start = {0, 1, 2, 3, 4, 5, 5};
  t.flat_pin_to_graph = {0, 3, 1, 4, 2};
  t.flat_pin_to_graph_start_reverse = {0, 1, 2, 3, 4, 4, 5};
  t.flat_pin_to_graph_reverse = {2, 0, 3, 1, 4};

  t.pin_pred_start = {0, 1, 2, 3, 3, 4};
  t.pin_pred_pin = {4, 0, 1, 2, 3};
  t.pin_pred_arc_id = {-1, 0, -1, 1, -1};
  t.pin_succ_start = {0, 1, 2, 3, 4, 5, 5};
  t.pin_succ_pin = {1, 2, 3, 5, 0};
  t.pin_succ_arc_id = {0, -1, 1, -1, -1};
  return c;
}

ecc_placeopt::PlaceOptConfig makeConfig(const std::filesystem::path& rdir) {
  return ecc_placeopt::parse_placeopt_config_json({
      {"place_io_engine", "ecc"},
      {"dtype", "float32"},
      {"gpu", 0},
      {"num_threads", 1},
      {"random_seed", 7},
      {"deterministic_flag", 1},
      {"with_sta", 1},
      {"global_place_flag", 1},
      {"legalize_flag", 0},
      {"detailed_place_flag", 0},
      {"macro_place_flag", 0},
      {"enable_fillers", 0},
      {"random_center_init_flag", 0},
      {"gp_noise_ratio", 0.0},
      {"init_loc_perc_x", 0.5},
      {"init_loc_perc_y", 0.5},
      {"target_density", 0.7},
      {"stop_overflow", 0.01},
      {"num_bins_x", 8},
      {"num_bins_y", 8},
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
      {"routability_opt_flag", 0},
      {"l_shape_routability_flag", 0},
      {"timing_opt_enabled", 1},
      {"timing_hold_enabled", false},
      {"timing_eval_flag", 1},
      {"diff_timing_driven_placement", 1},
      {"differentiable_timing_obj", 1},
      {"enable_net_weighting", 0},
      {"timing_propagation_device", "cpu"},
      {"timing_surrogate_mode", "lut_only"},
      {"flow_kind", "placement"},
      {"placement_sizing_mode", "place_only"},
      {"sizing_parameterization", "real_size"},
      {"timing_action_gradient_mode", "lut_action"},
      {"timing_action_mode", "quad"},
      {"timing_opt_sizing_rounds", 3},
      {"timing_incremental_sizing_enable", true},
      {"timing_opt_area_cap_mode", "off"},
      {"discrete_gradient_topk_shared_budget_percent", 100.0},
      {"timing_action_selection_percent", 1.0},
      {"timing_opt_coefficients", {{"mode", "fixed"}, {"wns", 1.0}, {"tns", 1.0}, {"slew", 0.0}, {"cap", 0.0}}},
      {"overflow_reference_mode", "initial"},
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
          {{"num_bins_x", 8}, {"num_bins_y", 8}, {"iteration", 2},
           {"learning_rate", 0.01}, {"learning_rate_decay", 1.0},
           {"wirelength", "weighted_average"}, {"optimizer", "nesterov"},
           {"Llambda_density_weight_iteration", 2}, {"Lsub_iteration", 2}}
      }},
      {"result_dir", rdir.string()},
      {"base_design_name", "sizing_filter_test"},
  });
}

}  // namespace

int main() {
  using namespace ecc_placeopt;
  using namespace ecc_placeopt::flows;

  // 1. Action masks for quad, up, down, vt, vt_fast, vt_slow
  {
    const auto quad = diff_sizing_action_mask("quad");
    const auto up = diff_sizing_action_mask("up");
    const auto down = diff_sizing_action_mask("down");
    const auto vt = diff_sizing_action_mask("vt");
    const auto vt_fast = diff_sizing_action_mask("vt_fast");
    const auto vt_slow = diff_sizing_action_mask("vt_slow");
    TORCH_CHECK(quad == (std::array<bool, 4>{true, true, true, true}));
    TORCH_CHECK(up == (std::array<bool, 4>{true, false, false, true}));
    TORCH_CHECK(down == (std::array<bool, 4>{false, true, true, false}));
    TORCH_CHECK(vt == (std::array<bool, 4>{false, false, true, true}));
    TORCH_CHECK(vt_fast == (std::array<bool, 4>{false, false, false, true}));
    TORCH_CHECK(vt_slow == (std::array<bool, 4>{false, false, true, false}));
  }

  const auto rdir = std::filesystem::temp_directory_path() / "ecc_placeopt_test_sizing_filter";
  std::filesystem::remove_all(rdir);
  auto c = makeCircuit();
  PlaceOptConfig cfg = makeConfig(rdir);
  MacroPlaceDB placedb;
  placedb.init_db(cfg, c.geom, &*c.timing);

  NonLinearPlace placer(cfg, placedb);
  const auto& stage_cfg = cfg.gp.stages.at(0);
  auto model = std::make_unique<PlaceObj>(
      0.0, cfg, placedb, *placer.data_collections,
      placer.op_collections, stage_cfg);
  placer.refresh_live_timing_topology(cfg, placedb, placer.pos);

  // Use the live technology stack to route the synthetic timing graph.
  {
    namespace fs = std::filesystem;
    fs::create_directories(rdir);
    test_support::writeTinyTimingDesign(rdir);
    test_support::addThirdRoutingLayer(rdir);
    TORCH_CHECK(ecc_placeopt_native::initConfig({rdir / "db.json", "", ""}) &&
                ecc_placeopt_native::initTechLef(rdir / "tech.lef") &&
                ecc_placeopt_native::initLef({rdir / "cells.lef"}) &&
                ecc_placeopt_native::readDef(rdir / "design.def"));
    auto dp = cfg;
    dp.io.design_inputs.tech_lef_path = (rdir / "tech.lef").string();
    dp.io.design_inputs.lef_paths = {rdir / "cells.lef"};
    dp.gp.detailed_place_timing_weight_flag = true;
    dp.gp.detailed_place_timing_weight_mode = DetailedPlaceTimingWeightMode::StarTdp;
    dp.timing.star.exact_egr_rc_calibration = true;
    const auto table = rdir / "dp.captab";
    test_support::writeText(table, test_support::kThermalTable);
    auto& d = dp.discrete;
    d.s5b1_cone_opt_captbl_file = table.string();
    d.s5b1_cone_opt_strict_captbl = true;
    d.s5b1_cone_opt_min_route_layer = 0;
    d.s5b1_cone_opt_max_route_layer = 1;
    const auto pins = (*placer.op_collections.pin_pos_op)(placer.pos);
    const auto cap = torch::full({6}, 0.001, torch::kFloat64);
    for (const auto [temperature, expected] : {std::pair{0., 27.}, {25., 30.}, {125., 42.}}) {
      d.s5b1_cone_opt_late_temperature_c = temperature;
      const auto result = ops::compute_exact_egr_star_tdp_calibration(dp, placedb, pins, {cap, cap, cap}, {});
      TORCH_CHECK(result.active && result.routed_nets > 0 && !result.seg_rc_cal.segs.empty(),
                  "missing live StarTdp segments");
      for (const auto& seg : result.seg_rc_cal.segs) {
        TORCH_CHECK(std::abs(seg.r_per_um - expected) < 1e-5, "incorrect drawn-width R ", seg.r_per_um);
      }
    }
    auto wave = [&] {
      return evaluate_star_tdp_adjoints(*model, dp, placedb, *placer.data_collections,
                                        placer.op_collections, placer.pos, "post_crit_hop_wave");
    };
    const auto cold = wave();
    const auto warm = wave();
    TORCH_CHECK(cold.egr_calibrated && !cold.egr_cache_hit && warm.egr_cache_hit,
                "DP did not reuse a compatible ExactEGR calibration");
    const auto timestamp = fs::last_write_time(table);
    test_support::writeText(table, std::string(fs::file_size(table), 'x'));
    fs::last_write_time(table, timestamp);
    bool failed = false;
    try {
      (void)evaluate_detailed_place_guidance(model.get(), dp, placedb, *placer.data_collections,
                                              placer.op_collections, placer.pos, "post_crit_hop_wave");
    } catch (const std::runtime_error& error) {
      failed = std::string_view(error.what()).starts_with("strict_captbl:");
    }
    TORCH_CHECK(failed, "DP reused stale calibration or swallowed a strict CapTable failure");
    invalidate_dp_exact_egr_cache();
    ecc_placeopt_native::resetData();
  }

  // 2. common_incremental_sta_skip_reason checks
  {
    TORCH_CHECK(!common_incremental_sta_skip_reason(cfg, *model).has_value(),
                "expected incremental STA eligible on CPU setup-only model");
    PlaceOptConfig pruned = cfg;
    pruned.timing.critical_endpoint_pruning_mode = PruningMode::Dynamic;
    TORCH_CHECK(common_incremental_sta_skip_reason(pruned, *model) == std::optional<std::string>("critical_endpoint_pruning_active"));
  }

  // 3. DiscreteTimingOwner + IncrementalSizingGate quad run + zero-accept early break
  {
    DiscreteTimingOwner owner(cfg, placedb, *placer.data_collections, placer.op_collections);
    ops::SizingWindowGeometry geometry(*placer.data_collections, placedb, placer.pos);
    const auto mask = diff_sizing_action_mask("quad");
    const auto summary = owner.run_sizing(*model, placer.pos, geometry, /*capacity=*/1e12, mask);
    TORCH_CHECK(summary.contains("rounds") && summary["rounds"].is_array() && !summary["rounds"].empty());
    TORCH_CHECK(!summary["rounds"].front().contains("actions")
                    && !summary["rounds"].front().contains("applied_instance_ids")
                    && !summary["rounds"].front().contains("applied_cell_ids"),
                "sizing_round_action_trace must default to false");
    bool saw_cpp_inc = false;
    bool saw_cache_hit = false;
    for (const auto& round : summary["rounds"]) {
      if (round.contains("incremental_commit")) {
        const auto& ic = round["incremental_commit"];
        if (ic.value("input_count", int64_t{0}) > 0) {
          TORCH_CHECK(ic.value("status", std::string()) == "ok", summary.dump());
          TORCH_CHECK(ic.contains("engine_build_ms") && ic.contains("evaluated_count"), summary.dump());
          saw_cpp_inc = true;
          if (ic.value("cache_hit", false)) saw_cache_hit = true;
        }
      }
    }
    TORCH_CHECK(saw_cpp_inc, summary.dump());
    TORCH_CHECK(saw_cache_hit, summary.dump());
    TORCH_CHECK(summary.value("best_round", int64_t{0}) >= 1, summary.dump());
    TORCH_CHECK(summary["best_loss"].get<double>() < summary["initial_loss"].get<double>(), summary.dump());
    const std::string stop_reason = summary.value("stop_reason", std::string());
    TORCH_CHECK(stop_reason == "no_accepted_action" || stop_reason == "rounds_complete", stop_reason);
  }

  // 4. Subsequent pass when already at fastest/strongest should hit zero-accept early break
  {
    auto c_fast = makeCircuit();
    c_fast.timing->inst_libcell_offset = {3, 3, 0, 0};  // already BUF_X4_LVT
    PlaceOptConfig cfg_vt = makeConfig(rdir / "vt_pass");
    MacroPlaceDB db_fast;
    db_fast.init_db(cfg_vt, c_fast.geom, &*c_fast.timing);
    NonLinearPlace pl_fast(cfg_vt, db_fast);
    auto m_fast = std::make_unique<PlaceObj>(
        0.0, cfg_vt, db_fast, *pl_fast.data_collections,
        pl_fast.op_collections, stage_cfg);
    pl_fast.refresh_live_timing_topology(cfg_vt, db_fast, pl_fast.pos);

    DiscreteTimingOwner owner_fast(cfg_vt, db_fast, *pl_fast.data_collections, pl_fast.op_collections);
    ops::SizingWindowGeometry geometry_fast(*pl_fast.data_collections, db_fast, pl_fast.pos);
    const auto summary_vt_fast = owner_fast.run_sizing(
        *m_fast, pl_fast.pos, geometry_fast, /*capacity=*/1e12,
        diff_sizing_action_mask("vt_fast"));
    TORCH_CHECK(summary_vt_fast.value("stop_reason", std::string()) == "no_accepted_action",
                summary_vt_fast.dump());
    TORCH_CHECK(summary_vt_fast["rounds"].size() == 1, summary_vt_fast.dump());
    TORCH_CHECK(!summary_vt_fast["rounds"].front().contains("actions"), summary_vt_fast.dump());
  }

  // 5. Explicit ECC_PLACEOPT_SIZING_ROUND_ACTION_TRACE=1 emits per-round actions & applied IDs
  {
    auto c_trace = makeCircuit();
    PlaceOptConfig cfg_trace = makeConfig(rdir / "trace_on");
    MacroPlaceDB db_trace;
    db_trace.init_db(cfg_trace, c_trace.geom, &*c_trace.timing);
    NonLinearPlace pl_trace(cfg_trace, db_trace);
    auto m_trace = std::make_unique<PlaceObj>(
        0.0, cfg_trace, db_trace, *pl_trace.data_collections,
        pl_trace.op_collections, stage_cfg);
    pl_trace.refresh_live_timing_topology(cfg_trace, db_trace, pl_trace.pos);

    auto env_trace = ecc_placeopt::runtime_env();
    env_trace.sizing_round_action_trace = true;
    ecc_placeopt::set_runtime_env(env_trace);
    struct RestoreEnv {
      ~RestoreEnv() { ecc_placeopt::refresh_runtime_env(); }
    } restore_env;

    DiscreteTimingOwner owner_trace(cfg_trace, db_trace, *pl_trace.data_collections, pl_trace.op_collections);
    ops::SizingWindowGeometry geometry_trace(*pl_trace.data_collections, db_trace, pl_trace.pos);
    const auto summary_trace = owner_trace.run_sizing(
        *m_trace, pl_trace.pos, geometry_trace, /*capacity=*/1e12, diff_sizing_action_mask("quad"));
    TORCH_CHECK(!summary_trace["rounds"].empty(), summary_trace.dump());
    const auto& r0 = summary_trace["rounds"].front();
    TORCH_CHECK(r0.contains("actions") && r0.contains("applied_instance_ids") && r0.contains("applied_cell_ids"),
                r0.dump());
  }

  // The incremental gate accepts against the same enabled and balanced terms as PlaceObj.
  {
    cfg.timing.timing_objective_lane = TimingObjectiveLane::TimingSlewCapLeakage;
    model->timing_grad_balance_weight = 2.5;
    model->timing_slew_weight = 2.;
    model->timing_cap_weight = 4.;
    model->timing_leakage_weight = 6.;
    model->timing_grad_balance_summary.enabled_terms.reset();
    auto weights = [&] {
      dreamplace::IncrementalSizingEngine::EvalPolicy policy;
      fill_sizing_eval_policy_for_model(*model, placedb, *placer.data_collections, cfg, nullptr,
          1e12, placedb.num_pins(), static_cast<int>(c.timing->flat_libcell_names.size()), policy);
      return std::array<double, 4>{policy.timing_weight, policy.slew_weight, policy.cap_weight, policy.leakage_weight};
    };
    TORCH_CHECK(weights() == (std::array<double, 4>{2.5, 5., 10., 15.}));
    cfg.discrete.placement_sizing_mode = PlacementSizingMode::SizeOnly;
    TORCH_CHECK(weights() == (std::array<double, 4>{2.5, 2., 4., 6.}));
    model->timing_grad_balance_summary.enabled_terms = std::vector<std::string>{"timing", "cap"};
    cfg.timing.timing_objective_lane = TimingObjectiveLane::TimingSlewCap;
    TORCH_CHECK(weights() == (std::array<double, 4>{2.5, 2., 10., 0.}));
  }

  // 6. Restore verification relative tolerance tracks EarlyStopConfig (exact stays 1e-5).
  {
    TORCH_CHECK(std::abs(sizing_restore_relative_tolerance(nullptr) - 1.0e-5) < 1e-12,
                "null early-stop config must keep exact 1e-5 restore tolerance");
    dreamplace::IncrementalSizingEngine::EarlyStopConfig exact_cfg;
    exact_cfg.relative_arc_delay_tolerance = 0.0;
    exact_cfg.relative_slew_tolerance = 0.0;
    exact_cfg.relative_arrival_tolerance = 0.0;
    TORCH_CHECK(std::abs(sizing_restore_relative_tolerance(&exact_cfg) - 1.0e-5) < 1e-12,
                "exact-mode early-stop config must keep 1e-5 restore tolerance");

    dreamplace::IncrementalSizingEngine::EarlyStopConfig default_cfg;
    const double default_tol = sizing_restore_relative_tolerance(&default_cfg);
    TORCH_CHECK(std::abs(default_tol - 5.0e-4) < 1e-12,
                "default 1e-4 slew early-stop must yield 5e-4 restore tolerance, got ", default_tol);
    // Regression check: 7.21e-5 early-stop slew residual must pass.
    TORCH_CHECK(7.21e-5 < default_tol, "default restore tolerance must cover 7.21e-5 early-stop slew drift");

    dreamplace::IncrementalSizingEngine::EarlyStopConfig wider_cfg = default_cfg;
    wider_cfg.relative_arc_delay_tolerance = 2.0e-4;
    TORCH_CHECK(std::abs(sizing_restore_relative_tolerance(&wider_cfg) - 1.0e-3) < 1e-12,
                "wider arc-delay early-stop tolerance must scale restore tolerance by 5x");
  }

  // 7. StarTdp bounded-concentration active-support lambda (healthy GP1 pull +
  //    K<<N singularity immunity) & p99 per-cell force envelope bound.
  {
    const int64_t N = 1000;
    auto wl_grad = torch::ones({2 * N}, torch::kFloat64);  // |g_wl_x| + |g_wl_y| = 2.0 per cell
    auto t_full = torch::full({2 * N}, 0.5, torch::kFloat64);  // |g_t_x| + |g_t_y| = 1.0 on all N cells
    const auto full_res = flows::compute_active_support_lambda_ratio(t_full, wl_grad, N, N, 0.15);
    TORCH_CHECK(full_res.active_cells == N && std::abs(full_res.ratio - 2.0) < 1e-9,
                "full-chip active ratio must equal 2.0, got ", full_res.ratio);

    // Healthy GP1 critical cone (K=400 out of N=1000, concentration 2.5x <= 2.5x):
    // must preserve full chip-level wl_l1_all / timing_l1 = 2000/400 = 5.0 (zero GP1 starvation!).
    auto t_gp1 = torch::zeros({2 * N}, torch::kFloat64);
    t_gp1.narrow(0, 0, 400).fill_(0.5);
    t_gp1.narrow(0, N, 400).fill_(0.5);
    const auto gp1_res = flows::compute_active_support_lambda_ratio(t_gp1, wl_grad, N, N, 0.15);
    TORCH_CHECK(gp1_res.active_cells == 400 && std::abs(gp1_res.ratio - 5.0) < 1e-9,
                "healthy GP1 cone (K/N=0.40) must keep full chip-level ratio 5.0, got ", gp1_res.ratio);

    // Sparse tail (K=10 out of N=1000, N/K=100x): GP1 default concentration capped at 2.5x ->
    // ratio == 2.5 * 2.0 = 5.0 (40x smaller than raw 200.0; invariant as K -> 1!),
    // and post-S5B1 restart bound (1.5x) caps ratio cleanly at 3.0 (preventing os__cdbus spike).
    auto t_sparse = torch::zeros({2 * N}, torch::kFloat64);
    t_sparse.narrow(0, 0, 10).fill_(0.5);
    t_sparse.narrow(0, N, 10).fill_(0.5);
    const auto sparse_res = flows::compute_active_support_lambda_ratio(t_sparse, wl_grad, N, N, 0.15);
    TORCH_CHECK(sparse_res.active_cells == 10 && std::abs(sparse_res.ratio - 5.0) < 1e-9,
                "sparse K<<N tail must cap GP1 concentration at 2.5x (ratio 5.0), got ", sparse_res.ratio);
    const auto post_s5b1_res = flows::compute_active_support_lambda_ratio(t_sparse, wl_grad, N, N, 0.15, 8.0, 1.5);
    TORCH_CHECK(post_s5b1_res.active_cells == 10 && std::abs(post_s5b1_res.ratio - 3.0) < 1e-9,
                "post-S5B1 sparse tail must cap concentration at 1.5x (ratio 3.0), got ", post_s5b1_res.ratio);

    auto t_tiny = torch::zeros({2 * N}, torch::kFloat64);
    t_tiny[0] = 0.5;
    t_tiny[N] = 0.5;
    const auto tiny_res = flows::compute_active_support_lambda_ratio(t_tiny, wl_grad, N, N, 0.15);
    TORCH_CHECK(tiny_res.active_cells == 1 && std::abs(tiny_res.ratio - sparse_res.ratio) < 1e-9,
                "K=1 tail must stay invariant at 5.0 (no 2000x singularity), got ", tiny_res.ratio);

    // Single-cell HFN outlier immunity (#347): 1 extreme driver (500x) among 200 active cells
    // must NOT collapse the global lambda ratio (p99 ignores the lone 0.5% outlier).
    auto t_single_outlier = torch::zeros({2 * N}, torch::kFloat64);
    t_single_outlier.narrow(0, 0, 200).fill_(0.5);
    t_single_outlier.narrow(0, N, 200).fill_(0.5);
    t_single_outlier[0] = 500.0;
    t_single_outlier[N] = 500.0;
    const double eff_k = 0.15;
    const auto single_res =
        flows::compute_active_support_lambda_ratio(t_single_outlier, wl_grad, N, N, eff_k, 25.0);
    TORCH_CHECK(std::abs(single_res.ratio - single_res.raw_active_ratio) < 1e-9,
                "single-cell HFN outlier must not collapse global p99 lambda ratio");

    // Systemic p99 force envelope cap: 5 extreme cells (2.5% > 1%) among 200 active cells
    // MUST still be bounded by the requested p99 force cap.
    auto t_spike = torch::zeros({2 * N}, torch::kFloat64);
    t_spike.narrow(0, 0, 200).fill_(0.5);
    t_spike.narrow(0, N, 200).fill_(0.5);
    t_spike.narrow(0, 0, 5).fill_(500.0);
    t_spike.narrow(0, N, 5).fill_(500.0);
    const auto spike_res = flows::compute_active_support_lambda_ratio(t_spike, wl_grad, N, N, eff_k, 4.0);
    const double p99_cell_force_mult = eff_k * spike_res.ratio * spike_res.p99_rel_cell_force;
    TORCH_CHECK(p99_cell_force_mult <= 4.0 + 1e-9 && spike_res.ratio < spike_res.raw_active_ratio,
                "p99 per-cell force envelope must bound systemic spike <= 4x, got ", p99_cell_force_mult);
  }

  // 8. DP adaptive tau_ps, T_clk-proportional positive slack margin, and WNS==0 active guidance.
  {
    TORCH_CHECK(std::abs(flows::compute_dp_adaptive_tau_ps(0.0) - 10.0) < 1e-9);
    TORCH_CHECK(std::abs(flows::compute_dp_adaptive_tau_ps(-50.0) - 10.0) < 1e-9);
    TORCH_CHECK(std::abs(flows::compute_dp_adaptive_tau_ps(-400.0) - 40.0) < 1e-9);
    TORCH_CHECK(std::abs(flows::compute_dp_adaptive_tau_ps(-1500.0) - 80.0) < 1e-9);

    TORCH_CHECK(std::abs(flows::compute_dp_slack_margin_ps(0.0) - 200.0) < 1e-9);
    TORCH_CHECK(std::abs(flows::compute_dp_slack_margin_ps(1200.0) - 200.0) < 1e-9);
    TORCH_CHECK(std::abs(flows::compute_dp_slack_margin_ps(3000.0) - 300.0) < 1e-9);

    // Near-critical WNS == 0.0 with positive margin sensitivity must stay active (not unit-blind).
    auto flat_net2pin = torch::tensor({0, 1, 2, 3}, torch::kInt32);
    auto flat_net2pin_start = torch::tensor({0, 2, 4}, torch::kInt32);
    auto net2driver = torch::tensor({0, 2}, torch::kInt32);
    auto pin2node = torch::tensor({0, 1, 1, 2}, torch::kInt32);
    auto pin_caps = torch::tensor({0.0, 2.0, 0.0, 1.0}, torch::kFloat64);
    auto grad_delay = torch::tensor({0.0, 3.0, 0.0, 0.0}, torch::kFloat64);
    auto grad_load = torch::tensor({1.5, 0.0, 0.0, 0.0}, torch::kFloat64);
    auto [w_zero, sp_zero, sum_zero] = flows::compute_detailed_place_star_tdp_guidance(
        grad_delay, grad_load, flat_net2pin, flat_net2pin_start,
        net2driver, pin2node, /*num_movable_nodes=*/3, pin_caps, {},
        /*r_unit=*/0.5, /*c_unit=*/0.4, /*coordinate_to_um=*/1.0, /*row_height=*/2.0,
        /*wns=*/0.0, /*max_weight=*/4.0, /*quantile=*/0.95, std::nullopt, nullptr, false,
        torch::kFloat32, torch::kCPU, /*slack_margin_ps=*/200.0);
    TORCH_CHECK(sum_zero.status == "active" && sum_zero.num_weighted_nets == 1 && sum_zero.num_star_pairs == 1,
                "WNS==0 near-critical net within positive margin must stay active, got status=", sum_zero.status);
    TORCH_CHECK(w_zero[0].item<float>() > 1.0f && std::abs(w_zero[1].item<float>() - 1.0f) < 1e-5f);
  }

  // 9. Legalizer effective utilization subtracts fixed obstacle/macro area.
  {
    TORCH_CHECK(std::abs(compute_legalize_effective_utilization(1000.0, 700.0, 0.0, 1000.0) - 0.70) < 1e-9);
    TORCH_CHECK(std::abs(compute_legalize_effective_utilization(1000.0, 450.0, 500.0, 500.0) - 0.90) < 1e-9);
    TORCH_CHECK(std::abs(compute_legalize_effective_utilization(1000.0, 450.0, 500.0, 0.0) - 0.90) < 1e-9);
    TORCH_CHECK(std::abs(compute_legalize_effective_utilization(1000.0, 600.0, 450.0, 750.0) - 0.80) < 1e-9);
  }

  // 10. GP endpoint-dual min-period epigraph focus (participation-ratio bounded:
  //     lifts worst-period P1 priority ~4x over shallow TNS without spiking timing_l1 / lambda).
  {
    torch::AutoGradMode grad(true);
    // Met timing (WNS >= 0): epigraph must be zero no-op.
    auto s_met = torch::tensor({10.0, 20.0, 30.0}, torch::TensorOptions().dtype(torch::kFloat64).requires_grad(true));
    auto l_met = flows::compute_endpoint_dual_epigraph_loss(s_met, 10.0, 0.20, 4.0);
    auto g_met = torch::autograd::grad({l_met}, {s_met})[0];
    TORCH_CHECK(g_met.abs().max().item<double>() < 1e-12, "met timing must have zero epigraph gradient");

    // 1 deep worst-period endpoint (-500 ps) + 99 shallow TNS endpoints (-20 ps):
    // participation-ratio bound gives P1 ~4x priority over each shallow endpoint while
    // keeping total timing L1 within 1.05x of flat soft_tns (zero global lambda collapse!).
    std::vector<double> slacks_v(100, -20.0);
    slacks_v[0] = -500.0;
    auto s_dil = torch::tensor(slacks_v, torch::TensorOptions().dtype(torch::kFloat64).requires_grad(true));
    const double tau = 10.0;
    auto soft_tns = (tau * torch::nn::functional::softplus(-s_dil / tau)).sum();
    auto epi = flows::compute_endpoint_dual_epigraph_loss(s_dil, tau, 0.20, 4.0);
    auto g_tns = torch::autograd::grad({soft_tns}, {s_dil}, {}, /*retain_graph=*/true)[0];
    auto g_comb = torch::autograd::grad({soft_tns + epi}, {s_dil})[0];
    const double p1_ratio = std::abs(g_comb[0].item<double>()) / std::abs(g_comb[1].item<double>());
    const double l1_growth = g_comb.abs().sum().item<double>() / g_tns.abs().sum().item<double>();
    TORCH_CHECK(p1_ratio > 3.5 && p1_ratio < 7.0,
                "participation-ratio epigraph must give P1 ~4-6x priority over shallow TNS, got ", p1_ratio);
    TORCH_CHECK(l1_growth < 1.10,
                "single-P1 epigraph must keep total timing L1 < 1.10x (zero lambda collapse), got ", l1_growth);

    // Near-tied frontier (5 endpoints at -500..-484 ps + 95 at -20 ps): N_eff ~ 5 scales
    // total epigraph mass cleanly across all 5 worst-period frontier endpoints.
    std::vector<double> tied_v(100, -20.0);
    for (int i = 0; i < 5; ++i) tied_v[static_cast<size_t>(i)] = -500.0 + 4.0 * i;
    auto s_tied = torch::tensor(tied_v, torch::TensorOptions().dtype(torch::kFloat64).requires_grad(true));
    auto g_tied = torch::autograd::grad(
        {flows::compute_endpoint_dual_epigraph_loss(s_tied, tau, 0.20, 4.0)}, {s_tied})[0];
    TORCH_CHECK(std::abs(g_tied[4].item<double>()) > 0.7 * std::abs(g_tied[0].item<double>()),
                "near-tied worst-period frontier must smoothly share epigraph dual mass");
    TORCH_CHECK(g_tied.abs().sum().item<double>() > 12.0 && g_tied.abs().sum().item<double>() < 18.0,
                "N_eff~5 frontier must scale total epigraph mass ~3*5=15, got ", g_tied.abs().sum().item<double>());
  }

  // 11. GP & DP shared-branch sibling capacitance pricing on multi-sink critical drivers.
  {
    // (a) GP apply_shared_branch_cap_pricing:
    // Group 0: fo=1 (2-pin net) -> invariant
    // Group 1: fo=2 strong repeater (group_env_load=0, delay=[1.5, 0.0]) -> >0 proportional to Lambda_g
    // Group 2: fo=8 shared critical driver (group_env_load=0.2, delay=[2.0, 0..0]) -> Steiner + shared RC
    auto env = torch::tensor({0.5, 0.0, 0.2}, torch::kFloat64);
    std::vector<int64_t> gps = {0, 1, 3, 11};
    auto delay1 = torch::zeros({11}, torch::kFloat64);
    delay1[0] = 3.0;
    delay1[1] = 1.5;
    delay1[3] = 2.0;
    auto len_um = torch::full({11}, 40.0, torch::kFloat64);
    const double r_u = 0.01, c_u = 0.20;

    auto priced1 = flows::apply_shared_branch_cap_pricing(env, delay1, len_um, gps, r_u, c_u, /*cong=*/0.5);
    TORCH_CHECK(std::abs(priced1[0].item<double>() - 0.5) < 1e-12, "fo=1 2-pin net must remain unchanged");
    TORCH_CHECK(priced1[1].item<double>() > 0.0,
                "fo=2 strong repeater with zero bl[d] must still get positive shared-trunk sibling pull");
    TORCH_CHECK(priced1[2].item<double>() > 0.2 * 1.9,
                "fo=8 critical driver must receive Steiner sqrt(fo/2) + shared-RC capacitance pricing");

    auto delay2 = delay1.clone();
    delay2[1] = 3.0;  // 2x upstream timing flow on group 1 -> exact 2x shared-RC pull
    auto priced2 = flows::apply_shared_branch_cap_pricing(env, delay2, len_um, gps, r_u, c_u, /*cong=*/0.5);
    TORCH_CHECK(std::abs(priced2[1].item<double>() - 2.0 * priced1[1].item<double>()) < 1e-12,
                "shared-branch sibling pull must scale proportionally with upstream critical timing flow");

    auto priced_cong = flows::apply_shared_branch_cap_pricing(env, delay1, len_um, gps, r_u, c_u, /*cong=*/2.5);
    TORCH_CHECK(priced_cong[2].item<double>() < priced1[2].item<double>() && priced_cong[2].item<double>() > 0.2,
                "elevated congestion must smoothly damp (not cliff-drop) shared-branch pricing");

    // (b) DP build_star_pair_csr via compute_detailed_place_star_tdp_guidance:
    // Net 0 (deg=4, fo=3): driver pin 0 (node 0), crit sink pin 1 (node 1, kd=10),
    //   off-critical sibling pin 2 (node 2, kd=0), off-critical sibling pin 3 (node 3, kd=0).
    // Net 1 (deg=2): non-critical net pin 4 (node 3) -> pin 5 (node 4).
    auto flat_n2p = torch::tensor({0, 1, 2, 3, 4, 5}, torch::kInt32);
    auto flat_n2ps = torch::tensor({0, 4, 6}, torch::kInt32);
    auto n2drv = torch::tensor({0, 4}, torch::kInt32);
    auto p2n = torch::tensor({0, 1, 2, 3, 3, 4}, torch::kInt32);
    auto pcaps = torch::tensor({0.0, 2.0, 2.0, 2.0, 0.0, 1.0}, torch::kFloat64);
    auto gd = torch::tensor({0.0, 10.0, 0.0, 0.0, 0.0, 0.0}, torch::kFloat64);
    auto gl = torch::tensor({6.0, 0.0, 0.0, 0.0, 0.0, 0.0}, torch::kFloat64);
    auto [nw_sib, sp_sib, sum_sib] = flows::compute_detailed_place_star_tdp_guidance(
        gd, gl, flat_n2p, flat_n2ps, n2drv, p2n, /*num_movable=*/5, pcaps, {},
        /*r_unit=*/0.5, /*c_unit=*/0.4, /*coord_to_um=*/1.0, /*row_height=*/2.0,
        /*wns=*/-100.0, /*max_weight=*/4.0, /*quantile=*/0.95);
    TORCH_CHECK(sp_sib.has_value() && sp_sib->defined() && sum_sib.num_star_pairs == 3,
                "deg=4 shared critical stem must emit StarPairCSR pull for crit sink AND both off-critical siblings, got ",
                sum_sib.num_star_pairs);
    auto ns_acc = sp_sib->node_start.accessor<int32_t, 1>();
    auto ca_acc = sp_sib->coeff_a.accessor<float, 1>();
    auto cb_acc = sp_sib->coeff_b.accessor<float, 1>();
    // Nodes 2 and 3 (off-critical siblings) must each have 1 StarPairCSR edge toward driver 0
    // with positive linear capacitance pull a > 0 and zero quadratic b == 0.
    TORCH_CHECK(ns_acc[3] - ns_acc[2] == 1 && ns_acc[4] - ns_acc[3] == 1,
                "each off-critical sibling node must own a StarPairCSR pull edge toward the shared critical driver");
    TORCH_CHECK(ca_acc[ns_acc[2]] > 0.0f && std::abs(cb_acc[ns_acc[2]]) < 1e-9f,
                "off-critical sibling pull must be pure linear capacitance (a > 0, b == 0)");
    TORCH_CHECK(ca_acc[ns_acc[1]] > ca_acc[ns_acc[2]] && cb_acc[ns_acc[1]] > 0.0f,
                "critical sink must keep stronger total pull and positive quadratic RC term");
    TORCH_CHECK(nw_sib[0].item<float>() > 1.0f && std::abs(nw_sib[1].item<float>() - 1.0f) < 1e-5f,
                "non-critical net must stay unweighted");
  }

  // 12. Connected critical-chain multi-cell relocation wins where ALL single-cell moves fail.
  {
    // 2-cell tight critical chain {node 0, node 1} (width=2 each) initially at row 10 (y=20):
    //   node 0 at (18, 20), node 1 at (20, 20)
    // Strong internal edge (0, 1): a_int = 40.0, b_int = 0.0, offset = (0, 0).
    // External anchors on row 0 (y=0): node 0 -> (10, 0) [a=10], node 1 -> (30, 0) [a=10].
    // Check exact single-cell trapping: moving ONLY node 0 from y=20 to y=0 changes cost by
    //   -10*20 (external gain) + 40*20 (internal stretch) = +600 (WORSE for EVERY single-cell move!).
    const std::vector<int64_t> nodes = {0, 1};
    const std::vector<double> widths = {2.0, 2.0};
    const std::vector<std::pair<double, double>> init_p = {{18.0, 20.0}, {20.0, 20.0}};
    const std::vector<CriticalChainInternalEdge> int_e = {{0, 1, 40.0, 0.0, 0.0}};
    const std::vector<CriticalChainExternalAnchor> ext_a = {{0, 10.0, 0.0, 10.0}, {1, 30.0, 0.0, 10.0}};
    const std::vector<std::tuple<int, int, double, double, double, double>> exact_int = {
        {0, 1, 40.0, 0.0, 0.0, 0.0}};
    const std::vector<std::tuple<int, double, double, double, double>> exact_ext = {
        {0, 10.0, 0.0, 10.0, 0.0}, {1, 30.0, 0.0, 10.0, 0.0}};

    auto eval_pair_cost = [&](std::pair<double, double> p0, std::pair<double, double> p1) {
      const double d01 = std::abs(p0.first - p1.first) + std::abs(p0.second - p1.second);
      const double d0e = std::abs(p0.first - 10.0) + std::abs(p0.second - 0.0);
      const double d1e = std::abs(p1.first - 30.0) + std::abs(p1.second - 0.0);
      return 40.0 * d01 + 10.0 * d0e + 10.0 * d1e;
    };
    const double init_cost = eval_pair_cost(init_p[0], init_p[1]);
    // Verify NO single-cell relocation to row 0 (y=0, any x in [0, 40]) can improve cost!
    for (int x = 0; x <= 40; x += 2) {
      TORCH_CHECK(eval_pair_cost({static_cast<double>(x), 0.0}, init_p[1]) > init_cost,
                  "moving node 0 alone to row 0 must worsen cost (trapped by internal chain tension)");
      TORCH_CHECK(eval_pair_cost(init_p[0], {static_cast<double>(x), 0.0}) > init_cost,
                  "moving node 1 alone to row 0 must worsen cost (trapped by internal chain tension)");
    }

    // Build a 16-row legal grid (rh=2, sw=1, [0, 50] x [0, 32]) with fixed obstacles in row 0
    // around x=18..20 so the chain must legally snap into free whitespace without overlap.
    std::vector<std::vector<LegalRowInterval>> rows(16);
    rows[0].push_back({18.0, 20.0, 99});   // obstacle in middle of row 0
    rows[10].push_back({18.0, 20.0, 0});
    rows[10].push_back({20.0, 22.0, 1});

    const auto rel = try_relocate_connected_chain_whitespace(
        nodes, widths, init_p, int_e, ext_a, exact_int, exact_ext,
        rows, /*xl=*/0.0, /*yl=*/0.0, /*xh=*/50.0, /*yh=*/32.0,
        /*sw=*/1.0, /*rh=*/2.0, /*max_hop_step=*/40.0, /*min_improve_ratio=*/0.03);
    TORCH_CHECK(rel.moved, "connected 2-cell critical chain must relocate jointly where single-cell moves fail");
    TORCH_CHECK(rel.cost_after < 0.40 * rel.cost_before,
                "joint chain relocation must slash exact StarPair cost: before=", rel.cost_before,
                " after=", rel.cost_after);
    TORCH_CHECK(std::abs(rel.new_pos[0].second - 0.0) < 1e-6 && std::abs(rel.new_pos[1].second - 0.0) < 1e-6,
                "both chain cells must land jointly on row 0");
    // Verify legality: sorted, non-overlapping, inside [0, 50], obstacle 99 untouched.
    for (const auto& rc : rows) {
      for (size_t i = 0; i < rc.size(); ++i) {
        TORCH_CHECK(rc[i].l >= -1e-9 && rc[i].r <= 50.0 + 1e-9 && rc[i].r > rc[i].l, "legal bounds");
        if (i > 0) TORCH_CHECK(rc[i - 1].r <= rc[i].l + 1e-9, "zero overlap after joint chain relocation");
      }
    }
  }

  // 13. Scale-invariant KKT post-window restart lambda, closed-loop real_k runaway
  //     feedback damper, and failing-stem-only off-critical sibling StarPairCSR guard.
  {
    // (a) Scale-invariant W1->W2 restart (W1 shrinks TNS 10x -> cand_lambda jumps 10x
    //     from prev_restart_lambda=0.50 to 8.0 with sev=0.833): must NOT be capped at 2*prev=1.0!
    const double lam_pico = flows::compute_post_restart_lambda(
        /*prev_restart_lambda=*/0.50, /*cand_lambda=*/8.0, /*ratio=*/57.142857,
        /*eff_kappa=*/0.14, /*cur_tns_ps=*/-30000.0, /*t_ref_ps=*/3000.0);
    TORCH_CHECK(lam_pico > 6.0 && lam_pico <= 8.0 + 1e-9,
                "scale-invariant post-S5B1 restart must preserve full force (~6.67), got ", lam_pico);

    // (b) KKT complementary slackness (timing-met tns=-100ps, prev_restart_lambda=0.95):
    //     sev = 100 / 3100 = 0.0323 -> BOTH target and floor relax smoothly toward 0 (no 0.5*prev clump!).
    const double lam_floo = flows::compute_post_restart_lambda(
        /*prev_restart_lambda=*/0.95, /*cand_lambda=*/0.95, /*ratio=*/6.7857,
        /*eff_kappa=*/0.14, /*cur_tns_ps=*/-100.0, /*t_ref_ps=*/1500.0);
    TORCH_CHECK(lam_floo > 0.0 && lam_floo < 0.05,
                "KKT complementary slackness must relax timing-met restart lambda toward 0, got ", lam_floo);
    TORCH_CHECK(flows::compute_post_restart_lambda(0.95, 0.95, 6.78, 0.14, 0.0, 1500.0) == 0.0,
                "exact zero TNS must yield exact zero post-restart lambda");

    // (c) Closed-loop real_k runaway feedback damper:
    //     Healthy refresh (live_k = 0.14 <= 3*0.14): untouched!
    const double lam_ok = flows::compute_runaway_damped_lambda(
        /*cur=*/8.0, /*cand_live=*/8.0, /*ratio=*/57.142857, /*eff_kappa=*/0.14);
    TORCH_CHECK(std::abs(lam_ok - 8.0) < 1e-12, "healthy real_k must remain untouched, got ", lam_ok);
    //     Runaway shock (cdbus-like: cur=89.5, cand_live=1.4, live_k = 89.5/10 = 8.95 > 3*0.14):
    //     must damp cleanly to 1.5 * cand_live = 2.1!
    const double lam_damp = flows::compute_runaway_damped_lambda(
        /*cur=*/89.5, /*cand_live=*/1.4, /*ratio=*/10.0, /*eff_kappa=*/0.14);
    TORCH_CHECK(std::abs(lam_damp - 2.1) < 1e-9,
                "runaway real_k > 3*eff_kappa must damp cleanly to 1.5*cand_live (2.1), got ", lam_damp);

    // (d) Failing-stem-only off-critical sibling StarPairCSR:
    //     Net 0 (deg=4): driver pin 0 has bl=6.0 > 0, ALL sinks have kd=0 (non-failing margin net!) ->
    //     must emit ZERO StarPairCSR sibling pairs (preventing DP-CRIT-HOP crowding).
    //     Net 1 (deg=2): failing critical net (kd[5]=10) so guidance stays active.
    auto fn2p = torch::tensor({0, 1, 2, 3, 4, 5}, torch::kInt32);
    auto fn2ps = torch::tensor({0, 4, 6}, torch::kInt32);
    auto n2drv = torch::tensor({0, 4}, torch::kInt32);
    auto p2n = torch::tensor({0, 1, 2, 3, 3, 4}, torch::kInt32);
    auto pcaps = torch::tensor({0.0, 2.0, 2.0, 2.0, 0.0, 2.0}, torch::kFloat64);
    auto gd_nofail = torch::tensor({0.0, 0.0, 0.0, 0.0, 0.0, 10.0}, torch::kFloat64);
    auto gl_nofail = torch::tensor({6.0, 0.0, 0.0, 0.0, 2.0, 0.0}, torch::kFloat64);
    auto [nw_nf, sp_nf, sum_nf] = flows::compute_detailed_place_star_tdp_guidance(
        gd_nofail, gl_nofail, fn2p, fn2ps, n2drv, p2n, /*num_movable=*/5, pcaps, {},
        /*r_unit=*/0.5, /*c_unit=*/0.4, /*coord_to_um=*/1.0, /*row_height=*/2.0,
        /*wns=*/-100.0, /*max_weight=*/4.0, /*quantile=*/0.95);
    TORCH_CHECK(sp_nf.has_value() && sum_nf.num_star_pairs == 1,
                "non-failing stem (net_crit_kd==0, bl>0) must emit ZERO sibling StarPairCSR pairs (only net 1 active), got ",
                sum_nf.num_star_pairs);
  }

  // 14. StarPairCSR direct/shared separation & epoch-safe DP ExactEgr cache.
  {
    // (a) Verify StarPairCSR carries distinct coeff_a_direct & coeff_a_shared with exact
    //     additive conservation coeff_a == coeff_a_direct + coeff_a_shared.
    auto fn2p = torch::tensor({0, 1, 2, 3}, torch::kInt32);
    auto fn2ps = torch::tensor({0, 4}, torch::kInt32);
    auto n2drv = torch::tensor({0}, torch::kInt32);
    auto p2n = torch::tensor({0, 1, 2, 3}, torch::kInt32);
    auto pcaps = torch::tensor({0.0, 2.0, 2.0, 2.0}, torch::kFloat64);
    auto gd = torch::tensor({0.0, 10.0, 0.0, 0.0}, torch::kFloat64);
    auto gl = torch::tensor({6.0, 0.0, 0.0, 0.0}, torch::kFloat64);
    auto [nw_sep, sp_sep, sum_sep] = flows::compute_detailed_place_star_tdp_guidance(
        gd, gl, fn2p, fn2ps, n2drv, p2n, /*num_movable=*/4, pcaps, {},
        /*r_unit=*/0.5, /*c_unit=*/0.4, /*coord_to_um=*/1.0, /*row_height=*/2.0,
        /*wns=*/-100.0, /*max_weight=*/4.0, /*quantile=*/0.95);
    (void)nw_sep;
    (void)sum_sep;
    TORCH_CHECK(sp_sep.has_value() && sp_sep->defined(), "expected active StarPairCSR");
    auto sp_cpu = sp_sep->to(torch::kCPU);
    TORCH_CHECK(sp_cpu.coeff_a_direct.defined() && sp_cpu.coeff_a_shared.defined() &&
                    sp_cpu.coeff_a_direct.numel() == sp_cpu.coeff_a.numel() &&
                    sp_cpu.coeff_a_shared.numel() == sp_cpu.coeff_a.numel(),
                "StarPairCSR must preserve coeff_a_direct and coeff_a_shared across device copy");
    auto diff_max = (sp_cpu.coeff_a - (sp_cpu.coeff_a_direct + sp_cpu.coeff_a_shared)).abs().max().item<double>();
    TORCH_CHECK(diff_max < 1e-5, "coeff_a must equal coeff_a_direct + coeff_a_shared, max diff=", diff_max);
    auto ns = sp_cpu.node_start.accessor<int32_t, 1>();
    auto ad = sp_cpu.coeff_a_direct.accessor<float, 1>();
    auto ash = sp_cpu.coeff_a_shared.accessor<float, 1>();
    auto cb = sp_cpu.coeff_b.accessor<float, 1>();
    // Critical sink node 1: direct > 0 and shared > 0 and b > 0.
    TORCH_CHECK(ad[ns[1]] > 0.0f && ash[ns[1]] > 0.0f && cb[ns[1]] > 0.0f,
                "critical sink on shared stem must have positive direct, shared, and quadratic terms");
    // Off-critical sibling nodes 2 & 3: direct == 0, b == 0, shared > 0.
    TORCH_CHECK(ad[ns[2]] == 0.0f && cb[ns[2]] == 0.0f && ash[ns[2]] > 0.0f &&
                    ad[ns[3]] == 0.0f && cb[ns[3]] == 0.0f && ash[ns[3]] > 0.0f,
                "off-critical siblings must have direct==0, b==0, and shared>0");

    // (b) Epoch-safe DP ExactEgr cache compatibility & explicit route/RC invalidation.
    const uint64_t ep0 = flows::current_dp_exact_egr_route_epoch();
    flows::DpExactEgrCacheKey k0{
        reinterpret_cast<const MacroPlaceDB*>(0x1234), /*topology_generation=*/3,
        /*num_pins=*/120, /*num_nets=*/40, /*sizing_sig=*/0xAAAA, /*rc_model_sig=*/0xBBBB, ep0};
    auto pos_ref = torch::zeros({40}, torch::kFloat64);  // 20 movable nodes (x then y)
    auto pos_hop = pos_ref.clone();
    pos_hop[0] = 6.0;  // 1/20 cells moved by 3*rh -> mean_disp = 0.15*rh, moved_frac = 0.05 -> HIT
    TORCH_CHECK(flows::is_dp_exact_egr_cache_compatible(k0, k0, pos_ref, pos_hop, 20, /*rh=*/2.0),
                "small single-cell critical hop with identical epochs must hit DP ExactEgr cache");
    auto k_topo = k0;
    k_topo.topology_generation += 1;
    TORCH_CHECK(!flows::is_dp_exact_egr_cache_compatible(k0, k_topo, pos_ref, pos_hop, 20, 2.0),
                "topology generation change must invalidate DP ExactEgr cache");
    auto k_size = k0;
    k_size.sizing_sig ^= 1ULL;
    TORCH_CHECK(!flows::is_dp_exact_egr_cache_compatible(k0, k_size, pos_ref, pos_hop, 20, 2.0),
                "cell sizing/cap signature change must invalidate DP ExactEgr cache");
    auto k_rc = k0;
    k_rc.rc_model_sig ^= 1ULL;
    TORCH_CHECK(!flows::is_dp_exact_egr_cache_compatible(k0, k_rc, pos_ref, pos_hop, 20, 2.0),
                "RC model signature change (e.g. 3D CapTable switch) must invalidate DP ExactEgr cache");
    flows::invalidate_dp_exact_egr_cache();
    const uint64_t ep1 = flows::current_dp_exact_egr_route_epoch();
    TORCH_CHECK(ep1 > ep0, "invalidate_dp_exact_egr_cache must monotonically advance route_epoch");
    auto k_route = k0;
    k_route.route_epoch = ep1;
    TORCH_CHECK(!flows::is_dp_exact_egr_cache_compatible(k0, k_route, pos_ref, pos_hop, 20, 2.0),
                "route epoch bump must invalidate DP ExactEgr cache");
    auto pos_drift = pos_ref.clone();
    for (int i = 0; i < 6; ++i) pos_drift[i] = 20.0;  // 30% cells moved -> MISS
    TORCH_CHECK(!flows::is_dp_exact_egr_cache_compatible(k0, k0, pos_ref, pos_drift, 20, 2.0),
                "large placement drift must invalidate DP ExactEgr cache");
  }

  // 15. Virtual-HFN exact chain-rule directional derivative consistency.
  {
    // Group 0: unbuffered HFN net with fo=64 (root pin 0, sink pins 1..64 -> inv_fo=0.25, sqrt=0.5).
    // Group 1: normal datapath net with fo=2 (root pin 65, sink pins 66..67 -> scale=1.0).
    const int64_t fo_hfn = 64;
    const int64_t fo_dp = 2;
    const int64_t num_pairs = fo_hfn + fo_dp;
    const int64_t num_pins = 1 + fo_hfn + 1 + fo_dp;  // 68 pins
    std::vector<int64_t> gps = {0, fo_hfn, num_pairs};
    auto roots = torch::tensor({0, 65}, torch::kLong);
    std::vector<int64_t> sink_vec;
    sink_vec.reserve(static_cast<size_t>(num_pairs));
    for (int64_t p = 0; p < fo_hfn; ++p) sink_vec.push_back(1 + p);
    for (int64_t p = 0; p < fo_dp; ++p) sink_vec.push_back(66 + p);
    auto sinks = torch::tensor(sink_vec, torch::kLong);

    const auto hfn = flows::compute_virtual_hfn_rc_scales(gps, roots, sinks, num_pins, 16);
    TORCH_CHECK(hfn.has_hfn, "fo=64 group must activate virtual HFN scaling");
    TORCH_CHECK(std::abs(hfn.load_scale[0].item<double>() - 0.25) < 1e-12 &&
                    std::abs(hfn.load_scale[65].item<double>() - 1.0) < 1e-12,
                "HFN root load scale must be 16/64=0.25 and datapath root must stay 1.0");
    TORCH_CHECK(std::abs(hfn.delay_scale[1].item<double>() - 0.5) < 1e-12 &&
                    std::abs(hfn.delay_scale[66].item<double>() - 1.0) < 1e-12,
                "HFN sink delay scale must be sqrt(16/64)=0.5 and datapath sink must stay 1.0");

    // Exact directional derivative test:
    // Forward model: L(x) = sum_p a_p * (s_D[p] * D_phys(x)[p])^2 + sum_r b_r * (s_C[r] * C_phys(x)[r])^2
    // where D_phys(x) and C_phys(x) are smooth functions of pin coordinates x (quadratic + linear L1).
    auto x0 = torch::linspace(1.0, 10.0, num_pins, torch::kFloat64);
    auto dir = torch::sin(torch::linspace(0.3, 7.1, num_pins, torch::kFloat64));
    dir = dir / dir.norm();
    auto a_w = torch::linspace(0.5, 2.0, num_pins, torch::kFloat64);
    auto b_w = torch::linspace(0.8, 1.6, num_pins, torch::kFloat64);
    auto eval_phys_rc = [&](const torch::Tensor& x) -> std::pair<torch::Tensor, torch::Tensor> {
      // Smooth physical delay & root load proxies depending on pin distances to roots
      auto z1 = torch::zeros({1}, x.options());
      auto z_hfn = torch::zeros({fo_hfn}, x.options());
      auto z_dp = torch::zeros({fo_dp}, x.options());
      auto dx_hfn = (x.slice(0, 1, 1 + fo_hfn) - x[0]).pow(2) + 1.0;
      auto dx_dp = (x.slice(0, 66, 68) - x[65]).pow(2) + 1.0;
      auto d_hfn = 0.5 * dx_hfn + 0.1 * dx_hfn.sqrt();
      auto d_dp = 0.5 * dx_dp + 0.1 * dx_dp.sqrt();
      auto d_phys = torch::cat({z1, d_hfn, z1, d_dp}, 0);
      auto c0 = (0.4 * dx_hfn.sqrt().sum()).reshape({1});
      auto c65 = (0.4 * dx_dp.sqrt().sum()).reshape({1});
      auto c_phys = torch::cat({c0, z_hfn, c65, z_dp}, 0);
      return {d_phys, c_phys};
    };
    auto eval_loss = [&](const torch::Tensor& x) -> double {
      auto [dp, cp] = eval_phys_rc(x);
      auto td = dp * hfn.delay_scale;
      auto tc = cp * hfn.load_scale;
      return (a_w * td.pow(2) + b_w * tc.pow(2)).sum().item<double>();
    };

    // 1. Central finite-difference directional derivative of the true virtual-HFN forward model
    const double eps = 1.0e-6;
    const double fd_dir_deriv = (eval_loss(x0 + eps * dir) - eval_loss(x0 - eps * dir)) / (2.0 * eps);

    // 2. Detached VJP + chain-rule HFN scale back-propagation -> geometric surrogate gradient
    auto [dp0, cp0] = eval_phys_rc(x0);
    auto td_leaf = (dp0 * hfn.delay_scale).detach().requires_grad_(true);
    auto tc_leaf = (cp0 * hfn.load_scale).detach().requires_grad_(true);
    auto L_leaf = (a_w * td_leaf.pow(2) + b_w * tc_leaf.pow(2)).sum();
    auto vjp = torch::autograd::grad({L_leaf}, {td_leaf, tc_leaf});
    auto w_d_chain = vjp[0].detach() * hfn.delay_scale;
    auto w_c_chain = vjp[1].detach() * hfn.load_scale;
    auto w_d_unscaled = vjp[0].detach();
    auto w_c_unscaled = vjp[1].detach();

    auto x_var = x0.detach().clone().requires_grad_(true);
    auto [dp_v, cp_v] = eval_phys_rc(x_var);
    auto J_chain = (w_d_chain * dp_v + w_c_chain * cp_v).sum();
    auto g_chain = torch::autograd::grad({J_chain}, {x_var}, {}, /*retain_graph=*/true)[0];
    const double exact_dir_deriv = (g_chain * dir).sum().item<double>();

    auto J_unscaled = (w_d_unscaled * dp_v + w_c_unscaled * cp_v).sum();
    auto g_unscaled = torch::autograd::grad({J_unscaled}, {x_var})[0];
    const double bad_dir_deriv = (g_unscaled * dir).sum().item<double>();

    const double rel_err_chain =
        std::abs(exact_dir_deriv - fd_dir_deriv) / std::max(1.0e-12, std::abs(fd_dir_deriv));
    const double rel_err_unscaled =
        std::abs(bad_dir_deriv - fd_dir_deriv) / std::max(1.0e-12, std::abs(fd_dir_deriv));
    TORCH_CHECK(rel_err_chain < 1.0e-6,
                "virtual-HFN chain-rule directional derivative must match FD to <1e-6, got rel_err=",
                rel_err_chain, " exact=", exact_dir_deriv, " fd=", fd_dir_deriv);
    TORCH_CHECK(rel_err_unscaled > 0.5,
                "omitting HFN chain-rule VJP scaling should exhibit large directional derivative error, got ",
                rel_err_unscaled);
  }

  // 16. Zero double-counting on covered Steiner nets, 6-cell IRLS
  //     frontier chain + 5-sibling collective relocation + dense zero-whitespace ripple legalization.
  {
    // (a) apply_shared_branch_cap_pricing must leave covered Steiner nets untouched (zero double-count)
    //     while still pricing uncovered multi-fanout nets.
    auto env = torch::tensor({1.0, 1.0}, torch::kFloat64);
    auto dly = torch::tensor({2.0, 0.0, 0.0, 2.0, 0.0, 0.0}, torch::kFloat64);
    auto len = torch::tensor({20.0, 20.0, 20.0, 20.0, 20.0, 20.0}, torch::kFloat64);
    std::vector<int64_t> gps = {0, 3, 6};
    auto cov_mask = torch::tensor({true, false}, torch::kBool);
    auto out_cov = flows::apply_shared_branch_cap_pricing(env, dly, len, gps, 0.5, 0.4, 0.5, cov_mask);
    TORCH_CHECK(std::abs(out_cov[0].item<double>() - 1.0) < 1e-12,
                "covered Steiner net must not be double-counted by fallback shared-branch pricing, got ",
                out_cov[0].item<double>());
    TORCH_CHECK(out_cov[1].item<double>() > 1.2,
                "uncovered multi-fanout net must still receive fallback shared-branch pricing, got ",
                out_cov[1].item<double>());

    // (b) 6-cell connected critical chain (k=6 > old 4-cell cap!) solved via exact convex IRLS
    //     and relocated jointly in whitespace.
    const std::vector<int64_t> c6_nodes = {0, 1, 2, 3, 4, 5};
    const std::vector<double> c6_w = {2.0, 2.0, 2.0, 2.0, 2.0, 2.0};
    const std::vector<std::pair<double, double>> c6_init = {
        {10.0, 20.0}, {12.0, 20.0}, {14.0, 20.0}, {16.0, 20.0}, {18.0, 20.0}, {20.0, 20.0}};
    std::vector<CriticalChainInternalEdge> c6_ie;
    std::vector<std::tuple<int, int, double, double, double, double>> c6_exact_int;
    for (int i = 0; i < 5; ++i) {
      c6_ie.push_back({i, i + 1, 30.0, 0.0, 0.0});
      c6_exact_int.emplace_back(i, i + 1, 30.0, 0.2, 0.0, 0.0);
    }
    const std::vector<CriticalChainExternalAnchor> c6_ea = {{0, 10.0, 0.0, 15.0}, {5, 22.0, 0.0, 15.0}};
    const std::vector<std::tuple<int, double, double, double, double>> c6_exact_ext = {
        {0, 10.0, 0.0, 15.0, 0.1}, {5, 22.0, 0.0, 15.0, 0.1}};
    std::vector<std::vector<LegalRowInterval>> rows6(16);
    for (int i = 0; i < 6; ++i) {
      rows6[10].push_back({c6_init[static_cast<size_t>(i)].first,
                           c6_init[static_cast<size_t>(i)].first + 2.0, i});
    }
    const auto rel6 = try_relocate_connected_chain_whitespace(
        c6_nodes, c6_w, c6_init, c6_ie, c6_ea, c6_exact_int, c6_exact_ext,
        rows6, /*xl=*/0.0, /*yl=*/0.0, /*xh=*/60.0, /*yh=*/32.0,
        /*sw=*/1.0, /*rh=*/2.0, /*max_hop_step=*/60.0, /*min_improve_ratio=*/0.01);
    TORCH_CHECK(rel6.moved && rel6.cost_after < 0.35 * rel6.cost_before,
                "6-cell connected critical chain (k>4) must relocate jointly via IRLS: before=",
                rel6.cost_before, " after=", rel6.cost_after);

    // (c) 5-sibling collective relocation witness + dense zero-whitespace region eviction:
    //     Rows 0..2 around x=[0, 30] are 100% PACKED with displaceable non-critical cells (zero
    //     nearby whitespace within 2*row_height of (4, 0)!), while row 3 (y=6) has free whitespace.
    //     Driver + 5 outer siblings on row 4 (y=8, x=40..48) coupled to anchor (4, 0) must pull
    //     inward together via try_ripple_open_row_interval cross-row eviction with zero overlap!
    const std::vector<int64_t> sib_nodes = {0, 1, 2, 3, 4, 5};
    const std::vector<double> sib_w = {2.0, 2.0, 2.0, 2.0, 2.0, 2.0};
    const std::vector<std::pair<double, double>> sib_init = {
        {4.0, 8.0}, {40.0, 8.0}, {42.0, 8.0}, {44.0, 8.0}, {46.0, 8.0}, {48.0, 8.0}};
    std::vector<CriticalChainInternalEdge> sib_ie;
    std::vector<std::tuple<int, int, double, double, double, double>> sib_exact_int;
    for (int i = 1; i <= 5; ++i) {
      sib_ie.push_back({0, i, 8.0, 0.0, 0.0});
      sib_exact_int.emplace_back(0, i, 8.0, 0.0, 0.0, 0.0);
    }
    const std::vector<CriticalChainExternalAnchor> sib_ea = {{0, 4.0, 0.0, 40.0}};
    const std::vector<std::tuple<int, double, double, double, double>> sib_exact_ext = {
        {0, 4.0, 0.0, 40.0, 0.0}};
    std::vector<std::vector<LegalRowInterval>> dense_rows(6);
    // Pack rows 0, 1, 2 across [0..30] with displaceable non-critical cells >= 100 (width=2 each).
    int next_nc_id = 100;
    for (int r = 0; r <= 2; ++r) {
      for (int c = 0; c < 15; ++c) {
        dense_rows[static_cast<size_t>(r)].push_back({2.0 * c, 2.0 * c + 2.0, next_nc_id++});
      }
    }
    // Row 4 (y=8) holds our driver + 5 outer siblings.
    for (int i = 0; i < 6; ++i) {
      dense_rows[4].push_back({sib_init[static_cast<size_t>(i)].first,
                               sib_init[static_cast<size_t>(i)].first + 2.0, i});
    }
    std::vector<std::tuple<int64_t, double, double>> displaced;
    const auto rel_sib = try_relocate_connected_chain_whitespace(
        sib_nodes, sib_w, sib_init, sib_ie, sib_ea, sib_exact_int, sib_exact_ext,
        dense_rows, /*xl=*/0.0, /*yl=*/0.0, /*xh=*/60.0, /*yh=*/12.0,
        /*sw=*/1.0, /*rh=*/2.0, /*max_hop_step=*/80.0, /*min_improve_ratio=*/0.05,
        /*can_displace_fn=*/[](int64_t nid) { return nid >= 100; }, &displaced);
    TORCH_CHECK(rel_sib.moved && rel_sib.cost_after < 0.30 * rel_sib.cost_before,
                "5-sibling collective move into 100%-packed region must succeed via ripple/eviction: before=",
                rel_sib.cost_before, " after=", rel_sib.cost_after);
    TORCH_CHECK(!displaced.empty(), "expected non-critical neighbor displacement from 100%-packed rows 0..2");
    // Verify strict legality (sorted, non-overlapping, within [0, 60]) across all rows!
    for (const auto& rc : dense_rows) {
      for (size_t i = 0; i < rc.size(); ++i) {
        TORCH_CHECK(rc[i].l >= -1e-9 && rc[i].r <= 60.0 + 1e-9 && rc[i].r > rc[i].l, "dense ripple bounds");
        if (i > 0) TORCH_CHECK(rc[i - 1].r <= rc[i].l + 1e-9, "zero overlap after dense ripple/eviction");
      }
    }
  }

  // 17. Stale ExactEgr baseline refresh after cache invalidation +
  //     side-slack / WHPWL-guarded ripple displacement rollback & selectivity.
  {
    // (a) refresh_chain_baseline_if_epoch_stale must be a no-op when route_epoch is unchanged,
    //     and must refresh WNS/TNS immediately after invalidate_dp_exact_egr_cache() bumps epoch.
    const uint64_t ep_before = flows::current_dp_exact_egr_route_epoch();
    ChainWaveTimingBaseline base{-619.173, -48949.8, ep_before};
    int eval_calls = 0;
    const bool r0 = refresh_chain_baseline_if_epoch_stale(base, ep_before, [&]() {
      ++eval_calls;
      return std::make_optional(std::make_pair(-630.162, -50037.4));
    });
    TORCH_CHECK(!r0 && eval_calls == 0 && std::abs(base.wns - (-619.173)) < 1e-9,
                "matching route_epoch must not trigger redundant baseline refresh");

    flows::invalidate_dp_exact_egr_cache();
    const uint64_t ep_after = flows::current_dp_exact_egr_route_epoch();
    const bool r1 = refresh_chain_baseline_if_epoch_stale(base, ep_after, [&]() {
      ++eval_calls;
      return std::make_optional(std::make_pair(-630.162, -50037.4));
    });
    TORCH_CHECK(r1 && eval_calls == 1 && base.route_epoch == ep_after &&
                    std::abs(base.wns - (-630.162)) < 1e-9 && std::abs(base.tns - (-50037.4)) < 1e-9,
                "stale route_epoch after cache invalidation must refresh baseline WNS/TNS before chain waves");

    // (b) Side-slack / WHPWL-guarded ripple validator: pack rows 0..2 on [0, 30] with cells 100..144.
    //     Mark cell 102 at (4, 0) on row 0 as failing a side-net WHPWL/slack guard in validate_ripple_fn.
    //     Verify cell 102 stays untouched at (4, 0), the chain still relocates via unblocked rows/slots
    //     with zero overlap, and ALL displaced neighbors satisfy the validator!
    const std::vector<int64_t> g_nodes = {0, 1, 2, 3, 4, 5};
    const std::vector<double> g_w = {2.0, 2.0, 2.0, 2.0, 2.0, 2.0};
    const std::vector<std::pair<double, double>> g_init = {
        {4.0, 8.0}, {40.0, 8.0}, {42.0, 8.0}, {44.0, 8.0}, {46.0, 8.0}, {48.0, 8.0}};
    std::vector<CriticalChainInternalEdge> g_ie;
    std::vector<std::tuple<int, int, double, double, double, double>> g_exact_int;
    for (int i = 1; i <= 5; ++i) {
      g_ie.push_back({0, i, 8.0, 0.0, 0.0});
      g_exact_int.emplace_back(0, i, 8.0, 0.0, 0.0, 0.0);
    }
    const std::vector<CriticalChainExternalAnchor> g_ea = {{0, 4.0, 0.0, 40.0}};
    const std::vector<std::tuple<int, double, double, double, double>> g_exact_ext = {
        {0, 4.0, 0.0, 40.0, 0.0}};
    std::vector<std::vector<LegalRowInterval>> g_rows(6);
    int next_id = 100;
    for (int r = 0; r <= 2; ++r) {
      for (int c = 0; c < 15; ++c) {
        g_rows[static_cast<size_t>(r)].push_back({2.0 * c, 2.0 * c + 2.0, next_id++});
      }
    }
    for (int i = 0; i < 6; ++i) {
      g_rows[4].push_back({g_init[static_cast<size_t>(i)].first,
                           g_init[static_cast<size_t>(i)].first + 2.0, i});
    }
    int rejected_guard_calls = 0;
    std::vector<std::tuple<int64_t, double, double>> g_disp;
    const auto rel_guarded = try_relocate_connected_chain_whitespace(
        g_nodes, g_w, g_init, g_ie, g_ea, g_exact_int, g_exact_ext,
        g_rows, /*xl=*/0.0, /*yl=*/0.0, /*xh=*/60.0, /*yh=*/12.0,
        /*sw=*/1.0, /*rh=*/2.0, /*max_hop_step=*/80.0, /*min_improve_ratio=*/0.05,
        /*can_displace_fn=*/[](int64_t nid) { return nid >= 100; }, &g_disp,
        /*validate_ripple_fn=*/[&](const std::vector<std::tuple<int64_t, double, double>>& disp) {
          for (const auto& [vid, vx, vy] : disp) {
            (void)vx; (void)vy;
            if (vid == 102) {  // protected side-slack neighbor on row 0 at x=4
              ++rejected_guard_calls;
              return false;
            }
          }
          return true;
        });
    TORCH_CHECK(rel_guarded.moved && rel_guarded.cost_after < 0.35 * rel_guarded.cost_before,
                "side-slack-guarded chain relocation must still relocate via safe rows/slots");
    TORCH_CHECK(rejected_guard_calls >= 1,
                "validate_ripple_fn must have intercepted and rejected protected cell 102 on row 0");
    bool found_102_unmoved = false;
    for (const auto& cell : g_rows[0]) {
      if (cell.nid == 102 && std::abs(cell.l - 4.0) < 1e-9) found_102_unmoved = true;
    }
    TORCH_CHECK(found_102_unmoved, "protected cell 102 must remain strictly unmoved at (4, 0) after ripple rollback");
    for (const auto& [vid, vx, vy] : g_disp) {
      (void)vx; (void)vy;
      TORCH_CHECK(vid != 102, "displaced output must never contain rejected neighbor 102");
    }
    for (const auto& rc : g_rows) {
      for (size_t i = 0; i < rc.size(); ++i) {
        TORCH_CHECK(rc[i].l >= -1e-9 && rc[i].r <= 60.0 + 1e-9 && rc[i].r > rc[i].l, "guarded ripple bounds");
        if (i > 0) TORCH_CHECK(rc[i - 1].r <= rc[i].l + 1e-9, "zero overlap after guarded ripple rollback");
      }
    }
  }

  // 6. Pre-CTS clock-network sizing protection: combinational clock-gating cells
  //    at any depth between clock source and sequential CK pins must have
  //    inst_is_sizeable cleared, while data-enable logic, regular sequential cells,
  //    and regular data-path cells retain full sizing eligibility.
  {
    python_interface::PlaceDB cg;
    python_interface::PlaceDBTiming ct;
    cg.dbu = 1000;
    // Nodes:
    //   0: cg_l1    (comb clock gate level 1: A=clk_root -> Y=clk_mid)
    //   1: cg_l2    (comb clock gate level 2: A=clk_mid, B=en_net -> Y=clk_gated)
    //   2: en_gate  (data-enable comb cell: A=en_in -> Y=en_net)
    //   3: reg_q    (sequential FF: CK=clk_gated, D=data_in -> Q=data_mid)
    //   4: u_data   (data-path comb cell: A=data_mid -> Y=data_out)
    //   5: CLK_PI   (clock primary input port)
    //   6: EN_PI    (enable primary input port)
    //   7: DATA_PI  (data primary input port)
    //   8: DATA_PO  (data primary output port)
    cg.num_nodes = 9;
    cg.num_terminals = 0;
    cg.num_terminal_NIs = 4;
    cg.num_movable_pins = 12;
    cg.xl = 0; cg.yl = 0; cg.xh = 120000; cg.yh = 120000;
    cg.row_height = 1000; cg.site_width = 200;
    cg.total_space_area = 120000.0 * 120000.0;
    for (int y = 0; y < 120000; y += 1000) cg.rows.push_back({0, y, 120000, y + 1000});

    cg.node_names = {"cg_l1", "cg_l2", "en_gate", "reg_q", "u_data", "CLK_PI", "EN_PI", "DATA_PI", "DATA_PO"};
    cg.node_master_names = {"BUF_X1_HVT", "BUF_X1_HVT", "BUF_X1_HVT", "DFF_X1_HVT", "BUF_X1_HVT",
                            "PI", "PI", "PI", "PO"};
    cg.node_x = {10000, 20000, 15000, 30000, 40000, 0, 0, 0, 110000};
    cg.node_y = {50000, 50000, 40000, 50000, 50000, 50000, 40000, 60000, 50000};
    cg.node_size_x = {2000, 2000, 2000, 2000, 2000, 0, 0, 0, 0};
    cg.node_size_y = {1000, 1000, 1000, 1000, 1000, 0, 0, 0, 0};
    cg.node_orient = std::vector<std::string>(9, "R0");
    cg.node2orig_node_map = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    cg.node_is_hard_macro = std::vector<bool>(9, false);
    cg.macro_writeback_candidate = std::vector<bool>(9, false);

    // Pins:
    //   0: cg_l1:A (IN, net 0 clk_root)     1: cg_l1:Y (OUT, net 1 clk_mid)
    //   2: cg_l2:A (IN, net 1 clk_mid)      3: cg_l2:B (IN, net 3 en_net)     4: cg_l2:Y (OUT, net 2 clk_gated)
    //   5: en_gate:A (IN, net 4 en_in)      6: en_gate:Y (OUT, net 3 en_net)
    //   7: reg_q:CK (IN, net 2 clk_gated)   8: reg_q:D (IN, net 5 data_in)    9: reg_q:Q (OUT, net 6 data_mid)
    //  10: u_data:A (IN, net 6 data_mid)   11: u_data:Y (OUT, net 7 data_out)
    //  12: CLK_PI:P (OUT, net 0 clk_root)  13: EN_PI:P (OUT, net 4 en_in)
    //  14: DATA_PI:P (OUT, net 5 data_in)  15: DATA_PO:P (IN, net 7 data_out)
    cg.pin_names = {"cg_l1:A", "cg_l1:Y", "cg_l2:A", "cg_l2:B", "cg_l2:Y",
                    "en_gate:A", "en_gate:Y", "reg_q:CK", "reg_q:D", "reg_q:Q",
                    "u_data:A", "u_data:Y", "CLK_PI:P", "EN_PI:P", "DATA_PI:P", "DATA_PO:P"};
    cg.pin_direct = {"INPUT", "OUTPUT", "INPUT", "INPUT", "OUTPUT",
                     "INPUT", "OUTPUT", "INPUT", "INPUT", "OUTPUT",
                     "INPUT", "OUTPUT", "OUTPUT", "OUTPUT", "OUTPUT", "INPUT"};
    cg.pin_offset_x = std::vector<int>(16, 0);
    cg.pin_offset_y = std::vector<int>(16, 0);
    cg.pin2node_map = {0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 6, 7, 8};
    cg.pin2net_map  = {0, 1, 1, 3, 2, 4, 3, 2, 5, 6, 6, 7, 0, 4, 5, 7};
    cg.net_names = {"clk_root", "clk_mid", "clk_gated", "en_net", "en_in", "data_in", "data_mid", "data_out"};
    cg.net_weights = std::vector<int>(8, 1);
    cg.net2pin_map = {{12, 0}, {1, 2}, {4, 7}, {6, 3}, {13, 5}, {14, 8}, {9, 10}, {11, 15}};
    cg.flat_net2pin_map = {12, 0, 1, 2, 4, 7, 6, 3, 13, 5, 14, 8, 9, 10, 11, 15};
    cg.flat_net2pin_start_map = {0, 2, 4, 6, 8, 10, 12, 14, 16};
    cg.node2pin_map = {{0, 1}, {2, 3, 4}, {5, 6}, {7, 8, 9}, {10, 11}, {12}, {13}, {14}, {15}};
    cg.flat_node2pin_map = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    cg.flat_node2pin_start_map = {0, 2, 5, 7, 10, 12, 13, 14, 15, 16};

    ct.timing_schema_version = 2;
    ct.r_unit = 5.0;
    ct.c_unit = 1.0e-3;
    ct.net2driver_pin_map = {12, 1, 4, 6, 13, 14, 9, 11};
    // Only clock_source_net_names={"clk_root"} and clock_pins={7 (reg_q:CK)} are provided;
    // intermediate clk_mid is NOT explicitly listed, testing transitive Forward∩Backward closure!
    ct.clock_source_net_names = {"clk_root"};
    ct.clock_pins = {7};
    ct.FF_ids = {9};
    ct.clk_pin_names = {"reg_q:CK"};
    ct.clk_pin_r_aat = {0.0f};
    ct.clk_pin_f_aat = {0.0f};
    ct.clk_pin_rtran = {10.0f};
    ct.clk_pin_ftran = {10.0f};

    ct.flat_libcell_names = {"BUF_X1_HVT", "BUF_X4_LVT"};
    ct.flat_libcell_info = {{"BUF_X1_HVT", 0, 1, 0}, {"BUF_X4_LVT", 0, 4, 1}};
    ct.flat_libcell_width = {2000.0, 4000.0};
    ct.flat_libcell_height = {1000.0, 1000.0};
    ct.flat_libcell_leakage = {1.0, 4.0};
    ct.main_id_2_cell_id_start = {0, 2};
    ct.flat_libcell_main_id2size_vt_limit = {{"BUF", 2, 2}};
    ct.main_id_is_sizeable = {true};
    ct.cell_id_2_libpin_id_start = {0, 2, 4};
    ct.cell_id_2_arc_id_start = {0, 1, 2};
    ct.flat_lib_pin_names = {"A", "Y", "A", "Y"};
    ct.flat_lib_pin_offset_x = {0, 0, 0, 0};
    ct.flat_lib_pin_offset_y = {0, 0, 0, 0};
    ct.flat_lib_pin_cap = {0.004, 0.0, 0.012, 0.0};
    ct.flat_lib_pin_rcap = ct.flat_lib_pin_cap;
    ct.flat_lib_pin_fcap = ct.flat_lib_pin_cap;
    ct.flat_lib_pin_cap_limit = {0.0, 0.25, 0.0, 0.50};
    ct.flat_lib_pin_slew_limit = {250.0, 250.0, 250.0, 250.0};
    ct.inst_main_id = {0, 0, 0, 0, 0, -1, -1, -1, -1};
    ct.inst_libcell_offset = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    ct.pin_2_libpin_offset = {0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, -1, -1, -1, -1};
    ct.flat_libarc_info = {{"A", "Y", 0, 0, 1, 0}, {"A", "Y", 1, 0, 1, 0}};
    ct.flat_libarc_check_types = {0, 0};
    ct.flat_libarc_is_latch_data = {false, false};
    ct.r_delay_luts = {makeTimingLut(40.0, 0.1, 400.0), makeTimingLut(18.0, 0.08, 60.0)};
    ct.f_delay_luts = ct.r_delay_luts;
    ct.r_trans_luts = {makeTimingLut(15.0, 0.2, 500.0), makeTimingLut(8.0, 0.15, 90.0)};
    ct.f_trans_luts = ct.r_trans_luts;
    ct.r_check_luts = {makeTimingLut(5.0, 0.0, 0.0), makeTimingLut(5.0, 0.0, 0.0)};
    ct.f_check_luts = ct.r_check_luts;
    ct.start_points = {13, 14};
    ct.inrdelays = {0.0, 0.0};
    ct.infdelays = {0.0, 0.0};
    ct.inrtrans = {10.0, 10.0};
    ct.inftrans = {10.0, 10.0};
    ct.end_points = {15};
    ct.endpoints_max = {{{true, true}, {0, 0}}};
    ct.endpoints_rRAT = {100.0};
    ct.endpoints_fRAT = {100.0};
    ct.backend_endpoint_rSlew = {20.0};
    ct.backend_endpoint_fSlew = {20.0};
    ct.outcaps = {0.02};
    ct.out_rcaps = {0.02};
    ct.out_fcaps = {0.02};
    ct.flat_inst_arcs_by_level = {{0, 9, 0, 0, 1, 1, 0, 0}, {10, 11, 0, 0, 1, 0, 0, 1}};
    ct.flat_inst_arcs_by_level_start = {0, 1, 2};
    ct.net_flat_arcs = {{12, 0}, {1, 2}, {4, 7}, {6, 3}, {13, 5}, {14, 8}, {9, 10}, {11, 15}};
    ct.net_flat_arcs_start = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    ct.inst_topo_start = {0, 1, 2};
    ct.inst_topo_ids = {3, 4};
    ct.inst_flat_arcs_start = {0, 0, 0, 0, 1, 2, 2, 2, 2, 2};
    ct.inst_flat_arcs = {0, 1};
    ct.pin_to_inst_id = {0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, -1, -1, -1, -1};
    ct.pin_to_node_id = {0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 6, 7, 8};

    auto cg_cfg = cfg;
    MacroPlaceDB cg_db;
    cg_db.init_db(cg_cfg, cg, &ct);
    TORCH_CHECK(cg_db.timing.has_value(), "clock-gate guard test requires timing");
    const auto& sz = cg_db.timing->inst_is_sizeable.data;
    TORCH_CHECK(sz.size() == 9, "expected 9 instances in clock-gate guard test");
    TORCH_CHECK(!sz[0], "level-1 combinational clock gate cg_l1 must not be sizeable pre-CTS");
    TORCH_CHECK(!sz[1], "level-2 combinational clock gate cg_l2 must not be sizeable pre-CTS");
    TORCH_CHECK(sz[2], "data-enable combinational cell en_gate must remain sizeable");
    TORCH_CHECK(sz[3], "regular sequential cell reg_q must remain sizeable");
    TORCH_CHECK(sz[4], "regular data-path cell u_data must remain sizeable");
  }

  std::filesystem::remove_all(rdir);
  std::cout << "test_sizing_filter PASSED\n";
  return 0;
}
