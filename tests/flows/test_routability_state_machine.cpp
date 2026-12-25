#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/flows/l_shape_iteration.h>
#include <ecc_placeopt/ops/routability/enhanced_inflation_controller.h>
#include <ecc_placeopt/place_obj.h>

#include <torch/torch.h>

#include <cmath>
#include <iostream>
#include <vector>

namespace {

using namespace ecc_placeopt;
using namespace ecc_placeopt::flows;
namespace rt = ecc_placeopt::ops::routability;

PlaceOptConfig makeBaseConfig() {
  return parse_placeopt_config_json({
      {"place_io_engine", "ecc"},
      {"dtype", "float32"},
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
      {"target_density", 0.6},
      {"stop_overflow", 0.10},
      {"num_bins_x", 8},
      {"num_bins_y", 8},
      {"routability_opt_flag", 1},
      {"adjust_gpugr_area_flag", 1},
      {"max_num_area_adjust", 5},
      {"node_area_adjust_overflow", 0.15},
      {"l_shape_routability_flag", 1},
      {"l_shape_use_ggr_topology", 0},
      {"l_shape_capacity_al_enable", 0},
      {"l_shape_dynamic_ggr_trigger_flag", 1},
      {"l_shape_update_interval", 30},
      {"l_shape_al_update_interval", 5},
      {"global_place_stages", {{{"num_bins_x", 8}, {"num_bins_y", 8}, {"iteration", 5},
                                {"learning_rate", 0.01}, {"learning_rate_decay", 1.0},
                                {"wirelength", "weighted_average"}, {"optimizer", "nesterov"},
                                {"Llambda_density_weight_iteration", 1}, {"Lsub_iteration", 1}}}},
      {"result_dir", "/tmp/ecc_placeopt_test_rt_sm"},
      {"base_design_name", "rt_sm_test"},
  });
}

struct MiniFixture {
  PlaceOptConfig cfg;
  MacroPlaceDB placedb;
  std::unique_ptr<BasicPlace> bp;
  std::unique_ptr<PlaceObj> model;

  explicit MiniFixture(const PlaceOptConfig& c, int num_mov = 10) : cfg(c) {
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
    g.num_nodes = num_mov;
    g.num_terminals = 0;
    g.num_terminal_NIs = 0;
    g.num_movable_pins = num_mov;
    g.flat_node2pin_start_map.push_back(0);
    g.flat_net2pin_start_map.push_back(0);
    for (int i = 0; i < num_mov; ++i) {
      g.node_names.push_back("u" + std::to_string(i));
      g.node_master_names.push_back("BUF");
      g.node_x.push_back(static_cast<float>(i * 5));
      g.node_y.push_back(static_cast<float>(i * 5));
      g.node_size_x.push_back(1.0f);
      g.node_size_y.push_back(1.0f);
      g.node_orient.push_back("R0");
      g.node2orig_node_map.push_back(i);
      g.node_is_hard_macro.push_back(false);
      g.macro_writeback_candidate.push_back(false);
      g.pin_names.push_back("p" + std::to_string(i));
      g.pin_direct.push_back(i % 2 == 0 ? "OUTPUT" : "INPUT");
      g.pin_offset_x.push_back(0.0f);
      g.pin_offset_y.push_back(0.0f);
      g.pin2node_map.push_back(i);
      g.pin2net_map.push_back(i / 2);
      g.node2pin_map.push_back({i});
      g.flat_node2pin_map.push_back(i);
      g.flat_node2pin_start_map.push_back(i + 1);
    }
    for (int n = 0; n < num_mov / 2; ++n) {
      g.net_names.push_back("n" + std::to_string(n));
      g.net_weights.push_back(1.0f);
      g.net2pin_map.push_back({2 * n, 2 * n + 1});
      g.flat_net2pin_map.push_back(2 * n);
      g.flat_net2pin_map.push_back(2 * n + 1);
      g.flat_net2pin_start_map.push_back(2 * n + 2);
    }
    auto init_cfg = cfg;
    init_cfg.routability.routability_opt_flag = false;
    init_cfg.l_shape.l_shape_routability_flag = false;
    placedb.init_db(init_cfg, g, nullptr);
    placedb.num_routing_grids_x = 10;  // gcell_w = 10.0
    placedb.num_routing_grids_y = 10;  // gcell_h = 10.0
    placedb.routing_grid_xl = 0.0;
    placedb.routing_grid_yl = 0.0;
    placedb.routing_grid_xh = 100.0;
    placedb.routing_grid_yh = 100.0;
    bp = std::make_unique<BasicPlace>(init_cfg, placedb);
    model = std::make_unique<PlaceObj>(0.0, init_cfg, placedb, *bp->data_collections, bp->op_collections, init_cfg.gp.stages[0]);
  }
};

void test_fixed_interval_legacy_mode_exact() {
  auto cfg = makeBaseConfig();
  cfg.l_shape.l_shape_dynamic_ggr_trigger_flag = false;
  cfg.l_shape.l_shape_update_interval = 25;
  MiniFixture fx(cfg);
  fx.model->l_shape_last_topo_refresh_iter = 100;
  auto pos = torch::zeros({2 * fx.placedb.num_nodes()}, torch::kFloat32);
  auto d24 = should_trigger_dynamic_l_shape_refresh(cfg, fx.placedb, *fx.bp->data_collections, *fx.model, pos, 124, 0.25, 0);
  auto d25 = should_trigger_dynamic_l_shape_refresh(cfg, fx.placedb, *fx.bp->data_collections, *fx.model, pos, 125, 0.25, 0);
  TORCH_CHECK(!d24.trigger && d24.reason == "fixed_interval");
  TORCH_CHECK(d25.trigger && d25.reason == "fixed_interval");
}

void test_al_settling_and_hotspot_weighted_1gcell_trust_region() {
  auto cfg = makeBaseConfig();
  cfg.routability.max_num_area_adjust = 0;
  MiniFixture fx(cfg);
  const int nm = static_cast<int>(fx.placedb.num_movable_nodes());
  auto pos = torch::zeros({2 * fx.placedb.num_nodes()}, torch::kFloat32);
  record_l_shape_ggr_reference_state(*fx.model, fx.placedb, *fx.bp->data_collections, pos, 100);

  auto grad_w = torch::zeros({nm}, torch::kFloat32);
  grad_w[0] = 5.0f;
  fx.model->last_l_shape_mov_raw_grad_norm = grad_w;

  // Move hot cell 0 by 12.0 (> 1 GCell = 10.0), cold cells stay at 0
  pos[0] = 12.0f;
  auto d5 = should_trigger_dynamic_l_shape_refresh(cfg, fx.placedb, *fx.bp->data_collections, *fx.model, pos, 105, 0.24, 0);
  TORCH_CHECK(!d5.trigger && d5.reason == "al_settling");
  TORCH_CHECK(fx.model->l_shape_ggr_ref_weights.defined());

  // Sub-GCell move (4.0 / 10.0 = 0.4 GCell < 1.0) at dt=12 does NOT trigger
  pos[0] = 4.0f;
  auto d_sub = should_trigger_dynamic_l_shape_refresh(cfg, fx.placedb, *fx.bp->data_collections, *fx.model, pos, 112, 0.22, 0);
  TORCH_CHECK(!d_sub.trigger && d_sub.reason == "within_trust_region");
  TORCH_CHECK(std::abs(d_sub.d_gcell - 0.4) < 1e-5);

  // Hot cell 0 crosses 1.05 GCell while 9 cold cells are 0 -> triggers without dilution!
  pos[0] = 10.5f;
  const bool committed =
      check_and_commit_l_shape_refresh(cfg, fx.placedb, *fx.bp->data_collections, *fx.model, pos, 113, 0.21, 0);
  TORCH_CHECK(committed);
  TORCH_CHECK(fx.model->l_shape_last_topo_refresh_iter == 113);
  TORCH_CHECK(fx.model->l_shape_ggr_refresh_count == 2);
}

void test_pre_inflation_and_pre_legalize_coalescing_guards() {
  auto cfg = makeBaseConfig();
  cfg.routability.max_num_area_adjust = 5;
  cfg.routability.node_area_adjust_overflow = 0.15;
  MiniFixture fx(cfg);
  auto pos = torch::zeros({2 * fx.placedb.num_nodes()}, torch::kFloat32);
  record_l_shape_ggr_reference_state(*fx.model, fx.placedb, *fx.bp->data_collections, pos, 200);
  pos.fill_(15.0f);  // > 1 GCell everywhere

  DynamicRefreshDecision last_d;
  for (int step = 1; step <= 10; ++step) {
    const double ov = 0.180 - 0.0022 * step;
    last_d = should_trigger_dynamic_l_shape_refresh(cfg, fx.placedb, *fx.bp->data_collections, *fx.model, pos, 200 + step, ov, 2);
  }
  TORCH_CHECK(!last_d.trigger && last_d.reason == "coalesce_pre_inflation");

  // Once all 5 rounds are done, final pass refreshes!
  auto d_final = should_trigger_dynamic_l_shape_refresh(cfg, fx.placedb, *fx.bp->data_collections, *fx.model, pos, 212, 0.156, 5);
  TORCH_CHECK(d_final.trigger && d_final.reason == "gcell_trust_region" && d_final.d_gcell > 1.0);

  // Forced post-inflation reset fires immediately
  fx.model->l_shape_last_topo_refresh_iter = -1000000;
  auto d_force = should_trigger_dynamic_l_shape_refresh(cfg, fx.placedb, *fx.bp->data_collections, *fx.model, pos, 213, 0.28, 5);
  TORCH_CHECK(d_force.trigger && d_force.reason == "forced_or_init");

  // Pre-legalize guard in final pass
  cfg.routability.max_num_area_adjust = 0;
  cfg.gp.stop_overflow = 0.10;
  MiniFixture fx2(cfg);
  auto pos2 = torch::zeros({2 * fx2.placedb.num_nodes()}, torch::kFloat32);
  record_l_shape_ggr_reference_state(*fx2.model, fx2.placedb, *fx2.bp->data_collections, pos2, 300);
  pos2.fill_(15.0f);
  DynamicRefreshDecision d_leg;
  for (int step = 1; step <= 10; ++step) {
    const double ov = 0.130 - 0.002 * step;
    d_leg = should_trigger_dynamic_l_shape_refresh(cfg, fx2.placedb, *fx2.bp->data_collections, *fx2.model, pos2, 300 + step, ov, 0);
  }
  TORCH_CHECK(!d_leg.trigger && d_leg.reason == "coalesce_pre_legalize");
}

void test_auto_activate_scurve_and_peripheral_macro_and_force_balance() {
  // 1) Rejects Phase-1 dip and activates at HPWL turnover + S-curve inflection
  {
    auto cfg = makeBaseConfig();
    MiniFixture fx(cfg);
    for (int step = 0; step < 30; ++step) {
      const double hpwl = 7.0e8 - 1.3e7 * step;
      const double ov = 0.99 - 0.02 * step;
      auto d = should_auto_activate_l_shape_routability(cfg, *fx.model, ov, hpwl, std::nullopt, std::nullopt, 0);
      TORCH_CHECK(!d.activate, "must not activate during Phase-1 contraction");
    }
    for (int step = 0; step < 15; ++step) {
      auto d = should_auto_activate_l_shape_routability(cfg, *fx.model, 0.42 + 0.016 * step, 3.1e8 + 2.0e6 * step,
                                                        std::nullopt, std::nullopt, 0);
      TORCH_CHECK(!d.activate);
    }
    for (int step = 1; step < 30; ++step) {
      auto d = should_auto_activate_l_shape_routability(cfg, *fx.model, 0.65 - 0.010 * step, 3.4e8 + 1.7e6 * step,
                                                        std::nullopt, std::nullopt, 0);
      TORCH_CHECK(!d.activate);
    }
    double md_cur = 14.0, ov_cur = 0.36, hpwl_cur = 3.90e8;
    for (int step = 1; step < 10; ++step) {
      ov_cur = 0.36 - 0.002 * step;
      hpwl_cur = 3.90e8 - 2.0e5 * step;
      md_cur -= 1.0;
      auto d = should_auto_activate_l_shape_routability(cfg, *fx.model, ov_cur, hpwl_cur, md_cur, std::nullopt, 0);
      TORCH_CHECK(!d.activate);
    }
    std::optional<double> act_ov;
    std::string act_rsn;
    for (int step = 1; step < 30; ++step) {
      const double step_drop = std::max(0.0038 - 0.00012 * step, 0.0012);
      ov_cur -= step_drop;
      hpwl_cur -= 2.5e5;
      md_cur = std::max(md_cur - 0.05, 2.5);
      auto d = should_auto_activate_l_shape_routability(cfg, *fx.model, ov_cur, hpwl_cur, md_cur, std::nullopt, 0);
      if (d.activate) {
        act_ov = ov_cur;
        act_rsn = d.reason;
        break;
      }
    }
    TORCH_CHECK(act_ov.has_value() && act_rsn == "hpwl_settle+scurve_inflect");
    TORCH_CHECK(*act_ov > 0.22 && *act_ov < 0.35);
  }

  // 2) Peripheral-macro monotonic-HPWL design activates via pre_checkpoint_horizon before R0=0.15
  {
    auto cfg = makeBaseConfig();
    MiniFixture fx(cfg);
    for (int step = 0; step < 30; ++step) {
      auto d = should_auto_activate_l_shape_routability(cfg, *fx.model, 0.99 - 0.018 * step, 2.0e9 - 3.0e7 * step,
                                                        std::max(50.0 - 1.6 * step, 3.2), std::nullopt, 0);
      TORCH_CHECK(!d.activate);
    }
    std::optional<double> act_ov;
    std::string act_rsn;
    double ov_cur = 0.48, hpwl_cur = 1.10e9, md_cur = 3.5;
    for (int step = 1; step < 120; ++step) {
      ov_cur -= 0.0028;
      hpwl_cur -= 2.0e6;
      md_cur = std::max(md_cur - 0.02, 1.8);
      auto d = should_auto_activate_l_shape_routability(cfg, *fx.model, ov_cur, hpwl_cur, md_cur, std::nullopt, 0);
      if (ov_cur > 0.30) TORCH_CHECK(!d.activate);
      if (d.activate) {
        act_ov = ov_cur;
        act_rsn = d.reason;
        break;
      }
    }
    TORCH_CHECK(act_ov.has_value() && act_rsn == "pre_checkpoint_horizon");
    TORCH_CHECK(*act_ov > 0.15 && *act_ov < 0.25);
  }

  // 3) Force-balance guard blocks Phase-1 plunge misfire
  {
    auto cfg = makeBaseConfig();
    cfg.routability.inflation_auto_activation_flag = true;
    MiniFixture fx(cfg);
    fx.model->l_shape_init_force_balance_dw = 5.0e-5;
    double ov = 0.48, hpwl = 1.6e9;
    AutoActivateDecision last_d;
    for (int step = 1; step < 15; ++step) {
      ov -= 0.008;
      hpwl -= 2.5e7;
      last_d = should_auto_activate_l_shape_routability(cfg, *fx.model, ov, hpwl, 2.5, 8.0e-7, 0);
      TORCH_CHECK(!last_d.activate);
    }
    TORCH_CHECK(last_d.reason == "waiting_force_balance");
  }
}

void test_auto_trigger_inflation_and_post_inflation_resume() {
  auto cfg = makeBaseConfig();
  cfg.routability.inflation_auto_activation_flag = true;
  cfg.gp.stop_overflow = 0.10;
  cfg.geometry.target_density = 0.60;
  MiniFixture fx(cfg);

  // 1) Wait while diff is inactive
  fx.model->use_l_shape_routability = false;
  fx.model->l_shape_inflation_paused = false;
  fx.model->l_shape_active_since_iter.reset();
  double ov = 0.20;
  AutoInflationDecision d;
  for (int step = 1; step < 15; ++step) {
    ov -= 0.0015;
    d = should_auto_trigger_inflation(cfg, *fx.model, 0, ov, 2.0, 300 + step);
    TORCH_CHECK(!d.trigger);
  }
  TORCH_CHECK(d.reason == "waiting_diff_active");

  // 2) Wait while dt_diff < 2W (20 steps)
  fx.model->use_l_shape_routability = true;
  fx.model->l_shape_active_since_iter = 320;
  fx.model->inflation_auto_act_state.reset();
  ov = 0.155;
  for (int step = 1; step < 19; ++step) {
    ov -= 0.0014;
    d = should_auto_trigger_inflation(cfg, *fx.model, 0, ov, 1.8, 320 + step);
    TORCH_CHECK(!d.trigger);
  }
  TORCH_CHECK(d.reason == "waiting_diff_al_settling");

  // 3) Triggers cleanly once dt_diff >= 20 inside 2W horizon
  std::optional<double> trig_ov;
  for (int step = 19; step < 30; ++step) {
    ov -= 0.0014;
    d = should_auto_trigger_inflation(cfg, *fx.model, 0, ov, 1.7, 320 + step);
    if (d.trigger) {
      trig_ov = ov;
      break;
    }
  }
  TORCH_CHECK(trig_ov.has_value() && d.reason == "diff_settled+2w_horizon" && d.dt_diff >= 20);
  TORCH_CHECK(*trig_ov > 0.11 && *trig_ov < 0.14);

  // 4) 1W pre_stop_safety overrides diff lock
  MiniFixture fx2(cfg);
  fx2.model->use_l_shape_routability = true;
  fx2.model->l_shape_active_since_iter = 400;
  double ov2 = 0.150;
  bool safety_trig = false;
  for (int step = 1; step < 15; ++step) {
    ov2 -= 0.0030;
    d = should_auto_trigger_inflation(cfg, *fx2.model, 0, ov2, 1.5, 400 + step);
    if (d.trigger) {
      safety_trig = true;
      break;
    }
  }
  TORCH_CHECK(safety_trig && d.reason == "pre_stop_safety");

  // 5) Exponential MaxDensity collapse at high overflow never false-triggers
  MiniFixture fx3(cfg);
  double ov3 = 0.99, md3 = 2000.0;
  for (int step = 1; step < 45; ++step) {
    ov3 = std::max(ov3 - 0.015, 0.35);
    md3 = std::max(md3 * 0.72, 2.4);
    auto d3 = should_auto_trigger_inflation(cfg, *fx3.model, 0, ov3, md3, step);
    TORCH_CHECK(!d3.trigger);
  }

  // 6) Post-inflation bounce recovery gate (auto mode)
  MiniFixture fx4(cfg);
  fx4.model->l_shape_inflation_start_overflow = 0.1285;
  const std::vector<std::pair<double, double>> traj = {
      {0.18, 2.2}, {0.21, 2.5}, {0.25, 2.9}, {0.29, 3.3}, {0.32, 3.5}, {0.34, 3.3}, {0.350, 3.0}, {0.353, 2.7},
      {0.351, 2.5}, {0.348, 2.4}, {0.344, 2.3}, {0.339, 2.2}, {0.333, 2.2}, {0.327, 2.2}, {0.321, 2.2},
      {0.315, 2.2}, {0.310, 2.1}, {0.305, 2.1}, {0.301, 2.1}, {0.297, 2.1}, {0.294, 2.0}, {0.291, 2.0},
      {0.288, 2.0}, {0.286, 2.0}, {0.284, 2.0},
  };
  std::optional<double> resumed_ov;
  AutoResumeDecision rd;
  for (const auto& [o, m] : traj) {
    rd = should_auto_resume_l_shape_after_inflation(cfg, *fx4.model, o, m);
    if (rd.resume) {
      resumed_ov = o;
      break;
    }
  }
  TORCH_CHECK(resumed_ov.has_value() && rd.reason == "bounce_scurve_inflect");
  TORCH_CHECK(std::abs(rd.bounce_peak - 0.353) < 1e-3 && *resumed_ov > 0.28);

  // 7) Fixed-threshold post-inflation recovery gate (requires descent streak >= 3 & dw >= act_dw)
  auto r1 = should_resume_l_shape_after_inflation(0.25, 1e-4, 2e-4, 0.30, 0.26, 2, 0.17);
  TORCH_CHECK(!r1.resume && r1.descend_streak == 3);  // dw too low & ov > deadman
  auto r2 = should_resume_l_shape_after_inflation(0.24, 2.1e-4, 2e-4, 0.30, 0.25, 3, 0.17);
  TORCH_CHECK(r2.resume && r2.descend_streak == 4);
}

void test_inflation_sync_node_areas_and_config_loader() {
  // Verify config loader defaults & overrides for all Tier-1 keys
  const auto def_cfg = parse_placeopt_config_json({});
  TORCH_CHECK(def_cfg.routability.inflation_sync_node_areas_flag == true);
  TORCH_CHECK(def_cfg.routability.inflation_auto_activation_flag == false);
  TORCH_CHECK(def_cfg.l_shape.l_shape_prefix_kernel_flag == true);
  TORCH_CHECK(def_cfg.l_shape.l_shape_midpoint_anchor_flag == 1);
  TORCH_CHECK(def_cfg.l_shape.l_shape_length_grad_flag == 0);
  TORCH_CHECK(def_cfg.l_shape.l_shape_physical_calibration_flag == true);
  TORCH_CHECK(def_cfg.l_shape.l_shape_al_update_interval == 5);
  TORCH_CHECK(def_cfg.l_shape.l_shape_dynamic_ggr_trigger_flag == false);
  TORCH_CHECK(def_cfg.l_shape.l_shape_auto_activation_flag == false);
  TORCH_CHECK(def_cfg.l_shape.l_shape_inflation_recovery_gate_flag == false);

  const auto ovr_cfg = parse_placeopt_config_json({
      {"inflation_sync_node_areas_flag", 0},
      {"inflation_auto_activation_flag", 1},
      {"l_shape_prefix_kernel_flag", 0},
      {"l_shape_midpoint_anchor_flag", 2},
      {"l_shape_length_grad_flag", 2},
      {"l_shape_physical_calibration_flag", 0},
      {"l_shape_al_update_interval", 7},
      {"l_shape_dynamic_ggr_trigger_flag", 1},
      {"l_shape_auto_activation_flag", 1},
      {"l_shape_inflation_recovery_gate_flag", 1},
  });
  TORCH_CHECK(ovr_cfg.routability.inflation_sync_node_areas_flag == false);
  TORCH_CHECK(ovr_cfg.routability.inflation_auto_activation_flag == true);
  TORCH_CHECK(ovr_cfg.l_shape.l_shape_prefix_kernel_flag == false);
  TORCH_CHECK(ovr_cfg.l_shape.l_shape_midpoint_anchor_flag == 2);
  TORCH_CHECK(ovr_cfg.l_shape.l_shape_length_grad_flag == 2);
  TORCH_CHECK(ovr_cfg.l_shape.l_shape_physical_calibration_flag == false);
  TORCH_CHECK(ovr_cfg.l_shape.l_shape_al_update_interval == 7);
  TORCH_CHECK(ovr_cfg.l_shape.l_shape_dynamic_ggr_trigger_flag == true);
  TORCH_CHECK(ovr_cfg.l_shape.l_shape_auto_activation_flag == true);
  TORCH_CHECK(ovr_cfg.l_shape.l_shape_inflation_recovery_gate_flag == true);

  // Verify sync_node_areas in-place identity & physical position snapshot center preservation
  auto cfg = makeBaseConfig();
  MiniFixture fx(cfg, 4);
  auto& d = *fx.bp->data_collections;
  d.geom.original_node_size_x = d.geom.node_size_x.detach().clone();
  d.geom.original_node_size_y = d.geom.node_size_y.detach().clone();
  auto* orig_ptr = d.geom.node_areas.data_ptr<float>();
  {
    torch::NoGradGuard no_grad;
    d.geom.node_size_x.mul_(2.0f);
    d.geom.node_size_y.mul_(1.5f);
  }
  TORCH_CHECK(rt::sync_node_areas(d, /*enabled=*/true));
  TORCH_CHECK(d.geom.node_areas.data_ptr<float>() == orig_ptr, "sync_node_areas must update in-place");
  TORCH_CHECK(torch::allclose(d.geom.node_areas, d.geom.node_size_x * d.geom.node_size_y));

  auto pos = fx.bp->pos.detach().clone();
  auto inflated_cx = pos.slice(0, 0, 4) + 0.5f * d.geom.node_size_x;
  auto inflated_cy = pos.slice(0, 4, 8) + 0.5f * d.geom.node_size_y;
  auto state = rt::create_inflation_state(cfg, fx.placedb, d);
  const auto& rec = rt::begin_inflation_round(state, d, fx.placedb, pos, 0, 0, 10, 0.14, "gpugr", true, true, false, "");
  const auto phys_snap = rec.position_snapshot.detach().clone();
  {
    torch::NoGradGuard no_grad;
    d.geom.node_size_x.copy_(d.geom.original_node_size_x);
    d.geom.node_size_y.copy_(d.geom.original_node_size_y);
  }
  rt::rollback_inflation_state(d, &state, /*sync_areas=*/true);
  TORCH_CHECK(torch::allclose(d.geom.node_areas, d.geom.original_node_size_x * d.geom.original_node_size_y));
  auto snap_cx = phys_snap.slice(0, 0, 4) + 0.5f * d.geom.node_size_x;
  auto snap_cy = phys_snap.slice(0, 4, 8) + 0.5f * d.geom.node_size_y;
  TORCH_CHECK(torch::allclose(snap_cx, inflated_cx) && torch::allclose(snap_cy, inflated_cy),
              "physical position_snapshot must preserve inflated cell centers after size rollback");
}

}  // namespace

int main() {
  torch::set_num_threads(2);
  test_fixed_interval_legacy_mode_exact();
  test_al_settling_and_hotspot_weighted_1gcell_trust_region();
  test_pre_inflation_and_pre_legalize_coalescing_guards();
  test_auto_activate_scurve_and_peripheral_macro_and_force_balance();
  test_auto_trigger_inflation_and_post_inflation_resume();
  test_inflation_sync_node_areas_and_config_loader();
  std::cout << "test_routability_state_machine PASSED\n";
  return 0;
}
