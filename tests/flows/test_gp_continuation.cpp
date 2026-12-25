// Tests GP continuation primitives: PlacementCursor, stage_budgets/remaining_steps,
// BasicPlaceInit with ContinuationSeed & overflow_reference_area preservation,
// warm schedule density_weight capture/apply, and MidplaceSchedule capture/restore.

#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/flows/gp/continuation.h>
#include <ecc_placeopt/flows/gp/midplace_repair.h>
#include <ecc_placeopt/flows/l_shape_iteration.h>
#include <ecc_placeopt/non_linear_place.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <ecc_placeopt/place_obj.h>

#include <torch/torch.h>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

ecc_placeopt::PlaceOptConfig makeMinimalPlacementConfig() {
  return ecc_placeopt::parse_placeopt_config_json({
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
      {"enable_fillers", 1},
      {"random_center_init_flag", 1},
      {"init_loc_perc_x", 0.5},
      {"init_loc_perc_y", 0.5},
      {"gp_noise_ratio", 0.0},
      {"target_density", 0.7},
      {"stop_overflow", 0.1},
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
      {"overflow_reference_mode", "initial"},
      {"routability_opt_flag", 0},
      {"l_shape_routability_flag", 0},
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
          {{"num_bins_x", 8}, {"num_bins_y", 8}, {"iteration", 5},
           {"learning_rate", 0.01}, {"learning_rate_decay", 1.0},
           {"wirelength", "weighted_average"}, {"optimizer", "nesterov"},
           {"Llambda_density_weight_iteration", 2}, {"Lsub_iteration", 3}}
      }},
      {"result_dir", "/tmp/ecc_placeopt_test_gp_continuation"},
      {"base_design_name", "gp_cont_test"},
  });
}

python_interface::PlaceDB makeSimpleGeom(bool with_buffer) {
  python_interface::PlaceDB g;
  g.dbu = 1000;
  g.xl = 0; g.yl = 0; g.xh = 100000; g.yh = 100000;
  g.row_height = 1000; g.site_width = 200;
  g.total_space_area = 100000.0 * 100000.0;
  for (int y = 0; y < 100000; y += 1000) g.rows.push_back({0, y, 100000, y + 1000});
  if (!with_buffer) {
    // 2 movable cells (u0, u1) + 2 terminal NIs (IN, OUT)
    g.num_nodes = 4;
    g.num_terminals = 0;
    g.num_terminal_NIs = 2;
    g.num_movable_pins = 4;
    g.node_names = {"u0", "u1", "IN", "OUT"};
    g.node_master_names = {"BUF_X1", "BUF_X1", "PI", "PO"};
    g.node_x = {10000, 60000, 0, 90000};
    g.node_y = {10000, 20000, 0, 50000};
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
    g.net_names = {"n0", "n1", "n2"};
    g.net_weights = {1, 1, 1};
    g.net2pin_map = {{4, 0}, {1, 2}, {3, 5}};
    g.flat_net2pin_map = {4, 0, 1, 2, 3, 5};
    g.flat_net2pin_start_map = {0, 2, 4, 6};
    g.node2pin_map = {{1, 0}, {2, 3}, {4}, {5}};
    g.flat_node2pin_map = {1, 0, 2, 3, 4, 5};
    g.flat_node2pin_start_map = {0, 2, 4, 5, 6};
  } else {
    // Movable nodes: u0, u1, buf0; Terminal NIs: IN (idx 3), OUT (idx 4)
    g.num_nodes = 5;
    g.num_terminals = 0;
    g.num_terminal_NIs = 2;
    g.num_movable_pins = 7;
    g.node_names = {"u0", "u1", "buf0", "IN", "OUT"};
    g.node_master_names = {"BUF_X1", "BUF_X1", "BUF_X4", "PI", "PO"};
    g.node_x = {10000, 60000, 35000, 0, 90000};
    g.node_y = {10000, 20000, 15000, 0, 50000};
    g.node_size_x = {2000, 2000, 3000, 0, 0};
    g.node_size_y = {1000, 1000, 1000, 0, 0};
    g.node_orient = {"R0", "R0", "R0", "R0", "R0"};
    g.node2orig_node_map = {0, 1, 2, 3, 4};
    g.node_is_hard_macro = {false, false, false, false, false};
    g.macro_writeback_candidate = {false, false, false, false, false};
    g.pin_names = {"u0:A", "u0:Y", "u1:A", "u1:Y", "IN:P", "OUT:P", "buf0:A", "buf0:Y", "u1:B"};
    g.pin_direct = {"INPUT", "OUTPUT", "INPUT", "OUTPUT", "OUTPUT", "INPUT", "INPUT", "OUTPUT", "INPUT"};
    g.pin_offset_x.assign(g.pin_names.size(), 0);
    g.pin_offset_y.assign(g.pin_names.size(), 0);
    g.pin2node_map = {0, 0, 1, 1, 3, 4, 2, 2, 1};
    g.pin2net_map = {0, 1, 3, 2, 0, 2, 1, 3, 0};
    g.net_names = {"n0", "n1", "n2", "n3"};
    g.net_weights = {1, 1, 1, 1};
    g.net2pin_map = {{4, 0, 8}, {1, 6}, {3, 5}, {7, 2}};
    g.flat_net2pin_map = {4, 0, 8, 1, 6, 3, 5, 7, 2};
    g.flat_net2pin_start_map = {0, 3, 5, 7, 9};
    g.node2pin_map = {{0, 1}, {2, 8, 3}, {7, 6}, {4}, {5}};
    g.flat_node2pin_map = {0, 1, 2, 8, 3, 7, 6, 4, 5};
    g.flat_node2pin_start_map = {0, 2, 5, 7, 8, 9};
  }
  return g;
}

}  // namespace

int main() {
  using namespace ecc_placeopt;
  using namespace ecc_placeopt::flows;

  // 1. PlacementCursor & stage_budgets / remaining_steps
  {
    PlaceOptConfig cfg = makeMinimalPlacementConfig();
    const auto budgets = stage_budgets(cfg.gp.stages);
    TORCH_CHECK(budgets.size() == 1 && budgets[0] == 5 * 2 * 3);
    PlacementCursor cur{0, 0, 0, 0, 0};
    TORCH_CHECK(cur.start(0) == 0 && cur.start(0, 0) == 0 && cur.start(0, 0, 0) == 0);
    for (int i = 0; i < 3; ++i) cur = cur.after_step(5, 2, 3);
    TORCH_CHECK(cur.stage == 0 && cur.gamma == 0 && cur.density == 1 && cur.sub == 0 && cur.raw_iteration == 3);
    TORCH_CHECK(cur.start(0) == 0 && cur.start(0, 0) == 1 && cur.start(0, 0, 1) == 0 && cur.start(0, 0, 0) == 0);
    TORCH_CHECK(remaining_steps(cfg.gp.stages, cur) == 27);
  }

  // 2. OverflowTracker (high->low crossing vs initial-low deferred to second step + pending defer)
  {
    OverflowTracker tracker(0.4);
    tracker.observe_initial({0.8, 0, PlacementCursor{}, 0, 30});
    TORCH_CHECK(!tracker.observe({0.5, 0, PlacementCursor{0, 0, 0, 1, 1}, 1, 30}).has_value());
    TORCH_CHECK(tracker.observe({0.35, 0, PlacementCursor{0, 0, 0, 2, 2}, 2, 30}, /*pending_transaction=*/true) == std::nullopt);
    auto req = tracker.observe({0.33, 0, PlacementCursor{0, 0, 1, 0, 3}, 3, 30}, /*pending_transaction=*/false);
    TORCH_CHECK(req.has_value());
    TORCH_CHECK(std::abs(req->crossing.overflow - 0.35) < 1e-9);
    TORCH_CHECK(std::abs(req->execution.overflow - 0.33) < 1e-9);
    TORCH_CHECK(tracker.consumed);
    TORCH_CHECK(!tracker.observe({0.2, 0, PlacementCursor{}, 4, 30}).has_value());

    // Initial below threshold defers until first stable step
    OverflowTracker low_init(0.4);
    low_init.observe_initial({0.25, 0, PlacementCursor{}, 0, 30});
    TORCH_CHECK(low_init.pending.has_value() && !low_init.consumed);
    auto req2 = low_init.observe({0.24, 0, PlacementCursor{0, 0, 0, 1, 1}, 1, 30});
    TORCH_CHECK(req2.has_value() && !req2->previous_overflow.has_value());
  }

  // 3. BasicPlaceInit ContinuationSeed + overflow_reference_area + warm schedule density_weight
  {
    PlaceOptConfig cfg = makeMinimalPlacementConfig();
    auto g0 = makeSimpleGeom(false);
    MacroPlaceDB db;
    db.init_db(cfg, g0, nullptr);
    TORCH_CHECK(db.flat_node2pin_map == g0.flat_node2pin_map, "initial import must preserve the backend pin order");
    const double initial_overflow_ref = db.total_movable_node_area;

    NonLinearPlace placer0(cfg, db);
    {
      torch::NoGradGuard ng;
      placer0.pos[0] = 123.5f;
      placer0.pos[db.num_nodes()] = 234.5f;
    }
    const auto old_seed = capture_fillers(db, placer0.pos);
    TORCH_CHECK(old_seed.movable_node_names.size() == 2);
    TORCH_CHECK(old_seed.filler_x.size() == static_cast<std::size_t>(db.num_filler_nodes));

    // Warm schedule capture
    PlaceObj m0(0.0, cfg, db, *placer0.data_collections, placer0.op_collections,
                cfg.gp.stages.at(0));
    {
      torch::NoGradGuard ng;
      m0.density_weight.fill_(0.0125f);
    }
    const auto warm = capture_warm_schedule_state(&m0);

    // Rebuild db with an inserted buffer (shifted terminal NI indices)
    auto g1 = makeSimpleGeom(true);
    db.rebuild(cfg, g1, nullptr);
    auto next_seed = committed_seed(db, old_seed);
    // Simulate keeping exact moved u0 coords in seed and shifting DB
    next_seed.movable_x[0] = 123.5f;
    next_seed.movable_y[0] = 234.5f;
    db.pending_continuation_seed = next_seed;
    db.pending_warm_schedule_state = warm;

    NonLinearPlace placer1(cfg, db);
    {
      // Ascending order cancels +1 and -1 first. With the incoming iDB order
      // the small contribution is rounded away before the cancellation.
      const auto tiny = 0x1p-25f;
      auto pins = (*placer1.op_collections.pin_pos_op)(placer1.pos);
      auto grad = torch::zeros_like(pins);
      grad[2] = 1.0f;
      grad[3] = -1.0f;
      grad[8] = tiny;
      pins.backward(grad);
      TORCH_CHECK(placer1.pos.grad()[1].item<float>() == tiny, "rebuilt cell gradients must follow carrier pin order");
      TORCH_CHECK(g1.node2pin_map[1] == std::vector<int32_t>({2, 8, 3}), "rebuild must not reorder the iDB snapshot");
    }
    TORCH_CHECK(!db.pending_continuation_seed.has_value(), "BasicPlaceInit must consume continuation seed");
    TORCH_CHECK(std::abs(db.overflow_reference_area - initial_overflow_ref) < 1e-6,
                "overflow_reference_area must carry initial reference forward");
    TORCH_CHECK(std::abs(placer1.pos[0].item<float>() - 123.5f) < 1e-6f);
    TORCH_CHECK(std::abs(placer1.pos[db.num_nodes()].item<float>() - 234.5f) < 1e-6f);
    // Fixed IO nodes stayed anchored at end
    TORCH_CHECK(db.node_names[db.num_movable_nodes()] == "IN");

    auto model_cfg = cfg;
    model_cfg.routability.routability_opt_flag = true;
    model_cfg.routability.adjust_gpugr_area_flag = true;
    model_cfg.gp.precond_pin_count_flag = false;
    model_cfg.timing.timing_objective_lane = TimingObjectiveLane::TimingSlewCap;
    PlaceObj m1(0.0, model_cfg, db, *placer1.data_collections, placer1.op_collections,
                model_cfg.gp.stages.at(0));
    {
      torch::NoGradGuard guard;
      auto& net_weights = placer1.data_collections->conn.net_weights;
      const auto original_weights = net_weights.clone();
      net_weights.fill_(2.);
      const auto precond = placer1.op_collections.precondition_op(torch::ones_like(placer1.pos), m1.density_weight);
      TORCH_CHECK(precond[0].item<double>() == .25 && precond[db.num_nodes()].item<double>() == .25,
                  "two pins on weight-two nets must divide both gradient coordinates by four at zero density weight");
      net_weights.copy_(original_weights);
    }
    const auto warm_rep = apply_warm_schedule_state(m1, *db.pending_warm_schedule_state);
    TORCH_CHECK(warm_rep.at("applied").size() == 1);
    TORCH_CHECK(std::abs(m1.density_weight.item<double>() - 0.0125) < 1e-6);

    // MidplaceSchedule L-shape + inflated geometry restore
    MidplaceSchedule sched;
    m1.enable_l_shape_routability = true;
    m1.use_l_shape_routability = true;
    m1.l_shape_grad_target_ratio = 0.14;
    sched.capture(placer1, &m1, 0);
    TORCH_CHECK(sched.enable_l_shape_routability && sched.use_l_shape_routability);

    PlaceOptConfig cfg_keep = cfg;
    cfg_keep.l_shape.l_shape_keep_during_inflation = true;
    m1.enable_l_shape_routability = false;
    sched.restore_l_shape_state(m1, cfg_keep);
    TORCH_CHECK(m1.enable_l_shape_routability, "l_shape_keep_during_inflation should keep L-shape enabled");
    TORCH_CHECK(std::abs(m1.l_shape_grad_target_ratio - 0.14) < 1e-9);

    const auto initial_wns_coeff = m1.timing_wns_coeff;
    const auto initial_tns_coeff = m1.timing_tns_coeff;
    m1.advance_timing_coeff_growth(2.);
    TORCH_CHECK(!m1.timing_coeff_growth_base() && m1.timing_wns_coeff == initial_wns_coeff);
    m1.use_timing_obj = true;
    m1.advance_timing_coeff_growth(2.);
    TORCH_CHECK(m1.timing_wns_coeff == 2. * initial_wns_coeff && m1.timing_tns_coeff == 2. * initial_tns_coeff);
    m1.use_timing_obj = false;
    m1.advance_timing_coeff_growth(2.);
    TORCH_CHECK(m1.timing_coeff_growth_multiplier() == 2.);

    {
      auto timing = std::make_shared<ops::TimingPropagation>();
      timing->last_total_slew_violation = .01;  // ns -> 10 ps
      timing->last_total_cap_violation = .02;  // pF -> 20 fF
      placer1.op_collections.timing_propagation_op = timing;
      m1.timing_slew_weight = 1.;
      m1.timing_cap_weight = 1.;
      m1.timing_grad_balance_weight = .25;
      m1.restore_timing_coeff_state(std::nullopt, 1., 1., 1.);
      const auto zero = torch::tensor(0.);
      auto loss = m1.timing_objective_term_components(torch::tensor(-10.), zero);
      TORCH_CHECK(loss.item<double>() == 10., "placement must scale timing, slew and cap together");
      model_cfg.discrete.placement_sizing_mode = PlacementSizingMode::SizeOnly;
      loss = m1.timing_objective_term_components(torch::tensor(-10.), zero);
      TORCH_CHECK(loss.item<double>() == 32.5, "standalone sizing must retain its electrical weights");
      m1.timing_grad_balance_summary.enabled_terms = std::vector<std::string>{"timing", "cap"};
      loss = m1.timing_objective_term_components(torch::tensor(-10.), zero);
      TORCH_CHECK(loss.item<double>() == 17.5, "a saved balance must scale only the terms it measured");
      placer1.op_collections.timing_propagation_op.reset();
    }

    PlaceOptConfig cfg_pause = cfg;
    cfg_pause.discrete.timing_opt_enabled = true;
    cfg_pause.l_shape.l_shape_keep_during_inflation = false;
    cfg_pause.l_shape.l_shape_overflow_threshold = .3;
    reset_l_shape_policy(cfg_pause, m1);
    disable_l_shape_for_inflation(cfg_pause, m1, 1, /*force=*/true);
    update_l_shape_activation(cfg_pause, m1, .16, 10);
    TORCH_CHECK(m1.l_shape_paused_for_inflation && !m1.enable_l_shape_routability);
    update_l_shape_activation(cfg_pause, m1, .40, 11);
    update_l_shape_activation(cfg_pause, m1, .39, 12);
    sched.capture(placer1, &m1, 0);
    reset_l_shape_policy(cfg_pause, m1);
    sched.restore_l_shape_state(m1, cfg_pause);
    TORCH_CHECK(m1.l_shape_paused_for_inflation && m1.l_shape_reenable_descend_streak == 1
                && m1.l_shape_reenable_last_overflow == .39);
    update_l_shape_activation(cfg_pause, m1, .36, 13);
    update_l_shape_activation(cfg_pause, m1, .32, 14);
    update_l_shape_activation(cfg_pause, m1, .28, 15);
    TORCH_CHECK(!m1.enable_l_shape_routability);
    update_l_shape_activation(cfg_pause, m1, .27, 16);
    TORCH_CHECK(m1.enable_l_shape_routability && !m1.l_shape_paused_for_inflation);
    update_l_shape_activation(cfg_pause, m1, .3, 17);
    TORCH_CHECK(!m1.enable_l_shape_routability && m1.l_shape_paused_for_inflation);

    // 4. S5B1 GP inflation-window ConeOpt session setup, window cap & legacy-trigger suppression
    {
      PlaceOptConfig cone_cfg = cfg;
      cone_cfg.io.place_io_engine = PlaceIoEngine::Ecc;
      cone_cfg.io.result_dir.clear();
      cone_cfg.timing.with_sta = true;
      cone_cfg.gp.global_place_flag = true;
      cone_cfg.gp.macro_place_flag = false;
      cone_cfg.routability.routability_opt_flag = true;
      cone_cfg.discrete.placement_sizing_mode = PlacementSizingMode::PlaceOnly;
      cone_cfg.discrete.timing_opt_buffering_enabled = false;
      cone_cfg.discrete.s5b1_cone_opt_enabled = true;
      cone_cfg.discrete.s5b1_cone_opt_max_windows = 2;
      cone_cfg.discrete.s5b1_cone_opt_max_buffer_fraction = 0.02;
      cone_cfg.repair.repair_buffering_midplace_enable = false;

      const auto mcfg = MidplaceConfig::from_config(cone_cfg);
      TORCH_CHECK(mcfg.mode == "s5b1_cone_opt");
      TORCH_CHECK(mcfg.resume_policy == "warm_schedule");
      TORCH_CHECK(mcfg.continue_placement);
      TORCH_CHECK(mcfg.bounded_steps == 0);
      TORCH_CHECK(!mcfg.resume_s5b1);
      TORCH_CHECK(std::abs(mcfg.max_buffer_fraction - 0.02) < 1e-9);

      std::optional<python_interface::PlaceDBTiming> no_timing;
      MidplaceRepairSession session(cone_cfg, db, g1, no_timing, /*sync_from_idb=*/false);
      TORCH_CHECK(session.tracker.consumed,
                  "s5b1_cone_opt-only session must suppress legacy ovf=0.4 repair_design trigger");
      TORCH_CHECK(session.artifact_path.empty(),
                  "s5b1_cone_opt-only session with empty result_dir must not write to CWD");
      TORCH_CHECK(!session.defers_to_first_inflation_window(placer1),
                  "s5b1_cone_opt must not hijack round 0 with legacy replace_first_inflation_window");
      TORCH_CHECK(session.supports_s5b1_cone_opt(placer1),
                  "s5b1_cone_opt must be supported even when legacy timing_opt_buffering_enabled=false");

      // Offline sync_from_idb=false executes cleanly as noop and increments window counter + cooldown
      auto metric = std::make_shared<EvalMetrics>();
      metric->overflow = torch::tensor(0.18, torch::kDouble);
      PlacementCursor c0{0, 10, 0, 0, 100};
      const auto out1 = session.after_inflation_window(placer1, m1, metric, c0, 1, nullptr, /*area_adjusted=*/true);
      TORCH_CHECK(out1 == GpRunOutcome::kCompleted);
      TORCH_CHECK(session.cone_opt_windows_executed == 1);
      TORCH_CHECK(session.cone_opt_last_window_raw_iter == 100);
      TORCH_CHECK(session.cone_opt_last_inflation_round == 1);

      // Adjacent round (window_index=2, only +2 iters) is skipped to let inflation settle 1 round
      PlacementCursor c_adj{0, 10, 0, 0, 102};
      const auto out_adj = session.after_inflation_window(placer1, m1, metric, c_adj, 2, nullptr, /*area_adjusted=*/true);
      TORCH_CHECK(out_adj == GpRunOutcome::kCompleted);
      TORCH_CHECK(session.cone_opt_windows_executed == 1);

      // When area_adjusted=false, < 15 iter cooldown still blocks rapid re-trigger
      PlacementCursor c_no_adj{0, 10, 0, 0, 105};
      const auto out_na = session.after_inflation_window(placer1, m1, metric, c_no_adj, 3, nullptr, /*area_adjusted=*/false);
      TORCH_CHECK(out_na == GpRunOutcome::kCompleted);
      TORCH_CHECK(session.cone_opt_windows_executed == 1);

      // Distinct spaced inflation round (window_index=3, area_adjusted=true) FIRES Window 2 even within <15 iters!
      PlacementCursor c_r3{0, 10, 0, 0, 104};
      const auto out2 = session.after_inflation_window(placer1, m1, metric, c_r3, 3, nullptr, /*area_adjusted=*/true);
      TORCH_CHECK(out2 == GpRunOutcome::kCompleted);
      TORCH_CHECK(session.cone_opt_windows_executed == 2);
      TORCH_CHECK(!session.supports_s5b1_cone_opt(placer1),
                  "supports_s5b1_cone_opt must turn false after reaching s5b1_cone_opt_max_windows");

      // Even if legacy template JSON sets repair_buffering_midplace_enable=true, s5b1_cone_opt owns the session
      cone_cfg.repair.repair_buffering_midplace_enable = true;
      const auto mcfg_legacy = MidplaceConfig::from_config(cone_cfg);
      TORCH_CHECK(mcfg_legacy.mode == "s5b1_cone_opt" && mcfg_legacy.resume_policy == "warm_schedule");
      MidplaceRepairSession session_legacy(cone_cfg, db, g1, no_timing, /*sync_from_idb=*/false);
      TORCH_CHECK(session_legacy.tracker.consumed,
                  "s5b1_cone_opt must suppress legacy ovf=0.4 trigger even when repair_buffering_midplace_enable=true");
    }
  }

  std::cout << "test_gp_continuation PASSED\n";
  return 0;
}
