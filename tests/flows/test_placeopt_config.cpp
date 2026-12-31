#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/config/runtime_env.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {

void expect_invalid(const ecc_placeopt::Params::Json& json, const char* desc) {
  bool threw = false;
  try {
    (void)ecc_placeopt::parse_placeopt_config_json(json, /*apply_defaults=*/true);
  } catch (const std::exception&) {
    threw = true;
  }
  if (!threw) {
    throw std::runtime_error(std::string("expected exception for: ") + desc);
  }
}

}  // namespace

int main() {
  using namespace ecc_placeopt;

  // 1. JSON + flow default resolution into strongly-typed PlaceOptConfig
  {
    const auto cfg = parse_placeopt_config_json(
        {
            {"flow_kind", "placement"},
            {"place_io_engine", "ecc"},
            {"gpu", 1},
            {"gpu_id", 2},
            {"num_threads", 16},
            {"random_seed", 1234},
            {"deterministic_flag", true},
            {"with_sta", 1},
            {"diff_timing_driven_placement", 1},
            {"differentiable_timing_obj", 1},
            {"timing_objective_lane", "timing_slew_cap"},
            {"timing_aggregation_mode", "smooth"},
            {"timing_opt_enabled", 1},
            {"timing_opt_buffering_enabled", 1},
            {"buffering_mode", "candidate"},
            {"buffering_candidate_strategy", "discrete_net_gradient"},
            {"buffering_candidate_policy", "rebuffer_sites"},
            {"buffering_candidate_drive_type_mode", "fast_buffers"},
            {"timing_buffering_direct_commit", 1},
            {"l_shape_routability_flag", 1},
            {"l_shape_use_ggr_topology", 0},
            {"routability_opt_flag", 1},
            {"adjust_gpugr_area_flag", 1},
            {"global_place_stages", {{{"num_bins_x", 512}, {"num_bins_y", 512}, {"iteration", 1500}}}},
        },
        /*apply_defaults=*/true);
    if (!cfg.device.gpu || cfg.device.gpu_id != 2 || cfg.device.num_threads != 16 || cfg.device.random_seed != 1234) {
      throw std::runtime_error("DeviceConfig mismatch");
    }
    if (cfg.timing.timing_propagation_device != TimingDeviceMode::Inherit) {
      throw std::runtime_error("Expected Inherit timing_propagation_device default on timing_opt_enabled=1");
    }
    if (cfg.timing.timing_coeff_growth_factor != 1.0) {
      throw std::runtime_error("Omitted timing_coeff_growth_factor must disable coefficient growth");
    }
    if (cfg.timing.timing_objective_lane != TimingObjectiveLane::TimingSlewCap ||
        cfg.timing.timing_aggregation_mode != AggregationMode::Smooth) {
      throw std::runtime_error("TimingConfig enum mismatch");
    }
    if (!cfg.discrete.timing_opt_enabled || !cfg.discrete.timing_opt_buffering_enabled ||
        cfg.discrete.buffering_mode != BufferingMode::Candidate ||
        cfg.discrete.buffering_candidate_strategy != BufferingStrategy::DiscreteNetGradient ||
        cfg.discrete.buffering_candidate_policy != CandidateSitePolicy::RebufferSites ||
        cfg.discrete.buffering_candidate_drive_type_mode != CandidateDriveTypeMode::FastBuffers) {
      throw std::runtime_error("SizingBufferingConfig mismatch");
    }
    if (!cfg.l_shape.l_shape_routability_flag || !cfg.routability.routability_opt_flag ||
        !cfg.routability.adjust_gpugr_area_flag) {
      throw std::runtime_error("Routability / LShape config mismatch");
    }
    if (cfg.gp.stages.size() != 1 || cfg.gp.stages[0].num_bins_x != 512 || cfg.gp.stages[0].iteration != 1500) {
      throw std::runtime_error("GlobalPlaceStageConfig mismatch");
    }
  }

  // 2. CLI loader with --set overrides (including stage dot-indexing) and mode presets
  {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "ecc_placeopt_test_cli_config";
    std::filesystem::create_directories(tmp_dir);
    const auto cfg_path = tmp_dir / "dreamplace.json";
    {
      std::ofstream out(cfg_path);
      out << Params::Json{
          {"place_io_engine", "ecc"},
          {"gpu", 0},
          {"with_sta", 1},
          {"global_place_stages", {{{"num_bins_x", 256}, {"num_bins_y", 256}, {"iteration", 1000}}}},
      }.dump(2);
    }

    CliConfigLoadRequest req;
    req.mode = "placement";
    req.config_path = cfg_path;
    req.def_input = tmp_dir / "in.def";
    req.design_name = "demo_top";
    req.result_dir = (tmp_dir / "out").string();
    req.set_overrides = {
        "gpu=1",
        "target_density=0.55",
        "timing_coeff_growth_factor=1.02",
        "global_place_stages.0.iteration=42",
        "diff_sizing_optimization_flows=[[\"quad\", 4, [600.0, 6.0, 1.0, 1.0], 1.5]]",
    };

    const auto cli_cfg = load_cli_placeopt_config(req);
    if (!cli_cfg.device.gpu || std::abs(cli_cfg.geometry.target_density - 0.55) > 1e-9 ||
        cli_cfg.timing.timing_coeff_growth_factor != 1.02 ||
        cli_cfg.gp.stages.at(0).iteration != 42 || cli_cfg.io.base_design_name != "demo_top") {
      throw std::runtime_error("CLI --set override mismatch");
    }
    if (!cli_cfg.discrete.diff_sizing_optimization_flows.has_value() ||
        cli_cfg.discrete.diff_sizing_optimization_flows->size() != 1 ||
        cli_cfg.discrete.diff_sizing_optimization_flows->at(0).action != "quad" ||
        cli_cfg.discrete.diff_sizing_optimization_flows->at(0).rounds != 4 ||
        std::abs(cli_cfg.discrete.diff_sizing_optimization_flows->at(0).selection_percent - 1.5) > 1e-9) {
      throw std::runtime_error("CLI diff_sizing_optimization_flows parse mismatch");
    }

    // Legalization mode preset disables GP, fillers, detailed_place, and STA
    CliConfigLoadRequest lg_req = req;
    lg_req.mode = "legalization";
    lg_req.set_overrides.clear();
    const auto lg_cfg = load_cli_placeopt_config(lg_req);
    if (lg_cfg.gp.global_place_flag || !lg_cfg.gp.legalize_flag || lg_cfg.gp.detailed_place_flag ||
        lg_cfg.geometry.enable_fillers || lg_cfg.timing.with_sta) {
      throw std::runtime_error("Legalization mode preset mismatch");
    }
    std::filesystem::remove_all(tmp_dir);
  }

  // 2b. Batch 1 defaults: inflation_density_weight_scale=0.1, midplace bounded_steps=0, coarse_gp fields
  {
    const auto def_cfg = parse_placeopt_config_json(Params::Json::object(), false);
    if (std::abs(def_cfg.routability.inflation_density_weight_scale - 0.1) > 1e-12) {
      throw std::runtime_error("inflation_density_weight_scale should default to 0.1");
    }
    if (def_cfg.repair.repair_buffering_midplace_bounded_steps != 0) {
      throw std::runtime_error("repair_buffering_midplace_bounded_steps should default to 0");
    }
    if (def_cfg.gp.coarse_gp_only_flag || std::abs(def_cfg.gp.coarse_gp_stop_overflow - 0.1) > 1e-12) {
      throw std::runtime_error("coarse_gp defaults mismatch");
    }
    const auto coarse_cfg = parse_placeopt_config_json(
        {{"coarse_gp_only_flag", 1}, {"coarse_gp_stop_overflow", 0.25}}, true);
    if (!coarse_cfg.gp.coarse_gp_only_flag || std::abs(coarse_cfg.gp.stop_overflow - 0.25) > 1e-12
        || coarse_cfg.gp.legalize_flag || coarse_cfg.gp.detailed_place_flag || coarse_cfg.timing.with_sta) {
      throw std::runtime_error("coarse_gp_only_flag parsed config mismatch");
    }

    // Batch 2: cell padding & DP flags
    const auto pad_cfg = parse_placeopt_config_json(
        {{"cell_padding_sites", 2}, {"single_side_cell_padding_flag", 1},
         {"detailed_place_iters", 3}, {"detailed_place_with_padding_flag", 1},
         {"skip_legalize_if_legal_flag", 1}},
        false);
    if (pad_cfg.geometry.cell_padding_sites != 2 || !pad_cfg.geometry.single_side_cell_padding_flag
        || pad_cfg.gp.detailed_place_iters != 3 || !pad_cfg.gp.detailed_place_with_padding_flag
        || !pad_cfg.gp.skip_legalize_if_legal_flag) {
      throw std::runtime_error("Batch 2 cell_padding / DP config parse mismatch");
    }
    expect_invalid({{"cell_padding_sites", -1}}, "negative cell_padding_sites");
    expect_invalid({{"single_side_cell_padding_flag", 2}}, "non-binary single_side_cell_padding_flag");
    expect_invalid({{"detailed_place_with_padding_flag", 2}}, "non-binary detailed_place_with_padding_flag");

    // Batch 3: timing-driven detailed placement defaults & overrides
    if (!def_cfg.gp.detailed_place_timing_weight_flag ||
        def_cfg.gp.detailed_place_timing_weight_mode != DetailedPlaceTimingWeightMode::StarTdp ||
        std::abs(def_cfg.gp.detailed_place_net_weight_max - 4.0) > 1e-12 ||
        std::abs(def_cfg.gp.detailed_place_net_weight_exponent - 2.0) > 1e-12 ||
        std::abs(def_cfg.gp.detailed_place_net_weight_slack_margin_ratio - 0.05) > 1e-12 ||
        std::abs(def_cfg.gp.detailed_place_critical_max_disp_rows - (-1.0)) > 1e-12 ||
        std::abs(def_cfg.gp.detailed_place_sequential_max_disp_rows - 14.0) > 1e-12 ||
        !def_cfg.gp.detailed_place_lock_clock_tree_flag ||
        !def_cfg.gp.detailed_place_zero_clock_net_weight_flag) {
      throw std::runtime_error("Batch 3 timing-DP defaults mismatch");
    }
    const auto dp_timing_cfg = parse_placeopt_config_json(
        {{"detailed_place_timing_weight_flag", 0},
         {"detailed_place_timing_weight_mode", "slack"},
         {"detailed_place_net_weight_max", 6.5},
         {"detailed_place_net_weight_exponent", 1.5},
         {"detailed_place_net_weight_slack_margin_ratio", 0.1},
         {"detailed_place_critical_max_disp_rows", 8.0},
         {"detailed_place_sequential_max_disp_rows", 20.0},
         {"detailed_place_lock_clock_tree_flag", 0},
         {"detailed_place_zero_clock_net_weight_flag", 0}},
        false);
    if (dp_timing_cfg.gp.detailed_place_timing_weight_flag ||
        dp_timing_cfg.gp.detailed_place_timing_weight_mode != DetailedPlaceTimingWeightMode::Slack ||
        std::abs(dp_timing_cfg.gp.detailed_place_net_weight_max - 6.5) > 1e-12 ||
        std::abs(dp_timing_cfg.gp.detailed_place_net_weight_exponent - 1.5) > 1e-12 ||
        std::abs(dp_timing_cfg.gp.detailed_place_net_weight_slack_margin_ratio - 0.1) > 1e-12 ||
        std::abs(dp_timing_cfg.gp.detailed_place_critical_max_disp_rows - 8.0) > 1e-12 ||
        std::abs(dp_timing_cfg.gp.detailed_place_sequential_max_disp_rows - 20.0) > 1e-12 ||
        dp_timing_cfg.gp.detailed_place_lock_clock_tree_flag ||
        dp_timing_cfg.gp.detailed_place_zero_clock_net_weight_flag) {
      throw std::runtime_error("Batch 3 timing-DP parsed overrides mismatch");
    }
    expect_invalid({{"detailed_place_timing_weight_mode", "bogus_dp_mode"}},
                   "invalid DetailedPlaceTimingWeightMode");
  }

  // 3. Invalid enum values fail fast at config parse boundary
  expect_invalid({{"timing_aggregation_mode", "not_a_mode"}}, "invalid AggregationMode");
  expect_invalid({{"gpugr_backend", "invalid_backend"}}, "invalid GpuGrBackend");
  expect_invalid({{"placement_sizing_mode", "unknown_mode"}}, "invalid PlacementSizingMode");
  expect_invalid({{"timing_objective_lane", "bogus_lane"}}, "invalid TimingObjectiveLane");

  // 4. RuntimeEnvConfig canonical + legacy alias parsing
  {
    unsetenv("ECC_PLACEOPT_SIZING_ROUND_ACTION_TRACE");
    const auto defaults = refresh_runtime_env();
    if (defaults.sizing_round_action_trace) {
      throw std::runtime_error("ECC_PLACEOPT_SIZING_ROUND_ACTION_TRACE should default to false");
    }
    setenv("ECC_PLACEOPT_GP_STATE_TRACE_STEPS", "12", 1);
    setenv("AIMP_TIMING_GRAD_COMPONENTS", "1", 1);
    setenv("REBUFFER_PATCH_SCHEDULE_CACHE", "true", 1);
    setenv("ECC_PLACEOPT_SIZING_ROUND_ACTION_TRACE", "1", 1);
    const auto env = refresh_runtime_env();
    if (env.gp_state_trace_steps != 12 || !env.timing_grad_components || !env.rebuffer_patch_schedule_cache
        || !env.sizing_round_action_trace) {
      throw std::runtime_error("RuntimeEnvConfig canonical/legacy env parsing mismatch");
    }
    unsetenv("ECC_PLACEOPT_GP_STATE_TRACE_STEPS");
    unsetenv("AIMP_TIMING_GRAD_COMPONENTS");
    unsetenv("REBUFFER_PATCH_SCHEDULE_CACHE");
    unsetenv("ECC_PLACEOPT_SIZING_ROUND_ACTION_TRACE");
    refresh_runtime_env();
  }

  // 7. S5B1 GP inflation-window ConeOpt config parsing & validation
  {
    const auto cfg_default = parse_placeopt_config_json(
        {{"flow_kind", "placement"}, {"place_io_engine", "ecc"}}, /*apply_defaults=*/true);
    if (cfg_default.discrete.s5b1_cone_opt_enabled ||
        cfg_default.discrete.s5b1_cone_opt_max_windows != 2 ||
        !cfg_default.discrete.s5b1_cone_opt_area_reclaim ||
        !cfg_default.discrete.s5b1_cone_opt_drv_repair ||
        std::abs(cfg_default.discrete.s5b1_cone_opt_max_buffer_fraction - 0.015) > 1e-9 ||
        std::abs(cfg_default.discrete.s5b1_cone_opt_area_budget_fraction - 0.015) > 1e-9 ||
        cfg_default.discrete.s5b1_cone_opt_max_commits_per_phase != 64 ||
        std::abs(cfg_default.discrete.s5b1_cone_opt_max_utilization - 0.94) > 1e-9) {
      throw std::runtime_error("s5b1_cone_opt default config mismatch");
    }

    const auto cfg_custom = parse_placeopt_config_json(
        {
            {"flow_kind", "placement"},
            {"place_io_engine", "ecc"},
            {"s5b1_cone_opt_enabled", 1},
            {"s5b1_cone_opt_max_windows", 3},
            {"s5b1_cone_opt_area_reclaim", 0},
            {"s5b1_cone_opt_drv_repair", 0},
            {"s5b1_cone_opt_max_buffer_fraction", 0.02},
            {"s5b1_cone_opt_area_budget_fraction", 0.025},
            {"s5b1_cone_opt_max_commits_per_phase", 48},
            {"s5b1_cone_opt_max_utilization", 0.92},
        },
        /*apply_defaults=*/true);
    if (!cfg_custom.discrete.s5b1_cone_opt_enabled ||
        cfg_custom.discrete.s5b1_cone_opt_max_windows != 3 ||
        cfg_custom.discrete.s5b1_cone_opt_area_reclaim ||
        cfg_custom.discrete.s5b1_cone_opt_drv_repair ||
        std::abs(cfg_custom.discrete.s5b1_cone_opt_max_buffer_fraction - 0.02) > 1e-9 ||
        std::abs(cfg_custom.discrete.s5b1_cone_opt_area_budget_fraction - 0.025) > 1e-9 ||
        cfg_custom.discrete.s5b1_cone_opt_max_commits_per_phase != 48 ||
        std::abs(cfg_custom.discrete.s5b1_cone_opt_max_utilization - 0.92) > 1e-9) {
      throw std::runtime_error("s5b1_cone_opt custom config mismatch");
    }

    expect_invalid({{"s5b1_cone_opt_max_windows", 0}}, "s5b1_cone_opt_max_windows=0");
    expect_invalid({{"s5b1_cone_opt_max_buffer_fraction", 1.5}}, "s5b1_cone_opt_max_buffer_fraction>1");
    expect_invalid({{"s5b1_cone_opt_area_budget_fraction", 0.5}}, "s5b1_cone_opt_area_budget_fraction>0.25");
    expect_invalid({{"s5b1_cone_opt_max_commits_per_phase", 0}}, "s5b1_cone_opt_max_commits_per_phase=0");
    expect_invalid({{"s5b1_cone_opt_max_utilization", 0.3}}, "s5b1_cone_opt_max_utilization<0.5");
  }

  // 8. CLI loader clears timing_placement_carrier for macro_placement and clock_policy_none
  {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "ecc_placeopt_test_cli_noclk";
    std::filesystem::create_directories(tmp_dir);
    const auto cfg_path = tmp_dir / "placement.json";
    {
      std::ofstream out(cfg_path);
      out << Params::Json{
          {"place_io_engine", "ecc"},
          {"gpu", 0},
          {"with_sta", 1},
          {"timing_eval_flag", 1},
          {"diff_timing_driven_placement", 1},
          {"differentiable_timing_obj", 1},
          {"timing_opt_enabled", 1},
          {"timing_placement_carrier", "star_pin_pair"},
          {"l_shape_routability_flag", 1},
          {"l_shape_use_ggr_topology", 0},
          {"global_place_stages", {{{"num_bins_x", 64}, {"num_bins_y", 64}, {"iteration", 100}}}},
      }.dump(2);
    }
    CliConfigLoadRequest macro_req;
    macro_req.mode = "macro_placement";
    macro_req.config_path = cfg_path;
    macro_req.def_input = tmp_dir / "top.def";
    macro_req.design_name = "top";
    macro_req.result_dir = (tmp_dir / "res").string();
    const auto macro_cfg = load_cli_placeopt_config(macro_req);
    if (macro_cfg.timing.with_sta || !macro_cfg.gp.macro_only || !macro_cfg.gp.macro_place_flag) {
      throw std::runtime_error("macro_placement should disable STA even when timing_placement_carrier is set");
    }

    CliConfigLoadRequest noclk_req = macro_req;
    noclk_req.mode = "placement";
    noclk_req.clock_policy_none = true;
    const auto noclk_cfg = load_cli_placeopt_config(noclk_req);
    if (noclk_cfg.timing.with_sta || noclk_cfg.timing.diff_timing_driven_placement ||
        noclk_cfg.discrete.timing_opt_enabled || noclk_cfg.l_shape.l_shape_use_ggr_topology) {
      throw std::runtime_error("clock_policy_none should disable STA/timing_opt cleanly");
    }
  }

  std::cout << "test_placeopt_config PASSED\n";
  return 0;
}
