#pragma once

/// @file placeopt_config.h
/// @brief Strongly-typed C++ configuration structs and mode enums for ecc-placeopt.
///
/// All JSON coercion, `--set` CLI overrides, and flow-default resolution happen
/// once at the config loader boundary (`config_loader.h`). Business flows,
/// engines, and operators consume `PlaceOptConfig` directly with zero runtime
/// JSON key lookups or weak-typed Python truthy/string conversions.

#include <ecc_placeopt/config/star_tdp_config.h>
#include <ecc_placeopt/flows/flow_profiles.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace ecc_placeopt {

enum class PlaceIoEngine { Ecc, Ieda, OpenRoad };
enum class PlacementSizingMode { PlaceOnly, SizeOnly, Joint };
enum class SizingParameterization { Logits, RealSize };
enum class TimingRcMode { Placement, Gr, Spef };
enum class TimingDeviceMode { Inherit, Cpu, Cuda };
enum class AggregationMode { Smooth, Hard, AveSmooth };
enum class MetricScope { SetupOnly, SetupPlusRecovery, AllEndpoints };
enum class SurrogateMode { LutOnly, SurrogateOnly, Mixed };
enum class TimingObjectiveLane { TimingOnly, TimingSlewCap, TimingCap, TimingSlew, TimingSlewCapLeakage, Full };
enum class TimingCarrierMode { DirectLoss, Pin2Pin, GradientNetWeight, StarPinPair };
enum class ActionGradientMode { Off, LutAction };
enum class BufferingMode { Segment, Candidate };
enum class BufferingStrategy { Continuous, DiscreteNetGradient };
enum class CandidateSitePolicy { SegmentOnly, RebufferSites };
enum class CandidateDriveTypeMode { SingleFixed, FourStrengthTable, FastBuffers };
enum class GpuGrBackend { Auto, Cuda, CpuPr, CpuPrMt, CpuPrMaze };
enum class CongestionMode { Union, MaxHv, MaxHvEffective, Layer3dShorts, Layer3dMax, ActiveDirShorts };
enum class FillerConsumptionMode { FillerFirst, Proportional, CapacityOnly };
enum class PruningMode { Off, Static, Dynamic };
enum class CoefficientPolicyMode { Inherit, Fixed };
enum class DetailedPlaceTimingWeightMode { Slack, StarTdp };

const char* to_string(PlaceIoEngine v);
const char* to_string(PlacementSizingMode v);
const char* to_string(SizingParameterization v);
const char* to_string(TimingRcMode v);
const char* to_string(TimingDeviceMode v);
const char* to_string(AggregationMode v);
const char* to_string(MetricScope v);
const char* to_string(SurrogateMode v);
const char* to_string(TimingObjectiveLane v);
const char* to_string(TimingCarrierMode v);
const char* to_string(ActionGradientMode v);
const char* to_string(BufferingMode v);
const char* to_string(BufferingStrategy v);
const char* to_string(CandidateDriveTypeMode v);
const char* to_string(GpuGrBackend v);
const char* to_string(CongestionMode v);
const char* to_string(FillerConsumptionMode v);
const char* to_string(PruningMode v);
const char* to_string(CoefficientPolicyMode v);
const char* to_string(DetailedPlaceTimingWeightMode v);

PlaceIoEngine parse_place_io_engine(const std::string& s);
PlacementSizingMode parse_placement_sizing_mode(const std::string& s);
SizingParameterization parse_sizing_parameterization(const std::string& s);
TimingRcMode parse_timing_rc_mode(const std::string& s);
TimingDeviceMode parse_timing_device_mode(const std::string& s);
AggregationMode parse_aggregation_mode(const std::string& s);
MetricScope parse_metric_scope(const std::string& s);
SurrogateMode parse_surrogate_mode(const std::string& s);
TimingObjectiveLane parse_timing_objective_lane(const std::string& s);
TimingCarrierMode parse_timing_carrier_mode(const std::string& s);
ActionGradientMode parse_action_gradient_mode(const std::string& s);
BufferingMode parse_buffering_mode(const std::string& s);
BufferingStrategy parse_buffering_strategy(const std::string& s, const char* which = "buffering strategy");
CandidateDriveTypeMode parse_candidate_drive_type_mode(const std::string& s);
GpuGrBackend parse_gpugr_backend(const std::string& s);
CongestionMode parse_congestion_mode(const std::string& s);
FillerConsumptionMode parse_filler_consumption_mode(const std::string& s);
PruningMode parse_pruning_mode(const std::string& s);
CoefficientPolicyMode parse_coefficient_policy_mode(const std::string& s);

struct GlobalPlaceStageConfig {
  int32_t num_bins_x = 256;
  int32_t num_bins_y = 256;
  int64_t iteration = 3000;
  double learning_rate = 0.01;
  double learning_rate_decay = 1.0;
  std::string wirelength = "weighted_average";
  std::string optimizer = "nesterov";
  int64_t Llambda_density_weight_iteration = 1;
  int64_t Lsub_iteration = 1;
  std::optional<int64_t> routability_Lsub_iteration;

  int64_t effective_routability_Lsub_iteration() const {
    return routability_Lsub_iteration.value_or(Lsub_iteration);
  }
};

struct DesignInputsConfig {
  std::vector<std::filesystem::path> lib_paths;
  std::vector<std::filesystem::path> lef_paths;
  std::string tech_lef_path;
  std::string sdc_path;
  std::string spef_path;
  std::string rcx_config;
  std::string sta_config;
  std::string work_dir;
  int thread_number = 2;
  int max_paths = 20;
  std::string timing_mode = "model_only";
};

struct HoldCoefficients {
  double wns = 0.0;
  double tns = 0.0;
};

struct TimingCoefficientPolicy {
  CoefficientPolicyMode mode = CoefficientPolicyMode::Fixed;
  std::optional<double> wns = 500.0;
  std::optional<double> tns = 5.0;
  std::optional<double> slew = 1.0;
  std::optional<double> cap = 1.0;
  std::optional<double> hold_wns;
  std::optional<double> hold_tns;
};

struct DiffSizingPhaseConfig {
  std::string action = "up";
  int64_t rounds = 0;
  double wns = 500.0;
  double tns = 5.0;
  double slew = 1.0;
  double cap = 1.0;
  double hold_wns = 0.0;
  double hold_tns = 0.0;
  double selection_percent = 1.0;
};

struct DiffOptPhaseConfig {
  std::string action = "bf";
  int64_t steps = 10;
  double wns = 500.0;
  double tns = 5.0;
  double slew = 1.0;
  double cap = 1.0;
  double hold_wns = 0.0;
  double hold_tns = 0.0;
};

struct RepairBufferingOverrides {
  // repair_design overrides
  std::optional<int> max_fanout;
  std::optional<double> cap_margin;
  std::optional<double> slew_margin;
  std::optional<double> max_wire_length;
  std::optional<std::string> steiner_provider;
  std::optional<bool> use_pin_offset;
  std::optional<bool> repair_design_max_transition_load;
  std::optional<bool> repair_design_global_target_load_resize;
  std::optional<double> r_unit;
  std::optional<double> c_unit;

  // repair_timing overrides
  std::optional<double> setup_margin_ns;
  std::optional<int> commit_verify_chunk;
  std::optional<int> python_timing_candidate_top_k;
  std::optional<double> commit_verify_wns_margin_ps;
  std::optional<double> commit_verify_tns_margin_ps;
  std::optional<int> max_buffers;
  std::optional<double> max_buffer_fraction;
  std::optional<std::string> buffer_set;
  std::optional<bool> resize_drivers;
  std::optional<bool> allow_decreasing_slack;
  std::optional<int> decreasing_slack_max_passes;
  std::optional<bool> openroad_journal_keep_nonimproving;
  std::optional<bool> enforce_timing_buffer_move_fanout;
  std::optional<int> timing_max_fanout;
  std::optional<bool> use_downstream_slew_delay_bonus;
  std::optional<bool> native_tree_queue;
  std::optional<bool> native_tree_per_driver;
  std::optional<bool> native_tree_branch_queue;
  std::optional<bool> native_tree_round_robin;
  std::optional<int> native_tree_round_robin_endpoint_window;
  std::optional<int> native_tree_round_robin_endpoint_quantum;
  std::optional<int> native_tree_max_attempts_per_endpoint;
  std::optional<int> native_tree_candidate_variants;
  std::optional<int> native_tree_branch_candidate_variants;
  std::optional<bool> native_tree_branch_global_acceptance;
};

struct IoConfig {
  PlaceIoEngine place_io_engine = PlaceIoEngine::Ecc;
  std::string dtype = "float32";
  std::string def_input;
  std::string verilog_input;
  std::string aux_input;
  std::string route_info_input = "default";
  std::string spef_input;
  std::vector<std::string> lef_input;
  std::string result_dir;
  std::string base_design_name = "design";
  DesignInputsConfig design_inputs;
};

struct DeviceConfig {
  bool gpu = false;
  int64_t gpu_id = 0;
  int num_threads = 8;
  uint64_t random_seed = 3000;
  bool deterministic_flag = true;
};

struct GeometryRuntimeConfig {
  double scale_factor = 1.0;
  std::array<double, 2> shift_factor{0.0, 0.0};
  double bndry_padding_x = 0.0;
  double bndry_padding_y = 0.0;
  double cell_padding_x = 0.0;
  int64_t cell_padding_sites = 0;
  bool single_side_cell_padding_flag = false;
  double macro_halo_x = 0.0;
  double macro_halo_y = 0.0;
  double macro_pin_halo_x = 0.0;
  double macro_pin_halo_y = 0.0;
  double target_density = 0.4;
  int32_t num_bins_x = 256;
  int32_t num_bins_y = 256;
  bool auto_adjust_bins = true;
  bool enhanced_auto_adjust_bins = false;
  bool enable_fillers = false;
  double pin_density = -1.0;
  double unit_pin_capacity = 0.058;
  double ignore_net_degree = 1000000.0;
  double ignore_net_weight = 1.0;
  double max_net_weight = std::numeric_limits<double>::infinity();
  bool zero_clock_net_weight_flag = false;
  bool risa_weights = false;
  std::string overflow_reference_mode = "initial";
  double init_loc_perc_x = 0.5;
  double init_loc_perc_y = 0.5;
  bool random_center_init_flag = true;
};

struct GlobalPlaceConfig {
  flows::FlowKind flow_kind = flows::FlowKind::PLACEMENT;
  bool global_place_flag = true;
  bool macro_only = false;
  bool macro_place_flag = false;
  bool macro_overlap_flag = false;
  bool two_stage_flag = false;
  double two_stage_density_scaler = 1000.0;
  bool legalize_flag = true;
  bool skip_legalize_if_legal_flag = false;
  bool detailed_place_flag = true;
  int64_t detailed_place_iters = 1;
  bool detailed_place_with_padding_flag = false;
  bool detailed_place_timing_weight_flag = true;
  DetailedPlaceTimingWeightMode detailed_place_timing_weight_mode = DetailedPlaceTimingWeightMode::StarTdp;
  double detailed_place_net_weight_max = 4.0;
  double detailed_place_net_weight_exponent = 2.0;
  double detailed_place_net_weight_slack_margin_ratio = 0.05;
  double detailed_place_critical_max_disp_rows = -1.0;
  double detailed_place_sequential_max_disp_rows = 14.0;
  bool detailed_place_lock_clock_tree_flag = true;
  bool detailed_place_zero_clock_net_weight_flag = true;
  std::string detailed_place_engine;
  bool evaluate_pl = false;
  bool plot_flag = false;
  int64_t plot_interval = 100;
  double gp_noise_ratio = 0.0;
  double density_weight = 8e-5;
  double gamma = 4.0;
  double stop_overflow = 0.1;
  bool coarse_gp_only_flag = false;
  double coarse_gp_stop_overflow = 0.1;
  double placement_overflow_tolerance = 0.0;
  bool use_bb = false;
  std::optional<double> placement_initial_learning_rate_max;
  bool precond_pin_count_flag = false;
  double replace_lower_pcof = 0.95;
  double replace_upper_pcof = 1.05;
  double replace_ref_hpwl = 350000.0;
  bool replace_skip_energy_flag = false;
  double iopin_density_weight = 3.0;
  double m2_pg_rail_density_weight = 1.0;
  bool ieda_m2_pg_rail_blockage_flag = false;
  bool m2_pg_rail_legalization_blockage_flag = false;
  bool m2_pa_refine_flag = false;
  bool egr_padding_flag = false;
  bool post_legalization_adaptive_padding_flag = false;
  int64_t post_legalization_padding_rounds = 1;
  int64_t early_stop_patience = 0;
  bool early_stop_restore_best = true;
  double early_stop_min_delta = 0.0;
  std::vector<GlobalPlaceStageConfig> stages = {GlobalPlaceStageConfig{}};
};

struct RoutabilityConfig {
  bool routability_opt_flag = false;
  bool get_congestion_map = false;
  bool adjust_gpugr_area_flag = false;
  bool adjust_nctugr_area_flag = false;
  bool adjust_rudy_area_flag = false;
  bool adjust_pin_area_flag = false;
  bool modularity_inflation_flag = false;
  bool enhanced_inflation_flag = false;
  std::string enhanced_inflation_select_metric = "overflow";
  bool gpugr_first_inflation_exit = false;
  bool legalize_before_each_inflation_flag = false;
  int64_t max_num_area_adjust = 5;
  int64_t inflation_min_interval = 0;
  double node_area_adjust_overflow = 0.15;
  double area_adjust_stop_ratio = 0.01;
  double route_area_adjust_stop_ratio = 0.01;
  double pin_area_adjust_stop_ratio = 0.05;
  double max_route_opt_adjust_rate = 2.0;
  double max_pin_opt_adjust_rate = 1.5;
  double route_opt_adjust_exponent = 2.0;
  double inflation_area_budget_ratio = 0.1;
  bool inflation_sync_node_areas_flag = true;
  bool inflation_auto_activation_flag = false;
  double inflation_density_weight_scale = 0.1;
  FillerConsumptionMode inflation_filler_consumption_mode = FillerConsumptionMode::FillerFirst;
  int32_t route_num_bins_x = 512;
  int32_t route_num_bins_y = 512;
  GpuGrBackend gpugr_backend = GpuGrBackend::Auto;
  std::string gpugr_bottom_routing_layer;
  std::string gpugr_top_routing_layer;
  CongestionMode gpugr_area_adjust_congestion_mode = CongestionMode::MaxHv;
  int gpugr_area_adjust_rrr_iters = 0;
  int gpugr_area_adjust_cpp_log_level = 2;
  bool gpugr_area_adjust_verbose_parser_log = false;
  bool gpugr_area_adjust_skip_m1_route = true;
  bool gpugr_area_adjust_save_artifacts = false;
  bool gpugr_area_adjust_keep_temp_def = false;
  bool gpugr_parser_cache_enable = true;

  // Dual-backend (CUDA + OpenMP CPU) Native 3D Global Router
  bool native_gpugr_flag = false;
  int native_gpugr_dgr_iters = 4;
  double native_gpugr_dgr_temperature = 1.0;
  bool native_gpugr_use_dgr_soft_weights = false;
  bool native_gpugr_inflation_lz_maze_flag = false;
  int native_gpugr_dgr_warm_iters = 2;
  int native_gpugr_maze_iters = 2;
  int native_gpugr_maze_sweeps = 3;

  // FastEGR (ecc-tools irt::FastEgrSession) pure-CPU GP routability & inflation
  bool fast_egr_l_shape_flag = false;
  bool fast_egr_area_adjust_flag = false;
  std::string fast_egr_area_adjust_bbox_mode = "die";
  std::string fast_egr_area_adjust_grid_mode = "placement";
  std::string fast_egr_bottom_routing_layer;
  std::string fast_egr_top_routing_layer;
  double fast_egr_mov_usage_weight = 1.0;
  double fast_egr_via_usage_weight = 1.0;
  bool fast_egr_clamp_initial_density = true;
  bool fast_egr_exact_track_clearance = false;
  bool fast_egr_area_adjust_exact_track_clearance = true;
};

struct LShapeConfig {
  bool l_shape_routability_flag = false;
  bool l_direction_use_gpugr = true;
  bool l_shape_use_ggr_topology = false;
  bool l_shape_capacity_al_enable = false;
  bool l_shape_boundary_source_enable = false;
  bool soft_l_assignment = false;
  bool l_shape_fast_mode = false;
  bool l_shape_prefix_kernel_flag = true;
  int l_shape_midpoint_anchor_flag = 1;
  int l_shape_length_grad_flag = 0;
  bool l_shape_physical_calibration_flag = true;
  int64_t l_shape_al_update_interval = 5;
  bool l_shape_dynamic_ggr_trigger_flag = false;
  bool l_shape_auto_activation_flag = false;
  bool l_shape_inflation_recovery_gate_flag = false;
  std::string l_shape_gradient_mode = "translation";
  double l_shape_grad_target_ratio = 0.2;
  double l_shape_grad_target_ratio_min = 0.05;
  double l_shape_grad_target_ratio_max = 0.2;
  double l_shape_overflow_threshold = 0.2;
  bool l_shape_overflow_update_flag = true;
  double l_shape_overflow_ema_beta = 0.8;
  double l_shape_overflow_deadband = 1e-4;
  double l_shape_overflow_update_k = 2.0;
  int64_t l_shape_update_interval = 30;
  bool l_shape_keep_during_inflation = false;
  bool l_shape_auto_disable_flag = false;
  bool l_shape_plot_flag = false;
  bool l_shape_profile_flag = false;
  bool l_shape_collect_edge_geometry_stats = false;
  double l_shape_weight_momentum = 0.1;
  double l_shape_weight_min = 1e-12;
  double l_shape_weight_max = 1.0;
  double l_shape_weight_max_multiplier = 10.0;
  bool l_shape_preserve_weight_anchor = false;
  double l_shape_filler_reverse_force = 0.0;
  double l_shape_filler_pseudo_wire_ratio = 0.0;
  int gpugr_l_direction_rrr_iters = 0;
  bool gpugr_l_direction_save_artifacts = false;
};

struct TimingConfig {
  bool with_sta = false;
  bool timing_opt_flag = false;
  bool timing_eval_flag = false;
  TimingRcMode timing_rc_mode = TimingRcMode::Placement;
  double spef_coupling_cap_scale = 1.0;
  bool spef_reconcile_lumped_cap = false;
  int gr_sizing_rrr_iters = 0;
  bool diff_timing_driven_placement = false;
  bool differentiable_timing_obj = false;
  TimingCarrierMode timing_placement_carrier = TimingCarrierMode::StarPinPair;
  StarTdpConfig star;
  TimingObjectiveLane timing_objective_lane = TimingObjectiveLane::TimingOnly;
  SurrogateMode timing_surrogate_mode = SurrogateMode::LutOnly;
  bool timing_keep_during_inflation = false;
  TimingDeviceMode timing_propagation_device = TimingDeviceMode::Inherit;
  bool timing_propagation_parity_check = false;
  bool timing_propagation_profile = false;
  bool timing_obj_profile = false;
  bool export_pin_violation_csv = false;
  bool production_fast_loop = true;
  AggregationMode timing_aggregation_mode = AggregationMode::Smooth;
  double timing_aggregation_tau_ps = 2.0;
  MetricScope timing_metric_scope = MetricScope::SetupPlusRecovery;
  std::string timing_lut_2d_native_op = "auto";
  double timing_wns_coeff = 0.01;
  double timing_tns_coeff = 0.0001;
  double timing_slew_weight = 1.0;
  double timing_cap_weight = 1.0;
  double timing_leakage_weight = 0.0;
  double timing_coeff_growth_factor = 1.0;
  double timing_grad_balance_target_ratio = 0.01;
  std::optional<double> timing_grad_balance_weight;
  bool timing_grad_balance_reset_on_restart = true;
  int64_t timing_topology_refresh_interval = 10;
  double timing_topology_enable_overflow_threshold = 0.2;
  std::optional<int64_t> timing_artifact_write_interval;
  int64_t pin_violation_detail_interval = 0;
  bool timing_hold_enabled = false;
  double timing_setup_margin_ns = 0.0;
  double timing_hold_margin_ns = 0.0;
  HoldCoefficients timing_hold_coefficients;
  bool enable_net_weighting = false;
  bool pin2pin_net_weighting = false;
  std::string net_weighting_scheme;
  std::optional<double> net_weighting_npaths;
  double net_weighting_npaths_ratio = 0.03;
  int64_t net_weighting_nendpoints = 0;
  bool net_weighting_nendpoints_explicit = false;
  int64_t net_weighting_update_interval = 15;
  double momentum_decay_factor = 0.5;
  double timing_gradient_net_weight_scale = 0.4;
  double timing_gradient_net_weight_max = 2.0;
  double pin2pin_weight = 0.0005;
  double pin2pin_min_weight = 0.0;
  double pin2pin_max_weight = std::numeric_limits<double>::infinity();
  double pin2pin_accumulate_weight = 0.0;
  PruningMode critical_endpoint_pruning_mode = PruningMode::Off;
  int64_t critical_endpoint_top_k = 256;
  int64_t critical_endpoint_refresh_interval = 10;
  int64_t critical_endpoint_hysteresis_interval = 3;
  int64_t critical_endpoint_full_refresh_interval = 50;
  double critical_endpoint_slack_window_ps = 100.0;
};

struct CellModelConfig {
  std::string cell_model_schema = "main_id_arc_offset_piecewise_linear";
  std::string piecewise_gradient_mode = "native_piecewise";
  std::string surrogate_cache_root;
  std::optional<std::string> cell_model_forward_profile;
  std::optional<std::string> cell_model_lut_boundary_mode;
  int cell_modeling_num_threads = 1;
};

struct SizingBufferingConfig {
  PlacementSizingMode placement_sizing_mode = PlacementSizingMode::PlaceOnly;
  SizingParameterization sizing_parameterization = SizingParameterization::Logits;
  std::string continuous_size_dynamics_mode = "none";
  std::string real_size_execution_mode = "continuous_only";
  double real_size_learning_rate = 0.1;
  int64_t real_size_warmup_steps = 0;
  std::optional<double> sizing_learning_rate;
  double size_density_area_weight = 0.1;
  bool sizing_limit_profile = false;
  std::string projection_resolver = "argmin";
  std::string projection_objective_profile = "current";

  bool timing_opt_enabled = false;
  bool timing_opt_buffering_enabled = false;
  int64_t timing_opt_max_windows = 5;
  int64_t timing_opt_sizing_rounds = 10;
  int64_t timing_opt_buffering_rounds = 3;
  std::vector<double> timing_opt_overflow_milestones;
  TimingCoefficientPolicy timing_opt_coefficients;

  // S5B1 GP inflation-window ConeOpt (+ AreaRecovery + FastEGR congestion field)
  bool s5b1_cone_opt_enabled = false;
  bool s5b1_cone_opt_slack_loss_cones = false;
  bool s5b1_cone_opt_independent_topology_waves = false;
  bool s5b1_cone_opt_per_group_band = false;
  bool s5b1_cone_opt_flow_ranking = false;
  int64_t s5b1_cone_opt_max_windows = 2;
  bool s5b1_cone_opt_area_reclaim = true;
  bool s5b1_cone_opt_drv_repair = true;
  bool s5b1_cone_opt_deferred_midplace = false;
  bool s5b1_cone_opt_full_vt_sweep = false;
  bool s5b1_cone_opt_allow_tree_rebuffer = false;
  double s5b1_cone_opt_max_buffer_fraction = 0.015;
  double s5b1_cone_opt_area_budget_fraction = 0.015;
  uint32_t s5b1_cone_opt_max_commits_per_phase = 64;
  double s5b1_cone_opt_max_utilization = 0.94;
  bool s5b1_cone_opt_use_opensta = false;
  std::string s5b1_cone_opt_top_module;
  int s5b1_cone_opt_sta_threads = 4;
  std::string s5b1_cone_opt_sizer_config;
  std::string s5b1_cone_opt_rt_config;
  std::string s5b1_cone_opt_captbl_file;
  std::string s5b1_cone_opt_early_captbl_file;
  // Unset values inherit the sizer JSON, including its early table mode.
  std::optional<bool> s5b1_cone_opt_early_captbl_resistance_only;
  std::optional<double> s5b1_cone_opt_late_temperature_c;
  std::optional<double> s5b1_cone_opt_early_temperature_c;
  bool s5b1_cone_opt_strict_captbl = false;
  bool s5b1_cone_opt_gr_setup_use_lef_rc = false;
  std::optional<int32_t> s5b1_cone_opt_min_route_layer;
  std::optional<int32_t> s5b1_cone_opt_max_route_layer;
  std::optional<float> s5b1_cone_opt_max_fanout;
  std::optional<double> s5b1_cone_opt_cli_max_utilization;
  std::vector<std::string> s5b1_cone_opt_min_lib_paths;
  std::vector<std::string> s5b1_cone_opt_link_lib_paths;
  std::string s5b1_cone_opt_delay_calc = "dmp_ceff_elmore";
  std::string s5b1_cone_opt_min_sdc_path;
  bool s5b1_cone_opt_use_exact_egr = true;
  std::vector<std::string> s5b1_cone_opt_dont_use;
  float s5b1_cone_opt_slew_margin = 0.0f;
  float s5b1_cone_opt_cap_margin = 0.0f;

  ActionGradientMode timing_action_gradient_mode = ActionGradientMode::Off;
  std::string timing_action_score_objective = "tns";
  double timing_action_tns_margin_ps = 0.0;
  bool timing_action_drive_load_feedback = true;
  bool timing_action_pin_cap_gradient = true;
  bool timing_action_load_delta = false;
  bool timing_action_trial_record_only = false;
  std::string timing_sizing_action = "up";
  bool timing_sizing_incremental_commit = true;
  bool timing_buffering_incremental_commit = true;
  bool timing_buffering_direct_commit = true;
  double discrete_gradient_topk_shared_budget_percent = 1.0;

  bool enable_relaxed_buffer_timing = false;
  bool buffering_continuous_relaxed_optimization = false;
  BufferingMode buffering_mode = BufferingMode::Segment;
  BufferingStrategy buffering_segment_strategy = BufferingStrategy::Continuous;
  BufferingStrategy buffering_candidate_strategy = BufferingStrategy::Continuous;
  CandidateSitePolicy buffering_candidate_policy = CandidateSitePolicy::SegmentOnly;
  CandidateDriveTypeMode buffering_candidate_drive_type_mode = CandidateDriveTypeMode::SingleFixed;
  std::string buffering_candidate_drive_strength_table;
  std::string buffering_fixed_buffer_master;  // Empty => auto-discover from timing library
  int64_t buffering_max_repeaters_per_segment = 3;
  double buffering_route_b_selection_fraction = 0.001;
  double buffering_segment_count_z_init = 0.0;
  double buffering_segment_projection_min_z_to_insert = 0.5;
  bool buffering_segment_live_geometry = false;

  std::string joint_quality_profile;
  bool joint_segment_virtual_density_enabled = false;

  int64_t diff_sizing_continuous_steps = 0;
  bool diff_sizing_terminal_gr_sta_enabled = false;
  std::optional<std::vector<DiffSizingPhaseConfig>> diff_sizing_optimization_flows;

  std::string diff_optimization_mode = "buffering";
  double diff_buffering_selection_fraction = 0.001;
  std::optional<std::vector<DiffOptPhaseConfig>> diff_optimization_flows;
};

struct RepairFlowConfig {
  bool repair_buffering_enable = false;
  std::string repair_buffering_mode = "repair_design_then_timing";
  int repair_buffering_max_passes = 20;

  bool repair_buffering_midplace_enable = false;
  double repair_buffering_midplace_overflow = 0.4;
  std::string repair_buffering_midplace_mode = "repair_design";
  bool repair_buffering_midplace_resume_s5b1 = false;
  std::string repair_buffering_midplace_resume_policy = "cold";
  bool repair_buffering_midplace_continue = true;
  int repair_buffering_midplace_max_passes = 20;
  int repair_buffering_midplace_bounded_steps = 0;
  std::string repair_buffering_midplace_artifact = "midplace_handoff.json";
  double repair_buffering_midplace_max_buffer_fraction = 0.001;
  bool repair_buffering_midplace_once = true;
  std::string repair_buffering_midplace_initial_policy = "first_stable_step";
  std::string repair_buffering_midplace_pending_policy = "defer";
  bool repair_buffering_midplace_timing_enable = false;
  bool repair_buffering_midplace_objectives_after_repair = false;
  bool midplace_objectives_pending = false;

  RepairBufferingOverrides overrides;
};

struct PlaceOptConfig {
  IoConfig io;
  DeviceConfig device;
  GeometryRuntimeConfig geometry;
  GlobalPlaceConfig gp;
  RoutabilityConfig routability;
  LShapeConfig l_shape;
  TimingConfig timing;
  CellModelConfig cell_model;
  SizingBufferingConfig discrete;
  RepairFlowConfig repair;
};

}  // namespace ecc_placeopt
