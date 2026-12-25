#pragma once

/// @file runtime_env.h
/// @brief Immutable strongly-typed runtime/diagnostic environment configuration.
///
/// All runtime tuning, diagnostic probes, and JSON trace paths controlled via
/// environment variables are parsed once into RuntimeEnvConfig at process or
/// provider initialization instead of calling std::getenv in hot loops.
/// Canonical names use the ECC_PLACEOPT_* prefix; legacy AIMP_*, AUTODMP_*, and
/// REBUFFER_* aliases are accepted as fallbacks during parsing.

#include <cstdint>
#include <string>
#include <unordered_set>

namespace ecc_placeopt {

struct RuntimeEnvConfig {
  // Sizing / CellModeling / TimingPropagation runtime knobs
  double size_init_norm_lower_clip = 1e-4;
  std::string cell_model_forward_profile;
  std::string cell_model_lut_boundary_mode = "extrapolate";
  bool use_lut_2d_op = false;
  bool use_lut_2d_coeff_cache = false;
  bool use_lut_2d_coeff_op = false;
  bool force_hard_pairwise_max = false;
  bool detach_timing_rc_cap_inputs = false;
  bool disable_reuse_zero_slew_aux = false;
  bool disable_timing_cuda_graph = false;
  bool validate_cuda_rc_impulse = false;

  // Buffer insertion / incremental patch runtime knobs
  bool candidate_native_transfer = true;
  bool candidate_active_nets = true;
  std::string candidate_profile_json;

  bool segment_native_transfer = false;
  bool segment_fixed_count_prune = true;
  bool segment_active_subgraph = true;
  bool segment_use_physical_driver_snapshot = false;
  std::string segment_profile_json;
  std::unordered_set<int64_t> segment_profile_net_ids;
  std::string segment_device_probe_json;
  std::unordered_set<int64_t> segment_device_probe_segment_ids;
  std::string s5b1_topology_debug_path;

  bool rebuffer_patch_event_schedule = false;
  bool rebuffer_patch_schedule_cache = false;

  // Trace & profiling artifact outputs
  std::string runtime_profile_json;
  std::string gp_state_trace_jsonl;
  int64_t gp_state_trace_steps = 6;
  std::string gp_objective_trace_json;
  int64_t gp_objective_trace_frames = 1;
  bool gp_objective_trace_inputs = false;
  std::string timing_grad_frame_json;
  bool timing_grad_components = false;
  bool sizing_progress = false;
  bool sizing_round_action_trace = false;
  bool buffering_round_action_trace = false;
  std::string diff_opt_terminal_trace_json;
  std::string s5b1_window_position_trace_json;
  std::string s5b1_segment_action_trace_json;
  std::string s5b1_segment_placement_trace_json;
  bool s5b1_segment_provider_probe = false;

  /// Parse environment variables once from process environment.
  static RuntimeEnvConfig from_env();
};

/// Access the process-wide cached RuntimeEnvConfig (initialized once on first
/// access or explicit refresh_runtime_env / set_runtime_env).
const RuntimeEnvConfig& runtime_env();
const RuntimeEnvConfig& refresh_runtime_env();
void set_runtime_env(RuntimeEnvConfig env);

}  // namespace ecc_placeopt
