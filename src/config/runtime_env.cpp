#include <ecc_placeopt/config/runtime_env.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>

namespace ecc_placeopt {

namespace {

std::string trim(const std::string& s) {
  auto b = std::find_if_not(s.begin(), s.end(), [](unsigned char c) { return std::isspace(c); });
  auto e = std::find_if_not(s.rbegin(), s.rend(), [](unsigned char c) { return std::isspace(c); }).base();
  return b < e ? std::string(b, e) : std::string();
}

std::string trim_lower(const std::string& s) {
  std::string out = trim(s);
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return out;
}

const char* raw_env(const char* primary, const char* legacy_alias = nullptr) {
  if (const char* val = std::getenv(primary); val != nullptr) return val;
  if (legacy_alias != nullptr) {
    if (const char* val = std::getenv(legacy_alias); val != nullptr) return val;
  }
  return nullptr;
}

std::string string_env(const char* primary, const char* legacy_alias = nullptr, const char* fallback = "") {
  const char* val = raw_env(primary, legacy_alias);
  return (val && *val) ? std::string(val) : std::string(fallback);
}

bool bool_env_truthy(const char* primary, const char* legacy_alias = nullptr) {
  const char* val = raw_env(primary, legacy_alias);
  if (!val) return false;
  const std::string v = trim_lower(val);
  return v == "1" || v == "true" || v == "yes" || v == "on";
}

bool bool_env_nonzero_or_nonempty(const char* primary, const char* legacy_alias = nullptr) {
  const char* val = raw_env(primary, legacy_alias);
  if (!val) return false;
  const std::string v = trim_lower(val);
  return !v.empty() && v != "0" && v != "false" && v != "off" && v != "no";
}

bool bool_env_not_explicit_zero(const char* primary, const char* legacy_alias = nullptr) {
  const char* val = raw_env(primary, legacy_alias);
  return !val || std::string(val) != "0";
}

bool bool_env_exact_one(const char* primary, const char* legacy_alias = nullptr) {
  const char* val = raw_env(primary, legacy_alias);
  return val != nullptr && std::string(val) == "1";
}

int64_t int_env(const char* primary, int64_t fallback) {
  const char* val = raw_env(primary);
  if (!val || !*val) return fallback;
  try {
    return std::stoll(val);
  } catch (const std::exception&) {
    return fallback;
  }
}

std::unordered_set<int64_t> csv_ids_env(const char* primary) {
  std::unordered_set<int64_t> result;
  const char* raw = raw_env(primary);
  if (!raw || !*raw) return result;
  std::stringstream stream(raw);
  std::string token;
  while (std::getline(stream, token, ',')) {
    try {
      std::size_t consumed = 0;
      const auto value = std::stoll(token, &consumed);
      if (consumed == token.size()) result.insert(value);
    } catch (const std::exception&) {
    }
  }
  return result;
}

double parse_size_init_clip() {
  constexpr double kFallback = 1e-4;
  const char* name = "ECC_PLACEOPT_SIZE_INIT_NORM_LOWER_CLIP";
  const char* raw = std::getenv(name);
  if (!raw) {
    name = "AIMP_SIZE_INIT_NORM_LOWER_CLIP";
    raw = std::getenv(name);
  }
  const std::string value = raw ? trim_lower(raw) : "";
  if (value.empty()) return kFallback;
  try {
    std::size_t used = 0;
    const double clip = std::stod(value, &used);
    if (used != value.size() || !(0.0 < clip && clip < 0.5)) {
      std::clog << "WARNING: ignore " << name << "=" << raw << "; fallback to default\n";
      return kFallback;
    }
    return clip;
  } catch (const std::exception&) {
    std::clog << "WARNING: ignore invalid " << name << "=" << raw << "; fallback to default\n";
    return kFallback;
  }
}

RuntimeEnvConfig& mutable_runtime_env() {
  static RuntimeEnvConfig instance = RuntimeEnvConfig::from_env();
  return instance;
}

}  // namespace

RuntimeEnvConfig RuntimeEnvConfig::from_env() {
  RuntimeEnvConfig cfg;
  cfg.size_init_norm_lower_clip = parse_size_init_clip();
  cfg.cell_model_forward_profile =
      string_env("ECC_PLACEOPT_CELL_MODEL_FORWARD_PROFILE", "AUTODMP_CELL_MODEL_FORWARD_PROFILE", "");
  cfg.cell_model_lut_boundary_mode =
      string_env("ECC_PLACEOPT_CELL_MODEL_LUT_BOUNDARY_MODE", "AIMP_CELL_MODEL_LUT_BOUNDARY_MODE", "extrapolate");
  cfg.use_lut_2d_op = bool_env_truthy("ECC_PLACEOPT_USE_LUT_2D_OP", "AIMP_USE_LUT_2D_OP");
  cfg.use_lut_2d_coeff_cache = bool_env_truthy("ECC_PLACEOPT_USE_LUT_2D_COEFF_CACHE", "AIMP_USE_LUT_2D_COEFF_CACHE");
  cfg.use_lut_2d_coeff_op = bool_env_truthy("ECC_PLACEOPT_USE_LUT_2D_COEFF_OP", "AIMP_USE_LUT_2D_COEFF_OP");
  cfg.force_hard_pairwise_max =
      bool_env_nonzero_or_nonempty("ECC_PLACEOPT_FORCE_HARD_PAIRWISE_MAX", "AIMP_FORCE_HARD_PAIRWISE_MAX");
  cfg.detach_timing_rc_cap_inputs =
      bool_env_truthy("ECC_PLACEOPT_DETACH_TIMING_RC_CAP_INPUTS", "AIMP_DETACH_TIMING_RC_CAP_INPUTS");
  cfg.disable_reuse_zero_slew_aux =
      bool_env_truthy("ECC_PLACEOPT_DISABLE_REUSE_ZERO_SLEW_AUX", "AIMP_DISABLE_REUSE_ZERO_SLEW_AUX");
  cfg.disable_timing_cuda_graph =
      bool_env_truthy("ECC_PLACEOPT_DISABLE_TIMING_CUDA_GRAPH");
  cfg.validate_cuda_rc_impulse =
      bool_env_truthy("ECC_PLACEOPT_VALIDATE_CUDA_RC_IMPULSE");

  cfg.candidate_native_transfer = bool_env_not_explicit_zero("ECC_PLACEOPT_CANDIDATE_NATIVE_TRANSFER");
  cfg.candidate_active_nets = bool_env_not_explicit_zero("ECC_PLACEOPT_CANDIDATE_ACTIVE_NETS");
  cfg.candidate_profile_json = string_env("ECC_PLACEOPT_CANDIDATE_PROFILE_JSON");

  cfg.segment_native_transfer = bool_env_exact_one("ECC_PLACEOPT_S5B1_SEGMENT_NATIVE_TRANSFER");
  cfg.segment_fixed_count_prune = bool_env_not_explicit_zero("ECC_PLACEOPT_S5B1_SEGMENT_FIXED_COUNT_PRUNE");
  cfg.segment_active_subgraph = bool_env_not_explicit_zero("ECC_PLACEOPT_S5B1_SEGMENT_ACTIVE_SUBGRAPH");
  cfg.segment_use_physical_driver_snapshot =
      raw_env("ECC_PLACEOPT_S5B1_SEGMENT_USE_PHYSICAL_DRIVER_SNAPSHOT") != nullptr;
  cfg.segment_profile_json = string_env("ECC_PLACEOPT_S5B1_SEGMENT_PROFILE_JSON");
  cfg.segment_profile_net_ids = csv_ids_env("ECC_PLACEOPT_S5B1_SEGMENT_PROFILE_NET_IDS");
  cfg.segment_device_probe_json = string_env("ECC_PLACEOPT_S5B1_SEGMENT_DEVICE_PROBE_JSON");
  cfg.segment_device_probe_segment_ids = csv_ids_env("ECC_PLACEOPT_S5B1_SEGMENT_DEVICE_PROBE_SEGMENT_IDS");
  cfg.s5b1_topology_debug_path = string_env("ECC_PLACEOPT_S5B1_TOPOLOGY_DEBUG_PATH");

  cfg.rebuffer_patch_event_schedule =
      bool_env_truthy("ECC_PLACEOPT_REBUFFER_PATCH_EVENT_SCHEDULE", "REBUFFER_PATCH_EVENT_SCHEDULE");
  cfg.rebuffer_patch_schedule_cache =
      bool_env_truthy("ECC_PLACEOPT_REBUFFER_PATCH_SCHEDULE_CACHE", "REBUFFER_PATCH_SCHEDULE_CACHE");

  cfg.runtime_profile_json = string_env("ECC_PLACEOPT_RUNTIME_PROFILE_JSON");
  cfg.gp_state_trace_jsonl = string_env("ECC_PLACEOPT_GP_STATE_TRACE_JSONL");
  cfg.gp_state_trace_steps = int_env("ECC_PLACEOPT_GP_STATE_TRACE_STEPS", 6);
  cfg.gp_objective_trace_json = string_env("ECC_PLACEOPT_GP_OBJECTIVE_TRACE_JSON");
  cfg.gp_objective_trace_frames = int_env("ECC_PLACEOPT_GP_OBJECTIVE_TRACE_FRAMES", 1);
  cfg.gp_objective_trace_inputs = raw_env("ECC_PLACEOPT_GP_OBJECTIVE_TRACE_INPUTS") != nullptr;
  cfg.timing_grad_frame_json = string_env("ECC_PLACEOPT_TIMING_GRAD_FRAME_JSON", "AIMP_TIMING_GRAD_FRAME_JSON");
  cfg.timing_grad_components =
      bool_env_nonzero_or_nonempty("ECC_PLACEOPT_TIMING_GRAD_COMPONENTS", "AIMP_TIMING_GRAD_COMPONENTS");
  cfg.sizing_progress = bool_env_exact_one("ECC_PLACEOPT_SIZING_PROGRESS");
  cfg.sizing_round_action_trace = bool_env_truthy("ECC_PLACEOPT_SIZING_ROUND_ACTION_TRACE");
  cfg.buffering_round_action_trace = bool_env_truthy("ECC_PLACEOPT_BUFFERING_ROUND_ACTION_TRACE");
  cfg.diff_opt_terminal_trace_json = string_env("ECC_PLACEOPT_DIFF_OPT_TERMINAL_TRACE_JSON");
  cfg.s5b1_window_position_trace_json = string_env("ECC_PLACEOPT_S5B1_WINDOW_POSITION_TRACE_JSON");
  cfg.s5b1_segment_action_trace_json = string_env("ECC_PLACEOPT_S5B1_SEGMENT_ACTION_TRACE_JSON");
  cfg.s5b1_segment_placement_trace_json = string_env("ECC_PLACEOPT_S5B1_SEGMENT_PLACEMENT_TRACE_JSON");
  cfg.s5b1_segment_provider_probe = bool_env_exact_one("ECC_PLACEOPT_S5B1_SEGMENT_PROVIDER_PROBE");
  return cfg;
}

const RuntimeEnvConfig& runtime_env() { return mutable_runtime_env(); }

const RuntimeEnvConfig& refresh_runtime_env() {
  mutable_runtime_env() = RuntimeEnvConfig::from_env();
  return mutable_runtime_env();
}

void set_runtime_env(RuntimeEnvConfig env) { mutable_runtime_env() = std::move(env); }

}  // namespace ecc_placeopt
