// Port of dreamplace/flows/flow_config.py (apply_flow_defaults and helpers) and
// of the modules it calls: timing_placement_config.py, gr_sizing_config.py,
// hold_config.py. Functions appear in the Python file order; messages match.

#include <ecc_placeopt/flows/flow_config.h>
#include <ecc_placeopt/flows/timing_opt_config.h>

#include "../config/json_compat.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace ecc_placeopt::flows {

namespace jc = config::json_compat;
using jc::equal;
using jc::repr;
using jc::to_float;
using jc::to_str;

namespace {

[[noreturn]] void fail(const std::string& message) { throw std::invalid_argument(message); }

bool param_enabled(const Params& params, const std::string& name) { return params.enabled(name); }

/// str(getattr(params, name, fallback) or fallback)
std::string str_or(const Params& params, const std::string& name, const std::string& fallback) {
  const Json value = params.get(name, fallback);
  return jc::truthy(value) ? to_str(value) : fallback;
}

std::string joint_quality_profile(const Params& params) { return str_or(params, "joint_quality_profile", ""); }

}  // namespace

const char* flowKindValue(FlowKind kind) {
  switch (kind) {
    case FlowKind::PLACEMENT: return "placement";
    case FlowKind::STA: return "sta";
    case FlowKind::SIZING: return "sizing";
    case FlowKind::BUFFERING: return "buffering";
    case FlowKind::JOINT: return "joint";
    case FlowKind::PHYSICAL_ECO: return "physical_eco";
  }
  return "";
}

FlowKind parseFlowKind(const std::string& value) {
  for (FlowKind kind : {FlowKind::PLACEMENT, FlowKind::STA, FlowKind::SIZING, FlowKind::BUFFERING, FlowKind::JOINT,
                        FlowKind::PHYSICAL_ECO}) {
    if (value == flowKindValue(kind)) {
      return kind;
    }
  }
  fail("'" + value + "' is not a valid FlowKind");
}

FlowKind infer_flow_kind(const Params& params) {
  Json explicit_flow = params.get("flow_kind");
  if (!jc::truthy(explicit_flow)) {
    explicit_flow = params.get("flow");
  }
  if (!jc::truthy(explicit_flow)) {
    explicit_flow = nullptr;
  }
  const std::string profile = joint_quality_profile(params);
  if (profile == DISCRETE_ALTERNATING_SIZING_BUFFERING_PROFILE
      && (explicit_flow.is_null() || explicit_flow == "placement" || explicit_flow == "joint")) {
    return FlowKind::JOINT;
  }
  if (!explicit_flow.is_null()) {
    return parseFlowKind(to_str(explicit_flow));
  }
  // A schema default describes the representation without selecting the flow.
  const bool mode_selected = param_enabled(params, "buffering_mode") && params.flag("buffering_mode_explicit", true);
  if (mode_selected || param_enabled(params, "buffering_continuous_relaxed_optimization")
      || param_enabled(params, "buffering_segment_count_tns_gradient")) {
    return FlowKind::BUFFERING;
  }
  const Json mode = params.get("placement_sizing_mode", "place_only");
  if (mode == "size_only") {
    return FlowKind::SIZING;
  }
  if (mode == "joint") {
    return FlowKind::JOINT;
  }
  return FlowKind::PLACEMENT;
}

void validate_native_sizing_execution(const Params& params) {
  if (str_or(params, "placement_sizing_mode", "place_only") != "size_only") return;

  const auto dynamics = jc::strip_lower(str_or(params, "continuous_size_dynamics_mode", "none"));
  if (dynamics != "none") {
    throw std::runtime_error("ecc-placeopt: continuous_size_dynamics_mode=" + dynamics
                             + " sizing is not migrated yet; use timing_action_gradient_mode=lut_action");
  }

  const auto execution = jc::strip_lower(str_or(params, "real_size_execution_mode", "continuous_only"));
  if (execution != "continuous_only") {
    throw std::runtime_error("ecc-placeopt: real_size_execution_mode=" + execution
                             + " sizing is not migrated yet");
  }
}

namespace {

void normalize_openroad_vt_suffixes(Params& params) {
  if (!params.has("openroad_vt_suffixes") || params.get("openroad_vt_suffixes").is_null()) {
    params.set("openroad_vt_suffixes", Json::array());
    return;
  }
  Json raw = params.get("openroad_vt_suffixes");
  std::vector<std::string> values;
  bool had_explicit_nonempty = false;
  if (raw.is_string()) {
    std::string text = raw.get<std::string>();
    had_explicit_nonempty = !text.empty();
    for (char& c : text) {
      if (c == ';') c = ',';
    }
    std::size_t start = 0;
    while (true) {
      auto comma = text.find(',', start);
      values.push_back(text.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
      if (comma == std::string::npos) break;
      start = comma + 1;
    }
  } else if (raw.is_array()) {
    had_explicit_nonempty = !raw.empty();
    for (const auto& item : raw) values.push_back(to_str(item));
  } else {
    fail("openroad_vt_suffixes must be a list or comma-separated string");
  }
  Json unique = Json::array();
  for (const auto& value : values) {
    std::string stripped = jc::strip(value);
    if (stripped.empty()) continue;
    bool seen = false;
    for (const auto& item : unique) seen |= item == stripped;
    if (!seen) unique.push_back(stripped);
  }
  if (had_explicit_nonempty && unique.empty()) {
    fail("openroad_vt_suffixes must contain at least one non-empty suffix");
  }
  params.set("openroad_vt_suffixes", unique);
}

void resolve_size_parameterization_defaults(Params& params) {
  const std::string parameterization = jc::strip_lower(str_or(params, "sizing_parameterization", "logits"));
  if (parameterization != "logits" && parameterization != "real_size") {
    fail("unsupported sizing_parameterization: '" + parameterization + "'; expected 'logits' or 'real_size'");
  }
  const std::string execution_mode = jc::strip_lower(str_or(params, "real_size_execution_mode", "continuous_only"));
  const std::string mode = jc::strip_lower(str_or(params, "continuous_size_dynamics_mode", "none"));
  if (execution_mode != "continuous_only" && execution_mode != "warmup_to_discrete") {
    fail("unsupported real_size_execution_mode: '" + execution_mode
         + "'; expected 'continuous_only' or 'warmup_to_discrete'");
  }
  auto learning_rate = to_float(params.get("real_size_learning_rate", 0.1));
  if (!learning_rate || !std::isfinite(*learning_rate) || *learning_rate <= 0.0) {
    fail("real_size_learning_rate must be a positive finite float");
  }
  Json raw_warmup = params.get("real_size_warmup_steps", 0);
  if (!jc::truthy(raw_warmup)) raw_warmup = 0;
  auto warmup = to_float(raw_warmup);
  if (!warmup || !std::isfinite(*warmup) || std::floor(*warmup) != *warmup || *warmup < 0.0) {
    fail("real_size_warmup_steps must be a nonnegative integer");
  }
  const int64_t warmup_steps = static_cast<int64_t>(*warmup);
  if (parameterization == "real_size" && execution_mode == "warmup_to_discrete" && warmup_steps <= 0) {
    fail("real_size_warmup_steps must be positive for real_size_execution_mode='warmup_to_discrete'");
  }
  if (parameterization == "real_size") {
    if ((params.isExplicit("continuous_size_dynamics_mode") || params.flag("continuous_size_dynamics_mode_json_declared"))
        && !(mode.empty() || mode == "none")) {
      fail("real_size parameterization requires continuous_size_dynamics_mode='none' before the explicit warm-up transition");
    }
    params.set("continuous_size_dynamics_mode", "none");
  }
  params.set("sizing_parameterization", parameterization);
  params.set("real_size_execution_mode", execution_mode);
  params.set("real_size_learning_rate", *learning_rate);
  params.set("real_size_warmup_steps", warmup_steps);
}

void set_flow_default(Params& params, const std::string& name, const Json& value, bool force) {
  if (params.isExplicit(name)) {
    return;
  }
  if ((name == "buffering_mode" || name == "buffering_segment_strategy" || name == "buffering_candidate_strategy")
      && params.has(name)) {
    return;
  }
  if (force || !params.has(name)) {
    params.set(name, value);
  }
}

std::string lower(std::string text) {
  for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return text;
}

bool pin2pin_timing_placement_enabled(const Params& params) {
  // bool(enable_net_weighting and str(net_weighting_scheme or "").lower() == "pin2pin")
  return param_enabled(params, "enable_net_weighting") && lower(str_or(params, "net_weighting_scheme", "")) == "pin2pin";
}

bool apply_pin2pin_timing_placement_defaults(Params& params, bool force) {
  if (!pin2pin_timing_placement_enabled(params)) {
    return false;
  }
  if (params.isExplicit("differentiable_timing_obj") && param_enabled(params, "differentiable_timing_obj")) {
    fail("pin2pin timing placement is incompatible with differentiable_timing_obj=1; "
         "disable the differentiable timing objective");
  }
  if (params.isExplicit("diff_timing_driven_placement") && param_enabled(params, "diff_timing_driven_placement")) {
    fail("pin2pin timing placement uses legacy net weighting; set diff_timing_driven_placement=0");
  }
  for (const auto& [name, value] : PIN2PIN_TIMING_PLACEMENT_DEFAULTS()) {
    set_flow_default(params, name, value, force);
  }
  return true;
}

void resolve_timing_propagation_device_default(Params& params) {
  if (!param_enabled(params, "with_sta")) return;
  if (params.isExplicit("timing_propagation_device")) return;
  params.set("timing_propagation_device", "inherit");
}

void set_sizing_stage_iteration_default(Params& params, bool force) {
  Json stages = params.get("global_place_stages");
  if (!jc::truthy(stages)) {
    params.set("global_place_stages", Json::array({{{"iteration", 100}, {"optimizer", "adam"}}}));
    return;
  }
  if (!stages[0].is_object()) return;
  Json& first = stages[0];
  if (!params.isExplicit("global_place_stages") && (force || !first.contains("iteration"))) {
    first["iteration"] = 100;
  }
  if (force || !first.contains("optimizer")) {
    first["optimizer"] = "adam";
  }
  params.set("global_place_stages", stages);
}

void set_joint_stage_optimizer_default(Params& params) {
  if (joint_quality_profile(params) == DISCRETE_ALTERNATING_SIZING_BUFFERING_PROFILE) return;
  Json stages = params.get("global_place_stages");
  if (!jc::truthy(stages)) stages = Json::array();
  const bool sizing_enabled = jc::truthy(params.get("joint_segment_sizing_enabled", true));
  const bool no_sizing_segment_joint = !sizing_enabled && joint_quality_profile(params) == "segment_count_direct_joint_v1"
                                       && params.get("placement_sizing_mode", "") == "place_only";
  if (no_sizing_segment_joint) return;
  bool replaced = false;
  for (auto& stage : stages) {
    if (!stage.is_object()) continue;
    if (lower(to_str(stage.contains("optimizer") ? stage["optimizer"] : Json(""))) != "nesterov") continue;
    stage["optimizer"] = "adam";
    replaced = true;
  }
  if (jc::truthy(params.get("global_place_stages"))) {
    params.set("global_place_stages", stages);
  }
  if (replaced) {
    std::clog << "WARNING: joint flow uses " << (sizing_enabled ? "buffering/sizing" : "buffering without sizing")
              << " parameters; switched the global placement stage optimizer from nesterov to adam\n";
  }
}

void set_sta_stage_iteration_default(Params& params, bool force) {
  if (params.isExplicit("global_place_stages")) return;
  Json stages = params.get("global_place_stages");
  if (!jc::truthy(stages)) {
    params.set("global_place_stages", Json::array({{{"iteration", 0}}}));
    return;
  }
  if (!stages[0].is_object()) return;
  if (force || !stages[0].contains("iteration")) {
    stages[0]["iteration"] = 0;
  }
  params.set("global_place_stages", stages);
}

std::string buffering_mode(const Params& params) { return to_str(params.get("buffering_mode", "segment")); }

const DefaultTable& mode_buffering_defaults(const Params& params) {
  return buffering_mode(params) == "candidate" ? CANDIDATE_BUFFERING_DEFAULTS() : SEGMENT_BUFFERING_DEFAULTS();
}

std::string buffering_segment_strategy(const Params& params) {
  return jc::strip(str_or(params, "buffering_segment_strategy", "continuous"));
}

std::string buffering_candidate_strategy(const Params& params) {
  return jc::strip(str_or(params, "buffering_candidate_strategy", "continuous"));
}

void set_discrete_route_default(Params& params, const std::string& name, const Json& value) {
  if (params.isExplicit(name)) {
    const Json current = params.get(name);
    if (!equal(current, value)) {
      fail("discrete_net_gradient requires " + name + "=" + repr(value) + "; received explicit " + repr(current));
    }
  }
  params.set(name, value);
}

void set_canonical_profile_value(Params& params, const std::string& name, const Json& value) {
  if (params.isExplicit(name)) {
    const Json current = params.get(name);
    if (!equal(current, value)) {
      fail("canonical joint profile requires " + name + "=" + repr(value) + "; received explicit " + repr(current));
    }
  }
  params.set(name, value);
}

int64_t int_or(const Params& params, const std::string& name, int64_t fallback) {
  const Json value = params.get(name, fallback);
  if (!jc::truthy(value)) return fallback;
  auto parsed = to_float(value);
  if (!parsed) fail("invalid literal for int(): " + repr(value));
  return static_cast<int64_t>(*parsed);
}

double float_of(const Params& params, const std::string& name, const Json& fallback) {
  auto parsed = to_float(params.get(name, fallback));
  if (!parsed) fail("could not convert to float: " + name);
  return *parsed;
}

void resolve_segment_direct_joint_schedule(Params& params) {
  if (joint_quality_profile(params) != "segment_count_direct_joint_v1") return;
  const int64_t window_steps = int_or(params, "joint_segment_virtual_window_steps", 0);
  const int64_t warmup_steps = int_or(params, "joint_segment_virtual_warmup_steps", 0);
  const int64_t outer_iterations = int_or(params, "joint_buffer_outer_iterations", 1);
  std::string schedule_mode;
  if (window_steps > 0) {
    schedule_mode = SEGMENT_JOINT_FIXED_WINDOW_SCHEDULE;
  } else {
    if (warmup_steps != 0) {
      fail("segment_count_direct_joint_v1 requires zero virtual warmup when fixed-window scheduling is disabled");
    }
    if (outer_iterations != 1) {
      fail("overflow_milestones requires joint_buffer_outer_iterations=1");
    }
    schedule_mode = SEGMENT_JOINT_OVERFLOW_MILESTONE_SCHEDULE;
    Json milestones = Json::array();
    for (const auto& value : params.get("joint_segment_milestones", Json::array())) {
      auto parsed = to_float(value);
      if (!parsed) fail("could not convert joint segment milestone to float");
      milestones.push_back(*parsed);
    }
    bool finite = !milestones.empty();
    for (const auto& value : milestones) finite &= std::isfinite(value.get<double>());
    if (!finite) fail("joint segment milestones must be finite and nonempty");
    for (std::size_t i = 0; i + 1 < milestones.size(); ++i) {
      if (milestones[i].get<double>() <= milestones[i + 1].get<double>()) {
        fail("joint segment milestones must be strictly descending");
      }
    }
    if (milestones[0].get<double>() > float_of(params, "timing_topology_enable_overflow_threshold", 0.35)) {
      fail("the first joint segment milestone must not exceed TDP activation");
    }
    if (jc::truthy(params.get("joint_segment_sizing_enabled", true))) {
      if (static_cast<int64_t>(float_of(params, "joint_segment_sizing_rounds", 0)) <= 0) {
        fail("joint segment sizing rounds must be positive");
      }
      double up = float_of(params, "joint_segment_sizing_up_percent", std::numeric_limits<double>::quiet_NaN());
      if (!std::isfinite(up) || !(0.0 < up && up <= 100.0)) {
        fail("joint segment sizing percentage must be in (0, 100]");
      }
    }
    if (static_cast<int64_t>(float_of(params, "joint_segment_buffering_rounds", 0)) != 1) {
      fail("overflow milestones require one Route-B round");
    }
    double fraction =
        float_of(params, "joint_segment_buffering_selection_fraction", std::numeric_limits<double>::quiet_NaN());
    if (!std::isfinite(fraction) || !(0.0 < fraction && fraction <= 1.0)) {
      fail("joint segment buffering selection fraction must be in (0, 1]");
    }
    params.set("joint_segment_milestones", milestones);
  }
  params.set("joint_segment_action_schedule_mode", schedule_mode);
}

void apply_discrete_net_gradient_defaults(Params& params, FlowKind flow_kind) {
  const std::string mode = buffering_mode(params);
  const std::string segment_strategy = buffering_segment_strategy(params);
  const std::string candidate_strategy = buffering_candidate_strategy(params);
  if (segment_strategy != "continuous" && segment_strategy != "discrete_net_gradient") {
    fail("unsupported buffering segment strategy: " + segment_strategy);
  }
  if (candidate_strategy != "continuous" && candidate_strategy != "discrete_net_gradient") {
    fail("unsupported buffering candidate strategy: " + candidate_strategy);
  }
  std::string strategy;
  if (mode == "segment") {
    if (candidate_strategy != "continuous") {
      fail("buffering_candidate_strategy=discrete_net_gradient requires buffering_mode=candidate");
    }
    strategy = segment_strategy;
  } else if (mode == "candidate") {
    if (segment_strategy != "continuous") {
      fail("discrete_net_gradient requires buffering_mode=segment");
    }
    strategy = candidate_strategy;
  } else {
    fail("unsupported buffering mode: " + mode);
  }
  if (strategy == "continuous") return;
  const std::string profile = joint_quality_profile(params);
  const bool canonical_joint = flow_kind == FlowKind::JOINT && profile == "segment_count_direct_joint_v1";
  const bool discrete_alternating_joint =
      flow_kind == FlowKind::JOINT && profile == DISCRETE_ALTERNATING_SIZING_BUFFERING_PROFILE;
  const bool inflation_placement = flow_kind == FlowKind::PLACEMENT && param_enabled(params, "timing_opt_enabled");
  const bool diff_opt_placement = flow_kind == FlowKind::PLACEMENT && param_enabled(params, "diff_opt_enabled");
  if (flow_kind != FlowKind::BUFFERING && !canonical_joint && !discrete_alternating_joint && !inflation_placement
      && !diff_opt_placement) {
    fail("discrete_net_gradient requires standalone flow_kind=buffering");
  }
  const std::string drive_type_mode = jc::strip(str_or(params, "buffering_candidate_drive_type_mode", "single_fixed"));
  const std::string drive_strength_table = jc::strip(str_or(params, "buffering_candidate_drive_strength_table", ""));
  if (drive_type_mode != "single_fixed" && drive_type_mode != "four_strength_table" && drive_type_mode != "fast_buffers") {
    fail("unsupported buffering candidate drive type mode: " + drive_type_mode);
  }
  // Empty buffering_fixed_buffer_master with null buffering_fixed_bsu_index
  // auto-discovers a median non-delay buffer from the loaded Liberty library.
  if (drive_type_mode == "single_fixed" && params.get("buffering_fixed_bsu_index").is_null()) {
    const std::string raw_master = str_or(params, "buffering_fixed_buffer_master", "");
    if (!raw_master.empty() && jc::strip(raw_master).empty()) {
      fail("buffering_fixed_buffer_master must not be whitespace-only");
    }
  }
  if (drive_type_mode == "four_strength_table") {
    if (mode != "candidate") fail("four_strength_table requires buffering_mode=candidate");
    if (drive_strength_table.empty()) fail("four_strength_table requires buffering_candidate_drive_strength_table");
    if (!params.get("buffering_fixed_bsu_index").is_null()) fail("four_strength_table cannot use buffering_fixed_bsu_index");
  }
  if (drive_type_mode == "fast_buffers") {
    if (mode != "candidate") fail("fast_buffers requires buffering_mode=candidate");
    if (!params.get("buffering_fixed_bsu_index").is_null()) fail("fast_buffers cannot use buffering_fixed_bsu_index");
  }
  if (param_enabled(params, "buffering_segment_capacity_enabled")) {
    fail("discrete_net_gradient does not allow segment capacity control");
  }
  if (!params.get("buffering_max_selected_actions").is_null()) {
    fail("discrete_net_gradient does not allow max selected actions");
  }
  if (param_enabled(params, "buffering_segment_projection_require_setup_criticality")) {
    fail("discrete_net_gradient does not allow criticality filtering");
  }
  if (mode == "candidate") {
    if (params.isExplicit("buffering_continuous_lr")) {
      fail("candidate discrete_net_gradient does not use buffering_continuous_lr");
    }
    return;
  }
  set_discrete_route_default(params, "buffering_segment_count_z_init", 0.0);
  set_discrete_route_default(params, "buffering_segment_integer_projection_interval", 0);
  set_discrete_route_default(params, "buffering_segment_integer_projection_start_step", 0);
  set_discrete_route_default(params, "buffering_segment_integer_projection_project_bsu", 0);
  set_discrete_route_default(params, "buffering_segment_projection_min_z_to_insert", 0.5);
}

}  // namespace

FlowKind apply_flow_defaults(Params& params) {
  normalize_timing_opt_params(params);
  Json explicit_flow = params.get("flow_kind");
  if (!jc::truthy(explicit_flow)) explicit_flow = params.get("flow");
  const bool force_defaults = !explicit_flow.is_null();  // `explicit_flow is not None`
  const FlowKind flow_kind = infer_flow_kind(params);
  if (flow_kind == FlowKind::PHYSICAL_ECO) {
    fail("flow_kind 'physical_eco' is not supported by the canonical flow; use an explicit supported flow kind");
  }
  if (flow_kind != FlowKind::PLACEMENT) {
    if (param_enabled(params, "timing_opt_enabled")
        && !(params.isExplicit("timing_opt_enabled") || params.isExplicit("inflation_s5b1_enabled"))) {
      // The ECC template is placement-first and enables timing windows by
      // default. A caller selecting sizing/STA/buffering must not inherit
      // that placement-only lane unless explicitly requested.
      params.set("timing_opt_enabled", 0);
    }
    for (const char* name : {"routability_opt_flag", "l_shape_routability_flag", "adjust_gpugr_area_flag",
                             "gpugr_final_eval_flag", "enable_net_weighting", "pin2pin_net_weighting",
                             "joint_segment_virtual_density_enabled"}) {
      if (!params.isExplicit(name)) params.set(name, 0);
    }
  }
  if (flow_kind == FlowKind::PLACEMENT) {
    configure_timing_placement_carrier(params);
    params.set("flow_kind", "placement");
    const bool timing_driven_placement = param_enabled(params, "diff_timing_driven_placement");
    for (const auto& [name, value] : PLACEMENT_DEFAULTS()) {
      if (name == "diff_timing_driven_placement" && timing_driven_placement) continue;
      set_flow_default(params, name, value, force_defaults);
    }
    if (timing_driven_placement) {
      for (const auto& [name, value] : TIMING_DRIVEN_PLACEMENT_DEFAULTS()) set_flow_default(params, name, value, force_defaults);
    }
    apply_pin2pin_timing_placement_defaults(params, force_defaults);
  }
  if (flow_kind == FlowKind::STA) {
    params.set("flow_kind", "sta");
    for (const auto& [name, value] : STA_DEFAULTS()) set_flow_default(params, name, value, force_defaults);
    set_sta_stage_iteration_default(params, force_defaults);
  }
  if (flow_kind == FlowKind::SIZING) {
    params.set("flow_kind", "sizing");
    for (const auto& [name, value] : SIZING_DEFAULTS()) set_flow_default(params, name, value, force_defaults);
    set_sizing_stage_iteration_default(params, force_defaults);
  }
  if (flow_kind == FlowKind::JOINT) {
    params.set("flow_kind", "joint");
    for (const auto& [name, value] : BUFFERING_DEFAULTS()) set_flow_default(params, name, value, force_defaults);
    for (const auto& [name, value] : SEGMENT_BUFFERING_DEFAULTS()) set_flow_default(params, name, value, force_defaults);
    for (const auto& [name, value] : JOINT_DEFAULTS()) set_flow_default(params, name, value, force_defaults);
    const std::string profile = joint_quality_profile(params);
    if (profile == "proximal_alternating_v1") {
      for (const auto& [name, value] : PROXIMAL_ALTERNATING_JOINT_DEFAULTS()) set_flow_default(params, name, value, true);
    }
    if (joint_quality_profile(params) == "staged_smoke_v1") {
      for (const auto& [name, value] : STAGED_SMOKE_JOINT_DEFAULTS()) set_flow_default(params, name, value, true);
    }
    if (joint_quality_profile(params) == DISCRETE_ALTERNATING_SIZING_BUFFERING_PROFILE) {
      // This named profile is a complete flow contract.
      for (const auto& [name, value] : DISCRETE_ALTERNATING_SIZING_BUFFERING_DEFAULTS()) params.set(name, value);
    }
    if (joint_quality_profile(params) == "segment_count_direct_joint_v1") {
      static const std::set<std::string> kUserTunable = {
          "timing_topology_enable_overflow_threshold", "net_weighting_update_interval", "joint_segment_milestones",
          "joint_segment_sizing_rounds", "joint_segment_sizing_up_percent", "joint_segment_buffering_rounds",
          "joint_segment_buffering_selection_fraction", "joint_segment_pin2pin_rebootstrap_enabled",
          "buffering_commit_enabled", "joint_segment_sizing_enabled", "joint_segment_virtual_density_enabled",
          "joint_segment_route_b_enabled", "joint_segment_virtual_window_steps", "joint_segment_virtual_warmup_steps",
          "buffering_fixed_bsu_index", "buffering_fixed_buffer_master"};
      for (const auto& [name, value] : SEGMENT_COUNT_DIRECT_JOINT_DEFAULTS()) {
        if (kUserTunable.count(name) && params.isExplicit(name)) continue;
        set_canonical_profile_value(params, name, value);
      }
      resolve_segment_direct_joint_schedule(params);
      if (!jc::truthy(params.get("joint_segment_sizing_enabled", true))) {
        if (params.isExplicit("placement_sizing_mode") && params.get("placement_sizing_mode") != "place_only") {
          fail("joint no-sizing requires placement_sizing_mode='place_only'");
        }
        params.set("placement_sizing_mode", "place_only");
      }
    }
    set_joint_stage_optimizer_default(params);
    if (params.isExplicit("diff_timing_driven_placement") && !param_enabled(params, "diff_timing_driven_placement")) {
      params.set("differentiable_timing_obj", 0);
    }
  }
  if (flow_kind == FlowKind::BUFFERING) {
    params.set("flow_kind", "buffering");
    for (const auto& [name, value] : BUFFERING_DEFAULTS()) set_flow_default(params, name, value, force_defaults);
    for (const auto& [name, value] : mode_buffering_defaults(params)) set_flow_default(params, name, value, force_defaults);
  }
  if (param_enabled(params, "coarse_gp_only_flag")) {
    if (flow_kind != FlowKind::PLACEMENT) fail("coarse_gp_only_flag requires the placement flow");
    std::optional<double> explicit_stop;
    if (params.isExplicit("stop_overflow") && !params.isExplicit("coarse_gp_stop_overflow")) {
      explicit_stop = to_float(params.get("stop_overflow"));
      if (!explicit_stop) fail("coarse_gp_stop_overflow must be a float in (0, 1)");
    }
    apply_coarse_gp_overrides(params, explicit_stop);
  }
  if (param_enabled(params, "timing_opt_enabled")) {
    if (flow_kind != FlowKind::PLACEMENT) fail("timing optimization requires the placement flow");
    if (param_enabled(params, "l_shape_use_ggr_topology")) {
      fail("timing optimization retains buffered nets through the FLUTE topology provider");
    }
    for (auto [name, upper_bound] : {std::pair{"timing_opt_max_windows", 5}, std::pair{"timing_opt_sizing_rounds", 10}}) {
      const Json value = params.get(name, 5);
      auto numeric = to_float(value);
      // isinstance(value, bool) or int(value) != value or not 1 <= value <= upper_bound
      if (value.is_boolean() || !value.is_number() || std::floor(*numeric) != *numeric
          || !(1 <= *numeric && *numeric <= upper_bound)) {
        fail(std::string(name) + " must be an integer in [1, " + std::to_string(upper_bound) + "]");
      }
      params.set(name, static_cast<int64_t>(*numeric));
    }
    // dict(INFLATION_S5B1_DEFAULTS): the last occurrence of a name wins.
    Json window_defaults = Json::object();
    for (const auto& [name, value] : INFLATION_S5B1_DEFAULTS()) window_defaults[name] = value;
    if (param_enabled(params, "repair_buffering_enable")
        || param_enabled(params, "openroad_handoff_enable")
        || str_or(params, "place_io_engine", "ecc") != "ecc"
        || !jc::truthy(params.get("global_place_flag", true))
        || param_enabled(params, "macro_place_flag")) {
      window_defaults["repair_buffering_midplace_enable"] = false;
    }
    if (pin2pin_timing_placement_enabled(params)) {
      static const std::set<std::string> kPin2pin = {"diff_timing_driven_placement", "differentiable_timing_obj",
                                                     "enable_net_weighting", "pin2pin_net_weighting",
                                                     "timing_placement_carrier", "net_weighting_scheme"};
      for (const auto& [name, value] : PIN2PIN_TIMING_PLACEMENT_DEFAULTS()) {
        if (kPin2pin.count(name)) window_defaults[name] = value;
      }
    } else if (str_or(params, "timing_placement_carrier", "star_pin_pair") == "direct_loss") {
      window_defaults["timing_placement_carrier"] = "direct_loss";
    }
    static const std::set<std::string> kCandidateKept = {
        "buffering_mode", "buffering_segment_strategy", "buffering_segment_count_z_init",
        "buffering_segment_count_timing_backend", "buffering_segment_transfer_backend", "buffering_segment_live_geometry",
        "buffering_segment_integer_projection_interval", "buffering_segment_integer_projection_start_step",
        "buffering_segment_integer_projection_project_bsu", "buffering_discrete_count_proximal_lambda",
        "buffering_segment_projection_min_z_to_insert", "buffering_segment_projection_require_setup_criticality",
        "buffering_fixed_bsu_index", "buffering_fixed_buffer_master"};
    static const std::set<std::string> kDiscreteRoute = {
        "placement_sizing_mode", "sizing_parameterization", "continuous_size_dynamics_mode", "buffering_mode",
        "buffering_segment_strategy", "buffering_segment_count_z_init", "buffering_segment_count_timing_backend",
        "buffering_segment_transfer_backend", "buffering_segment_live_geometry",
        "buffering_segment_integer_projection_interval", "buffering_segment_integer_projection_start_step",
        "buffering_segment_integer_projection_project_bsu", "buffering_discrete_count_proximal_lambda",
        "relaxed_buffer_timing_integration_mode", "joint_segment_virtual_density_enabled", "with_sta",
        "diff_timing_driven_placement", "l_shape_use_ggr_topology", "l_shape_capacity_al_enable",
        "differentiable_timing_obj", "timing_placement_carrier", "critical_endpoint_pruning_mode",
        "enable_net_weighting", "pin2pin_net_weighting", "enhanced_inflation_replay_best_round_flag"};
    for (auto it = window_defaults.begin(); it != window_defaults.end(); ++it) {
      const std::string& name = it.key();
      const bool candidate_buffering_mode =
          str_or(params, "buffering_mode", "segment") == "candidate"
          && str_or(params, "buffering_candidate_strategy", "continuous") == "discrete_net_gradient";
      static const std::set<std::string> kCanonicalWindowKeys = {
          "timing_opt_buffering_rounds", "buffering_candidate_policy", "buffering_candidate_drive_type_mode",
          "buffering_candidate_strategy"};
      if (candidate_buffering_mode && kCandidateKept.count(name)) continue;
      if (kDiscreteRoute.count(name)) {
        set_discrete_route_default(params, name, it.value());
      } else if (kCanonicalWindowKeys.count(name)) {
        set_canonical_profile_value(params, name, it.value());
      } else {
        set_flow_default(params, name, it.value(), true);
      }
    }
  }
  // Setup-only native TDP defaults to Star; preserve explicit carriers and the hold path.
  if (flow_kind == FlowKind::PLACEMENT && param_enabled(params, "timing_hold_enabled")
      && !params.isExplicit("timing_placement_carrier")
      && str_or(params, "timing_placement_carrier", "star_pin_pair") == "star_pin_pair") {
    params.set("timing_placement_carrier", "direct_loss");
  }
  if (flow_kind == FlowKind::PLACEMENT && jc::truthy(params.get("global_place_flag", true))
      && param_enabled(params, "diff_timing_driven_placement") && !param_enabled(params, "timing_hold_enabled")
      && !params.isExplicit("timing_placement_carrier")
      && params.get("timing_placement_carrier", "star_pin_pair") == "direct_loss") {
    params.set("timing_placement_carrier", "star_pin_pair");
    configure_timing_placement_carrier(params);
  }
  resolve_timing_propagation_device_default(params);
  normalize_openroad_vt_suffixes(params);
  resolve_size_parameterization_defaults(params);
  apply_discrete_net_gradient_defaults(params, flow_kind);
  configure_gr_sizing(params);
  validate_hold_configuration(params, flow_kind);
  params.setFlag("flow_defaults_resolved");
  return flow_kind;
}

Params& apply_coarse_gp_overrides(Params& params, std::optional<double> stop_overflow) {
  std::optional<double> parsed_stop = stop_overflow;
  if (!parsed_stop) {
    const Json raw = params.get("coarse_gp_stop_overflow", 0.10);
    if (raw.is_boolean()) fail("coarse_gp_stop_overflow must be a float in (0, 1)");
    parsed_stop = to_float(raw);
  }
  if (!parsed_stop || !std::isfinite(*parsed_stop) || !(*parsed_stop > 0.0 && *parsed_stop < 1.0)) {
    fail("coarse_gp_stop_overflow must be a float in (0, 1)");
  }
  params.set("coarse_gp_only_flag", 1);
  params.set("coarse_gp_stop_overflow", *parsed_stop);
  for (const auto& [name, value] : COARSE_GP_DEFAULTS()) {
    params.set(name, value);
  }
  params.set("stop_overflow", *parsed_stop);
  return params;
}

Json resolve_flow_config(const Json& config, const std::set<std::string>& explicit_keys) {
  if (!config.is_object()) fail("DreamPlace flow config must be a dictionary");
  Params params;
  params.assign(config);
  for (const auto& name : explicit_keys) params.markExplicit(name);
  apply_flow_defaults(params);
  Json out = Json::object();
  for (auto it = params.values().begin(); it != params.values().end(); ++it) {
    if (it.key().rfind('_', 0) == 0 || is_legacy_timing_opt_name(it.key())) continue;
    out[it.key()] = it.value();
  }
  return out;
}

void configure_timing_placement_carrier(Params& params) {
  const Json carrier = params.get("timing_placement_carrier", "star_pin_pair");
  const bool selected = params.isExplicit("timing_placement_carrier");
  const bool legacy_pin2pin = param_enabled(params, "pin2pin_net_weighting")
      || jc::strip_lower(str_or(params, "net_weighting_scheme", "")) == "pin2pin";
  const bool timing_active = !legacy_pin2pin
      && param_enabled(params, "with_sta")
      && (param_enabled(params, "differentiable_timing_obj")
          || param_enabled(params, "diff_timing_driven_placement")
          || param_enabled(params, "timing_opt_enabled"));
  if (!(selected || carrier == "pin2pin" || (carrier == "star_pin_pair" && timing_active))) return;
  if (!jc::truthy(params.get("global_place_flag", true))) return;
  if (carrier != "direct_loss" && carrier != "pin2pin" && carrier != "gradient_net_weight" && carrier != "star_pin_pair") {
    fail("timing_placement_carrier must be direct_loss, pin2pin, gradient_net_weight, or star_pin_pair");
  }
  if (carrier == "gradient_net_weight") return;
  if (selected || carrier == "pin2pin") {
    const bool pin2pin = carrier == "pin2pin";
    const Json controls = {
        {"with_sta", 1},
        {"timing_eval_flag", 1},
        {"diff_timing_driven_placement", static_cast<int>(!pin2pin)},
        {"differentiable_timing_obj", static_cast<int>(!pin2pin)},
        {"enable_net_weighting", static_cast<int>(pin2pin)},
        {"pin2pin_net_weighting", static_cast<int>(pin2pin)},
        {"net_weighting_scheme", pin2pin ? "pin2pin" : "lilith"},
    };
    for (auto it = controls.begin(); it != controls.end(); ++it) {
      params.set(it.key(), it.value());
      params.markExplicit(it.key());
    }
  }
}

void configure_gr_sizing(Params& params) {
  const std::string mode = to_str(params.get("timing_rc_mode", "placement"));
  if (mode != "placement" && mode != "gr" && mode != "spef") fail("timing_rc_mode must be placement, gr, or spef");
  params.set("timing_rc_mode", mode);
  const Json terminal = params.get("diff_sizing_terminal_gr_sta_enabled", 0);
  if (!((terminal.is_number() || terminal.is_boolean()) && (equal(terminal, 0) || equal(terminal, 1)))) {
    fail("diff_sizing_terminal_gr_sta_enabled must be 0 or 1");
  }
  params.set("diff_sizing_terminal_gr_sta_enabled", static_cast<int>(jc::truthy(terminal)));
  {
    const Json raw_scale = params.get("spef_coupling_cap_scale", 1.0);
    if (raw_scale.is_boolean()) fail("spef_coupling_cap_scale must be a finite nonnegative float");
    const auto parsed = raw_scale.is_null() ? std::optional<double>(1.0) : to_float(raw_scale);
    if (!parsed || !std::isfinite(*parsed) || *parsed < 0.0) {
      fail("spef_coupling_cap_scale must be a finite nonnegative float");
    }
    params.set("spef_coupling_cap_scale", *parsed);
  }
  {
    const Json reconcile = params.get("spef_reconcile_lumped_cap", 0);
    if (!((reconcile.is_number() || reconcile.is_boolean()) && (equal(reconcile, 0) || equal(reconcile, 1)))) {
      fail("spef_reconcile_lumped_cap must be 0 or 1");
    }
    params.set("spef_reconcile_lumped_cap", static_cast<int>(jc::truthy(reconcile)));
  }
  params.set("spef_input", jc::strip(str_or(params, "spef_input", "")));
  if (mode == "placement") return;
  if (params.get("place_io_engine", "ieda") != "ecc" || jc::truthy(params.get("gpu"))) {
    fail((mode == "gr" ? "GR" : "SPEF") + std::string(" timing requires the native ECC backend and gpu=0"));
  }
  if (mode == "gr") {
    // xplace_backend.normalize_gpugr_backend
    std::string backend = jc::strip_lower(str_or(params, "gpugr_backend", "auto"));
    if (backend != "cuda" && backend != "cpu_pr" && backend != "cpu_pr_mt" && backend != "cpu_pr_maze" && backend != "auto") {
      fail("Unsupported gpugr backend '" + to_str(params.get("gpugr_backend", "auto"))
           + "'. Supported backends: cuda, cpu_pr, cpu_pr_mt, cpu_pr_maze, auto");
    }
    if (backend == "cuda") fail("GR timing requires a CPU routing backend: cpu_pr, cpu_pr_mt, or cpu_pr_maze");
    params.set("gpugr_backend", backend == "auto" ? "cpu_pr_mt" : backend);
    auto rrr = to_float(params.get("gr_sizing_rrr_iters", 0));
    const int64_t rrr_iters = rrr ? static_cast<int64_t>(*rrr) : 0;
    if (rrr_iters < 0) fail("gr_sizing_rrr_iters must be non-negative");
    if (rrr_iters > 0 && params.get("gpugr_backend") != "cpu_pr_maze") {
      fail("positive gr_sizing_rrr_iters requires gpugr_backend=cpu_pr_maze");
    }
  } else if (jc::truthy(params.get("diff_sizing_terminal_gr_sta_enabled", 0))) {
    fail("diff_sizing_terminal_gr_sta_enabled requires timing_rc_mode=gr");
  }
  const Json flow = params.get("flow_kind");
  if (flow != "sizing" && flow != "sta") fail("GR timing supports standalone sizing or read-only STA only");
  if (params.get("placement_sizing_mode", "place_only") == "joint") fail("GR timing does not support joint placement/sizing");
  std::string active;
  for (const char* name : {"timing_opt_enabled", "routability_opt_flag", "l_shape_routability_flag", "adjust_gpugr_area_flag",
                           "gpugr_final_eval_flag", "enable_relaxed_buffer_timing",
                           "buffering_continuous_relaxed_optimization", "buffering_segment_count_tns_gradient",
                           "joint_segment_virtual_density_enabled", "enable_net_weighting", "pin2pin_net_weighting"}) {
    if (param_enabled(params, name)) active += (active.empty() ? "" : ", ") + std::string(name);
  }
  if (!active.empty()) fail("GR timing does not support: " + active);
  params.set("with_sta", 1);
  params.set("diff_timing_driven_placement", 0);
  params.set("cell_model_schema", "main_id_arc_offset_piecewise_linear");
  params.set("piecewise_gradient_mode", "native_piecewise");
  if (!params.isExplicit("timing_propagation_device")) params.set("timing_propagation_device", "cpu");
  params.set("enable_fillers", 0);
  params.set("gp_noise_ratio", 0.0);
  params.set("random_center_init_flag", 0);
  params.set("detailed_place_flag", 0);
  params.set("detailed_place_engine", "");
  if (flow == "sta") {
    params.set("differentiable_timing_obj", 0);
    params.set("placement_sizing_mode", "place_only");
    params.set("sizing_parameterization", "logits");
    params.set("real_size_execution_mode", "continuous_only");
    params.set("real_size_warmup_steps", 0);
    params.set("continuous_size_dynamics_mode", "none");
    params.set("global_place_flag", 0);
    params.set("legalize_flag", 0);
    params.set("timing_surrogate_mode", "lut_only");
    return;
  }
  params.set("placement_sizing_mode", "size_only");
  const Json steps = params.get("diff_sizing_continuous_steps", 0);
  if (!steps.is_number_integer() || !(0 <= steps.get<int64_t>() && steps.get<int64_t>() <= 1000)) {
    fail("diff_sizing_continuous_steps must be an integer in [0, 1000]");
  }
  const int64_t continuous_steps = steps.get<int64_t>();
  params.set("diff_sizing_continuous_steps", continuous_steps);
  const std::string action_mode = str_or(params, "timing_action_gradient_mode", "lut_action");
  if (action_mode != "off" && action_mode != "lut_action") fail("timing_action_gradient_mode must be one of: off, lut_action");
  params.set("timing_surrogate_mode", action_mode == "lut_action" ? "lut_only" : "surrogate_only");
  if (action_mode == "lut_action") {
    if (continuous_steps != 0) fail("lut_action standalone diff_sizing requires diff_sizing_continuous_steps=0");
    params.set("sizing_parameterization", "real_size");
    params.set("real_size_execution_mode", "continuous_only");
    params.set("real_size_warmup_steps", 0);
    params.set("continuous_size_dynamics_mode", "none");
  } else if (continuous_steps == 0) {
    params.set("sizing_parameterization", "logits");
    params.set("real_size_execution_mode", "continuous_only");
    params.set("real_size_warmup_steps", 0);
    params.set("continuous_size_dynamics_mode", "discrete_gradient_topk");
  } else {
    params.set("sizing_parameterization", "real_size");
    params.set("real_size_execution_mode", "warmup_to_discrete");
    params.set("real_size_warmup_steps", continuous_steps);
    params.set("continuous_size_dynamics_mode", "none");
  }
  params.set("discrete_gradient_topk_shared_budget", 1);
  params.set("discrete_gradient_topk_shared_budget_percent", 1.0);
  params.set("discrete_gradient_topk_up_percent", 1.0);
  params.set("discrete_gradient_topk_down_percent", 1.0);
  params.set("discrete_gradient_topk_vt_percent", 1.0);
  params.set("discrete_gradient_topk_preserve_vt", false);
  params.set("timing_objective_lane", "timing_slew_cap");
  params.set("differentiable_timing_obj", 1);
  params.set("early_stop_patience", 0);
  params.set("early_stop_restore_best", true);
  params.set("global_place_flag", 1);
  params.set("legalize_flag", 1);
  Json stages = params.get("global_place_stages");
  Json stage = stages.at(0);
  stage["iteration"] = 50;
  stage["optimizer"] = "adam";
  stage["Llambda_density_weight_iteration"] = 1;
  stage["Lsub_iteration"] = 1;
  params.set("global_place_stages", Json::array({stage}));
}

namespace {

double nonnegative_number(const Json& value, const std::string& name) {
  if (value.is_boolean() || !value.is_number() || !std::isfinite(value.get<double>()) || value.get<double>() < 0) {
    fail(name + " must be a finite nonnegative number");
  }
  return value.get<double>();
}

}  // namespace

void validate_hold_configuration(Params& params, FlowKind flow_kind) {
  const double setup_margin = nonnegative_number(params.get("timing_setup_margin_ns", 0.0), "timing_setup_margin_ns");
  params.set("timing_setup_margin_ns", setup_margin);
  const Json enabled_value = params.get("timing_hold_enabled", false);
  if (!((enabled_value.is_boolean() || enabled_value.is_number()) && (equal(enabled_value, 0) || equal(enabled_value, 1)))) {
    fail("timing_hold_enabled must be a boolean");
  }
  const bool enabled = jc::truthy(enabled_value);
  const double margin = nonnegative_number(params.get("timing_hold_margin_ns", 0.0), "timing_hold_margin_ns");
  const Json raw = params.get("timing_hold_coefficients", Json{{"wns", 0.0}, {"tns", 0.0}});
  if (!raw.is_object()) fail("timing_hold_coefficients must be an object with wns and tns");
  for (auto it = raw.begin(); it != raw.end(); ++it) {
    if (it.key() != "wns" && it.key() != "tns") fail("timing_hold_coefficients only allows wns and tns");
  }
  Json coefficients = Json::object();
  for (const char* field : {"wns", "tns"}) {
    coefficients[field] = nonnegative_number(raw.contains(field) ? raw[field] : Json(0.0),
                                             std::string("timing_hold_coefficients.") + field);
  }
  bool active = coefficients["wns"].get<double>() != 0 || coefficients["tns"].get<double>() != 0;
  for (const char* name : {"timing_opt_coefficients", "diff_sizing_coefficients"}) {
    const Json policy = params.get(name);
    if (policy.is_null()) continue;
    if (!policy.is_object()) fail(std::string(name) + " must be an object");
    for (const char* field : {"hold_wns", "hold_tns"}) {
      active |= nonnegative_number(policy.contains(field) ? policy[field] : Json(0.0), std::string(name) + "." + field) != 0;
    }
  }
  if (active && !enabled) fail("nonzero hold coefficients require timing_hold_enabled=true");
  if (enabled && !param_enabled(params, "with_sta")) fail("timing_hold_enabled requires with_sta=1");
  const Json paths = params.get("timing_hold_lib_paths", Json::array());
  if (!paths.is_array()) fail("timing_hold_lib_paths must be a list of Liberty paths");
  for (const auto& path : paths) {
    if (!path.is_string() || jc::strip(path.get<std::string>()).empty()) {
      fail("timing_hold_lib_paths must contain non-empty strings");
    }
  }
  if (!paths.empty() && !enabled) fail("timing_hold_lib_paths requires timing_hold_enabled=true");
  if (!paths.empty()) {
    fail("timing_hold_lib_paths requires the independent early Liberty corner adapter, "
         "which is not available in this migration checkpoint");
  }
  if (active && flow_kind == FlowKind::PLACEMENT && jc::truthy(params.get("global_place_flag", true))
      && params.get("placement_sizing_mode", "place_only") != "size_only"
      && str_or(params, "timing_placement_carrier", "star_pin_pair") != "direct_loss") {
    fail("active placement hold optimization currently requires timing_placement_carrier=direct_loss");
  }
  params.set("timing_hold_margin_ns", margin);
  params.set("timing_hold_coefficients", coefficients);
}

}  // namespace ecc_placeopt::flows
