// Contracts of the ported flow resolution that do not need a Python baseline
// (tools/baseline/compare_params.py checks full parity against Python).

#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/flows/diff_sizing.h>
#include <ecc_placeopt/flows/flow_config.h>
#include <ecc_placeopt/flows/flow_profiles.h>

#include <cstdio>
#include <stdexcept>
#include <string>

using ecc_placeopt::Params;
using namespace ecc_placeopt::flows;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

std::string error_of(const Params::Json& config) {
  try {
    resolve_flow_config(config);
  } catch (const std::invalid_argument& error) {
    return error.what();
  }
  return "";
}

}  // namespace

int main() {
  // Placement is inferred when nothing selects another flow, and the
  // placement defaults fill missing keys without overriding given ones.
  auto placement = resolve_flow_config({{"global_place_stages", Params::Json::array({{{"iteration", 10}}})}});
  check(placement["flow_kind"] == "placement", "placement inferred");
  check(placement["placement_sizing_mode"] == "place_only", "placement default applied");
  check(placement["timing_opt_coefficients"]["mode"] == "fixed", "default coefficients");

  auto timing_placement = resolve_flow_config(
      {{"flow_kind", "placement"}, {"diff_timing_driven_placement", 1}},
      {"flow_kind", "diff_timing_driven_placement"});
  check(timing_placement["timing_placement_carrier"] == "star_pin_pair", "Star is the timing-driven placement default");

  auto timing_windows = resolve_flow_config(
      {{"flow_kind", "placement"}, {"timing_opt_enabled", 1}}, {"flow_kind", "timing_opt_enabled"});
  check(timing_windows["timing_placement_carrier"] == "star_pin_pair", "Star TDP is the timing-placement default");
  check(timing_windows["timing_opt_sizing_rounds"] == 10, "timing-window sizing defaults to ten rounds");
  check(timing_windows["with_sta"] == 1 && timing_windows["enable_net_weighting"] == 0,
        "Star timing defaults configure setup STA without legacy net weighting");

  auto direct_loss = resolve_flow_config(
      {{"flow_kind", "placement"}, {"timing_opt_enabled", 1}, {"timing_placement_carrier", "direct_loss"}},
      {"flow_kind", "timing_opt_enabled", "timing_placement_carrier"});
  check(direct_loss["timing_placement_carrier"] == "direct_loss", "explicit direct_loss carrier is preserved");

  // Explicit keys survive flow defaults; non-explicit ones are forced when a
  // flow is named.
  auto sizing = resolve_flow_config({{"flow_kind", "sizing"}, {"sizing_parameterization", "logits"}},
                                    {"sizing_parameterization"});
  check(sizing["flow_kind"] == "sizing", "sizing flow");
  check(sizing["global_place_stages"][0]["optimizer"] == "adam", "sizing stage optimizer");

  // Legacy timing-window aliases are canonicalized and removed.
  auto legacy = resolve_flow_config({{"inflation_sizing_rounds", 7}}, {"inflation_sizing_rounds"});
  check(legacy["timing_opt_sizing_rounds"] == 7 && !legacy.contains("inflation_sizing_rounds"), "legacy alias");

  check(error_of({{"flow_kind", "bogus"}}) == "'bogus' is not a valid FlowKind", "unknown flow kind");
  check(error_of({{"flow_kind", "physical_eco"}}).rfind("flow_kind 'physical_eco' is not supported", 0) == 0, "physical eco");
  check(error_of({{"timing_hold_coefficients", {{"wns", 1.0}, {"tns", 0.0}}}})
            == "nonzero hold coefficients require timing_hold_enabled=true",
        "hold coefficients need hold enabled");

  Params discrete_sizing;
  discrete_sizing.set("placement_sizing_mode", "size_only");
  discrete_sizing.set("continuous_size_dynamics_mode", "discrete_gradient_topk");
  bool rejected_discrete_sizing = false;
  try {
    validate_native_sizing_execution(discrete_sizing);
  } catch (const std::runtime_error& error) {
    rejected_discrete_sizing = std::string(error.what()).find("discrete_gradient_topk") != std::string::npos;
  }
  check(rejected_discrete_sizing, "legacy discrete-gradient sizing is explicitly rejected");

  Params warmup_sizing;
  warmup_sizing.set("placement_sizing_mode", "size_only");
  warmup_sizing.set("real_size_execution_mode", "warmup_to_discrete");
  bool rejected_warmup = false;
  try {
    validate_native_sizing_execution(warmup_sizing);
  } catch (const std::runtime_error& error) {
    rejected_warmup = std::string(error.what()).find("warmup_to_discrete") != std::string::npos;
  }
  check(rejected_warmup, "warmup-to-discrete sizing is explicitly rejected");

  Params continuous_sizing;
  continuous_sizing.set("placement_sizing_mode", "size_only");
  validate_native_sizing_execution(continuous_sizing);

  // Stage 6: SPEF RC mode, spef_reconcile_lumped_cap, lut_only surrogate,
  // fast_buffers drive mode, canonical window keys, and VT diff_sizing phases.
  auto spef_cfg = resolve_flow_config(
      {{"flow_kind", "sizing"},
       {"place_io_engine", "ecc"},
       {"gpu", 0},
       {"timing_rc_mode", "spef"},
       {"spef_input", "/tmp/design.spef"},
       {"spef_coupling_cap_scale", 0.5},
       {"spef_reconcile_lumped_cap", 1},
       {"timing_action_gradient_mode", "lut_action"}},
      {"flow_kind", "place_io_engine", "gpu", "timing_rc_mode", "spef_input",
       "spef_coupling_cap_scale", "spef_reconcile_lumped_cap", "timing_action_gradient_mode"});
  check(spef_cfg["timing_rc_mode"] == "spef", "spef timing_rc_mode accepted");
  check(spef_cfg["spef_reconcile_lumped_cap"] == 1, "spef_reconcile_lumped_cap normalized");
  check(spef_cfg["timing_surrogate_mode"] == "lut_only", "lut_action enforces lut_only surrogate");
  check(std::abs(spef_cfg["spef_coupling_cap_scale"].get<double>() - 0.5) < 1e-12, "spef_coupling_cap_scale kept");
  check(error_of({{"spef_reconcile_lumped_cap", 2}}).find("spef_reconcile_lumped_cap") != std::string::npos,
        "invalid spef_reconcile_lumped_cap rejected");

  auto buf_cfg = resolve_flow_config(
      {{"flow_kind", "placement"},
       {"timing_opt_enabled", 1},
       {"buffering_mode", "candidate"},
       {"buffering_candidate_strategy", "discrete_net_gradient"}},
      {"flow_kind", "timing_opt_enabled", "buffering_mode", "buffering_candidate_strategy"});
  check(buf_cfg["buffering_candidate_drive_type_mode"] == "fast_buffers",
        "discrete_net_gradient candidate mode defaults to fast_buffers");
  check(buf_cfg["timing_propagation_device"] == "inherit",
        "timing_opt_enabled defaults timing_propagation_device to inherit");

  std::string tdp_lane;
  for (const auto& [k, v] : TIMING_DRIVEN_PLACEMENT_DEFAULTS()) {
    if (k == "timing_objective_lane") tdp_lane = v.get<std::string>();
  }
  check(tdp_lane == "timing_only", "regenerated profile uses timing_only lane");

  auto window_alias = resolve_flow_config(
      {{"flow_kind", "placement"},
       {"timing_opt_enabled", 1},
       {"buffering_mode", "candidate"},
       {"buffering_candidate_strategy", "discrete_net_gradient"},
       {"timing_opt_buffering_rounds", 3}},
      {"flow_kind", "timing_opt_enabled", "buffering_mode",
       "buffering_candidate_strategy", "timing_opt_buffering_rounds"});
  check(window_alias["repair_buffering_midplace_enable"] == true,
        "S5B1 W1 enables midplace repair_design by default");
  check(window_alias["repair_buffering_midplace_bounded_steps"] == 0,
        "S5B1 W1 defaults midplace bounded_steps to 0");

  auto window_with_repair = resolve_flow_config(
      {{"flow_kind", "placement"}, {"timing_opt_enabled", 1}, {"repair_buffering_enable", true}},
      {"flow_kind", "timing_opt_enabled", "repair_buffering_enable"});
  check(window_with_repair["repair_buffering_midplace_enable"] == false,
        "repair_buffering_enable disables midplace repair default");

  // Coarse GP mode overrides timing, routability, legalization, and detailed placement.
  auto coarse = resolve_flow_config(
      {{"flow_kind", "placement"}, {"coarse_gp_only_flag", 1}, {"timing_opt_enabled", 1}},
      {"flow_kind", "coarse_gp_only_flag", "timing_opt_enabled"});
  check(coarse["coarse_gp_only_flag"] == 1, "coarse_gp_only_flag preserved");
  check(std::abs(coarse["stop_overflow"].get<double>() - 0.1) < 1e-12, "coarse GP defaults stop_overflow=0.1");
  check(coarse["global_place_flag"] == 1 && coarse["legalize_flag"] == 0 && coarse["detailed_place_flag"] == 0,
        "coarse GP disables legalization and detailed placement");
  check(coarse["with_sta"] == 0 && coarse["routability_opt_flag"] == 0 && coarse["timing_opt_enabled"] == 0,
        "coarse GP disables STA, routability, and timing_opt");

  auto coarse_explicit_stop = resolve_flow_config(
      {{"flow_kind", "placement"}, {"coarse_gp_only_flag", 1}, {"stop_overflow", 0.25}},
      {"flow_kind", "coarse_gp_only_flag", "stop_overflow"});
  check(std::abs(coarse_explicit_stop["stop_overflow"].get<double>() - 0.25) < 1e-12,
        "coarse GP honors explicit stop_overflow when coarse_gp_stop_overflow is omitted");
  check(error_of({{"flow_kind", "placement"}, {"coarse_gp_only_flag", 1}, {"coarse_gp_stop_overflow", 1.5}})
            .find("coarse_gp_stop_overflow") != std::string::npos,
        "invalid coarse_gp_stop_overflow rejected");
  check(window_alias["timing_opt_buffering_rounds"] == 3,
        "canonical window key timing_opt_buffering_rounds preserved");

  Params vt_params;
  vt_params.set("timing_action_gradient_mode", "lut_action");
  vt_params.set("diff_sizing_optimization_flows",
                Params::Json::array({{"vt", 2, {1.0, 1.0, 0.0, 0.0}, 1.0},
                                     {"vt_fast", 1, {1.0, 1.0, 0.0, 0.0}, 1.0},
                                     {"vt_slow", 1, {1.0, 1.0, 0.0, 0.0}, 1.0}}));
  const auto vt_cfg = ecc_placeopt::parse_placeopt_config(vt_params);
  const auto phases = resolve_diff_sizing_phases(vt_cfg);
  check(phases.size() == 3 && phases[0].action == "vt" && phases[1].action == "vt_fast"
            && phases[2].action == "vt_slow",
        "diff_sizing accepts vt/vt_fast/vt_slow phases");

  // PO-FLOWS P1-7: Flow profiles and config defaults must be strictly PDK-agnostic
  // (no proprietary cell master or VT-suffix hardcodes).
  for (const auto& [k, v] : SEGMENT_COUNT_DIRECT_JOINT_DEFAULTS()) {
    if (k == "buffering_fixed_buffer_master") {
      check(v.is_string() && v.get<std::string>().empty(),
            "SEGMENT_COUNT_DIRECT_JOINT_DEFAULTS must leave buffering_fixed_buffer_master empty");
    }
  }
  for (const auto& [k, v] : BUFFERING_DEFAULTS()) {
    if (k == "buffering_fixed_buffer_master") {
      check(v.is_string() && v.get<std::string>().empty(),
            "BUFFERING_DEFAULTS must leave buffering_fixed_buffer_master empty");
    }
  }
  check(placement["openroad_vt_suffixes"].is_array() && placement["openroad_vt_suffixes"].empty(),
        "default openroad_vt_suffixes must be empty (PDK-agnostic)");
  auto custom_vt = resolve_flow_config(
      {{"flow_kind", "placement"}, {"openroad_vt_suffixes", Params::Json::array({"LVT", "SVT", "HVT"})}},
      {"flow_kind", "openroad_vt_suffixes"});
  check(custom_vt["openroad_vt_suffixes"] == Params::Json::array({"LVT", "SVT", "HVT"}),
        "explicit openroad_vt_suffixes are preserved");
  check(error_of({{"openroad_vt_suffixes", Params::Json::array({"   "})}})
            .find("openroad_vt_suffixes") != std::string::npos,
        "explicit blank openroad_vt_suffixes are rejected");
  auto auto_fixed_buf = resolve_flow_config(
      {{"flow_kind", "buffering"},
       {"buffering_mode", "candidate"},
       {"buffering_candidate_strategy", "discrete_net_gradient"},
       {"buffering_candidate_drive_type_mode", "single_fixed"},
       {"buffering_fixed_buffer_master", ""}},
      {"flow_kind", "buffering_mode", "buffering_candidate_strategy",
       "buffering_candidate_drive_type_mode", "buffering_fixed_buffer_master"});
  check(auto_fixed_buf["buffering_fixed_buffer_master"] == "",
        "single_fixed accepts empty buffering_fixed_buffer_master for Liberty auto-discovery");
  bool rejected_blank_master = false;
  try {
    (void)resolve_flow_config(
        {{"flow_kind", "buffering"},
         {"buffering_mode", "candidate"},
         {"buffering_candidate_strategy", "discrete_net_gradient"},
         {"buffering_candidate_drive_type_mode", "single_fixed"},
         {"buffering_fixed_buffer_master", "   "}},
        {"flow_kind", "buffering_mode", "buffering_candidate_strategy",
         "buffering_candidate_drive_type_mode", "buffering_fixed_buffer_master"});
  } catch (const std::invalid_argument& err) {
    rejected_blank_master =
        std::string(err.what()).find("buffering_fixed_buffer_master") != std::string::npos;
  }
  check(rejected_blank_master, "whitespace-only buffering_fixed_buffer_master is rejected");

  return failures == 0 ? 0 : 1;
}
