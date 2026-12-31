#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/flows/flow_config.h>
#include <ecc_placeopt/flows/timing_opt_config.h>

#include "json_compat.h"

#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace ecc_placeopt {

namespace jc = config::json_compat;
using Json = Params::Json;

const char* to_string(PlaceIoEngine v) {
  switch (v) {
    case PlaceIoEngine::Ecc: return "ecc";
    case PlaceIoEngine::Ieda: return "ieda";
    case PlaceIoEngine::OpenRoad: return "openroad";
  }
  return "ecc";
}

const char* to_string(PlacementSizingMode v) {
  switch (v) {
    case PlacementSizingMode::PlaceOnly: return "place_only";
    case PlacementSizingMode::SizeOnly: return "size_only";
    case PlacementSizingMode::Joint: return "joint";
  }
  return "place_only";
}

const char* to_string(SizingParameterization v) {
  switch (v) {
    case SizingParameterization::Logits: return "logits";
    case SizingParameterization::RealSize: return "real_size";
  }
  return "logits";
}

const char* to_string(TimingRcMode v) {
  switch (v) {
    case TimingRcMode::Placement: return "placement";
    case TimingRcMode::Gr: return "gr";
    case TimingRcMode::Spef: return "spef";
  }
  return "placement";
}

const char* to_string(TimingDeviceMode v) {
  switch (v) {
    case TimingDeviceMode::Inherit: return "inherit";
    case TimingDeviceMode::Cpu: return "cpu";
    case TimingDeviceMode::Cuda: return "cuda";
  }
  return "inherit";
}

const char* to_string(AggregationMode v) {
  switch (v) {
    case AggregationMode::Smooth: return "smooth";
    case AggregationMode::Hard: return "hard";
    case AggregationMode::AveSmooth: return "avesmooth";
  }
  return "smooth";
}

const char* to_string(MetricScope v) {
  switch (v) {
    case MetricScope::SetupOnly: return "setup_only";
    case MetricScope::SetupPlusRecovery: return "setup_plus_recovery";
    case MetricScope::AllEndpoints: return "all_endpoints";
  }
  return "setup_plus_recovery";
}

const char* to_string(SurrogateMode v) {
  switch (v) {
    case SurrogateMode::LutOnly: return "lut_only";
    case SurrogateMode::SurrogateOnly: return "surrogate_only";
    case SurrogateMode::Mixed: return "mixed";
  }
  return "lut_only";
}

const char* to_string(TimingObjectiveLane v) {
  switch (v) {
    case TimingObjectiveLane::TimingOnly: return "timing_only";
    case TimingObjectiveLane::TimingSlewCap: return "timing_slew_cap";
    case TimingObjectiveLane::TimingCap: return "timing_cap";
    case TimingObjectiveLane::TimingSlew: return "timing_slew";
    case TimingObjectiveLane::TimingSlewCapLeakage: return "timing_slew_cap_leakage";
    case TimingObjectiveLane::Full: return "full";
  }
  return "timing_slew_cap";
}

const char* to_string(TimingCarrierMode v) {
  switch (v) {
    case TimingCarrierMode::DirectLoss: return "direct_loss";
    case TimingCarrierMode::Pin2Pin: return "pin2pin";
    case TimingCarrierMode::GradientNetWeight: return "gradient_net_weight";
    case TimingCarrierMode::StarPinPair: return "star_pin_pair";
  }
  return "direct_loss";
}

const char* to_string(ActionGradientMode v) {
  switch (v) {
    case ActionGradientMode::Off: return "off";
    case ActionGradientMode::LutAction: return "lut_action";
  }
  return "off";
}

const char* to_string(BufferingMode v) {
  switch (v) {
    case BufferingMode::Segment: return "segment";
    case BufferingMode::Candidate: return "candidate";
  }
  return "segment";
}

const char* to_string(BufferingStrategy v) {
  switch (v) {
    case BufferingStrategy::Continuous: return "continuous";
    case BufferingStrategy::DiscreteNetGradient: return "discrete_net_gradient";
  }
  return "continuous";
}

const char* to_string(CandidateDriveTypeMode v) {
  switch (v) {
    case CandidateDriveTypeMode::SingleFixed: return "single_fixed";
    case CandidateDriveTypeMode::FourStrengthTable: return "four_strength_table";
    case CandidateDriveTypeMode::FastBuffers: return "fast_buffers";
  }
  return "single_fixed";
}

const char* to_string(GpuGrBackend v) {
  switch (v) {
    case GpuGrBackend::Auto: return "auto";
    case GpuGrBackend::Cuda: return "cuda";
    case GpuGrBackend::CpuPr: return "cpu_pr";
    case GpuGrBackend::CpuPrMt: return "cpu_pr_mt";
    case GpuGrBackend::CpuPrMaze: return "cpu_pr_maze";
  }
  return "auto";
}

const char* to_string(CongestionMode v) {
  switch (v) {
    case CongestionMode::Union: return "union";
    case CongestionMode::MaxHv: return "max_hv";
    case CongestionMode::MaxHvEffective: return "max_hv_effective";
    case CongestionMode::Layer3dShorts: return "layer_3d_shorts";
    case CongestionMode::Layer3dMax: return "layer_3d_max";
    case CongestionMode::ActiveDirShorts: return "active_dir_shorts";
  }
  return "max_hv";
}

const char* to_string(FillerConsumptionMode v) {
  switch (v) {
    case FillerConsumptionMode::FillerFirst: return "filler_first";
    case FillerConsumptionMode::Proportional: return "proportional";
    case FillerConsumptionMode::CapacityOnly: return "capacity_only";
  }
  return "filler_first";
}

const char* to_string(PruningMode v) {
  switch (v) {
    case PruningMode::Off: return "off";
    case PruningMode::Static: return "static";
    case PruningMode::Dynamic: return "dynamic";
  }
  return "off";
}

const char* to_string(CoefficientPolicyMode v) {
  switch (v) {
    case CoefficientPolicyMode::Inherit: return "inherit";
    case CoefficientPolicyMode::Fixed: return "fixed";
  }
  return "fixed";
}

const char* to_string(DetailedPlaceTimingWeightMode v) {
  switch (v) {
    case DetailedPlaceTimingWeightMode::Slack: return "slack";
    case DetailedPlaceTimingWeightMode::StarTdp: return "star_tdp";
  }
  return "star_tdp";
}

DetailedPlaceTimingWeightMode parse_dp_timing_weight_mode(const std::string& raw) {
  const auto s = jc::strip_lower(raw);
  if (s == "slack") return DetailedPlaceTimingWeightMode::Slack;
  if (s == "star_tdp") return DetailedPlaceTimingWeightMode::StarTdp;
  throw std::invalid_argument(
      "Unsupported detailed_place_timing_weight_mode: '" + raw + "'; expected 'slack' or 'star_tdp'");
}

PlaceIoEngine parse_place_io_engine(const std::string& s) {
  const auto v = jc::strip_lower(s);
  if (v == "ecc") return PlaceIoEngine::Ecc;
  if (v == "ieda" || v.empty()) return PlaceIoEngine::Ieda;
  if (v == "openroad") return PlaceIoEngine::OpenRoad;
  throw std::runtime_error("ecc-placeopt: place_io_engine " + s + " is not migrated yet");
}

PlacementSizingMode parse_placement_sizing_mode(const std::string& s) {
  const auto v = jc::strip_lower(s);
  if (v.empty() || v == "place_only") return PlacementSizingMode::PlaceOnly;
  if (v == "size_only") return PlacementSizingMode::SizeOnly;
  if (v == "joint") return PlacementSizingMode::Joint;
  throw std::runtime_error("ecc-placeopt: placement_sizing_mode " + s + " is not migrated yet");
}

SizingParameterization parse_sizing_parameterization(const std::string& s) {
  const auto v = jc::strip_lower(s);
  if (v.empty() || v == "logits") return SizingParameterization::Logits;
  if (v == "real_size") return SizingParameterization::RealSize;
  throw std::invalid_argument("unsupported sizing_parameterization: '" + v + "'; expected 'logits' or 'real_size'");
}

TimingRcMode parse_timing_rc_mode(const std::string& s) {
  const auto v = jc::strip_lower(s);
  if (v.empty() || v == "placement") return TimingRcMode::Placement;
  if (v == "gr") return TimingRcMode::Gr;
  if (v == "spef") return TimingRcMode::Spef;
  throw std::invalid_argument("timing_rc_mode must be placement, gr, or spef");
}

TimingDeviceMode parse_timing_device_mode(const std::string& s) {
  const auto v = jc::strip_lower(s);
  if (v.empty() || v == "inherit" || v == "auto") return TimingDeviceMode::Inherit;
  if (v == "cpu") return TimingDeviceMode::Cpu;
  if (v == "cuda" || v == "gpu" || v.rfind("cuda:", 0) == 0) return TimingDeviceMode::Cuda;
  throw std::invalid_argument("unsupported timing_propagation_device: " + s);
}

AggregationMode parse_aggregation_mode(const std::string& s) {
  const auto v = jc::strip_lower(s);
  if (v.empty() || v == "smooth") return AggregationMode::Smooth;
  if (v == "hard") return AggregationMode::Hard;
  if (v == "avesmooth") return AggregationMode::AveSmooth;
  throw std::invalid_argument("timing_aggregation_mode must be one of: hard, smooth, avesmooth");
}

MetricScope parse_metric_scope(const std::string& s) {
  const auto v = jc::strip_lower(s);
  if (v.empty() || v == "setup_plus_recovery") return MetricScope::SetupPlusRecovery;
  if (v == "setup_only") return MetricScope::SetupOnly;
  if (v == "all_endpoints") return MetricScope::AllEndpoints;
  throw std::invalid_argument("timing_metric_scope must be setup_only, setup_plus_recovery, or all_endpoints");
}

SurrogateMode parse_surrogate_mode(const std::string& s) {
  const auto v = jc::strip_lower(s);
  if (v.empty() || v == "lut_only") return SurrogateMode::LutOnly;
  if (v == "surrogate_only") return SurrogateMode::SurrogateOnly;
  if (v == "mixed") return SurrogateMode::Mixed;
  throw std::invalid_argument("timing_surrogate_mode must be lut_only, surrogate_only, or mixed");
}

TimingObjectiveLane parse_timing_objective_lane(const std::string& s) {
  const auto v = jc::strip_lower(s);
  if (v.empty() || v == "timing_only") return TimingObjectiveLane::TimingOnly;
  if (v == "timing_slew_cap") return TimingObjectiveLane::TimingSlewCap;
  if (v == "timing_cap") return TimingObjectiveLane::TimingCap;
  if (v == "timing_slew") return TimingObjectiveLane::TimingSlew;
  if (v == "timing_slew_cap_leakage") return TimingObjectiveLane::TimingSlewCapLeakage;
  if (v == "full") return TimingObjectiveLane::Full;
  throw std::invalid_argument("unsupported timing_objective_lane: " + s);
}

TimingCarrierMode parse_timing_carrier_mode(const std::string& s) {
  const auto v = jc::strip_lower(s);
  if (v.empty() || v == "direct_loss") return TimingCarrierMode::DirectLoss;
  if (v == "pin2pin") return TimingCarrierMode::Pin2Pin;
  if (v == "gradient_net_weight") return TimingCarrierMode::GradientNetWeight;
  if (v == "star_pin_pair") return TimingCarrierMode::StarPinPair;
  throw std::invalid_argument("timing_placement_carrier must be direct_loss, pin2pin, gradient_net_weight, or star_pin_pair");
}

ActionGradientMode parse_action_gradient_mode(const std::string& s) {
  const auto v = jc::strip_lower(s);
  if (v.empty() || v == "off") return ActionGradientMode::Off;
  if (v == "lut_action") return ActionGradientMode::LutAction;
  throw std::invalid_argument("timing_action_gradient_mode must be one of: off, lut_action");
}

BufferingMode parse_buffering_mode(const std::string& s) {
  const auto v = jc::strip_lower(s);
  if (v.empty() || v == "segment") return BufferingMode::Segment;
  if (v == "candidate") return BufferingMode::Candidate;
  throw std::invalid_argument("unsupported buffering mode: " + s);
}

BufferingStrategy parse_buffering_strategy(const std::string& s, const char* which) {
  const auto v = jc::strip_lower(s);
  if (v.empty() || v == "continuous") return BufferingStrategy::Continuous;
  if (v == "discrete_net_gradient") return BufferingStrategy::DiscreteNetGradient;
  throw std::invalid_argument(std::string("unsupported ") + which + ": " + s);
}

CandidateDriveTypeMode parse_candidate_drive_type_mode(const std::string& s) {
  const auto v = jc::strip_lower(s);
  if (v.empty() || v == "single_fixed") return CandidateDriveTypeMode::SingleFixed;
  if (v == "four_strength_table") return CandidateDriveTypeMode::FourStrengthTable;
  if (v == "fast_buffers") return CandidateDriveTypeMode::FastBuffers;
  throw std::invalid_argument("unsupported buffering candidate drive type mode: " + s);
}

GpuGrBackend parse_gpugr_backend(const std::string& s) {
  const auto v = jc::strip_lower(s);
  if (v.empty() || v == "auto") return GpuGrBackend::Auto;
  if (v == "cuda") return GpuGrBackend::Cuda;
  if (v == "cpu_pr") return GpuGrBackend::CpuPr;
  if (v == "cpu_pr_mt") return GpuGrBackend::CpuPrMt;
  if (v == "cpu_pr_maze") return GpuGrBackend::CpuPrMaze;
  throw std::invalid_argument("Unsupported gpugr backend '" + s
                              + "'. Supported backends: cuda, cpu_pr, cpu_pr_mt, cpu_pr_maze, auto");
}

CongestionMode parse_congestion_mode(const std::string& s) {
  const auto v = jc::strip_lower(s);
  if (v == "union") return CongestionMode::Union;
  if (v.empty() || v == "max_hv") return CongestionMode::MaxHv;
  if (v == "max_hv_effective") return CongestionMode::MaxHvEffective;
  if (v == "layer_3d_shorts") return CongestionMode::Layer3dShorts;
  if (v == "layer_3d_max") return CongestionMode::Layer3dMax;
  if (v == "active_dir_shorts") return CongestionMode::ActiveDirShorts;
  throw std::invalid_argument(
      "gpugr_area_adjust_congestion_mode must be one of: union, max_hv, max_hv_effective, "
      "layer_3d_shorts, layer_3d_max, active_dir_shorts");
}

FillerConsumptionMode parse_filler_consumption_mode(const std::string& s) {
  const auto v = jc::strip_lower(s);
  if (v.empty() || v == "filler_first") return FillerConsumptionMode::FillerFirst;
  if (v == "proportional") return FillerConsumptionMode::Proportional;
  if (v == "capacity_only") return FillerConsumptionMode::CapacityOnly;
  throw std::invalid_argument(
      "inflation_filler_consumption_mode must be one of: filler_first, proportional, capacity_only");
}

PruningMode parse_pruning_mode(const std::string& s) {
  const auto v = jc::strip_lower(s);
  if (v.empty() || v == "off") return PruningMode::Off;
  if (v == "static") return PruningMode::Static;
  if (v == "dynamic") return PruningMode::Dynamic;
  throw std::invalid_argument("unsupported critical_endpoint_pruning_mode: " + s);
}

CoefficientPolicyMode parse_coefficient_policy_mode(const std::string& s) {
  const auto v = jc::strip_lower(s);
  if (v == "inherit") return CoefficientPolicyMode::Inherit;
  if (v == "fixed") return CoefficientPolicyMode::Fixed;
  throw std::invalid_argument("timing_opt_coefficients.mode must be inherit or fixed");
}

namespace {

bool get_bool_like(const Params& params, const char* name, bool fallback) {
  if (!params.has(name)) return fallback;
  const Json v = params.get(name);
  if (v.is_null()) return fallback;
  if (v.is_string()) {
    const std::string text = jc::strip_lower(v.get<std::string>());
    return !(text.empty() || text == "0" || text == "false" || text == "no" || text == "off");
  }
  return jc::truthy(v);
}

bool get_strict_flag(const Params& params, const char* name, bool fallback) {
  if (!params.has(name)) return fallback;
  const Json v = params.get(name);
  if (v.is_null()) return false;
  if (v.is_boolean()) return v.get<bool>();
  if (v.is_number()) {
    const double d = v.get<double>();
    if (d == 0.0 || d == 1.0) return d == 1.0;
    throw std::invalid_argument(std::string(name) + " must be a boolean or 0/1, got " + jc::repr(v));
  }
  if (v.is_string()) {
    const std::string s = jc::strip_lower(v.get<std::string>());
    if (s.empty() || s == "0" || s == "false" || s == "no" || s == "off") return false;
    if (s == "1" || s == "true" || s == "yes" || s == "on") return true;
  }
  throw std::invalid_argument(std::string(name) + " must be a boolean or 0/1, got " + jc::repr(v));
}

double get_double(const Params& params, const char* name, double fallback) {
  if (!params.has(name)) return fallback;
  const Json v = params.get(name);
  if (v.is_null()) return fallback;
  const auto parsed = jc::to_float(v);
  if (!parsed) throw std::invalid_argument(std::string(name) + " must be numeric");
  return *parsed;
}

std::optional<double> get_opt_double(const Params& params, const char* name) {
  if (!params.has(name)) return std::nullopt;
  const Json v = params.get(name);
  if (v.is_null()) return std::nullopt;
  const auto parsed = jc::to_float(v);
  if (!parsed) throw std::invalid_argument(std::string(name) + " must be numeric");
  return *parsed;
}

int64_t get_i64(const Params& params, const char* name, int64_t fallback) {
  if (!params.has(name)) return fallback;
  const Json v = params.get(name);
  if (v.is_null()) return fallback;
  const auto parsed = jc::to_float(v);
  if (!parsed || !std::isfinite(*parsed)) throw std::invalid_argument(std::string(name) + " must be numeric");
  return static_cast<int64_t>(*parsed);
}

int64_t get_strict_integer(const Json& value, const char* message) {
  if (value.is_string()) {
    const auto text = jc::strip(value.get<std::string>());
    std::size_t consumed = 0;
    int64_t result = 0;
    try {
      result = std::stoll(text, &consumed);
    } catch (const std::exception&) {
      consumed = 0;
    }
    if (!consumed || consumed != text.size()) throw std::invalid_argument(message);
    return result;
  }
  if (value.is_boolean()) throw std::invalid_argument(message);
  const auto number = jc::to_float(value);
  if (!number || !std::isfinite(*number) || std::floor(*number) != *number
      || *number < -9223372036854775808.0 || *number >= 9223372036854775808.0) {
    throw std::invalid_argument(message);
  }
  return static_cast<int64_t>(*number);
}

std::string get_str(const Params& params, const char* name, const char* fallback = "") {
  if (!params.has(name)) return fallback;
  const Json v = params.get(name);
  if (v.is_null()) return fallback;
  return jc::to_str(v);
}

std::string get_nonempty_str(const Params& params, const char* name, const char* fallback) {
  if (!params.has(name)) return fallback;
  const Json v = params.get(name);
  if (!jc::truthy(v)) return fallback;
  return jc::to_str(v);
}

int positive_int_or(const Json& value, int fallback) {
  if (value.is_boolean() || !(value.is_number() || value.is_string())) return fallback;
  try {
    if (value.is_string()) return std::stoi(value.get<std::string>());
    return static_cast<int>(value.get<double>());
  } catch (const std::exception&) {
    return fallback;
  }
}

DesignInputsConfig parse_design_inputs(const Params& params) {
  DesignInputsConfig out;
  const Json inputs = params.get("design_inputs", Json::object());
  if (!inputs.is_object()) return out;

  auto first = [&](std::initializer_list<const char*> keys) -> Json {
    for (const char* key : keys) {
      if (inputs.contains(key) && jc::truthy(inputs[key])) return inputs[key];
    }
    return "";
  };

  const Json libs = first({"lib_paths", "lib"});
  if (libs.is_array()) {
    for (const auto& lib : libs) {
      const auto s = jc::to_str(lib);
      if (!s.empty()) out.lib_paths.emplace_back(s);
    }
  } else if (libs.is_string() && !libs.get<std::string>().empty()) {
    out.lib_paths.emplace_back(libs.get<std::string>());
  }

  out.tech_lef_path = jc::to_str(first({"tech_lef_path", "tech_lef"}));
  if (!out.tech_lef_path.empty()) out.lef_paths.emplace_back(out.tech_lef_path);
  const Json lefs = first({"lef_paths", "lef"});
  if (lefs.is_array()) {
    for (const auto& lef : lefs) {
      const auto s = jc::to_str(lef);
      if (!s.empty()) out.lef_paths.emplace_back(s);
    }
  } else if (lefs.is_string() && !lefs.get<std::string>().empty()) {
    out.lef_paths.emplace_back(lefs.get<std::string>());
  }

  out.sdc_path = jc::to_str(first({"sdc_path", "sdc"}));
  out.spef_path = jc::to_str(first({"spef_path", "spef"}));
  out.rcx_config = jc::to_str(first({"rcx_config"}));
  out.sta_config = jc::to_str(first({"config", "sta_config"}));
  out.work_dir = jc::to_str(first({"work_dir"}));
  out.thread_number = positive_int_or(inputs.value("thread_number", Json()), 2);
  out.max_paths = positive_int_or(inputs.value("max_paths", Json()), 20);
  const Json mode = first({"timing_mode", "preparation_mode"});
  out.timing_mode = jc::truthy(mode) ? jc::to_str(mode) : "model_only";
  return out;
}

std::vector<GlobalPlaceStageConfig> parse_stages(const Params& params) {
  std::vector<GlobalPlaceStageConfig> stages;
  const Json raw = params.get("global_place_stages");
  if (!raw.is_array() || raw.empty()) {
    stages.push_back(GlobalPlaceStageConfig{});
    return stages;
  }
  for (const auto& item : raw) {
    if (!item.is_object()) continue;
    GlobalPlaceStageConfig st;
    if (item.contains("num_bins_x") && jc::to_float(item["num_bins_x"])) {
      st.num_bins_x = static_cast<int32_t>(*jc::to_float(item["num_bins_x"]));
    }
    if (item.contains("num_bins_y") && jc::to_float(item["num_bins_y"])) {
      st.num_bins_y = static_cast<int32_t>(*jc::to_float(item["num_bins_y"]));
    }
    if (item.contains("iteration") && jc::to_float(item["iteration"])) {
      st.iteration = static_cast<int64_t>(*jc::to_float(item["iteration"]));
    }
    if (item.contains("learning_rate") && jc::to_float(item["learning_rate"])) {
      st.learning_rate = *jc::to_float(item["learning_rate"]);
    }
    if (item.contains("learning_rate_decay") && jc::to_float(item["learning_rate_decay"])) {
      st.learning_rate_decay = *jc::to_float(item["learning_rate_decay"]);
    }
    if (item.contains("wirelength") && !item["wirelength"].is_null()) {
      st.wirelength = jc::to_str(item["wirelength"]);
    }
    if (item.contains("optimizer") && !item["optimizer"].is_null()) {
      st.optimizer = jc::strip_lower(jc::to_str(item["optimizer"]));
    }
    if (item.contains("Llambda_density_weight_iteration") && jc::to_float(item["Llambda_density_weight_iteration"])) {
      st.Llambda_density_weight_iteration =
          static_cast<int64_t>(*jc::to_float(item["Llambda_density_weight_iteration"]));
    }
    if (item.contains("Lsub_iteration") && jc::to_float(item["Lsub_iteration"])) {
      st.Lsub_iteration = static_cast<int64_t>(*jc::to_float(item["Lsub_iteration"]));
    }
    if (item.contains("routability_Lsub_iteration") && jc::to_float(item["routability_Lsub_iteration"])) {
      st.routability_Lsub_iteration = static_cast<int64_t>(*jc::to_float(item["routability_Lsub_iteration"]));
    }
    stages.push_back(std::move(st));
  }
  if (stages.empty()) stages.push_back(GlobalPlaceStageConfig{});
  return stages;
}

TimingCoefficientPolicy parse_timing_opt_coefficients(const Params& params) {
  const Json default_policy = {{"mode", "fixed"}, {"wns", 500.0}, {"tns", 5.0}, {"cap", 1.0}, {"slew", 1.0}};
  const Json normalized = normalize_timing_opt_coefficients(params.get("timing_opt_coefficients", default_policy));
  TimingCoefficientPolicy out;
  out.mode = parse_coefficient_policy_mode(jc::to_str(normalized["mode"]));
  out.wns = normalized.contains("wns") ? std::optional<double>(normalized["wns"].get<double>()) : std::nullopt;
  out.tns = normalized.contains("tns") ? std::optional<double>(normalized["tns"].get<double>()) : std::nullopt;
  out.slew = normalized.contains("slew") ? std::optional<double>(normalized["slew"].get<double>()) : std::nullopt;
  out.cap = normalized.contains("cap") ? std::optional<double>(normalized["cap"].get<double>()) : std::nullopt;
  out.hold_wns =
      normalized.contains("hold_wns") ? std::optional<double>(normalized["hold_wns"].get<double>()) : std::nullopt;
  out.hold_tns =
      normalized.contains("hold_tns") ? std::optional<double>(normalized["hold_tns"].get<double>()) : std::nullopt;
  return out;
}

double parse_nonneg_coeff(const Json& mapping, const char* name, double fallback, const char* prefix) {
  if (!mapping.contains(name)) return fallback;
  const auto& raw = mapping[name];
  const auto number = raw.is_boolean() ? std::nullopt : jc::to_float(raw);
  if (!number || !std::isfinite(*number) || *number < 0.0) {
    throw std::invalid_argument(std::string(prefix) + " coefficient " + name + " must be a finite non-negative number");
  }
  return *number;
}

std::optional<std::vector<DiffSizingPhaseConfig>> parse_diff_sizing_flows(const Params& params) {
  if (!params.has("diff_sizing_optimization_flows")) return std::nullopt;
  const Json flows = params.get("diff_sizing_optimization_flows");
  if (flows.is_null()) return std::nullopt;
  if (!flows.is_array() || flows.empty()) {
    throw std::invalid_argument("diff_sizing_optimization_flows must be a non-empty list");
  }
  std::vector<DiffSizingPhaseConfig> phases;
  phases.reserve(flows.size());
  for (std::size_t i = 0; i < flows.size(); ++i) {
    const auto& item = flows[i];
    if (!item.is_array() || item.size() != 4) {
      throw std::invalid_argument("diff_sizing_optimization_flows[" + std::to_string(i)
                                  + "] must be [action, rounds, [wns, tns, slew, cap], selection_percent]");
    }
    DiffSizingPhaseConfig spec;
    spec.action = jc::strip_lower(jc::to_str(item[0]));
    if (spec.action != "quad" && spec.action != "up" && spec.action != "down" && spec.action != "vt"
        && spec.action != "vt_fast" && spec.action != "vt_slow") {
      throw std::invalid_argument("unsupported diff_sizing action: " + jc::repr(item[0]));
    }
    if (!item[1].is_number_integer() || item[1].get<int64_t>() <= 0) {
      throw std::invalid_argument("diff_sizing phase rounds must be a positive integer");
    }
    spec.rounds = item[1].get<int64_t>();
    Json mapping = item[2];
    if (mapping.is_array()) {
      if (mapping.size() != 4) throw std::invalid_argument("coefficients must contain [wns, tns, slew, cap]");
      mapping = {{"wns", mapping[0]}, {"tns", mapping[1]}, {"slew", mapping[2]}, {"cap", mapping[3]}};
    }
    if (!mapping.is_object()) {
      throw std::invalid_argument("coefficients must be a mapping or [wns, tns, slew, cap] list");
    }
    spec.wns = parse_nonneg_coeff(mapping, "wns", 500.0, "diff_sizing");
    spec.tns = parse_nonneg_coeff(mapping, "tns", 5.0, "diff_sizing");
    spec.slew = parse_nonneg_coeff(mapping, "slew", 1.0, "diff_sizing");
    spec.cap = parse_nonneg_coeff(mapping, "cap", 1.0, "diff_sizing");
    spec.hold_wns = parse_nonneg_coeff(mapping, "hold_wns", 0.0, "diff_sizing");
    spec.hold_tns = parse_nonneg_coeff(mapping, "hold_tns", 0.0, "diff_sizing");
    const auto percent = item[3].is_boolean() ? std::nullopt : jc::to_float(item[3]);
    if (!percent || !std::isfinite(*percent) || !(0.0 < *percent && *percent <= 100.0)) {
      throw std::invalid_argument("diff_sizing phase selection_percent must be in (0, 100]");
    }
    spec.selection_percent = *percent;
    phases.push_back(std::move(spec));
  }
  return phases;
}

std::optional<std::vector<DiffOptPhaseConfig>> parse_diff_opt_flows(const Params& params) {
  if (!params.has("diff_optimization_flows")) return std::nullopt;
  const Json configured = params.get("diff_optimization_flows");
  if (configured.is_null()) return std::nullopt;
  if (!configured.is_array() || configured.empty()) {
    throw std::invalid_argument("diff_optimization_flows must be a non-empty list");
  }
  std::vector<DiffOptPhaseConfig> phases;
  phases.reserve(configured.size());
  for (std::size_t i = 0; i < configured.size(); ++i) {
    const auto& value = configured[i];
    if (!value.is_array() || value.size() != 3) {
      throw std::invalid_argument("diff_optimization_flows[" + std::to_string(i)
                                  + "] must be [action, steps, coefficients]");
    }
    DiffOptPhaseConfig phase;
    phase.action = jc::strip_lower(jc::to_str(value[0]));
    if (phase.action != "sz" && phase.action != "bf") {
      throw std::invalid_argument("unsupported diff_opt action: " + phase.action);
    }
    if (!value[1].is_number_integer() || value[1].get<int64_t>() <= 0) {
      throw std::invalid_argument("diff_opt phase steps must be a positive integer");
    }
    phase.steps = value[1].get<int64_t>();
    Json coefficients = value[2];
    if (coefficients.is_array()) {
      if (coefficients.size() != 4) {
        throw std::invalid_argument("diff_opt phase coefficients must contain [wns, tns, slew, cap]");
      }
      coefficients =
          Json{{"wns", coefficients[0]}, {"tns", coefficients[1]}, {"slew", coefficients[2]}, {"cap", coefficients[3]}};
    }
    if (!coefficients.is_object()) {
      throw std::invalid_argument("diff_opt phase coefficients must be a mapping or [wns, tns, slew, cap] list");
    }
    phase.wns = parse_nonneg_coeff(coefficients, "wns", phase.wns, "diff_opt");
    phase.tns = parse_nonneg_coeff(coefficients, "tns", phase.tns, "diff_opt");
    phase.slew = parse_nonneg_coeff(coefficients, "slew", phase.slew, "diff_opt");
    phase.cap = parse_nonneg_coeff(coefficients, "cap", phase.cap, "diff_opt");
    phase.hold_wns = parse_nonneg_coeff(coefficients, "hold_wns", 0.0, "diff_opt");
    phase.hold_tns = parse_nonneg_coeff(coefficients, "hold_tns", 0.0, "diff_opt");
    if (phase.wns == 0.0 && phase.tns == 0.0 && phase.slew == 0.0 && phase.cap == 0.0 && phase.hold_wns == 0.0
        && phase.hold_tns == 0.0) {
      throw std::invalid_argument("diff_opt phase coefficients must contain a positive term");
    }
    phases.push_back(std::move(phase));
  }
  return phases;
}

RepairBufferingOverrides parse_repair_overrides(const Params& params) {
  RepairBufferingOverrides ov;
  const Json config = params.get("repair_buffering_config", Json::object());
  if (!config.is_object()) return ov;
  if (config.contains("max_fanout")) ov.max_fanout = config.at("max_fanout").get<int>();
  if (config.contains("cap_margin")) ov.cap_margin = config.at("cap_margin").get<double>();
  if (config.contains("slew_margin")) ov.slew_margin = config.at("slew_margin").get<double>();
  if (config.contains("max_wire_length")) ov.max_wire_length = config.at("max_wire_length").get<double>();
  if (config.contains("steiner_provider")) ov.steiner_provider = jc::to_str(config.at("steiner_provider"));
  if (config.contains("use_pin_offset")) ov.use_pin_offset = jc::truthy(config.at("use_pin_offset"));
  if (config.contains("repair_design_max_transition_load")) {
    ov.repair_design_max_transition_load = jc::truthy(config.at("repair_design_max_transition_load"));
  }
  if (config.contains("repair_design_global_target_load_resize")) {
    ov.repair_design_global_target_load_resize = jc::truthy(config.at("repair_design_global_target_load_resize"));
  } else if (config.contains("repair_design_resize_to_target_slew")) {
    ov.repair_design_global_target_load_resize = jc::truthy(config.at("repair_design_resize_to_target_slew"));
  }
  if (config.contains("r_unit")) ov.r_unit = config.at("r_unit").get<double>();
  if (config.contains("c_unit")) ov.c_unit = config.at("c_unit").get<double>();
  if (config.contains("setup_margin_ns")) {
    ov.setup_margin_ns = config.at("setup_margin_ns").get<double>();
    if (!std::isfinite(*ov.setup_margin_ns) || *ov.setup_margin_ns < 0.0) {
      throw std::invalid_argument("repair_timing requires finite setup_margin_ns >= 0");
    }
  } else if (config.contains("setup_margin")) {
    ov.setup_margin_ns = config.at("setup_margin").get<double>();
    if (!std::isfinite(*ov.setup_margin_ns) || *ov.setup_margin_ns < 0.0) {
      throw std::invalid_argument("repair_timing requires finite setup_margin >= 0");
    }
  }
  if (config.contains("commit_verify_chunk")) {
    ov.commit_verify_chunk = config.at("commit_verify_chunk").get<int>();
    if (*ov.commit_verify_chunk < 0) throw std::invalid_argument("repair_timing requires commit_verify_chunk >= 0");
  }
  if (config.contains("python_timing_candidate_top_k")) {
    ov.python_timing_candidate_top_k = config.at("python_timing_candidate_top_k").get<int>();
    if (*ov.python_timing_candidate_top_k < 1) {
      throw std::invalid_argument("python_timing_candidate_top_k must be a positive integer");
    }
  }
  if (config.contains("commit_verify_wns_margin_ps")) {
    ov.commit_verify_wns_margin_ps = config.at("commit_verify_wns_margin_ps").get<double>();
  }
  if (config.contains("commit_verify_tns_margin_ps")) {
    ov.commit_verify_tns_margin_ps = config.at("commit_verify_tns_margin_ps").get<double>();
  }
  if (config.contains("max_buffers")) ov.max_buffers = config.at("max_buffers").get<int>();
  if (config.contains("max_buffer_fraction")) ov.max_buffer_fraction = config.at("max_buffer_fraction").get<double>();
  if (config.contains("buffer_set")) ov.buffer_set = jc::to_str(config.at("buffer_set"));
  if (config.contains("resize_drivers")) ov.resize_drivers = jc::truthy(config.at("resize_drivers"));
  if (config.contains("allow_decreasing_slack")) {
    ov.allow_decreasing_slack = jc::truthy(config.at("allow_decreasing_slack"));
  }
  if (config.contains("decreasing_slack_max_passes")) {
    ov.decreasing_slack_max_passes = config.at("decreasing_slack_max_passes").get<int>();
  }
  if (config.contains("openroad_journal_keep_nonimproving")) {
    ov.openroad_journal_keep_nonimproving = jc::truthy(config.at("openroad_journal_keep_nonimproving"));
  }
  if (config.contains("enforce_timing_buffer_move_fanout")) {
    ov.enforce_timing_buffer_move_fanout = jc::truthy(config.at("enforce_timing_buffer_move_fanout"));
  }
  if (config.contains("timing_max_fanout")) ov.timing_max_fanout = config.at("timing_max_fanout").get<int>();
  if (config.contains("use_downstream_slew_delay_bonus")) {
    ov.use_downstream_slew_delay_bonus = jc::truthy(config.at("use_downstream_slew_delay_bonus"));
  }
  if (config.contains("native_tree_queue")) ov.native_tree_queue = jc::truthy(config.at("native_tree_queue"));
  if (config.contains("native_tree_per_driver")) {
    ov.native_tree_per_driver = jc::truthy(config.at("native_tree_per_driver"));
  }
  if (config.contains("native_tree_branch_queue")) {
    ov.native_tree_branch_queue = jc::truthy(config.at("native_tree_branch_queue"));
  }
  if (config.contains("native_tree_round_robin")) {
    ov.native_tree_round_robin = jc::truthy(config.at("native_tree_round_robin"));
  }
  if (config.contains("native_tree_round_robin_endpoint_window")) {
    ov.native_tree_round_robin_endpoint_window = config.at("native_tree_round_robin_endpoint_window").get<int>();
  }
  if (config.contains("native_tree_round_robin_endpoint_quantum")) {
    ov.native_tree_round_robin_endpoint_quantum = config.at("native_tree_round_robin_endpoint_quantum").get<int>();
  }
  if (config.contains("native_tree_max_attempts_per_endpoint")) {
    ov.native_tree_max_attempts_per_endpoint = config.at("native_tree_max_attempts_per_endpoint").get<int>();
  }
  if (config.contains("native_tree_candidate_variants")) {
    ov.native_tree_candidate_variants = config.at("native_tree_candidate_variants").get<int>();
  }
  if (config.contains("native_tree_branch_candidate_variants")) {
    ov.native_tree_branch_candidate_variants = config.at("native_tree_branch_candidate_variants").get<int>();
  }
  if (config.contains("native_tree_branch_global_acceptance")) {
    ov.native_tree_branch_global_acceptance = jc::truthy(config.at("native_tree_branch_global_acceptance"));
  }
  return ov;
}

const Json& non_placement_overrides() {
  static const Json overrides = {{"place_io_engine", "ecc"},
                                 {"flow_kind", "placement"},
                                 {"placement_sizing_mode", "place_only"},
                                 {"sizing_parameterization", "logits"},
                                 {"diff_timing_driven_placement", 0},
                                 {"differentiable_timing_obj", 0},
                                 {"with_sta", 0},
                                 {"timing_rc_mode", "placement"},
                                 {"timing_opt_flag", 0},
                                 {"timing_eval_flag", 0},
                                 {"enable_net_weighting", 0},
                                 {"pin2pin_net_weighting", 0},
                                 {"timing_opt_enabled", 0},
                                 {"inflation_s5b1_enabled", 0},
                                 {"routability_opt_flag", 0},
                                 {"l_shape_routability_flag", 0},
                                 {"adjust_gpugr_area_flag", 0},
                                 {"fast_egr_l_shape_flag", 0},
                                 {"fast_egr_area_adjust_flag", 0},
                                 {"gpugr_final_eval_flag", 0},
                                 {"buffering_continuous_relaxed_optimization", false},
                                 {"buffering_segment_count_tns_gradient", false},
                                 {"buffering_segment_strategy", "continuous"},
                                 {"buffering_candidate_strategy", "continuous"},
                                 {"joint_segment_virtual_density_enabled", 0}};
  return overrides;
}

}  // namespace

PlaceOptConfig parse_placeopt_config(const Params& params) {
  PlaceOptConfig cfg;

  // 1. IoConfig
  cfg.io.place_io_engine = parse_place_io_engine(get_str(params, "place_io_engine", "ecc"));
  cfg.io.dtype = get_nonempty_str(params, "dtype", "float32");
  cfg.io.def_input = get_str(params, "def_input", "");
  cfg.io.verilog_input = get_str(params, "verilog_input", "");
  cfg.io.aux_input = get_str(params, "aux_input", "");
  cfg.io.route_info_input = get_str(params, "route_info_input", "default");
  cfg.io.spef_input = jc::strip(get_str(params, "spef_input", ""));
  if (params.has("lef_input") && params.get("lef_input").is_array()) {
    for (const auto& item : params.get("lef_input")) {
      const auto s = jc::strip(jc::to_str(item));
      if (!s.empty()) cfg.io.lef_input.push_back(s);
    }
  }
  cfg.io.result_dir = get_str(params, "result_dir", "");
  cfg.io.base_design_name = get_nonempty_str(params, "base_design_name", "design");
  cfg.io.design_inputs = parse_design_inputs(params);

  // 2. DeviceConfig
  cfg.device.gpu = params.enabled("gpu", false);
  cfg.device.gpu_id = std::max<int64_t>(0, get_i64(params, "gpu_id", 0));
  cfg.device.num_threads = std::max(1, static_cast<int>(get_double(params, "num_threads", 8.0)));
  cfg.device.random_seed = static_cast<uint64_t>(get_double(params, "random_seed", 3000.0));
  cfg.device.deterministic_flag = params.enabled("deterministic_flag", true);

  // 3. GeometryRuntimeConfig
  cfg.geometry.scale_factor = get_double(params, "scale_factor", 1.0);
  if (params.has("shift_factor") && params.get("shift_factor").is_array()) {
    const auto& sf = params.get("shift_factor");
    if (sf.size() > 0 && jc::to_float(sf[0])) cfg.geometry.shift_factor[0] = *jc::to_float(sf[0]);
    if (sf.size() > 1 && jc::to_float(sf[1])) cfg.geometry.shift_factor[1] = *jc::to_float(sf[1]);
  }
  cfg.geometry.bndry_padding_x = get_double(params, "bndry_padding_x", 0.0);
  cfg.geometry.bndry_padding_y = get_double(params, "bndry_padding_y", 0.0);
  cfg.geometry.cell_padding_x = get_double(params, "cell_padding_x", 0.0);
  cfg.geometry.cell_padding_sites = std::max<int64_t>(0, get_i64(params, "cell_padding_sites", 0));
  cfg.geometry.single_side_cell_padding_flag = get_strict_flag(params, "single_side_cell_padding_flag", false);
  cfg.geometry.macro_halo_x = get_double(params, "macro_halo_x", 0.0);
  cfg.geometry.macro_halo_y = get_double(params, "macro_halo_y", 0.0);
  cfg.geometry.macro_pin_halo_x = get_double(params, "macro_pin_halo_x", 0.0);
  cfg.geometry.macro_pin_halo_y = get_double(params, "macro_pin_halo_y", 0.0);
  cfg.geometry.target_density = get_double(params, "target_density", 0.85);
  cfg.geometry.num_bins_x = static_cast<int32_t>(get_double(params, "num_bins_x", 256.0));
  cfg.geometry.num_bins_y = static_cast<int32_t>(get_double(params, "num_bins_y", 256.0));
  cfg.geometry.auto_adjust_bins = get_bool_like(params, "auto_adjust_bins", true);
  cfg.geometry.enhanced_auto_adjust_bins = get_bool_like(params, "enhanced_auto_adjust_bins", false);
  cfg.geometry.enable_fillers = params.enabled("enable_fillers", false);
  cfg.geometry.pin_density = get_double(params, "pin_density", -1.0);
  cfg.geometry.unit_pin_capacity = get_double(params, "unit_pin_capacity", 0.058);
  cfg.geometry.ignore_net_degree = get_double(params, "ignore_net_degree", 1000000.0);
  cfg.geometry.ignore_net_weight = get_double(params, "ignore_net_weight", 1.0);
  cfg.geometry.max_net_weight = get_double(params, "max_net_weight", std::numeric_limits<double>::infinity());
  cfg.geometry.zero_clock_net_weight_flag = params.enabled("zero_clock_net_weight_flag", false);
  cfg.geometry.risa_weights = params.has("risa_weights") && jc::equal(params.get("risa_weights"), 1);
  cfg.geometry.overflow_reference_mode = jc::strip_lower(get_nonempty_str(params, "overflow_reference_mode", "initial"));
  cfg.geometry.init_loc_perc_x = get_double(params, "init_loc_perc_x", 0.5);
  cfg.geometry.init_loc_perc_y = get_double(params, "init_loc_perc_y", 0.5);
  cfg.geometry.random_center_init_flag = params.enabled("random_center_init_flag", true);

  // 4. GlobalPlaceConfig
  if (params.has("flow_kind") && jc::truthy(params.get("flow_kind"))) {
    cfg.gp.flow_kind = flows::parseFlowKind(jc::strip_lower(jc::to_str(params.get("flow_kind"))));
  } else {
    cfg.gp.flow_kind = flows::infer_flow_kind(params);
  }
  cfg.gp.global_place_flag = params.enabled("global_place_flag", true);
  cfg.gp.macro_only = params.enabled("macro_only", false);
  cfg.gp.macro_place_flag = params.enabled("macro_place_flag", false);
  cfg.gp.macro_overlap_flag = params.enabled("macro_overlap_flag", false);
  cfg.gp.two_stage_flag = params.enabled("two_stage_flag", false);
  cfg.gp.two_stage_density_scaler = get_double(params, "two_stage_density_scaler", 1000.0);
  cfg.gp.legalize_flag = params.enabled("legalize_flag", true);
  cfg.gp.skip_legalize_if_legal_flag = params.enabled("skip_legalize_if_legal_flag", false);
  cfg.gp.detailed_place_flag = params.enabled("detailed_place_flag", true);
  cfg.gp.detailed_place_iters = std::max<int64_t>(1, get_i64(params, "detailed_place_iters", 1));
  cfg.gp.detailed_place_with_padding_flag = get_strict_flag(params, "detailed_place_with_padding_flag", false);
  cfg.gp.detailed_place_timing_weight_flag = params.enabled("detailed_place_timing_weight_flag", true);
  cfg.gp.detailed_place_timing_weight_mode =
      parse_dp_timing_weight_mode(get_nonempty_str(params, "detailed_place_timing_weight_mode", "star_tdp"));
  cfg.gp.detailed_place_net_weight_max = get_double(params, "detailed_place_net_weight_max", 4.0);
  cfg.gp.detailed_place_net_weight_exponent = get_double(params, "detailed_place_net_weight_exponent", 2.0);
  cfg.gp.detailed_place_net_weight_slack_margin_ratio =
      get_double(params, "detailed_place_net_weight_slack_margin_ratio", 0.05);
  cfg.gp.detailed_place_critical_max_disp_rows = get_double(params, "detailed_place_critical_max_disp_rows", -1.0);
  cfg.gp.detailed_place_sequential_max_disp_rows = get_double(params, "detailed_place_sequential_max_disp_rows", 14.0);
  cfg.gp.detailed_place_lock_clock_tree_flag = params.enabled("detailed_place_lock_clock_tree_flag", true);
  if (params.has("detailed_place_zero_clock_net_weight_flag")
      && !params.get("detailed_place_zero_clock_net_weight_flag").is_null()) {
    cfg.gp.detailed_place_zero_clock_net_weight_flag =
        params.enabled("detailed_place_zero_clock_net_weight_flag", true);
  } else {
    cfg.gp.detailed_place_zero_clock_net_weight_flag = true;
  }
  cfg.gp.detailed_place_engine = get_str(params, "detailed_place_engine", "");
  cfg.gp.evaluate_pl = params.enabled("evaluate_pl", false);
  cfg.gp.plot_flag = params.enabled("plot_flag", false);
  cfg.gp.plot_interval = get_i64(params, "plot_interval", 100);
  cfg.gp.gp_noise_ratio = get_double(params, "gp_noise_ratio", 0.0);
  cfg.gp.density_weight = get_double(params, "density_weight", 8e-5);
  cfg.gp.gamma = get_double(params, "gamma", 4.0);
  cfg.gp.stop_overflow = get_double(params, "stop_overflow", 0.1);
  cfg.gp.coarse_gp_only_flag = params.enabled("coarse_gp_only_flag", false);
  cfg.gp.coarse_gp_stop_overflow = get_double(params, "coarse_gp_stop_overflow", 0.1);
  cfg.gp.placement_overflow_tolerance = get_double(params, "placement_overflow_tolerance", 0.0);
  cfg.gp.use_bb = params.enabled("use_bb", false);
  cfg.gp.placement_initial_learning_rate_max = get_opt_double(params, "placement_initial_learning_rate_max");
  cfg.gp.precond_pin_count_flag = params.enabled("precond_pin_count_flag", false);
  cfg.gp.replace_lower_pcof = get_double(params, "RePlAce_LOWER_PCOF", 0.95);
  cfg.gp.replace_upper_pcof = get_double(params, "RePlAce_UPPER_PCOF", 1.05);
  cfg.gp.replace_ref_hpwl = get_double(params, "RePlAce_ref_hpwl", 350000.0);
  cfg.gp.replace_skip_energy_flag = params.enabled("RePlAce_skip_energy_flag", false);
  cfg.gp.iopin_density_weight = get_double(params, "iopin_density_weight", 3.0);
  cfg.gp.m2_pg_rail_density_weight = get_double(params, "m2_pg_rail_density_weight", 1.0);
  cfg.gp.ieda_m2_pg_rail_blockage_flag = get_strict_flag(params, "ieda_m2_pg_rail_blockage_flag", false);
  cfg.gp.m2_pg_rail_legalization_blockage_flag = get_strict_flag(params, "m2_pg_rail_legalization_blockage_flag", false);
  cfg.gp.m2_pa_refine_flag = get_strict_flag(params, "m2_pa_refine_flag", false);
  cfg.gp.egr_padding_flag = params.enabled("egr_padding_flag", false);
  cfg.gp.post_legalization_adaptive_padding_flag = params.enabled("post_legalization_adaptive_padding_flag", false);
  cfg.gp.post_legalization_padding_rounds = get_i64(params, "post_legalization_padding_rounds", 1);
  cfg.gp.early_stop_patience = get_i64(params, "early_stop_patience", 0);
  cfg.gp.early_stop_restore_best = params.enabled("early_stop_restore_best", true);
  cfg.gp.early_stop_min_delta = get_double(params, "early_stop_min_delta", 0.0);
  cfg.gp.stages = parse_stages(params);

  // 5. RoutabilityConfig
  cfg.routability.routability_opt_flag = params.enabled("routability_opt_flag", false);
  cfg.routability.get_congestion_map = params.enabled("get_congestion_map", false);
  cfg.routability.adjust_gpugr_area_flag = params.enabled("adjust_gpugr_area_flag", false);
  cfg.routability.adjust_nctugr_area_flag = params.enabled("adjust_nctugr_area_flag", false);
  cfg.routability.adjust_rudy_area_flag = params.enabled("adjust_rudy_area_flag", false);
  cfg.routability.adjust_pin_area_flag = params.enabled("adjust_pin_area_flag", false);
  cfg.routability.modularity_inflation_flag = params.enabled("modularity_inflation_flag", false);
  cfg.routability.enhanced_inflation_flag = params.enabled("enhanced_inflation_flag", false);
  cfg.routability.enhanced_inflation_select_metric =
      jc::strip_lower(get_nonempty_str(params, "enhanced_inflation_select_metric", "overflow"));
  cfg.routability.gpugr_first_inflation_exit = params.enabled("gpugr_first_inflation_exit", false);
  cfg.routability.legalize_before_each_inflation_flag = get_bool_like(params, "legalize_before_each_inflation_flag", false);
  cfg.routability.max_num_area_adjust = get_i64(params, "max_num_area_adjust", 5);
  cfg.routability.inflation_min_interval = get_i64(params, "inflation_min_interval", 0);
  cfg.routability.node_area_adjust_overflow = get_double(params, "node_area_adjust_overflow", 0.15);
  cfg.routability.area_adjust_stop_ratio = get_double(params, "area_adjust_stop_ratio", 0.01);
  cfg.routability.route_area_adjust_stop_ratio = get_double(params, "route_area_adjust_stop_ratio", 0.01);
  cfg.routability.pin_area_adjust_stop_ratio = get_double(params, "pin_area_adjust_stop_ratio", 0.05);
  cfg.routability.max_route_opt_adjust_rate = get_double(params, "max_route_opt_adjust_rate", 2.0);
  cfg.routability.max_pin_opt_adjust_rate = get_double(params, "max_pin_opt_adjust_rate", 1.5);
  cfg.routability.route_opt_adjust_exponent = get_double(params, "route_opt_adjust_exponent", 2.0);
  cfg.routability.inflation_area_budget_ratio = get_double(params, "inflation_area_budget_ratio", 0.1);
  cfg.routability.inflation_sync_node_areas_flag = params.enabled("inflation_sync_node_areas_flag", true);
  cfg.routability.inflation_auto_activation_flag = params.enabled("inflation_auto_activation_flag", false);
  cfg.routability.inflation_density_weight_scale = get_double(params, "inflation_density_weight_scale", 0.1);
  cfg.routability.inflation_filler_consumption_mode = parse_filler_consumption_mode(
      get_nonempty_str(params, "inflation_filler_consumption_mode", "filler_first"));
  {
    const auto parseBinCount = [](const Json& raw, const char* key) -> int32_t {
      if (!jc::truthy(raw)) return 0;
      const auto parsed = jc::to_float(raw);
      if (!parsed || !std::isfinite(*parsed) || *parsed < 0.0 ||
          *parsed > static_cast<double>(std::numeric_limits<int32_t>::max())) {
        throw std::invalid_argument(std::string(key) + " must be a finite non-negative integer");
      }
      return static_cast<int32_t>(*parsed);
    };
    cfg.routability.route_num_bins_x = parseBinCount(params.get("route_num_bins_x", 512), "route_num_bins_x");
    cfg.routability.route_num_bins_y = parseBinCount(params.get("route_num_bins_y", 512), "route_num_bins_y");
  }
  cfg.routability.gpugr_backend = parse_gpugr_backend(get_nonempty_str(params, "gpugr_backend", "auto"));
  cfg.routability.gpugr_bottom_routing_layer = get_str(params, "gpugr_bottom_routing_layer", "");
  cfg.routability.gpugr_top_routing_layer = get_str(params, "gpugr_top_routing_layer", "");
  cfg.routability.gpugr_area_adjust_congestion_mode =
      parse_congestion_mode(get_nonempty_str(params, "gpugr_area_adjust_congestion_mode", "max_hv"));
  cfg.routability.gpugr_area_adjust_rrr_iters = static_cast<int>(get_i64(params, "gpugr_area_adjust_rrr_iters", 0));
  cfg.routability.gpugr_area_adjust_cpp_log_level =
      static_cast<int>(get_i64(params, "gpugr_area_adjust_cpp_log_level", 2));
  cfg.routability.gpugr_area_adjust_verbose_parser_log = params.enabled("gpugr_area_adjust_verbose_parser_log", false);
  cfg.routability.gpugr_area_adjust_skip_m1_route = params.enabled("gpugr_area_adjust_skip_m1_route", true);
  cfg.routability.gpugr_area_adjust_save_artifacts = params.enabled("gpugr_area_adjust_save_artifacts", false);
  cfg.routability.gpugr_area_adjust_keep_temp_def = params.enabled("gpugr_area_adjust_keep_temp_def", false);
  cfg.routability.gpugr_parser_cache_enable = params.enabled("gpugr_parser_cache_enable", true);
  cfg.routability.native_gpugr_flag = params.enabled("native_gpugr_flag", false);
  cfg.routability.native_gpugr_dgr_iters = std::max(1, static_cast<int>(get_i64(params, "native_gpugr_dgr_iters", 4)));
  cfg.routability.native_gpugr_dgr_temperature = get_double(params, "native_gpugr_dgr_temperature", 1.0);
  cfg.routability.native_gpugr_use_dgr_soft_weights = params.enabled("native_gpugr_use_dgr_soft_weights", false);
  cfg.routability.native_gpugr_inflation_lz_maze_flag = params.enabled("native_gpugr_inflation_lz_maze_flag", false);
  cfg.routability.native_gpugr_dgr_warm_iters =
      std::max(0, static_cast<int>(get_i64(params, "native_gpugr_dgr_warm_iters", 2)));
  cfg.routability.native_gpugr_maze_iters =
      std::max(0, static_cast<int>(get_i64(params, "native_gpugr_maze_iters", 2)));
  cfg.routability.native_gpugr_maze_sweeps =
      std::max(1, static_cast<int>(get_i64(params, "native_gpugr_maze_sweeps", 3)));
  cfg.routability.fast_egr_l_shape_flag = params.enabled("fast_egr_l_shape_flag", false);
  cfg.routability.fast_egr_area_adjust_flag = params.enabled("fast_egr_area_adjust_flag", false);
  cfg.routability.fast_egr_area_adjust_bbox_mode =
      jc::strip_lower(get_nonempty_str(params, "fast_egr_area_adjust_bbox_mode", "die"));
  cfg.routability.fast_egr_area_adjust_grid_mode =
      jc::strip_lower(get_nonempty_str(params, "fast_egr_area_adjust_grid_mode", "placement"));
  cfg.routability.fast_egr_bottom_routing_layer = get_str(params, "fast_egr_bottom_routing_layer", "");
  cfg.routability.fast_egr_top_routing_layer = get_str(params, "fast_egr_top_routing_layer", "");
  cfg.routability.fast_egr_mov_usage_weight = get_double(params, "fast_egr_mov_usage_weight", 1.0);
  cfg.routability.fast_egr_via_usage_weight = get_double(params, "fast_egr_via_usage_weight", 1.0);
  cfg.routability.fast_egr_clamp_initial_density = params.enabled("fast_egr_clamp_initial_density", true);
  cfg.routability.fast_egr_exact_track_clearance = params.enabled("fast_egr_exact_track_clearance", false);
  cfg.routability.fast_egr_area_adjust_exact_track_clearance =
      params.enabled("fast_egr_area_adjust_exact_track_clearance", true);

  // 6. LShapeConfig
  cfg.l_shape.l_shape_routability_flag = params.enabled("l_shape_routability_flag", false);
  cfg.l_shape.l_direction_use_gpugr = params.enabled("l_direction_use_gpugr", false);
  cfg.l_shape.l_shape_use_ggr_topology = params.enabled("l_shape_use_ggr_topology", false);
  cfg.l_shape.l_shape_capacity_al_enable = params.enabled("l_shape_capacity_al_enable", false);
  cfg.l_shape.l_shape_boundary_source_enable = params.enabled("l_shape_boundary_source_enable", false);
  cfg.l_shape.soft_l_assignment = params.enabled("soft_l_assignment", false);
  cfg.l_shape.l_shape_fast_mode = params.enabled("l_shape_fast_mode", false);
  cfg.l_shape.l_shape_prefix_kernel_flag = params.enabled("l_shape_prefix_kernel_flag", true);
  cfg.l_shape.l_shape_midpoint_anchor_flag = static_cast<int>(get_i64(params, "l_shape_midpoint_anchor_flag", 1));
  {
    const auto raw_lg = params.get("l_shape_length_grad_flag", 0);
    if (raw_lg.is_boolean()) {
      cfg.l_shape.l_shape_length_grad_flag = raw_lg.get<bool>() ? 1 : 0;
    } else {
      cfg.l_shape.l_shape_length_grad_flag = static_cast<int>(get_i64(params, "l_shape_length_grad_flag", 0));
    }
  }
  cfg.l_shape.l_shape_physical_calibration_flag = params.enabled("l_shape_physical_calibration_flag", true);
  cfg.l_shape.l_shape_al_update_interval = std::max<int64_t>(1, get_i64(params, "l_shape_al_update_interval", 5));
  cfg.l_shape.l_shape_dynamic_ggr_trigger_flag = params.enabled("l_shape_dynamic_ggr_trigger_flag", false);
  cfg.l_shape.l_shape_auto_activation_flag = params.enabled("l_shape_auto_activation_flag", false);
  cfg.l_shape.l_shape_inflation_recovery_gate_flag = params.enabled("l_shape_inflation_recovery_gate_flag", false);
  cfg.l_shape.l_shape_gradient_mode = get_nonempty_str(params, "l_shape_gradient_mode", "translation");
  cfg.l_shape.l_shape_grad_target_ratio = get_double(params, "l_shape_grad_target_ratio", 0.2);
  cfg.l_shape.l_shape_grad_target_ratio_min = get_double(params, "l_shape_grad_target_ratio_min", 0.05);
  cfg.l_shape.l_shape_grad_target_ratio_max = get_double(params, "l_shape_grad_target_ratio_max", 0.2);
  cfg.l_shape.l_shape_overflow_threshold = get_double(params, "l_shape_overflow_threshold", 0.2);
  cfg.l_shape.l_shape_overflow_update_flag = params.enabled("l_shape_overflow_update_flag", true);
  cfg.l_shape.l_shape_overflow_ema_beta = get_double(params, "l_shape_overflow_ema_beta", 0.8);
  cfg.l_shape.l_shape_overflow_deadband = get_double(params, "l_shape_overflow_deadband", 1e-4);
  cfg.l_shape.l_shape_overflow_update_k = get_double(params, "l_shape_overflow_update_k", 2.0);
  cfg.l_shape.l_shape_update_interval = get_i64(params, "l_shape_update_interval", 30);
  cfg.l_shape.l_shape_keep_during_inflation = params.enabled("l_shape_keep_during_inflation", false);
  cfg.l_shape.l_shape_auto_disable_flag = params.enabled("l_shape_auto_disable_flag", false);
  cfg.l_shape.l_shape_plot_flag = params.enabled("l_shape_plot_flag", false);
  cfg.l_shape.l_shape_profile_flag = params.enabled("l_shape_profile_flag", false);
  cfg.l_shape.l_shape_collect_edge_geometry_stats = params.enabled("l_shape_collect_edge_geometry_stats", false);
  cfg.l_shape.l_shape_weight_momentum = get_double(params, "l_shape_weight_momentum", 0.1);
  cfg.l_shape.l_shape_weight_min = get_double(params, "l_shape_weight_min", 1e-12);
  cfg.l_shape.l_shape_weight_max = get_double(params, "l_shape_weight_max", 1.0);
  cfg.l_shape.l_shape_weight_max_multiplier = get_double(params, "l_shape_weight_max_multiplier", 10.0);
  cfg.l_shape.l_shape_filler_reverse_force = get_double(params, "l_shape_filler_reverse_force", 0.0);
  cfg.l_shape.l_shape_filler_pseudo_wire_ratio = get_double(params, "l_shape_filler_pseudo_wire_ratio", 0.0);
  cfg.l_shape.gpugr_l_direction_rrr_iters = static_cast<int>(get_i64(params, "gpugr_l_direction_rrr_iters", 0));
  cfg.l_shape.gpugr_l_direction_save_artifacts = params.enabled("gpugr_l_direction_save_artifacts", false);

  // 7. TimingConfig
  cfg.timing.with_sta = params.enabled("with_sta", false);
  cfg.timing.timing_opt_flag = params.enabled("timing_opt_flag", false);
  cfg.timing.timing_eval_flag = params.enabled("timing_eval_flag", false);
  cfg.timing.timing_rc_mode = parse_timing_rc_mode(get_nonempty_str(params, "timing_rc_mode", "placement"));
  cfg.timing.spef_coupling_cap_scale = get_double(params, "spef_coupling_cap_scale", 1.0);
  cfg.timing.spef_reconcile_lumped_cap = params.enabled("spef_reconcile_lumped_cap", false);
  cfg.timing.gr_sizing_rrr_iters = static_cast<int>(get_i64(params, "gr_sizing_rrr_iters", 0));
  cfg.timing.diff_timing_driven_placement = params.enabled("diff_timing_driven_placement", true);
  cfg.timing.differentiable_timing_obj = params.enabled("differentiable_timing_obj", false);
  cfg.timing.timing_placement_carrier =
      parse_timing_carrier_mode(get_nonempty_str(params, "timing_placement_carrier", "star_pin_pair"));
  cfg.timing.timing_objective_lane =
      parse_timing_objective_lane(get_nonempty_str(params, "timing_objective_lane", "timing_only"));
  cfg.timing.timing_surrogate_mode =
      parse_surrogate_mode(get_nonempty_str(params, "timing_surrogate_mode", "lut_only"));
  cfg.timing.timing_keep_during_inflation = params.enabled("timing_keep_during_inflation", false);
  cfg.timing.timing_propagation_device =
      parse_timing_device_mode(get_nonempty_str(params, "timing_propagation_device", "inherit"));
  cfg.timing.timing_propagation_parity_check = params.enabled("timing_propagation_parity_check", false);
  cfg.timing.timing_propagation_profile = params.enabled("timing_propagation_profile", false);
  cfg.timing.timing_obj_profile = params.enabled("timing_obj_profile", false);
  cfg.timing.export_pin_violation_csv = params.enabled("export_pin_violation_csv", false);
  cfg.timing.production_fast_loop = params.enabled("production_fast_loop", false);
  cfg.timing.timing_aggregation_mode =
      parse_aggregation_mode(get_nonempty_str(params, "timing_aggregation_mode", "smooth"));
  cfg.timing.timing_aggregation_tau_ps = get_double(params, "timing_aggregation_tau_ps", 2.0);
  cfg.timing.timing_metric_scope =
      parse_metric_scope(get_nonempty_str(params, "timing_metric_scope", "setup_plus_recovery"));
  cfg.timing.timing_lut_2d_native_op = get_nonempty_str(params, "timing_lut_2d_native_op", "auto");
  cfg.timing.timing_wns_coeff = get_double(params, "timing_wns_coeff", 0.01);
  cfg.timing.timing_tns_coeff = get_double(params, "timing_tns_coeff", 0.0001);
  cfg.timing.timing_slew_weight = get_double(params, "timing_slew_weight", 1.0);
  cfg.timing.timing_cap_weight = get_double(params, "timing_cap_weight", 1.0);
  cfg.timing.timing_leakage_weight = get_double(params, "timing_leakage_weight", 0.0);
  cfg.timing.timing_coeff_growth_factor = get_double(params, "timing_coeff_growth_factor", cfg.timing.timing_coeff_growth_factor);
  cfg.timing.timing_grad_balance_target_ratio = get_double(params, "timing_grad_balance_target_ratio", 0.01);
  cfg.timing.timing_grad_balance_weight = get_opt_double(params, "timing_grad_balance_weight");
  cfg.timing.timing_grad_balance_reset_on_restart = params.enabled("timing_grad_balance_reset_on_restart", true);
  {
    const Json ri = params.get("timing_topology_refresh_interval", 10);
    if (!jc::truthy(ri)) {
      cfg.timing.timing_topology_refresh_interval = 0;
    } else {
      cfg.timing.timing_topology_refresh_interval =
          get_strict_integer(ri, "timing_topology_refresh_interval must be an integer");
    }
  }
  cfg.timing.timing_topology_enable_overflow_threshold =
      get_double(params, "timing_topology_enable_overflow_threshold", 0.2);
  if (params.has("timing_artifact_write_interval") && !params.get("timing_artifact_write_interval").is_null()) {
    const Json v = params.get("timing_artifact_write_interval");
    cfg.timing.timing_artifact_write_interval =
        v.is_boolean() ? static_cast<int64_t>(v.get<bool>()) : get_i64(params, "timing_artifact_write_interval", 0);
  }
  cfg.timing.pin_violation_detail_interval = get_i64(params, "pin_violation_detail_interval", 0);
  cfg.timing.timing_hold_enabled = params.enabled("timing_hold_enabled", false);
  cfg.timing.timing_setup_margin_ns = get_double(params, "timing_setup_margin_ns", 0.0);
  if (!std::isfinite(cfg.timing.timing_setup_margin_ns) || cfg.timing.timing_setup_margin_ns < 0.0) {
    throw std::invalid_argument("timing_setup_margin_ns must be finite and nonnegative");
  }
  cfg.timing.timing_hold_margin_ns = get_double(params, "timing_hold_margin_ns", 0.0);
  if (params.has("timing_hold_coefficients") && params.get("timing_hold_coefficients").is_object()) {
    const auto& hc = params.get("timing_hold_coefficients");
    if (hc.contains("wns") && jc::to_float(hc["wns"])) cfg.timing.timing_hold_coefficients.wns = *jc::to_float(hc["wns"]);
    if (hc.contains("tns") && jc::to_float(hc["tns"])) cfg.timing.timing_hold_coefficients.tns = *jc::to_float(hc["tns"]);
  }
  cfg.timing.enable_net_weighting = params.enabled("enable_net_weighting", false);
  cfg.timing.pin2pin_net_weighting = params.enabled("pin2pin_net_weighting", false);
  cfg.timing.net_weighting_scheme = get_str(params, "net_weighting_scheme", "");
  if (params.has("net_weighting_npaths") && !params.get("net_weighting_npaths").is_null()) {
    const Json np = params.get("net_weighting_npaths");
    if (!jc::truthy(np)) {
      cfg.timing.net_weighting_npaths = 0.0;
    } else {
      const auto parsed = jc::to_float(np);
      if (!parsed || !std::isfinite(*parsed) || *parsed < 0.0) {
        throw std::invalid_argument("net_weighting_npaths must be a finite non-negative number");
      }
      cfg.timing.net_weighting_npaths = *parsed;
    }
  }
  cfg.timing.net_weighting_npaths_ratio =
      jc::truthy(params.get("net_weighting_npaths_ratio", 0.03))
          ? get_double(params, "net_weighting_npaths_ratio", 0.03)
          : 0.03;
  if (params.has("net_weighting_nendpoints") && jc::truthy(params.get("net_weighting_nendpoints"))) {
    cfg.timing.net_weighting_nendpoints =
        get_strict_integer(params.get("net_weighting_nendpoints"),
                           "net_weighting_nendpoints must be a non-negative integer");
    if (cfg.timing.net_weighting_nendpoints < 0) {
      throw std::invalid_argument("net_weighting_nendpoints must be a non-negative integer");
    }
  }
  cfg.timing.net_weighting_nendpoints_explicit = params.isExplicit("net_weighting_nendpoints");
  cfg.timing.net_weighting_update_interval = get_i64(params, "net_weighting_update_interval", 15);
  cfg.timing.momentum_decay_factor = get_double(params, "momentum_decay_factor", 0.5);
  cfg.timing.timing_gradient_net_weight_scale = get_double(params, "timing_gradient_net_weight_scale", 0.4);
  cfg.timing.timing_gradient_net_weight_max = get_double(params, "timing_gradient_net_weight_max", 2.0);
  cfg.timing.pin2pin_weight = get_double(params, "pin2pin_weight", 0.0005);
  cfg.timing.pin2pin_min_weight = get_double(params, "pin2pin_min_weight", 0.0);
  cfg.timing.pin2pin_max_weight = get_double(params, "pin2pin_max_weight", std::numeric_limits<double>::infinity());
  cfg.timing.pin2pin_accumulate_weight = get_double(params, "pin2pin_accumulate_weight", 0.0);
  cfg.timing.critical_endpoint_pruning_mode =
      parse_pruning_mode(get_nonempty_str(params, "critical_endpoint_pruning_mode", "off"));
  cfg.timing.critical_endpoint_top_k = get_i64(params, "critical_endpoint_top_k", 256);
  cfg.timing.critical_endpoint_refresh_interval = get_i64(params, "critical_endpoint_refresh_interval", 10);
  cfg.timing.critical_endpoint_hysteresis_interval = get_i64(params, "critical_endpoint_hysteresis_interval", 3);
  cfg.timing.critical_endpoint_full_refresh_interval = get_i64(params, "critical_endpoint_full_refresh_interval", 50);
  cfg.timing.critical_endpoint_slack_window_ps = get_double(params, "critical_endpoint_slack_window_ps", 100.0);

  // 8. CellModelConfig
  cfg.cell_model.cell_model_schema =
      get_nonempty_str(params, "cell_model_schema", "main_id_arc_offset_piecewise_linear");
  cfg.cell_model.piecewise_gradient_mode =
      get_nonempty_str(params, "piecewise_gradient_mode", "native_piecewise");
  cfg.cell_model.surrogate_cache_root = get_nonempty_str(params, "surrogate_cache_root", "");
  if (params.has("cell_model_forward_profile") && !params.get("cell_model_forward_profile").is_null()) {
    const Json p = params.get("cell_model_forward_profile");
    cfg.cell_model.cell_model_forward_profile = jc::truthy(p) ? jc::to_str(p) : std::string("0");
  }
  if (params.has("cell_model_lut_boundary_mode") && !params.get("cell_model_lut_boundary_mode").is_null()) {
    const std::string b = jc::strip(jc::to_str(params.get("cell_model_lut_boundary_mode")));
    if (!b.empty()) cfg.cell_model.cell_model_lut_boundary_mode = b;
  }
  cfg.cell_model.cell_modeling_num_threads = std::max(1, static_cast<int>(get_double(params, "cell_modeling_num_threads", 1.0)));

  // 9. SizingBufferingConfig
  cfg.discrete.placement_sizing_mode =
      parse_placement_sizing_mode(get_nonempty_str(params, "placement_sizing_mode", "place_only"));
  cfg.discrete.sizing_parameterization =
      parse_sizing_parameterization(get_nonempty_str(params, "sizing_parameterization", "logits"));
  cfg.discrete.continuous_size_dynamics_mode =
      jc::strip_lower(get_nonempty_str(params, "continuous_size_dynamics_mode", "none"));
  cfg.discrete.real_size_execution_mode =
      jc::strip_lower(get_nonempty_str(params, "real_size_execution_mode", "continuous_only"));
  cfg.discrete.real_size_learning_rate = get_double(params, "real_size_learning_rate", 0.1);
  cfg.discrete.real_size_warmup_steps = get_i64(params, "real_size_warmup_steps", 0);
  cfg.discrete.sizing_learning_rate = get_opt_double(params, "sizing_learning_rate");
  cfg.discrete.size_density_area_weight = get_double(params, "size_density_area_weight", 0.1);
  cfg.discrete.sizing_limit_profile = params.enabled("sizing_limit_profile", false);
  cfg.discrete.projection_resolver = get_nonempty_str(params, "projection_resolver", "argmin");
  cfg.discrete.projection_objective_profile = get_nonempty_str(params, "projection_objective_profile", "current");

  cfg.discrete.timing_opt_enabled = params.enabled("timing_opt_enabled", false);
  cfg.discrete.timing_opt_buffering_enabled = params.enabled("timing_opt_buffering_enabled", false);
  cfg.discrete.timing_opt_max_windows = get_i64(params, "timing_opt_max_windows", 5);
  cfg.discrete.timing_opt_sizing_rounds = get_i64(params, "timing_opt_sizing_rounds", 10);
  cfg.discrete.timing_opt_buffering_rounds = get_i64(params, "timing_opt_buffering_rounds", 3);
  if (params.has("timing_opt_overflow_milestones") && params.get("timing_opt_overflow_milestones").is_array()) {
    for (const auto& m : params.get("timing_opt_overflow_milestones")) {
      if (const auto val = jc::to_float(m)) cfg.discrete.timing_opt_overflow_milestones.push_back(*val);
    }
  }
  cfg.discrete.timing_opt_coefficients = parse_timing_opt_coefficients(params);

  cfg.discrete.s5b1_cone_opt_enabled = params.enabled("s5b1_cone_opt_enabled", false);
  cfg.discrete.s5b1_cone_opt_independent_topology_waves =
      params.enabled("s5b1_cone_opt_independent_topology_waves", false);
  cfg.discrete.s5b1_cone_opt_per_group_band = params.enabled("s5b1_cone_opt_per_group_band", false);
  cfg.discrete.s5b1_cone_opt_flow_ranking = params.enabled("s5b1_cone_opt_flow_ranking", false);
  cfg.discrete.s5b1_cone_opt_max_windows = get_i64(params, "s5b1_cone_opt_max_windows", 2);
  if (cfg.discrete.s5b1_cone_opt_max_windows < 1) {
    throw std::invalid_argument("s5b1_cone_opt_max_windows must be >= 1");
  }
  cfg.discrete.s5b1_cone_opt_area_reclaim = params.enabled("s5b1_cone_opt_area_reclaim", true);
  cfg.discrete.s5b1_cone_opt_drv_repair = params.enabled("s5b1_cone_opt_drv_repair", true);
  cfg.discrete.s5b1_cone_opt_deferred_midplace =
      params.enabled("s5b1_cone_opt_deferred_midplace", false);
  cfg.discrete.s5b1_cone_opt_full_vt_sweep =
      params.enabled("s5b1_cone_opt_full_vt_sweep", false);
  cfg.discrete.s5b1_cone_opt_allow_tree_rebuffer =
      params.enabled("s5b1_cone_opt_allow_tree_rebuffer", false);
  cfg.discrete.s5b1_cone_opt_max_buffer_fraction =
      get_double(params, "s5b1_cone_opt_max_buffer_fraction", 0.015);
  if (!std::isfinite(cfg.discrete.s5b1_cone_opt_max_buffer_fraction) ||
      cfg.discrete.s5b1_cone_opt_max_buffer_fraction < 0.0 ||
      cfg.discrete.s5b1_cone_opt_max_buffer_fraction > 1.0) {
    throw std::invalid_argument("s5b1_cone_opt_max_buffer_fraction must be in [0.0, 1.0]");
  }
  cfg.discrete.s5b1_cone_opt_area_budget_fraction =
      get_double(params, "s5b1_cone_opt_area_budget_fraction", 0.015);
  if (!std::isfinite(cfg.discrete.s5b1_cone_opt_area_budget_fraction) ||
      cfg.discrete.s5b1_cone_opt_area_budget_fraction < 0.0 ||
      cfg.discrete.s5b1_cone_opt_area_budget_fraction > 0.25) {
    throw std::invalid_argument("s5b1_cone_opt_area_budget_fraction must be in [0.0, 0.25]");
  }
  const int64_t cone_max_commits = get_i64(params, "s5b1_cone_opt_max_commits_per_phase", 64);
  if (cone_max_commits < 1) {
    throw std::invalid_argument("s5b1_cone_opt_max_commits_per_phase must be >= 1");
  }
  cfg.discrete.s5b1_cone_opt_max_commits_per_phase = static_cast<uint32_t>(cone_max_commits);
  cfg.discrete.s5b1_cone_opt_max_utilization =
      get_double(params, "s5b1_cone_opt_max_utilization", 0.94);
  if (!std::isfinite(cfg.discrete.s5b1_cone_opt_max_utilization) ||
      cfg.discrete.s5b1_cone_opt_max_utilization < 0.5 ||
      cfg.discrete.s5b1_cone_opt_max_utilization > 1.0) {
    throw std::invalid_argument("s5b1_cone_opt_max_utilization must be in [0.5, 1.0]");
  }
  cfg.discrete.s5b1_cone_opt_sizer_config =
      jc::strip(get_str(params, "s5b1_cone_opt_sizer_config", ""));
  cfg.discrete.s5b1_cone_opt_use_exact_egr =
      get_bool_like(params, "s5b1_cone_opt_use_exact_egr", true);

  cfg.discrete.timing_action_gradient_mode =
      parse_action_gradient_mode(get_nonempty_str(params, "timing_action_gradient_mode", "off"));
  cfg.discrete.timing_action_score_objective = get_nonempty_str(params, "timing_action_score_objective", "tns");
  cfg.discrete.timing_action_tns_margin_ps = get_double(params, "timing_action_tns_margin_ps", 0.0);
  cfg.discrete.timing_action_drive_load_feedback = params.enabled("timing_action_drive_load_feedback", true);
  cfg.discrete.timing_action_pin_cap_gradient = params.enabled("timing_action_pin_cap_gradient", true);
  cfg.discrete.timing_action_load_delta = params.enabled("timing_action_load_delta", false);
  cfg.discrete.timing_action_trial_record_only = params.enabled("timing_action_trial_record_only", false);
  cfg.discrete.timing_sizing_action = get_nonempty_str(params, "timing_sizing_action", "up");
  cfg.discrete.timing_sizing_incremental_commit = get_bool_like(params, "timing_sizing_incremental_commit", true);
  cfg.discrete.timing_buffering_incremental_commit = get_bool_like(params, "timing_buffering_incremental_commit", true);
  cfg.discrete.timing_buffering_direct_commit = get_bool_like(params, "timing_buffering_direct_commit", true);
  cfg.discrete.discrete_gradient_topk_shared_budget_percent =
      get_double(params, "discrete_gradient_topk_shared_budget_percent", 1.0);

  cfg.discrete.enable_relaxed_buffer_timing = params.enabled("enable_relaxed_buffer_timing", false);
  cfg.discrete.buffering_continuous_relaxed_optimization =
      params.enabled("buffering_continuous_relaxed_optimization", false);
  cfg.discrete.buffering_mode = parse_buffering_mode(get_nonempty_str(params, "buffering_mode", "segment"));
  cfg.discrete.buffering_segment_strategy = parse_buffering_strategy(
      get_nonempty_str(params, "buffering_segment_strategy", "continuous"), "buffering segment strategy");
  cfg.discrete.buffering_candidate_strategy = parse_buffering_strategy(
      get_nonempty_str(params, "buffering_candidate_strategy", "continuous"), "buffering candidate strategy");
  const auto site_policy = get_nonempty_str(params, "buffering_candidate_policy", "segment_only");
  if (site_policy == "rebuffer_sites") {
    cfg.discrete.buffering_candidate_policy = CandidateSitePolicy::RebufferSites;
  } else if (site_policy != "segment_only") {
    throw std::invalid_argument("unsupported buffering candidate policy: " + site_policy);
  }
  cfg.discrete.buffering_candidate_drive_type_mode = parse_candidate_drive_type_mode(
      get_nonempty_str(params, "buffering_candidate_drive_type_mode", "single_fixed"));
  cfg.discrete.buffering_candidate_drive_strength_table =
      jc::strip(get_str(params, "buffering_candidate_drive_strength_table", ""));
  cfg.discrete.buffering_fixed_buffer_master = get_str(params, "buffering_fixed_buffer_master", "");
  cfg.discrete.buffering_max_repeaters_per_segment = get_i64(params, "buffering_max_repeaters_per_segment", 3);
  cfg.discrete.buffering_route_b_selection_fraction =
      get_double(params, "buffering_route_b_selection_fraction", 0.001);
  cfg.discrete.buffering_segment_count_z_init = get_double(params, "buffering_segment_count_z_init", 0.0);
  cfg.discrete.buffering_segment_projection_min_z_to_insert =
      get_double(params, "buffering_segment_projection_min_z_to_insert", 0.5);
  cfg.discrete.buffering_segment_live_geometry = params.enabled("buffering_segment_live_geometry", false);

  cfg.discrete.joint_quality_profile = get_str(params, "joint_quality_profile", "");
  cfg.discrete.joint_segment_virtual_density_enabled = params.enabled("joint_segment_virtual_density_enabled", false);

  cfg.discrete.diff_sizing_continuous_steps = get_i64(params, "diff_sizing_continuous_steps", 0);
  cfg.discrete.diff_sizing_terminal_gr_sta_enabled = params.enabled("diff_sizing_terminal_gr_sta_enabled", false);
  cfg.discrete.diff_sizing_optimization_flows = parse_diff_sizing_flows(params);

  {
    const std::string fallback_mode = get_nonempty_str(params, "diff_opt_mode", "buffering");
    cfg.discrete.diff_optimization_mode =
        jc::strip_lower(get_nonempty_str(params, "diff_optimization_mode", fallback_mode.c_str()));
  }
  cfg.discrete.diff_buffering_selection_fraction = get_double(params, "diff_buffering_selection_fraction", 0.001);
  cfg.discrete.diff_optimization_flows = parse_diff_opt_flows(params);

  // 10. RepairFlowConfig
  cfg.repair.repair_buffering_enable = params.enabled("repair_buffering_enable", false);
  cfg.repair.repair_buffering_mode = get_nonempty_str(params, "repair_buffering_mode", "repair_design_then_timing");
  cfg.repair.repair_buffering_max_passes = static_cast<int>(get_i64(params, "repair_buffering_max_passes", 20));
  cfg.repair.repair_buffering_midplace_enable = params.enabled("repair_buffering_midplace_enable", false);
  cfg.repair.repair_buffering_midplace_overflow = get_double(params, "repair_buffering_midplace_overflow", 0.4);
  cfg.repair.repair_buffering_midplace_mode =
      get_nonempty_str(params, "repair_buffering_midplace_mode", "repair_design");
  cfg.repair.repair_buffering_midplace_resume_s5b1 =
      params.enabled("repair_buffering_midplace_resume_s5b1", false);
  cfg.repair.repair_buffering_midplace_resume_policy =
      get_nonempty_str(params, "repair_buffering_midplace_resume_policy", "cold");
  cfg.repair.repair_buffering_midplace_continue = params.enabled("repair_buffering_midplace_continue", true);
  cfg.repair.repair_buffering_midplace_max_passes =
      static_cast<int>(get_i64(params, "repair_buffering_midplace_max_passes", 20));
  cfg.repair.repair_buffering_midplace_bounded_steps =
      static_cast<int>(get_i64(params, "repair_buffering_midplace_bounded_steps", 0));
  cfg.repair.repair_buffering_midplace_artifact =
      get_nonempty_str(params, "repair_buffering_midplace_artifact", "midplace_handoff.json");
  cfg.repair.repair_buffering_midplace_max_buffer_fraction =
      get_double(params, "repair_buffering_midplace_max_buffer_fraction", 0.001);
  cfg.repair.repair_buffering_midplace_once = params.enabled("repair_buffering_midplace_once", true);
  cfg.repair.repair_buffering_midplace_initial_policy =
      get_nonempty_str(params, "repair_buffering_midplace_initial_policy", "first_stable_step");
  cfg.repair.repair_buffering_midplace_pending_policy =
      get_nonempty_str(params, "repair_buffering_midplace_pending_policy", "defer");
  cfg.repair.repair_buffering_midplace_timing_enable = params.enabled("repair_buffering_midplace_timing_enable", false);
  cfg.repair.repair_buffering_midplace_objectives_after_repair =
      params.enabled("repair_buffering_midplace_objectives_after_repair", false);
  cfg.repair.midplace_objectives_pending = params.enabled("_midplace_objectives_pending", false);
  cfg.repair.overrides = parse_repair_overrides(params);

  const bool legacy_pin2pin = cfg.timing.pin2pin_net_weighting
      || jc::strip_lower(cfg.timing.net_weighting_scheme) == "pin2pin";
  const bool star_selected = params.isExplicit("timing_placement_carrier");
  const bool star_timing_active = !legacy_pin2pin && cfg.timing.with_sta
      && (cfg.timing.differentiable_timing_obj || cfg.timing.diff_timing_driven_placement
          || cfg.discrete.timing_opt_enabled);
  if (cfg.timing.timing_placement_carrier == TimingCarrierMode::StarPinPair && cfg.gp.global_place_flag
      && cfg.discrete.placement_sizing_mode != PlacementSizingMode::SizeOnly
      && (star_selected
          || (star_timing_active && cfg.discrete.placement_sizing_mode == PlacementSizingMode::PlaceOnly
              && cfg.timing.timing_rc_mode == TimingRcMode::Placement && !cfg.timing.timing_hold_enabled))) {
    if (cfg.discrete.placement_sizing_mode != PlacementSizingMode::PlaceOnly || !cfg.timing.with_sta
        || cfg.timing.timing_rc_mode != TimingRcMode::Placement || cfg.timing.timing_hold_enabled) {
      throw std::invalid_argument("star_pin_pair requires place_only placement with setup STA and placement RC");
    }
    if (star_selected) {
      cfg.timing.diff_timing_driven_placement = cfg.timing.differentiable_timing_obj = true;
      cfg.timing.enable_net_weighting = cfg.timing.pin2pin_net_weighting = false;
    }
    auto& star = cfg.timing.star;
    const auto get_mode = [&](const char* name, const char* fallback) {
      return jc::strip_lower(get_nonempty_str(params, name, fallback));
    };
    const auto distance = get_mode("star_distance_model", "lse");
    if (distance == "l1") star.distance = ops::StarDistance::L1;
    else if (distance == "wa") star.distance = ops::StarDistance::WeightedAverage;
    else if (distance != "lse") throw std::invalid_argument("star_distance_model must be l1, wa, or lse");

    const auto surrogate = get_mode("star_surrogate_mode", "coalesced_steiner");
    if (surrogate == "star") star.surrogate_mode = ops::StarSurrogateMode::StarElmore;
    else if (surrogate == "coalesced_steiner") star.surrogate_mode = ops::StarSurrogateMode::CoalescedSteinerElmore;
    else throw std::invalid_argument("star_surrogate_mode must be coalesced_steiner or star");

    const auto default_geom = star.surrogate_mode == ops::StarSurrogateMode::CoalescedSteinerElmore
        ? "coalesced_steiner_lse" : "star";
    const auto geometry = get_mode("star_load_geometry", default_geom);
    if (geometry == "star") star.load_geometry = ops::StarLoadGeometry::Pair;
    else if (geometry == "lse_net") star.load_geometry = ops::StarLoadGeometry::NetLogSumExp;
    else if (geometry == "coalesced_steiner_lse") star.load_geometry = ops::StarLoadGeometry::CoalescedSteinerLse;
    else throw std::invalid_argument("star_load_geometry must be coalesced_steiner_lse, lse_net, or star");
    star.steiner_max_degree = get_i64(params, "star_steiner_max_degree", star.steiner_max_degree);

    const auto sign = get_mode("star_load_sign", "clamp");
    if (sign == "signed") star.load_sign = ops::StarLoadSign::Signed;
    else if (sign == "zero") star.load_sign = ops::StarLoadSign::Zero;
    else if (sign != "clamp") throw std::invalid_argument("star_load_sign must be clamp, signed, or zero");

    star.lcb_ff_clock_enabled = params.enabled("star_lcb_ff_clock_enabled", true);
    star.lcb_ff_clock_steiner_enabled = params.enabled("star_lcb_ff_clock_steiner_enabled", true);

    const auto loss = get_mode("star_timing_loss_mode", "tns_only");
    if (loss == "combined") star.combined_loss = true;
    else if (loss != "tns_only") throw std::invalid_argument("star_timing_loss_mode must be combined or tns_only");

    const auto temperature = get_mode("star_at_merge_vjp_tau", "drift");
    if (temperature != "drift" && temperature != "fixed") {
      throw std::invalid_argument("star_at_merge_vjp_tau must be drift or fixed");
    }
    star.drift_vjp_temperature = temperature == "drift";
    star.drift_vjp_step_normalize = params.enabled("star_at_merge_vjp_step_normalize", true);
    star.smooth_extremum = params.enabled("star_smooth_extremum", true);
    star.extremum_tau_ps = get_double(params, "star_extremum_tau_ps", star.extremum_tau_ps);

    const bool has_retired_pre_s4_keys =
        params.has("star_restart_history_mode")
        || params.has("star_post_restart_max_kappa")
        || params.has("star_recal_m_eff_scale_fix")
        || params.has("star_satisfied_release_mode");

    const auto history = get_mode("star_input_history_mode", "accumulate");
    if (history != "off" && history != "accumulate" && history != "replace") {
      throw std::invalid_argument("star_input_history_mode must be off, accumulate, or replace");
    }
    star.accumulate = history == "accumulate";
    star.accumulate_gain = get_double(params, "star_input_history_gain", star.accumulate_gain);
    const double raw_hist_ref = get_double(params, "star_input_history_reference_interval",
                                           star.history_reference_interval);
    if (!std::isfinite(raw_hist_ref) || raw_hist_ref < 0.) {
      throw std::invalid_argument("invalid Star TDP calibration or history parameters");
    }
    star.history_reference_interval = (raw_hist_ref > 0.0) ? raw_hist_ref : 15.0;

    star.endpoint_boundary_margin = params.enabled("star_endpoint_boundary_margin_enabled", true);
    star.endpoint_margin_scale = get_double(params, "star_endpoint_margin_scale", star.endpoint_margin_scale);
    star.endpoint_margin_max_mass_ratio = get_double(params, "star_endpoint_margin_max_mass_ratio",
                                                     star.endpoint_margin_max_mass_ratio);
    star.satisfied_release_enabled = params.enabled("star_satisfied_release_enabled", true);
    star.satisfied_release_half_life = get_double(params, "star_satisfied_release_half_life",
                                                  star.satisfied_release_half_life);
    star.boundary_pi_damping = params.enabled("star_boundary_pi_damping_enabled", true);
    star.boundary_pi_gain = get_double(params, "star_boundary_pi_gain", star.boundary_pi_gain);

    star.fixed_lambda = get_opt_double(params, "star_fixed_lambda");
    star.kappa = get_double(params, "star_kappa", star.kappa);
    star.stiffness_bridge = params.enabled("star_stiffness_bridge_enabled", true);
    star.stiffness_bridge_max_multiplier = get_double(params, "star_stiffness_bridge_max_multiplier",
                                                      star.stiffness_bridge_max_multiplier);

    star.rc_calibration = params.enabled("star_rc_calibration_enabled", true);
    star.exact_egr_rc_calibration = params.enabled("star_exact_egr_rc_calibration", true);
    star.rc_resample_every_refresh = params.enabled("star_rc_resample_every_refresh", true);
    star.rc_overflow_step = get_double(params, "star_rc_calibration_overflow_step", star.rc_overflow_step);
    star.rc_activation_overflow = cfg.timing.timing_topology_enable_overflow_threshold;

    star.curvature = params.enabled("star_curvature_precondition_enabled", true);
    star.elmore_rowsum_axes = static_cast<int>(get_i64(params, "star_elmore_rowsum_axes", 2));
    star.rowsum_full_linear_slope = params.enabled("star_rowsum_full_linear_slope", true);
    star.refresh_nesterov_state = params.enabled("star_refresh_nesterov_state", true);
    star.momentum_transport = params.enabled("star_momentum_transport_timing", true);
    star.recalibrate_on_restart = has_retired_pre_s4_keys
        ? false
        : params.enabled("star_kappa_recalibrate_on_restart", false);

    const auto refresh_mode = get_mode("star_refresh_mode", "dynamic");
    if (refresh_mode == "fixed") star.refresh_mode = ops::StarRefreshMode::Fixed;
    else if (refresh_mode == "dynamic") star.refresh_mode = ops::StarRefreshMode::Dynamic;
    else throw std::invalid_argument("star_refresh_mode must be dynamic or fixed");
    star.dynamic_refresh_min_interval = get_i64(params, "star_dynamic_refresh_min_interval",
                                                star.dynamic_refresh_min_interval);
    star.dynamic_refresh_max_interval = get_i64(params, "star_dynamic_refresh_max_interval",
                                                star.dynamic_refresh_max_interval);

    star.macro_exclusion_enabled = params.enabled("macro_exclusion_field_flag", true);
    star.row_gap_blockages_enabled = params.enabled("row_gap_blockages_flag", true);

    star.d_metric_legalize = params.enabled("d_metric_legalize_flag", true);
    star.d_metric_legalize_max_weight = get_double(params, "d_metric_legalize_max_weight",
                                                   star.d_metric_legalize_max_weight);
    star.d_metric_legalize_anchor_boost = get_double(params, "d_metric_legalize_anchor_boost",
                                                     star.d_metric_legalize_anchor_boost);

    const auto nonnegative = [](double value) { return std::isfinite(value) && value >= 0.; };
    if (!nonnegative(star.accumulate_gain) || star.accumulate_gain == 0. ||
        !nonnegative(star.history_reference_interval) ||
        !nonnegative(star.extremum_tau_ps) || star.extremum_tau_ps == 0. ||
        star.steiner_max_degree < 2 ||
        (star.elmore_rowsum_axes != 1 && star.elmore_rowsum_axes != 2) ||
        !nonnegative(star.kappa) || star.kappa == 0. ||
        !nonnegative(star.stiffness_bridge_max_multiplier) || star.stiffness_bridge_max_multiplier < 1. ||
        !nonnegative(star.rc_overflow_step) || star.rc_overflow_step == 0. ||
        !nonnegative(star.endpoint_margin_scale) ||
        !nonnegative(star.endpoint_margin_max_mass_ratio) || star.endpoint_margin_max_mass_ratio == 0. ||
        !nonnegative(star.satisfied_release_half_life) || star.satisfied_release_half_life == 0. ||
        !nonnegative(star.boundary_pi_gain) ||
        star.dynamic_refresh_min_interval < 1 ||
        star.dynamic_refresh_max_interval < star.dynamic_refresh_min_interval ||
        !nonnegative(star.d_metric_legalize_max_weight) || star.d_metric_legalize_max_weight < 1. ||
        !nonnegative(star.d_metric_legalize_anchor_boost) ||
        (star.fixed_lambda && (!nonnegative(*star.fixed_lambda) || *star.fixed_lambda == 0.))) {
      throw std::invalid_argument("invalid Star TDP calibration or history parameters");
    }
  }
  return cfg;
}

PlaceOptConfig parse_placeopt_config_json(const Params::Json& config, bool apply_defaults) {
  Params params;
  Json copy = config;
  if (copy.contains("cell_model_schema") && copy["cell_model_schema"].is_null()) copy.erase("cell_model_schema");
  params.fromJson(copy);
  for (auto it = copy.begin(); it != copy.end(); ++it) params.markExplicit(it.key());
  if (apply_defaults) flows::apply_flow_defaults(params);
  return parse_placeopt_config(params);
}

PlaceOptConfig load_cli_placeopt_config(const CliConfigLoadRequest& request) {
  std::ifstream stream(request.config_path);
  if (!stream) throw std::runtime_error("cannot read " + request.config_path.string());
  Json config = Json::parse(stream);
  if (config.contains("cell_model_schema") && config["cell_model_schema"].is_null()) config.erase("cell_model_schema");
  if (request.mode != "placement" && request.mode != "diff_sizing" && request.mode != "diff_opt") {
    for (const auto& [key, value] : non_placement_overrides().items()) config[key] = value;
    config.erase("timing_placement_carrier");
  } else if (request.mode == "placement" && request.clock_policy_none) {
    config.erase("timing_placement_carrier");
    for (const char* key : {"with_sta", "timing_eval_flag", "diff_timing_driven_placement",
                            "differentiable_timing_obj", "timing_opt_enabled", "timing_opt_flag",
                            "enable_net_weighting", "pin2pin_net_weighting", "timing_hold_enabled",
                            "inflation_s5b1_enabled"}) {
      config[key] = 0;
    }
    if (!config.contains("l_shape_use_ggr_topology")) config["l_shape_use_ggr_topology"] = 0;
    if (!config.contains("l_shape_capacity_al_enable")) config["l_shape_capacity_al_enable"] = 0;
  }
  Params params;
  params.fromJson(config);
  for (auto it = config.begin(); it != config.end(); ++it) params.markExplicit(it.key());

  if (request.spef_override) {
    params.set("spef_input", *request.spef_override);
    params.markExplicit("spef_input");
  }
  if (request.timing_rc_mode_override) {
    params.set("timing_rc_mode", *request.timing_rc_mode_override);
    params.markExplicit("timing_rc_mode");
  }
  if (request.flow_kind_override) {
    params.set("flow_kind", *request.flow_kind_override);
    params.markExplicit("flow_kind");
  }
  for (const auto& item : request.set_overrides) {
    const auto eq = item.find('=');
    if (eq == std::string::npos) throw std::invalid_argument("--set expects key=<json>: " + item);
    const auto key = item.substr(0, eq);
    const auto value = Json::parse(item.substr(eq + 1));
    const std::string stage_prefix = "global_place_stages.";
    if (key.rfind(stage_prefix, 0) == 0) {
      const auto rest = key.substr(stage_prefix.size());
      const auto dot = rest.find('.');
      auto stages = params.get("global_place_stages");
      stages.at(std::stoul(rest.substr(0, dot)))[rest.substr(dot + 1)] = value;
      params.set("global_place_stages", stages);
      params.markExplicit("global_place_stages");
    } else {
      params.set(key, value);
      params.markExplicit(key);
    }
  }

  flows::apply_flow_defaults(params);
  params.set("def_input", request.def_input.string());
  params.set("verilog_input", "");
  params.set("result_dir", request.result_dir);
  params.set("base_design_name", request.design_name);
  params.set("macro_only", 0);
  if (request.mode == "macro_placement") {
    params.set("macro_only", 1);
    params.set("detailed_place_flag", 0);
    params.set("global_place_flag", 1);
    params.set("macro_place_flag", 1);
    params.set("legalize_flag", 1);
    params.set("two_stage_flag", 0);
    if (!params.isExplicit("macro_halo_x")) params.set("macro_halo_x", 2000);
    if (!params.isExplicit("macro_halo_y")) params.set("macro_halo_y", 2000);
    params.set("routability_opt_flag", 0);
    params.set("get_congestion_map", 0);
    params.set("egr_padding_flag", 0);
  } else if (request.mode == "legalization") {
    params.set("global_place_flag", 0);
    params.set("legalize_flag", 1);
    params.set("detailed_place_flag", 0);
    params.set("enable_fillers", 0);
    params.set("random_center_init_flag", 0);
    params.set("auto_adjust_bins", 1);
    params.set("cell_padding_x", 0);
    params.set("cell_padding_sites", 0);
    params.set("post_legalization_adaptive_padding_flag", 0);
  }
  if (request.mode == "diff_sizing" || request.mode == "diff_opt") {
    params.set("place_io_engine", "ecc");
  } else if (request.mode != "placement") {
    params.set("place_io_engine", "ecc");
    params.set("diff_timing_driven_placement", 0);
    params.set("with_sta", 0);
    params.set("timing_opt_flag", 0);
    params.set("timing_eval_flag", 0);
    params.set("differentiable_timing_obj", 0);
  }

  PlaceOptConfig cfg = parse_placeopt_config(params);
  if (cfg.timing.with_sta && cfg.io.result_dir.empty()) {
    throw std::invalid_argument("with_sta requires --result-dir for timing artifacts");
  }
  return cfg;
}

void validate_native_sizing_execution(const PlaceOptConfig& cfg) {
  if (cfg.discrete.placement_sizing_mode != PlacementSizingMode::SizeOnly) return;
  if (cfg.discrete.continuous_size_dynamics_mode != "none") {
    throw std::runtime_error("ecc-placeopt: continuous_size_dynamics_mode=" + cfg.discrete.continuous_size_dynamics_mode
                             + " sizing is not migrated yet; use timing_action_gradient_mode=lut_action");
  }
  if (cfg.discrete.real_size_execution_mode != "continuous_only") {
    throw std::runtime_error("ecc-placeopt: real_size_execution_mode=" + cfg.discrete.real_size_execution_mode
                             + " sizing is not migrated yet");
  }
}

}  // namespace ecc_placeopt
