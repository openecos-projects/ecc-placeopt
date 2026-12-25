#include <ecc_placeopt/timing_model.h>
#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/runtime_profile.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace ecc_placeopt {

namespace {

using Json = Params::Json;

PlaceOptConfig make_effective_timing_config(const PlaceOptConfig& cfg, const TimingModel::Options& options) {
  PlaceOptConfig copy = cfg;
  if (options.surrogate_override) copy.timing.timing_surrogate_mode = *options.surrogate_override;
  return copy;
}

Json optional_json(const std::optional<double>& value) {
  return value ? Json(*value) : Json(nullptr);
}

Json sta_record(const ops::TimingMetrics& metrics, const ops::TimingPropagation& timing, double eval_time) {
  const double wns = metrics.wns.item<double>(), tns = metrics.tns.item<double>();
  Json record = {{"iteration", 0}, {"detailed_step", nullptr}, {"objective", nullptr}, {"wirelength", nullptr},
                 {"density", nullptr}, {"density_weight", nullptr}, {"hpwl", nullptr}, {"overflow", nullptr},
                 {"max_density", nullptr}, {"gamma", nullptr}, {"wns", wns}, {"tns", tns},
                 {"timing_objective", metrics.worst.item<double>()}};
  for (const char* name : {"timing_grad_ratio", "timing_grad_raw_ratio", "timing_grad_weight", "timing_grad_target_ratio",
                           "l_shape_grad_ratio", "l_shape_target_ratio", "l_shape_weight", "l_shape_base_grad_norm",
                           "l_shape_wirelength_grad_norm", "l_shape_grad_raw_norm", "l_shape_grad_norm", "l_shape_cap_active"}) {
    record[name] = nullptr;
  }
  record["slew_violation"] = optional_json(timing.last_total_slew_violation);
  record["cap_violation"] = optional_json(timing.last_total_cap_violation);
  record["leakage"] = optional_json(timing.last_total_leakage);
  record["runtime_seconds"] = eval_time;
  for (const char* name : {"size_min", "size_mean", "size_max", "sizing_parameterization", "real_size_masked_gradient_count",
                           "real_size_applied", "real_size_lower_clamped_count", "real_size_upper_clamped_count",
                           "real_size_fixed_instance_count", "real_size_max_projection_delta", "real_size_transition",
                           "vt_class_proportions", "joint_placement_grad_norm", "joint_sizing_grad_norm", "joint_buffering_grad_norm",
                           "joint_placement_grad_param_count", "joint_sizing_grad_param_count", "joint_buffering_grad_param_count",
                           "joint_z_param_min", "joint_z_param_max", "joint_buffer_commit_status", "joint_projected_buffer_count"}) {
    record[name] = nullptr;
  }
  // combined_timing_loss without an active hold objective
  record["combined_timing_loss"] = -(0.01 * wns + 0.0001 * tns);
  return record;
}

}  // namespace

flows::TimingTopology& refresh_timing_topology_on_state(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
                                                        PlaceDataCollection& data, PlaceOpCollection& ops,
                                                        const torch::Tensor& pos, PlaceObj* /*model*/) {
  ECC_PLACEOPT_PROFILE_SCOPE("timing.topology_refresh");
  flows::TimingTopologyContext context{data, ops, placedb, cfg, false, {}};
  return flows::refresh_live_timing_topology(context, pos);
}

Params::Json evaluate_sta_only_model(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
                                     PlaceDataCollection& data, PlaceOpCollection& ops, PlaceObj& model,
                                     const torch::Tensor& pos,
                                     std::optional<NonLinearPlace::LastTimingMetrics>* out_metrics) {
  ECC_PLACEOPT_PROFILE_SCOPE("terminal.sta");
  const auto started_at = std::chrono::steady_clock::now();
  ops::TimingMetrics metrics;
  {
    torch::NoGradGuard no_grad;
    refresh_timing_topology_on_state(cfg, placedb, data, ops, pos, &model);
    metrics = model.timing_obj(pos);
  }
  if (out_metrics) {
    *out_metrics = NonLinearPlace::LastTimingMetrics{
        metrics.wns.item<double>(), metrics.tns.item<double>(),
        metrics.worst.item<double>(), static_cast<double>(metrics.total)};
  }
  auto record = sta_record(metrics, *ops.timing_propagation_op,
                           std::chrono::duration<double>(std::chrono::steady_clock::now() - started_at).count());
  Json summary = {{"artifact_version", 1},
                  {"metadata", {{"artifact_scope", "sta_only"}, {"flow_kind", "sta"},
                                {"placement_sizing_mode", to_string(cfg.discrete.placement_sizing_mode)},
                                {"strict_stage_order", {"sta"}}}},
                  {"sta", record}, {"pre_projection", record}, {"post_legalization", record}, {"place", record}};
  const std::filesystem::path directory = cfg.io.result_dir.empty() ? "." : cfg.io.result_dir;
  std::filesystem::create_directories(directory);
  const std::string design = cfg.io.base_design_name.empty() ? "design" : cfg.io.base_design_name;
  std::ofstream stream(directory / (design + "_timing_stage_summary.json"));
  stream.exceptions(std::ios::failbit | std::ios::badbit);
  stream << summary.dump(2) << "\n";
  std::clog << "STA-only timing summary: " << record.dump() << "\n";
  return record;
}

Params::Json evaluate_sta_only_state(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
                                     PlaceDataCollection& data, PlaceOpCollection& ops,
                                     const torch::Tensor& pos,
                                     std::unique_ptr<PlaceObj>* out_model,
                                     std::optional<NonLinearPlace::LastTimingMetrics>* out_metrics) {
  ECC_PLACEOPT_PROFILE_SCOPE("terminal.sta");
  const auto& stage_cfg = cfg.gp.stages.at(0);
  auto fresh_model = std::make_unique<PlaceObj>(0.0, cfg, placedb, data, ops, stage_cfg);
  auto record = evaluate_sta_only_model(cfg, placedb, data, ops, *fresh_model, pos, out_metrics);
  if (out_model) *out_model = std::move(fresh_model);
  return record;
}

TimingModel::TimingModel(const PlaceOptConfig& cfg, MacroPlaceDB& placedb)
    : TimingModel(cfg, placedb, Options{}) {}

TimingModel::TimingModel(const PlaceOptConfig& cfg, MacroPlaceDB& placedb, Options options)
    : TimingModel(make_effective_timing_config(cfg, options), options, placedb, DelegatingTag{}) {}

TimingModel::TimingModel(PlaceOptConfig effective_cfg, Options options, MacroPlaceDB& placedb, DelegatingTag)
    : BasicPlace(effective_cfg, placedb), config_(std::move(effective_cfg)) {
  if (options.validate_sizing_execution
      && config_.discrete.placement_sizing_mode == PlacementSizingMode::SizeOnly) {
    validate_native_sizing_execution(config_);
  }
  const auto& stage_cfg = config_.gp.stages.at(0);
  model = std::make_unique<PlaceObj>(0.0, config_, placedb, *data_collections, op_collections, stage_cfg);
  if (options.refresh_topology && config_.timing.with_sta) {
    refresh_topology(placedb);
  }
}

flows::TimingTopology& TimingModel::refresh_topology(const MacroPlaceDB& placedb) {
  auto& topology = refresh_timing_topology_on_state(config_, placedb, *data_collections, op_collections, pos, model.get());
  live_timing_topology_initialized = true;
  return topology;
}

ops::TimingMetrics TimingModel::evaluate(const MacroPlaceDB& placedb, bool refresh_topology_first) {
  torch::NoGradGuard no_grad;
  if (refresh_topology_first) refresh_topology(placedb);
  auto metrics = model->timing_obj(pos);
  last_timing_metrics = NonLinearPlace::LastTimingMetrics{
      metrics.wns.item<double>(), metrics.tns.item<double>(),
      metrics.worst.item<double>(), static_cast<double>(metrics.total)};
  return metrics;
}

Params::Json TimingModel::evaluate_sta_record(const MacroPlaceDB& placedb) {
  live_timing_topology_initialized = true;
  return evaluate_sta_only_model(config_, placedb, *data_collections, op_collections, *model, pos, &last_timing_metrics);
}

}  // namespace ecc_placeopt
