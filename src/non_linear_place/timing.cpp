#include <ecc_placeopt/runtime_profile.h>
// NonLinearPlace.py timing part: direct-loss gate, topology refresh, timing
// metrics and final timing outputs.
//
// NonLinearPlace.py: direct-loss gate, gradient balance and topology adapters
// (1400-1531, 1767-1817), timing metric adapters (2185-2192, 3759-3790),
// and flows/timing_iteration.py's direct-loss update boundary.
// Candidate/size/buffer owners are integrated in their later stages.

#include <ecc_placeopt/flows/flow_profiles.h>
#include <ecc_placeopt/flows/star_tdp.h>
#include <ecc_placeopt/flows/timing_net_weighting.h>
#include <ecc_placeopt/flows/timing_placement.h>
#include <ecc_placeopt/non_linear_place.h>
#include <ecc_placeopt/timing_model.h>

#include <chrono>

#include <filesystem>
#include <fstream>
#include <iostream>

namespace ecc_placeopt {

void NonLinearPlace::reset_timing_schedule(const PlaceOptConfig& cfg) {
  diff_tdp_gate_summary = flows::new_diff_tdp_gate_summary(&cfg);
  timing_grad_balance_state.reset();
  diff_tdp_step_status = {};
  diff_tdp_net_weights_are_projected = false;
  last_diff_tdp_net_weight_artifact = Params::Json();
  legacy_net_weight_gate_summary = flows::reset_legacy_net_weight_gate_summary(cfg);
  legacy_net_weight_gate_open = false;
  legacy_net_weight_update_count = 0;
  last_legacy_net_weight_artifact = Params::Json();
  pre_projection_timing_objective_terms = TimingObjectiveTerms{};
}

flows::TimingTopology& NonLinearPlace::refresh_live_timing_topology(const PlaceOptConfig& cfg,
    const MacroPlaceDB& placedb, const torch::Tensor& p) {
  ECC_PLACEOPT_PROFILE_SCOPE("timing.topology_refresh");
  flows::TimingTopologyContext context{*data_collections, op_collections, placedb, cfg, false, {}};
  auto& topology = flows::refresh_live_timing_topology(context, p);
  if (inflation_s5b1 && model && op_collections.timing_propagation_op
      && op_collections.timing_propagation_op->candidate_timing_provider) {
    if (inflation_s5b1->has_segment_runtime()) {
      inflation_s5b1->refresh_segment_count_provider(*model);
    } else {
      // Candidate buffering providers bind to a specific Steiner topology
      // generation and are not segment-count providers; detach them on
      // topology refresh so subsequent timing_obj() calls do not fail with a
      // stale-generation error or mistakenly spawn a segment runtime.
      op_collections.timing_propagation_op->candidate_timing_provider.reset();
    }
  }
  live_timing_topology_initialized = true;
  return topology;
}

void NonLinearPlace::update_timing_before_objective(const PlaceOptConfig& cfg, MacroPlaceDB& placedb, int64_t iteration) {
  const std::filesystem::path result_dir = cfg.io.result_dir.empty() ? "." : cfg.io.result_dir;
  const std::string design = cfg.io.base_design_name.empty() ? "design" : cfg.io.base_design_name;
  const bool already_activated = diff_tdp_gate_summary.first_timing_active_iteration.has_value();
  diff_tdp_step_status = flows::freeze_diff_tdp_step_status(cfg, iteration, model->overflow,
    diff_tdp_step_status, live_timing_topology_initialized, already_activated);
  if (model->star_tdp) {
    auto& star = *model->star_tdp;
    model->use_timing_obj = false;
    if (!diff_tdp_step_status.timing_objective_active) {
      star.deactivate();
    } else {
      bool refresh_due = false;
      if (star.uses_dynamic_refresh()) {
        star.update_stiffness_sync(model->current_star_base_stiffness());
        if (star.needs_snapshot() || star.generation() == 0) {
          refresh_due = true;
          diff_tdp_step_status.enabled = diff_tdp_step_status.topology_refresh_due = true;
          diff_tdp_step_status.reason = star.generation() == 0 ? "dynamic_initial" : "star_snapshot_invalidated";
        } else {
          const auto dec = star.check_dynamic_refresh_due(pos, iteration);
          refresh_due = dec.due;
          diff_tdp_step_status.enabled = diff_tdp_step_status.topology_refresh_due = dec.due;
          diff_tdp_step_status.reason = dec.reason;
        }
      } else {
        refresh_due = diff_tdp_step_status.topology_refresh_due || star.needs_snapshot();
        if (refresh_due && !diff_tdp_step_status.topology_refresh_due) {
          diff_tdp_step_status.enabled = diff_tdp_step_status.topology_refresh_due = true;
          diff_tdp_step_status.reason = "star_snapshot_invalidated";
        }
      }
      if (refresh_due) {
        {
          torch::NoGradGuard no_grad;
          refresh_live_timing_topology(cfg, placedb, pos);
        }
        record_timing_metrics(model->refresh_star_tdp(pos, iteration, *diff_tdp_step_status.overflow));
      }
    }
    flows::record_diff_tdp_gate_status(diff_tdp_gate_summary, diff_tdp_step_status);
    return;
  }
  flows::record_diff_tdp_gate_status(diff_tdp_gate_summary, diff_tdp_step_status);
  if (flows::diff_tdp_controls_direct_timing_objective(cfg)) model->use_timing_obj = diff_tdp_step_status.timing_objective_active;
  if (flows::diff_tdp_enabled(cfg) && diff_tdp_step_status.topology_refresh_due) {
    if (flows::diff_tdp_uses_gradient_net_weight(cfg)) {
      flows::TimingGradientProjectionContext context{cfg, placedb, *model, pos, *data_collections, op_collections,
        iteration, diff_tdp_step_status.to_json(), to_string(cfg.timing.timing_placement_carrier),
        [&](const ops::TimingMetrics& value) { record_timing_metrics(value); },
        [&](const Params::Json& payload) {
          std::filesystem::create_directories(result_dir);
          std::ofstream stream(result_dir / (design + "_gradient_projected_net_weight_latest.json"));
          stream.exceptions(std::ios::failbit | std::ios::badbit); stream << payload.dump(2) << '\n';
          last_diff_tdp_net_weight_artifact = payload;
        }, false};
      auto result = flows::project_timing_gradient_to_net_weights(context);
      if (result.payload.value("status", std::string()) != "skipped") diff_tdp_net_weights_are_projected = result.projected;
      model->use_timing_obj = false;
    } else {
      torch::NoGradGuard no_grad;
      refresh_live_timing_topology(cfg, placedb, pos);
      std::clog << "Diff TDP enabled timing objective " << diff_tdp_step_status.to_json().dump() << '\n';
    }
  } else if (flows::diff_tdp_enabled(cfg) && !diff_tdp_step_status.timing_objective_active &&
      flows::diff_tdp_uses_gradient_net_weight(cfg) && diff_tdp_net_weights_are_projected) {
    data_collections->conn.net_weights.fill_(1.);
    std::fill(placedb.net_weights.begin(), placedb.net_weights.end(), 1.f);
    diff_tdp_net_weights_are_projected = false;
    ++diff_tdp_gate_summary.net_weight_reset_count;
    diff_tdp_gate_summary.last_reset_iteration = iteration;
    diff_tdp_gate_summary.last_reset_reason = diff_tdp_step_status.reason;
  }
  if (!flows::diff_tdp_enabled(cfg) || !flows::diff_tdp_uses_direct_loss(cfg)
      || !diff_tdp_step_status.timing_objective_active) return;
  if (timing_grad_balance_state) {
    model->apply_timing_grad_balance_state(*timing_grad_balance_state);
    if (timing_grad_balance_state->initialized) return;
  }
  timing_grad_balance_state = model->initialize_timing_grad_balance(pos, iteration, model->overflow);
}

void NonLinearPlace::record_timing_metrics(const ops::TimingMetrics& metrics) {
  last_timing_metrics = LastTimingMetrics{
      metrics.wns.item<double>(), metrics.tns.item<double>(),
      metrics.worst.item<double>(), static_cast<double>(metrics.total)};
}

void NonLinearPlace::update_timing_after_optimizer(const PlaceOptConfig& cfg, MacroPlaceDB& placedb, int64_t iteration, EvalMetrics& metric) {
  auto gate = flows::legacy_net_weight_gate_status(cfg, iteration, model->overflow[-1], legacy_net_weight_gate_summary, legacy_net_weight_gate_open);
  flows::TimingTopologyContext topology{*data_collections, op_collections, placedb, cfg, false, {}};
  const std::filesystem::path result_dir = cfg.io.result_dir.empty() ? "." : cfg.io.result_dir;
  const std::string design = cfg.io.base_design_name.empty() ? "design" : cfg.io.base_design_name;
  auto write = [&](const Params::Json& payload) {
    std::filesystem::create_directories(result_dir);
    std::ofstream stream(result_dir / (design + "_legacy_net_weight_latest.json"));
    stream.exceptions(std::ios::failbit | std::ios::badbit); stream << payload.dump(2) << '\n';
    last_legacy_net_weight_artifact = payload;
  };
  flows::TimingNetWeightingContext context{cfg, placedb, *model, pos, *data_collections, op_collections,
    iteration, gate, "", false, false,
    [&](const torch::Tensor& p) { flows::prepare_legacy_net_weight_timing_topology(topology, p); },
    [&](const ops::TimingMetrics& value) { record_timing_metrics(value); },
    [&](int64_t next, const std::string& reason) { flows::clear_pin2pin_pair_accumulation(placedb, legacy_net_weight_gate_summary, next, reason); },
    [&](int64_t next) { return flows::maybe_reset_pin2pin_pair_accumulation(placedb, legacy_net_weight_gate_summary, next); },
    [&](const flows::NetWeightUpdate& update) {
      ++legacy_net_weight_update_count;
      flows::LegacyWeightReportContext report{legacy_net_weight_update_count, legacy_net_weight_gate_summary,
        [&](const PlaceOptConfig&, const Params::Json& payload) { write(payload); }};
      return flows::record_legacy_net_weight_update(report, cfg, placedb, update);
    }, write,
    [&] { return flows::net_weighting_nendpoints(cfg, placedb.num_nets()); }, [&] { return legacy_net_weight_update_count + 1; }};
  auto timing = flows::update_legacy_weights(context);
  if (!timing) return;
  metric.timing.wns = timing->wns.item<double>(); metric.timing.tns = timing->tns.item<double>();
  metric.timing.timing_objective = timing->worst.item<double>();
  const auto& op = *op_collections.timing_propagation_op;
  metric.timing.slew_violation = op.last_total_slew_violation;
  metric.timing.cap_violation = op.last_total_cap_violation;
  metric.timing.leakage = op.last_total_leakage;
  if (op.last_evaluation && op.last_evaluation->hold) metric.timing.hold_timing = op.last_evaluation->hold_report();
  metric.nvp = 1;
}

void NonLinearPlace::refresh_timing_metrics(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
    const torch::Tensor& p, EvalMetrics* metric) {
  ECC_PLACEOPT_PROFILE_SCOPE("timing.terminal_refresh");
  if (!cfg.timing.with_sta || !model || !op_collections.steiner_topo_op) return;
  torch::NoGradGuard no_grad;
  refresh_live_timing_topology(cfg, placedb, p);
  auto metrics = model->timing_obj(p);
  record_timing_metrics(metrics);
  if (metric) {
    // _update_metric_timing uses current values without replacing the live
    // model's last objective snapshot (which can refer to a GP evaluation).
    metric->timing.wns = metrics.wns.item<double>(); metric->timing.tns = metrics.tns.item<double>();
    metric->timing.timing_objective = metrics.worst.item<double>();
    metric->timing.slew_violation = op_collections.timing_propagation_op->last_total_slew_violation;
    metric->timing.cap_violation = op_collections.timing_propagation_op->last_total_cap_violation;
    metric->timing.leakage = op_collections.timing_propagation_op->last_total_leakage;
    const auto& evaluation = op_collections.timing_propagation_op->last_evaluation;
    if (evaluation && evaluation->hold) metric->timing.hold_timing = evaluation->hold_report();
  }
}


// NonLinearPlace.py: final FLUTE length/cap report (7112-7151),
// _write_timing_objective_terms_artifact (1026-1059), and the place_only
// fields of flows/placement_metrics.py:write_placement_debug_summary.
namespace {

// macroPlaceDB.net_names is a NumPy byte-string array in the reference.
std::string bytes_repr(const std::string& name) {
  const char quote = name.find('\'') != std::string::npos && name.find('"') == std::string::npos ? '"' : '\'';
  std::string result = "b"; result += quote;
  constexpr char hex[] = "0123456789abcdef";
  for (unsigned char c : name) {
    if (c == '\\' || c == static_cast<unsigned char>(quote)) { result += '\\'; result += c; }
    else if (c == '\n') result += "\\n";
    else if (c == '\r') result += "\\r";
    else if (c == '\t') result += "\\t";
    else if (c < 32 || c >= 127) { result += "\\x"; result += hex[c >> 4]; result += hex[c & 15]; }
    else result += c;
  }
  result += quote;
  return result;
}

Params::Json scalar_or(const torch::Tensor& tensor, const std::vector<double>& fallback) {
  if (tensor.defined()) return tensor.item<double>();
  return fallback.empty() ? Params::Json(nullptr) : Params::Json(fallback.back());
}

}  // namespace

void NonLinearPlace::write_flute_lengths(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb) const {
  const auto& d = *data_collections;
  const auto& topo = *d.buffering_timing_topology;
  const auto& from = d.conn.flat_pin_from;
  const auto& to = d.conn.flat_pin_to;
  auto length = (torch::abs(topo.node_x.index({from}) - topo.node_x.index({to}))
    + torch::abs(topo.node_y.index({from}) - topo.node_y.index({to})))
    / cfg.geometry.scale_factor / placedb.dbu;
  const std::filesystem::path result_dir = cfg.io.result_dir;
  std::filesystem::create_directories(result_dir);
  const std::string& design = cfg.io.base_design_name;
  std::ofstream stream(result_dir / (design + "_flute_length.txt"));
  stream.exceptions(std::ios::failbit | std::ios::badbit);
  stream << "net_name, flute_length (um), cap (pF)\n";
  for (int64_t net = 0; net < placedb.num_nets(); ++net) {
    const auto start = d.conn.net_flat_topo_sort_start[net].item<int64_t>();
    const auto end = d.conn.net_flat_topo_sort_start[net + 1].item<int64_t>();
    double net_length = 0.;
    for (auto i = start; i < end; ++i) {
      const auto node = d.conn.net_flat_topo_sort[i].item<int64_t>();
      const auto begin = d.conn.flat_pin_to_start[node].item<int64_t>();
      const auto finish = d.conn.flat_pin_to_start[node + 1].item<int64_t>();
      net_length += length.slice(0, begin, finish).sum().item<double>();
    }
    stream << bytes_repr(placedb.net_names.at(net)) << ", " << Params::Json(net_length).dump()
      << ", " << Params::Json(placedb.c_unit * net_length).dump() << '\n';
  }
}

void NonLinearPlace::write_timing_output_artifacts(const PlaceOptConfig& cfg, const Result& result, int64_t iteration,
    const EvalMetrics& last_metric, bool entered_legalization, const std::optional<std::string>& skipped_reason) const {
  const std::filesystem::path result_dir = cfg.io.result_dir;
  std::filesystem::create_directories(result_dir);
  const std::string& design = cfg.io.base_design_name;
  auto write_json = [&](const std::string& suffix, const Params::Json& payload) {
    std::ofstream stream(result_dir / (design + suffix));
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream << payload.dump(2) << '\n';
  };
  const bool is_place_only = cfg.discrete.placement_sizing_mode == PlacementSizingMode::PlaceOnly;
  if (!skipped_reason) {
    auto payload = (!is_place_only && pre_projection_timing_objective_terms.valid)
                     ? pre_projection_timing_objective_terms.to_json()
                     : (model ? model->last_timing_objective_terms.to_json() : Params::Json::object());
    if (!payload.is_object()) payload = Params::Json::object();
    if (!payload.contains("lane")) payload["lane"] = to_string(cfg.timing.timing_objective_lane);
    if (!payload.contains("enabled_terms")) payload["enabled_terms"] = {"timing"};
    if (!payload.contains("units")) payload["units"] = {{"timing", "loss_proxy"}, {"slew", "ps"}, {"cap", "fF"}, {"leakage", "mW"}};
    for (const auto name : {"weights", "raw_terms", "weighted_terms", "report_aligned_terms"}) {
      if (!payload.contains(name)) payload[name] = Params::Json::object();
    }
    // The final projected timing call can differ in the last float bits from
    // the GP metric even though the physical output is unchanged. Rebuild
    // the timing term and endpoint snapshot from the metric that Python
    // retains for this size-only artifact.
    if (!is_place_only && last_metric.timing.wns && last_metric.timing.tns) {
      const double wns_coeff = cfg.timing.timing_wns_coeff;
      const double tns_coeff = cfg.timing.timing_tns_coeff;
      // The reference objective is a float32 tensor; perform the scalar
      // reconstruction in float32 before serializing it as JSON.
      const double timing_loss = static_cast<double>(-
          (static_cast<float>(wns_coeff) * static_cast<float>(*last_metric.timing.wns)
           + static_cast<float>(tns_coeff) * static_cast<float>(*last_metric.timing.tns)));
      payload["raw_terms"]["timing"] = timing_loss;
      const double timing_weight = payload["weights"].value("timing", 1.0);
      payload["weighted_terms"]["timing"] = timing_loss * timing_weight;
      if (payload.contains("critical_endpoint_pruning") && payload["critical_endpoint_pruning"].is_object()) {
        payload["critical_endpoint_pruning"]["full_endpoint_wns_ps"] = *last_metric.timing.wns;
        payload["critical_endpoint_pruning"]["full_endpoint_tns_ps"] = *last_metric.timing.tns;
      }
      if (payload.contains("enabled_terms") && payload["enabled_terms"].is_array()) {
        double total = 0.;
        for (const auto& [name, value] : payload["weighted_terms"].items()) {
          if (value.is_number()) total += value.get<double>();
        }
        if (payload.contains("hold") && payload["hold"].is_object()) {
          total += payload["hold"].value("loss", 0.0);
        }
        payload["total_loss"] = total;
      }
    }
    payload["metadata"] = {{"artifact_scope", "post_optimization"}, {"placement_sizing_mode", to_string(cfg.discrete.placement_sizing_mode)}};
    write_json("_timing_objective_terms_latest.json", payload);
  }
  const int64_t steps = result.processed_metrics.objective.size();
  // Without GP, Python's empty place_stage_metrics falls back to every
  // recorded metric (initial, legalization and optional detailed placement).
  const auto reported_steps = cfg.gp.global_place_flag ? steps
    : int64_t{1} + (cfg.gp.legalize_flag ? 1 : 0) + (cfg.gp.detailed_place_flag ? 1 : 0);
  auto timing = [&](const std::string& name) -> Params::Json {
    if (!is_place_only) {
      if (name == "wns" && last_metric.timing.wns) return Params::Json(*last_metric.timing.wns);
      if (name == "tns" && last_metric.timing.tns) return Params::Json(*last_metric.timing.tns);
      if (name == "ws" && last_metric.timing.timing_objective) return Params::Json(*last_metric.timing.timing_objective);
      if (name == "ts" && last_metric.timing.ts) return Params::Json(*last_metric.timing.ts);
    }
    if (!last_timing_metrics) return Params::Json(nullptr);
    if (name == "wns") return last_timing_metrics->wns;
    if (name == "tns") return last_timing_metrics->tns;
    if (name == "ws") return last_timing_metrics->ws;
    if (name == "ts") return last_timing_metrics->ts;
    return Params::Json(nullptr);
  };
  auto ns = [](const Params::Json& value) { return value.is_null() ? value : Params::Json(value.get<double>() / 1000.); };
  Params::Json summary{{"artifact", "placement_debug_summary"}, {"artifact_version", 1}, {"design_name", design},
    {"flow_kind", flows::flowKindValue(cfg.gp.flow_kind)}, {"placement_sizing_mode", to_string(cfg.discrete.placement_sizing_mode)},
    {"status", result.status}, {"stop_reason", nullptr}, {"actual_iterations", iteration},
    {"optimizer_steps", skipped_reason ? Params::Json(nullptr) : Params::Json(reported_steps)},
    {"final_overflow", scalar_or(last_metric.overflow, result.processed_metrics.overflow)},
    {"final_hpwl", scalar_or(last_metric.hpwl, result.processed_metrics.hpwl)},
    {"final_max_density", scalar_or(last_metric.max_density, result.processed_metrics.density)},
    {"entered_legalization", entered_legalization}, {"skipped_legalization_reason", skipped_reason ? Params::Json(*skipped_reason) : Params::Json(nullptr)},
    {"divergence_detected", skipped_reason.has_value()}, {"stage1_final_pysta_wns_raw", timing("wns")},
    {"stage1_final_pysta_tns_raw", timing("tns")}, {"stage1_final_pysta_wns_ns", ns(timing("wns"))},
    {"stage1_final_pysta_tns_ns", ns(timing("tns"))}, {"stage1_final_pysta_ws_raw", timing("ws")},
    {"stage1_final_pysta_ts_raw", timing("ts")}, {"diff_tdp_gate_summary", diff_tdp_gate_summary.to_json()},
    {"timing_grad_balance", timing_grad_balance_state ? timing_grad_balance_state->to_json() : Params::Json::object()},
    {"legacy_net_weight_gate_summary", legacy_net_weight_gate_summary.to_json()},
    {"legacy_net_weight_summary", last_legacy_net_weight_artifact.is_object() ? last_legacy_net_weight_artifact : Params::Json::object()}};
  write_json("_placement_debug_summary.json", summary);
}

// run_sta_only and _write_sta_only_artifact (NonLinearPlace.py:3837-3880):
// STA-only timing of the current placement with a fresh PlaceObj; returns the
// "sta" record of <result_dir>/<design>_timing_stage_summary.json.
Params::Json NonLinearPlace::run_sta_only(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb) {
  auto record = evaluate_sta_only_state(cfg, placedb, *data_collections, op_collections, pos, &model, &last_timing_metrics);
  live_timing_topology_initialized = true;
  return record;
}

}  // namespace ecc_placeopt
