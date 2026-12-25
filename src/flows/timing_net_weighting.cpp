// Timing net weighting flows: flows/timing_net_weighting.py,
// flows/timing_gradient_projection.py and flows/timing_artifacts.py.

#include <ecc_placeopt/flows/timing_net_weighting.h>
#include <ecc_placeopt/flows/timing_placement.h>
#include <ecc_placeopt/numpy_compat.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>
#include <ecc_placeopt/ops/timing_net_weighting/net_weighting.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>

namespace ecc_placeopt::flows {
namespace {
ops::Pin2PinConfig pin2pin_config(const PlaceOptConfig& cfg, double wns) {
  if (!std::isfinite(wns) || wns >= 0.) return {};
  return {cfg.timing.pin2pin_min_weight, cfg.timing.pin2pin_max_weight, cfg.timing.pin2pin_accumulate_weight};
}

std::string lower_scheme(const PlaceOptConfig& cfg) {
  auto scheme = cfg.timing.net_weighting_scheme;
  std::transform(scheme.begin(), scheme.end(), scheme.begin(), [](unsigned char c) { return std::tolower(c); });
  return scheme;
}
}  // namespace

Params::Json clear_pin2pin_pair_accumulation(MacroPlaceDB& placedb, LegacyNetWeightGateSummary& summary,
    int64_t next_update_count, const std::string& reason) {
  auto reset = placedb.pin2pin_weights->clear();
  ++summary.pin2pin_pair_reset_count;
  summary.pin2pin_pair_reset_update_counts.push_back(next_update_count);
  summary.last_pin2pin_pair_reset_before_update = next_update_count;
  summary.pin2pin_pair_reset_reasons.push_back(reason);
  return reset;
}

bool maybe_reset_pin2pin_pair_accumulation(MacroPlaceDB& placedb, LegacyNetWeightGateSummary& summary,
    int64_t next_update_count) {
  if (!ops::pin2pin_pair_accumulation_reset_due(next_update_count)) return false;
  clear_pin2pin_pair_accumulation(placedb, summary, next_update_count, "periodic_accumulation_reset");
  return true;
}

TimingNetWeightingResult rebuild_pin2pin_pair_weights(const TimingNetWeightingContext& context) {
  using Clock = std::chrono::steady_clock;
  auto elapsed = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
  auto scheme = lower_scheme(context.cfg);
  TORCH_CHECK(scheme == "pin2pin", "Pin2Pin rebuild requires net_weighting_scheme=pin2pin");
  auto* timing = context.op_collections.timing_propagation_op.get();
  if (!timing) {
    if (context.write_artifact) context.write_artifact({{"artifact", "legacy_net_weight_summary"}, {"artifact_version", 2},
      {"status", "skipped"}, {"carrier", "pin2pin_pair_weight"}, {"iteration", context.iteration},
      {"reason", "timing_propagation_op_missing"}, {"update_reason", context.update_reason}});
    TORCH_CHECK(false, "Pin2Pin rebuild requires timing propagation op");
  }
  const auto started = Clock::now();
  const auto endpoints = context.endpoint_budget();
  const auto timing_started = Clock::now();
  ops::TimingMetrics metrics;
  {
    torch::NoGradGuard guard;
    context.prepare_timing_topology(context.pos);
    timing->request_critical_path_snapshot();
    try { metrics = context.model.timing_obj(context.pos); }
    catch (...) { timing->clear_critical_path_snapshot_request(); throw; }
    context.record_timing_metrics(metrics);
  }
  const auto timing_finished = Clock::now();
  const auto [eff_wns_t, eff_tns_t] = timing->effective_setup_wns_tns(metrics.wns, metrics.tns);
  const auto wns = eff_wns_t.detach().item<double>(), tns = eff_tns_t.detach().item<double>();
  const bool clean = wns >= 0. && tns == 0.;
  const auto next_update = context.next_update_count();
  bool reset = false;
  const auto pair_started = Clock::now();
  Params::Json summary;
  try {
    if (context.force_clear_accumulation || clean) {
      context.clear_pair_accumulation(next_update, clean ? "timing_clean" : context.update_reason);
      reset = true;
    } else reset = context.maybe_reset_pair_accumulation(next_update);
    auto config = pin2pin_config(context.cfg, wns);
    summary = ops::apply_pin2pin_native(*context.placedb.pin2pin_weights, *timing, context.data_collections.conn.pin2node_map,
      context.data_collections.conn.pairs, context.data_collections.conn.weights, wns, endpoints, config);
  } catch (...) { timing->clear_critical_path_snapshot_request(); throw; }
  timing->clear_critical_path_snapshot_request();
  const auto pair_finished = Clock::now();
  const auto pair_backend = summary.value("backend", std::string("cpp_openmp_transition_aware"));
  const auto attraction_started = Clock::now();
  double objective;
  { torch::NoGradGuard guard; objective = context.op_collections.pin2pin_net_weight_op(context.pos).detach().item<double>(); }
  const auto attraction_finished = Clock::now();
  auto payload = context.record_update({context.iteration, endpoints, metrics, elapsed(started, Clock::now()), context.gate_status,
    objective, pair_backend, context.pos.is_cuda() ? "cuda" : "cpp_cpu", context.update_reason, reset});
  if (context.profile_enabled) payload["runtime_profile"] = {{"enabled", true}, {"synchronized", context.pos.is_cuda()},
    {"timing_obj_ms", elapsed(timing_started, timing_finished)}, {"pair_weight_update_ms", elapsed(pair_started, pair_finished)},
    {"pin2pin_attraction_ms", elapsed(attraction_started, attraction_finished)}, {"total_ms", elapsed(started, attraction_finished)}};
  const auto pair_count = payload.at("pin2pin_pair_count").get<int64_t>();
  if (clean) {
    TORCH_CHECK(pair_count == 0, "timing-clean Pin2Pin rebuild did not install an empty pair set");
  } else {
    TORCH_CHECK(wns >= 0. || pair_count > 0, "negative-WNS Pin2Pin rebuild produced no valid extracted paths");
    TORCH_CHECK(pair_count > 0, "non-clean Pin2Pin rebuild produced no valid pair weights");
  }
  payload["generation_status"] = clean ? "timing_clean" : "timing_violating";
  payload["timing_clean"] = clean;
  return {payload, metrics};
}

std::optional<ops::TimingMetrics> update_legacy_weights(const TimingNetWeightingContext& context) {
  const auto& cfg = context.cfg;
  if (!cfg.gp.global_place_flag || !context.gate_status.update_due) return std::nullopt;
  const auto scheme = lower_scheme(cfg);
  const bool pin2pin = scheme == "pin2pin";
  int64_t budget;
  if (pin2pin) budget = context.endpoint_budget();
  else if (net_weighting_npaths_percent(cfg) > 0.) budget = net_weighting_npaths_budget(cfg, context.placedb.num_nets());
  else {
    const double ratio = cfg.timing.net_weighting_npaths_ratio != 0.0 ? cfg.timing.net_weighting_npaths_ratio : 0.03;
    budget = std::max<int64_t>(1, static_cast<int64_t>(context.placedb.num_nets() * ratio));
  }
  const auto started = std::chrono::steady_clock::now();
  auto* timing = context.op_collections.timing_propagation_op.get();
  if (!timing) {
    if (context.write_artifact) context.write_artifact({{"artifact", "legacy_net_weight_summary"}, {"artifact_version", 1},
      {"status", "skipped"}, {"carrier", "legacy_net_weight"}, {"iteration", context.iteration}, {"reason", "timing_propagation_op_missing"}});
    TORCH_CHECK(false, "legacy net-weighting requires timing propagation op");
  }
  ops::TimingMetrics metrics;
  {
    torch::NoGradGuard guard;
    context.prepare_timing_topology(context.pos);
    if (pin2pin) timing->request_critical_path_snapshot();
    try { metrics = context.model.timing_obj(context.pos); }
    catch (...) { if (pin2pin) timing->clear_critical_path_snapshot_request(); throw; }
    if (!pin2pin) context.data_collections.timing.pin_slack = timing->get_pin_slack();
    context.record_timing_metrics(metrics);
  }
  const auto [eff_wns_t, eff_tns_t] = timing->effective_setup_wns_tns(metrics.wns, metrics.tns);
  (void)eff_tns_t;
  const auto wns = eff_wns_t.detach().item<double>();
  bool reset = false;
  Params::Json summary;
  try {
    if (pin2pin) {
      reset = context.maybe_reset_pair_accumulation(context.next_update_count());
      auto config = pin2pin_config(cfg, wns);
      summary = ops::apply_pin2pin_native(*context.placedb.pin2pin_weights, *timing, context.data_collections.conn.pin2node_map,
        context.data_collections.conn.pairs, context.data_collections.conn.weights, wns, budget, config);
    } else {
      summary = ops::update_net_weights_from_tp(scheme, context.placedb, context.data_collections, *timing,
        cfg.timing.momentum_decay_factor, context.placedb.max_net_weight,
        static_cast<int64_t>(cfg.geometry.ignore_net_degree), budget, wns);
    }
  } catch (...) { if (pin2pin) timing->clear_critical_path_snapshot_request(); throw; }
  if (pin2pin) timing->clear_critical_path_snapshot_request();
  std::optional<double> objective;
  std::optional<std::string> path_backend, attraction_backend;
  if (pin2pin) {
    path_backend = summary.value("backend", std::string("cpp_openmp_transition_aware"));
    attraction_backend = context.pos.is_cuda() ? "cuda" : "cpp_cpu";
    torch::NoGradGuard guard;
    objective = context.op_collections.pin2pin_net_weight_op(context.pos).detach().item<double>();
  }
  const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  context.record_update({context.iteration, budget, metrics, elapsed, context.gate_status,
    objective, path_backend, attraction_backend, "", reset});
  return metrics;
}

TimingGradientProjectionResult project_timing_gradient_to_net_weights(const TimingGradientProjectionContext& context) {
  using Clock = std::chrono::steady_clock;
  auto elapsed = [](auto start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); };
  const auto& cfg = context.cfg;
  auto& db = context.placedb;
  auto& model = context.model;
  auto& d = context.data_collections;
  auto& ops = context.op_collections;
  const auto& pos = context.pos;
  if (!ops.timing_propagation_op) {
    Params::Json payload{{"status", "skipped"}, {"reason", "timing_propagation_op_missing"}, {"carrier", context.timing_carrier},
      {"iteration", context.iteration}, {"gate_status", context.gate_status}};
    if (context.write_artifact) context.write_artifact(payload);
    return {payload, false};
  }
  auto old_grad = pos.grad().defined() ? pos.grad().detach().clone() : torch::Tensor();
  const bool old_timing = model.use_timing_obj;
  if (pos.grad().defined()) pos.mutable_grad().zero_();
  auto restore = [&] {
    model.use_timing_obj = old_timing;
    if (!old_grad.defined()) pos.mutable_grad() = torch::Tensor();
    else if (!pos.grad().defined()) pos.mutable_grad() = old_grad;
    else pos.mutable_grad().copy_(old_grad);
  };
  try {
    auto started = Clock::now();
    if (!context.topology_prepared) {
      auto pin_pos = (*ops.pin_pos_op)(pos);
      auto tree = ops.steiner_topo_op->rebuild_tree(pin_pos.detach().cpu().contiguous());
      d.conn.net_flat_topo_sort = tree[0];
      d.conn.net_flat_topo_sort_start = tree[1];
      d.conn.pin_fa = tree[2];
      d.conn.flat_pin_to = tree[3];
      d.conn.flat_pin_to_start = tree[4];
      d.conn.flat_pin_from = tree[5];
    }
    const auto steiner_ms = elapsed(started);
    started = Clock::now();
    model.use_timing_obj = false;
    auto timing = model.timing_obj(pos);
    auto loss = model.timing_loss(timing);
    const auto forward_ms = elapsed(started);
    started = Clock::now(); loss.backward();
    const auto backward_ms = elapsed(started);
    TORCH_CHECK(pos.grad().defined(), "timing gradient projection produced no pos.grad");
    auto gradient = pos.grad().detach().to(torch::kFloat32);
    auto finite = torch::isfinite(gradient);
    const auto nonfinite = (~finite).count_nonzero().item<int64_t>(), finite_count = finite.count_nonzero().item<int64_t>();
    if (nonfinite) gradient = torch::nan_to_num(gradient, 0., 0., 0.);
    const auto half = gradient.numel() / 2;
    auto x_squared = gradient.slice(0, 0, half).pow(2), y_squared = gradient.slice(0, half, half * 2).pow(2);
    auto node_score = torch::sqrt(x_squared + y_squared);
    auto pin2node = d.conn.pin2node_map.to(torch::kLong).to(node_score.device());
    auto valid_pin = (pin2node >= 0) & (pin2node < node_score.numel());
    auto pin_score = torch::zeros({pin2node.numel()}, node_score.options());
    if (valid_pin.any().item<bool>()) pin_score.index_put_({valid_pin}, node_score.index({pin2node.index({valid_pin})}));
    auto pin2net = d.conn.pin2net_map.to(torch::kLong).to(pin_score.device());
    const auto nets = db.num_nets();
    auto net_score = torch::zeros({nets}, pin_score.options());
    auto valid_net = (pin2net >= 0) & (pin2net < nets);
    if (valid_net.any().item<bool>()) net_score.scatter_reduce_(0, pin2net.index({valid_net}), pin_score.index({valid_net}), "amax", true);
    auto starts = d.conn.flat_net2pin_start_map.to(torch::kLong).to(net_score.device());
    auto mask = torch::ones({nets}, net_score.options().dtype(torch::kBool));
    if (starts.numel() >= nets + 1) {
      auto degree = starts.slice(0, 1, nets + 1) - starts.slice(0, 0, nets);
      const int64_t max_deg = std::isfinite(cfg.geometry.ignore_net_degree)
                                  ? static_cast<int64_t>(cfg.geometry.ignore_net_degree)
                                  : int64_t{1000000000};
      mask = (degree >= 2) & (degree < max_deg);
    }
    auto finite_net = mask & torch::isfinite(net_score) & (net_score > 0);
    const double scale = cfg.timing.timing_gradient_net_weight_scale;
    const double maximum = cfg.timing.timing_gradient_net_weight_max;
    auto weights = torch::ones({nets}, net_score.options()), normalizer = torch::zeros({}, net_score.options());
    const bool any_finite = finite_net.any().item<bool>();
    if (any_finite) {
      normalizer = torch::quantile(net_score.index({finite_net}), .95).clamp_min(1e-12);
      weights.index_put_({mask}, (1. + scale * net_score.index({mask}) / normalizer).clamp(1., maximum));
    }
    auto target = weights.to(d.conn.net_weights.device(), d.conn.net_weights.scalar_type());
    d.conn.net_weights.slice(0, 0, target.numel()).copy_(target);
    auto host = target.detach().cpu().to(torch::kFloat32).contiguous();
    std::copy(host.const_data_ptr<float>(), host.const_data_ptr<float>() + host.numel(), db.net_weights.begin());
    const bool projected = (target > 1. + 1e-6).any().item<bool>();
    auto [top_values, top_indices] = net_score.detach().topk(std::min<int64_t>(10, nets));
    Params::Json top = Params::Json::array();
    for (int64_t rank = 0; rank < top_indices.numel(); ++rank) {
      const auto net = top_indices[rank].item<int64_t>();
      top.push_back({{"rank", rank}, {"net_id", net}, {"net_name", net >= 0 && size_t(net) < db.net_names.size() ? db.net_names[net] : ""},
        {"score", top_values[rank].item<double>()}, {"weight", target[net].item<double>()}});
    }
    Params::Json payload{{"status", "updated"}, {"carrier", context.timing_carrier}, {"iteration", context.iteration},
      {"gate_status", context.gate_status}, {"scale", scale}, {"max_weight", maximum}, {"steiner_update_ms", steiner_ms},
      {"timing_forward_ms", forward_ms}, {"timing_backward_ms", backward_ms}, {"wns", timing.wns.item<double>()},
      {"tns", timing.tns.item<double>()}, {"timing_loss", loss.item<double>()}, {"pos_grad_norm", gradient.norm().item<double>()},
      {"pos_grad_finite_count", finite_count}, {"pos_grad_nonfinite_count", nonfinite},
      {"net_score_max", nets ? net_score.max().item<double>() : 0.},
      {"net_score_p95", any_finite ? torch::quantile(net_score.index({finite_net}), .95).item<double>() : 0.},
      {"normalizer", normalizer.item<double>()}, {"non_unit_net_weight_count", (target > 1. + 1e-6).count_nonzero().item<int64_t>()},
      {"max_net_weight", target.numel() ? target.max().item<double>() : 1.}, {"top_nets", top}};
    if (context.record_timing_metrics) context.record_timing_metrics(timing);
    if (context.write_artifact) context.write_artifact(payload);
    restore();
    return {payload, projected};
  } catch (...) { restore(); throw; }
}

Params::Json record_legacy_net_weight_update(const LegacyWeightReportContext& context, const PlaceOptConfig& cfg,
    const MacroPlaceDB& db, const NetWeightUpdate& update) {
  std::vector<double> finite;
  for (const auto value : db.net_weights) if (std::isfinite(value)) finite.push_back(value);
  double maximum = 1., minimum = 1.;
  int64_t non_unit = 0;
  if (!finite.empty()) {
    maximum = *std::max_element(finite.begin(), finite.end()); minimum = *std::min_element(finite.begin(), finite.end());
    for (const auto value : finite) if (std::abs(value - 1.) > 1e-6) ++non_unit;
  }
  auto pair_values = db.pin2pin_weights->pair_weights.detach().cpu().to(torch::kFloat64).contiguous();
  const auto count = pair_values.numel();
  Params::Json pair_min = nullptr, pair_max = nullptr, pair_mean = nullptr;
  if (count) {
    const auto* values = pair_values.const_data_ptr<double>();
    pair_min = *std::min_element(values, values + count); pair_max = *std::max_element(values, values + count);
    pair_mean = numpy::pairwise_sum(values, count) / static_cast<double>(count);
  }
  auto& gate = context.gate_summary;
  gate.update_count = context.update_count;
  if (!gate.first_update_iteration) {
    gate.first_update_iteration = update.iteration;
    gate.first_update_overflow = update.gate_status.overflow;
  }
  const auto objective = update.pin2pin_objective ? Params::Json(*update.pin2pin_objective) : Params::Json(nullptr);
  const auto attraction = update.pin2pin_attraction_backend ? Params::Json(*update.pin2pin_attraction_backend) : Params::Json(nullptr);
  const auto backend = update.pin2pin_path_pair_backend ? Params::Json(*update.pin2pin_path_pair_backend) : Params::Json(nullptr);
  gate.last_pair_count = count;
  gate.last_pin2pin_objective = update.pin2pin_objective;
  gate.pin2pin_backend = update.pin2pin_attraction_backend;
  gate.pin2pin_path_pair_backend = update.pin2pin_path_pair_backend;
  const double weight = cfg.timing.pin2pin_weight;
  Params::Json payload{{"artifact", "legacy_net_weight_summary"}, {"artifact_version", 2}, {"status", "updated"},
    {"carrier", "legacy_net_weight"}, {"iteration", update.iteration}, {"update_count", context.update_count},
    {"scheme", cfg.timing.net_weighting_scheme}, {"npaths", update.npaths}, {"pin2pin_endpoint_limit", update.npaths},
    {"pin2pin_endpoint_limit_policy", update.npaths <= 0 ? "all_violating" : "worst_k_endpoint_states"},
    {"pin2pin_path_limit", update.npaths}, {"pin2pin_path_limit_policy", update.npaths <= 0 ? "all_violating" : "worst_k"},
    {"wns", update.timing.wns.detach().item<double>()}, {"tns", update.timing.tns.detach().item<double>()},
    {"net_count", db.net_weights.size()}, {"non_unit_net_weight_count", non_unit}, {"max_net_weight", maximum}, {"min_net_weight", minimum},
    {"pin2pin_pair_count", count}, {"pin2pin_weight", weight}, {"pin2pin_min_weight", cfg.timing.pin2pin_min_weight},
    {"pin2pin_max_weight", cfg.timing.pin2pin_max_weight}, {"pin2pin_accumulate_weight", cfg.timing.pin2pin_accumulate_weight},
    {"pin2pin_pair_reset_interval", 4}, {"pin2pin_pair_reset_before_update", update.pin2pin_pair_reset_before_update},
    {"pin2pin_pair_reset_count", gate.pin2pin_pair_reset_count},
    {"pin2pin_pair_reset_update_counts", gate.pin2pin_pair_reset_update_counts},
    {"pin2pin_observed_weight_min", pair_min}, {"pin2pin_observed_weight_max", pair_max}, {"pin2pin_observed_weight_mean", pair_mean},
    {"pin2pin_objective", objective}, {"pin2pin_weighted_objective", update.pin2pin_objective ? Params::Json(*update.pin2pin_objective * weight) : Params::Json(nullptr)},
    {"pin2pin_backend", attraction}, {"pin2pin_path_pair_backend", backend}, {"pin2pin_native_summary", db.pin2pin_weights->last_native_summary},
    {"update_ms", update.update_ms}, {"trigger_policy", "overflow"}, {"trigger_threshold", update.gate_status.threshold},
    {"trigger_overflow", update.gate_status.overflow ? Params::Json(*update.gate_status.overflow) : Params::Json(nullptr)},
    {"update_interval", update.gate_status.update_interval},
    {"update_reason", update.update_reason.empty() ? update.gate_status.reason : update.update_reason}};
  if (context.write_artifact) context.write_artifact(cfg, payload);
  return payload;
}

}  // namespace ecc_placeopt::flows
