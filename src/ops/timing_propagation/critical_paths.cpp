// Critical paths and pruning: timing_propagation.py path extraction and
// traversal pruning, critical_endpoint_pruning.py, criticality.py and
// timing_path_report.py.
//
// timing_propagation.py: consume snapshots and dispatch native path extraction.

#include <ecc_placeopt/ops/timing_propagation/critical_paths.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <ecc_placeopt/ops/timing_propagation/timing_reports.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <unordered_set>

namespace ecc_placeopt::ops {

TimingPathBatch TimingPropagation::extract_setup_critical_paths(int64_t global_k, int64_t max_depth, double tolerance) {
  return extract_critical_paths_from_snapshot(consume_critical_path_snapshot(), global_k, max_depth, tolerance, false);
}

TimingPathBatch TimingPropagation::extract_pin2pin_critical_paths(int64_t global_k, int64_t max_depth, double tolerance) {
  return extract_critical_paths_from_snapshot(consume_critical_path_snapshot(), global_k, max_depth, tolerance, true);
}

TimingPathBatch TimingPropagation::extract_critical_paths_from_snapshot(const TimingSnapshot& snapshot, int64_t global_k,
    int64_t max_depth, double tolerance, bool include_recovery) {
  TimingPathBatch batch;
  if (sparse_timing_view) {
    TORCH_CHECK(sparse_runtime_ && std::holds_alternative<SparseTimingSnapshot>(snapshot), "sparse path snapshot timing view is stale");
    batch = sparse_runtime_->topology().extract(std::get<SparseTimingSnapshot>(snapshot), global_k, max_depth, tolerance, include_recovery);
  } else {
    TORCH_CHECK(std::holds_alternative<ScalarTimingSnapshot>(snapshot), "critical path snapshot graph contract is stale");
    const auto& state = std::get<ScalarTimingSnapshot>(snapshot);
    TORCH_CHECK(state.aggregation_mode == "hard", "critical path snapshot does not use hard aggregation");
    TORCH_CHECK(state.topology_epoch == critical_path_topology_epoch, "critical path snapshot topology epoch is stale");
    if (!setup_critical_path_extractor_) {
      for (const auto* tensor : {&flat_inst_arcs_by_level, &pin_pred_start, &pin_pred_pin, &pin_pred_arc_id, &start_points})
        TORCH_CHECK(tensor->defined() && tensor->numel(), "critical path extractor missing compact topology tensors");
      auto cpu = [](const torch::Tensor& value) { return value.detach().cpu().to(torch::kInt32).contiguous(); };
      setup_critical_path_extractor_ = std::make_unique<SetupCriticalPathExtractor>(cpu(flat_inst_arcs_by_level), cpu(pin_pred_start),
        cpu(pin_pred_pin), cpu(pin_pred_arc_id), cpu(start_points), critical_path_topology_epoch);
    }
    auto pins = state.endpoint_pins, tests = state.endpoint_test_ids;
    auto rise = state.endpoint_slack[0], fall = state.endpoint_slack[1];
    const auto recovery_count = include_recovery ? state.recovery_endpoint_pins.numel() : 0;
    if (recovery_count) {
      pins = torch::cat({pins, state.recovery_endpoint_pins});
      tests = torch::cat({tests, torch::full({recovery_count}, -1, tests.options())});
      rise = torch::cat({rise, state.recovery_slack[0]}); fall = torch::cat({fall, state.recovery_slack[1]});
    }
    if (timing_setup_margin_ps > 0.0) {
      rise = rise - timing_setup_margin_ps;
      fall = fall - timing_setup_margin_ps;
    }
    static_cast<CriticalPathBatch&>(batch) = setup_critical_path_extractor_->extract(pins, tests, rise, fall,
      state.arrivals[0], state.arrivals[1], state.net_delays[0], state.net_delays[1], state.cell_delays[0], state.cell_delays[1],
      state.cell_delays[2], state.cell_delays[3], global_k, max_depth, tolerance);
    last_critical_path_extraction_stats = {{"snapshot_transfer_ms", state.transfer_ms}, {"snapshot_bytes", state.bytes},
      {"recovery_endpoint_count", recovery_count}};
  }
  if (sparse_timing_view) last_critical_path_extraction_stats = Params::Json::object();
  last_critical_path_extraction_stats.update({{"backend", sparse_timing_view ? "cpp_openmp_sparse_transition_aware" : "cpp_openmp_transition_aware"},
    {"topology_epoch", batch.topology_epoch}, {"failing_state_count", batch.failing_state_count},
    {"selected_state_count", batch.selected_state_count}, {"valid_path_count", batch.valid_path_count},
    {"invalid_path_count", batch.invalid_path_count}, {"max_residual_ps", batch.max_residual_ps.numel() ? batch.max_residual_ps.max().item<double>() : 0.},
    {"extraction_runtime_ms", batch.extraction_runtime_ms}, {"state_domain", include_recovery ? "setup_plus_recovery" : "setup_only"}});
  return batch;
}


// timing_propagation.py:get_critical_paths (5718-5910). Keep the effective
// Python fallback for exports without legacy pin-pair arc arrays. This path
// follows physical predecessor slack; it is separate from the sparse
// transition-aware snapshot contract used by Pin2Pin.
std::vector<std::vector<int64_t>> TimingPropagation::get_critical_paths(const torch::Tensor& endpoints,
    int64_t k, int64_t max_depth, double slack_epsilon) const {
  auto live_or = [](const torch::Tensor& full, const torch::Tensor& snapshot) { return full.defined() ? full : snapshot; };
  auto slack = live_or(pin_slack, pin_slack_live_snapshot);
  auto rise_slack = live_or(pin_rslack, pin_rslack_live_snapshot), fall_slack = live_or(pin_fslack, pin_fslack_live_snapshot);
  auto rise_aat = live_or(pin_rAAT, pin_rAAT_live_snapshot), fall_aat = live_or(pin_fAAT, pin_fAAT_live_snapshot);
  TORCH_CHECK(slack.defined() && rise_slack.defined() && fall_slack.defined() && rise_aat.defined() && fall_aat.defined(),
    "timing propagation must run before extracting critical paths");
  auto sinks = endpoints.detach().to(torch::kCPU, torch::kInt32).reshape({-1}).contiguous();
  if (!sinks.numel()) return {};
  const auto epsilon = slack_epsilon > 0. ? slack_epsilon : 1e-3;
  // The pybind call in the reference rejects None for an absent/empty pair
  // array, before entering the native function. Do not replace it with an
  // empty tensor and accidentally change the chosen extraction algorithm.
  auto present = [](const torch::Tensor& tensor) { return tensor.defined() && tensor.numel() > 0; };
  if (present(pin_pair_arc_keys) && present(flat_pin_pair_arc_start) && present(flat_pin_pair_arc_indices)) {
    try {
      return std::get<0>(dreamplace::extract_critical_paths(sinks, k, start_points.cpu(), rise_aat.detach().cpu(), fall_aat.detach().cpu(),
        rise_slack.detach().cpu(), fall_slack.detach().cpu(), slack.detach().cpu(), flat_pin_to_graph_reverse.cpu(), flat_pin_to_graph_start_reverse.cpu(),
        pin_pair_arc_keys.detach().to(torch::kCPU, torch::kInt32), flat_pin_pair_arc_start.detach().to(torch::kCPU, torch::kInt32),
        flat_pin_pair_arc_indices.detach().to(torch::kCPU, torch::kInt32), max_depth, epsilon));
    } catch (const c10::Error& error) { std::clog << "legacy critical path extraction uses fallback: " << error.what_without_backtrace() << '\n'; }
  }
  auto offsets = flat_pin_to_graph_start_reverse.detach().to(torch::kCPU, torch::kLong).contiguous();
  auto edges = flat_pin_to_graph_reverse.detach().to(torch::kCPU, torch::kLong).contiguous();
  const auto pins = offsets.numel() - 1, limit = max_depth > 0 ? max_depth : pins;
  auto rslack = rise_slack.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  auto fslack = fall_slack.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  auto raat = rise_aat.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  auto faat = fall_aat.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  auto starts = start_points.detach().to(torch::kCPU, torch::kLong).contiguous();
  std::vector<bool> start_mask(pins, false);
  for (int64_t i = 0; i < starts.numel(); ++i) {
    const auto pin = starts.const_data_ptr<int64_t>()[i];
    if (pin >= 0 && pin < pins) start_mask[pin] = true;
  }
  const auto* begin = offsets.const_data_ptr<int64_t>();
  const auto* predecessors = edges.const_data_ptr<int64_t>();
  std::vector<std::vector<int64_t>> paths;
  for (int64_t i = 0; i < sinks.numel(); ++i) {
    auto pin = static_cast<int64_t>(sinks.const_data_ptr<int32_t>()[i]);
    if (pin < 0 || pin >= pins) { paths.emplace_back(); continue; }
    const bool rise = rslack.const_data_ptr<double>()[pin] <= fslack.const_data_ptr<double>()[pin];
    const auto* slacks = rise ? rslack.const_data_ptr<double>() : fslack.const_data_ptr<double>();
    const auto* arrivals = rise ? raat.const_data_ptr<double>() : faat.const_data_ptr<double>();
    double current_slack = slacks[pin];
    std::vector<int64_t> path{pin};
    std::unordered_set<int64_t> visited{pin};
    for (int64_t steps = 0; steps < limit; ++steps) {
      if (pin < 0 || pin >= pins || start_mask[pin] || begin[pin] >= begin[pin + 1]) break;
      int64_t best = -1;
      double best_slack = INFINITY, best_gap = INFINITY, best_arrival = -INFINITY;
      for (auto edge = begin[pin]; edge < begin[pin + 1]; ++edge) {
        const auto pred = predecessors[edge];
        if (pred < 0 || pred >= pins || visited.count(pred)) continue;
        const auto pred_slack = slacks[pred], gap = std::abs(pred_slack - current_slack), arrival = arrivals[pred];
        bool improved = pred_slack < best_slack - epsilon;
        if (!improved && std::abs(pred_slack - best_slack) <= epsilon) {
          improved = gap < best_gap - epsilon || (std::abs(gap - best_gap) <= epsilon && arrival > best_arrival + epsilon);
        }
        if (improved) { best = pred; best_slack = pred_slack; best_gap = gap; best_arrival = arrival; }
      }
      if (best < 0) break;
      pin = best; current_slack = slacks[pin]; path.push_back(pin); visited.insert(pin);
    }
    std::reverse(path.begin(), path.end()); paths.push_back(std::move(path));
  }
  return paths;
}

// critical_endpoint_pruning.py: top-k/window union, hysteresis/full refresh,
// finite endpoint filtering and deterministic summary over the full domain.

DynamicCriticalEndpointSelector::DynamicCriticalEndpointSelector(int64_t top, double window,
    int64_t interval, int64_t hysteresis, int64_t full_interval)
    : top_k(top), refresh_interval(interval), hysteresis_interval(hysteresis),
      full_refresh_interval(full_interval), slack_window_ps(window) {
  TORCH_CHECK(top_k > 0, "top_k must be positive");
  TORCH_CHECK(!(slack_window_ps < 0.), "slack_window_ps must be non-negative");
  TORCH_CHECK(refresh_interval > 0, "refresh_interval must be positive");
  TORCH_CHECK(hysteresis_interval >= 0, "hysteresis_interval must be non-negative");
  TORCH_CHECK(full_refresh_interval >= 0, "full_refresh_interval must be non-negative");
}

bool DynamicCriticalEndpointSelector::should_refresh(int64_t iteration) const {
  return iteration % refresh_interval == 0;
}

std::pair<std::set<int64_t>, Params::Json> DynamicCriticalEndpointSelector::refresh(int64_t iteration,
    const torch::Tensor& endpoint_ids, const torch::Tensor& endpoint_slack_ps) {
  auto ids = endpoint_ids.detach().cpu().to(torch::kLong).reshape({-1}).contiguous();
  auto slacks = endpoint_slack_ps.detach().cpu().to(torch::kFloat64).reshape({-1}).contiguous();
  return refresh(iteration, std::vector<int64_t>(ids.const_data_ptr<int64_t>(), ids.const_data_ptr<int64_t>() + ids.numel()),
    std::vector<double>(slacks.const_data_ptr<double>(), slacks.const_data_ptr<double>() + slacks.numel()));
}

std::pair<std::set<int64_t>, Params::Json> DynamicCriticalEndpointSelector::refresh(int64_t iteration,
    const std::vector<int64_t>& endpoints, const std::vector<double>& slacks) {
  TORCH_CHECK(endpoints.size() == slacks.size(), "endpoint_ids and endpoint_slack_ps must have the same length");
  const auto previous = active_endpoint_ids;
  std::vector<std::pair<double, int64_t>> finite;
  for (size_t i = 0; i < endpoints.size(); ++i) if (std::isfinite(slacks[i])) finite.emplace_back(slacks[i], endpoints[i]);
  std::stable_sort(finite.begin(), finite.end());
  std::set<int64_t> top, window, hysteresis, full, active;
  if (!finite.empty()) {
    const auto threshold = finite[0].first + slack_window_ps;
    std::set<int64_t> valid;
    for (size_t i = 0; i < finite.size(); ++i) {
      const auto [slack, pin] = finite[i];
      valid.insert(pin);
      if (i < static_cast<size_t>(top_k)) top.insert(pin);
      if (slack <= threshold) window.insert(pin);
    }
    auto base = top;
    base.insert(window.begin(), window.end());
    if (full_refresh_interval > 0 && iteration > 0 && iteration % full_refresh_interval == 0) full = valid;
    for (const auto& [pin, selected] : last_selected_iteration) {
      if (iteration - selected <= hysteresis_interval && valid.count(pin)) hysteresis.insert(pin);
    }
    active = base;
    active.insert(hysteresis.begin(), hysteresis.end()); active.insert(full.begin(), full.end());
    for (auto pin : base) last_selected_iteration[pin] = iteration;
    for (auto pin : full) last_selected_iteration[pin] = iteration;
    const auto cutoff = iteration - std::max(hysteresis_interval, refresh_interval);
    for (auto it = last_selected_iteration.begin(); it != last_selected_iteration.end();) {
      if (it->second < cutoff || !valid.count(it->first)) it = last_selected_iteration.erase(it);
      else ++it;
    }
    for (auto pin : base) hysteresis.erase(pin);
    for (auto pin : full) hysteresis.erase(pin);
  }
  int64_t overlap = 0;
  for (auto pin : active) overlap += previous.count(pin);
  Params::Json wns, tns;
  if (!finite.empty()) {
    wns = finite[0].first;
    double sum = 0.;
    for (const auto& [slack, pin] : finite) sum += std::min(slack, 0.);
    tns = sum;
  }
  active_endpoint_ids = active;
  last_stats = {{"iteration", iteration}, {"active_endpoint_count", active.size()},
    {"previous_active_endpoint_count", previous.size()}, {"active_overlap_count", overlap},
    {"active_overlap_fraction", previous.empty() ? Params::Json(nullptr) : Params::Json(double(overlap) / previous.size())},
    {"selected_by_top_k_count", top.size()}, {"selected_by_slack_window_count", window.size()},
    {"selected_by_hysteresis_count", hysteresis.size()}, {"selected_by_full_refresh_count", full.size()},
    {"full_endpoint_count", finite.size()}, {"full_endpoint_wns_ps", wns}, {"full_endpoint_tns_ps", tns}};
  return {active, last_stats};
}


// timing_propagation.py: endpoint selection, traversal refresh and loss mask.
namespace {
torch::Tensor cpu_int(const torch::Tensor& value) { return value.detach().cpu().to(torch::kInt32).contiguous(); }
}  // namespace

DynamicCriticalEndpointSelector& TimingPropagation::ensure_critical_endpoint_selector() {
  if (!critical_endpoint_selector) critical_endpoint_selector = std::make_unique<DynamicCriticalEndpointSelector>(
    critical_endpoint_top_k, critical_endpoint_slack_window_ps, critical_endpoint_refresh_interval,
    critical_endpoint_hysteresis_interval, critical_endpoint_full_refresh_interval);
  return *critical_endpoint_selector;
}

void TimingPropagation::update_critical_endpoint_pruning_state(int64_t iteration) {
  if (critical_endpoint_pruning_mode != "dynamic") {
    last_active_endpoint_ids.clear();
    last_critical_endpoint_pruning_stats = {{"mode", critical_endpoint_pruning_mode}, {"applied", false}, {"iteration", iteration}};
    return;
  }
  if (!last_endpoint_slack_tensor.defined() || !last_endpoint_ids_tensor.defined()) {
    last_active_endpoint_ids.clear();
    last_critical_endpoint_pruning_stats = {{"mode", "dynamic"}, {"applied", false}, {"iteration", iteration},
      {"missing_reason", "endpoint_slack_or_ids_unavailable"}};
    return;
  }
  auto& selector = ensure_critical_endpoint_selector();
  Params::Json stats;
  if (selector.should_refresh(iteration) || selector.active_endpoint_ids.empty()) {
    auto refreshed = selector.refresh(iteration, last_endpoint_ids_tensor.to(last_endpoint_slack_tensor.device()), last_endpoint_slack_tensor.detach());
    stats = std::move(refreshed.second); stats["refreshed"] = true;
  } else {
    stats = selector.last_stats; stats["iteration"] = iteration; stats["refreshed"] = false;
  }
  stats["mode"] = "dynamic"; stats["applied"] = true;
  last_active_endpoint_ids.assign(selector.active_endpoint_ids.begin(), selector.active_endpoint_ids.end());
  last_critical_endpoint_pruning_stats = std::move(stats);
}

Params::Json TimingPropagation::empty_traversal_pruning_stats(std::optional<int64_t> iteration, const std::string& reason) const {
  return {{"enabled", critical_endpoint_pruning_mode == "dynamic"}, {"applied", false},
    {"iteration", iteration ? Params::Json(*iteration) : Params::Json(nullptr)},
    {"refresh_interval", traversal_pruning_refresh_interval}, {"refreshed_this_iteration", false},
    {"active_endpoint_count", 0}, {"active_inst_count", 0}, {"active_arc_count", 0}, {"dropped_arc_count", 0},
    {"parallel_task_count", 0}, {"per_level_kept_counts", Params::Json::array()}, {"preparation_runtime_ms", nullptr},
    {"ordering", "original_flat_topological_order"},
    {"topology_source", traversal_pruner_topology_source_.empty() ? Params::Json(nullptr) : Params::Json(traversal_pruner_topology_source_)}, {"reason", reason}};
}

CriticalEndpointTraversalPruner& TimingPropagation::ensure_scalar_traversal_pruner() {
  if (!traversal_pruner_) {
    traversal_pruner_ = std::make_unique<CriticalEndpointTraversalPruner>(cpu_int(flat_inst_arcs_by_level),
      cpu_int(flat_inst_arcs_by_level_start), cpu_int(pin_pred_start), cpu_int(pin_pred_pin), cpu_int(pin_pred_arc_id),
      cpu_int(start_points), cpu_int(pin2node_map));
    traversal_pruner_topology_source_ = "compact_csr";
  }
  return *traversal_pruner_;
}

void TimingPropagation::refresh_traversal_pruning_state(int64_t iteration) {
  const bool enabled = critical_endpoint_pruning_mode == "dynamic";
  if (!enabled || last_active_endpoint_ids.empty()) {
    last_traversal_pruning_result.reset();
    last_traversal_pruning_stats = empty_traversal_pruning_stats(iteration, enabled ? "no_active_endpoints" : "disabled");
    return;
  }
  const bool selector_refreshed = last_critical_endpoint_pruning_stats.value("refreshed", false);
  const bool due = !last_traversal_pruning_iteration || iteration - *last_traversal_pruning_iteration >= traversal_pruning_refresh_interval;
  const bool refreshed = !last_traversal_pruning_result || selector_refreshed || due;
  if (sparse_timing_view) traversal_pruner_topology_source_ = "sparse_state_predecessor_csr";
  else ensure_scalar_traversal_pruner();
  if (refreshed) {
    const auto endpoints = torch::tensor(last_active_endpoint_ids, torch::kInt32);
    SparseTraversalResult result;
    if (sparse_timing_view) result = sparse_runtime_->topology().refresh(endpoints);
    else {
      auto native = traversal_pruner_->refresh(endpoints);
      result = {native.kept_flat_arc_indices, native.kept_level_offsets, native.kept_counts_by_level,
        native.kept_pin_indices, native.active_inst_count, native.active_arc_count, native.dropped_arc_count,
        native.parallel_task_count, native.preparation_runtime_ms};
    }
    last_traversal_pruning_result = std::make_shared<SparseTraversalResult>(std::move(result));
    last_traversal_pruning_iteration = iteration;
  }
  const auto& result = *last_traversal_pruning_result;
  const auto counts = result.kept_counts_by_level.to(torch::kLong).contiguous();
  const auto* values = counts.const_data_ptr<int64_t>();
  last_traversal_pruning_stats = {{"enabled", true}, {"applied", true}, {"iteration", iteration},
    {"refresh_interval", traversal_pruning_refresh_interval}, {"refreshed_this_iteration", refreshed},
    {"active_endpoint_count", last_active_endpoint_ids.size()}, {"active_inst_count", result.active_inst_count},
    {"active_arc_count", result.active_arc_count}, {"dropped_arc_count", result.dropped_arc_count},
    {"parallel_task_count", result.parallel_task_count}, {"per_level_kept_counts", std::vector<int64_t>(values, values + counts.numel())},
    {"preparation_runtime_ms", refreshed ? result.preparation_runtime_ms : 0.},
    {"ordering", "original_flat_topological_order"}, {"topology_source", traversal_pruner_topology_source_},
    {"reason", refreshed ? "refreshed" : "reused"}};
}

std::optional<EndpointIncidenceResult> TimingPropagation::compute_active_endpoint_incidence(const torch::Tensor& active_endpoint_ids) {
  auto endpoints = active_endpoint_ids.defined() ? active_endpoint_ids : torch::tensor(last_active_endpoint_ids, torch::kInt32);
  if (sparse_timing_view) {
    TORCH_CHECK(sparse_runtime_, "sparse incidence requires a completed timing forward");
    traversal_pruner_topology_source_ = "sparse_state_predecessor_csr";
    auto& graph = sparse_runtime_->topology();
    if (!endpoints.numel()) return std::nullopt;
    return graph.endpoint_incidence(cpu_int(endpoints));
  }
  for (const auto* value : {&flat_inst_arcs_by_level, &flat_inst_arcs_by_level_start, &start_points, &pin2node_map,
                           &pin_pred_start, &pin_pred_pin, &pin_pred_arc_id}) if (!value->defined()) return std::nullopt;
  auto& graph = ensure_scalar_traversal_pruner();
  if (!endpoints.numel()) return std::nullopt;
  return graph.endpoint_incidence(cpu_int(endpoints));
}

Params::Json CriticalEndpointPruningSelection::to_json() const {
  Params::Json metadata{
      {"mode", mode},
      {"applied", applied},
      {"active_endpoint_count", active_endpoint_count},
      {"selected_endpoint_wns_ps", selected_endpoint_wns_ps.defined() ? Params::Json(selected_endpoint_wns_ps.item<double>()) : Params::Json(nullptr)},
      {"selected_endpoint_tns_ps", selected_endpoint_tns_ps.defined() ? Params::Json(selected_endpoint_tns_ps.item<double>()) : Params::Json(nullptr)},
      {"full_endpoint_wns_ps", full_endpoint_wns_ps.defined() ? Params::Json(full_endpoint_wns_ps.item<double>()) : Params::Json(nullptr)},
      {"full_endpoint_tns_ps", full_endpoint_tns_ps.defined() ? Params::Json(full_endpoint_tns_ps.item<double>()) : Params::Json(nullptr)},
  };
  if (applied) metadata["selector_stats"] = selector_stats;
  return metadata;
}

TimingPair TimingPropagation::effective_setup_wns_tns(
    const torch::Tensor& full_wns, const torch::Tensor& full_tns) const {
  if (timing_setup_margin_ps > 0.0 && last_endpoint_slack_tensor.defined()
      && last_endpoint_slack_tensor.numel() > 0) {
    auto zero = full_wns * 0.;
    auto negative = (last_endpoint_slack_tensor.reshape({-1}) - timing_setup_margin_ps).clamp_max(0);
    return {negative.min() + zero, negative.sum() + zero};
  }
  return {full_wns, full_tns};
}

std::tuple<torch::Tensor, torch::Tensor, CriticalEndpointPruningSelection> TimingPropagation::select_critical_endpoint_timing(
    const torch::Tensor& full_wns, const torch::Tensor& full_tns) const {
  auto [eff_wns, eff_tns] = effective_setup_wns_tns(full_wns, full_tns);
  CriticalEndpointPruningSelection metadata;
  metadata.mode = critical_endpoint_pruning_mode;
  metadata.full_endpoint_wns_ps = full_wns.detach();
  metadata.full_endpoint_tns_ps = full_tns.detach();
  if (critical_endpoint_pruning_mode != "dynamic" || !last_endpoint_slack_tensor.defined() ||
      !last_endpoint_ids_tensor.defined() || last_active_endpoint_ids.empty()) {
    return {eff_wns, eff_tns, std::move(metadata)};
  }
  auto ids = last_endpoint_ids_tensor.to(last_endpoint_slack_tensor.device()).reshape({-1});
  auto active = torch::tensor(last_active_endpoint_ids, ids.options());
  auto mask = (ids.unsqueeze(1) == active.unsqueeze(0)).any(1);
  if (mask.numel() != last_endpoint_slack_tensor.numel() || !mask.any().item<bool>()) {
    return {eff_wns, eff_tns, std::move(metadata)};
  }
  auto selected = last_endpoint_slack_tensor.reshape({-1}).index({mask});
  if (timing_setup_margin_ps > 0.0) selected = selected - timing_setup_margin_ps;
  auto negative = selected.clamp_max(0), wns = negative.min(), tns = negative.sum();
  metadata.applied = true;
  metadata.active_endpoint_count = selected.numel();
  metadata.selected_endpoint_wns_ps = wns.detach();
  metadata.selected_endpoint_tns_ps = tns.detach();
  metadata.selector_stats = last_critical_endpoint_pruning_stats;
  return {wns, tns, std::move(metadata)};
}

Params::Json TimingPropagation::build_critical_endpoint_pruning_artifact(int64_t iteration) const {
  if (critical_endpoint_pruning_mode != "dynamic") return nullptr;
  Params::Json summary{{"full_endpoint_count", 0}, {"selected_endpoint_wns_ps", nullptr}, {"selected_endpoint_tns_ps", nullptr},
    {"full_endpoint_wns_ps", nullptr}, {"full_endpoint_tns_ps", nullptr}};
  if (last_endpoint_slack_tensor.defined() && last_endpoint_ids_tensor.defined()) {
    auto slack = last_endpoint_slack_tensor.detach().reshape({-1});
    auto ids = last_endpoint_ids_tensor.detach().to(slack.device()).reshape({-1});
    if (slack.numel() && ids.numel() == slack.numel()) {
      auto finite = torch::isfinite(slack);
      if (finite.any().item<bool>()) {
        slack = slack.index({finite}); ids = ids.index({finite});
        auto negative = slack.clamp_max(0);
        summary["full_endpoint_count"] = slack.numel();
        summary["full_endpoint_wns_ps"] = negative.min().item<double>(); summary["full_endpoint_tns_ps"] = negative.sum().item<double>();
        if (!last_active_endpoint_ids.empty()) {
          auto active = torch::tensor(last_active_endpoint_ids, ids.options());
          auto selected = (ids.unsqueeze(1) == active.unsqueeze(0)).any(1);
          if (selected.any().item<bool>()) {
            auto selected_negative = slack.index({selected}).clamp_max(0);
            summary["selected_endpoint_wns_ps"] = selected_negative.min().item<double>();
            summary["selected_endpoint_tns_ps"] = selected_negative.sum().item<double>();
          }
        }
      }
    }
  }
  const auto& stats = last_critical_endpoint_pruning_stats;
  const auto& traversal = last_traversal_pruning_stats;
  std::string decision = "unknown";
  if (stats.contains("refreshed") && stats["refreshed"].is_boolean()) decision = stats["refreshed"].get<bool>() ? "refreshed" : "reused";
  summary.update({{"artifact", "critical_endpoint_pruning_latest"}, {"iteration", iteration}, {"mode", critical_endpoint_pruning_mode},
    {"active_endpoint_count", last_active_endpoint_ids.size()}, {"refresh_interval", critical_endpoint_refresh_interval}, {"refresh_decision", decision},
    {"selection_provenance", {{"owner", "TimingPropagation"}, {"source", "last_endpoint_slack_tensor"}, {"top_k", critical_endpoint_top_k},
      {"slack_window_ps", critical_endpoint_slack_window_ps}, {"hysteresis_interval", critical_endpoint_hysteresis_interval},
      {"full_refresh_interval", critical_endpoint_full_refresh_interval}, {"active_endpoint_id_limit", 1024}}},
    {"active_endpoint_ids", std::vector<int64_t>(last_active_endpoint_ids.begin(), last_active_endpoint_ids.begin() + std::min<size_t>(1024, last_active_endpoint_ids.size()))},
    {"active_endpoint_ids_truncated", last_active_endpoint_ids.size() > 1024}, {"selector_stats", stats},
    {"traversal_pruning_enabled", traversal.value("enabled", false)},
    {"traversal_refresh_interval", traversal.value("refresh_interval", traversal_pruning_refresh_interval)},
    {"traversal_refreshed_this_iteration", traversal.value("refreshed_this_iteration", false)},
    {"traversal_preparation_runtime_ms", traversal.value("preparation_runtime_ms", Params::Json(nullptr))},
    {"traversal_ordering", traversal.value("ordering", std::string("original_flat_topological_order"))}, {"traversal_pruning", traversal}});
  for (const auto key : {"active_endpoint_count", "active_inst_count", "active_arc_count", "dropped_arc_count", "parallel_task_count"})
    summary[std::string("traversal_") + key] = traversal.value(key, Params::Json(0));
  summary["traversal_per_level_kept_counts"] = traversal.value("per_level_kept_counts", Params::Json::array());
  return summary;
}


// criticality.py: physical sink slack and endpoint incidence, without STA rerun.

CriticalityMaps build_criticality_maps_from_timing_outputs(const torch::Tensor& pin_slack,
    const std::optional<EndpointIncidenceResult>& incidence) {
  CriticalityMaps result;
  if (pin_slack.defined()) {
    auto slack = pin_slack.detach().cpu().to(torch::kFloat64).contiguous();
    const auto* values = slack.const_data_ptr<double>();
    for (int64_t i = 0; i < slack.numel(); ++i) result.sink_slack_by_pin.emplace(i, values[i]);
  }
  if (incidence && incidence->pin_endpoint_incidence_count.defined()) {
    auto counts = incidence->pin_endpoint_incidence_count.detach().cpu().to(torch::kLong).contiguous();
    const auto* values = counts.const_data_ptr<int64_t>();
    for (int64_t i = 0; i < counts.numel(); ++i) result.npath_by_pin.emplace(i, values[i]);
  }
  result.summary = {{"criticality_source", "timing_propagation"}, {"sink_slack_map_entry_count", result.sink_slack_by_pin.size()},
    {"npath_map_entry_count", result.npath_by_pin.size()}, {"active_endpoint_count", incidence ? incidence->active_endpoint_count : 0}};
  return result;
}

CriticalityMaps build_criticality_maps_from_timing_op(TimingPropagation& timing, const torch::Tensor& active_endpoint_ids) {
  auto slack = timing.get_pin_slack();
  auto active = active_endpoint_ids;
  if (!active.defined() && !timing.last_active_endpoint_ids.empty()) active = torch::tensor(timing.last_active_endpoint_ids, torch::kLong);
  if (!active.defined() && timing.last_endpoint_ids_tensor.defined() && timing.last_endpoint_slack_tensor.defined() &&
      timing.last_endpoint_ids_tensor.numel() == timing.last_endpoint_slack_tensor.numel()) {
    auto ids = timing.last_endpoint_ids_tensor.detach().cpu().to(torch::kLong).contiguous();
    auto values = timing.last_endpoint_slack_tensor.detach().cpu().to(torch::kFloat64).contiguous();
    std::vector<int64_t> negative;
    std::pair<double, int64_t> worst{std::numeric_limits<double>::infinity(), 0};
    for (int64_t i = 0; i < ids.numel(); ++i) {
      const auto value = values.const_data_ptr<double>()[i];
      if (!std::isfinite(value)) continue;
      const auto endpoint = ids.const_data_ptr<int64_t>()[i];
      worst = std::min(worst, std::pair<double, int64_t>{value, endpoint});
      if (value < timing.timing_setup_margin_ps) negative.push_back(endpoint);
    }
    if (!negative.empty()) active = torch::tensor(negative, torch::kLong);
    else if (std::isfinite(worst.first)) active = torch::tensor({worst.second}, torch::kLong);
  }
  return build_criticality_maps_from_timing_outputs(slack, timing.compute_active_endpoint_incidence(active));
}


// timing_path_report.py: per-step transition/arrival/delay and Liberty report.
namespace {
const std::vector<std::string> fields{
  "path_index", "path_valid", "invalid_reason", "endpoint_pin_id", "endpoint_pin_name", "endpoint_transition",
  "endpoint_slack_ps", "path_max_residual_ps", "step_index", "pin_id", "pin_name", "transition", "cumulative_arrival_ps",
  "pin_slew_ps", "pin_net_cap_pf", "incoming_arc_kind", "incoming_arc_id", "incoming_source_pin_id", "incoming_source_pin_name",
  "incoming_source_transition", "incoming_source_arrival_ps", "incoming_source_slew_ps", "incoming_output_load_pf", "incoming_delay_ps",
  "incoming_reconstructed_arrival_ps", "incoming_residual_ps", "lib_cell_idx", "lib_cell_name", "lib_arc_idx", "lib_arc_from_pin",
  "lib_arc_to_pin", "timing_sense", "timing_type"};

std::string name(const std::vector<std::string>& values, int64_t i) { return i >= 0 && size_t(i) < values.size() ? values[i] : ""; }
const char* transition(int64_t value) { return value == 0 ? "rise" : "fall"; }
torch::Tensor cpu(const torch::Tensor& value) { return value.defined() ? value.detach().cpu() : value; }
torch::Tensor state(const torch::Tensor& live, const torch::Tensor& fallback) { return cpu(live.defined() ? live : fallback); }
std::string reason(int64_t code) {
  static const std::vector<std::string> names{"none", "no_predecessor", "cycle", "max_depth", "residual_tolerance"};
  return code >= 0 && size_t(code) < names.size() ? names[code] : std::to_string(code);
}

// Python float.__str__ chooses the shortest round-trip decimal with even
// midpoint ties, fixed notation for exponents [-4, 16), and a .0 for integers.
// JSON's float printer can choose a different last digit at an exact midpoint.
std::string float_text(double value) {
  char buffer[64];
  auto converted = std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::scientific);
  std::string text(buffer, converted.ptr);
  const auto e = text.find('e');
  if (e == std::string::npos) return text;
  const auto exponent = std::stoi(text.substr(e + 1));
  if (exponent < -4 || exponent >= 16) return text;
  const bool negative = text.front() == '-';
  std::string digits = text.substr(negative ? 1 : 0, e - (negative ? 1 : 0));
  const auto dot = digits.find('.');
  if (dot != std::string::npos) digits.erase(dot, 1);
  const auto position = exponent + 1;
  std::string result;
  if (position <= 0) result = "0." + std::string(-position, '0') + digits;
  else if (size_t(position) >= digits.size()) result = digits + std::string(position - digits.size(), '0') + ".0";
  else { result = digits; result.insert(position, "."); }
  return negative ? "-" + result : result;
}

std::string csv_value(const Params::Json& value) {
  std::string text;
  if (value.is_number_float()) text = float_text(value.get<double>());
  else if (value.is_string()) text = value.get<std::string>();
  else if (value.is_null()) text = "None";
  else if (value.is_boolean()) text = value.get<bool>() ? "True" : "False";
  else text = value.dump();
  if (text.find_first_of(",\"\r\n") == std::string::npos) return text;
  std::string quoted = "\"";
  for (char c : text) { if (c == '"') quoted += '"'; quoted += c; }
  return quoted + '"';
}
}  // namespace

Params::Json build_critical_path_rows(const TimingPathBatch& batch, const TimingPropagation& timing,
    const std::vector<std::string>& pin_names, const torch::Tensor& flat_inst_arcs_by_level,
    const std::vector<std::string>& flat_libcell_names, const std::vector<std::array<std::string, 2>>& flat_libarc_names) {
  auto arcs = cpu(flat_inst_arcs_by_level), offsets = cpu(batch.path_offsets), pins = cpu(batch.path_pins);
  auto transitions = cpu(batch.path_transitions), arc_ids = cpu(batch.path_arc_ids);
  TimingPair arrivals{state(timing.pin_rAAT_live_snapshot, timing.pin_rAAT), state(timing.pin_fAAT_live_snapshot, timing.pin_fAAT)};
  TimingPair slews{state(timing.pin_rtran_live, timing.pin_rtran), state(timing.pin_ftran_live, timing.pin_ftran)};
  TimingPair loads{state(timing.pin_net_cap_rise_live, timing.pin_net_cap_rise), state(timing.pin_net_cap_fall_live, timing.pin_net_cap_fall)};
  TimingPair nets{state(timing.pin_net_delay_rise_live, timing.pin_net_delay_rise), state(timing.pin_net_delay_fall_live, timing.pin_net_delay_fall)};
  TimingLanes cells{cpu(timing.cell_arc_rr_delays), cpu(timing.cell_arc_fr_delays), cpu(timing.cell_arc_rf_delays), cpu(timing.cell_arc_ff_delays)};
  auto path_arrivals = cpu(batch.path_arrivals), path_delays = cpu(batch.path_delays);
  const bool tagged = path_arrivals.defined() && path_arrivals.numel();
  std::vector<torch::Tensor> required{slews[0], slews[1], loads[0], loads[1]};
  if (!tagged) required.insert(required.end(), {arrivals[0], arrivals[1], nets[0], nets[1], cells[0], cells[1], cells[2], cells[3]});
  for (const auto& value : required) TORCH_CHECK(value.defined() && value.numel(), "critical path report requires live timing state");
  Params::Json rows = Params::Json::array();
  int64_t arc_cursor = 0;
  for (int64_t path = 0; path < offsets.numel() - 1; ++path) {
    const auto begin = offsets[path].item<int64_t>(), end = offsets[path+1].item<int64_t>();
    const auto endpoint = batch.endpoint_pins[path].item<int64_t>(), edge = batch.endpoint_transitions[path].item<int64_t>();
    for (int64_t step = 0; step < end - begin; ++step) {
      const auto position = begin + step, pin = pins[position].item<int64_t>(), tr = transitions[position].item<int64_t>();
      const auto arrival = tagged ? path_arrivals[position].item<double>() : arrivals[tr][pin].item<double>();
      Params::Json row = Params::Json::object();
      for (const auto& key : fields) row[key] = "";
      row.update({{"path_index", path}, {"path_valid", int(batch.path_valid[path].item<bool>())},
        {"invalid_reason", reason(batch.invalid_reason[path].item<int64_t>())}, {"endpoint_pin_id", endpoint},
        {"endpoint_pin_name", name(pin_names, endpoint)}, {"endpoint_transition", transition(edge)},
        {"endpoint_slack_ps", batch.endpoint_slacks[path].item<double>()}, {"path_max_residual_ps", batch.max_residual_ps[path].item<double>()},
        {"step_index", step}, {"pin_id", pin}, {"pin_name", name(pin_names, pin)}, {"transition", transition(tr)},
        {"cumulative_arrival_ps", arrival}, {"pin_slew_ps", slews[tr][pin].item<double>()}, {"pin_net_cap_pf", loads[tr][pin].item<double>()},
        {"incoming_arc_kind", "startpoint"}});
      if (step) {
        const auto source_position = position - 1, source = pins[source_position].item<int64_t>();
        const auto source_tr = transitions[source_position].item<int64_t>(), arc_id = arc_ids[arc_cursor++].item<int64_t>();
        const auto source_arrival = tagged ? path_arrivals[source_position].item<double>() : arrivals[source_tr][source].item<double>();
        const auto delay = tagged ? path_delays[arc_cursor-1].item<double>()
          : arc_id == -1 ? nets[tr][pin].item<double>() : cells[tr * 2 + source_tr][arc_id].item<double>();
        const auto reconstructed = source_arrival + delay;
        row.update({{"incoming_arc_kind", arc_id == -1 ? "net" : "cell"}, {"incoming_arc_id", arc_id}, {"incoming_source_pin_id", source},
          {"incoming_source_pin_name", name(pin_names, source)}, {"incoming_source_transition", transition(source_tr)},
          {"incoming_source_arrival_ps", source_arrival}, {"incoming_source_slew_ps", slews[source_tr][source].item<double>()},
          {"incoming_delay_ps", delay}, {"incoming_reconstructed_arrival_ps", reconstructed}, {"incoming_residual_ps", arrival - reconstructed}});
        if (arc_id >= 0) {
          const auto cell = arcs[arc_id][2].item<int64_t>(), lib_arc = arcs[arc_id][3].item<int64_t>();
          const auto ports = lib_arc >= 0 && size_t(lib_arc) < flat_libarc_names.size() ? flat_libarc_names[lib_arc] : std::array<std::string, 2>{};
          row.update({{"incoming_output_load_pf", loads[tr][pin].item<double>()}, {"lib_cell_idx", cell}, {"lib_cell_name", name(flat_libcell_names, cell)},
            {"lib_arc_idx", lib_arc}, {"lib_arc_from_pin", ports[0]}, {"lib_arc_to_pin", ports[1]},
            {"timing_sense", arcs[arc_id][4].item<int64_t>()}, {"timing_type", arcs[arc_id][5].item<int64_t>()}});
        }
      }
      rows.push_back(std::move(row));
    }
  }
  TORCH_CHECK(arc_cursor == arc_ids.numel(), "critical path arc count mismatch: consumed ", arc_cursor, ", have ", arc_ids.numel());
  return rows;
}

Params::Json critical_path_summary(const CriticalPathBatch& batch, const Params::Json& rows) {
  double residual = 0.;
  for (const auto& row : rows) {
    const auto& value = row.at("incoming_residual_ps");
    if (!value.is_number()) continue;
    const auto error = value.get<double>();
    if (std::isfinite(error)) residual = std::max(residual, std::abs(error));
  }
  return {{"status", "ok"}, {"failing_state_count", batch.failing_state_count}, {"selected_state_count", batch.selected_state_count},
    {"valid_path_count", batch.valid_path_count}, {"invalid_path_count", batch.invalid_path_count}, {"row_count", rows.size()},
    {"max_recomputed_edge_residual_ps", residual}, {"topology_epoch", batch.topology_epoch}, {"extraction_runtime_ms", batch.extraction_runtime_ms}};
}

void write_timing_report_csv(const std::filesystem::path& csv_path, const std::vector<std::string>& columns,
                             const Params::Json& rows) {
  if (!csv_path.parent_path().empty()) std::filesystem::create_directories(csv_path.parent_path());
  std::ofstream csv(csv_path, std::ios::binary);
  csv.exceptions(std::ios::failbit | std::ios::badbit);
  for (size_t i = 0; i < columns.size(); ++i) { if (i) csv << ','; csv << columns[i]; }
  csv << "\r\n";
  for (const auto& row : rows) {
    for (size_t i = 0; i < columns.size(); ++i) { if (i) csv << ','; csv << csv_value(row.at(columns[i])); }
    csv << "\r\n";
  }
}

Params::Json write_critical_path_report(const std::filesystem::path& csv_path, const std::filesystem::path& summary_path,
    const CriticalPathBatch& batch, const Params::Json& rows) {
  write_timing_report_csv(csv_path, fields, rows);
  auto summary = critical_path_summary(batch, rows);
  std::ofstream json(summary_path); json.exceptions(std::ios::failbit | std::ios::badbit);
  json << summary.dump(2) << '\n';
  return summary;
}

}  // namespace ecc_placeopt::ops
