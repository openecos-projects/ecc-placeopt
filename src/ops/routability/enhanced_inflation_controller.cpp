// Port of ops/routability/enhanced_inflation_controller.py:
//   _to_float / _extract_numeric_metrics, snapshots, sync_node_areas,
//   model density state capture/restore, create/ensure_inflation_state,
//   begin/finish_inflation_round, _metric_aliases / get_round_metric,
//   select_best_gr_solution, _detect_low_utilization /
//   prepare_low_util_inflation (never triggers), rollback_inflation_state,
//   should_trigger_enhanced_inflation, get_area_adjust_flags     :1-620
// apply_low_util_target_density returns {} and restore_low_util_inflation
// is a no-op without an expanded budget; neither is ported.

#include <ecc_placeopt/ops/routability/enhanced_inflation_controller.h>

#include <algorithm>
#include <tuple>

namespace ecc_placeopt::ops::routability {

namespace {

/// _to_float(tensor): first element as a Python float
double to_float(const torch::Tensor& value, double fallback = 0.0) {
  if (!value.defined() || value.numel() == 0) return fallback;
  return value.detach().reshape(-1)[0].item<double>();
}

std::vector<std::string> metric_aliases(const std::string& metric_name) {
  static const std::map<std::string, std::vector<std::string>> aliases = {
      {"est_shorts", {"est_shorts", "gr_est_shorts"}},
      {"gr_est_shorts", {"gr_est_shorts", "est_shorts"}},
      {"num_overflow_nets", {"num_overflow_nets", "overflow_nets", "num_ovfl_nets"}},
      {"overflow_nets", {"overflow_nets", "num_overflow_nets", "num_ovfl_nets"}},
      {"gr_wirelength", {"gr_wirelength", "wirelength", "gr_wl"}},
      {"gr_num_vias", {"gr_num_vias", "num_vias", "gr_vias"}},
  };
  auto it = aliases.find(metric_name);
  return it == aliases.end() ? std::vector<std::string>{metric_name} : it->second;
}

}  // namespace

bool is_enhanced_inflation_enabled(const PlaceOptConfig& cfg) {
  return cfg.routability.routability_opt_flag && cfg.routability.enhanced_inflation_flag;
}

bool is_node_areas_sync_enabled(const PlaceOptConfig& cfg) {
  return cfg.routability.inflation_sync_node_areas_flag;
}

int64_t get_inflation_round_limit(const PlaceOptConfig& cfg) {
  return cfg.routability.max_num_area_adjust;
}

InflationGeometrySnapshot capture_inflation_snapshot(const PlaceDataCollection& data, const MacroPlaceDB& placedb) {
  torch::NoGradGuard no_grad;
  const int64_t nm = placedb.num_movable_nodes();
  const int64_t nf = placedb.num_filler_nodes;
  const auto& sx = data.geom.node_size_x;
  const auto& sy = data.geom.node_size_y;
  InflationGeometrySnapshot s;
  s.movable_area = to_float((sx.slice(0, 0, nm) * sy.slice(0, 0, nm)).sum());
  s.filler_area = nf > 0 ? to_float((sx.slice(0, -nf) * sy.slice(0, -nf)).sum()) : 0.0;
  s.target_density = std::max(to_float(data.geom.target_density, 1.0), 1e-12);
  s.total_place_area = (s.movable_area + s.filler_area) / s.target_density;
  s.whitespace_area = s.total_place_area - s.movable_area;
  s.num_filler_nodes = nf;
  return s;
}

bool sync_node_areas(PlaceDataCollection& data, bool enabled) {
  if (!enabled) return false;
  if (!data.geom.node_size_x.defined() || !data.geom.node_size_y.defined()) return false;
  torch::NoGradGuard no_grad;
  auto updated = data.geom.node_size_x * data.geom.node_size_y;
  auto& node_areas = data.geom.node_areas;
  if (!node_areas.defined() || node_areas.sizes() != updated.sizes()) {
    node_areas = updated.detach().clone();
  } else {
    node_areas.copy_(updated.to(node_areas.options()));
  }
  return true;
}

void maybe_capture_model_density_state(InflationState* state, const ModelDensityState& model) {
  if (state == nullptr) return;
  if (!state->original_model_init_density.defined() && model.init_density.defined()) {
    state->original_model_init_density = model.init_density.detach().clone();
  }
  if (!state->original_density_weight_grad_precond.defined() && model.density_weight_grad_precond.defined()) {
    state->original_density_weight_grad_precond = model.density_weight_grad_precond.detach().clone();
  }
  if (!state->original_quad_penalty_coeff.defined() && model.quad_penalty_coeff.defined()) {
    state->original_quad_penalty_coeff = model.quad_penalty_coeff.detach().clone();
  }
}

void restore_model_density_state(const InflationState* state, const ModelDensityState& model) {
  if (state == nullptr) return;
  auto restore = [](const torch::Tensor& saved) { return saved.defined() ? saved.detach().clone() : torch::Tensor(); };
  model.init_density = restore(state->original_model_init_density);
  model.density_weight_grad_precond = restore(state->original_density_weight_grad_precond);
  model.quad_penalty_coeff = restore(state->original_quad_penalty_coeff);
}

InflationState create_inflation_state(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb, const PlaceDataCollection& data) {
  InflationState state;
  state.enabled = cfg.routability.routability_opt_flag;
  state.controller_mode = cfg.routability.enhanced_inflation_flag ? "enhanced_inflation" : "legacy_area_adjust";
  if (state.enabled) state.baseline = capture_inflation_snapshot(data, placedb);
  if (state.baseline && state.controller_mode == "enhanced_inflation") {
    state.target_area = state.baseline->movable_area + state.baseline->filler_area;
  }
  state.current_snapshot = state.baseline;
  return state;
}

InflationState& ensure_inflation_state(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb, PlaceDataCollection& data,
                                       std::optional<InflationState>& slot, int64_t stage_idx) {
  if (!slot) slot = create_inflation_state(cfg, placedb, data);
  auto& state = *slot;
  state.stage_idx = stage_idx;
  if (state.enabled) {
    if (!state.baseline) state.baseline = capture_inflation_snapshot(data, placedb);
    state.current_snapshot = capture_inflation_snapshot(data, placedb);
  }
  return state;
}

InflationRoundRecord& begin_inflation_round(InflationState& state, const PlaceDataCollection& data, const MacroPlaceDB& placedb,
                                            const torch::Tensor& pos, int64_t round_idx, int64_t stage_idx, int64_t iteration,
                                            double overflow, const std::string& route_map_source, bool adjust_area_flag,
                                            bool adjust_route_area_flag, bool adjust_pin_area_flag, const std::string& notes) {
  InflationRoundRecord record;
  record.round_idx = round_idx;
  record.stage_idx = stage_idx;
  record.iteration = iteration;
  record.trigger_overflow = overflow;
  record.route_map_source = route_map_source;
  record.adjust_area_flag_before = adjust_area_flag;
  record.adjust_route_area_flag_before = adjust_route_area_flag;
  record.adjust_pin_area_flag_before = adjust_pin_area_flag;
  record.before = capture_inflation_snapshot(data, placedb);
  record.notes = notes;
  if (pos.defined()) {
    record.trigger_position_snapshot = pos.detach().clone();
    auto physical_snap = pos.detach().clone();
    const auto& cur_sx = data.geom.node_size_x;
    const auto& cur_sy = data.geom.node_size_y;
    const auto& orig_sx = data.geom.original_node_size_x;
    const auto& orig_sy = data.geom.original_node_size_y;
    if (cur_sx.defined() && cur_sy.defined() && orig_sx.defined() && orig_sy.defined()
        && cur_sx.sizes() == orig_sx.sizes() && cur_sy.sizes() == orig_sy.sizes()) {
      const int64_t n = cur_sx.numel();
      if (physical_snap.numel() >= 2 * n) {
        torch::NoGradGuard no_grad;
        physical_snap.slice(0, 0, n).add_(((cur_sx - orig_sx) * 0.5).to(physical_snap.options()));
        physical_snap.slice(0, n, 2 * n).add_(((cur_sy - orig_sy) * 0.5).to(physical_snap.options()));
      }
    }
    record.position_snapshot = std::move(physical_snap);
  }
  // capture_inflation_geometry_backup is dropped again by finish_inflation_round
  // and has no other reader on the migrated paths.
  state.current_round = std::move(record);
  state.current_snapshot = state.current_round->before;
  state.route_round_idx = std::max(state.route_round_idx, state.current_round->round_idx + 1);
  return *state.current_round;
}

InflationRoundRecord* finish_inflation_round(InflationState& state, const PlaceDataCollection& data, const MacroPlaceDB& placedb,
                                             bool adjust_area_flag, bool adjust_route_area_flag, bool adjust_pin_area_flag,
                                             const std::string& status, const std::map<std::string, double>& gr_metrics,
                                             const torch::Tensor& pos) {
  if (!state.current_round) return nullptr;
  auto record = std::move(*state.current_round);
  record.after = capture_inflation_snapshot(data, placedb);
  if (pos.defined()) record.inflated_position_snapshot = pos.detach().clone();
  record.adjust_area_flag_after = adjust_area_flag;
  record.adjust_route_area_flag_after = adjust_route_area_flag;
  record.adjust_pin_area_flag_after = adjust_pin_area_flag;
  for (const auto& [key, value] : gr_metrics) record.gr_metrics[key] = value;
  record.status = status;
  state.current_snapshot = record.after;
  if (status == "applied") state.num_area_adjust += 1;
  state.round_records.push_back(std::move(record));
  state.current_round.reset();
  return &state.round_records.back();
}

std::optional<double> get_round_metric(const InflationRoundRecord& record, const std::string& metric_name) {
  for (const auto& key : metric_aliases(metric_name)) {
    auto it = record.gr_metrics.find(key);
    if (it != record.gr_metrics.end()) return it->second;
  }
  return std::nullopt;
}

const InflationRoundRecord* select_best_gr_solution(InflationState* state, const std::string& metric_name) {
  if (state == nullptr) return nullptr;
  const InflationRoundRecord* best = nullptr;
  for (const auto& record : state->round_records) {
    if (record.status != "applied" || record.stage_idx != state->stage_idx || !record.position_snapshot.defined()) continue;
    const auto metric = get_round_metric(record, metric_name);
    if (!metric) continue;
    // min(..., key=(metric, trigger_overflow, round_idx)): first minimum wins
    if (best == nullptr
        || std::make_tuple(*metric, record.trigger_overflow, record.round_idx)
               < std::make_tuple(*get_round_metric(*best, metric_name), best->trigger_overflow, best->round_idx)) {
      best = &record;
    }
  }
  if (best == nullptr) return nullptr;
  state->selected_round_idx = best->round_idx;
  state->selected_metric_name = metric_name;
  state->selected_metric_value = get_round_metric(*best, metric_name);
  return best;
}

LowUtilContext prepare_low_util_inflation(const InflationState* state, const MacroPlaceDB& placedb,
                                          const PlaceDataCollection& data, const std::map<std::string, double>& gr_metrics) {
  LowUtilContext context;
  context.snapshot = state == nullptr || !state->current_snapshot ? capture_inflation_snapshot(data, placedb)
                                                                  : *state->current_snapshot;
  for (const auto& key : metric_aliases("num_overflow_nets")) {
    auto it = gr_metrics.find(key);
    if (it != gr_metrics.end()) {
      context.overflow_nets = it->second;
      break;
    }
  }
  const double total_nets = std::max<int64_t>(placedb.num_nets(), 1);
  context.filler_ratio = context.snapshot.filler_area / std::max(context.snapshot.movable_area, 1e-12);
  context.overflow_ratio = context.overflow_nets / total_nets;
  context.target_density_before = to_float(data.geom.target_density, context.snapshot.target_density);
  return context;
}

void rollback_inflation_state(PlaceDataCollection& data, InflationState* state, bool sync_areas) {
  {
    torch::NoGradGuard no_grad;
    if (data.geom.original_target_density.defined()) data.geom.target_density.copy_(data.geom.original_target_density);
  }
  sync_node_areas(data, sync_areas);
  if (state == nullptr) return;
  state->current_round.reset();
  if (state->baseline) {
    state->current_snapshot = state->baseline;
    if (state->target_area) state->target_area = state->baseline->movable_area + state->baseline->filler_area;
  }
}

bool should_trigger_enhanced_inflation(const PlaceOptConfig& cfg, int64_t num_area_adjust, double overflow) {
  return is_enhanced_inflation_enabled(cfg) && num_area_adjust < get_inflation_round_limit(cfg)
         && overflow < cfg.routability.node_area_adjust_overflow;
}

AreaAdjustFlags get_area_adjust_flags(const PlaceOptConfig& cfg) {
  return {true,
          cfg.routability.fast_egr_area_adjust_flag || cfg.routability.adjust_gpugr_area_flag
              || cfg.routability.adjust_nctugr_area_flag || cfg.routability.adjust_rudy_area_flag,
          cfg.routability.adjust_pin_area_flag};
}

}  // namespace ecc_placeopt::ops::routability
