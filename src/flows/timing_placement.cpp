// Timing placement flows: flows/timing_topology.py and
// flows/timing_objective_policy.py.

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/flows/timing_placement.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>

#include <algorithm>
#include <cmath>

namespace ecc_placeopt::flows {
namespace {

void publish_rc_arrays(PlaceDataCollection& data, const ops::SteinerTopo& topo) {
  data.conn.net_flat_topo_sort = topo.net_flat_topo_sort;
  data.conn.net_flat_topo_sort_start = topo.net_flat_topo_sort_start;
  data.conn.pin_fa = topo.pin_fa;
  data.conn.flat_pin_to = topo.flat_pin_to;
  data.conn.flat_pin_to_start = topo.flat_pin_to_start;
  data.conn.flat_pin_from = topo.flat_pin_from;
}

template <typename T>
Params::Json opt_json(const std::optional<T>& v) {
  return v ? Params::Json(*v) : Params::Json(nullptr);
}

}  // namespace

TimingTopology& publish_live_timing_topology(const TimingTopologyContext& context,
    const torch::Tensor& new_x, const torch::Tensor& new_y, const std::string& update_kind) {
  auto& data = context.data_collections;
  const auto& topo = *context.op_collections.steiner_topo_op;
  publish_rc_arrays(data, topo);
  TimingTopology state;
  state.topology_update_kind = update_kind;
  state.topology_generation = topo.topology_generation;
  state.topology_frozen = topo.topology_frozen();
  state.frozen_topology_generation = topo.frozen_topology_generation;
  state.net_flat_topo_sort = data.conn.net_flat_topo_sort;
  state.net_flat_topo_sort_start = data.conn.net_flat_topo_sort_start;
  state.pin_fa = data.conn.pin_fa;
  state.flat_pin_to = data.conn.flat_pin_to;
  state.flat_pin_from = data.conn.flat_pin_from;
  state.node_x = new_x.defined() && new_x.is_cuda() ? new_x.detach().cpu() : new_x;
  state.node_y = new_y.defined() && new_y.is_cuda() ? new_y.detach().cpu() : new_y;
  double scale_factor = context.cfg.geometry.scale_factor;
  if (scale_factor == 0.) scale_factor = 1.;
  const double shift_x = context.cfg.geometry.shift_factor[0];
  const double shift_y = context.cfg.geometry.shift_factor[1];
  state.node_x_dbu = (state.node_x.to(torch::kFloat64) / scale_factor + shift_x).round();
  state.node_y_dbu = (state.node_y.to(torch::kFloat64) / scale_factor + shift_y).round();
  state.dbu = context.placedb.dbu;
  data.buffering_timing_topology_dbu = context.placedb.dbu;
  data.buffering_timing_topology_r_unit = context.placedb.r_unit;
  data.buffering_timing_topology_c_unit = context.placedb.c_unit;
  data.buffering_timing_topology_scale_factor = scale_factor;
  data.buffering_timing_topology = std::move(state);
  return *data.buffering_timing_topology;
}

TimingTopology& refresh_live_timing_topology(const TimingTopologyContext& context, const torch::Tensor& pos) {
  auto pin_pos = (*context.op_collections.pin_pos_op)(pos);
  if (context.placedb.gr_sizing) {
    TimingTopology state;
    auto xy = pin_pos.chunk(2);
    state.node_x = xy[0];
    state.node_y = xy[1];
    state.topology_update_kind = "frozen_gr_snapshot";
    context.data_collections.buffering_timing_topology = std::move(state);
    return *context.data_collections.buffering_timing_topology;
  }
  auto& topo = *context.op_collections.steiner_topo_op;
  if (topo.topology_frozen()) {
    auto [new_x, new_y] = topo(pin_pos.cpu().contiguous());
    return publish_live_timing_topology(context, new_x, new_y, "frozen_geometry_forward");
  }
  topo.rebuild_tree(pin_pos.detach().cpu().contiguous());
  return publish_live_timing_topology(context, topo.newx, topo.newy, "topology_rebuild");
}

int64_t freeze_live_timing_topology(const TimingTopologyContext& context, const torch::Tensor& pos) {
  auto& topo = *context.op_collections.steiner_topo_op;
  if (topo.topology_frozen()) return *topo.frozen_topology_generation;
  context.refresh_callback(pos);
  const auto generation = topo.freeze_topology();
  auto& state = *context.data_collections.buffering_timing_topology;
  state.topology_frozen = true;
  state.frozen_topology_generation = generation;
  state.topology_update_kind = "activation_rebuild_and_freeze";
  return generation;
}

void prepare_legacy_net_weight_timing_topology(const TimingTopologyContext& context, const torch::Tensor& pos) {
  auto& topo = *context.op_collections.steiner_topo_op;
  if (context.segment_direct_joint_enabled && topo.topology_frozen()) {
    context.refresh_callback(pos);
    return;
  }
  topo.rebuild_tree((*context.op_collections.pin_pos_op)(pos));
  publish_rc_arrays(context.data_collections, topo);
}

Params::Json TimingGateStatus::to_json() const {
  return {{"enabled", enabled}, {"timing_objective_active", timing_objective_active},
    {"topology_refresh_due", topology_refresh_due}, {"iteration", iteration}, {"interval", interval},
    {"threshold", threshold}, {"overflow", opt_json(overflow)}, {"reason", reason}};
}

Params::Json DiffTdpGateSummary::to_json() const {
  Params::Json out = {
      {"artifact", "diff_tdp_gate_summary"},
      {"artifact_version", 1},
      {"enabled", enabled},
      {"carrier", opt_json(carrier)},
      {"threshold", opt_json(threshold)},
      {"refresh_interval", opt_json(refresh_interval)},
      {"open_count", open_count},
      {"closed_count", closed_count},
      {"interval_skip_count", interval_skip_count},
      {"warmup_skip_count", warmup_skip_count},
      {"invalid_overflow_count", invalid_overflow_count},
      {"disabled_interval_count", disabled_interval_count},
      {"disabled_tdp_count", disabled_tdp_count},
      {"net_weight_reset_count", net_weight_reset_count},
      {"timing_active_step_count", timing_active_step_count},
      {"timing_inactive_step_count", timing_inactive_step_count},
      {"topology_refresh_count", topology_refresh_count},
      {"first_timing_active_iteration", opt_json(first_timing_active_iteration)},
      {"first_timing_active_overflow", opt_json(first_timing_active_overflow)},
      {"last_gate_status", last_gate_status ? last_gate_status->to_json() : Params::Json(nullptr)},
      {"last_reset_iteration", opt_json(last_reset_iteration)},
  };
  if (last_reset_reason) out["last_reset_reason"] = *last_reset_reason;
  return out;
}

Params::Json LegacyNetWeightGateStatus::to_json() const {
  return {
      {"enabled", enabled},
      {"update_due", update_due},
      {"iteration", iteration},
      {"overflow", opt_json(overflow)},
      {"threshold", threshold},
      {"update_interval", update_interval},
      {"reason", reason},
  };
}

Params::Json LegacyNetWeightGateSummary::to_json() const {
  if (!initialized) return Params::Json::object();
  Params::Json out = {
      {"artifact", "legacy_net_weight_gate_summary"},
      {"artifact_version", 1},
      {"enabled", enabled},
      {"scheme", scheme},
      {"trigger_policy", "overflow"},
      {"threshold", threshold},
      {"update_interval", update_interval},
      {"active_step_count", active_step_count},
      {"closed_step_count", closed_step_count},
      {"update_count", update_count},
      {"pin2pin_pair_reset_interval", pin2pin_pair_reset_interval},
      {"pin2pin_pair_reset_count", pin2pin_pair_reset_count},
      {"pin2pin_pair_reset_update_counts", pin2pin_pair_reset_update_counts},
      {"last_pin2pin_pair_reset_before_update", opt_json(last_pin2pin_pair_reset_before_update)},
      {"first_active_iteration", opt_json(first_active_iteration)},
      {"first_active_overflow", opt_json(first_active_overflow)},
      {"first_update_iteration", opt_json(first_update_iteration)},
      {"first_update_overflow", opt_json(first_update_overflow)},
      {"last_gate_status", last_gate_status ? last_gate_status->to_json() : Params::Json(nullptr)},
  };
  if (!pin2pin_pair_reset_reasons.empty()) {
    out["pin2pin_pair_reset_reasons"] = pin2pin_pair_reset_reasons;
  }
  if (last_pair_count) {
    out["last_pair_count"] = *last_pair_count;
    out["last_pin2pin_objective"] = opt_json(last_pin2pin_objective);
    out["pin2pin_backend"] = opt_json(pin2pin_backend);
    out["pin2pin_path_pair_backend"] = opt_json(pin2pin_path_pair_backend);
  }
  return out;
}

std::string timing_placement_carrier(const PlaceOptConfig& cfg) {
  return to_string(cfg.timing.timing_placement_carrier);
}

bool diff_tdp_enabled(const PlaceOptConfig& cfg) {
  return cfg.discrete.placement_sizing_mode != PlacementSizingMode::SizeOnly && cfg.timing.with_sta
    && cfg.timing.differentiable_timing_obj && cfg.timing.diff_timing_driven_placement;
}

bool diff_tdp_uses_direct_loss(const PlaceOptConfig& cfg) {
  return cfg.timing.timing_placement_carrier == TimingCarrierMode::DirectLoss;
}
bool diff_tdp_uses_star_pin_pair(const PlaceOptConfig& cfg) {
  return cfg.timing.timing_placement_carrier == TimingCarrierMode::StarPinPair;
}
bool diff_tdp_uses_gradient_net_weight(const PlaceOptConfig& cfg) {
  return cfg.timing.timing_placement_carrier == TimingCarrierMode::GradientNetWeight;
}
bool diff_tdp_controls_direct_timing_objective(const PlaceOptConfig& cfg) {
  return cfg.discrete.placement_sizing_mode != PlacementSizingMode::SizeOnly && diff_tdp_uses_direct_loss(cfg);
}

bool should_use_live_timing_loss(const PlaceOptConfig& cfg, const TimingGateStatus& step_status) {
  const auto mode = cfg.discrete.placement_sizing_mode;
  const bool configured = (mode == PlacementSizingMode::SizeOnly || mode == PlacementSizingMode::Joint) && cfg.timing.with_sta
    && cfg.timing.differentiable_timing_obj;
  if (mode == PlacementSizingMode::SizeOnly || !diff_tdp_enabled(cfg)) return configured;
  if (!diff_tdp_uses_direct_loss(cfg)) return false;
  return step_status.timing_objective_active;
}

bool should_refresh_live_timing_before_objective(const PlaceOptConfig& cfg, const TimingGateStatus& step_status) {
  return should_use_live_timing_loss(cfg, step_status) && !diff_tdp_enabled(cfg);
}

DiffTdpGateSummary new_diff_tdp_gate_summary(const PlaceOptConfig* cfg) {
  DiffTdpGateSummary summary;
  summary.enabled = cfg && diff_tdp_enabled(*cfg);
  if (cfg) {
    summary.carrier = timing_placement_carrier(*cfg);
    summary.threshold = cfg->timing.timing_topology_enable_overflow_threshold;
    summary.refresh_interval = cfg->timing.timing_topology_refresh_interval;
  }
  return summary;
}

void record_diff_tdp_gate_status(DiffTdpGateSummary& summary, const TimingGateStatus& status) {
  summary.last_gate_status = status;
  if (status.timing_objective_active) {
    ++summary.timing_active_step_count;
  } else {
    ++summary.timing_inactive_step_count;
  }
  if (status.timing_objective_active && !summary.first_timing_active_iteration) {
    summary.first_timing_active_iteration = status.iteration;
    summary.first_timing_active_overflow = status.overflow;
  }
  if (status.topology_refresh_due) ++summary.topology_refresh_count;
  if (status.enabled) {
    ++summary.open_count;
  } else if (status.reason == "overflow_gate") {
    ++summary.closed_count;
  } else if (status.reason == "interval") {
    ++summary.interval_skip_count;
  } else if (status.reason == "warmup_iteration") {
    ++summary.warmup_skip_count;
  } else if (status.reason == "invalid_overflow") {
    ++summary.invalid_overflow_count;
  } else if (status.reason == "disabled_interval") {
    ++summary.disabled_interval_count;
  } else if (status.reason == "disabled_tdp") {
    ++summary.disabled_tdp_count;
  }
}

TimingGateStatus diff_tdp_gate_status(const PlaceOptConfig& cfg, int64_t iteration, const torch::Tensor& overflow,
    bool already_activated) {
  TimingGateStatus status;
  status.iteration = iteration;
  status.interval = cfg.timing.timing_topology_refresh_interval;
  status.threshold = cfg.timing.timing_topology_enable_overflow_threshold;
  if (!diff_tdp_enabled(cfg)) status.reason = "disabled_tdp";
  else if (iteration <= 0) status.reason = "warmup_iteration";
  else if (!overflow.defined() || overflow.numel() != 1) status.reason = "invalid_overflow";
  else {
    status.overflow = overflow.detach().cpu().item<double>();
    if (!already_activated && !(*status.overflow < status.threshold)) status.reason = "overflow_gate";
    else {
      // The overflow crossing activates timing immediately. The interval only
      // schedules later topology refreshes; first activation is forced below.
      status.timing_objective_active = true;
      if (status.interval <= 0) status.reason = "disabled_interval";
      else if (iteration % status.interval != 0) status.reason = "interval";
      else { status.enabled = status.topology_refresh_due = true; status.reason = "ok"; }
    }
  }
  return status;
}

TimingGateStatus freeze_diff_tdp_step_status(const PlaceOptConfig& cfg, int64_t iteration, const torch::Tensor& overflow,
    const TimingGateStatus& previous_status, bool live_timing_topology_initialized, bool already_activated) {
  const bool latched = cfg.timing.timing_keep_during_inflation
      && (already_activated || previous_status.timing_objective_active);
  auto status = diff_tdp_gate_status(cfg, iteration, overflow, latched);
  if (status.timing_objective_active && (!previous_status.timing_objective_active || !live_timing_topology_initialized)) {
    status.enabled = status.topology_refresh_due = true; status.reason = "activation_topology";
  }
  return status;
}

LegacyNetWeightGateSummary reset_legacy_net_weight_gate_summary(const PlaceOptConfig& cfg) {
  LegacyNetWeightGateSummary summary;
  summary.initialized = true;
  summary.enabled = cfg.timing.with_sta && cfg.timing.enable_net_weighting && !diff_tdp_enabled(cfg)
    && cfg.discrete.placement_sizing_mode != PlacementSizingMode::SizeOnly;
  summary.scheme = cfg.timing.net_weighting_scheme;
  summary.threshold = cfg.timing.timing_topology_enable_overflow_threshold;
  summary.update_interval = std::max<int64_t>(1, cfg.timing.net_weighting_update_interval > 0 ? cfg.timing.net_weighting_update_interval : 15);
  return summary;
}

LegacyNetWeightGateStatus legacy_net_weight_gate_status(const PlaceOptConfig& cfg, int64_t iteration,
    const torch::Tensor& overflow, LegacyNetWeightGateSummary& summary, bool& gate_open) {
  if (!summary.initialized) summary = reset_legacy_net_weight_gate_summary(cfg);
  LegacyNetWeightGateStatus status;
  status.iteration = iteration;
  status.threshold = summary.threshold;
  status.update_interval = summary.update_interval;
  if (!summary.enabled) {
    status.reason = "disabled";
  } else if (!overflow.defined() || overflow.numel() != 1) {
    status.reason = "invalid_overflow";
  } else {
    const auto value = overflow.detach().cpu().item<double>();
    status.overflow = value;
    if (!(value < summary.threshold)) {
      status.reason = "overflow_gate";
      ++summary.closed_step_count;
    } else {
      const bool first = !gate_open, due = first || iteration % summary.update_interval == 0;
      status.enabled = true;
      status.update_due = due;
      status.reason = first ? "activation" : due ? "interval" : "between_updates";
      ++summary.active_step_count;
      if (!summary.first_active_iteration) {
        summary.first_active_iteration = iteration;
        summary.first_active_overflow = value;
      }
    }
  }
  gate_open = status.enabled;
  summary.last_gate_status = status;
  return status;
}

double net_weighting_npaths_percent(const PlaceOptConfig& cfg) {
  const double number = cfg.timing.net_weighting_npaths.value_or(0.0);
  TORCH_CHECK(std::isfinite(number) && number >= 0. && number <= 100., "net_weighting_npaths must be a percentage in [0, 100]");
  return number;
}

int64_t net_weighting_npaths_budget(const PlaceOptConfig& cfg, int64_t num_nets) {
  const auto percent = net_weighting_npaths_percent(cfg);
  return percent <= 0. || num_nets <= 0 ? 0 : std::max<int64_t>(1, static_cast<int64_t>(num_nets * percent / 100.));
}

int64_t net_weighting_nendpoints(const PlaceOptConfig& cfg, int64_t num_nets) {
  if (!cfg.timing.net_weighting_nendpoints_explicit && cfg.timing.net_weighting_npaths.has_value()) {
    return net_weighting_npaths_budget(cfg, num_nets);
  }
  const auto count = cfg.timing.net_weighting_nendpoints;
  TORCH_CHECK(count >= 0, "net_weighting_nendpoints must be a non-negative integer");
  return count;
}

}  // namespace ecc_placeopt::flows
