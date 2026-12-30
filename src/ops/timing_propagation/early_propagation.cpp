// Hold/min timing: early_propagation.py and early_sparse.py.
//
// Fixed-master LUT branch of early_propagation.py, including per-arc min
// hierarchy, shared electrical slew and qualified hold/removal check identity.

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/ops/timing_propagation/early_propagation.h>
#include <ecc_placeopt/ops/timing_propagation/timing_native.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>

#include <algorithm>
#include <limits>
#include <set>

namespace ecc_placeopt::ops {
namespace {
constexpr double inf = std::numeric_limits<double>::infinity();

template <typename T> HoldLaunchKey key(const T& row) {
  return {row.launch_clock, row.path_tag, row.launch_transition, row.source_type};
}

torch::Tensor ids(const std::vector<int64_t>& values, torch::Device device) {
  return torch::tensor(values, torch::TensorOptions().dtype(torch::kLong).device(device));
}

torch::Tensor unique(const torch::Tensor& values) {
  return std::get<0>(torch::_unique2(values.flatten(), true, false, false));
}

std::array<torch::Tensor, 3> endpoint_metrics(const torch::Tensor& slack, const torch::Tensor& zero) {
  if (!slack.numel()) return {zero, zero, zero};
  auto negative = slack.clamp_max(0), worst = slack.min();
  return {negative.min() + zero, negative.sum() + zero, torch::where(torch::isfinite(worst), worst, zero)};
}
}  // namespace

TimingPair EarlyTimingResult::deficits(double margin_ps) const {
  auto metric = endpoint_metrics((endpoint_slack - margin_ps).clamp_max(0), hold_wns * 0);
  return {-metric[0], -metric[1]};
}

EarlyPropagation::EarlyPropagation(const PlaceDataCollection& data, bool use_native)
    : EarlyPropagation(data.hold_timing_data, {data.timing.start_points, data.timing.end_points, data.timing.clock_pins,
        data.timing.net_flat_arcs, data.timing.net_flat_arcs_start}, use_native) {}

EarlyPropagation::EarlyPropagation(std::shared_ptr<const HoldTimingData> data, EarlyTimingGraph graph, bool use_native)
    : data_(std::move(data)), graph_(std::move(graph)), use_native_(use_native) {
  TORCH_CHECK(data_, "early propagation requires qualified min timing data");
  if (data_->lib_arc_is_latch_data.any().item<bool>()) latch_data_arcs_ = data_->lib_arc_is_latch_data;
  for (const auto& seed : data_->launches) {
    auto found = std::find_if(launch_groups_.begin(), launch_groups_.end(), [&](const auto& group) { return group.first == key(seed); });
    if (found == launch_groups_.end()) launch_groups_.push_back({key(seed), {seed}});
    else found->second.push_back(seed);
  }
}

torch::Tensor EarlyPropagation::merge(TimingPropagation& t, const torch::Tensor& base, const torch::Tensor& pins,
    const torch::Tensor& values, bool slew) {
  return scatter_timing_min(base, pins, values, true, slew ? "hard" : t.timing_aggregation_mode, t.timing_aggregation_tau_ps);
}

EarlyPropagation::CellBranches EarlyPropagation::cell_lanes(TimingPropagation& t, const torch::Tensor& arcs,
    const TimingPair& slews, const TimingPair& caps, bool clock) {
  CellBranches lanes;
  const bool use_surrogate = t.cell_modeling_active && (!clock || t.clk2q_cell_modeling_active)
      && t.cell_modeling_timing_owner && t.surrogate_size_var_getter && t.surrogate_vt_var_getter;
  torch::Tensor size_var, vt_var;
  if (use_surrogate) {
    size_var = t.surrogate_size_var_getter();
    vt_var = t.surrogate_vt_var_getter();
  }
  for (int output = 0; output < 2; ++output) for (int input = 0; input < 2; ++input) {
    auto allowed = (arcs.select(1, 4) == (input == output ? 1 : -1)) | (arcs.select(1, 4) == 0);
    if (clock) allowed = allowed & ((arcs.select(1, 5) == (input == 0 ? 1 : -1)) | (arcs.select(1, 5) == 0));
    auto rows = arcs.index({allowed});
    auto source = rows.select(1, 0).to(torch::kLong), sink = rows.select(1, 1).to(torch::kLong);
    auto source_slew = slews[input].index({source}), reachable = torch::isfinite(source_slew);
    auto safe = torch::where(reachable, source_slew, torch::zeros_like(source_slew));
    auto cells = rows.select(1, 2).to(torch::kLong), libarcs = rows.select(1, 3).to(torch::kLong);
    auto load = caps[output].index({sink});
    auto delay = t.lut_entry_vectorized(cells, safe, load, libarcs,
      output == 0 ? t.arcs_info.r_delay_luts : t.arcs_info.f_delay_luts);
    auto slew = t.lut_entry_vectorized(cells, safe, load, libarcs,
      output == 0 ? t.arcs_info.r_trans_luts : t.arcs_info.f_trans_luts);
    if (use_surrogate && libarcs.numel()) {
      const auto delay_type = output == 0 ? 1 : 0;
      const auto trans_type = output == 0 ? 3 : 2;
      auto types = torch::full({libarcs.numel()}, delay_type, libarcs.options());
      auto surrogate_delay = t.cell_modeling_timing_owner->forward(
          sink, safe, load, libarcs, types, size_var, vt_var);
      if (surrogate_delay.valid_mask.defined() && surrogate_delay.valid_mask.any().item<bool>()) {
        delay = torch::where(surrogate_delay.valid_mask, surrogate_delay.values, delay);
      }
      types.fill_(trans_type);
      auto surrogate_slew = t.cell_modeling_timing_owner->forward(
          sink, safe, load, libarcs, types, size_var, vt_var);
      if (surrogate_slew.valid_mask.defined() && surrogate_slew.valid_mask.any().item<bool>()) {
        slew = torch::where(surrogate_slew.valid_mask, surrogate_slew.values, slew);
      }
    }
    if (latch_data_arcs_.defined()) {
      auto blocked = (libarcs >= 0) & latch_data_arcs_.index({libarcs.clamp_min(0)});
      delay = torch::where(blocked, inf, delay);
    }
    lanes.push_back({source, torch::where(reachable, delay, inf), torch::where(reachable, slew, inf),
      allowed.nonzero().flatten(), arcs.select(1, 1).to(torch::kLong),
      arcs.size(1) > 8 ? rows.select(1, 8).bitwise_and(1 << (2 * input + output)) != 0 : torch::Tensor(), input, output});
  }
  return lanes;
}

TimingLanes EarlyPropagation::cell_updates(TimingPropagation& t, const CellBranches& lanes, const TimingPair& arrivals) {
  TimingLanes result;
  for (int edge = 0; edge < 2; ++edge) {
    std::vector<torch::Tensor> rows, candidates, slews;
    for (const auto& lane : lanes) if (lane.output_edge == edge) {
      auto value = arrivals[lane.input_edge].index({lane.source}) + lane.delay;
      rows.push_back(lane.rows);
      candidates.push_back(lane.arrival_mask.defined() ? torch::where(lane.arrival_mask, value, inf) : value);
      slews.push_back(lane.slew);
    }
    auto empty = torch::full({lanes[0].arc_sinks.numel()}, inf, arrivals[edge].options());
    result[edge] = merge(t, empty, torch::cat(rows), torch::cat(candidates));
    result[edge+2] = merge(t, empty, torch::cat(rows), torch::cat(slews), true);
  }
  return result;
}

TimingLanes EarlyPropagation::apply_cells(TimingPropagation& t, const CellBranches& lanes, const TimingPair& arrivals, const TimingPair& slews) {
  auto updates = cell_updates(t, lanes, arrivals);
  return {merge(t, arrivals[0], lanes[0].arc_sinks, updates[0]), merge(t, arrivals[1], lanes[0].arc_sinks, updates[1]),
          merge(t, slews[0], lanes[0].arc_sinks, updates[2], true), merge(t, slews[1], lanes[0].arc_sinks, updates[3], true)};
}

TimingLanes EarlyPropagation::merge_updates(TimingPropagation& t, const torch::Tensor& outputs, const TimingLanes& pins, const TimingLanes& updates) {
  if (t.timing_aggregation_mode != "avesmooth") {
    auto merged = timing_lanes_native(outputs, {-pins[0], -pins[1], -pins[2], -pins[3]},
      {-updates[0], -updates[1], -updates[2], -updates[3]}, t.timing_aggregation_mode == "smooth", t.timing_aggregation_tau_ps);
    for (auto& lane : merged) lane = -lane;
    return merged;
  }
  TimingLanes result;
  for (int lane = 0; lane < 4; ++lane) result[lane] = merge(t, pins[lane], outputs, updates[lane], lane > 1);
  return result;
}

TimingLanes EarlyPropagation::apply_nets(TimingPropagation& t, const torch::Tensor& arcs, const TimingPair& arrivals,
    const TimingPair& slews, const TimingPair& delays, const TimingPair& impulses) {
  TimingLanes updates;
  auto source = arcs.select(1, 0).to(torch::kLong), sink = arcs.select(1, 1).to(torch::kLong);
  const bool native = use_native_ && t.use_lut_2d_native_op_for_tensor(arrivals[0]);
  if (native) {
    auto rs = torch::where(torch::isfinite(slews[0]), slews[0], 0), fs = torch::where(torch::isfinite(slews[1]), slews[1], 0);
    const auto n = t.num_pins;
    updates = net_aat_native(arcs, {arrivals[0], arrivals[1], rs, fs,
      delays[0].slice(0, 0, n), delays[1].slice(0, 0, n), impulses[0].slice(0, 0, n), impulses[1].slice(0, 0, n)}, SLEW_SQRT_EPS);
    ++native_dispatch[1];
  }
  for (int edge = 0; edge < 2; ++edge) {
    auto source_slew = slews[edge].index({source}), valid = torch::isfinite(source_slew);
    if (!native) {
      updates[edge] = arrivals[edge].index({source}) + delays[edge].index({sink});
      auto safe = torch::where(valid, source_slew, 0);
      updates[edge+2] = (safe.square() + impulses[edge].index({sink})).clamp_min(SLEW_SQRT_EPS).sqrt();
    }
    updates[edge+2] = torch::where(valid, updates[edge+2], inf);
  }
  if (native) return merge_updates(t, sink, {arrivals[0], arrivals[1], slews[0], slews[1]}, updates);
  return {merge(t, arrivals[0], sink, updates[0]), merge(t, arrivals[1], sink, updates[1]),
          merge(t, slews[0], sink, updates[2], true), merge(t, slews[1], sink, updates[3], true)};
}

torch::Tensor EarlyPropagation::net_arcs(const torch::Tensor& nets) {
  auto starts = graph_.net_arcs_start.index({nets}), counts = graph_.net_arcs_start.index({nets + 1}) - starts;
  auto indices = torch::repeat_interleave(starts - (counts.cumsum(0) - counts), counts);
  indices = indices + torch::arange(indices.numel(), indices.options());
  return graph_.net_arcs.index({indices});
}

TimingLanes EarlyPropagation::launch(TimingPropagation& t, const HoldLaunchKey& launch_key,
    const std::vector<HoldLaunch>& seeds, const TimingPair& caps) {
  TimingLanes pins;
  for (auto& lane : pins) lane = torch::full({t.num_pins}, inf, caps[0].options());
  const auto source_type = std::get<3>(launch_key), transition = std::get<2>(launch_key);
  for (int edge = 0; edge < 2; ++edge) {
    std::vector<int64_t> selected;
    std::vector<double> arrivals, slews;
    for (const auto& seed : seeds) {
      if (source_type == 1 && seed.data_transition == (edge == 0 ? 1 : -1)) {
        selected.push_back(seed.start_pin); arrivals.push_back(seed.arrival_ps); slews.push_back(seed.slew_ps);
      } else if (source_type == 2 && edge == (transition == 1 ? 0 : 1)) {
        selected.push_back(seed.launch_pin); arrivals.push_back(seed.launch_time_ps); slews.push_back(seed.launch_slew_ps);
      }
    }
    auto index = ids(selected, t.device);
    pins[edge].index_put_({index}, torch::tensor(arrivals, caps[0].options()));
    pins[edge+2].index_put_({index}, torch::tensor(slews, caps[0].options()));
  }
  if (source_type == 2) {
    auto start = t.flat_inst_arcs_by_level_start[0].item<int64_t>(), end = t.flat_inst_arcs_by_level_start[1].item<int64_t>();
    auto arcs = t.flat_inst_arcs_by_level.slice(0, start, end).clone();
    arcs.select(1, 0).copy_(graph_.clock_pins.index({arcs.select(1, 0).to(torch::kLong)}));
    std::vector<int64_t> outputs;
    for (const auto& seed : seeds) outputs.push_back(seed.start_pin);
    arcs = arcs.index({torch::isin(arcs.select(1, 1), ids(outputs, t.device))});
    pins = apply_cells(t, cell_lanes(t, arcs, {pins[2], pins[3]}, caps, true), {pins[0], pins[1]}, {pins[2], pins[3]});
  }
  return pins;
}

EarlyTimingResult EarlyPropagation::forward_scalar(TimingPropagation& t, const TimingPair& delays, const TimingPair& impulses, const TimingPair& caps) {
  std::vector<std::pair<HoldLaunchKey, TimingPair>> domains;
  std::vector<TimingPair> seed_slews;
  for (const auto& [launch_key, seeds] : launch_groups_) {
    auto pins = launch(t, launch_key, seeds, caps);
    domains.push_back({launch_key, {pins[0], pins[1]}}); seed_slews.push_back({pins[2], pins[3]});
  }
  TimingPair slews{torch::full({t.num_pins}, inf, caps[0].options()), torch::full({t.num_pins}, inf, caps[0].options())};
  for (int edge = 0; edge < 2; ++edge) if (!seed_slews.empty()) {
    std::vector<torch::Tensor> values;
    for (const auto& value : seed_slews) values.push_back(value[edge]);
    slews[edge] = torch::stack(values).amin(0);
  }
  const auto& offsets = t.flat_inst_arcs_by_level_start;
  auto clock_arcs = t.flat_inst_arcs_by_level.slice(0, offsets[0].item<int64_t>(), offsets[1].item<int64_t>());
  auto starts = graph_.start_points.to(torch::kLong), input_mask = ~torch::isin(starts, clock_arcs.select(1, 1));
  for (int edge = 0; edge < 2; ++edge) {
    slews[edge] = slews[edge].clone();
    slews[edge].index_put_({starts.index({input_mask})}, data_->input_slew.select(1, edge).to(caps[0].options()).index({input_mask}));
  }
  auto nets_forward = [&](const torch::Tensor& nets) {
    auto arcs = net_arcs(nets);
    const auto old_slews = slews;
    for (auto& [launch_key, arrival] : domains) {
      auto result = apply_nets(t, arcs, arrival, old_slews, delays, impulses);
      arrival = {result[0], result[1]}; slews = {result[2], result[3]};
    }
  };
  nets_forward(unique(t.pin_net.index({starts})));
  for (int64_t level = 1; level < offsets.numel() - 1; ++level) {
    auto arcs = t.flat_inst_arcs_by_level.slice(0, offsets[level].item<int64_t>(), offsets[level+1].item<int64_t>());
    if (!arcs.size(0)) continue;
    const auto old_slews = slews;
    CellBranches branches;
    for (auto& [launch_key, arrival] : domains) {
      auto tables = cell_lut_tables(t.arcs_info);
      TimingLanes result;
      const bool owner_active = t.cell_modeling_active && t.cell_modeling_timing_owner
          && t.surrogate_size_var_getter && t.surrogate_vt_var_getter;
      if (use_native_ && !owner_active && t.use_lut_2d_native_op_for_tensor(arrival[0]) && tables) {
        auto updates = cell_aat_native(arcs, {arrival[0], arrival[1], old_slews[0], old_slews[1],
          caps[0].slice(0, 0, t.num_pins), caps[1].slice(0, 0, t.num_pins)}, *tables,
          t.timing_aggregation_mode == "smooth", 1. / t.timing_aggregation_tau_ps, true);
        if (latch_data_arcs_.defined()) {
          auto libarcs = arcs.select(1, 3).to(torch::kLong), blocked = (libarcs >= 0) & latch_data_arcs_.index({libarcs.clamp_min(0)});
          updates = torch::cat({torch::where(blocked.unsqueeze(1), inf, updates.slice(1, 0, 2)), updates.slice(1, 2)}, 1);
        }
        result = merge_updates(t, arcs.select(1, 1), {arrival[0], arrival[1], old_slews[0], old_slews[1]},
          {updates.select(1, 0), updates.select(1, 1), updates.select(1, 2), updates.select(1, 3)});
        ++native_dispatch[0];
      } else {
        if (branches.empty()) branches = cell_lanes(t, arcs, old_slews, caps, false);
        result = apply_cells(t, branches, arrival, old_slews);
      }
      arrival = {result[0], result[1]}; slews = {result[2], result[3]};
    }
    nets_forward(unique(t.pin_net.index({arcs.select(1, 1).to(torch::kLong)})));
  }
  return evaluate(t, std::move(domains), slews, caps[0]);
}

void EarlyPropagation::prepare_checks(TimingPropagation& t, const torch::Tensor& reference, bool sparse) {
  const auto& checks = t.endpoints_timing_check_arcs;
  const void* cur_ptr = checks.defined() ? checks.const_data_ptr() : nullptr;
  const std::vector<int64_t> cur_shape = checks.defined() ? checks.sizes().vec() : std::vector<int64_t>{};
  if (check_pointer_ == cur_ptr && check_shape_ == cur_shape && endpoint_pins_.defined()) return;
  std::vector<int64_t> endpoints, edges, domains, removal, has_check, context_rows, check_rows;
  std::vector<double> required, capture_slew;
  std::map<std::tuple<int64_t, int64_t, int64_t>, std::vector<std::pair<int64_t, int64_t>>> rows_by_check;
  if (checks.defined() && checks.dim() == 2 && checks.size(0) > 0) {
    auto cpu_checks = checks.to(torch::kCPU, torch::kLong).contiguous();
    const auto table = cpu_checks.accessor<int64_t, 2>();
    for (int64_t row = 0; row < checks.size(0); ++row) {
      rows_by_check[{table[row][0], table[row][1], table[row][6]}].push_back({row, table[row][5]});
    }
  }
  for (size_t i = 0; i < data_->contexts.size(); ++i) {
    const auto& c = data_->contexts[i];
    const auto edge = c.data_transition == 1 ? 0 : 1;
    const bool has_lib_check = hold_context_has_liberty_check(c.check_type);
    endpoints.push_back(c.endpoint_pin); edges.push_back(edge);
    removal.push_back(c.check_type == kTimingCheckClassRemoval);
    has_check.push_back(has_lib_check);
    // IO and inferred clock-gating hold rows keep a complete constant required time.
    // Only Liberty hold/removal checks subtract the nominal check_time_ps and add a live LUT value.
    required.push_back(has_lib_check ? (c.required_ps - c.check_time_ps) : c.required_ps);
    capture_slew.push_back(c.capture_slew_ps);
    if (!sparse) {
      auto group = std::find_if(launch_groups_.begin(), launch_groups_.end(), [&](const auto& item) { return item.first == key(c); });
      TORCH_CHECK(group != launch_groups_.end(), "ECC hold context has no matching min launch domain");
      domains.push_back(group - launch_groups_.begin());
    }
    if (!has_lib_check) continue;
    const auto before = check_rows.size();
    for (const auto& [row, trigger] : rows_by_check[{c.capture_pin, c.endpoint_pin, c.check_type}]) {
      if ((trigger == 0 || trigger == c.capture_transition) && data_->check_valid[row][edge].item<bool>()) {
        context_rows.push_back(i); check_rows.push_back(row);
      }
    }
    TORCH_CHECK(check_rows.size() > before, "live hold context lost its qualified library check identity");
  }
  endpoint_pins_ = ids(endpoints, t.device); edges_ = ids(edges, t.device); domains_ = ids(domains, t.device);
  removal_ = ids(removal, t.device).to(torch::kBool); has_check_ = ids(has_check, t.device).to(torch::kBool);
  required_base_ = torch::tensor(required, reference.options()); capture_slew_ = torch::tensor(capture_slew, reference.options());
  check_contexts_ = ids(context_rows, t.device); check_rows_ = ids(check_rows, t.device);
  check_pointer_ = cur_ptr; check_shape_ = cur_shape;
}

EarlyTimingResult EarlyPropagation::evaluate(TimingPropagation& t, std::vector<std::pair<HoldLaunchKey, TimingPair>> domains,
    const TimingPair& slews, const torch::Tensor& reference, const torch::Tensor& context_arrival) {
  prepare_checks(t, reference, context_arrival.defined());
  auto arrival = torch::empty({0}, reference.options());
  const auto count = static_cast<int64_t>(data_->contexts.size());
  if (count) {
    if (context_arrival.defined()) arrival = context_arrival;
    else {
      std::vector<torch::Tensor> values;
      for (const auto& [launch_key, pair] : domains) values.push_back(torch::stack({pair[0], pair[1]}));
      arrival = torch::stack(values).index({domains_, edges_, endpoint_pins_});
    }
    TORCH_CHECK(torch::isfinite(arrival).all().item<bool>(), "qualified hold endpoint is unreachable in its launch domain");
  }
  auto live_check = torch::full({count}, inf, reference.options());
  if (check_contexts_.numel() > 0) {
    for (int edge = 0; edge < 2; ++edge) {
      auto selected = edges_.index({check_contexts_}) == edge;
      if (!selected.any().item<bool>()) continue;
      auto contexts = check_contexts_.index({selected}), rows = t.endpoints_timing_check_arcs.index({check_rows_.index({selected})});
      const auto& lut = edge == 0 ? t.arcs_info.r_check_luts : t.arcs_info.f_check_luts;
      auto libarcs = rows.select(1, 3).to(torch::kLong);
      TORCH_CHECK(lut.valid_arc_mask.index({libarcs}).all().item<bool>(), "live min check has no valid LUT for the active master/edge");
      auto check = t.lut_entry_vectorized(rows.select(1, 2).to(torch::kLong), capture_slew_.index({contexts}),
        slews[edge].index({endpoint_pins_.index({contexts})}), libarcs, lut);
      live_check = torch::scatter_reduce(live_check, 0, contexts, check, "amin", true);
    }
  }
  TORCH_CHECK(torch::isfinite(live_check.index({has_check_})).all().item<bool>(), "live hold check produced unavailable timing values");
  live_check = torch::where(has_check_, live_check, torch::zeros_like(live_check));
  auto slack = arrival - required_base_ - live_check, zero = reference.sum() * 0;
  EarlyTimingResult result;
  result.context_slack = slack; result.arrivals = std::move(domains); result.slews = slews;
  for (int removal = 0; removal < 2; ++removal) {
    auto selected = removal_ == static_cast<bool>(removal);
    auto per_pin = merge(t, torch::full({t.num_pins}, inf, reference.options()), endpoint_pins_.index({selected}), slack.index({selected}));
    auto per_endpoint = per_pin.index({graph_.end_points.to(torch::kLong)});
    auto metrics = endpoint_metrics(per_endpoint, zero);
    auto violations = (per_endpoint < 0).sum();
    if (!removal) {
      result.endpoint_slack = per_endpoint;
      result.hold_wns = metrics[0]; result.hold_tns = metrics[1]; result.hold_worst = metrics[2]; result.hold_violations = violations;
    } else {
      result.removal_wns = metrics[0]; result.removal_tns = metrics[1]; result.removal_worst = metrics[2]; result.removal_violations = violations;
    }
  }
  return result;
}

EarlyTimingResult EarlyPropagation::forward(TimingPropagation& t, const TimingPair& delays, const TimingPair& impulses, const TimingPair& caps) {
  if (latch_data_arcs_.defined()) latch_data_arcs_ = latch_data_arcs_.to(t.device);
  return data_->sparse_view ? forward_sparse(t, delays, impulses, caps) : forward_scalar(t, delays, impulses, caps);
}


// early_sparse.py: min state DAG, independent min electrical groups, dynamic
// Liberty checks and context pairing. Fixed-master, static net provider branch.

void EarlyPropagation::prepare_sparse(TimingPropagation& t) {
  sparse_ = std::make_unique<SparseTimingSchedule>(data_->sparse_view, t.flat_inst_arcs_by_level, t.device, t.dtype);
  const auto& view = *data_->sparse_view;
  context_states_ = view.context_state.to(t.device);
  std::vector<int64_t> edges;
  for (const auto& c : data_->contexts) edges.push_back(c.data_transition == 1 ? 0 : 1);
  context_edges_ = ids(edges, t.device);
  receiver_states_ = (view.state_role == 0).nonzero().flatten().to(t.device);
  const auto clock_end = t.flat_inst_arcs_by_level_start[1].item<int64_t>();
  auto clock_outputs = t.flat_inst_arcs_by_level.slice(0, 0, clock_end).select(1, 1).to(torch::kCPU, torch::kLong);
  auto starts = graph_.start_points.to(torch::kCPU, torch::kLong);
  auto inputs = ~torch::isin(starts, clock_outputs);
  std::vector<int64_t> input_rows(sparse_->num_pins, -1);
  for (int64_t i = 0; i < starts.numel(); ++i) if (inputs[i].item<bool>()) input_rows.at(starts[i].item<int64_t>()) = i;
  const auto& pins = view.state_pin;
  const auto& seeds = view.state_seed;
  const auto& groups = view.state_slew_group;
  for (int edge = 0; edge < 2; ++edge) {
    std::set<std::pair<int64_t, int64_t>> pairs;
    for (int64_t state = 0; state < pins.numel(); ++state) {
      const auto row = input_rows.at(pins[state].item<int64_t>());
      if (row >= 0 && seeds[state][edge].item<bool>()) pairs.emplace(groups[state].item<int64_t>(), row);
    }
    std::vector<int64_t> selected_groups, rows;
    for (const auto& [group, row] : pairs) { selected_groups.push_back(group); rows.push_back(row); }
    input_slew_indices_[edge] = {ids(selected_groups, t.device), ids(rows, t.device)};
  }
}

EarlyTimingResult EarlyPropagation::forward_sparse(TimingPropagation& t, const TimingPair& delays,
    const TimingPair& impulses, const TimingPair& caps) {
  if (!sparse_ || sparse_->device != t.device || sparse_->dtype != t.dtype) prepare_sparse(t);
  auto& model = *sparse_;
  const auto tables = cell_lut_tables(t.arcs_info);
  auto cells = [&](const SparseTimingLevel& level, const TimingLanes& pins, const TimingPair& local_caps) {
    auto arcs = level.cell.clone();
    arcs.slice(1, 2, 8).copy_(t.flat_inst_arcs_by_level.index({level.base_cells}).slice(1, 2, 8));
    if (use_native_ && tables) {
      auto updates = cell_aat_native(arcs, {pins[0], pins[1], pins[2], pins[3], local_caps[0], local_caps[1]},
        *tables, t.timing_aggregation_mode == "smooth", 1. / t.timing_aggregation_tau_ps, model.early).slice(1, 0, 4);
      if (latch_data_arcs_.defined()) {
        auto blocked = latch_data_arcs_.index({arcs.select(1, 3).to(torch::kLong)});
        updates = torch::cat({torch::where(blocked.unsqueeze(1), inf, updates.slice(1, 0, 2)), updates.slice(1, 2)}, 1);
      }
      ++native_dispatch[0];
      return updates;
    }
    auto branches = cell_lanes(t, arcs, {pins[2], pins[3]}, local_caps, true);
    auto updates = cell_updates(t, branches, {pins[0], pins[1]});
    return torch::stack({updates[0], updates[1], updates[2], updates[3]}, 1);
  };
  auto nets = [&](const SparseTimingLevel& level, const TimingLanes& pins, const TimingPair& net_delays, const TimingPair& net_impulses) {
    if (use_native_) {
      ++native_dispatch[1];
      return net_aat_native(level.net, {pins[0], pins[1], pins[2], pins[3], net_delays[0].index({level.pins}),
        net_delays[1].index({level.pins}), net_impulses[0].index({level.pins}), net_impulses[1].index({level.pins})}, 1e-8);
    }
    auto source = level.net.select(1, 0), sinks = level.pins.index({level.net.select(1, 1)});
    return TimingLanes{pins[0].index({source}) + net_delays[0].index({sinks}), pins[1].index({source}) + net_delays[1].index({sinks}),
      (pins[2].index({source}).square() + net_impulses[0].index({sinks})).clamp_min(1e-8).sqrt(),
      (pins[3].index({source}).square() + net_impulses[1].index({sinks})).clamp_min(1e-8).sqrt()};
  };
  auto initial_slew = torch::full({2, model.num_slew_groups}, inf, caps[0].options());
  for (int edge = 0; edge < 2; ++edge) {
    const auto& indices = input_slew_indices_[edge];
    initial_slew[edge].index_put_({indices[0]}, data_->input_slew.select(1, edge).to(caps[0].options()).index({indices[1]}));
  }
  auto lanes = model.propagate({}, caps, delays, impulses, t.timing_aggregation_mode == "smooth", t.timing_aggregation_tau_ps,
                              cells, nets, nullptr, nullptr, {}, initial_slew);
  auto arrivals = torch::stack({lanes[0], lanes[1]}, 1);
  auto context_arrival = arrivals.index({context_states_, context_edges_});
  TimingPair slews;
  for (int edge = 0; edge < 2; ++edge) {
    slews[edge] = -scatter_slew_max(torch::full({t.num_pins}, -inf, caps[0].options()),
      model.state_pin.index({receiver_states_}), -lanes[edge+2].index({receiver_states_}));
  }
  auto result = evaluate(t, {}, slews, caps[0], context_arrival);
  result.state_arrivals = arrivals;
  return result;
}

}  // namespace ecc_placeopt::ops
