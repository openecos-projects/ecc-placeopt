// Sparse timing: sparse_timing.py, sparse_reporting.py, sparse_runtime.py and
// sparse_topology.py.
//
// Equivalent native schedule for sparse_timing.py. All level remaps are built
// once; gathers in propagation retain gradients to physical pin RC vectors.

#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/ops/star_tdp/star_timing_adjoint.h>
#include <ecc_placeopt/ops/timing_propagation/sparse_timing.h>
#include <ecc_placeopt/ops/timing_propagation/action_cell_aat.h>
#include <ecc_placeopt/ops/timing_propagation/discrete_actions.h>
#include <ecc_placeopt/ops/timing_propagation/timing_native.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>
#include <ecc_placeopt/ops/timing_propagation/timing_net_provider.h>

#include "sparse_timing_cuda_graph.h"

#include <chrono>
#include <limits>

namespace ecc_placeopt::ops {
namespace {
using torch::indexing::Slice;
constexpr double infinity = std::numeric_limits<double>::infinity();

torch::Tensor unique(const torch::Tensor& values) {
  return std::get<0>(torch::_unique2(values.flatten(), true, false, false));
}

TimingLanes lanes_from(const torch::Tensor& arrivals, const torch::Tensor& slews) {
  auto a = arrivals.unbind(), s = slews.unbind();
  return {a[0], a[1], s[0], s[1]};
}
}  // namespace

SparseTimingSchedule::SparseTimingSchedule(std::shared_ptr<const SparseTimingView> view_,
                                           const torch::Tensor& base_cell_arcs, torch::Device device_,
                                           torch::ScalarType dtype_, const torch::Tensor& check_mask,
                                           std::string mode, double tau)
    : view(std::move(view_)), device(device_), dtype(dtype_), aggregation_mode(mode.empty() ? "hard" : std::move(mode)),
      aggregation_tau_ps(tau) {
  TORCH_CHECK(view, "sparse timing schedule needs a validated view");
  view->require_supported();
  TORCH_CHECK(tau > 0, "sparse endpoint aggregation tau must be positive");
  early = view->early;
  state_pin = view->state_pin.to(device);
  state_slew_group = view->state_slew_group.to(device);
  num_slew_groups = state_slew_group.numel() ? state_slew_group.max().item<int64_t>() + 1 : 0;
  num_pins = view->pin_state_start.numel() - 1;
  valid = view->state_valid.to(device, torch::kBool);
  all_transitions_valid = valid.all().item<bool>();
  seed = view->state_seed.to(device, torch::kBool);
  reference = view->state_reference.to(device, dtype);
  check_index = view->check_index.to(device);
  check_values = view->check_values.to(device, dtype);
  legal = check_index.select(1, 6).to(torch::kBool);
  if (check_mask.defined()) legal = legal & check_mask.to(device, torch::kBool);
  legal_indices = legal.nonzero().flatten();
  check_state = check_index.index_select(0, legal_indices).select(1, 0);
  check_transition = check_index.index_select(0, legal_indices).select(1, 3);
  auto mapping = torch::_unique2(state_pin.index({check_state}), true, true, false);
  endpoint_pins = std::get<0>(mapping);
  check_to_endpoint = std::get<1>(mapping);
  build_levels(base_cell_arcs);
}

void SparseTimingSchedule::build_levels(const torch::Tensor& base_cell_arcs) {
  struct Group { torch::Tensor rows, offsets, ids, masks; };
  const auto& state_level = view->state_level;
  const int64_t count = state_level.numel() ? std::max<int64_t>(0, state_level.max().item<int64_t>()) + 1 : 1;
  const auto base = base_cell_arcs.to(torch::kCPU, torch::kLong).reshape({-1, 8});
  std::vector<Group> groups;
  torch::Tensor adjustments;
  struct EdgeInput { const char* name; const torch::Tensor* edges; const torch::Tensor* masks; bool is_net; };
  for (const auto& spec : {EdgeInput{"cell_edges", &view->cell_edges, &view->cell_transition_mask, false},
                           EdgeInput{"net_edges", &view->net_edges, &view->net_transition_mask, true},
                           EdgeInput{"slew_only_cell_edges", &view->slew_only_cell_edges, &view->slew_only_cell_transition_mask, false}}) {
    auto edges = *spec.edges;
    auto edge_levels = state_level.index({edges.select(1, 2)});
    TORCH_CHECK((state_level.index({edges.select(1, 1)}) < edge_levels).all().item<bool>(), "sparse ", spec.name, " is not a forward DAG edge");
    auto order = torch::argsort(edge_levels, true, -1, false);
    edges = edges.index({order});
    auto masks = spec.masks->index({order});
    torch::Tensor rows;
    if (!spec.is_net) {
      rows = base.index({edges.select(1, 0)}).clone();
      rows.slice(1, 0, 2).copy_(edges.slice(1, 1));
      rows = torch::cat({rows, masks.unsqueeze(1)}, 1);
    } else {
      rows = edges.slice(1, 1).clone();
      adjustments = view->net_threshold_adjustments.index({order});
    }
    auto offsets = torch::cat({torch::zeros({1}, edges.options()), torch::bincount(edge_levels, {}, count).cumsum(0)});
    groups.push_back({rows, offsets, edges.select(1, 0), masks});
  }
  auto part = [](const torch::Tensor& value, const Group& group, int64_t level) {
    return value.slice(0, group.offsets[level].item<int64_t>(), group.offsets[level+1].item<int64_t>());
  };
  for (int64_t i = 0; i < count; ++i) {
    auto cell = part(groups[0].rows, groups[0], i);
    auto net = part(groups[1].rows, groups[1], i);
    auto slew_only = part(groups[2].rows, groups[2], i);
    if (!cell.size(0) && !net.size(0) && !slew_only.size(0)) continue;
    SparseTimingLevel level;
    level.arrival_cell_count = cell.size(0);
    level.base_cells = torch::cat({part(groups[0].ids, groups[0], i), part(groups[2].ids, groups[2], i)}).to(device);
    cell = torch::cat({cell, slew_only});
    auto states = unique(torch::cat({cell.slice(1, 0, 2).flatten(), net.flatten()}));
    auto slew_map = torch::_unique2(view->state_slew_group.index({torch::cat({cell.select(1, 1), net.select(1, 1)})}), true, true, false);
    cell = cell.clone();
    cell.slice(1, 0, 2).copy_(torch::searchsorted(states, cell.slice(1, 0, 2).contiguous()));
    net = torch::searchsorted(states, net.contiguous());
    auto arrival_destinations = unique(torch::cat({cell.slice(0, 0, level.arrival_cell_count).select(1, 1), net.select(1, 1)}));
    level.states = states.to(device);
    level.pins = view->state_pin.index({states}).to(device);
    level.slew_groups = view->state_slew_group.index({states}).to(device);
    level.cell = cell.to(device); level.net = net.to(device);
    level.net_transition_mask = part(groups[1].masks, groups[1], i).to(device);
    level.arrival_destinations = arrival_destinations.to(device);
    level.arrival_states = states.index({arrival_destinations}).to(device);
    level.slew_destinations = std::get<0>(slew_map).to(device);
    level.slew_index = std::get<1>(slew_map).to(device);
    level.adjustment = part(adjustments, groups[1], i).to(device, dtype);
    levels.push_back(std::move(level));
  }
}

TimingLanes SparseTimingSchedule::propagate(const std::vector<torch::Tensor>& tables, const TimingPair& caps,
                                            const TimingPair& delays, const TimingPair& impulses, bool smooth,
                                            double tau, const SparseCellUpdates& cell_updates,
                                            const SparseNetUpdates& net_updates, std::vector<SparseTimingTrace>* trace,
                                            const SparseArrivalPlan* arrival_plan, const torch::Tensor& initial_arrivals,
                                            const torch::Tensor& initial_slew, StarTimingAdjoint* star_adjoint) const {
  TORCH_CHECK(tau > 0, "sparse timing tau must be positive");
  const double unreachable = early ? infinity : -2e8, empty_slew = early ? infinity : 0.;
  const int sign = early ? -1 : 1;
  auto scatter_slew = [&](const torch::Tensor& dest, const torch::Tensor& index, const torch::Tensor& src) {
    return sign * scatter_slew_max(sign * dest, index, sign * src);
  };
  auto merge = [&](int64_t key, const torch::Tensor& index, const TimingLanes& dest, const TimingLanes& src) {
    if (star_adjoint) return star_adjoint->merge(key, index, dest, src);
    TimingLanes d, s;
    for (int lane = 0; lane < 4; ++lane) d[lane] = sign * dest[lane];
    for (int lane = 0; lane < 4; ++lane) s[lane] = sign * src[lane];
    auto result = timing_lanes_native(index, d, s, smooth, tau);
    for (auto& value : result) value = sign * value;
    return result;
  };
  TimingLanes lanes;
  for (int lane = 0; lane < 4; ++lane) {
    lanes[lane] = torch::where(seed.select(1, lane % 2), reference.select(1, lane), torch::full({}, lane < 2 ? unreachable : empty_slew, reference.options()));
  }
  auto physical_slew = torch::stack({scatter_slew(torch::full({num_slew_groups}, empty_slew, reference.options()), state_slew_group, lanes[2]),
                                    scatter_slew(torch::full({num_slew_groups}, empty_slew, reference.options()), state_slew_group, lanes[3])});
  if (initial_slew.defined()) physical_slew = early ? torch::minimum(physical_slew, initial_slew) : torch::maximum(physical_slew, initial_slew);
  auto arrivals = initial_arrivals.defined() ? initial_arrivals : torch::stack({lanes[0], lanes[1]});
  for (size_t i = 0; i < levels.size(); ++i) {
    const auto& level = levels[i];
    const auto& cell = level.cell;
    const auto& net = level.net;
    const auto n = level.arrival_cell_count;
    lanes = lanes_from(arrivals.index_select(1, level.states), physical_slew.index_select(1, level.slew_groups));
    std::vector<TimingPair> slew_updates;
    torch::Tensor cell_delays, net_delays;
    if (cell.numel()) {
      TimingPair local_caps{caps[0].index({level.pins}), caps[1].index({level.pins})};
      auto updates = cell_updates ? cell_updates(level, lanes, local_caps)
          : cell_aat_native(cell, {lanes[0], lanes[1], lanes[2], lanes[3], local_caps[0], local_caps[1]}, tables, smooth, 1./tau, early);
      auto arrival_cell = cell.slice(0, 0, n);
      if (trace) {
        auto bits = torch::tensor({1, 4, 2, 8}, cell.options());
        cell_delays = torch::where(arrival_cell.select(1, 8).unsqueeze(1).bitwise_and(bits) != 0,
                                   updates.slice(0, 0, n).slice(1, 4, 8), -infinity).detach();
      }
      auto arrival_updates = updates.slice(0, 0, n);
      auto masks = valid.index({level.states.index({arrival_cell.select(1, 1)})});
      masks = masks & torch::stack({arrival_cell.select(1, 8).bitwise_and(5) != 0, arrival_cell.select(1, 8).bitwise_and(10) != 0}, 1);
      arrival_updates = torch::cat({torch::where(masks, arrival_updates.slice(1, 0, 2), unreachable), arrival_updates.slice(1, 2)}, 1);
      if (n) {
        auto selected = arrival_plan ? arrival_updates.index({arrival_plan->at(i).first}) : arrival_updates;
        auto destinations = arrival_plan ? arrival_cell.index({arrival_plan->at(i).first, 1}) : arrival_cell.select(1, 1);
        lanes = merge(2 * i, destinations, lanes,
            {selected.select(1, 0), selected.select(1, 1), selected.select(1, 2), selected.select(1, 3)});
      }
      slew_updates.push_back({torch::cat({arrival_updates.select(1, 2), updates.slice(0, n).select(1, 2)}),
                              torch::cat({arrival_updates.select(1, 3), updates.slice(0, n).select(1, 3)})});
    }
    if (net.numel()) {
      TimingLanes net_lanes = lanes;
      if (early) for (int lane = 2; lane < 4; ++lane) net_lanes[lane] = torch::where(torch::isfinite(lanes[lane]), lanes[lane], 0);
      auto updates = net_updates ? net_updates(level, net_lanes, delays, impulses)
          : net_aat_native(net, {net_lanes[0], net_lanes[1], net_lanes[2], net_lanes[3], delays[0].index({level.pins}),
                                 delays[1].index({level.pins}), impulses[0].index({level.pins}), impulses[1].index({level.pins})}, 1e-8);
      updates = {updates[0] + updates[2] * level.adjustment.select(1, 0), updates[1] + updates[3] * level.adjustment.select(1, 1),
                 updates[2] * level.adjustment.select(1, 2), updates[3] * level.adjustment.select(1, 3)};
      if (trace) net_delays = torch::stack({(updates[0] - net_lanes[0].index({net.select(1, 0)})).detach(),
                                           (updates[1] - net_lanes[1].index({net.select(1, 0)})).detach()}, 1);
      auto masks = valid.index({level.states.index({net.select(1, 1)})}) &
                   torch::stack({level.net_transition_mask.bitwise_and(1) != 0, level.net_transition_mask.bitwise_and(8) != 0}, 1);
      for (int lane = 0; lane < 2; ++lane) updates[lane] = torch::where(masks.select(1, lane), updates[lane], unreachable);
      if (early) for (int lane = 2; lane < 4; ++lane) {
        updates[lane] = torch::where(torch::isfinite(lanes[lane].index({net.select(1, 0)})), updates[lane], infinity);
      }
      TimingLanes selected = updates;
      auto destinations = net.select(1, 1);
      if (arrival_plan) {
        const auto& rows = arrival_plan->at(i).second;
        destinations = destinations.index({rows});
        for (auto& value : selected) value = value.index({rows});
      }
      lanes = merge(2 * i + 1, destinations, lanes, selected);
      slew_updates.push_back({updates[2], updates[3]});
    }
    arrivals = arrivals.index_copy(1, level.arrival_states, torch::stack({lanes[0], lanes[1]}).index_select(1, level.arrival_destinations));
    auto destinations = physical_slew.index_select(1, level.slew_destinations);
    TimingPair slew_values;
    for (int lane = 0; lane < 2; ++lane) {
      std::vector<torch::Tensor> sources;
      for (const auto& update : slew_updates) sources.push_back(update[lane]);
      slew_values[lane] = scatter_slew(destinations[lane], level.slew_index, torch::cat(sources));
    }
    physical_slew = physical_slew.index_copy(1, level.slew_destinations, torch::stack({slew_values[0], slew_values[1]}));
    if (trace) trace->push_back({i, cell_delays, net_delays});
  }
  return lanes_from(arrivals, physical_slew.index_select(1, state_slew_group));
}

SparseTimingResult SparseTimingSchedule::reduce_endpoints(const TimingLanes& lanes, const torch::Tensor& check_lut_values,
    double override_tau_ps, const torch::Tensor& check_required_delta) const {
  TORCH_CHECK(check_lut_values.sizes() == check_values.select(1, 0).sizes(), "sparse check LUT values do not align with native rules");
  auto required = check_values.select(1, 0) + check_values.select(1, 1) * check_lut_values;
  if (check_required_delta.defined()) required = required + check_required_delta;
  auto arrivals = torch::stack({lanes[0], lanes[1]}, 1).index({check_state, check_transition});
  auto slack = required.index_select(0, legal_indices) - arrivals;
  torch::Tensor maximum_violation;
  if (aggregation_mode == "smooth" || override_tau_ps > 0.) {
    const double tau = override_tau_ps > 0. ? override_tau_ps : aggregation_tau_ps;
    auto maximum = torch::full({endpoint_pins.numel()}, -infinity, slack.options());
    maximum.scatter_reduce_(0, check_to_endpoint, -slack, "amax", false);
    auto shifted = ((-slack - maximum.index({check_to_endpoint})) / tau).exp();
    auto total = torch::zeros({endpoint_pins.numel()}, slack.options());
    total.index_add_(0, check_to_endpoint, shifted);
    maximum_violation = maximum + tau * total.log();
  } else maximum_violation = scatter_slew_max(torch::full({endpoint_pins.numel()}, -2e8, slack.options()), check_to_endpoint, -slack);
  auto endpoint_slack = -maximum_violation;
  auto zero = lanes[0].sum() * 0;
  auto wns = endpoint_slack.numel() ? torch::minimum(endpoint_slack.min(), zero) : zero;
  auto tns = endpoint_slack.clamp_max(0).sum();
  return {lanes, required, slack, endpoint_pins, endpoint_slack, wns, tns};
}


// sparse_reporting.py and timing_propagation.py::calculate_cell_rat_level.
// Reporting uses matched state AAT/RAT pairs; it does not score the objective.
namespace {
using torch::indexing::Slice;

TimingPair calculate_cell_rat_level(const SparseTimingSchedule& model, const torch::Tensor& arcs,
                                     const TimingPair& required, const torch::Tensor& delays) {
  const auto in = arcs.select(1, 0), out = arcs.select(1, 1), senses = arcs.select(1, 4);
  const auto positive = senses == 1, negative = senses == -1, non_unate = ~(positive | negative);
  auto rise = torch::full_like(delays.select(1, 0), infinity), fall = rise.clone();
  auto r = required[0], f = required[1];
  rise.index_put_({positive}, r.index({out.index({positive})}) - delays.index({positive, 0}));
  fall.index_put_({positive}, f.index({out.index({positive})}) - delays.index({positive, 3}));
  rise.index_put_({negative}, f.index({out.index({negative})}) - delays.index({negative, 2}));
  fall.index_put_({negative}, r.index({out.index({negative})}) - delays.index({negative, 1}));
  const auto sinks = out.index({non_unate});
  rise.index_put_({non_unate}, torch::minimum(r.index({sinks}) - delays.index({non_unate, 0}), f.index({sinks}) - delays.index({non_unate, 2})));
  fall.index_put_({non_unate}, torch::minimum(r.index({sinks}) - delays.index({non_unate, 1}), f.index({sinks}) - delays.index({non_unate, 3})));
  return {scatter_timing_min(r, in, rise, true, model.aggregation_mode, model.aggregation_tau_ps),
          scatter_timing_min(f, in, fall, true, model.aggregation_mode, model.aggregation_tau_ps)};
}
}  // namespace

torch::Tensor propagate_required(const SparseTimingSchedule& model, const SparseTimingResult& result,
                                  const std::vector<SparseTimingTrace>& trace) {
  torch::NoGradGuard guard;
  auto required = torch::full({model.state_pin.numel(), 2}, 2e8, result.required.options());
  auto keys = model.check_state * 2 + model.check_transition;
  required.view({-1}).scatter_reduce_(0, keys, result.required.index({model.legal}), "amin");
  for (auto it = trace.rbegin(); it != trace.rend(); ++it) {
    const auto& level = model.levels.at(it->level_index);
    TimingPair lanes{required.select(1, 0).index({level.states}), required.select(1, 1).index({level.states})};
    if (it->net_delays.defined()) for (int lane = 0; lane < 2; ++lane) {
      auto updates = torch::where(level.net_transition_mask.bitwise_and(1 << (3 * lane)) != 0,
                                   lanes[lane].index({level.net.select(1, 1)}) - it->net_delays.select(1, lane), infinity);
      lanes[lane] = scatter_timing_min(lanes[lane], level.net.select(1, 0), updates, true, model.aggregation_mode, model.aggregation_tau_ps);
    }
    if (it->cell_delays.defined()) lanes = calculate_cell_rat_level(model, level.cell.slice(0, 0, level.arrival_cell_count), lanes, it->cell_delays);
    required.index_put_({level.states}, torch::stack({lanes[0], lanes[1]}, 1));
  }
  return required;
}

PhysicalTimingProjection physical_projection(const SparseTimingSchedule& model, const SparseTimingResult& result,
                                              const torch::Tensor& state_required) {
  torch::NoGradGuard guard;
  const int64_t count = model.num_pins;
  auto state_arrivals = torch::stack({result.lanes[0], result.lanes[1]}, 1);
  auto arrivals = torch::stack({scatter_slew_max(torch::full({count}, -2e8, state_arrivals.options()), model.state_pin, result.lanes[0]),
                                scatter_slew_max(torch::full({count}, -2e8, state_arrivals.options()), model.state_pin, result.lanes[1])}, 1);
  auto required = torch::full({count, 2}, 2e8, arrivals.options());
  torch::Tensor states, edges, values, slacks;
  if (!state_required.defined()) {
    values = result.required.index_select(0, model.legal_indices);
    slacks = result.check_slack;
    const int64_t num_checks = values.numel();
    if (!num_checks) {
      auto minimum = torch::full({count, 2}, 2e8, arrivals.options());
      return {{arrivals.select(1, 0), arrivals.select(1, 1)}, {required.select(1, 0), required.select(1, 1)}, minimum};
    }
    auto keys = model.state_pin.index({model.check_state}) * 2 + model.check_transition;
    auto minimum = -scatter_slew_max(-required.flatten(), keys, -slacks);
    auto order = torch::arange(num_checks, keys.options());
    auto candidates = torch::where(slacks == minimum.index({keys}), order, num_checks);
    auto first = torch::full({count * 2}, num_checks, keys.options());
    first.scatter_reduce_(0, keys, candidates, "amin", true);
    auto selected = first < num_checks;
    auto safe_rows = torch::where(selected, first, torch::zeros_like(first));
    auto picked_req = torch::where(selected, values.index_select(0, safe_rows), required.flatten()).reshape({count, 2});
    auto arr_by_check = state_arrivals.index({model.check_state, model.check_transition});
    auto picked_arr = torch::where(selected, arr_by_check.index_select(0, safe_rows), arrivals.flatten()).reshape({count, 2});
    return {{picked_arr.select(1, 0), picked_arr.select(1, 1)},
            {picked_req.select(1, 0), picked_req.select(1, 1)},
            minimum.reshape({count, 2})};
  }
  states = torch::arange(model.state_pin.numel(), model.state_pin.options()).repeat_interleave(2);
  edges = torch::arange(2, model.state_pin.options()).repeat({model.state_pin.numel()});
  values = state_required.flatten(); slacks = values - state_arrivals.flatten();
  auto keys = model.state_pin.index({states}) * 2 + edges;
  auto minimum = -scatter_slew_max(-required.flatten(), keys, -slacks);
  auto order = torch::arange(keys.numel(), keys.options());
  auto candidates = torch::where(slacks == minimum.index({keys}), order, keys.numel());
  auto first = torch::full({count * 2}, keys.numel(), keys.options());
  first.scatter_reduce_(0, keys, candidates, "amin", true);
  auto selected = first < keys.numel(), rows = first.index({selected});
  required.flatten().index_put_({selected}, values.index({rows}));
  arrivals.flatten().index_put_({selected}, state_arrivals.index({states.index({rows}), edges.index({rows})}));
  return {{arrivals.select(1, 0), arrivals.select(1, 1)}, {required.select(1, 0), required.select(1, 1)}, minimum.reshape({count, 2})};
}

TimingPair physical_slew(const SparseTimingSchedule& model, const TimingLanes& lanes, int64_t count) {
  return {scatter_slew_max(torch::zeros({count}, lanes[2].options()), model.state_pin, lanes[2]),
          scatter_slew_max(torch::zeros({count}, lanes[3].options()), model.state_pin, lanes[3])};
}

TimingLanes physical_cell_delays(const SparseTimingSchedule& model, const std::vector<SparseTimingTrace>& trace,
                                 int64_t num_base_cell_arcs) {
  torch::NoGradGuard guard;
  auto values = torch::full({num_base_cell_arcs, 4}, -infinity, model.reference.options());
  for (const auto& entry : trace) if (entry.cell_delays.defined()) {
    const auto& level = model.levels.at(entry.level_index);
    values.index_put_({level.base_cells.slice(0, 0, level.arrival_cell_count)}, entry.cell_delays);
  }
  return {values.select(1, 0), values.select(1, 1), values.select(1, 2), values.select(1, 3)};
}


// sparse_runtime.py, static native cell/net provider and full/fast reports.
namespace {

torch::Tensor check_mask(const TimingPropagation& timing) {
  auto checks = timing.sparse_timing_view->check_index.to(timing.device);
  auto mask = torch::ones({checks.size(0)}, checks.options().dtype(torch::kBool));
  if (timing.timing_metric_scope == "setup_only") {
    auto dynamic = checks.select(1, 2) >= 0;
    mask.index_put_({dynamic}, timing.endpoints_timing_check_arcs.index({checks.index({dynamic, 2}), 6}) != 3);
  }
  return mask;
}

SparseTimingResult detached(const SparseTimingResult& source) {
  auto result = source;
  for (auto& lane : result.lanes) lane = lane.detach();
  result.required = result.required.detach(); result.check_slack = result.check_slack.detach();
  result.endpoint_slack = result.endpoint_slack.detach(); result.wns = result.wns.detach(); result.tns = result.tns.detach();
  return result;
}
}  // namespace

SparseTimingRuntime::SparseTimingRuntime(TimingPropagation& timing_)
    : timing(timing_), topology_epoch(timing.critical_path_topology_epoch), view(timing.sparse_timing_view),
      schedule(view, timing.flat_inst_arcs_by_level, timing.device, timing.dtype, check_mask(timing),
               timing.timing_aggregation_mode, timing.timing_aggregation_tau_ps) {
  dynamic_checks_ = torch::nonzero(schedule.legal & (schedule.check_index.select(1, 2) >= 0)).flatten();
  endpoint_validity = torch::zeros({timing.num_pins, 2}, schedule.valid.options());
  const auto legal = schedule.check_index.index({schedule.legal});
  endpoint_validity.index_put_({schedule.state_pin.index({legal.select(1, 0)}), legal.select(1, 3)}, true);
  timing.last_traversal_pruning_result.reset();
  timing.last_traversal_pruning_iteration.reset();
  timing.critical_endpoint_selector.reset();
}

SparseTimingRuntime::~SparseTimingRuntime() = default;

SparseTopology& SparseTimingRuntime::topology() {
  if (!topology_) topology_ = std::make_unique<SparseTopology>(timing);
  return *topology_;
}

std::pair<const SparseArrivalPlan*, torch::Tensor> SparseTimingRuntime::arrival_selection(bool need_delays) {
  if (timing.critical_endpoint_pruning_mode != "dynamic" || !last_result || need_delays) return {nullptr, {}};
  auto& selector = timing.ensure_critical_endpoint_selector();
  const auto iteration = timing.timing_forward_count, interval = timing.critical_endpoint_full_refresh_interval;
  if (selector.should_refresh(iteration) || (interval > 0 && iteration % interval == 0)) return {nullptr, {}};
  const auto& result = timing.last_traversal_pruning_result;
  if (!result) return {nullptr, {}};
  if (result != pruning_result_) {
    auto active = torch::zeros({schedule.state_pin.numel()}, schedule.state_pin.options().dtype(torch::kBool));
    active.index_put_({result->kept_state_indices.to(schedule.device)}, true);
    SparseArrivalPlan plan;
    for (const auto& level : schedule.levels) {
      plan.emplace_back(active.index({level.states.index({level.cell.slice(0, 0, level.arrival_cell_count).select(1, 1)})}).nonzero().flatten(),
        active.index({level.states.index({level.net.select(1, 1)})}).nonzero().flatten());
    }
    active_states_ = active; arrival_plan_ = std::move(plan); pruning_result_ = result;
  }
  auto previous = torch::stack({last_result->lanes[0].detach(), last_result->lanes[1].detach()});
  auto initial = torch::where(active_states_.unsqueeze(0), -2e8, previous);
  auto seeds = torch::where(schedule.seed.t(), schedule.reference.slice(1, 0, 2).t(), initial);
  return {&arrival_plan_, seeds};
}

void SparseTimingRuntime::bind_masters() {
  const auto& base = timing.flat_inst_arcs_by_level;
  const auto id = TensorIdentity::capture(base);
  std::vector<TensorIdentity> table_ids;
  table_ids.reserve(1 + 6 * 6);
  table_ids.push_back(TensorIdentity::capture(timing.endpoints_timing_check_arcs));
  for (const auto* lut : {&timing.arcs_info.r_delay_luts, &timing.arcs_info.f_delay_luts,
                          &timing.arcs_info.r_trans_luts, &timing.arcs_info.f_trans_luts,
                          &timing.arcs_info.r_check_luts, &timing.arcs_info.f_check_luts}) {
    table_ids.push_back(TensorIdentity::capture(lut->flat_luts_values));
    table_ids.push_back(TensorIdentity::capture(lut->flat_luts_trans_table));
    table_ids.push_back(TensorIdentity::capture(lut->flat_luts_cap_table));
    table_ids.push_back(TensorIdentity::capture(lut->trans_dims_actual));
    table_ids.push_back(TensorIdentity::capture(lut->cap_dims_actual));
    table_ids.push_back(TensorIdentity::capture(lut->valid_arc_mask));
  }
  const bool masters_changed = (master_id_ != id);
  const bool tables_changed = (graph_table_ids_ != table_ids);
  if (!masters_changed && !tables_changed) return;
  if (masters_changed) {
    std::vector<torch::Tensor> bound;
    for (const auto& level : schedule.levels) {
      bound.push_back(torch::cat({level.cell.slice(1, 0, 2), base.index({level.base_cells}).slice(1, 2), level.cell.slice(1, 8)}, 1));
    }
    cell_arcs_ = std::move(bound);
    master_id_ = id;
    master_data_ = base.defined() ? base.const_data_ptr() : nullptr;
    master_version_ = base.defined() ? base.unsafeGetTensorImpl()->version_counter().current_version() : 0;
    topology_.reset();
  }
  graph_table_ids_ = std::move(table_ids);
  ++master_epoch_;
}

torch::Tensor SparseTimingRuntime::check_values(const TimingLanes& lanes) {
  auto checks = torch::zeros({schedule.check_values.size(0)}, schedule.check_values.options());
  if (!dynamic_checks_.numel()) return checks;
  auto indices = schedule.check_index.index({dynamic_checks_});
  auto slew = torch::stack({lanes[2], lanes[3]}, 1).index({indices.select(1, 0), indices.select(1, 3)});
  auto clock = schedule.check_values.index({dynamic_checks_, 2});
  auto arcs = timing.endpoints_timing_check_arcs.index({indices.select(1, 2)});
  auto transition = indices.select(1, 3);
  // action_check_lut.action_check_values: query(rows) for both check LUTs.
  auto query = [&](const torch::Tensor& rows) {
    auto rise = timing.lut_entry_vectorized(arcs.select(1, 2), clock, slew, rows, timing.arcs_info.r_check_luts);
    auto fall = timing.lut_entry_vectorized(arcs.select(1, 2), clock, slew, rows, timing.arcs_info.f_check_luts);
    return torch::where(transition == 0, rise, fall);
  };
  auto current = query(arcs.select(1, 3));
  if (auto* context = timing.active_discrete_action_context) {
    TORCH_CHECK(context->check_target_arc_ids.defined(), "lut_action requires endpoint check arc mappings");
    auto check_rows = indices.select(1, 2).to(torch::kLong);
    auto inst = context->check_inst_ids.index({check_rows}).to(torch::kLong);
    auto targets = context->check_target_arc_ids.index({check_rows}).to(torch::kLong);
    auto rows = arcs.select(1, 3).to(torch::kLong);
    // _interpolate
    auto valid = (inst >= 0).unsqueeze(1) & (targets >= 0);
    valid &= context->valid_instances.index({inst.clamp_min(0)});
    auto result = current;
    for (int64_t a = 0; a < context->beta.size(1); ++a) {
      auto target_rows = torch::where(valid.select(1, a), targets.select(1, a), rows);
      auto delta = query(target_rows) - current;
      auto weight = context->beta.index({inst.clamp_min(0), a}) * valid.select(1, a);
      result = result + weight * delta;
    }
    current = result;
  }
  checks.index_put_({dynamic_checks_}, current);
  return checks;
}

TimingMetrics SparseTimingRuntime::forward(const TimingPair& delays, const TimingPair& impulses, const TimingPair& caps) {
  bind_masters();
  auto tables = cell_lut_tables(timing.arcs_info);
  const bool snapshot_requested = timing.critical_path_snapshot_requested_;
  const bool need_delays = snapshot_requested || !timing.production_fast_loop;
  TORCH_CHECK(!snapshot_requested || !timing.critical_path_snapshot_, "critical path snapshot was captured more than once");
  auto* action = timing.active_discrete_action_context;
  auto* star = timing.star_snapshot_adjoint;
  auto* clk_override = timing.star_clock_override;
  const bool can_graph =
      schedule.device.is_cuda()
      && !runtime_env().disable_timing_cuda_graph
      && !star
      && !clk_override
      && !need_delays
      && !snapshot_requested
      && action == nullptr
      && tables.has_value()
      && !timing.cell_modeling_active
      && !timing.candidate_timing_provider
      && timing.critical_endpoint_pruning_mode != "dynamic"
      && !schedule.levels.empty()
      && schedule.check_state.numel() > 0;
  if (can_graph) {
    auto normalized = [&](const torch::Tensor& t) {
      return t.device() == schedule.device && t.scalar_type() == schedule.dtype && t.dim() == 1
          && t.numel() == timing.num_pins;
    };
    if (normalized(delays[0]) && normalized(delays[1])
        && normalized(impulses[0]) && normalized(impulses[1])
        && normalized(caps[0]) && normalized(caps[1])) {
      if (!cuda_graph_) cuda_graph_ = std::make_unique<SparseTimingCudaGraph>();
      const bool smooth_max = SMOOTH_MAX_ENABLED && !force_hard_pairwise_max_enabled();
      const bool smooth_agg = timing.timing_aggregation_mode == "smooth";
      const double tau_ps = timing.timing_aggregation_tau_ps;
      const int64_t num_pins = timing.num_pins;
      const bool use_2d_native_op = timing.use_lut_2d_native_op_for_tensor(delays[0]);
      // Capture all state by value: core_fn persists across forward() calls and
      // may execute later during an eager backward fallback after this stack frame
      // (or even this SparseTimingRuntime) has been replaced.
      auto tables_snapshot = *tables;
      auto cell_arcs_snapshot = cell_arcs_;
      auto schedule_snapshot = schedule;
      auto dynamic_checks_snapshot = dynamic_checks_;
      auto check_arcs_snapshot = timing.endpoints_timing_check_arcs;
      auto r_check_luts_snapshot = timing.arcs_info.r_check_luts;
      auto f_check_luts_snapshot = timing.arcs_info.f_check_luts;
      SparseGraphCoreFn core_fn = [tables_snapshot = std::move(tables_snapshot),
                                   cell_arcs_snapshot = std::move(cell_arcs_snapshot),
                                   schedule_snapshot = std::move(schedule_snapshot),
                                   dynamic_checks_snapshot = std::move(dynamic_checks_snapshot),
                                   check_arcs_snapshot = std::move(check_arcs_snapshot),
                                   r_check_luts_snapshot = std::move(r_check_luts_snapshot),
                                   f_check_luts_snapshot = std::move(f_check_luts_snapshot),
                                   smooth_max, smooth_agg, tau_ps, num_pins,
                                   use_2d_native_op](const std::array<torch::Tensor, 6>& in) -> SparseGraphEvalResult {
        SparseCellUpdates static_cell_updates = [&](const SparseTimingLevel& level, const TimingLanes& lanes,
                                                    const TimingPair& local_caps) {
          const auto& arcs = cell_arcs_snapshot.at(&level - schedule_snapshot.levels.data());
          auto updates = cell_aat_native(
              arcs, {lanes[0], lanes[1], lanes[2], lanes[3], local_caps[0], local_caps[1]},
              tables_snapshot, smooth_max, SMOOTH_MAX_ALPHA);
          return updates.slice(1, 0, 4);
        };
        auto lanes = schedule_snapshot.propagate(
            {}, {in[4], in[5]}, {in[0], in[1]}, {in[2], in[3]},
            smooth_agg, tau_ps,
            static_cell_updates, {}, nullptr, nullptr, {});
        auto checks = torch::zeros({schedule_snapshot.check_values.size(0)}, schedule_snapshot.check_values.options());
        if (dynamic_checks_snapshot.numel()) {
          auto indices = schedule_snapshot.check_index.index({dynamic_checks_snapshot});
          auto slew = torch::stack({lanes[2], lanes[3]}, 1).index({indices.select(1, 0), indices.select(1, 3)});
          auto clock = schedule_snapshot.check_values.index({dynamic_checks_snapshot, 2});
          auto arcs = check_arcs_snapshot.index({indices.select(1, 2)});
          auto transition = indices.select(1, 3);
          auto rows = arcs.select(1, 3);
          auto rise = TimingPropagation::eval_lut_entry_vectorized(
              clock, slew, rows, r_check_luts_snapshot, use_2d_native_op);
          auto fall = TimingPropagation::eval_lut_entry_vectorized(
              clock, slew, rows, f_check_luts_snapshot, use_2d_native_op);
          checks.index_put_({dynamic_checks_snapshot}, torch::where(transition == 0, rise, fall));
        }
        auto result = schedule_snapshot.reduce_endpoints(lanes, checks);
        auto projection = physical_projection(schedule_snapshot, result, {});
        auto slews = physical_slew(schedule_snapshot, lanes, num_pins);
        auto zero = in[4].sum() * 0;
        auto negative = result.endpoint_slack.clamp_max(0);
        auto worst = result.endpoint_slack.min();
        return {
            negative.min() + zero,
            negative.sum() + zero,
            torch::where(torch::isfinite(worst), worst, zero),
            slews[0], slews[1], result.endpoint_slack,
            projection.arrivals[0], projection.arrivals[1],
            projection.required[0], projection.required[1],
            projection.slack};
      };
      const SparseGraphKey key{
          topology_epoch, master_epoch_, schedule.device.index(), schedule.dtype,
          smooth_max, timing.timing_aggregation_mode, timing.timing_aggregation_tau_ps, timing.num_pins,
          at::globalContext().deterministicAlgorithms(), runtime_env().use_lut_2d_op,
          timing.timing_lut_2d_native_op, timing.arcs_info.r_check_luts.use_2d_coeff_cache,
          timing.arcs_info.r_check_luts.use_2d_coeff_op, timing.arcs_info.f_check_luts.use_2d_coeff_cache,
          timing.arcs_info.f_check_luts.use_2d_coeff_op};
      const std::array<torch::Tensor, 6> in{
          delays[0].contiguous(), delays[1].contiguous(),
          impulses[0].contiguous(), impulses[1].contiguous(),
          caps[0].contiguous(), caps[1].contiguous()};
      const bool grad_enabled = torch::GradMode::is_enabled()
          && (in[0].requires_grad() || in[1].requires_grad() || in[2].requires_grad()
              || in[3].requires_grad() || in[4].requires_grad() || in[5].requires_grad());
      if (auto gret = cuda_graph_->run(key, in, grad_enabled, core_fn)) {
        last_result.reset();
        last_trace.clear();
        timing.last_endpoint_slack_tensor = gret->endpoint_slack;
        timing.last_endpoint_ids_tensor = schedule.endpoint_pins.detach();
        timing.last_fast_loop_skipped_full_rat = true;
        timing.update_critical_endpoint_pruning_state(timing.timing_forward_count);
        timing.refresh_traversal_pruning_state(timing.timing_forward_count);
        ++timing.timing_forward_count;
        timing.store_forward_state(
            {gret->arr0, gret->arr1}, {gret->req0, gret->req1}, {gret->slew0, gret->slew1},
            caps, delays, impulses, gret->proj_slack, {});
        return {gret->wns, gret->tns, gret->worst, 0};
      }
    }
  }
  auto [arrival_plan, initial_arrivals] =
      (star || clk_override) ? decltype(arrival_selection(need_delays)){} : arrival_selection(need_delays);
  torch::Tensor initial_slew, check_required_delta, pin_clk_slew_r, pin_clk_slew_f, pin_clk_is_leaf;
  if (clk_override && clk_override->clk_pins.defined() && clk_override->clk_pins.numel() > 0) {
    const auto clk_pins = clk_override->clk_pins.to(schedule.device, torch::kLong);
    const auto leaf_mask = clk_override->leaf_row_mask.to(schedule.device, torch::kBool);
    const auto opts = schedule.reference.options();
    const auto zero_c = torch::zeros({clk_pins.numel()}, opts);
    const auto delta_r = torch::where(
        leaf_mask, clk_override->clk_r_aat.to(schedule.device, schedule.dtype)
                       - clk_override->base_r_aat.to(schedule.device, schedule.dtype), zero_c);
    const auto delta_f = torch::where(
        leaf_mask, clk_override->clk_f_aat.to(schedule.device, schedule.dtype)
                       - clk_override->base_f_aat.to(schedule.device, schedule.dtype), zero_c);
    auto pin_delta_r = torch::zeros({timing.num_pins}, opts).index_put({clk_pins}, delta_r);
    auto pin_delta_f = torch::zeros({timing.num_pins}, opts).index_put({clk_pins}, delta_f);
    pin_clk_is_leaf = torch::zeros({timing.num_pins}, clk_pins.options().dtype(torch::kBool))
        .index_put_({clk_pins}, leaf_mask);
    pin_clk_slew_r = torch::zeros({timing.num_pins}, opts)
        .index_put_({clk_pins}, clk_override->clk_r_slew.detach().to(schedule.device, schedule.dtype));
    pin_clk_slew_f = torch::zeros({timing.num_pins}, opts)
        .index_put_({clk_pins}, clk_override->clk_f_slew.detach().to(schedule.device, schedule.dtype));

    // Launch side: shift seed arrivals and slews for leaf FF.CK states while retaining autograd to clk_r/f_aat.
    const double unreachable = schedule.early ? infinity : -2e8;
    const auto state_is_leaf = pin_clk_is_leaf.index_select(0, schedule.state_pin);
    auto base_r = torch::where(schedule.seed.select(1, 0), schedule.reference.select(1, 0),
                               torch::full({}, unreachable, opts));
    auto base_f = torch::where(schedule.seed.select(1, 1), schedule.reference.select(1, 1),
                               torch::full({}, unreachable, opts));
    auto shift_r = torch::where(schedule.seed.select(1, 0) & state_is_leaf,
                                pin_delta_r.index_select(0, schedule.state_pin),
                                torch::zeros_like(base_r));
    auto shift_f = torch::where(schedule.seed.select(1, 1) & state_is_leaf,
                                pin_delta_f.index_select(0, schedule.state_pin),
                                torch::zeros_like(base_f));
    initial_arrivals = torch::stack({base_r + shift_r, base_f + shift_f}, 0);

    const auto leaf_s_r = torch::where(schedule.seed.select(1, 0) & state_is_leaf,
                                       pin_clk_slew_r.index_select(0, schedule.state_pin),
                                       torch::zeros_like(base_r));
    const auto leaf_s_f = torch::where(schedule.seed.select(1, 1) & state_is_leaf,
                                       pin_clk_slew_f.index_select(0, schedule.state_pin),
                                       torch::zeros_like(base_f));
    initial_slew = torch::stack({
        scatter_slew_max(torch::zeros({schedule.num_slew_groups}, opts), schedule.state_slew_group, leaf_s_r),
        scatter_slew_max(torch::zeros({schedule.num_slew_groups}, opts), schedule.state_slew_group, leaf_s_f),
    }, 0);

    // Capture side: shift setup check required time by capture FF.CK arrival delta.
    if (dynamic_checks_.numel() > 0 && timing.endpoints_timing_check_arcs.defined()
        && timing.endpoints_timing_check_arcs.size(0) > 0) {
      const auto dyn_arcs = timing.endpoints_timing_check_arcs.index_select(
          0, schedule.check_index.index_select(0, dynamic_checks_).select(1, 2));
      const auto cap_pins = dyn_arcs.select(1, 0).to(torch::kLong);
      const auto trig = dyn_arcs.select(1, 5);
      const auto cap_r = pin_delta_r.index_select(0, cap_pins);
      const auto cap_f = pin_delta_f.index_select(0, cap_pins);
      const double cap_tau = star ? star->forward_tau : timing.timing_aggregation_tau_ps;
      const auto cap_min = (star || timing.timing_aggregation_mode == "smooth")
          ? (-cap_tau * torch::logsumexp(torch::stack({-cap_r, -cap_f}, 0) / cap_tau, 0))
          : torch::minimum(cap_r, cap_f);
      const auto cap_delta = torch::where(trig > 0, cap_r, torch::where(trig < 0, cap_f, cap_min));
      check_required_delta = torch::zeros({schedule.check_values.size(0)}, opts)
          .index_put({dynamic_checks_}, cap_delta);
    }
  }
  std::vector<SparseTimingTrace> trace;
  SparseCellUpdates cell_updates = [&](const SparseTimingLevel& level, const TimingLanes& lanes, const TimingPair& local_caps) {
    const auto& arcs = cell_arcs_.at(&level - schedule.levels.data());
    if (action) {
      // _cell_updates with an action context (sparse_runtime.py:217-254).
      TORCH_CHECK(tables, "lut_action requires the fixed-master native cell LUT path");
      auto rows = level.base_cells;
      return apply_action_cell_aat(arcs, {lanes[0], lanes[1], lanes[2], lanes[3], local_caps[0], local_caps[1]}, *tables,
                                   SMOOTH_MAX_ENABLED && !force_hard_pairwise_max_enabled(), SMOOTH_MAX_ALPHA,
                                   action->target_arc_ids.index_select(0, rows), action->target_senses.index_select(0, rows),
                                   action->valid_arcs.index_select(0, rows), action->inst_ids.index_select(0, rows), action->beta,
                                   action, rows,
                                   action->output_rcap_delta.defined() ? action->output_rcap_delta.index_select(0, rows) : torch::Tensor(),
                                   action->output_fcap_delta.defined() ? action->output_fcap_delta.index_select(0, rows) : torch::Tensor(),
                                   need_delays, true);
    }
    if (tables && !timing.cell_modeling_active) {
      auto updates = cell_aat_native(arcs, {lanes[0], lanes[1], lanes[2], lanes[3], local_caps[0], local_caps[1]}, *tables,
                                     star || (SMOOTH_MAX_ENABLED && !force_hard_pairwise_max_enabled()),
                                     star ? 1. / star->forward_tau : SMOOTH_MAX_ALPHA);
      return need_delays ? updates : updates.slice(1, 0, 4);
    }
    torch::Tensor surrogate_mask;
    if (timing.cell_modeling_active) {
      // Schema-v3 keeps level-0 clock arcs in the same state schedule as the
      // later cell arcs.  Python's mixed/auto resolver leaves those clock
      // rows on Liberty and enables CellModeling only for explicit
      // surrogate_only; pass the row mask through the common query boundary.
      const auto clock_end = timing.flat_inst_arcs_by_level_start.numel() > 1
          ? timing.flat_inst_arcs_by_level_start[1].item<int64_t>() : 0;
      surrogate_mask = level.base_cells >= clock_end;
      if (timing.clk2q_cell_modeling_active) surrogate_mask = torch::ones_like(surrogate_mask);
    }
    auto owner_pin_ids = level.pins.index({arcs.select(1, 1).to(torch::kLong)});
    return query_cell_aat_updates(timing, arcs, lanes, local_caps, need_delays, surrogate_mask, owner_pin_ids);
  };
  SparseNetUpdates net_updates;
  if (timing.candidate_timing_provider) {
    net_updates = [&](const SparseTimingLevel& level, const TimingLanes& net_lanes,
                      const TimingPair& net_delays, const TimingPair& net_impulses) {
      auto base = net_aat_native(level.net,
          {net_lanes[0], net_lanes[1], net_lanes[2], net_lanes[3],
           net_delays[0].index({level.pins}), net_delays[1].index({level.pins}),
           net_impulses[0].index({level.pins}), net_impulses[1].index({level.pins})}, 1e-8);
      return timing.candidate_timing_provider->update_level(level, net_lanes, net_delays, net_impulses, base);
    };
  }
  auto lanes = schedule.propagate({}, caps, delays, impulses, star || timing.timing_aggregation_mode == "smooth",
                                   star ? star->forward_tau : timing.timing_aggregation_tau_ps,
                                   cell_updates, net_updates, need_delays ? &trace : nullptr, arrival_plan,
                                   initial_arrivals, initial_slew, star);
  auto checks = check_values(lanes);
  if (clk_override && pin_clk_is_leaf.defined() && dynamic_checks_.numel() > 0) {
    const auto indices = schedule.check_index.index({dynamic_checks_});
    const auto arcs = timing.endpoints_timing_check_arcs.index({indices.select(1, 2)});
    const auto cap_pins = arcs.select(1, 0).to(torch::kLong);
    const auto is_leaf_chk = pin_clk_is_leaf.index_select(0, cap_pins);
    if (is_leaf_chk.any().item<bool>()) {
      const auto slew = torch::stack({lanes[2], lanes[3]}, 1).index({indices.select(1, 0), indices.select(1, 3)});
      const auto trig = arcs.select(1, 5);
      const auto leaf_slew = torch::where(trig < 0, pin_clk_slew_f.index_select(0, cap_pins),
                                          pin_clk_slew_r.index_select(0, cap_pins));
      const auto clock = torch::where(is_leaf_chk, leaf_slew, schedule.check_values.index({dynamic_checks_, 2}));
      const auto transition = indices.select(1, 3);
      const auto rows = arcs.select(1, 3);
      const auto rise = timing.lut_entry_vectorized(arcs.select(1, 2), clock, slew, rows, timing.arcs_info.r_check_luts);
      const auto fall = timing.lut_entry_vectorized(arcs.select(1, 2), clock, slew, rows, timing.arcs_info.f_check_luts);
      checks = checks.index_put({dynamic_checks_}, torch::where(transition == 0, rise, fall));
    }
  }
  auto result = schedule.reduce_endpoints(lanes, checks, 0., check_required_delta);
  if (star) {
    const double tau = star->forward_tau;
    const auto soft_slack = schedule.aggregation_mode == "smooth" && schedule.aggregation_tau_ps == tau
        ? result.endpoint_slack : schedule.reduce_endpoints(lanes, checks, tau, check_required_delta).endpoint_slack;
    const auto eff_soft_slack = timing.timing_setup_margin_ps > 0.0
        ? (soft_slack - timing.timing_setup_margin_ps) : soft_slack;
    star->soft_tns = star->compute_soft_tns(eff_soft_slack);
  }
  last_result = result;
  last_trace = trace;
  if (snapshot_requested) {
    timing.critical_path_snapshot_ = SparseTimingSnapshot{detached(result), trace, timing.critical_path_topology_epoch,
                                                         master_data_, master_version_, view};
  }
  const bool full_rat = !timing.production_fast_loop;
  auto state_required = full_rat ? propagate_required(schedule, result, trace) : torch::Tensor();
  auto projection = physical_projection(schedule, result, state_required);
  auto slews = physical_slew(schedule, lanes, timing.num_pins);
  TimingLanes cell_delays;
  if (full_rat) cell_delays = physical_cell_delays(schedule, trace, timing.flat_inst_arcs_by_level.size(0));
  timing.last_endpoint_slack_tensor = result.endpoint_slack;
  timing.last_endpoint_ids_tensor = result.endpoint_pins.detach();
  timing.last_fast_loop_skipped_full_rat = !full_rat;
  timing.update_critical_endpoint_pruning_state(timing.timing_forward_count);
  timing.refresh_traversal_pruning_state(timing.timing_forward_count);
  ++timing.timing_forward_count;
  timing.store_forward_state(projection.arrivals, projection.required, slews, caps, delays, impulses, projection.slack, cell_delays);
  auto zero = caps[0].sum() * 0;
  if (!result.endpoint_slack.numel()) return {zero, zero, zero, 0};
  auto negative = result.endpoint_slack.clamp_max(0), worst = result.endpoint_slack.min();
  return {negative.min() + zero, negative.sum() + zero, torch::where(torch::isfinite(worst), worst, zero), 0};
}


// sparse_topology.py: stable state predecessor/transition remaps, native cone
// traversal and transition-aware critical paths over the captured state graph.
namespace {
using Clock = std::chrono::steady_clock;
using torch::indexing::Slice;


torch::Tensor cpu(const torch::Tensor& value) { return value.detach().cpu().contiguous(); }
}  // namespace

SparseTopology::SparseTopology(TimingPropagation& timing) : timing_(timing) {
  TORCH_CHECK(timing.sparse_timing_view && timing.sparse_runtime(), "sparse topology requires an initialized state runtime");
  const auto& view = *timing.sparse_timing_view;
  const auto& checks = view.check_index;
  const auto& model = timing.sparse_runtime()->schedule;
  state_pin = view.state_pin;
  legal_states = unique(checks.index({model.legal.cpu(), 0}));
  const auto states = state_pin.numel();
  const auto& unsorted_cells = view.cell_edges;
  auto order = torch::argsort(view.state_level.index({unsorted_cells.select(1, 2)}), true, -1, false);
  auto cells = unsorted_cells.index({order});
  auto cell_masks = view.cell_transition_mask.index({order});
  base_cells = cells.select(1, 0).clone();
  auto base = timing.flat_inst_arcs_by_level.detach().cpu().to(torch::kLong);
  auto arcs = base.index({base_cells}).clone();
  arcs.slice(1, 0, 2).copy_(cells.slice(1, 1));
  const auto& nets = view.net_edges;
  auto source = torch::cat({cells.select(1, 1), nets.select(1, 1)});
  auto sink = torch::cat({cells.select(1, 2), nets.select(1, 2)});
  auto arc_id = torch::cat({torch::arange(cells.size(0), cells.options()), torch::full({nets.size(0)}, -1, nets.options())});
  order = torch::argsort(sink, true, -1, false);
  auto masks = torch::cat({cell_masks, view.net_transition_mask}).index({order});
  auto offsets = torch::cat({torch::zeros({1}, sink.options()), torch::bincount(sink, {}, states).cumsum(0)});
  auto seeds = view.state_seed.any(1).nonzero().flatten();
  auto predecessor_pins = source.index({order}), predecessor_arcs = arc_id.index({order});
  extractor_ = std::make_unique<SetupCriticalPathExtractor>(arcs, offsets, predecessor_pins, predecessor_arcs,
    seeds, timing.critical_path_topology_epoch, masks);
  auto levels = view.state_level.index({cells.select(1, 2)});
  const auto count = (levels.numel() ? std::max<int64_t>(0, levels.max().item<int64_t>()) : 0) + 1;
  auto level_offsets = torch::cat({torch::zeros({1}, levels.options()), torch::bincount(levels, {}, count).cumsum(0)});
  auto node_ids = timing.pin2node_map.defined() ? timing.pin2node_map.detach().cpu().index({state_pin}) : state_pin;
  pruner_ = std::make_unique<CriticalEndpointTraversalPruner>(arcs, level_offsets, offsets, predecessor_pins,
    predecessor_arcs, seeds, node_ids);
}

torch::Tensor SparseTopology::endpoint_states(const torch::Tensor& endpoints) const {
  return legal_states.index({torch::isin(state_pin.index({legal_states}), endpoints.cpu())});
}

SparseTraversalResult SparseTopology::refresh(const torch::Tensor& endpoints) const {
  auto native = pruner_->refresh(endpoint_states(endpoints));
  auto kept = unique(base_cells.index({native.kept_flat_arc_indices}));
  auto offsets = timing_.flat_inst_arcs_by_level_start.detach().cpu().to(torch::kLong);
  auto counts = torch::searchsorted(kept, offsets);
  return {kept, counts, counts.diff(), native.kept_pin_indices, native.active_inst_count, kept.numel(),
    timing_.flat_inst_arcs_by_level.size(0) - kept.numel(), native.parallel_task_count, native.preparation_runtime_ms};
}

EndpointIncidenceResult SparseTopology::endpoint_incidence(const torch::Tensor& endpoints_) const {
  const auto started = Clock::now();
  auto pins = torch::zeros({timing_.num_pins}, torch::kLong);
  auto arcs = torch::zeros({timing_.flat_inst_arcs_by_level.size(0)}, torch::kLong);
  auto endpoints = unique(endpoints_.cpu().to(torch::kLong));
  for (int64_t i = 0; i < endpoints.numel(); ++i) {
    auto cone = pruner_->refresh(endpoint_states(endpoints[i].reshape({1})));
    auto pin_ids = unique(state_pin.index({cone.kept_pin_indices}));
    auto arc_ids = unique(base_cells.index({cone.kept_flat_arc_indices}));
    pins.index_put_({pin_ids}, pins.index({pin_ids}) + 1);
    arcs.index_put_({arc_ids}, arcs.index({arc_ids}) + 1);
  }
  return {pins, arcs, endpoints.numel(), pins.count_nonzero().item<int64_t>(), arcs.count_nonzero().item<int64_t>(),
    std::chrono::duration<double, std::milli>(Clock::now() - started).count()};
}

SparsePathBatch SparseTopology::extract(const SparseTimingSnapshot& snapshot, int64_t global_k,
    int64_t max_depth, double tolerance, bool include_recovery) const {
  const auto& t = timing_;
  TORCH_CHECK(snapshot.topology_epoch == t.critical_path_topology_epoch, "sparse path snapshot topology epoch is stale");
  TORCH_CHECK(snapshot.view == t.sparse_timing_view, "sparse path snapshot timing view is stale");
  const auto& base = t.flat_inst_arcs_by_level;
  TORCH_CHECK(snapshot.master_data == base.const_data_ptr() &&
    snapshot.master_version == base.unsafeGetTensorImpl()->version_counter().current_version(), "sparse path snapshot cell masters are stale");
  const auto& result = snapshot.result;
  const auto& model = t.sparse_runtime()->schedule;
  auto rows = model.legal.nonzero().flatten();
  auto checks = model.check_index.index({rows});
  if (!include_recovery) {
    auto dynamic = checks.select(1, 2) >= 0;
    auto recovery = torch::zeros({rows.numel()}, rows.options().dtype(torch::kBool));
    recovery.index_put_({dynamic}, t.endpoints_timing_check_arcs.index({checks.index({dynamic, 2}), 6}) == 3);
    rows = rows.index({~recovery}); checks = checks.index({~recovery});
  }
  auto slack = torch::full({rows.numel(), 2}, std::numeric_limits<double>::infinity(), result.required.options());
  auto arrivals = torch::stack({result.lanes[0], result.lanes[1]}, 1);
  auto check_slack = result.required.index({rows}) - arrivals.index({checks.select(1, 0), checks.select(1, 3)});
  if (t.timing_setup_margin_ps > 0.0) check_slack = check_slack - t.timing_setup_margin_ps;
  slack.index_put_({torch::arange(rows.numel(), rows.options()), checks.select(1, 3)}, check_slack);
  torch::Tensor cell_delays;
  if (base_cells.numel()) {
    std::vector<torch::Tensor> values;
    for (const auto& trace : snapshot.trace) if (trace.cell_delays.defined()) values.push_back(trace.cell_delays);
    cell_delays = torch::cat(values);
  } else cell_delays = torch::empty({0, 4}, result.required.options());
  auto net_delays = torch::zeros({state_pin.numel(), 2}, result.required.options());
  for (const auto& trace : snapshot.trace) if (trace.net_delays.defined()) {
    const auto& level = model.levels.at(trace.level_index);
    net_delays.index_put_({level.states.index({level.net.select(1, 1)})}, trace.net_delays);
  }
  auto native = extractor_->extract(cpu(checks.select(1, 0)), cpu(rows), cpu(slack.select(1, 0)), cpu(slack.select(1, 1)),
    cpu(result.lanes[0]), cpu(result.lanes[1]), cpu(net_delays.select(1, 0)), cpu(net_delays.select(1, 1)),
    cpu(cell_delays.select(1, 0)), cpu(cell_delays.select(1, 1)), cpu(cell_delays.select(1, 2)), cpu(cell_delays.select(1, 3)),
    global_k, max_depth, tolerance);
  auto arc_ids = native.path_arc_ids.clone().to(torch::kLong), cell = arc_ids >= 0;
  auto destination = torch::ones({native.path_pins.numel()}, native.path_pins.options().dtype(torch::kBool));
  destination.index_put_({native.path_offsets.slice(0, 0, -1).to(torch::kLong)}, false);
  auto positions = destination.nonzero().flatten();
  auto source_edges = native.path_transitions.index({positions - 1}).to(torch::kLong);
  auto sink_edges = native.path_transitions.index({positions}).to(torch::kLong);
  auto sink_states = native.path_pins.index({positions}).to(torch::kLong);
  auto path_delays = torch::empty({arc_ids.numel()}, result.required.options().device(torch::kCPU));
  path_delays.index_put_({~cell}, cpu(net_delays).index({sink_states.index({~cell}), sink_edges.index({~cell})}));
  path_delays.index_put_({cell}, cpu(cell_delays).index({arc_ids.index({cell}), sink_edges.index({cell}) * 2 + source_edges.index({cell})}));
  auto path_arrivals = cpu(arrivals).index({native.path_pins.to(torch::kLong), native.path_transitions.to(torch::kLong)});
  arc_ids.index_put_({cell}, base_cells.index({arc_ids.index({cell})}));
  SparsePathBatch batch;
  static_cast<CriticalPathBatch&>(batch) = std::move(native);
  batch.path_state_ids = batch.path_pins; batch.endpoint_state_ids = batch.endpoint_pins;
  batch.endpoint_check_rows = batch.endpoint_test_ids;
  batch.path_pins = state_pin.index({batch.path_state_ids.to(torch::kLong)});
  batch.path_arc_ids = arc_ids;
  batch.endpoint_pins = state_pin.index({batch.endpoint_state_ids.to(torch::kLong)});
  batch.endpoint_test_ids = model.check_index.index({batch.endpoint_check_rows.to(model.device), 2}).cpu();
  batch.path_arrivals = path_arrivals; batch.path_delays = path_delays;
  return batch;
}

}  // namespace ecc_placeopt::ops
