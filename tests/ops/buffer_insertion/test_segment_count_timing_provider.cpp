#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/ops/buffer_insertion/segment_count_timing_provider.h>
#include <ecc_placeopt/ops/timing_propagation/timing_native.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <tuple>

using namespace ecc_placeopt::ops;

namespace {

SegmentCountTopology topology() {
  SegmentCountTopology p;
  p.net_ids = torch::tensor({7}, torch::kLong);
  p.net_topo_start = torch::tensor({0, 3}, torch::kLong);
  p.net_flat_topo_sort = torch::tensor({0, 1, 2}, torch::kLong);
  p.node_level = torch::tensor({0, 1, 2}, torch::kLong);
  p.node_net_index = torch::zeros({3}, torch::kLong);
  p.pin_fa = torch::tensor({-1, 0, 1}, torch::kLong);
  p.edge_start = torch::tensor({0, 1, 2, 2}, torch::kLong);
  p.flat_pin_to = torch::tensor({1, 2}, torch::kLong);
  p.edge_parent_compact_id = torch::tensor({0, 1}, torch::kLong);
  p.edge_child_compact_id = torch::tensor({1, 2}, torch::kLong);
  p.edge_resistance = torch::tensor({1.0, 1.0}, torch::kFloat64);
  p.edge_capacitance = torch::tensor({0.2, 0.2}, torch::kFloat64);
  p.node_capacitance = torch::tensor({0.0, 0.0, 1.0}, torch::kFloat64);
  p.edge_to_segment_id = torch::tensor({0, -1}, torch::kLong);
  p.segment_ids = torch::tensor({0}, torch::kLong);
  p.segment_parent_node_id = torch::tensor({0}, torch::kLong);
  p.segment_child_node_id = torch::tensor({1}, torch::kLong);
  p.parent_cap_fraction = torch::tensor({{1.0, 0.5, 1.0 / 3.0}}, torch::kFloat64);
  p.child_cap_fraction = torch::tensor({{1.0, 0.5, 1.0 / 3.0}}, torch::kFloat64);
  p.segment_sub_resistance_fraction = torch::tensor({{{1.0, 0.0, 0.0},
                                                        {0.5, 0.5, 0.0},
                                                        {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0}}},
                                                      torch::kFloat64);
  p.sink_node_id = torch::tensor({2}, torch::kLong);
  p.sink_net_index = torch::tensor({0}, torch::kLong);
  p.sink_pin_id = torch::tensor({42}, torch::kLong);
  p.driver_pin_id = torch::tensor({10}, torch::kLong);
  p.driver_arrival = torch::zeros({1}, torch::kFloat64);
  p.driver_slew = torch::tensor({0.1}, torch::kFloat64);
  return p;
}

void check_zero_wire_slew_vjp(torch::ScalarType dtype) {
  auto p = topology();
  p.edge_resistance = torch::zeros({2}, dtype);
  p.edge_capacitance = torch::zeros({2}, dtype);
  p.node_capacitance = torch::zeros({3}, dtype);
  SegmentCountState state;
  state.z = torch::zeros({1}, dtype);
  state.buffer_input_cap = torch::full({1}, .3, dtype);
  state.buffer_delay = torch::full({1}, .4, dtype);
  state.buffer_output_slew = torch::full({1}, .5, dtype);
  state.max_repeater_count = 2;
  SegmentCountTimingProvider provider(p, state);
  auto slew = torch::zeros({1}, torch::TensorOptions().dtype(dtype).requires_grad(true));
  const auto result = provider.forward(torch::zeros({1}, dtype), slew);
  const auto gradient = torch::autograd::grad({result.sink_slew.sum()}, {slew})[0];
  // transfer_state_value_and_grad defines zero slew/delay's VJP as zero
  // using max(output_slew, 1e-30), including inactive count-state branches.
  TORCH_CHECK(torch::isfinite(gradient).all().item<bool>() && torch::equal(gradient, torch::zeros_like(gradient)),
      "zero wire slew must have the reference kernel's finite zero VJP");
}

void check_capacitance_accumulation_order(torch::ScalarType dtype) {
  const double large = std::ldexp(1., dtype == torch::kFloat32 ? 24 : 53);
  SegmentCountState state;
  state.z = torch::zeros({1}, dtype);
  state.buffer_input_cap = torch::full({1}, .3, dtype);
  state.buffer_delay = torch::full({1}, .4, dtype);
  state.buffer_output_slew = torch::full({1}, .5, dtype);
  state.max_repeater_count = 2;
  auto p = topology();
  p.node_capacitance = torch::tensor({0., large, 0.}, dtype);
  p.edge_capacitance = torch::tensor({4., 2.}, dtype);
  p.edge_resistance = torch::zeros({2}, dtype);
  const auto chain = SegmentCountTimingProvider(p, state).forward(torch::zeros({1}, dtype), torch::ones({1}, dtype));
  // The scalar reference visits the incoming half-cap before outgoing
  // half-caps. At this magnitude (large + 2) + 1 rounds to large + 4,
  // whereas reversing the two additions rounds to large + 2.
  TORCH_CHECK(chain.effective_node_cap[1].item<double>() == large + 4.,
              "wire half-caps must accumulate into the initial pin cap in reference order");

  p.node_capacitance = torch::tensor({large, 1., 1.}, dtype);
  p.edge_capacitance = torch::zeros({2}, dtype);
  p.node_level = torch::tensor({0, 1, 1}, torch::kLong);
  p.pin_fa = torch::tensor({-1, 0, 0}, torch::kLong);
  p.edge_start = torch::tensor({0, 2, 2, 2}, torch::kLong);
  p.edge_parent_compact_id = torch::tensor({0, 0}, torch::kLong);
  p.edge_child_compact_id = torch::tensor({1, 2}, torch::kLong);
  const auto fork = SegmentCountTimingProvider(p, state).forward(torch::zeros({1}, dtype), torch::ones({1}, dtype));
  // Reference node_load = effective_cap + sum(child_inputs), so the two
  // unit child loads are summed before adding the large local cap.
  TORCH_CHECK(fork.lin[0].item<double>() == large + 2.,
              "child loads must be reduced before adding the effective pin capacitance");
}

void check_fixed_buffer_lut_vjp(torch::ScalarType dtype) {
  // With zero RC, a single buffer exposes the LUT's value and query VJP
  // directly. A bilinear surface supplies an independent analytical oracle,
  // including extrapolation, exact knots, and singleton characterization axes.
  const double tolerance = dtype == torch::kFloat64 ? 1e-12 : 2e-5;
  for (bool singleton_slew : {false, true}) for (bool singleton_load : {false, true}) {
    SegmentCountState state;
    state.z = torch::ones({1}, dtype);
    state.buffer_input_cap = torch::full({1}, .3, dtype);
    state.buffer_delay = torch::zeros({1}, dtype);
    state.buffer_output_slew = torch::zeros({1}, dtype);
    state.buffer_input_cap_by_size = torch::full({1}, .3, dtype);
    state.buffer_slew_axis = singleton_slew ? torch::tensor({.4}, dtype)
                                           : torch::tensor({0., .4, 1.5}, dtype);
    state.buffer_load_axis = singleton_load ? torch::tensor({.6}, dtype)
                                           : torch::tensor({0., .6, 2.}, dtype);
    auto s = state.buffer_slew_axis.reshape({1, -1, 1});
    auto l = state.buffer_load_axis.reshape({1, 1, -1});
    state.buffer_delay_lut = 1. + 2. * s + 3. * l + 4. * s * l;
    state.buffer_output_slew_lut = 2. + .5 * s + .7 * l + .2 * s * l;
    state.max_repeater_count = 2;
    for (const auto& query : std::vector<std::pair<double, double>>{{.2, .3}, {.4, .6}, {0., 0.}, {4., 5.}}) {
      auto slew = torch::full({1}, query.first, dtype).requires_grad_(true);
      auto load = torch::full({1}, query.second, dtype).requires_grad_(true);
      auto p = topology();
      p.edge_resistance = torch::zeros({2}, dtype);
      p.edge_capacitance = torch::zeros({2}, dtype);
      p.node_capacitance = torch::cat({torch::zeros({2}, dtype), load});
      SegmentCountTimingProvider provider(p, state);
      auto result = provider.forward(torch::zeros({1}, dtype), slew);
      auto gradients = torch::autograd::grad(
          {result.sink_arrival.sum() + .31 * result.sink_slew.sum()}, {slew, load});
      const double x = singleton_slew ? .4 : query.first;
      const double y = singleton_load ? .6 : query.second;
      const double expected_delay = 1. + 2. * x + 3. * y + 4. * x * y;
      const double expected_slew = 2. + .5 * x + .7 * y + .2 * x * y;
      const double expected_slew_gradient = singleton_slew ? 0. : 2. + 4. * y + .31 * (.5 + .2 * y);
      const double expected_load_gradient = singleton_load ? 0. : 3. + 4. * x + .31 * (.7 + .2 * x);
      // The zero-slew wire boundary uses the reference kernel's zero VJP.
      const double source_gradient = query.first == 0. ? 0. : expected_slew_gradient;
      TORCH_CHECK(std::abs(result.sink_arrival.item<double>() - expected_delay) < tolerance
                      && std::abs(result.sink_slew.item<double>() - expected_slew) < tolerance,
                  "fixed buffer LUT value/extrapolation mismatch");
      TORCH_CHECK(std::abs(gradients[0].item<double>() - source_gradient) < tolerance
                      && std::abs(gradients[1].item<double>() - expected_load_gradient) < tolerance,
                  "fixed buffer LUT query VJP mismatch: ", gradients);
    }
  }
}

void check_live_geometry(const SegmentCountState& device_state, torch::ScalarType dtype) {
  auto live_topology = topology();
  live_topology.topology_generation = 4;
  live_topology.node_global_id = torch::tensor({10, 44, 42}, torch::kLong);
  live_topology.edge_parent_node_id = torch::tensor({10, 44}, torch::kLong);
  live_topology.edge_child_node_id = torch::tensor({44, 42}, torch::kLong);
  auto state = device_state;
  state.z = torch::full({1}, 1.25, dtype);
  state.buffer_input_cap = torch::full({1}, .3, dtype);
  state.buffer_delay = torch::full({1}, .4, dtype);
  state.buffer_output_slew = torch::full({1}, .5, dtype);
  SegmentCountTimingProvider provider(live_topology, state);
  auto x = torch::zeros({45}, dtype), y = x.clone();
  x[44] = 1.; x[42] = 2.; y[10] = .1; y[44] = .4; y[42] = 1.1;
  auto rise = torch::zeros({43}, dtype); rise[10] = .02; rise[42] = .6;
  auto fall = rise * 1.3;
  auto arrival = torch::full({1}, .3, dtype), slew = torch::full({1}, .4, dtype);
  for (auto* input : {&x, &y, &rise, &fall, &arrival, &slew}) input->requires_grad_(true);
  const auto evaluate = [&](const std::vector<torch::Tensor>& inputs) {
    provider.bind_live_geometry({inputs[0], inputs[1], {inputs[2], inputs[3]}, .7, .2, 1., 1., 4});
    auto timing = provider.forward(inputs[4], inputs[5]);
    auto caps = provider.overlay_driver_caps({inputs[2], inputs[3]});
    auto loss = timing.sink_arrival.sum() + .31 * timing.sink_slew.sum() + .2 * caps[0].sum() + .3 * caps[1].sum();
    // Backward must remain valid after the per-forward lease has been cleared.
    provider.clear_live_geometry();
    TORCH_CHECK(provider.topology().edge_resistance.is_same(live_topology.edge_resistance),
                "live RC inputs leaked beyond their timing forward");
    return loss;
  };
  std::vector<torch::Tensor> inputs{x, y, rise, fall, arrival, slew};
  for (int repeat = 0; repeat < 2; ++repeat) {
    auto gradients = torch::autograd::grad({evaluate(inputs)}, inputs);
    const auto epsilon = dtype == torch::kFloat64 ? 1e-5 : 1e-2;
    const auto tolerance = dtype == torch::kFloat64 ? 1e-7 : 3e-3;
    torch::NoGradGuard no_grad;
    for (const auto& probe : std::vector<std::pair<int, int>>{{0, 44}, {1, 42}, {2, 42}, {3, 42}, {4, 0}, {5, 0}}) {
      const auto [lane, index] = probe;
      auto plus = inputs, minus = inputs;
      plus[lane] = inputs[lane].detach().clone(); minus[lane] = plus[lane].clone();
      plus[lane][index] += epsilon; minus[lane][index] -= epsilon;
      const auto finite_difference = (evaluate(plus) - evaluate(minus)).item<double>() / (2 * epsilon);
      const auto actual = gradients[lane][index].item<double>();
      TORCH_CHECK(std::isfinite(actual) && std::abs(actual - finite_difference) <= tolerance + tolerance * std::abs(finite_difference),
                  "live RC VJP differs from finite differences: lane=", lane, " gradient=", actual, " finite=", finite_difference);
    }
  }
  bool stale_rejected = false;
  try { provider.bind_live_geometry({x, y, {rise, fall}, .7, .2, 1., 1., 5}); }
  catch (const c10::Error&) { stale_rejected = true; }
  TORCH_CHECK(stale_rejected, "provider accepted coordinates from a different topology generation");
}

void check_virtual_buffer_violations(torch::ScalarType dtype) {
  SegmentCountState state;
  state.z = torch::full({1}, 2., torch::TensorOptions().dtype(dtype).requires_grad(true));
  state.max_repeater_count = 2;
  state.buffer_input_cap = torch::full({1}, .3, dtype);
  state.buffer_delay = torch::zeros({1}, dtype);
  state.buffer_output_slew = torch::ones({1}, dtype);
  state.buffer_input_cap_by_size = torch::full({1}, .3, dtype);
  state.buffer_slew_axis = torch::zeros({1}, dtype);
  state.buffer_load_axis = torch::tensor({0., 2.}, dtype);
  state.buffer_delay_lut = torch::zeros({1, 1, 2}, dtype);
  state.buffer_output_slew_lut = torch::tensor({0., 2.}, dtype).reshape({1, 1, 2});
  state.buffer_input_cap_by_size_rise = state.buffer_input_cap_by_size;
  state.buffer_slew_axis_rise = state.buffer_slew_axis;
  state.buffer_load_axis_rise = state.buffer_load_axis;
  state.buffer_delay_lut_rise = state.buffer_delay_lut;
  state.buffer_output_slew_lut_rise = state.buffer_output_slew_lut;
  state.buffer_input_cap_by_size_fall = torch::full({1}, .2, dtype);
  state.buffer_slew_axis_fall = state.buffer_slew_axis;
  state.buffer_load_axis_fall = state.buffer_load_axis;
  state.buffer_delay_lut_fall = state.buffer_delay_lut;
  state.buffer_output_slew_lut_fall = torch::ones({1, 1, 2}, dtype);
  state.buffer_slew_limit_ps = .5; state.buffer_cap_limit_pf = .4;
  SegmentCountTimingProvider provider(topology(), state, torch::tensor({10, 42}, torch::kLong),
      torch::full({43}, 7, torch::kLong));
  SparseTimingLevel level;
  level.pins = torch::tensor({10, 42}, torch::kLong); level.net = torch::tensor({{0, 1}}, torch::kLong);
  TimingLanes source{torch::zeros({2}, dtype), torch::zeros({2}, dtype),
                     torch::full({2}, .2, dtype), torch::full({2}, .3, dtype)};
  TimingLanes base{torch::zeros({1}, dtype), torch::zeros({1}, dtype),
                   torch::ones({1}, dtype), torch::ones({1}, dtype)};
  const auto evaluate = [&] {
    provider.begin_forward();
    provider.update_level(level, source, {}, {}, base);
    return provider.virtual_buffer_violations();
  };
  const auto tolerance = dtype == torch::kFloat64 ? 1e-12 : 2e-6;
  auto values = evaluate();
  // The first repeater is slew-limited by fall; the second by rise. Taking
  // the worse phase of a whole chain would yield 1.0 ps instead of 1.2667 ps.
  TORCH_CHECK(std::abs(values[0].item<double>() - 19./15.) < tolerance,
              "virtual slew aggregation must select the worse phase per repeater");
  TORCH_CHECK(std::abs(values[1].item<double>() / 1000. - 13./15.) < tolerance, "virtual output-cap excess is wrong");
  { torch::NoGradGuard guard; state.z.fill_(1.5); }
  values = evaluate();
  // Interpolate per-phase, per-repeater constraints before the phase maximum.
  TORCH_CHECK(std::abs(values[0].item<double>() - 53./60.) < tolerance,
              "relaxed count slew constraints used the wrong interpolation boundary");
  TORCH_CHECK(std::abs(values[1].item<double>() / 1000. - 53./60.) < tolerance, "relaxed output-cap excess is wrong");
  const auto gradient = torch::autograd::grad({values[0] + values[1] / 1000.}, {state.z})[0];
  TORCH_CHECK(std::abs(gradient.item<double>() - 11./15.) < tolerance,
              "virtual constraint gradients do not follow the count state");
  { torch::NoGradGuard guard; state.z.zero_(); }
  values = evaluate();
  TORCH_CHECK(values[0].item<double>() == 0 && values[1].item<double>() == 0,
              "virtual constraints leaked from a previous timing forward");
}

void check_sparse_source_gradient(torch::ScalarType dtype) {
  SegmentCountState state;
  state.z = torch::ones({1}, dtype);
  state.max_repeater_count = 2;
  state.buffer_input_cap = torch::full({1}, .3, dtype);
  state.buffer_delay = torch::full({1}, .4, dtype);
  state.buffer_output_slew = torch::full({1}, .5, dtype);
  SegmentCountTimingProvider provider(topology(), state, torch::tensor({10, 42}, torch::kLong),
      torch::full({43}, 7, torch::kLong));
  SparseTimingLevel level;
  level.pins = torch::tensor({10, 42}, torch::kLong);
  level.net = torch::tensor({{0, 1}, {0, 1}, {0, 1}}, torch::kLong);
  auto parameter = torch::full({}, .7, torch::TensorOptions().dtype(dtype).requires_grad(true));
  const auto evaluate = [&] {
    provider.begin_forward();
    auto source_slew = torch::stack({parameter, torch::zeros({}, dtype)});
    TimingLanes source{torch::zeros({2}, dtype), torch::zeros({2}, dtype), source_slew, source_slew + .2};
    TimingLanes base{torch::zeros({3}, dtype), torch::zeros({3}, dtype),
                    torch::full({3}, 10., dtype), torch::full({3}, 10., dtype)};
    auto result = provider.update_level(level, source, {}, {}, base);
    return result[2].sum() + .7 * result[3].sum();
  };
  const auto gradient = torch::autograd::grad({evaluate()}, {parameter})[0].item<double>();
  const double epsilon = dtype == torch::kFloat64 ? 1e-5 : 1e-2;
  torch::NoGradGuard guard;
  parameter.fill_(.7 + epsilon); const auto plus = evaluate().item<double>();
  parameter.fill_(.7 - epsilon); const auto minus = evaluate().item<double>();
  const auto finite = (plus - minus) / (2 * epsilon);
  TORCH_CHECK(std::abs(gradient - finite) < (dtype == torch::kFloat64 ? 1e-7 : 5e-4),
              "duplicate sparse net rows multiplied the physical driver slew gradient: analytic=", gradient, " finite=", finite);
}

void check_static_residual(torch::ScalarType dtype) {
  SegmentCountState state;
  state.z = torch::zeros({1}, torch::TensorOptions().dtype(dtype).requires_grad(true));
  state.buffer_input_cap = torch::full({1}, 0.3, dtype);
  state.buffer_delay = torch::full({1}, 0.4, dtype);
  state.buffer_output_slew = torch::full({1}, 0.5, dtype);
  state.max_repeater_count = 2;
  SegmentCountTimingProvider provider(topology(), state, torch::tensor({10, 42}, torch::kLong),
      torch::full({43}, 7, torch::kLong));
  SparseTimingLevel level;
  level.pins = torch::tensor({10, 42}, torch::kLong);
  level.net = torch::tensor({{0, 1}}, torch::kLong);
  TimingLanes source{torch::full({2}, 1048576., dtype), torch::full({2}, 524288., dtype),
                     torch::full({2}, 262144., dtype), torch::full({2}, 131072., dtype)};
  TimingLanes base{torch::full({1}, 0.13, dtype), torch::full({1}, 0.21, dtype),
                   torch::full({1}, 0.31, dtype), torch::full({1}, 0.41, dtype)};
  auto result = provider.update_level(level, source, {}, {}, base);
  for (int lane = 0; lane < 4; ++lane)
    TORCH_CHECK(torch::equal(result[lane], base[lane]), "zero-count residual changed static lane ", lane);
  base[2] = -base[2]; base[3] = -base[3];
  result = provider.update_level(level, source, {}, {}, base);
  TORCH_CHECK(result[2].item<double>() == 0 && result[3].item<double>() == 0,
              "residual produced negative downstream slew");
  base[2] = -base[2]; base[3] = -base[3];
  for (auto& lane : source) lane.fill_(std::numeric_limits<double>::infinity());
  result = provider.update_level(level, source, {}, {}, base);
  for (int lane = 0; lane < 4; ++lane)
    TORCH_CHECK(torch::equal(result[lane], base[lane]), "nonfinite dynamic lane lost the static fallback");
}

void check_smooth_static_arrival(torch::ScalarType dtype) {
  SegmentCountState state;
  state.z = torch::ones({1}, dtype);
  state.max_repeater_count = 2;
  state.buffer_input_cap = torch::full({1}, .3, dtype);
  state.buffer_delay = torch::full({1}, .4, dtype);
  state.buffer_output_slew = torch::full({1}, .5, dtype);
  constexpr double tau = 2.;
  SegmentCountTimingProvider provider(topology(), state, torch::tensor({10, 10, 42}, torch::kLong),
      torch::full({43}, 7, torch::kLong), true, tau);
  SparseTimingLevel level;
  level.pins = torch::tensor({10, 10, 42}, torch::kLong);
  // Physical static timing has one arc to pin 42, even when two launch
  // states revisit it with unequal fanout in the sparse callback.
  level.net = torch::tensor({{0, 2}, {0, 2}, {0, 2}, {1, 2}}, torch::kLong);
  auto rise_arrival = torch::tensor({.7, 1.3, 0.}, dtype).requires_grad_(true);
  auto fall_arrival = torch::tensor({.9, 1.5, 0.}, dtype).requires_grad_(true);
  TimingLanes source{rise_arrival, fall_arrival, torch::full({3}, .7, dtype), torch::full({3}, .9, dtype)};
  auto rise_delay = torch::full({43}, .13, dtype).requires_grad_(true);
  auto fall_delay = torch::full({43}, .21, dtype).requires_grad_(true);
  TimingPair delays{rise_delay, fall_delay}, impulses{torch::zeros({43}, dtype), torch::zeros({43}, dtype)};
  const auto base = net_aat_native(level.net,
      {source[0], source[1], source[2], source[3], rise_delay.index({level.pins}),
       fall_delay.index({level.pins}), impulses[0].index({level.pins}), impulses[1].index({level.pins})}, 1e-8);
  provider.begin_forward();
  const auto result = provider.update_level(level, source, delays, impulses, base);
  const auto inserted = provider.forward(torch::zeros({1}, dtype), torch::full({1}, .7, dtype));
  auto zero_state = state;
  zero_state.z = torch::zeros_like(state.z);
  SegmentCountTimingProvider zero_provider(topology(), zero_state);
  const auto zero = zero_provider.forward(torch::zeros({1}, dtype), torch::full({1}, .7, dtype));
  const auto expected = rise_arrival.index({level.net.select(1, 0)})
      + tau * std::log1p(std::exp(.13 / tau)) + inserted.sink_arrival - zero.sink_arrival;
  const auto tolerance = dtype == torch::kFloat64 ? 1e-12 : 2e-6;
  TORCH_CHECK(torch::allclose(result[0], expected, tolerance, tolerance),
              "sparse provider omitted the physical zero-AAT smooth aggregation: ", result[0], " vs ", expected);
  const auto gradients = torch::autograd::grad({result[0].sum() + .7 * result[1].sum()},
      {rise_arrival, fall_arrival, rise_delay, fall_delay});
  TORCH_CHECK(torch::allclose(gradients[0], torch::tensor({3., 1., 0.}, dtype), tolerance, tolerance)
      && torch::allclose(gradients[1], torch::tensor({2.1, .7, 0.}, dtype), tolerance, tolerance),
      "physical arrival aggregation changed launch-state ownership");
  TORCH_CHECK(std::abs(gradients[2][42].item<double>() - 4. / (1. + std::exp(-.13 / tau))) < 4 * tolerance
      && std::abs(gradients[3][42].item<double>() - 2.8 / (1. + std::exp(-.21 / tau))) < 4 * tolerance,
      "static delay VJP omitted the zero-AAT smooth aggregation");

  // B acceptance disables count gradients, but still evaluates the complete
  // candidate domain. A zero-count tree retains its physical smooth-static
  // timing until the flow explicitly switches back to the accepted-net view.
  state.z.zero_();
  provider.set_state(state);
  provider.set_timing_active_only(false);
  const auto trial = provider.update_level(level, source, delays, impulses, base);
  const auto zero_expected = rise_arrival.index({level.net.select(1, 0)})
      + tau * std::log1p(std::exp(.13 / tau));
  TORCH_CHECK(torch::allclose(trial[0], zero_expected, tolerance, tolerance),
              "fixed-count B trial omitted zero-count candidate smooth-static timing");
  provider.set_timing_active_only(true);
  const auto ordinary = provider.update_level(level, source, delays, impulses, base);
  for (int lane = 0; lane < 4; ++lane)
    TORCH_CHECK(torch::equal(ordinary[lane], base[lane]), "ordinary GP did not restore zero-count net fallback");
  provider.set_timing_active_only(false);
  TORCH_CHECK(torch::equal(provider.update_level(level, source, delays, impulses, base)[0], trial[0]),
              "B domain was not restored for the next candidate evaluation");
}

void check_active_net_gradients(const SegmentCountState& device_state, torch::ScalarType dtype) {
  // Three independent RC trees, with two segments on the middle tree and a
  // segment at the end of the global edge domain.  Select the latter two
  // trees, reverse their callback order, and repeat one sink row.  Local edge
  // positions must never be used as global node/edge/segment indices.
  SegmentCountTopology forest = topology();
  forest.net_ids = torch::tensor({7, 23, 31}, torch::kLong);
  forest.net_topo_start = torch::tensor({0, 3, 6, 9}, torch::kLong);
  forest.net_flat_topo_sort = torch::arange(9, torch::kLong);
  forest.node_level = torch::tensor({0, 1, 2, 0, 1, 2, 0, 1, 2}, torch::kLong);
  forest.node_net_index = torch::tensor({0, 0, 0, 1, 1, 1, 2, 2, 2}, torch::kLong);
  forest.edge_start = torch::tensor({0, 1, 2, 2, 3, 4, 4, 5, 6, 6}, torch::kLong);
  forest.edge_parent_compact_id = torch::tensor({0, 1, 3, 4, 6, 7}, torch::kLong);
  forest.edge_child_compact_id = torch::tensor({1, 2, 4, 5, 7, 8}, torch::kLong);
  forest.edge_resistance = torch::tensor({1.0, 0.7, 1.4, 0.8, 0.6, 1.7}, dtype);
  forest.edge_capacitance = torch::tensor({0.2, 0.4, 0.8, 0.3, 0.6, 1.1}, dtype);
  forest.node_capacitance = torch::tensor({0., 0., 1., 0., 0., 1.7, 0., 0., 0.9}, dtype);
  forest.node_capacitance_fall = forest.node_capacitance * 1.3;
  forest.edge_to_segment_id = torch::tensor({0, -1, 1, 2, -1, 3}, torch::kLong);
  forest.segment_ids = torch::arange(4, torch::kLong);
  forest.parent_cap_fraction = topology().parent_cap_fraction.to(dtype).repeat({4, 1});
  forest.child_cap_fraction = forest.parent_cap_fraction.clone();
  forest.segment_sub_resistance_fraction = topology().segment_sub_resistance_fraction.to(dtype).repeat({4, 1, 1});
  forest.sink_node_id = torch::tensor({2, 5, 8}, torch::kLong);
  forest.sink_net_index = torch::tensor({0, 1, 2}, torch::kLong);
  forest.sink_pin_id = torch::tensor({42, 43, 44}, torch::kLong);
  forest.driver_pin_id = torch::tensor({10, 11, 12}, torch::kLong);
  forest.driver_arrival = torch::tensor({1., 2., 3.}, dtype);
  forest.driver_slew = torch::tensor({0.1, 0.2, 0.3}, dtype);
  forest.driver_fall_arrival = forest.driver_arrival + 0.2;
  forest.driver_fall_slew = forest.driver_slew + 0.3;
  auto pins_to_nets = torch::full({45}, -1, torch::kLong);
  for (int net = 0; net < 3; ++net) {
    pins_to_nets.index_put_({10 + net}, forest.net_ids[net]);
    pins_to_nets.index_put_({42 + net}, forest.net_ids[net]);
  }
  SegmentCountState state = device_state;
  state.buffer_slew_limit_ps = .4; state.buffer_cap_limit_pf = .7;
  state.z = torch::tensor({0.4, 1.2, 0.7, 1.5}, dtype).requires_grad_(true);
  state.buffer_input_cap = torch::full({4}, 0.3, dtype);
  state.buffer_delay = torch::full({4}, 0.4, dtype);
  state.buffer_output_slew = torch::full({4}, 0.5, dtype);
  SegmentCountTimingProvider callback_provider(forest, state, torch::arange(45, torch::kLong), pins_to_nets);
  SparseTimingLevel level;
  level.pins = torch::tensor({12, 44, 11, 43, 41}, torch::kLong);
  level.net = torch::tensor({{0, 1}, {2, 3}, {0, 1}, {4, 4}}, torch::kLong);
  const auto constants = torch::tensor({0.7, 0.1, 0.8, 0.2, 0.3}, dtype);
  const auto upstream = torch::tensor({0.2, 0., 0.4, 0., 0.}, dtype);
  const auto evaluate = [&](bool active) {
    callback_provider.begin_forward();
    if (active) ::setenv("ECC_PLACEOPT_S5B1_SEGMENT_ACTIVE_SUBGRAPH", "1", 1);
    else ::setenv("ECC_PLACEOPT_S5B1_SEGMENT_ACTIVE_SUBGRAPH", "0", 1);
    ecc_placeopt::refresh_runtime_env();
    // Source slew and AAT depend on a count on the omitted upstream net.
    // Detaching the zero-z forward would corrupt this gradient even though
    // its values, and its direct derivative with respect to z, look right.
    TimingLanes source{constants + state.z[0] * upstream,
                        constants + 0.2 + state.z[0] * upstream,
                        constants + state.z[0] * upstream,
                        constants + 0.3 + state.z[0] * upstream};
    TimingLanes base{torch::full({4}, 0.2, dtype), torch::full({4}, 0.3, dtype),
                      torch::full({4}, 0.4, dtype), torch::full({4}, 0.5, dtype)};
    auto update = callback_provider.update_level(level, source, {}, {}, base);
    auto loss = update[0].sum() + 0.7 * update[1].sum() + 0.4 * update[2].sum() + 0.2 * update[3].sum();
    const auto drv = callback_provider.virtual_buffer_violations();
    loss = loss + .17 * drv[0] + .13 * drv[1];
    auto gradient = torch::autograd::grad({loss}, {state.z})[0];
    return std::pair<TimingLanes, torch::Tensor>{update, gradient};
  };
  auto full = evaluate(false);
  auto active = evaluate(true);
  ::unsetenv("ECC_PLACEOPT_S5B1_SEGMENT_ACTIVE_SUBGRAPH");
  ecc_placeopt::refresh_runtime_env();
  const auto tolerance = dtype == torch::kFloat64 ? 1e-12 : 2e-6;
  for (int lane = 0; lane < 4; ++lane) {
    TORCH_CHECK(torch::allclose(full.first[lane], active.first[lane], tolerance, tolerance),
                "active net view changed callback values on lane ", lane);
  }
  TORCH_CHECK(torch::isfinite(full.second).all().item<bool>()
                  && torch::isfinite(active.second).all().item<bool>()
                  && torch::allclose(full.second, active.second, tolerance, tolerance),
              "active net view changed z/source gradients: ", full.second, " vs ", active.second);
  // At z=0 the residual must cancel source gradients, rather than add a
  // spurious positive derivative from the upstream driver's slew.
  {
    torch::NoGradGuard no_grad;
    state.z.zero_();
  }
  full = evaluate(false);
  active = evaluate(true);
  ::unsetenv("ECC_PLACEOPT_S5B1_SEGMENT_ACTIVE_SUBGRAPH");
  ecc_placeopt::refresh_runtime_env();
  TORCH_CHECK(full.second[0].abs().item<double>() < tolerance
                  && active.second[0].abs().item<double>() < tolerance,
              "zero-z baseline lost the source gradient cancellation");

  // Continued GP differentiates physical geometry/caps and upstream source
  // state, with repeater counts fixed. Compare pruning against the complete
  // callback and root overlay, including zero nets in the same sparse level.
  state.z.requires_grad_(false);
  state.z.copy_(torch::tensor({0., 1., 0., 0.}, dtype));
  forest.edge_resistance.requires_grad_(true);
  forest.edge_capacitance.requires_grad_(true);
  forest.node_capacitance.requires_grad_(true);
  forest.node_capacitance_fall.requires_grad_(true);
  auto source_parameter = torch::full({}, .4, torch::TensorOptions().dtype(dtype).requires_grad(true));
  const auto evaluate_fixed = [&](bool prune) {
    callback_provider.begin_forward();
    ::setenv("ECC_PLACEOPT_S5B1_SEGMENT_FIXED_COUNT_PRUNE", prune ? "1" : "0", 1);
    ecc_placeopt::refresh_runtime_env();
    TimingLanes source{constants + source_parameter * upstream,
                      constants + .2 + source_parameter * upstream,
                      constants + source_parameter * upstream,
                      constants + .3 + source_parameter * upstream};
    TimingLanes base{torch::full({4}, .2, dtype), torch::full({4}, .3, dtype),
                    torch::full({4}, .4, dtype), torch::full({4}, .5, dtype)};
    auto update = callback_provider.update_level(level, source, {}, {}, base);
    auto caps = callback_provider.overlay_driver_caps({torch::ones({45}, dtype), torch::ones({45}, dtype)});
    auto loss = update[0].sum() + .7 * update[1].sum() + .4 * update[2].sum() + .2 * update[3].sum()
                + .13 * caps[0].sum() + .19 * caps[1].sum();
    const auto drv = callback_provider.virtual_buffer_violations();
    loss = loss + .17 * drv[0] + .13 * drv[1];
    for (const auto& target : {source_parameter, forest.edge_resistance, forest.edge_capacitance,
                              forest.node_capacitance, forest.node_capacitance_fall}) loss = loss + 0 * target.sum();
    auto gradients = torch::autograd::grad({loss}, {source_parameter, forest.edge_resistance,
        forest.edge_capacitance, forest.node_capacitance, forest.node_capacitance_fall});
    return std::tuple{update, caps, torch::cat({gradients[0].reshape({1}), gradients[1], gradients[2], gradients[3], gradients[4]})};
  };
  for (int iteration = 0; iteration < 2; ++iteration) {
    auto [reference_lanes, reference_caps, reference_gradient] = evaluate_fixed(false);
    auto [pruned_lanes, pruned_caps, pruned_gradient] = evaluate_fixed(true);
    for (int lane = 0; lane < 4; ++lane)
      TORCH_CHECK(torch::equal(reference_lanes[lane], pruned_lanes[lane]), "fixed-count pruning changed callback values");
    for (int lane = 0; lane < 2; ++lane)
      TORCH_CHECK(torch::equal(reference_caps[lane], pruned_caps[lane]), "fixed-count pruning changed driver loads");
    TORCH_CHECK(torch::allclose(reference_gradient, pruned_gradient, tolerance, tolerance),
                "fixed-count pruning changed geometry/cap/source VJPs");
    // Exercise in-place count mutation and the all-zero identity path.
    state.z.zero_();
  }
  ::unsetenv("ECC_PLACEOPT_S5B1_SEGMENT_FIXED_COUNT_PRUNE");
  ecc_placeopt::refresh_runtime_env();
}

}  // namespace

int main(int argc, char** argv) {
  try {
    TORCH_CHECK(argc == 1 || (argc == 2 && std::string(argv[1]) == "--native-transfer"),
                "usage: test_segment_count_timing_provider [--native-transfer]");
    const auto* native_transfer = argc == 2 ? "1" : "0";
    setenv("ECC_PLACEOPT_S5B1_SEGMENT_NATIVE_TRANSFER", native_transfer, 1);
    ecc_placeopt::refresh_runtime_env();
    check_zero_wire_slew_vjp(torch::kFloat32);
    check_zero_wire_slew_vjp(torch::kFloat64);
    check_capacitance_accumulation_order(torch::kFloat32);
    check_capacitance_accumulation_order(torch::kFloat64);
    check_fixed_buffer_lut_vjp(torch::kFloat32);
    check_fixed_buffer_lut_vjp(torch::kFloat64);
    SegmentCountState state;
    state.z = torch::zeros({1}, torch::TensorOptions().dtype(torch::kFloat64).requires_grad(true));
    state.buffer_input_cap = torch::tensor({0.3}, torch::kFloat64);
    state.buffer_delay = torch::tensor({0.4}, torch::kFloat64);
    state.buffer_output_slew = torch::tensor({0.5}, torch::kFloat64);
    state.max_repeater_count = 2;
    auto pin_net = torch::zeros({43}, torch::kLong);
    pin_net.index_put_({10}, 7);
    pin_net.index_put_({42}, 7);
    SegmentCountTimingProvider provider(topology(), state, torch::tensor({10, 42}, torch::kLong), pin_net);

    auto drivers = torch::zeros({1}, torch::kFloat64);
    auto slews = torch::tensor({0.1}, torch::kFloat64);
    auto zero = provider.forward(drivers, slews);
    TORCH_CHECK(std::abs(zero.sink_arrival.item<double>() - 2.4) < 1e-12,
                "zero-count static RC mismatch: ", zero.sink_arrival.item<double>());
    auto objective = zero.sink_arrival.sum() + zero.sink_slew.sum();
    auto gradient = torch::autograd::grad({objective}, {state.z})[0];
    TORCH_CHECK(torch::isfinite(gradient).all().item<bool>() && gradient.abs().sum().item<double>() > 0.,
                "segment-count z gradient is invalid or zero");

    {
      torch::NoGradGuard guard;
      state.z.fill_(1.0);
    }
    auto one = provider.forward(drivers, slews);
    TORCH_CHECK(one.sink_arrival.item<double>() < zero.sink_arrival.item<double>(),
                "one repeater did not reduce the synthetic arrival");
    // Route-B retains half of the incoming wire capacitance at the inserted
    // buffer.  With z=1 this fixture has 0.3 device cap + 0.5*0.2*0.5 = 0.35
    // at the repeater input, yielding the reference arrival below.
    TORCH_CHECK(std::abs(one.sink_arrival.item<double>() - 2.3) < 1e-12,
                "upstream retained cap is missing from one-count timing: ",
                one.sink_arrival.item<double>());

    // The live S5B1 state carries the complete one-type device LUT.  Use
    // affine tables so the expected value exercises both the slew and load
    // interpolation (the old scalar delay/slew fields would produce a
    // different result).
    SegmentCountState lut_state;
    lut_state.z = torch::ones({1}, torch::TensorOptions().dtype(torch::kFloat64).requires_grad(true));
    lut_state.buffer_input_cap = torch::tensor({0.3}, torch::kFloat64);
    lut_state.buffer_delay = torch::zeros({1}, torch::kFloat64);
    lut_state.buffer_output_slew = torch::zeros({1}, torch::kFloat64);
    lut_state.buffer_input_cap_by_size = torch::tensor({0.3}, torch::kFloat64);
    lut_state.buffer_slew_axis = torch::tensor({0.0, 1.0}, torch::kFloat64);
    lut_state.buffer_load_axis = torch::tensor({0.0, 2.0}, torch::kFloat64);
    lut_state.buffer_delay_lut = torch::tensor({{{0.2, 1.2}, {1.2, 2.2}}}, torch::kFloat64);
    lut_state.buffer_output_slew_lut = torch::tensor({{{0.3, 0.8}, {0.8, 1.3}}}, torch::kFloat64);
    lut_state.max_repeater_count = 2;
    SegmentCountTimingProvider lut_provider(topology(), lut_state,
                                            torch::tensor({10, 42}, torch::kLong), pin_net);
    auto lut_one = lut_provider.forward(drivers, slews);
    const double log10 = std::log(10.0);
    const double first_wire = 0.5 * (0.3 + 0.5 * 0.2 * 0.5);
    const double first_slew = std::sqrt(0.1 * 0.1 + (log10 * first_wire) * (log10 * first_wire));
    const double buffer_delay = 0.2 + first_slew + 0.5 * 1.3;
    const double buffer_slew = 0.3 + 0.5 * first_slew + 0.25 * 1.3;
    const double final_wire = 0.5 * (1.2 + 0.5 * 0.2 * 0.5);
    const double segment_delay = first_wire + buffer_delay + final_wire;
    const double final_slew = std::sqrt(buffer_slew * buffer_slew
                                        + (log10 * final_wire) * (log10 * final_wire));
    const double expected_lut_arrival = segment_delay + 1.1;
    const double expected_lut_slew = std::sqrt(final_slew * final_slew
                                               + (log10 * 1.1) * (log10 * 1.1));
    TORCH_CHECK(std::abs(lut_one.sink_arrival.item<double>() - expected_lut_arrival) < 1e-12,
                "device LUT transfer mismatch: ", lut_one.sink_arrival.item<double>(),
                " expected ", expected_lut_arrival);
    TORCH_CHECK(std::abs(lut_one.sink_slew.item<double>() - expected_lut_slew) < 1e-12,
                "device LUT slew transfer mismatch: ", lut_one.sink_slew.item<double>(),
                " expected ", expected_lut_slew);
    auto lut_objective = lut_one.sink_arrival.sum() + lut_one.sink_slew.sum();
    auto lut_gradient = torch::autograd::grad({lut_objective}, {lut_state.z})[0];
    TORCH_CHECK(torch::isfinite(lut_gradient).all().item<bool>()
                    && lut_gradient.abs().sum().item<double>() > 0.0,
                "device LUT transfer has no finite z gradient");
    {
      torch::NoGradGuard guard;
      lut_state.z.fill_(2.0);
    }
    auto lut_two = lut_provider.forward(drivers, slews);
    const double sub_wire = (0.3 + 0.5 * 0.2 / 3.0) / 3.0;
    const double slew0 = std::sqrt(0.1 * 0.1 + (log10 * sub_wire) * (log10 * sub_wire));
    const double delay0 = 0.2 + slew0 + 0.5 * (0.3 + 0.2 / 3.0);
    const double buffer_slew0 = 0.3 + 0.5 * slew0 + 0.25 * (0.3 + 0.2 / 3.0);
    const double slew1 = std::sqrt(buffer_slew0 * buffer_slew0
                                   + (log10 * sub_wire) * (log10 * sub_wire));
    const double delay1 = 0.2 + slew1 + 0.5 * (1.2 + 0.2 / 3.0);
    const double buffer_slew1 = 0.3 + 0.5 * slew1 + 0.25 * (1.2 + 0.2 / 3.0);
    const double final_wire_two = (1.2 + 0.5 * 0.2 / 3.0) / 3.0;
    const double expected_two_arrival = sub_wire + delay0 + sub_wire + delay1 + final_wire_two + 1.1;
    const double expected_two_slew = std::sqrt(buffer_slew1 * buffer_slew1
                                               + (log10 * final_wire_two) * (log10 * final_wire_two));
    const double expected_sink_two_slew = std::sqrt(expected_two_slew * expected_two_slew
                                                    + (log10 * 1.1) * (log10 * 1.1));
    TORCH_CHECK(std::abs(lut_two.sink_arrival.item<double>() - expected_two_arrival) < 1e-12,
                "two-stage device LUT transfer mismatch: ", lut_two.sink_arrival.item<double>(),
                " expected ", expected_two_arrival);
    TORCH_CHECK(std::abs(lut_two.sink_slew.item<double>() - expected_sink_two_slew) < 1e-12,
                "two-stage device LUT slew transfer mismatch: ", lut_two.sink_slew.item<double>(),
                " expected ", expected_sink_two_slew);

    // A fixed master selects one row of Python's complete legal buffer table;
    // lookup must not silently use row zero when the selected row is nonzero.
    SegmentCountState selected_state = lut_state;
    selected_state.buffer_input_cap = torch::tensor({0.6}, torch::kFloat64);
    selected_state.buffer_input_cap_by_size = torch::tensor({0.3, 0.6}, torch::kFloat64);
    selected_state.buffer_delay_lut = torch::stack({
        lut_state.buffer_delay_lut.index({0}),
        lut_state.buffer_delay_lut.index({0}) + 10.0,
    });
    selected_state.buffer_output_slew_lut = torch::stack({
        lut_state.buffer_output_slew_lut.index({0}),
        lut_state.buffer_output_slew_lut.index({0}) + 5.0,
    });
    selected_state.fixed_bsu_index = 1;
    SegmentCountTimingProvider selected_provider(topology(), selected_state,
                                                 torch::tensor({10, 42}, torch::kLong), pin_net);
    auto selected_one = selected_provider.forward(drivers, slews);
    TORCH_CHECK(selected_one.sink_arrival.item<double>() > lut_one.sink_arrival.item<double>() + 9.0,
                "fixed nonzero bsu row was not used for device lookup: ",
                selected_one.sink_arrival.item<double>(), " vs ", lut_one.sink_arrival.item<double>());

    SparseTimingLevel level;
    level.pins = torch::tensor({10, 42}, torch::kLong);
    level.net = torch::tensor({{0, 1}}, torch::kLong);
    TimingLanes lanes{torch::tensor({0.0, 0.0}, torch::kFloat64), torch::tensor({0.0, 0.0}, torch::kFloat64),
                      torch::tensor({0.1, 0.1}, torch::kFloat64), torch::tensor({0.1, 0.1}, torch::kFloat64)};
    TimingLanes base{torch::zeros({1}, torch::kFloat64), torch::zeros({1}, torch::kFloat64),
                     torch::zeros({1}, torch::kFloat64), torch::zeros({1}, torch::kFloat64)};

    // Python's live provider selects phase_luts["rise"] and phase_luts["fall"]
    // independently.  The native callback must preserve that lane-specific
    // choice instead of reusing the timing_sense=None average table.
    SegmentCountState phase_state = lut_state;
    phase_state.z = torch::ones({1}, torch::TensorOptions().dtype(torch::kFloat64).requires_grad(true));
    phase_state.buffer_input_cap_by_size_rise = torch::tensor({0.4}, torch::kFloat64);
    phase_state.buffer_slew_axis_rise = phase_state.buffer_slew_axis;
    phase_state.buffer_load_axis_rise = phase_state.buffer_load_axis;
    phase_state.buffer_delay_lut_rise = phase_state.buffer_delay_lut + 2.0;
    phase_state.buffer_output_slew_lut_rise = phase_state.buffer_output_slew_lut + 1.0;
    phase_state.buffer_input_cap_by_size_fall = torch::tensor({0.5}, torch::kFloat64);
    phase_state.buffer_slew_axis_fall = phase_state.buffer_slew_axis;
    phase_state.buffer_load_axis_fall = phase_state.buffer_load_axis;
    phase_state.buffer_delay_lut_fall = phase_state.buffer_delay_lut + 3.0;
    phase_state.buffer_output_slew_lut_fall = phase_state.buffer_output_slew_lut + 2.0;
    SegmentCountTimingProvider phase_provider(topology(), phase_state,
                                              torch::tensor({10, 42}, torch::kLong), pin_net);
    auto phase_updated = phase_provider.update_level(level, lanes,
        {torch::zeros({2}, torch::kFloat64), torch::zeros({2}, torch::kFloat64)},
        {torch::zeros({2}, torch::kFloat64), torch::zeros({2}, torch::kFloat64)}, base);
    SegmentCountState rise_state = phase_state;
    rise_state.buffer_input_cap_by_size = rise_state.buffer_input_cap_by_size_rise;
    rise_state.buffer_slew_axis = rise_state.buffer_slew_axis_rise;
    rise_state.buffer_load_axis = rise_state.buffer_load_axis_rise;
    rise_state.buffer_delay_lut = rise_state.buffer_delay_lut_rise;
    rise_state.buffer_output_slew_lut = rise_state.buffer_output_slew_lut_rise;
    rise_state.buffer_input_cap_by_size_rise = torch::Tensor();
    rise_state.buffer_slew_axis_rise = torch::Tensor();
    rise_state.buffer_load_axis_rise = torch::Tensor();
    rise_state.buffer_delay_lut_rise = torch::Tensor();
    rise_state.buffer_output_slew_lut_rise = torch::Tensor();
    rise_state.buffer_input_cap_by_size_fall = torch::Tensor();
    rise_state.buffer_slew_axis_fall = torch::Tensor();
    rise_state.buffer_load_axis_fall = torch::Tensor();
    rise_state.buffer_delay_lut_fall = torch::Tensor();
    rise_state.buffer_output_slew_lut_fall = torch::Tensor();
    SegmentCountTimingProvider rise_provider(topology(), rise_state,
                                             torch::tensor({10, 42}, torch::kLong), pin_net);
    auto rise_expected = rise_provider.update_level(level, lanes,
        {torch::zeros({2}, torch::kFloat64), torch::zeros({2}, torch::kFloat64)},
        {torch::zeros({2}, torch::kFloat64), torch::zeros({2}, torch::kFloat64)}, base);
    SegmentCountState fall_state = rise_state;
    fall_state.buffer_input_cap_by_size = phase_state.buffer_input_cap_by_size_fall;
    fall_state.buffer_slew_axis = phase_state.buffer_slew_axis_fall;
    fall_state.buffer_load_axis = phase_state.buffer_load_axis_fall;
    fall_state.buffer_delay_lut = phase_state.buffer_delay_lut_fall;
    fall_state.buffer_output_slew_lut = phase_state.buffer_output_slew_lut_fall;
    SegmentCountTimingProvider fall_provider(topology(), fall_state,
                                             torch::tensor({10, 42}, torch::kLong), pin_net);
    auto fall_expected = fall_provider.update_level(level, lanes,
        {torch::zeros({2}, torch::kFloat64), torch::zeros({2}, torch::kFloat64)},
        {torch::zeros({2}, torch::kFloat64), torch::zeros({2}, torch::kFloat64)}, base);
    TORCH_CHECK(std::abs(phase_updated[0].item<double>() - rise_expected[0].item<double>()) < 1e-12
                    && std::abs(phase_updated[1].item<double>() - fall_expected[1].item<double>()) < 1e-12,
                "phase-specific Route-B LUTs were not selected per timing lane");
    TORCH_CHECK(std::abs(phase_updated[0].item<double>() - phase_updated[1].item<double>()) > 1e-6,
                "rise/fall Route-B LUTs unexpectedly collapsed to one lane");

    check_live_geometry(phase_state, torch::kFloat32);
    check_live_geometry(phase_state, torch::kFloat64);
    check_virtual_buffer_violations(torch::kFloat32);
    check_virtual_buffer_violations(torch::kFloat64);
    check_sparse_source_gradient(torch::kFloat32);
    check_sparse_source_gradient(torch::kFloat64);
    check_static_residual(torch::kFloat32);
    check_static_residual(torch::kFloat64);
    check_smooth_static_arrival(torch::kFloat32);
    check_smooth_static_arrival(torch::kFloat64);
    check_active_net_gradients(phase_state, torch::kFloat64);
    check_active_net_gradients(phase_state, torch::kFloat32);

    auto base_rise = torch::zeros({43}, torch::kFloat64);
    auto base_fall = torch::zeros({43}, torch::kFloat64);
    base_rise.index_put_({10}, 10.0);
    base_fall.index_put_({10}, 11.0);
    auto overlaid = provider.overlay_driver_caps({base_rise, base_fall});
    TORCH_CHECK(overlaid[0].index({10}).item<double>() != 10.0
                    && overlaid[1].index({10}).item<double>() != 11.0,
                "segment-count driver cap overlay did not replace the root load");
    TORCH_CHECK(overlaid[0].index({42}).item<double>() == 0.0
                    && overlaid[1].index({42}).item<double>() == 0.0,
                "segment-count driver cap overlay changed a sink pin");

    ::setenv("ECC_PLACEOPT_S5B1_SEGMENT_ACTIVE_SUBGRAPH", "0", 1);
    ecc_placeopt::refresh_runtime_env();
    auto updated = provider.update_level(level, lanes,
                                         {torch::zeros({2}, torch::kFloat64), torch::zeros({2}, torch::kFloat64)},
                                         {torch::zeros({2}, torch::kFloat64), torch::zeros({2}, torch::kFloat64)}, base);
    ::unsetenv("ECC_PLACEOPT_S5B1_SEGMENT_ACTIVE_SUBGRAPH");
    ecc_placeopt::refresh_runtime_env();
  ecc_placeopt::refresh_runtime_env();
    TORCH_CHECK(std::abs(updated[0].item<double>()
                         - (one.sink_arrival.item<double>() - zero.sink_arrival.item<double>())) < 1e-12,
                "sparse callback did not scatter the segment-count delta: ", updated[0].item<double>(),
                " vs ", one.sink_arrival.item<double>() - zero.sink_arrival.item<double>());

    // The default active-net callback must agree with the full-forest
    // reference, including when every callback row belongs to the same net.
    const auto active_updated = provider.update_level(
        level, lanes,
        {torch::zeros({2}, torch::kFloat64), torch::zeros({2}, torch::kFloat64)},
        {torch::zeros({2}, torch::kFloat64), torch::zeros({2}, torch::kFloat64)}, base);
    for (int lane = 0; lane < 4; ++lane) {
      TORCH_CHECK(torch::allclose(active_updated[lane], updated[lane], 1e-12, 1e-12),
                  "active segment subgraph changed sparse callback lane ", lane);
    }

    // A sparse level carries the source timing state for the net row.  The
    // physical pin snapshot can contain a different (max-scattered) slew;
    // the callback must use the level lanes so the two owners see the same
    // source when a candidate net is revisited.
    auto wrong_driver_topology = topology();
    wrong_driver_topology.driver_arrival = torch::tensor({7.0}, torch::kFloat64);
    wrong_driver_topology.driver_slew = torch::tensor({9.0}, torch::kFloat64);
    wrong_driver_topology.driver_fall_arrival = torch::tensor({8.0}, torch::kFloat64);
    wrong_driver_topology.driver_fall_slew = torch::tensor({10.0}, torch::kFloat64);
    auto dynamic_lanes = TimingLanes{
        torch::tensor({0.2, 0.0}, torch::kFloat64), torch::tensor({0.4, 0.0}, torch::kFloat64),
        torch::tensor({0.7, 0.1}, torch::kFloat64), torch::tensor({0.8, 0.1}, torch::kFloat64)};
    SegmentCountTimingProvider dynamic_provider(wrong_driver_topology, state,
                                                 torch::tensor({10, 42}, torch::kLong), pin_net);
    auto expected_driver_topology = topology();
    expected_driver_topology.driver_arrival = torch::tensor({0.2}, torch::kFloat64);
    expected_driver_topology.driver_slew = torch::tensor({0.7}, torch::kFloat64);
    expected_driver_topology.driver_fall_arrival = torch::tensor({0.4}, torch::kFloat64);
    expected_driver_topology.driver_fall_slew = torch::tensor({0.8}, torch::kFloat64);
    SegmentCountTimingProvider expected_driver_provider(expected_driver_topology, state,
                                                        torch::tensor({10, 42}, torch::kLong), pin_net);
    const auto dynamic_update = dynamic_provider.update_level(
        level, dynamic_lanes,
        {torch::zeros({2}, torch::kFloat64), torch::zeros({2}, torch::kFloat64)},
        {torch::zeros({2}, torch::kFloat64), torch::zeros({2}, torch::kFloat64)}, base);
    const auto expected_dynamic_update = expected_driver_provider.update_level(
        level, dynamic_lanes,
        {torch::zeros({2}, torch::kFloat64), torch::zeros({2}, torch::kFloat64)},
        {torch::zeros({2}, torch::kFloat64), torch::zeros({2}, torch::kFloat64)}, base);
    for (int lane = 0; lane < 4; ++lane) {
      TORCH_CHECK(torch::allclose(dynamic_update[lane], expected_dynamic_update[lane], 1e-12, 1e-12),
                  "sparse source state did not override the physical driver snapshot on lane ", lane);
    }

    // Regression for batched edge indexing: the second segment is processed
    // in a depth batch whose local position is zero, while its global edge id
    // is one and its capacitance is deliberately much larger than edge zero.
    // The timing transfer must use edge_indices[position] when selecting C.
    auto interleaved = topology();
    interleaved.edge_capacitance = torch::tensor({0.2, 2.0}, torch::kFloat64);
    interleaved.edge_to_segment_id = torch::tensor({0, 1}, torch::kLong);
    interleaved.segment_ids = torch::tensor({0, 1}, torch::kLong);
    interleaved.segment_parent_node_id = torch::tensor({0, 1}, torch::kLong);
    interleaved.segment_child_node_id = torch::tensor({1, 2}, torch::kLong);
    interleaved.parent_cap_fraction = torch::tensor(
        {{1.0, 0.5, 1.0 / 3.0}, {1.0, 0.5, 1.0 / 3.0}}, torch::kFloat64);
    interleaved.child_cap_fraction = interleaved.parent_cap_fraction.clone();
    interleaved.segment_sub_resistance_fraction = torch::tensor(
        {{{1.0, 0.0, 0.0}, {0.5, 0.5, 0.0}, {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0}},
         {{1.0, 0.0, 0.0}, {0.5, 0.5, 0.0}, {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0}}},
        torch::kFloat64);
    SegmentCountState inter_state;
    inter_state.z = torch::ones({2}, torch::kFloat64);
    inter_state.buffer_input_cap = torch::full({2}, 0.3, torch::kFloat64);
    inter_state.buffer_delay = torch::full({2}, 0.4, torch::kFloat64);
    inter_state.buffer_output_slew = torch::full({2}, 0.5, torch::kFloat64);
    inter_state.max_repeater_count = 2;
    SegmentCountTimingProvider inter_provider(interleaved, inter_state,
                                              torch::tensor({10, 42}, torch::kLong), pin_net);
    const auto interleaved_result = inter_provider.forward(drivers, slews);
    TORCH_CHECK(std::abs(interleaved_result.sink_arrival.item<double>() - 2.8) < 1e-12,
                "batched edge capacitance index selected the wrong edge: ",
                interleaved_result.sink_arrival.item<double>(), " expected 2.8");
    std::cout << "segment count timing provider (native transfer=" << native_transfer << "): ok\n";
  } catch (const std::exception& error) {
    std::cerr << "segment count timing provider: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
