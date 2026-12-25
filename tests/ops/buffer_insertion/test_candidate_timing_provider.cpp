#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/ops/buffer_insertion/candidate_timing_provider.h>

#include <cmath>
#include <cstdlib>
#include <iostream>

using namespace ecc_placeopt::ops;

namespace {

BufferDeviceLut device_lut() {
  BufferDeviceLut lut;
  lut.input_cap_by_size = torch::tensor({1.0, 2.0}, torch::kFloat64);
  lut.input_slew_axis = torch::tensor({0.0, 1.0}, torch::kFloat64);
  lut.output_load_axis = torch::tensor({0.0, 2.0}, torch::kFloat64);
  lut.delay_lut = torch::tensor({{{1.0, 2.0}, {3.0, 4.0}}, {{2.0, 3.0}, {4.0, 5.0}}}, torch::kFloat64);
  lut.output_slew_lut = torch::tensor({{{0.5, 1.0}, {1.5, 2.0}}, {{0.7, 1.2}, {1.7, 2.2}}}, torch::kFloat64);
  return lut;
}

PackedCandidateTopology topology() {
  PackedCandidateTopology p;
  p.net_ids = torch::tensor({7}, torch::kLong);
  p.net_topo_start = torch::tensor({0, 3}, torch::kLong);
  p.net_edge_start = torch::tensor({0, 2}, torch::kLong);
  p.net_sink_start = torch::tensor({0, 1}, torch::kLong);
  p.net_flat_topo_sort = torch::tensor({0, 1, 2}, torch::kLong);
  p.pin_fa = torch::tensor({-1, 0, 1}, torch::kLong);
  p.edge_start = torch::tensor({0, 1, 2, 2}, torch::kLong);
  p.flat_pin_to = torch::tensor({1, 2}, torch::kLong);
  p.edge_resistance = torch::tensor({0.0, 1.0, 1.0}, torch::kFloat64);
  p.edge_capacitance = torch::tensor({0.0, 0.2, 0.2}, torch::kFloat64);
  p.node_capacitance = torch::tensor({0.0, 0.0, 1.0}, torch::kFloat64);
  p.driver_arrival = torch::tensor({0.0}, torch::kFloat64);
  p.driver_slew = torch::tensor({0.1}, torch::kFloat64);
  p.sink_node_id = torch::tensor({2}, torch::kLong);
  p.sink_net_index = torch::tensor({0}, torch::kLong);
  p.sink_pin_id = torch::tensor({42}, torch::kLong);
  p.driver_pin_id = torch::tensor({10}, torch::kLong);
  p.candidate_node_id = torch::tensor({1}, torch::kLong);
  p.candidate_net_id = torch::tensor({7}, torch::kLong);
  p.net_candidate_start = torch::tensor({0, 1}, torch::kLong);
  p.flat_candidate_by_net = torch::tensor({0}, torch::kLong);
  return p;
}

void check_shared_probe_retains_selected_device(torch::ScalarType dtype) {
  auto p = topology();
  p.edge_resistance = torch::zeros({3}, dtype);
  p.edge_capacitance = torch::zeros({3}, dtype);
  p.node_capacitance = torch::tensor({0., 0., std::ldexp(1., dtype == torch::kFloat32 ? 24 : 53)}, dtype);
  BufferDriveLibrary library;
  library.device_lut = device_lut();
  library.device_lut.input_cap_by_size = torch::tensor({.3, .7}, dtype);
  library.device_lut.delay_lut = torch::full({2, 2, 2}, .4, dtype);
  library.device_lut.output_slew_lut = torch::full({2, 2, 2}, .5, dtype);
  BufferState state{torch::tensor({{0., 1.}}, torch::TensorOptions().dtype(dtype).requires_grad(true))};
  CandidateTimingProvider provider(p, state, library);
  const auto evaluate = [&](bool shared) {
    provider.set_shared_gradient_probe(shared);
    auto result = provider.forward(torch::zeros({1}, dtype), torch::full({1}, .9, dtype));
    auto loss = result.lin[0] + .7 * result.sink_arrival.sum() + .3 * result.sink_slew.sum();
    auto gradient = torch::autograd::grad({loss}, {state.activation})[0];
    return std::pair{result, gradient};
  };
  for (const double activation : {1., .25}) {
    {
      torch::NoGradGuard no_grad;
      state.activation.index_put_({0, 1}, activation);
    }
    const auto ordinary = evaluate(false);
    const auto shared = evaluate(true);
    TORCH_CHECK(torch::equal(shared.first.lin, ordinary.first.lin)
        && torch::equal(shared.first.arrival_out, ordinary.first.arrival_out)
        && torch::equal(shared.first.slew_out, ordinary.first.slew_out),
        "shared probe changed the selected device forward through cancellation");
    TORCH_CHECK(torch::equal(shared.second, ordinary.second),
        "active shared probe must expose the selected device tangent in every column");
  }
}

void check_active_net_view(torch::ScalarType dtype) {
  // Each selected tree has a second, unqueried sink below the candidate.
  // Its load must survive compaction. Select the last two nets out of order,
  // repeat a row, and retain a source derivative from the omitted first net.
  auto p = topology();
  p.net_ids = torch::tensor({7, 23, 31}, torch::kLong);
  p.net_topo_start = torch::tensor({0, 4, 8, 12}, torch::kLong);
  p.net_flat_topo_sort = torch::arange(12, torch::kLong);
  p.pin_fa = torch::tensor({-1, 0, 1, 1, -1, 4, 5, 5, -1, 8, 9, 9}, torch::kLong);
  p.edge_start = torch::tensor({0, 1, 3, 3, 3, 4, 6, 6, 6, 7, 9, 9, 9}, torch::kLong);
  p.flat_pin_to = torch::tensor({1, 2, 3, 5, 6, 7, 9, 10, 11}, torch::kLong);
  p.edge_resistance = torch::tensor({0., 1., .7, .8, 0., 1.2, .9, .6, 0., .4, .8, .5}, dtype);
  p.edge_capacitance = torch::tensor({0., .2, .1, .4, 0., .3, .2, .5, 0., .4, .6, .2}, dtype);
  p.node_capacitance = torch::tensor({0., 0., 1., 2., 0., 0., 1.3, .7, 0., 0., 1.4, 2.3}, dtype);
  p.driver_arrival = torch::zeros({3}, dtype);
  p.driver_slew = torch::full({3}, .1, dtype);
  p.driver_pin_id = torch::tensor({10, 11, 12}, torch::kLong);
  p.sink_node_id = torch::tensor({2, 3, 6, 7, 10, 11}, torch::kLong);
  p.sink_net_index = torch::tensor({0, 0, 1, 1, 2, 2}, torch::kLong);
  p.sink_pin_id = torch::tensor({42, 43, 44, 45, 46, 47}, torch::kLong);
  p.candidate_node_id = torch::tensor({1, 5, 9}, torch::kLong);
  p.candidate_net_id = p.net_ids;
  p.net_candidate_start = torch::tensor({0, 1, 2, 3}, torch::kLong);
  p.flat_candidate_by_net = torch::arange(3, torch::kLong);
  p.flat_topo_node_id = torch::tensor({10, -1, 42, 43, 11, -1, 44, 45, 12, -1, 46, 47}, torch::kLong);
  p.candidate_parent_node_id = p.driver_pin_id;
  p.candidate_child_node_id = torch::tensor({42, 44, 46}, torch::kLong);
  p.candidate_split_ratio = torch::full({3}, .5, torch::kDouble);
  BufferState state{torch::zeros({3, 2}, torch::TensorOptions().dtype(dtype).requires_grad(true))};
  BufferDriveLibrary library;
  library.device_lut = device_lut();
  auto pin_net = torch::full({48}, -1, torch::kLong);
  for (int64_t net = 0; net < 3; ++net) {
    pin_net.index_put_({10 + net}, p.net_ids[net]);
    pin_net.index_put_({42 + 2 * net}, p.net_ids[net]);
    pin_net.index_put_({43 + 2 * net}, p.net_ids[net]);
  }
  CandidateTimingProvider provider(p, state, library, torch::arange(48, torch::kLong), pin_net);
  SparseTimingLevel level;
  level.pins = torch::tensor({12, 46, 11, 44, 41, 41}, torch::kLong);
  level.net = torch::tensor({{0, 1}, {2, 3}, {0, 1}, {4, 5}}, torch::kLong);
  const auto values = torch::tensor({1.2, 1.3, 1.4, 1.5, .9, .8}, dtype);
  const auto upstream = torch::tensor({.2, 0., .4, 0., 0., 0.}, dtype);
  {
    // Warming the cache without autograd must not freeze the activation
    // gather used by the differentiable calls below.
    ::setenv("ECC_PLACEOPT_CANDIDATE_ACTIVE_NETS", "1", 1);
    ecc_placeopt::refresh_runtime_env();
    torch::NoGradGuard guard;
    TimingLanes lanes{values, values + .2, values + .3, values + .4};
    TimingLanes base{torch::zeros({4}, dtype), torch::zeros({4}, dtype),
                      torch::zeros({4}, dtype), torch::zeros({4}, dtype)};
    provider.update_level(level, lanes, {}, {}, base);
  }
  for (int iteration = 0; iteration < 2; ++iteration) {
    {
      torch::NoGradGuard guard;
      state.activation.zero_();
      state.activation.index_put_({2, iteration}, 1.);
      if (iteration) state.activation.index_put_({1, 1}, 1.);
    }
    for (const auto shared : {false, true}) {
      const auto evaluate = [&](bool active) {
        ::setenv("ECC_PLACEOPT_CANDIDATE_ACTIVE_NETS", active ? "1" : "0", 1);
        ecc_placeopt::refresh_runtime_env();
        provider.set_shared_gradient_probe(shared);
        auto source = values + state.activation.index({0, 0}) * upstream;
        TimingLanes lanes{source, source + .2, source + .3, source + .4};
        TimingLanes base{torch::full({4}, .1, dtype), torch::full({4}, .2, dtype),
                          torch::full({4}, .3, dtype), torch::full({4}, .4, dtype)};
        auto x = (torch::arange(48, dtype) * .1).requires_grad_(true);
        auto caps = torch::full({48}, 1.3 + .2 * iteration, dtype).requires_grad_(true);
        provider.bind_live_geometry({x, torch::zeros_like(x), {caps, .7 * caps}, .8, .2, 1., 1., -1});
        const auto output = provider.update_level(level, lanes, {}, {}, base);
        provider.clear_live_geometry();
        const auto loss = output[0].sum() + .7 * output[1].sum() + .4 * output[2].sum() + .2 * output[3].sum();
        const auto gradients = torch::autograd::grad({loss + 0. * x.sum() + 0. * caps.sum()}, {state.activation, x, caps});
        if (shared) {
          TORCH_CHECK(gradients[1].abs().sum().item<double>() == 0.
              && gradients[2].abs().sum().item<double>() == 0.,
              "candidate gradient probe retained the placement or cell-cap graph");
        }
        const auto grad = torch::cat({gradients[0].flatten(), gradients[1], gradients[2]});
        return std::pair<TimingLanes, torch::Tensor>{output, grad};
      };
      const auto full = evaluate(false);
      const auto active = evaluate(true);
      const double tolerance = dtype == torch::kFloat64 ? 1e-11 : 6e-6;
      for (int lane = 0; lane < 4; ++lane) {
        TORCH_CHECK(torch::allclose(full.first[lane], active.first[lane], tolerance, tolerance),
                    "compact candidate view changed a callback value");
      }
      TORCH_CHECK(torch::isfinite(active.second).all().item<bool>()
                      && torch::allclose(full.second, active.second, tolerance, tolerance),
                  "compact candidate view changed activation/source gradients");
      TORCH_CHECK(active.second.index({0}).abs().item<double>() > 1e-6,
                  "compact candidate view detached an omitted upstream source");
    }
  }
  // Ordinary sizing/restoration owns only accepted buffer nets. A gradient
  // probe must reopen the entire candidate domain and restore it afterward.
  provider.clear_shared_gradient_probe();
  {
    torch::NoGradGuard guard;
    state.activation.zero_();
    state.activation.index_put_({2, 0}, 1.);
  }
  provider.set_timing_active_only(true);
  TimingLanes lanes{values, values + .2, values + .3, values + .4};
  TimingLanes base{torch::full({4}, -.1, dtype), torch::full({4}, -.2, dtype),
                    torch::full({4}, .3, dtype), torch::full({4}, .4, dtype)};
  const auto active = provider.update_level(level, lanes, {}, {}, base);
  for (int lane = 0; lane < 4; ++lane) {
    TORCH_CHECK(active[lane].index({1}).item<double>() == base[lane].index({1}).item<double>(),
        "unbuffered sparse row escaped ordinary timing ownership");
  }
  auto cap_base = torch::full({48}, .9, dtype);
  const auto caps = provider.overlay_driver_caps({cap_base, cap_base});
  TORCH_CHECK(caps[0].index({10}).item<double>() == cap_base.index({10}).item<double>()
      && caps[0].index({11}).item<double>() == cap_base.index({11}).item<double>()
      && caps[0].index({12}).item<double>() != cap_base.index({12}).item<double>(),
      "accepted-net driver cap overlay changed an unbuffered net");
  provider.set_shared_gradient_probe();
  const auto probe = provider.update_level(level, lanes, {}, {}, base);
  TORCH_CHECK(probe[0].index({1}).item<double>() != base[0].index({1}).item<double>(),
      "candidate gradient probe omitted unbuffered candidate nets");
  provider.clear_shared_gradient_probe();
  {
    torch::NoGradGuard guard;
    state.activation.zero_();
  }
  provider.begin_forward();
  const auto empty = provider.update_level(level, lanes, {}, {}, base);
  const auto empty_caps = provider.overlay_driver_caps({cap_base, cap_base});
  TORCH_CHECK(torch::equal(empty[0], base[0]) && torch::equal(empty_caps[0], cap_base),
      "zero accepted buffers did not restore ordinary net timing");
  ::unsetenv("ECC_PLACEOPT_CANDIDATE_ACTIVE_NETS");
  ecc_placeopt::refresh_runtime_env();
}

void check_launch_state_arrivals(torch::ScalarType dtype) {
  auto p = topology();
  // A published physical snapshot can be stale relative to this sparse
  // callback. The level owns each launch AAT and the live driver slew.
  p.driver_arrival = torch::full({1}, 7., dtype);
  p.driver_slew = torch::full({1}, 9., dtype);
  BufferState state{torch::full({1, 2}, .25, torch::TensorOptions().dtype(dtype).requires_grad(true))};
  BufferDriveLibrary library;
  library.device_lut = device_lut();
  auto pin_net = torch::full({43}, 7, torch::kLong);
  CandidateTimingProvider provider(p, state, library, torch::tensor({10, 10, 42}, torch::kLong), pin_net);
  SparseTimingLevel level;
  level.pins = torch::tensor({10, 10, 42}, torch::kLong);
  level.net = torch::tensor({{0, 2}, {0, 2}, {0, 2}, {1, 2}}, torch::kLong);
  auto rise_arrival = torch::tensor({.2, 1.2, 0.}, dtype).requires_grad_(true);
  auto fall_arrival = torch::tensor({.3, 1.3, 0.}, dtype).requires_grad_(true);
  TimingLanes lanes{rise_arrival, fall_arrival, torch::tensor({.7, .9, .1}, dtype),
                    torch::tensor({.8, 1., .1}, dtype)};
  auto zeros = torch::zeros({4}, dtype);
  const auto result = provider.update_level(level, lanes, {}, {}, {zeros, zeros, zeros, zeros});
  const auto rise = provider.forward(torch::zeros({1}, dtype), torch::full({1}, .9, dtype));
  const auto fall = provider.forward(torch::zeros({1}, dtype), torch::full({1}, 1., dtype));
  const auto sources = level.net.select(1, 0);
  const auto tolerance = dtype == torch::kFloat64 ? 1e-12 : 2e-6;
  TORCH_CHECK(torch::allclose(result[0], rise.sink_arrival + rise_arrival.index_select(0, sources), tolerance, tolerance)
      && torch::allclose(result[1], fall.sink_arrival + fall_arrival.index_select(0, sources), tolerance, tolerance),
      "candidate provider merged distinct launch AATs or used a stale driver snapshot");
  TORCH_CHECK(torch::allclose(result[2], rise.sink_slew.expand({4}), tolerance, tolerance)
      && torch::allclose(result[3], fall.sink_slew.expand({4}), tolerance, tolerance),
      "candidate provider did not share the physical driver's live slew");
  auto gradients = torch::autograd::grad({result[0].sum() + .7 * result[1].sum()}, {rise_arrival, fall_arrival});
  TORCH_CHECK(torch::allclose(gradients[0], torch::tensor({3., 1., 0.}, dtype), tolerance, tolerance)
      && torch::allclose(gradients[1], torch::tensor({2.1, .7, 0.}, dtype), tolerance, tolerance),
      "candidate source VJP crossed launch states");
}

void check_driver_slew_includes_unpacked_rows(torch::ScalarType dtype) {
  auto p = topology();
  BufferState state{torch::full({1, 2}, .25, torch::TensorOptions().dtype(dtype).requires_grad(true))};
  BufferDriveLibrary library;
  library.device_lut = device_lut();
  auto pin_net = torch::full({44}, 7, torch::kLong);
  CandidateTimingProvider provider(p, state, library, torch::tensor({10, 10, 42, 43}, torch::kLong), pin_net);
  SparseTimingLevel level;
  level.pins = torch::tensor({10, 10, 42, 43}, torch::kLong);
  // Pin 43 is not in the packed tree. Its launch state still contributes
  // to physical pin 10's electrical slew, as in Python SparseNetProvider.
  level.net = torch::tensor({{0, 2}, {1, 3}}, torch::kLong);
  auto rise_slew = torch::tensor({.7, .9, .1, .1}, dtype).requires_grad_(true);
  TimingLanes lanes{torch::zeros({4}, dtype), torch::zeros({4}, dtype),
                    rise_slew, torch::tensor({.8, 1., .1, .1}, dtype)};
  auto base = torch::full({2}, 123., dtype);
  const auto result = provider.update_level(level, lanes, {}, {}, {base, base, base, base});
  auto expected_slew = torch::full({1}, .9, dtype).requires_grad_(true);
  const auto expected = provider.forward(torch::zeros({1}, dtype), expected_slew);
  const auto tolerance = dtype == torch::kFloat64 ? 1e-12 : 2e-6;
  TORCH_CHECK(torch::allclose(result[0][0], expected.sink_arrival[0], tolerance, tolerance)
      && torch::allclose(result[2][0], expected.sink_slew[0], tolerance, tolerance),
      "unpacked sink row was omitted from physical driver slew reduction");
  TORCH_CHECK(result[0][1].item<double>() == 123. && result[2][1].item<double>() == 123.,
      "candidate provider overwrote an unpacked sink row");
  const auto actual_gradient = torch::autograd::grad({result[0][0] + result[2][0]}, {rise_slew})[0];
  const auto expected_gradient = torch::autograd::grad(
      {expected.sink_arrival.sum() + expected.sink_slew.sum()}, {expected_slew})[0];
  TORCH_CHECK(torch::allclose(actual_gradient[1], expected_gradient[0], tolerance, tolerance)
      && actual_gradient[0].item<double>() == 0.,
      "physical slew VJP did not reach the unpacked launch state");
}

void check_zero_activation_timing_domain(torch::ScalarType dtype) {
  BufferState state{torch::zeros({1, 2}, torch::TensorOptions().dtype(dtype).requires_grad(true))};
  BufferDriveLibrary library;
  library.device_lut = device_lut();
  auto pin_net = torch::full({43}, 7, torch::kLong);
  CandidateTimingProvider provider(topology(), state, library, torch::tensor({10, 42}, torch::kLong), pin_net);
  SparseTimingLevel level;
  level.pins = torch::tensor({10, 42}, torch::kLong);
  level.net = torch::tensor({{0, 1}}, torch::kLong);
  const auto source_slew = torch::tensor({.1, 0.}, dtype).requires_grad_(true);
  TimingLanes lanes{torch::zeros({2}, dtype), torch::zeros({2}, dtype), source_slew, source_slew};
  // A single unsplit pi section has R=2, C=.4 and a unit sink cap:
  // Elmore delay=2.4 and impulse=2.4^2. Candidate timing instead applies
  // ln(10)*R*load slew increments on its two retained wire sections.
  const auto ordinary_slew = std::sqrt(.01 + 2.4 * 2.4);
  TimingLanes base{torch::full({1}, 2.4, dtype), torch::full({1}, 2.4, dtype),
                   torch::full({1}, ordinary_slew, dtype), torch::full({1}, ordinary_slew, dtype)};
  provider.set_timing_active_only(false);
  const auto full = provider.update_level(level, lanes, {}, {}, base);
  const auto expected_slew = std::sqrt(.01 + std::pow(std::log(10.), 2) * (1.3 * 1.3 + 1.1 * 1.1));
  const auto tolerance = dtype == torch::kFloat64 ? 1e-12 : 2e-6;
  TORCH_CHECK(std::abs(full[0].item<double>() - 2.4) < tolerance
      && std::abs(full[2].item<double>() - expected_slew) < tolerance,
      "zero-activation candidate timing lost its retained wire-section model");
  TORCH_CHECK(std::abs(full[2].item<double>() - ordinary_slew) > 1.,
      "fixture does not distinguish candidate timing from ordinary RC");
  const auto gradient = torch::autograd::grad({full[2].sum()}, {source_slew})[0];
  TORCH_CHECK(std::abs(gradient[0].item<double>() - .1 / expected_slew) < tolerance
      && gradient[1].item<double>() == 0., "initial candidate timing lost the driver-slew VJP");
  provider.set_timing_active_only(true);
  const auto retained = provider.update_level(level, lanes, {}, {}, base);
  for (int lane = 0; lane < 4; ++lane) {
    TORCH_CHECK(torch::equal(retained[lane], base[lane]),
        "empty retained candidate state did not return ordinary RC");
  }
}

void check_coordinate_probe_retains_upstream_buffer(torch::ScalarType dtype) {
  auto p = topology();
  p.net_topo_start = torch::tensor({0, 4}, torch::kLong);
  p.net_edge_start = torch::tensor({0, 3}, torch::kLong);
  p.net_flat_topo_sort = torch::arange(4, torch::kLong);
  p.pin_fa = torch::tensor({-1, 0, 1, 2}, torch::kLong);
  p.edge_start = torch::tensor({0, 1, 2, 3, 3}, torch::kLong);
  p.flat_pin_to = torch::tensor({1, 2, 3}, torch::kLong);
  p.edge_resistance = p.edge_capacitance = torch::zeros({4}, dtype);
  p.node_capacitance = torch::tensor({0., 0., 0., 1.}, dtype);
  p.sink_node_id = torch::tensor({3}, torch::kLong);
  p.candidate_node_id = torch::tensor({1, 2}, torch::kLong);
  p.candidate_net_id = torch::tensor({7, 7}, torch::kLong);
  p.net_candidate_start = torch::tensor({0, 2}, torch::kLong);
  p.flat_candidate_by_net = torch::tensor({0, 1}, torch::kLong);
  BufferDriveLibrary library;
  library.drives = {{0, "BUF0", 0, 0, 1., 1., 10., .5},
                    {1, "BUF1", 1, 0, 2., 2., 20., 1.5}};
  library.device_lut.input_cap_by_size = torch::tensor({1., 2.}, dtype);
  library.device_lut.input_slew_axis = library.device_lut.output_load_axis = torch::tensor({0., 2.}, dtype);
  // Delay = 2*slew + load + 4*type. Output slew = .5*slew + .5 + .5*type.
  library.device_lut.delay_lut = torch::tensor({{{0., 2.}, {4., 6.}}, {{4., 6.}, {8., 10.}}}, dtype);
  library.device_lut.output_slew_lut = torch::tensor({{{.5, .5}, {1.5, 1.5}}, {{1., 1.}, {2., 2.}}}, dtype);
  BufferState state{torch::tensor({{0., 1.}, {1., 0.}}, dtype).requires_grad_(true)};
  CandidateTimingProvider provider(p, state, library);
  const auto arrival = torch::zeros({1}, dtype), slew = torch::full({1}, .3, dtype);
  const auto both = provider.forward(arrival, slew);
  const auto tolerance = dtype == torch::kFloat64 ? 1e-12 : 3e-6;
  // The downstream LUT sees the upstream master's nominal 1.5 slew in the
  // coordinate probe: delays are 5.6 and 4, output slew is 1.25.
  TORCH_CHECK(std::abs(both.sink_arrival.item<double>() - 9.6) < tolerance
      && std::abs(both.sink_slew.item<double>() - 1.25) < tolerance,
      "candidate LUT coordinate probe discarded an accepted upstream buffer");
  {
    torch::NoGradGuard guard;
    state.activation.index_put_({1, 0}, 0.);
  }
  provider.set_shared_gradient_probe();
  const auto result = provider.forward(arrival, slew);
  const auto gradient = torch::autograd::grad({result.sink_arrival.sum()}, {state.activation})[0];
  // Type 0 adds delay 4. Type 1 adds delay 8 plus the upstream LUT's unit
  // load derivative through its extra nominal input cap (2-1).
  TORCH_CHECK(std::abs(gradient[1][0].item<double>() - 4.) < tolerance
      && std::abs(gradient[1][1].item<double>() - 9.) < tolerance,
      "candidate coordinate-probe VJP omitted accepted-buffer/load feedback");
}

void check_live_electrical_inputs(torch::ScalarType dtype) {
  auto p = topology();
  p.flat_topo_node_id = torch::tensor({10, -1, 42}, torch::kLong);
  p.candidate_parent_node_id = torch::tensor({10}, torch::kLong);
  p.candidate_child_node_id = torch::tensor({42}, torch::kLong);
  p.candidate_split_ratio = torch::tensor({.5}, torch::kDouble);
  p.topology_generation = 5;
  BufferState state{torch::zeros({1, 2}, torch::TensorOptions().dtype(dtype).requires_grad(true))};
  BufferDriveLibrary library;
  library.device_lut = device_lut();
  CandidateTimingProvider provider(p, state, library);
  auto x = torch::zeros({43}, dtype);
  x.index_put_({42}, 4.);
  x.requires_grad_(true);
  auto y = torch::zeros_like(x);
  auto caps = torch::zeros({43}, dtype);
  caps.index_put_({42}, 2.);
  caps.requires_grad_(true);
  const auto zero = torch::zeros({1}, dtype), slew = torch::full({1}, .1, dtype);
  const auto before = provider.forward(zero, slew);
  const auto tolerance = dtype == torch::kFloat64 ? 1e-11 : 2e-5;
  for (int pass = 0; pass < 2; ++pass) {
    provider.bind_live_geometry({x, y, {caps, caps}, 1., .2, 1., 1., 5});
    const auto current = provider.forward(zero, slew);
    const auto fall = provider.forward(zero, slew, CandidateTimingProvider::TimingSense::Fall);
    // Two equal edges: root cap=2 + .8, delay=2*(2+.6)+2*(2+.2).
    TORCH_CHECK(torch::allclose(current.lin.index({0}), torch::full({}, 2.8, dtype), tolerance, tolerance)
        && torch::allclose(current.sink_arrival, torch::full({1}, 9.6, dtype), tolerance, tolerance),
        "candidate provider ignored live edge RC or current sink capacitance");
    TORCH_CHECK(torch::allclose(current.sink_arrival, fall.sink_arrival, tolerance, tolerance),
        "candidate provider changed equal rise/fall loads");
    const auto gradients = torch::autograd::grad({current.sink_arrival.sum()}, {x, caps});
    TORCH_CHECK(torch::allclose(gradients[1].index({42}), torch::full({}, 4., dtype), tolerance, tolerance)
        && torch::allclose(gradients[0].index({42}), torch::full({}, 2.8, dtype), tolerance, tolerance),
        "candidate live geometry lost pin-cap or endpoint VJP");
    provider.clear_live_geometry();
    TORCH_CHECK(torch::allclose(provider.forward(zero, slew).sink_arrival, before.sink_arrival, tolerance, tolerance),
        "candidate live geometry escaped its forward lease");
  }
  provider.bind_live_geometry({x, y, {caps, 2. * caps}, 1., .2, 1., 1., 5});
  const auto fall = provider.forward(zero, slew, CandidateTimingProvider::TimingSense::Fall);
  TORCH_CHECK(torch::allclose(fall.sink_arrival, torch::full({1}, 17.6, dtype), tolerance, tolerance),
      "candidate fall lane reused rise pin capacitance");
  const auto overlay = provider.overlay_driver_caps({torch::zeros({43}, dtype), torch::zeros({43}, dtype)});
  TORCH_CHECK(torch::allclose(overlay[0].index({10}), torch::full({}, 2.8, dtype), tolerance, tolerance)
      && torch::allclose(overlay[1].index({10}), torch::full({}, 4.8, dtype), tolerance, tolerance),
      "candidate driver-cap overlay did not use the live phase load");
  provider.clear_live_geometry();
  bool stale_rejected = false;
  try {
    provider.bind_live_geometry({x, y, {caps, caps}, 1., .2, 1., 1., 6});
  } catch (const c10::Error&) {
    stale_rejected = true;
  }
  TORCH_CHECK(stale_rejected, "candidate provider accepted a stale topology generation");
  p.flat_topo_node_id = torch::tensor({10, 500, 42}, torch::kLong);
  CandidateTimingProvider stale_node(p, state, library);
  bool node_rejected = false;
  try {
    stale_node.bind_live_geometry({x, y, {caps, caps}, 1., .2, 1., 1., 5});
  } catch (const c10::Error&) {
    node_rejected = true;
  }
  TORCH_CHECK(node_rejected, "candidate provider accepted an out-of-domain positive node id");
}

void check_static_rc_edge_mask_preserves_unmapped_nodes(torch::ScalarType dtype) {
  auto p = topology();
  p.net_ids = torch::tensor({7, 11}, torch::kLong);
  p.net_topo_start = torch::tensor({0, 3, 7}, torch::kLong);
  p.net_edge_start = torch::tensor({0, 2, 5}, torch::kLong);
  p.net_sink_start = torch::tensor({0, 1, 2}, torch::kLong);
  p.net_flat_topo_sort = torch::arange(7, torch::kLong);
  p.pin_fa = torch::tensor({-1, 0, 1, -1, 3, 4, 5}, torch::kLong);
  p.edge_start = torch::tensor({0, 1, 2, 2, 3, 4, 5, 5}, torch::kLong);
  p.flat_pin_to = torch::tensor({1, 2, 4, 5, 6}, torch::kLong);
  p.edge_resistance = torch::tensor({0., 1., 1., 0., 1.5, 2.0, 0.5}, dtype);
  p.edge_capacitance = torch::tensor({0., .2, .2, 0., .3, .4, .1}, dtype);
  p.node_capacitance = torch::tensor({0., 0., 1., 0., 0., 0., 2.}, dtype);
  p.flat_topo_node_id = torch::tensor({10, -1, 42, 11, -1, -1, 43}, torch::kLong);
  p.static_rc_edge_mask = torch::tensor({false, false, false, false, true, true, true}, torch::kBool);
  p.driver_arrival = torch::tensor({0., 0.}, dtype);
  p.driver_slew = torch::tensor({.1, .1}, dtype);
  p.sink_node_id = torch::tensor({2, 6}, torch::kLong);
  p.sink_net_index = torch::tensor({0, 1}, torch::kLong);
  p.sink_pin_id = torch::tensor({42, 43}, torch::kLong);
  p.driver_pin_id = torch::tensor({10, 11}, torch::kLong);
  p.candidate_node_id = torch::tensor({1, 5}, torch::kLong);
  p.candidate_net_id = torch::tensor({7, 11}, torch::kLong);
  p.net_candidate_start = torch::tensor({0, 1, 2}, torch::kLong);
  p.flat_candidate_by_net = torch::tensor({0, 1}, torch::kLong);
  p.candidate_parent_node_id = torch::tensor({10, -1}, torch::kLong);
  p.candidate_child_node_id = torch::tensor({42, 43}, torch::kLong);
  p.candidate_split_ratio = torch::tensor({.5, .5}, torch::kDouble);
  p.topology_generation = 5;

  BufferState state{torch::zeros({2, 2}, torch::TensorOptions().dtype(dtype).requires_grad(true))};
  BufferDriveLibrary library;
  library.device_lut = device_lut();
  auto pin_net = torch::full({44}, -1, torch::kLong);
  pin_net.index_put_({10}, 7);
  pin_net.index_put_({42}, 7);
  pin_net.index_put_({11}, 11);
  pin_net.index_put_({43}, 11);
  CandidateTimingProvider provider(p, state, library, torch::arange(44, torch::kLong), pin_net);

  auto x = torch::zeros({44}, dtype);
  x.index_put_({42}, 4.);
  x.index_put_({43}, 100.);
  auto y = torch::zeros_like(x);
  auto caps = torch::zeros({44}, dtype);
  caps.index_put_({42}, 2.);
  caps.index_put_({43}, 2.);

  const auto zero = torch::zeros({2}, dtype), slew = torch::full({2}, .1, dtype);
  const auto tolerance = dtype == torch::kFloat64 ? 1e-11 : 2e-5;

  provider.bind_live_geometry({x, y, {caps, caps}, 1., .2, 1., 1., 5});
  const auto result = provider.forward(zero, slew);
  // Subnet 11 (root node 3, sink node 6, sink index 1) has static RC overlay:
  // eff[6]=2.05, lin[6]=2.05; eff[5]=0.25, lin[5]=2.30; eff[4]=0.35, lin[4]=2.65; eff[3]=0.15, lin[3]=2.80.
  // Elmore delay = 1.5*2.65 + 2.0*2.30 + 0.5*2.05 = 3.975 + 4.6 + 1.025 = 9.6.
  TORCH_CHECK(torch::allclose(result.lin.index({3}), torch::full({}, 2.8, dtype), tolerance, tolerance)
      && torch::allclose(result.sink_arrival.index({1}), torch::full({}, 9.6, dtype), tolerance, tolerance),
      "static_rc_edge_mask did not preserve unmapped Steiner/locked edges under live geometry binding");

  // Also verify active-net compaction preserves static_rc_edge_mask for net 11.
  ::setenv("ECC_PLACEOPT_CANDIDATE_ACTIVE_NETS", "1", 1);
  SparseTimingLevel level;
  level.pins = torch::tensor({11, 43}, torch::kLong);
  level.net = torch::tensor({{0, 1}}, torch::kLong);
  TimingLanes lanes{torch::zeros({2}, dtype), torch::zeros({2}, dtype),
                    torch::full({2}, .1, dtype), torch::full({2}, .1, dtype)};
  TimingLanes base{torch::zeros({1}, dtype), torch::zeros({1}, dtype),
                   torch::zeros({1}, dtype), torch::zeros({1}, dtype)};
  auto updated = provider.update_level(level, lanes,
                                       {torch::zeros({2}, dtype), torch::zeros({2}, dtype)},
                                       {torch::zeros({2}, dtype), torch::zeros({2}, dtype)}, base);
  ::unsetenv("ECC_PLACEOPT_CANDIDATE_ACTIVE_NETS");
  ecc_placeopt::refresh_runtime_env();
  TORCH_CHECK(torch::allclose(updated[0].index({0}), torch::full({}, 9.6, dtype), tolerance, tolerance),
      "compact active-net view lost static_rc_edge_mask overlay");
  provider.clear_live_geometry();
}

}  // namespace

int main(int argc, char** argv) {
  try {
    TORCH_CHECK(argc == 1 || (argc == 2 && std::string(argv[1]) == "--tensor-reference"),
                "usage: test_candidate_timing_provider [--tensor-reference]");
    if (argc == 2) setenv("ECC_PLACEOPT_CANDIDATE_NATIVE_TRANSFER", "0", 1);
    else unsetenv("ECC_PLACEOPT_CANDIDATE_NATIVE_TRANSFER");
    ecc_placeopt::refresh_runtime_env();
    check_active_net_view(torch::kFloat64);
    check_active_net_view(torch::kFloat32);
    check_shared_probe_retains_selected_device(torch::kFloat64);
    check_shared_probe_retains_selected_device(torch::kFloat32);
    check_launch_state_arrivals(torch::kFloat64);
    check_launch_state_arrivals(torch::kFloat32);
    check_driver_slew_includes_unpacked_rows(torch::kFloat64);
    check_driver_slew_includes_unpacked_rows(torch::kFloat32);
    check_zero_activation_timing_domain(torch::kFloat64);
    check_zero_activation_timing_domain(torch::kFloat32);
    check_coordinate_probe_retains_upstream_buffer(torch::kFloat64);
    check_coordinate_probe_retains_upstream_buffer(torch::kFloat32);
    check_live_electrical_inputs(torch::kFloat64);
    check_live_electrical_inputs(torch::kFloat32);
    check_static_rc_edge_mask_preserves_unmapped_nodes(torch::kFloat64);
    check_static_rc_edge_mask_preserves_unmapped_nodes(torch::kFloat32);
    BufferState state;
    state.activation = torch::zeros({1, 2}, torch::TensorOptions().dtype(torch::kFloat64).requires_grad(true));
    BufferDriveLibrary library;
    library.device_lut = device_lut();
    auto state_pin = torch::tensor({10, 42}, torch::kLong);
    auto pin_net = torch::zeros({43}, torch::kLong);
    pin_net.index_put_({10}, 7);
    pin_net.index_put_({42}, 7);
    CandidateTimingProvider provider(topology(), state, library, state_pin, pin_net);

    auto drivers = torch::tensor({0.0}, torch::kFloat64);
    auto slews = torch::tensor({0.1}, torch::kFloat64);
    auto zero = provider.forward(drivers, slews);
    const auto expected_arrival = 1.3 + 1.1;
    TORCH_CHECK(std::abs(zero.sink_arrival.item<double>() - expected_arrival) < 1e-12,
                "zero activation changed the static RC arrival: ", zero.sink_arrival.item<double>());
    TORCH_CHECK(torch::isfinite(zero.sink_slew).all().item<bool>(), "zero activation produced non-finite slew");

    auto objective = zero.sink_arrival.sum() + zero.sink_slew.sum();
    auto gradient = torch::autograd::grad({objective}, {state.activation})[0];
    TORCH_CHECK(gradient.sizes() == state.activation.sizes() && torch::isfinite(gradient).all().item<bool>(),
                "candidate activation gradient is invalid");
    TORCH_CHECK(gradient.abs().sum().item<double>() > 0., "candidate activation gradient is zero");

    provider.set_gradient_drive_type(0);
    auto typed_zero_0 = provider.forward(drivers, slews);
    auto typed_objective_0 = typed_zero_0.sink_arrival.sum() + typed_zero_0.sink_slew.sum();
    auto typed_gradient_0 = torch::autograd::grad({typed_objective_0}, {state.activation})[0];
    provider.set_gradient_drive_type(1);
    auto typed_zero_1 = provider.forward(drivers, slews);
    auto typed_objective_1 = typed_zero_1.sink_arrival.sum() + typed_zero_1.sink_slew.sum();
    auto typed_gradient_1 = torch::autograd::grad({typed_objective_1}, {state.activation})[0];
    provider.clear_gradient_drive_type();
    TORCH_CHECK(std::abs(typed_gradient_0.index({0, 0}).item<double>()
                         - typed_gradient_1.index({0, 1}).item<double>()) > 1e-12,
                "typed probe did not preserve drive-specific gradients");

    provider.set_shared_gradient_probe();
    auto shared_zero = provider.forward(drivers, slews);
    auto shared_objective = shared_zero.sink_arrival.sum() + shared_zero.sink_slew.sum();
    auto shared_gradient = torch::autograd::grad({shared_objective}, {state.activation})[0];
    provider.clear_shared_gradient_probe();
    TORCH_CHECK(std::abs(shared_gradient.index({0, 0}).item<double>()
                         - shared_gradient.index({0, 1}).item<double>()) > 1e-12,
                "shared typed probe did not expose drive-specific tangents");

    auto base_rise = torch::zeros({43}, torch::kFloat64);
    auto base_fall = torch::zeros({43}, torch::kFloat64);
    base_rise.index_put_({10}, 10.0); base_rise.index_put_({42}, 30.0);
    base_fall.index_put_({10}, 11.0); base_fall.index_put_({42}, 31.0);
    auto overlaid = provider.overlay_driver_caps({base_rise, base_fall});
    TORCH_CHECK(overlaid[0].index({10}).item<double>() != base_rise.index({10}).item<double>(),
                "driver-cap overlay did not replace the candidate net driver cap");
    TORCH_CHECK(overlaid[0].index({42}).item<double>() == base_rise.index({42}).item<double>()
                    && overlaid[1].index({42}).item<double>() == base_fall.index({42}).item<double>(),
                "driver-cap overlay changed a non-driver pin");

    SparseTimingLevel level;
    level.pins = state_pin;
    level.net = torch::tensor({{0, 1}}, torch::kLong);
    TimingLanes lanes{torch::tensor({0.0, 0.0}, torch::kFloat64), torch::tensor({0.0, 0.0}, torch::kFloat64),
                      torch::tensor({0.1, 0.1}, torch::kFloat64), torch::tensor({0.1, 0.1}, torch::kFloat64)};
    TimingLanes base{torch::zeros({1}, torch::kFloat64), torch::zeros({1}, torch::kFloat64),
                     torch::zeros({1}, torch::kFloat64), torch::zeros({1}, torch::kFloat64)};
    auto updated = provider.update_level(level, lanes,
                                         {torch::zeros({2}, torch::kFloat64), torch::zeros({2}, torch::kFloat64)},
                                         {torch::zeros({2}, torch::kFloat64), torch::zeros({2}, torch::kFloat64)}, base);
    TORCH_CHECK(std::abs(updated[0].item<double>() - zero.sink_arrival.item<double>()) < 1e-12,
                "sparse callback did not scatter the candidate sink arrival");
    std::cout << "candidate timing provider: ok\n";
  } catch (const std::exception& error) {
    std::cerr << "candidate timing provider: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
