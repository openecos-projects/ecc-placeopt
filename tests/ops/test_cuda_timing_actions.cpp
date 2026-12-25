#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/ops/timing_propagation/timing_native.h>
#include <ecc_placeopt/ops/buffer_insertion/candidate_timing_provider.h>
#include <ecc_placeopt/ops/buffer_insertion/candidate_scheduler.h>
#include <ecc_placeopt/ops/pin2pin_attraction/pin2pin_attraction.h>
#include <ecc_placeopt/ops/net_subgraph_timing/candidate_transfer.h>
#include <ecc_placeopt/ops/cell_modeling/cell_modeling.h>
#include <ecc_placeopt/ops/size_interpolated_pin/size_interpolated_pin.h>
#include <ecc_placeopt/ops/buffer_insertion/segment_count_timing_provider.h>
#include <ecc_placeopt/ops/buffer_insertion/segment_count_scheduler.h>
#include <torch/cuda.h>
#include <iostream>

using namespace ecc_placeopt::ops;
namespace {
void close(const torch::Tensor& expected, const torch::Tensor& actual, double tol) {
  TORCH_CHECK(actual.is_cuda(), "expected an actual CUDA result");
  TORCH_CHECK(torch::isfinite(actual).all().item<bool>());
  TORCH_CHECK(torch::allclose(expected.cpu(), actual.cpu(), tol, tol), "CPU/CUDA mismatch");
}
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


std::vector<torch::Tensor> primitives(torch::ScalarType dtype, torch::Device device) {
  auto f = torch::TensorOptions().dtype(dtype).device(device);
  auto i = f.dtype(torch::kLong);
  std::vector<torch::Tensor> results;
  for (bool smooth : {false, true}) {
    auto dest = torch::tensor({1., 2., 7.}, f).requires_grad_(true);
    auto src = torch::tensor({3., 3., 1.}, f).requires_grad_(true);
    auto index = torch::tensor({0, 0, 1}, i);
    auto value = smooth ? smooth_scatter_max_native(dest, index, src, 2., true)
                        : scatter_slew_max(dest, index, src, true);
    results.push_back(value);
    auto grads = torch::autograd::grad({value.sum()}, {dest, src});
    results.insert(results.end(), grads.begin(), grads.end());
    if (!smooth) {
      TORCH_CHECK(torch::equal(value.cpu(), torch::tensor({3., 2., 7.}, f.device(torch::kCPU))));
      TORCH_CHECK(torch::equal(grads[1].cpu(), torch::tensor({.5, .5, 0.}, f.device(torch::kCPU))), "tie VJP");
    }
  }
  auto arcs = torch::tensor({{0, 2}, {1, 3}, {1, 2}}, i);
  std::array<torch::Tensor, 8> pins;
  for (int n = 0; n < 8; ++n) pins[n] = (torch::arange(4, f) / 5. + .1 + n).requires_grad_(true);
  auto output = net_aat_native(arcs, pins, 1e-8);
  for (auto& value : output) results.push_back(value);
  auto grads = torch::autograd::grad({torch::stack(output).sum()}, std::vector<torch::Tensor>(pins.begin(), pins.end()));
  results.insert(results.end(), grads.begin(), grads.end());
  for (bool coeff : {false, true}) {
    auto t = torch::tensor({-.25, .25, 1.25}, f).requires_grad_(true);
    auto c = torch::tensor({-.5, .5, 1.5}, f).requires_grad_(true);
    auto axes = torch::tensor({{0., 1.}}, f).repeat({3, 1});
    auto values = torch::tensor({{1., 4., 3., 10.}}, f).repeat({3, 1});
    auto dims = torch::full({3}, 2, i);
    auto result = coeff ? lut_entry_2d_coeff(t, c, axes, axes, build_2d_coefficients(axes, axes, values, dims, dims), dims, dims)
                        : lut_entry_2d(t, c, axes, axes, values, dims, dims);
    TORCH_CHECK(torch::allclose(result, 1 + 2*t + 3*c + 4*t*c, 1e-5, 1e-5));
    results.push_back(result);
    auto grad = torch::autograd::grad({result.sum()}, {t, c});
    results.insert(results.end(), grad.begin(), grad.end());
  }
  return results;
}

SegmentCountTopology segment_topology() {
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

std::vector<torch::Tensor> segment_counts(torch::ScalarType dtype, torch::Device device) {
  auto f = torch::TensorOptions().dtype(dtype).device(device);
  SegmentCountState state;
  state.z = torch::full({1}, .25, f).requires_grad_(true);
  state.buffer_input_cap = torch::full({1}, .3, f);
  state.buffer_delay = torch::full({1}, .4, f);
  state.buffer_output_slew = torch::full({1}, .5, f);
  state.max_repeater_count = 2;
  SegmentCountTimingProvider provider(segment_topology(), state);
  auto arrival = torch::full({1}, .2, f).requires_grad_(true);
  auto slew = torch::full({1}, .1, f).requires_grad_(true);
  auto value = provider.forward(arrival, slew);
  auto loss = value.sink_arrival.sum() + .3*value.sink_slew.sum() + .2*value.lin.sum();
  auto grad = torch::autograd::grad({loss}, {state.z, arrival, slew});
  TORCH_CHECK(grad[0].abs().sum().item<double>() > 0., "count VJP vanished");
  std::vector<torch::Tensor> result{value.sink_arrival, value.sink_slew, value.lin};
  result.insert(result.end(), grad.begin(), grad.end());
  auto net = torch::tensor({0, 0, 1}, f.dtype(torch::kLong));
  auto nets = torch::tensor({10, 20}, net.options());
  auto ids = torch::tensor({4, 1, 3}, net.options());
  auto counts = torch::zeros({3}, f);
  auto gradients = torch::tensor({-2., -2., -1.}, f);
  auto transition = schedule_segment_count_gradient_actions(net, nets, ids, counts, gradients, 2, 1.);
  TORCH_CHECK(transition.accepted_count() == 2);
  TORCH_CHECK(transition.next_counts[1].item<double>() == 1.);
  result.push_back(transition.next_counts);
  return result;
}

std::vector<torch::Tensor> attraction(torch::ScalarType dtype, torch::Device device) {
  auto f = torch::TensorOptions().dtype(dtype).device(device);
  auto state = std::make_shared<PinPairWeights>();
  state->pair_keys = torch::tensor({{0, 1}, {1, 2}}, torch::kLong);
  state->pair_weights = torch::tensor({2., .5}, torch::kDouble);
  auto pins = torch::tensor({1., 3., 7., 2., 6., 1.}, f).requires_grad_(true);
  auto mask = torch::tensor({false, true, false}, f.dtype(torch::kBool));
  Pin2PinAttraction op(mask, state);
  auto value = op.forward(pins);
  auto gradient = torch::autograd::grad({value}, {pins})[0];
  TORCH_CHECK(value.item<double>() == 60.5);
  TORCH_CHECK(torch::equal(gradient, torch::tensor({-8., 0., 4., -16., 0., -5.}, f)));
  return {value, gradient};
}

std::vector<torch::Tensor> modeling(torch::ScalarType dtype, torch::Device device) {
  auto f = torch::TensorOptions().dtype(dtype).device(device);
  auto host = f.device(torch::kCPU);
  auto cells = torch::tensor({{0., 0., 1., 0.}, {1., 0., 2., 0.}, {2., 0., 1., 1.}, {3., 0., 2., 1.}});
  auto arcs = torch::tensor({{0, 1, 0, 0}, {0, 1, 1, 0}, {0, 1, 2, 0}, {0, 1, 3, 0}}, torch::kLong);
  ecc_placeopt::LutTensors tables;
  tables.flat_luts_values = torch::tensor({{10., 13., 12., 15.}, {30., 33., 32., 35.},
                                          {16., 19., 18., 21.}, {36., 39., 38., 41.}}, host);
  tables.flat_luts_trans_table = torch::tensor({{0., 1.}}, host).repeat({4, 1});
  tables.flat_luts_cap_table = tables.flat_luts_trans_table;
  tables.flat_luts_dim = torch::full({4, 2}, 2, torch::kLong);
  ecc_placeopt::PlaceOptConfig cfg;
  cfg.cell_model.surrogate_cache_root.clear();
  CellModeling model(cells, arcs, ecc_placeopt::ArcLutBank{tables, tables, tables, tables}, cfg);
  auto ids = torch::zeros({2}, f.dtype(torch::kLong));
  auto size = torch::full({2}, 1.5, f.requires_grad(true));
  auto vt = torch::full({2}, .5, f.requires_grad(true));
  auto slew = torch::full({2}, .25, f.requires_grad(true));
  auto cap = torch::full({2}, .5, f.requires_grad(true));
  auto types = torch::tensor({0, 3}, ids.options());
  TORCH_CHECK(model.supports_arc_types(ids, ids, types).all().item<bool>());
  auto result = model.forward(ids, ids, vt, size, slew, cap, types);
  TORCH_CHECK(torch::allclose(result, torch::full({2}, 25., f)));
  auto grads = torch::autograd::grad({result.sum()}, {size, vt, slew, cap});
  std::vector<torch::Tensor> output{result};
  const double slopes[] = {20., 6., 2., 3.};
  for (int n=0; n<4; ++n) {
    TORCH_CHECK(torch::allclose(grads[n], torch::full({2}, slopes[n], f)));
    output.push_back(grads[n]);
  }
  return output;
}

std::vector<torch::Tensor> candidates(torch::ScalarType dtype, torch::Device device) {
  auto f = torch::TensorOptions().dtype(dtype).device(device);
  BufferDriveLibrary library; library.device_lut = device_lut();
  auto activation = torch::zeros({1, 2}, f).requires_grad_(true);
  auto packed = topology();
  // Production packing keeps physical net IDs in this metadata, while the
  // native CUDA sink kernel requires the compact driver row (0 for net 7).
  packed.sink_net_index = torch::tensor({7}, torch::kLong);
  CandidateTimingProvider provider(packed, {activation}, library);
  std::vector<torch::Tensor> results;
  for (double value : {0., .25, 1.}) for (bool shared : {false, true}) {
    {
      torch::NoGradGuard guard;
      activation.index_put_({0, 1}, value);
    }
    provider.set_shared_gradient_probe(shared);
    auto arrival = torch::tensor({.2}, f).requires_grad_(true);
    auto slew = torch::tensor({.1}, f).requires_grad_(true);
    auto result = provider.forward(arrival, slew);
    auto loss = result.sink_arrival.sum() + .3*result.sink_slew.sum() + .2*result.lin.sum();
    auto grads = torch::autograd::grad({loss}, {activation, arrival, slew});
    TORCH_CHECK(grads[0].abs().sum().item<double>() > 0., "typed activation VJP vanished");
    results.insert(results.end(), {result.sink_arrival, result.sink_slew, result.lin});
    results.insert(results.end(), grads.begin(), grads.end());
  }
  auto net = torch::tensor({0, 0, 1}, f.dtype(torch::kLong));
  auto ids = torch::tensor({4, 1, 3}, net.options());
  auto nets = torch::tensor({10, 20}, net.options());
  auto active = torch::zeros({3, 2}, f);
  auto gradient = torch::tensor({{-2., -2.}, {-2., -2.}, {-1., -.5}}, f);
  auto transition = schedule_typed_candidate_gradient_actions(net, nets, ids, active, gradient, 1.);
  TORCH_CHECK(transition.next_activations.device() == device);
  TORCH_CHECK(transition.accepted_count() == 2);
  TORCH_CHECK(transition.next_activations[1][0].item<double>() == 1., "stable candidate/type tie order");
  results.push_back(transition.next_activations);
  return results;
}
void padded_cuda(torch::ScalarType dtype) {
  auto f = torch::TensorOptions().dtype(dtype).device(torch::Device(torch::kCUDA, 0));
  auto i = f.dtype(torch::kLong);
  CandidateTransferInput input;
  input.topo = torch::tensor({0, 1, 2}, i); input.starts = torch::tensor({0, 3}, i);
  input.parents = torch::tensor({-1, 0, 1, -1}, i);
  input.child_starts = torch::tensor({0, 1, 2, 2, 2}, i); input.children = torch::tensor({1, 2}, i);
  input.resistance = torch::tensor({0., 1., 1., 4.}, f).requires_grad_(true);
  input.node_cap = torch::tensor({0., 0., 1., 9.}, f).requires_grad_(true);
  input.edge_cap = torch::tensor({0., .2, .2, 3.}, f).requires_grad_(true);
  input.driver_arrival = torch::zeros({1}, f); input.driver_slew = torch::full({1}, .1, f);
  input.candidate_nodes = torch::tensor({1}, i); input.activation = torch::zeros({1}, f);
  input.input_cap = torch::full({1}, .3, f); input.delay = torch::full({1}, .4, f);
  input.output_slew = torch::full({1}, .5, f);
  input.sinks = torch::tensor({2}, i); input.sink_nets = torch::zeros({1}, i);
  auto out = candidate_transfer_apply(input);
  TORCH_CHECK(out.effective_node_cap[3].item<double>() == 0. && out.lout[3].item<double>() == 0.);
  auto loss = out.effective_node_cap.sum() + out.lout.sum() + out.lin.sum() + out.sink_arrival.sum();
  auto grads = torch::autograd::grad({loss}, {input.node_cap, input.resistance, input.edge_cap});
  for (auto& grad : grads) {
    TORCH_CHECK(torch::isfinite(grad).all().item<bool>() && grad[3].item<double>() == 0.,
                "omitted CUDA nodes must have constant-zero outputs and RC adjoints");
  }
}
}
int main() {
  if (!torch::cuda::is_available()) return 77;
  try {
    torch::set_num_threads(2);
    for (auto dtype : {torch::kFloat32, torch::kFloat64}) {
      const double tol = dtype == torch::kFloat64 ? 1e-9 : 3e-5;
      for (auto evaluate : {primitives, candidates, modeling, segment_counts, attraction}) {
        auto cpu = evaluate(dtype, torch::kCPU), gpu = evaluate(dtype, torch::Device(torch::kCUDA, 0));
        TORCH_CHECK(cpu.size() == gpu.size());
        for (size_t n=0; n<cpu.size(); ++n) close(cpu[n], gpu[n], tol);
      }
      setenv("ECC_PLACEOPT_CANDIDATE_NATIVE_TRANSFER", "0", 1);
      ecc_placeopt::refresh_runtime_env();
      auto tensor = candidates(dtype, torch::Device(torch::kCUDA, 0));
      unsetenv("ECC_PLACEOPT_CANDIDATE_NATIVE_TRANSFER");
      ecc_placeopt::refresh_runtime_env();
      auto native = candidates(dtype, torch::Device(torch::kCUDA, 0));
      for (size_t n=0; n<native.size(); ++n) close(tensor[n], native[n], tol);
      padded_cuda(dtype);
    }
    std::cout << "CUDA timing/LUT, cell model, typed candidate/count VJPs and scheduler ties passed for float32/float64\n";
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
