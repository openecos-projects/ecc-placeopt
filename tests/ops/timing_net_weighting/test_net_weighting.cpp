// Independent pair accumulation, node filtering, clamps and attraction chain.

#include <ecc_placeopt/ops/timing_net_weighting/net_weighting.h>
#include <ecc_placeopt/ops/timing_net_weighting/net_weighting.h>
#include <ecc_placeopt/ops/pin2pin_attraction/pin2pin_attraction.h>

#include <cmath>
#include <iostream>

namespace {
using namespace ecc_placeopt;
using namespace ecc_placeopt::ops;

void check_pairs() {
  auto batch = accumulate_pin2pin_pairs(torch::tensor({0, 3, 6}, torch::kLong), torch::tensor({0, 1, 2, 0, 1, 2}, torch::kLong),
    torch::tensor({-5., -2.5}), torch::tensor({true, true}), torch::tensor({10, 10, 20}, torch::kLong),
    torch::empty({0, 2}, torch::kLong), torch::empty({0}), -5., 10., 50., .2);
  TORCH_CHECK(batch.raw_pair_count == 2 && batch.unique_pair_count == 1 && batch.updated_pair_count == 1);
  TORCH_CHECK(torch::equal(batch.pair_keys, torch::tensor({{1, 2}}, torch::kLong)));
  TORCH_CHECK(batch.pair_weights[0].item<double>() == 10.1);
  auto merged = accumulate_pin2pin_pairs(torch::tensor({0, 2}, torch::kLong), torch::tensor({4, 5}, torch::kLong),
    torch::tensor({-4.}), torch::tensor({true}), torch::arange(6, torch::kLong),
    torch::tensor({{1, 2}, {4, 5}}, torch::kLong), torch::tensor({12., 49.9}), -4., 10., 50., .2);
  TORCH_CHECK(torch::equal(merged.pair_keys, torch::tensor({{1, 2}, {4, 5}}, torch::kLong)));
  TORCH_CHECK(merged.pair_weights[0].item<double>() == 12. && merged.pair_weights[1].item<double>() == 50. && merged.clamped_pair_count == 1);
  PinPairWeights state;
  state.pair_keys = merged.pair_keys; state.pair_weights = merged.pair_weights; state.length = 2;
  const Params::Json cleared{{"previous_pair_count", 2}, {"cleared_pair_count", 2}, {"preallocated_buffers_retained", true}};
  TORCH_CHECK(state.clear() == cleared && !state.pair_keys.numel() && !state.pair_weights.numel() && !state.length);
}

void check_attraction(torch::ScalarType dtype) {
  auto state = std::make_shared<PinPairWeights>();
  state->pair_keys = torch::tensor({{1, 2}}, torch::kLong);
  state->pair_weights = torch::tensor({2.50000004}, torch::kFloat64); state->length = 1;
  Pin2PinAttraction op(torch::tensor({false, false, true}), state);
  auto pos = torch::tensor({0., 1., 4., 0., 0., 4.}, dtype).requires_grad_(true);
  auto loss = op(pos);
  TORCH_CHECK(loss.item<double>() == 62.5);
  loss.backward();
  TORCH_CHECK(torch::equal(pos.grad(), torch::tensor({0., -15., 0., 0., -20., 0.}, dtype)));
  state->clear(); pos.mutable_grad() = torch::Tensor();
  auto empty = op(pos);
  TORCH_CHECK(empty.item<double>() == 0.); empty.backward();
  TORCH_CHECK(torch::equal(pos.grad(), torch::zeros_like(pos)));
}

void check_net_updates(torch::ScalarType dtype) {
  auto weights = torch::ones({3}, dtype), criticality = torch::zeros({3}, dtype);
  auto degree = torch::tensor({2, 3, 2000}, torch::kLong), pin_net = torch::arange(3, torch::kLong);
  apply_adams(weights, criticality, degree, 10, pin_net, {{0, 1}}, 100.);
  TORCH_CHECK(torch::equal(weights, torch::tensor({1.5, 1.5, 1.}, dtype)));
  TORCH_CHECK(torch::equal(criticality, torch::tensor({.5, .5, 0.}, dtype)));
  apply_adams(weights, criticality, degree, 10, pin_net, {{0}}, 1.7);
  TORCH_CHECK(torch::equal(weights, torch::tensor({1.7, 1.7, 1.}, dtype)));
  weights.fill_(1.); criticality.zero_();
  apply_lilith(weights, criticality, degree, 10, torch::tensor({0, 1, 2}, torch::kLong), torch::tensor({0, 1, 2, 3}, torch::kLong),
    torch::tensor({-4., -1., -2.}, dtype), -4., .5, 10.);
  auto expected = torch::tensor({std::sqrt(2.), std::sqrt(1.25), 1.}, dtype);
  TORCH_CHECK(torch::allclose(weights, expected, 1e-6, 1e-7));
}
}  // namespace

int main() {
  try {
    check_pairs();
    for (auto dtype : {torch::kFloat32, torch::kFloat64}) { check_attraction(dtype); check_net_updates(dtype); }
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  return 0;
}
