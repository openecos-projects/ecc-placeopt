// Port of dreamplace:tests/ops/weighted_average_wirelength_unittest.py (CPU,
// merged algorithm; net-by-net and atomic are not migrated). The golden
// value is the test's segment-sum formula, written with torch ops in double so
// autograd also gives the golden gradient (the Python test compares the
// merged gradient with the net-by-net kernel instead).

#include <ecc_placeopt/ops/weighted_average_wirelength/weighted_average_wirelength.h>

#include <cstdio>
#include <vector>

int main() {
  // pins (x, y): (0, 0) (1, 2) (1.5, 0.2) (0.5, 3.1) (0.6, 1.1); net 0 = {0, 4}, net 1 = {1, 2, 3}
  const std::vector<float> x = {0.0f, 1.0f, 1.5f, 0.5f, 0.6f};
  const std::vector<float> y = {0.0f, 2.0f, 0.2f, 3.1f, 1.1f};
  auto pos = torch::cat({torch::tensor(x), torch::tensor(y)}).requires_grad_(true);
  auto pin2net_map = torch::tensor({0, 1, 1, 1, 0}, torch::kInt);
  auto flat_net2pin_map = torch::tensor({0, 4, 1, 2, 3}, torch::kInt);
  auto flat_net2pin_start_map = torch::tensor({0, 2, 5}, torch::kInt);
  auto net_weights = torch::tensor({1.0f, 2.0f});
  const double gamma = 0.5;
  auto net_mask = torch::ones({2}, torch::kUInt8);  // ignore_net_degree = 4
  auto pin_mask = torch::zeros({5}, torch::kUInt8);

  auto golden_pos = pos.detach().to(torch::kDouble).requires_grad_(true);
  auto index = pin2net_map.to(torch::kLong);
  auto segment_sum = [&](const torch::Tensor& v) { return torch::zeros({2}, v.options()).index_add(0, index, v); };
  auto wl_1d = [&](const torch::Tensor& p) {
    auto e = (p / gamma).exp();
    auto ne = (-p / gamma).exp();
    return segment_sum(p * e) / segment_sum(e) - segment_sum(p * ne) / segment_sum(ne);
  };
  auto golden = ((wl_1d(golden_pos.slice(0, 0, 5)) + wl_1d(golden_pos.slice(0, 5))) * net_weights.to(torch::kDouble)).sum();
  golden.backward();

  ecc_placeopt::ops::WeightedAverageWirelength op(flat_net2pin_map, flat_net2pin_start_map, pin2net_map, net_weights,
                                                  net_mask, pin_mask, torch::tensor(gamma, torch::kFloat), "merged");
  auto result = op(pos);
  result.backward();

  if (std::abs(result.item<double>() - golden.item<double>()) > 1e-6
      || !torch::allclose(pos.grad().to(torch::kDouble), golden_pos.grad(), 1e-6, 1e-6)) {
    std::fprintf(stderr, "weighted average wirelength mismatch: %g vs %g\n", result.item<double>(), golden.item<double>());
    return 1;
  }
  return 0;
}
