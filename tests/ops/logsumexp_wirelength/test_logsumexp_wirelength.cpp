// Port of dreamplace:tests/ops/logsumexp_wirelength_unittest.py (CPU): the
// merged kernel against the test's log-sum-exp formula and its autograd
// gradient, both in float32 as in the Python test.

#include <ecc_placeopt/ops/logsumexp_wirelength/logsumexp_wirelength.h>

#include <cstdio>
#include <vector>

int main() {
  // the weighted-average test's pins scaled by 10
  const std::vector<float> x = {0.0f, 10.0f, 15.0f, 5.0f, 6.0f};
  const std::vector<float> y = {0.0f, 20.0f, 2.0f, 31.0f, 11.0f};
  auto pos = torch::cat({torch::tensor(x), torch::tensor(y)}).requires_grad_(true);
  auto pin2net_map = torch::tensor({0, 1, 1, 1, 0}, torch::kInt);
  auto flat_net2pin_map = torch::tensor({0, 4, 1, 2, 3}, torch::kInt);
  auto flat_net2pin_start_map = torch::tensor({0, 2, 5}, torch::kInt);
  auto net_weights = torch::tensor({1.0f, 2.0f});
  auto gamma = torch::tensor(0.5f);
  auto net_mask = torch::ones({2}, torch::kUInt8);
  auto pin_mask = torch::zeros({5}, torch::kUInt8);

  auto golden_pos = pos.detach().clone().requires_grad_(true);
  auto index = pin2net_map.to(torch::kLong);
  auto segment_sum = [&](const torch::Tensor& v) { return torch::zeros({2}, v.options()).index_add(0, index, v); };
  auto lse_1d = [&](const torch::Tensor& p) {
    return segment_sum((p / gamma).exp()).log() + segment_sum((-p / gamma).exp()).log();
  };
  auto golden = ((lse_1d(golden_pos.slice(0, 0, 5)) + lse_1d(golden_pos.slice(0, 5))) * gamma * net_weights).sum();
  golden.backward();

  ecc_placeopt::ops::LogSumExpWirelength op(flat_net2pin_map, flat_net2pin_start_map, pin2net_map, net_weights,
                                            net_mask, pin_mask, gamma, "merged");
  auto result = op(pos);
  result.backward();

  // assert_allclose defaults: rtol 1e-7, atol 0
  if (!torch::allclose(result, golden.detach(), 1e-7, 0)
      || !torch::allclose(pos.grad(), golden_pos.grad(), 1e-7, 0)) {
    std::fprintf(stderr, "log-sum-exp wirelength mismatch: %g vs %g\n", result.item<double>(), golden.item<double>());
    return 1;
  }
  return 0;
}
