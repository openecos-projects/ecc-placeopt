// Port of dreamplace:tests/ops/weighted_average_wirelength_unittest.py (CPU,
// merged algorithm; net-by-net and atomic are not migrated). The golden
// value is the test's segment-sum formula, written with torch ops in double so
// autograd also gives the golden gradient (the Python test compares the
// merged gradient with the net-by-net kernel instead).

#include <ecc_placeopt/ops/weighted_average_wirelength/weighted_average_wirelength.h>

#include <cmath>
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

  // Oracle 1: Finite-difference numerical gradient check in double precision (< 1e-6 relative error)
  // with non-uniform net weights and a masked fixed pin (pin 2).
  {
    auto dpos = torch::tensor({0.0, 1.0, 1.5, 0.5, 0.6, 0.0, 2.0, 0.2, 3.1, 1.1}, torch::kDouble)
                    .requires_grad_(true);
    auto dweights = torch::tensor({1.35, 2.75}, torch::kDouble);
    auto masked_pins = torch::tensor({0, 0, 1, 0, 0}, torch::kUInt8);
    ecc_placeopt::ops::WeightedAverageWirelength dop(
        flat_net2pin_map, flat_net2pin_start_map, pin2net_map, dweights, net_mask, masked_pins,
        torch::tensor(gamma, torch::kDouble), "merged");
    auto wl = dop(dpos);
    wl.backward();
    auto analytic = dpos.grad().detach().clone();

    constexpr double kEps = 1e-6;
    auto fd = torch::zeros_like(analytic);
    for (int64_t i = 0; i < dpos.numel(); ++i) {
      auto p_plus = dpos.detach().clone();
      auto p_minus = dpos.detach().clone();
      p_plus[i] += kEps;
      p_minus[i] -= kEps;
      const double f_plus = dop(p_plus).item<double>();
      const double f_minus = dop(p_minus).item<double>();
      const bool is_masked = masked_pins[i % 5].item<uint8_t>() != 0;
      fd[i] = is_masked ? 0.0 : (f_plus - f_minus) / (2.0 * kEps);
    }
    const double grad_norm = torch::linalg_vector_norm(fd).item<double>();
    const double err_norm = torch::linalg_vector_norm(analytic - fd).item<double>();
    const double rel_err = err_norm / std::max(grad_norm, 1e-12);
    if (!(rel_err < 1e-6)) {
      std::fprintf(stderr, "WA finite-difference gradient check failed: rel_err=%.3e\n", rel_err);
      return 1;
    }
  }

  // Oracle 2: Repeated retain_graph=true backward passes with non-unit upstream scaling
  // must NOT mutate saved autograd tensors (prevents in-place .mul_() corruption).
  {
    auto rpos = torch::tensor({0.0, 1.0, 1.5, 0.5, 0.6, 0.0, 2.0, 0.2, 3.1, 1.1}, torch::kDouble)
                    .requires_grad_(true);
    auto rweights = torch::tensor({1.25, 2.5}, torch::kDouble);
    ecc_placeopt::ops::WeightedAverageWirelength rop(
        flat_net2pin_map, flat_net2pin_start_map, pin2net_map, rweights, net_mask, pin_mask,
        torch::tensor(gamma, torch::kDouble), "merged");

    auto wl = rop(rpos);
    (2.5 * wl).backward({}, /*retain_graph=*/true);
    auto g1 = rpos.grad().detach().clone();

    rpos.mutable_grad().zero_();
    (-1.75 * wl).backward({}, /*retain_graph=*/true);
    auto g2 = rpos.grad().detach().clone();

    rpos.mutable_grad().zero_();
    (2.5 * wl).backward();
    auto g3 = rpos.grad().detach().clone();

    // Expected: g2 == (-1.75 / 2.5) * g1 and g3 == g1 bit-identically.
    auto expected_g2 = g1 * (-1.75 / 2.5);
    if (!torch::allclose(g2, expected_g2, 1e-12, 1e-12)) {
      std::fprintf(stderr,
                   "WA retain_graph 2nd backward corrupted saved grad_intermediate: max_diff=%.3e\n",
                   (g2 - expected_g2).abs().max().item<double>());
      return 1;
    }
    if (!torch::equal(g1, g3)) {
      std::fprintf(stderr,
                   "WA retain_graph 3rd backward diverged from 1st backward: max_diff=%.3e\n",
                   (g1 - g3).abs().max().item<double>());
      return 1;
    }
  }
  return 0;
}
