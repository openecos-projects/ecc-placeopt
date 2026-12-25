// Port of dreamplace:tests/ops/hpwl_unittest.py (CPU): HPWL with the
// net-by-net and atomic algorithms against the per-net bounding boxes.

#include <ecc_placeopt/ops/hpwl/hpwl.h>

#include <cstdio>

int main() {
  // pins (x, y): (0, 0) (1, 2) (1.5, 0.2) (0.5, 3.1) (0.6, 1.1); net 0 = {0, 4}, net 1 = {1, 2, 3}
  auto pos = torch::tensor({0.0f, 1.0f, 1.5f, 0.5f, 0.6f, 0.0f, 2.0f, 0.2f, 3.1f, 1.1f});
  auto pin2net_map = torch::tensor({0, 1, 1, 1, 0}, torch::kInt);
  auto flat_net2pin_map = torch::tensor({0, 4, 1, 2, 3}, torch::kInt);
  auto flat_net2pin_start_map = torch::tensor({0, 2, 5}, torch::kInt);
  auto net_weights = torch::tensor({1.0f, 2.0f});
  auto net_mask = torch::ones({2}, torch::kUInt8);
  // net 0: 0.6 + 1.1; net 1: (1.5 - 0.5) + (3.1 - 0.2), weighted by 1 and 2
  const double golden = (0.6 + 1.1) * 1 + (1.0 + 2.9) * 2;

  int failures = 0;
  for (const char* algorithm : {"net-by-net", "atomic"}) {
    ecc_placeopt::ops::HPWL op(flat_net2pin_map, flat_net2pin_start_map, pin2net_map, net_weights, net_mask, algorithm);
    const double value = op(pos).item<double>();
    if (std::abs(value - golden) > 1e-5) {
      std::fprintf(stderr, "hpwl %s: %g vs %g\n", algorithm, value, golden);
      ++failures;
    }
  }
  return failures != 0;
}
