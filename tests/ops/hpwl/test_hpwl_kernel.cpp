// Calls the vendored hpwl_forward kernel directly (no Python) on a two-net
// case whose HPWL is computed by hand.

#include "utility/src/namespace.h"
#include "utility/src/torch.h"

#include <cmath>
#include <cstdio>

DREAMPLACE_BEGIN_NAMESPACE
at::Tensor hpwl_forward(at::Tensor pos, at::Tensor flat_netpin, at::Tensor netpin_start,
                        at::Tensor net_weights, at::Tensor net_mask);
DREAMPLACE_END_NAMESPACE

int main() {
  // Pin positions: x = [0, 3, 1, 4], y = [0, 2, 5, 1].
  auto pos = torch::tensor({0.0, 3.0, 1.0, 4.0, 0.0, 2.0, 5.0, 1.0}, torch::kDouble);
  // net 0 = pins {0, 1, 2}, net 1 = pins {2, 3}.
  auto flat_netpin = torch::tensor({0, 1, 2, 2, 3}, torch::kInt);
  auto netpin_start = torch::tensor({0, 3, 5}, torch::kInt);
  auto net_mask = torch::ones({2}, torch::kUInt8);
  auto no_weights = torch::empty({0}, torch::kDouble);

  // net 0: (3 - 0) + (5 - 0) = 8; net 1: (4 - 1) + (5 - 1) = 7.
  double total = DREAMPLACE_NAMESPACE::hpwl_forward(pos, flat_netpin, netpin_start,
                                                     no_weights, net_mask).item<double>();
  // Weighted: 8 * 2 + 7 * 0.5 = 19.5. Masked net 1: only net 0 counts.
  double weighted = DREAMPLACE_NAMESPACE::hpwl_forward(
      pos, flat_netpin, netpin_start, torch::tensor({2.0, 0.5}, torch::kDouble), net_mask)
                        .item<double>();
  double masked = DREAMPLACE_NAMESPACE::hpwl_forward(pos, flat_netpin, netpin_start, no_weights,
                                                      torch::tensor({1, 0}, torch::kUInt8))
                      .item<double>();

  if (total != 15.0 || weighted != 19.5 || masked != 8.0) {
    std::fprintf(stderr, "hpwl mismatch: total=%g weighted=%g masked=%g\n", total, weighted,
                 masked);
    return 1;
  }
  return 0;
}
