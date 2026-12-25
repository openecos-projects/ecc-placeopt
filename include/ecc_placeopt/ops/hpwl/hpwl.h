#pragma once

/// @file hpwl.h
/// @brief dreamplace/ops/hpwl/hpwl.py: half-perimeter wirelength.
///
/// CPU links hpwl_cpp (net-by-net) and hpwl_cpp_atomic; their entry points
/// have different names. HPWL has no backward in Python, so the kernels are
/// called directly and the result carries no gradient.

#include <torch/torch.h>

#include <string>

namespace ecc_placeopt::ops {

class HPWL {
 public:
  /// algorithm: net-by-net | atomic
  HPWL(torch::Tensor flat_netpin, torch::Tensor netpin_start, torch::Tensor pin2net_map, torch::Tensor net_weights,
       torch::Tensor net_mask, std::string algorithm = "atomic");

  /// Weighted HPWL of pin locations (x array, then y array), a 0-dim tensor.
  torch::Tensor forward(const torch::Tensor& pos) const;
  torch::Tensor operator()(const torch::Tensor& pos) const { return forward(pos); }

  torch::Tensor flat_netpin, netpin_start, pin2net_map, net_weights, net_mask;
  std::string algorithm;
};

}  // namespace ecc_placeopt::ops
