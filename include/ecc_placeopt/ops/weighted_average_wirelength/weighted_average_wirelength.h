#pragma once

/// @file weighted_average_wirelength.h
/// @brief dreamplace/ops/weighted_average_wirelength/weighted_average_wirelength.py
///
/// Only the merged algorithm is ported; it is the one PlaceObj builds. CPU
/// links weighted_average_wirelength_cpp_merged. The net-by-net and atomic
/// variants define the same symbols and are rejected at construction
/// (docs/kernels.md).

#include <torch/torch.h>

#include <string>

namespace ecc_placeopt::ops {

/// WeightedAverageWirelengthMergedFunction
struct WeightedAverageWirelengthMergedFunction : public torch::autograd::Function<WeightedAverageWirelengthMergedFunction> {
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx, const torch::Tensor& pos,
                               const torch::Tensor& flat_netpin, const torch::Tensor& netpin_start,
                               const torch::Tensor& pin2net_map, const torch::Tensor& net_weights,
                               const torch::Tensor& net_mask, const torch::Tensor& pin_mask,
                               const torch::Tensor& inv_gamma);
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                 torch::autograd::variable_list grad_outputs);
};

/// WeightedAverageWirelength: weighted-average wirelength of pin locations.
class WeightedAverageWirelength {
 public:
  /// gamma is shared with the caller (PlaceObj.gamma), which updates it in
  /// place; inv_gamma is recomputed on every forward.
  WeightedAverageWirelength(torch::Tensor flat_netpin, torch::Tensor netpin_start, torch::Tensor pin2net_map,
                            torch::Tensor net_weights, torch::Tensor net_mask, torch::Tensor pin_mask,
                            torch::Tensor gamma, std::string algorithm = "atomic");

  torch::Tensor forward(const torch::Tensor& pos) const;
  torch::Tensor operator()(const torch::Tensor& pos) const { return forward(pos); }

  torch::Tensor flat_netpin, netpin_start, pin2net_map, net_weights, net_mask, pin_mask, gamma;
  std::string algorithm;
};

}  // namespace ecc_placeopt::ops
