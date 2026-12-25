#pragma once

/// @file logsumexp_wirelength.h
/// @brief dreamplace/ops/logsumexp_wirelength/logsumexp_wirelength.py
///
/// CPU links logsumexp_wirelength_cpp_merged, the only CPU kernel. The
/// atomic algorithm is CUDA-only and comes with the CUDA variants.

#include <torch/torch.h>

#include <string>

namespace ecc_placeopt::ops {

/// LogSumExpWirelengthMergedFunction
struct LogSumExpWirelengthMergedFunction : public torch::autograd::Function<LogSumExpWirelengthMergedFunction> {
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx, const torch::Tensor& pos,
                               const torch::Tensor& flat_netpin, const torch::Tensor& netpin_start,
                               const torch::Tensor& pin2net_map, const torch::Tensor& net_weights,
                               const torch::Tensor& net_mask, const torch::Tensor& pin_mask, const torch::Tensor& gamma);
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                 torch::autograd::variable_list grad_outputs);
};

/// LogSumExpWirelength: log-sum-exp wirelength of pin locations.
class LogSumExpWirelength {
 public:
  /// gamma is shared with the caller (PlaceObj.gamma), which updates it in place.
  LogSumExpWirelength(torch::Tensor flat_netpin, torch::Tensor netpin_start, torch::Tensor pin2net_map,
                      torch::Tensor net_weights, torch::Tensor net_mask, torch::Tensor pin_mask, torch::Tensor gamma,
                      std::string algorithm = "merged");

  torch::Tensor forward(const torch::Tensor& pos) const;
  torch::Tensor operator()(const torch::Tensor& pos) const { return forward(pos); }

  torch::Tensor flat_netpin, netpin_start, pin2net_map, net_weights, net_mask, pin_mask, gamma;
  std::string algorithm;
};

}  // namespace ecc_placeopt::ops
