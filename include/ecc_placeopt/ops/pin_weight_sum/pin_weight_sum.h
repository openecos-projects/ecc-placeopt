#pragma once

/// @file pin_weight_sum.h
/// @brief dreamplace/ops/pin_weight_sum/pin_weight_sum.py: sum of the net
/// weights of each node's pins. CPU links pin_weight_sum_cpp. The Python
/// Function has no backward, so the kernel is called directly.

#include <torch/torch.h>

#include <string>

namespace ecc_placeopt::ops {

class PinWeightSum {
 public:
  /// algorithm must be node-by-node
  PinWeightSum(torch::Tensor flat_nodepin, torch::Tensor nodepin_start, torch::Tensor pin2net_map, int64_t num_nodes,
               std::string algorithm = "node-by-node");

  torch::Tensor forward(const torch::Tensor& net_weights) const;
  torch::Tensor operator()(const torch::Tensor& net_weights) const { return forward(net_weights); }

  torch::Tensor flat_nodepin, nodepin_start, pin2net_map;
  int64_t num_nodes;
  std::string algorithm;
};

}  // namespace ecc_placeopt::ops
