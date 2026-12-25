#pragma once

/// @file pin_pos.h
/// @brief dreamplace/ops/pin_pos/pin_pos.py: pin locations from cell locations.
///
/// CPU links pin_pos_cpp, the node-by-node kernel Python uses on CPU for
/// every algorithm. The CUDA variants (pin_pos_cuda, pin_pos_cuda_segment)
/// define the same symbols and are not linked yet (docs/kernels.md); the
/// kernel rejects CUDA tensors.

#include <torch/torch.h>

#include <string>

namespace ecc_placeopt::ops {

/// PinPosFunction: forward computes pin locations (x array, then y array).
struct PinPosFunction : public torch::autograd::Function<PinPosFunction> {
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx, const torch::Tensor& pos,
                               const torch::Tensor& pin_offset_x, const torch::Tensor& pin_offset_y,
                               const torch::Tensor& pin2node_map, const torch::Tensor& flat_node2pin_map,
                               const torch::Tensor& flat_node2pin_start_map, int64_t num_physical_nodes);
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                 torch::autograd::variable_list grad_outputs);
};

/// PinPos: given cell locations, compute pin locations. pos holds the x
/// locations of movable, fixed and filler cells, then their y locations.
class PinPos {
 public:
  /// algorithm: segment | node-by-node; only used to pick a CUDA kernel.
  PinPos(torch::Tensor pin_offset_x, torch::Tensor pin_offset_y, const torch::Tensor& pin2node_map,
         torch::Tensor flat_node2pin_map, torch::Tensor flat_node2pin_start_map, int64_t num_physical_nodes,
         std::string algorithm = "segment");

  torch::Tensor forward(const torch::Tensor& pos) const;
  torch::Tensor operator()(const torch::Tensor& pos) const { return forward(pos); }

  torch::Tensor pin_offset_x, pin_offset_y;
  torch::Tensor pin2node_map;  ///< int64, as Python's pin2node_map.long()
  torch::Tensor flat_node2pin_map, flat_node2pin_start_map;
  int64_t num_physical_nodes;
  std::string algorithm;
};

}  // namespace ecc_placeopt::ops
