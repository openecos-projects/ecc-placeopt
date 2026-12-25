#pragma once

/// @file move_boundary.h
/// @brief dreamplace/ops/move_boundary/move_boundary.py: bound cells into the
/// layout region, in place. CPU links move_boundary_cpp.

#include <ecc_placeopt/basic_place.h>

#include <torch/torch.h>

namespace ecc_placeopt::ops {

class MoveBoundary {
 public:
  /// fp_info is read at every call, as Python reads self.fp_info.xl etc.
  MoveBoundary(torch::Tensor node_size_x, torch::Tensor node_size_y, const FloorplanInfo& fp_info,
               int64_t num_movable_nodes, int64_t num_filler_nodes);

  /// Updates pos in place and returns it.
  torch::Tensor forward(const torch::Tensor& pos) const;
  torch::Tensor operator()(const torch::Tensor& pos) const { return forward(pos); }

  torch::Tensor node_size_x, node_size_y;
  const FloorplanInfo& fp_info;
  int64_t num_movable_nodes, num_filler_nodes;
};

}  // namespace ecc_placeopt::ops
