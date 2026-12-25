#pragma once

/// @file abacus_legalize.h
/// @brief dreamplace/ops/abacus_legalize/abacus_legalize.py: Legalize cells with abacus approach. CPU links abacus_legalize_cpp.
/// The Python class has no autograd; it calls the kernel directly.

#include <torch/torch.h>

namespace ecc_placeopt::ops {

class AbacusLegalize {
 public:
  AbacusLegalize(torch::Tensor node_size_x, torch::Tensor node_size_y, torch::Tensor node_weights,
                 torch::Tensor flat_region_boxes, torch::Tensor flat_region_boxes_start,
                 torch::Tensor node2fence_region_map, double xl, double yl, double xh, double yh, double site_width,
                 double row_height, int64_t num_bins_x, int64_t num_bins_y, int64_t num_movable_nodes,
                 int64_t num_terminal_NIs, int64_t num_filler_nodes,
                 bool use_node_weights = false);

  /// Legalized positions; init_pos is the reference for displacement.
  torch::Tensor operator()(const torch::Tensor& init_pos, const torch::Tensor& pos) const;

  torch::Tensor node_size_x, node_size_y, node_weights, flat_region_boxes, flat_region_boxes_start,
      node2fence_region_map;
  double xl, yl, xh, yh, site_width, row_height;
  int64_t num_bins_x, num_bins_y, num_movable_nodes, num_terminal_NIs, num_filler_nodes;
  bool use_node_weights = false;
};

}  // namespace ecc_placeopt::ops
