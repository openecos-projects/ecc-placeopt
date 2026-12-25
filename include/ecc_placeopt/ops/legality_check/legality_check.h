#pragma once

/// @file legality_check.h
/// @brief dreamplace/ops/legality_check/legality_check.py: out of boundary,
/// row and site alignment, overlap and fence region checks. CPU links
/// legality_check_cpp.

#include <ecc_placeopt/basic_place.h>

#include <torch/torch.h>

namespace ecc_placeopt::ops {

class LegalityCheck {
 public:
  /// fp_info is read at every call, as Python reads self.fp_info.
  LegalityCheck(torch::Tensor node_size_x, torch::Tensor node_size_y, torch::Tensor flat_region_boxes,
                torch::Tensor flat_region_boxes_start, torch::Tensor node2fence_region_map,
                const FloorplanInfo& fp_info, int64_t num_terminals, int64_t num_movable_nodes);

  bool forward(const torch::Tensor& pos) const;
  bool operator()(const torch::Tensor& pos) const { return forward(pos); }

  torch::Tensor node_size_x, node_size_y, flat_region_boxes, flat_region_boxes_start, node2fence_region_map;
  const FloorplanInfo& fp_info;
  int64_t num_terminals, num_movable_nodes;
};

}  // namespace ecc_placeopt::ops
