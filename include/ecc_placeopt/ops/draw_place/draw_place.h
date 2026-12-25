#pragma once

/// @file draw_place.h
/// @brief dreamplace/ops/draw_place/draw_place.py: draw the placement with
/// Cairo (png, pdf, svg). CPU links draw_place_cpp. The pure-Python
/// PlaceDrawer fallback for a failed PNG is not migrated: a failed drawing
/// returns false.

#include <ecc_placeopt/basic_place.h>

#include <torch/torch.h>

#include <string>

namespace ecc_placeopt::ops {

class DrawPlace {
 public:
  /// fp_info is read at every call, as Python reads self.fp_info.
  DrawPlace(torch::Tensor node_size_x, torch::Tensor node_size_y, torch::Tensor pin_offset_x,
            torch::Tensor pin_offset_y, torch::Tensor pin2node_map, const FloorplanInfo& fp_info, double bin_size_x,
            double bin_size_y, int64_t num_movable_nodes, int64_t num_filler_nodes);

  /// pos: cell locations, x array then y array; filename suffix selects
  /// the format. Throws on an unsupported suffix.
  bool forward(const torch::Tensor& pos, const std::string& filename) const;
  bool operator()(const torch::Tensor& pos, const std::string& filename) const { return forward(pos, filename); }

  torch::Tensor node_size_x, node_size_y, pin_offset_x, pin_offset_y, pin2node_map;
  const FloorplanInfo& fp_info;
  double bin_size_x, bin_size_y;
  int64_t num_movable_nodes, num_filler_nodes;
};

}  // namespace ecc_placeopt::ops
