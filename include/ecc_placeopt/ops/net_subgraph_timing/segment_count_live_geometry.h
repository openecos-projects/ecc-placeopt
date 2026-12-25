#pragma once

/// dreamplace/ops/net_subgraph_timing/segment_count_live_geometry.py.

#include <torch/torch.h>

#include <cstdint>
#include <string>

namespace ecc_placeopt::ops {

struct LiveEdgeGeometry {
  torch::Tensor length, edge_resistance, edge_capacitance;
  torch::Tensor edge_parent_node_id, edge_child_node_id;
  std::string rectilinear_path_policy = "x_then_y";
  struct Census {
    int64_t edge_count, horizontal_edge_count, vertical_edge_count, diagonal_edge_count, zero_length_edge_count;
  } census;
};

LiveEdgeGeometry build_live_edge_geometry(const torch::Tensor& new_x, const torch::Tensor& new_y,
                                           const torch::Tensor& edge_parent_node_id,
                                           const torch::Tensor& edge_child_node_id,
                                           double r_unit, double c_unit, double scale_factor, double dbu,
                                           bool require_axis_aligned = false,
                                           bool validate_and_census = true);

}  // namespace ecc_placeopt::ops
