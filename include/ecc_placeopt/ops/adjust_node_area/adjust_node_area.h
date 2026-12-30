#pragma once

/// @file adjust_node_area.h
/// @brief ops/adjust_node_area/adjust_node_area.py: route/pin-map driven
/// cell inflation (AdjustNodeArea, ComputeNodeAreaFromRouteMap/PinMap).
/// The modularity-cluster branch and the inflation plots are rejected.

#include <torch/torch.h>

#include <optional>
#include <string>
#include <tuple>

namespace ecc_placeopt::ops {

class AdjustNodeArea {
 public:
  struct Options {
    torch::Tensor flat_node2pin_map, flat_node2pin_start_map, pin_weights;
    /// Optional physical LEF movable cell areas (length >= num_movable_nodes);
    /// cold-to-hot redistribution will never deflate a cell below this floor.
    torch::Tensor original_node_area;
    /// Optional physical LEF movable cell widths/heights for overlap-averaged
    /// reference-footprint inflation.
    torch::Tensor original_node_size_x, original_node_size_y;
    bool use_overlap_average_reference = false;
    double xl = 0, yl = 0, xh = 0, yh = 0;
    int64_t num_movable_nodes = 0, num_filler_nodes = 0;
    int64_t route_num_bins_x = 0, route_num_bins_y = 0, pin_num_bins_x = 0, pin_num_bins_y = 0;
    double total_place_area = 0, total_whitespace_area = 0;
    double max_route_opt_adjust_rate = 0, route_opt_adjust_exponent = 2.5, max_pin_opt_adjust_rate = 2.5;
    double inflation_area_budget_ratio = 0.1;
    double area_adjust_stop_ratio = 0.01, route_area_adjust_stop_ratio = 0.01, pin_area_adjust_stop_ratio = 0.05;
    double unit_pin_capacity = 0, virtual_cell_area = 0;
    std::string inflation_filler_consumption_mode = "filler_first";
  };

  explicit AdjustNodeArea(Options options);

  /// Compute overlap-area-weighted average multiplier over a routing utilization
  /// map for each movable node box `[pos, pos + node_size]`.
  torch::Tensor compute_average_multiplier(const torch::Tensor& pos, const torch::Tensor& node_size_x,
                                           const torch::Tensor& node_size_y,
                                           const torch::Tensor& utilization_map) const;

  /// forward(pos, node_size_x, node_size_y, pin_offset_x, pin_offset_y,
  /// target_density, route_utilization_map, pin_utilization_map,
  /// fixed_target_area, node_inflation_scale, original_node_area,
  /// ref_node_size_x, ref_node_size_y):
  /// updates the tensors in place and returns
  /// (adjust_area_flag, adjust_route_area_flag, adjust_pin_area_flag).
  std::tuple<bool, bool, bool> forward(torch::Tensor pos, torch::Tensor node_size_x, torch::Tensor node_size_y,
                                       torch::Tensor pin_offset_x, torch::Tensor pin_offset_y, torch::Tensor target_density,
                                       const torch::Tensor& route_utilization_map, const torch::Tensor& pin_utilization_map,
                                       std::optional<double> fixed_target_area = std::nullopt,
                                       const torch::Tensor& node_inflation_scale = torch::Tensor(),
                                       const torch::Tensor& original_node_area = torch::Tensor(),
                                       const torch::Tensor& ref_node_size_x = torch::Tensor(),
                                       const torch::Tensor& ref_node_size_y = torch::Tensor()) const;

  Options options;
};

}  // namespace ecc_placeopt::ops
