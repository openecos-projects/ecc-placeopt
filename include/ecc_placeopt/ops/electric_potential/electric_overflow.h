#pragma once

/// @file electric_overflow.h
/// @brief dreamplace/ops/electric_potential/electric_overflow.py: density map
/// and density overflow. CPU links electric_potential_cpp.
///
/// The CPU kernels ignore sorted_node_map and the impacted-bin counts; they
/// are kept so the CUDA variant can be added with the same members.

#include <torch/torch.h>

#include <utility>

namespace ecc_placeopt::ops {

/// Native cell/segment electric force on the position tensor device.
at::Tensor electric_force(at::Tensor grad_pos, int num_bins_x, int num_bins_y, int num_movable_impacted_bins_x,
                          int num_movable_impacted_bins_y, int num_filler_impacted_bins_x,
                          int num_filler_impacted_bins_y, at::Tensor field_map_x, at::Tensor field_map_y,
                          at::Tensor pos, at::Tensor node_size_x_clamped, at::Tensor node_size_y_clamped,
                          at::Tensor offset_x, at::Tensor offset_y, at::Tensor ratio, at::Tensor bin_center_x,
                          at::Tensor bin_center_y, double xl, double yl, double xh, double yh, double bin_size_x,
                          double bin_size_y, int num_movable_nodes, int num_filler_nodes, int deterministic_flag, at::Tensor sorted_node_map);

/// ElectricDensityMapFunction.forward: density map of movable and filler
/// cells on top of initial_density_map, [num_bins_x, num_bins_y]. Called
/// directly (no autograd) as in Python.
torch::Tensor electric_density_map(const torch::Tensor& pos, const torch::Tensor& node_size_x_clamped,
                                   const torch::Tensor& node_size_y_clamped, const torch::Tensor& offset_x,
                                   const torch::Tensor& offset_y, const torch::Tensor& ratio,
                                   const torch::Tensor& bin_center_x, const torch::Tensor& bin_center_y,
                                   const torch::Tensor& initial_density_map, const torch::Tensor& target_density,
                                   double xl, double yl, double xh, double yh, double bin_size_x, double bin_size_y,
                                   int64_t num_movable_nodes, int64_t num_filler_nodes, int64_t padding,
                                   const torch::Tensor& padding_mask, int64_t num_bins_x, int64_t num_bins_y,
                                   int64_t num_movable_impacted_bins_x, int64_t num_movable_impacted_bins_y,
                                   int64_t num_filler_impacted_bins_x, int64_t num_filler_impacted_bins_y,
                                   int64_t deterministic_flag, const torch::Tensor& sorted_node_map);

class ElectricOverflow {
 public:
  /// target_density is the shared [1] tensor of PlaceDataCollection;
  /// routability inflation updates it in place. m2_pg_rail_density_boxes may
  /// be undefined (Python None).
  ElectricOverflow(torch::Tensor node_size_x, torch::Tensor node_size_y, torch::Tensor bin_center_x,
                   torch::Tensor bin_center_y, torch::Tensor target_density, double xl, double yl, double xh,
                   double yh, double bin_size_x, double bin_size_y, int64_t num_movable_nodes, int64_t num_terminals,
                   int64_t num_filler_nodes, int64_t padding, int64_t deterministic_flag, torch::Tensor sorted_node_map,
                   torch::Tensor movable_macro_mask = {}, int64_t num_terminal_NIs = 0,
                   double iopin_density_weight = 0.0, const torch::Tensor& m2_pg_rail_density_boxes = {},
                   double m2_pg_rail_density_weight = 1.0);
  virtual ~ElectricOverflow() = default;

  /// Recompute the members derived from node sizes and target density, and
  /// drop the fixed-cell density map so the next forward rebuilds it.
  virtual void reset();

  void compute_initial_density_map(const torch::Tensor& pos);
  torch::Tensor compute_iopin_density_map(const torch::Tensor& pos) const;

  /// (density_cost [1], max density / bin area [1])
  std::pair<torch::Tensor, torch::Tensor> forward(const torch::Tensor& pos);

  torch::Tensor node_size_x, node_size_y, bin_center_x, bin_center_y, target_density;
  double xl, yl, xh, yh, bin_size_x, bin_size_y;
  int64_t num_movable_nodes, num_terminals, num_filler_nodes, padding;
  torch::Tensor sorted_node_map, movable_macro_mask;
  int64_t num_terminal_NIs;
  double iopin_density_weight;
  torch::Tensor m2_pg_rail_density_boxes;
  double m2_pg_rail_density_weight;
  int64_t deterministic_flag;

  // derived by reset()
  torch::Tensor node_size_x_clamped, node_size_y_clamped, offset_x, offset_y, ratio;
  int64_t num_movable_macros = 0;
  int64_t num_bins_x = 0, num_bins_y = 0;
  int64_t num_movable_impacted_bins_x = 0, num_movable_impacted_bins_y = 0;
  int64_t num_filler_impacted_bins_x = 0, num_filler_impacted_bins_y = 0;
  torch::Tensor padding_mask;
  torch::Tensor initial_density_map;
  torch::Tensor m2_pg_rail_fixed_without_rail_raw_map, m2_pg_rail_combined_raw_map, m2_pg_rail_raw_delta_map;

 protected:
  torch::Tensor fixed_density_map(const torch::Tensor& pos, const torch::Tensor& node_size_x,
                                  const torch::Tensor& node_size_y, int64_t num_movable_nodes,
                                  int64_t num_terminals) const;
  bool has_m2_pg_rail_density_boxes() const {
    return m2_pg_rail_density_boxes.defined() && m2_pg_rail_density_boxes.numel() > 0;
  }
};

}  // namespace ecc_placeopt::ops
