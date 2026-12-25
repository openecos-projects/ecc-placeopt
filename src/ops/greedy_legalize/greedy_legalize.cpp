// Port of dreamplace/ops/greedy_legalize/greedy_legalize.py: GreedyLegalizeFunction and GreedyLegalize (CPU).

#include <ecc_placeopt/ops/greedy_legalize/greedy_legalize.h>

#include "utility/src/namespace.h"

DREAMPLACE_BEGIN_NAMESPACE
at::Tensor greedy_legalization_forward(at::Tensor init_pos, at::Tensor pos, at::Tensor node_size_x, at::Tensor node_size_y,
                                       at::Tensor node_weights, at::Tensor flat_region_boxes, at::Tensor flat_region_boxes_start,
                                       at::Tensor node2fence_region_map, double xl, double yl, double xh, double yh,
                                       double site_width, double row_height, int num_bins_x, int num_bins_y,
                                       int num_movable_nodes, int num_terminal_NIs, int num_filler_nodes,
                                       bool use_node_weights = false, double anchor_boost = 0.0);
DREAMPLACE_END_NAMESPACE

namespace ecc_placeopt::ops {

GreedyLegalize::GreedyLegalize(torch::Tensor node_size_x_, torch::Tensor node_size_y_, torch::Tensor node_weights_,
                               torch::Tensor flat_region_boxes_, torch::Tensor flat_region_boxes_start_,
                               torch::Tensor node2fence_region_map_, double xl_, double yl_, double xh_, double yh_,
                               double site_width_, double row_height_, int64_t num_bins_x_, int64_t num_bins_y_,
                               int64_t num_movable_nodes_, int64_t num_terminal_NIs_, int64_t num_filler_nodes_,
                               bool use_node_weights_, double anchor_boost_)
    : node_size_x(std::move(node_size_x_)),
      node_size_y(std::move(node_size_y_)),
      node_weights(std::move(node_weights_)),
      flat_region_boxes(std::move(flat_region_boxes_)),
      flat_region_boxes_start(std::move(flat_region_boxes_start_)),
      node2fence_region_map(std::move(node2fence_region_map_)),
      xl(xl_),
      yl(yl_),
      xh(xh_),
      yh(yh_),
      site_width(site_width_),
      row_height(row_height_),
      num_bins_x(num_bins_x_),
      num_bins_y(num_bins_y_),
      num_movable_nodes(num_movable_nodes_),
      num_terminal_NIs(num_terminal_NIs_),
      num_filler_nodes(num_filler_nodes_),
      use_node_weights(use_node_weights_),
      anchor_boost(anchor_boost_) {}

torch::Tensor GreedyLegalize::operator()(const torch::Tensor& init_pos, const torch::Tensor& pos) const {
  return DREAMPLACE_NAMESPACE::greedy_legalization_forward(
      init_pos.detach().view(init_pos.numel()).cpu(), pos.detach().view(pos.numel()).cpu(),
      node_size_x.cpu(), node_size_y.cpu(), node_weights.cpu(), flat_region_boxes.cpu(),
      flat_region_boxes_start.cpu(), node2fence_region_map.cpu(), xl, yl, xh, yh, site_width, row_height,
      static_cast<int>(num_bins_x), static_cast<int>(num_bins_y), static_cast<int>(num_movable_nodes),
      static_cast<int>(num_terminal_NIs), static_cast<int>(num_filler_nodes),
      use_node_weights, anchor_boost).to(pos.device());
}

}  // namespace ecc_placeopt::ops
