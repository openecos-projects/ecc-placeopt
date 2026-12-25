// Port of dreamplace/ops/legality_check/legality_check.py: LegalityCheck (CPU).

#include <ecc_placeopt/ops/legality_check/legality_check.h>

#include "utility/src/namespace.h"

DREAMPLACE_BEGIN_NAMESPACE
bool legality_check_forward(at::Tensor pos, at::Tensor node_size_x, at::Tensor node_size_y,
                            at::Tensor flat_region_boxes, at::Tensor flat_region_boxes_start,
                            at::Tensor node2fence_region_map, double xl, double yl, double xh, double yh,
                            double site_width, double row_height, double scale_factor, const int num_fixed_nodes,
                            const int num_movable_nodes);
DREAMPLACE_END_NAMESPACE

namespace ecc_placeopt::ops {

LegalityCheck::LegalityCheck(torch::Tensor node_size_x_, torch::Tensor node_size_y_, torch::Tensor flat_region_boxes_,
                             torch::Tensor flat_region_boxes_start_, torch::Tensor node2fence_region_map_,
                             const FloorplanInfo& fp_info_, int64_t num_terminals_, int64_t num_movable_nodes_)
    : node_size_x(std::move(node_size_x_)),
      node_size_y(std::move(node_size_y_)),
      flat_region_boxes(std::move(flat_region_boxes_)),
      flat_region_boxes_start(std::move(flat_region_boxes_start_)),
      node2fence_region_map(std::move(node2fence_region_map_)),
      fp_info(fp_info_),
      num_terminals(num_terminals_),
      num_movable_nodes(num_movable_nodes_) {}

bool LegalityCheck::forward(const torch::Tensor& pos) const {
  return DREAMPLACE_NAMESPACE::legality_check_forward(
      pos.detach().cpu(), node_size_x.cpu(), node_size_y.cpu(), flat_region_boxes.cpu(),
      flat_region_boxes_start.cpu(), node2fence_region_map.cpu(),
      fp_info.xl, fp_info.yl, fp_info.xh, fp_info.yh, fp_info.site_width, fp_info.row_height, fp_info.scale_factor,
      static_cast<int>(num_terminals), static_cast<int>(num_movable_nodes));
}

}  // namespace ecc_placeopt::ops
