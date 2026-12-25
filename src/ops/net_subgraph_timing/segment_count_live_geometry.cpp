// Port of segment_count_live_geometry.py: build_live_edge_geometry.

#include <ecc_placeopt/ops/net_subgraph_timing/segment_count_live_geometry.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ecc_placeopt::ops {

LiveEdgeGeometry build_live_edge_geometry(const torch::Tensor& new_x, const torch::Tensor& new_y,
                                           const torch::Tensor& edge_parent_node_id,
                                           const torch::Tensor& edge_child_node_id,
                                           double r_unit, double c_unit, double scale_factor, double dbu,
                                           bool require_axis_aligned,
                                           bool validate_and_census) {
  if (new_x.dim() != 1 || new_y.dim() != 1 || new_x.sizes() != new_y.sizes()) {
    throw std::invalid_argument("new_x and new_y must be same-length one-dimensional tensors");
  }
  if (!new_x.is_floating_point() || !new_y.is_floating_point()) {
    throw std::invalid_argument("live topology coordinates must use a floating dtype");
  }
  if (new_x.device() != new_y.device() || new_x.scalar_type() != new_y.scalar_type()) {
    throw std::invalid_argument("new_x and new_y must share device and dtype");
  }
  auto parent = edge_parent_node_id.scalar_type() == torch::kLong && edge_parent_node_id.device() == new_x.device()
      ? edge_parent_node_id.view({-1})
      : edge_parent_node_id.to(new_x.device(), torch::kLong).view({-1});
  auto child = edge_child_node_id.scalar_type() == torch::kLong && edge_child_node_id.device() == new_x.device()
      ? edge_child_node_id.view({-1})
      : edge_child_node_id.to(new_x.device(), torch::kLong).view({-1});
  if (parent.sizes() != child.sizes()) {
    throw std::invalid_argument("edge parent and child index tensors must have equal length");
  }
  if (validate_and_census && parent.numel()) {
    const auto minimum = std::min(parent.min().item<int64_t>(), child.min().item<int64_t>());
    const auto maximum = std::max(parent.max().item<int64_t>(), child.max().item<int64_t>());
    if (minimum < 0 || maximum >= new_x.numel()) {
      throw std::out_of_range("live edge node ID is outside the coordinate domain");
    }
  }
  for (const auto& [name, value] : {std::pair{"scale_factor", scale_factor}, {"dbu", dbu},
                                    {"r_unit", r_unit}, {"c_unit", c_unit}}) {
    if (!std::isfinite(value)) throw std::invalid_argument(std::string(name) + " must be finite");
  }
  if (scale_factor <= 0 || dbu <= 0) throw std::invalid_argument("scale_factor and dbu must be positive");
  // Python creates the child gather before the parent gather. Keep that
  // order: max and min RC share coordinates, so four gather adjoints can
  // accumulate at one coordinate in the joint setup/hold objective.
  auto child_x = new_x.index_select(0, child);
  auto parent_x = new_x.index_select(0, parent);
  auto dx = child_x - parent_x;
  auto child_y = new_y.index_select(0, child);
  auto parent_y = new_y.index_select(0, parent);
  auto dy = child_y - parent_y;
  LiveEdgeGeometry::Census census{};
  if (validate_and_census || require_axis_aligned) {
    auto x_nonzero = dx != 0;
    auto y_nonzero = dy != 0;
    auto diagonal = x_nonzero & y_nonzero;
    if (require_axis_aligned && diagonal.any().item<bool>()) {
      throw std::invalid_argument("live segment topology contains a diagonal edge");
    }
    if (validate_and_census) {
      census = {parent.numel(), (x_nonzero & ~y_nonzero).sum().item<int64_t>(),
                (~x_nonzero & y_nonzero).sum().item<int64_t>(), diagonal.sum().item<int64_t>(),
                (~x_nonzero & ~y_nonzero).sum().item<int64_t>()};
    }
  }
  auto abs_x = dx.abs();
  auto abs_y = dy.abs();
  auto length = (abs_x + abs_y) / scale_factor / dbu;
  return {length, length * r_unit, length * c_unit, parent, child, "x_then_y", census};
}

}  // namespace ecc_placeopt::ops
