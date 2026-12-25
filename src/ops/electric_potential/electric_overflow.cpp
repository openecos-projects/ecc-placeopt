// Port of dreamplace/ops/electric_potential/electric_overflow.py:
// ElectricDensityMapFunction and ElectricOverflow (CPU). The matplotlib plot
// helper is debugging code and is not ported. The INFO logs of the M2 PG rail
// and I/O pin density terms are not ported yet (P3.6 logging).

#include <ecc_placeopt/ops/electric_potential/electric_overflow.h>

#include "utility/src/namespace.h"
#include <ecc_placeopt/device_dispatch.h>

#include <cmath>
#include <stdexcept>

DREAMPLACE_BEGIN_NAMESPACE
at::Tensor density_map(at::Tensor pos, at::Tensor node_size_x_clamped, at::Tensor node_size_y_clamped,
                       at::Tensor offset_x, at::Tensor offset_y, at::Tensor ratio, at::Tensor bin_center_x,
                       at::Tensor bin_center_y, at::Tensor initial_density_map, double target_density, double xl,
                       double yl, double xh, double yh, double bin_size_x, double bin_size_y, int num_movable_nodes,
                       int num_filler_nodes, int padding, int num_bins_x, int num_bins_y,
                       int num_movable_impacted_bins_x, int num_movable_impacted_bins_y,
                       int num_filler_impacted_bins_x, int num_filler_impacted_bins_y, int deterministic_flag);
at::Tensor fixed_density_map(at::Tensor pos, at::Tensor node_size_x, at::Tensor node_size_y, at::Tensor bin_center_x,
                             at::Tensor bin_center_y, double xl, double yl, double xh, double yh, double bin_size_x,
                             double bin_size_y, int num_movable_nodes, int num_terminals, int num_bins_x,
                             int num_bins_y, int num_fixed_impacted_bins_x, int num_fixed_impacted_bins_y,
                             int deterministic_flag);
DREAMPLACE_END_NAMESPACE
#if ECC_PLACEOPT_HAS_CUDA
namespace DreamPlaceCuda {
at::Tensor density_map(at::Tensor pos, at::Tensor node_size_x_clamped, at::Tensor node_size_y_clamped,
                       at::Tensor offset_x, at::Tensor offset_y, at::Tensor ratio, at::Tensor bin_center_x,
                       at::Tensor bin_center_y, at::Tensor initial_density_map, double target_density, double xl,
                       double yl, double xh, double yh, double bin_size_x, double bin_size_y, int num_movable_nodes,
                       int num_filler_nodes, int padding, int num_bins_x, int num_bins_y,
                       int num_movable_impacted_bins_x, int num_movable_impacted_bins_y,
                       int num_filler_impacted_bins_x, int num_filler_impacted_bins_y, int deterministic_flag, at::Tensor sorted_node_map);
at::Tensor fixed_density_map(at::Tensor pos, at::Tensor node_size_x, at::Tensor node_size_y, at::Tensor bin_center_x,
                             at::Tensor bin_center_y, double xl, double yl, double xh, double yh, double bin_size_x,
                             double bin_size_y, int num_movable_nodes, int num_terminals, int num_bins_x,
                             int num_bins_y, int num_fixed_impacted_bins_x, int num_fixed_impacted_bins_y,
                             int deterministic_flag);
}
#endif

namespace ecc_placeopt::ops {

namespace {

/// int(tensor): truncation of a 0-dim tensor value.
int64_t to_int(const torch::Tensor& value) { return static_cast<int64_t>(value.item<double>()); }

/// _normalize_m2_pg_rail_density_boxes
torch::Tensor normalize_m2_pg_rail_density_boxes(const torch::Tensor& boxes, const torch::Tensor& like) {
  if (!boxes.defined()) return {};
  auto out = boxes.to(like.options());
  if (out.numel() == 0) return out.reshape({0, 4}).contiguous();
  if (out.dim() != 2 || out.size(1) != 4) {
    throw std::invalid_argument("m2_pg_rail_density_boxes must have shape [N, 4]");
  }
  if (torch::any(out.select(1, 2) <= out.select(1, 0)).item<bool>()
      || torch::any(out.select(1, 3) <= out.select(1, 1)).item<bool>()) {
    throw std::invalid_argument(
        "m2_pg_rail_density_boxes must contain positive-width and positive-height [xl, yl, xh, yh] rectangles");
  }
  return out.contiguous();
}

/// _normalize_m2_pg_rail_density_weight (float() of a C++ double cannot fail)
double normalize_m2_pg_rail_density_weight(double weight) {
  if (!std::isfinite(weight)) throw std::invalid_argument("m2_pg_rail_density_weight must be finite");
  if (weight < 0) throw std::invalid_argument("m2_pg_rail_density_weight must be non-negative");
  return weight;
}

}  // namespace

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
                                   int64_t deterministic_flag, const torch::Tensor& sorted_node_map) {
  // The pybind double argument takes float(target_density).
  const double target = target_density.item<double>();
  torch::Tensor output;
#if ECC_PLACEOPT_HAS_CUDA
  if (pos.is_cuda()) {
    auto sorted = sorted_node_map.defined() ? sorted_node_map
        : torch::argsort(node_size_x_clamped.slice(0, 0, num_movable_nodes)).to(torch::kInt32);
    output = DreamPlaceCuda::density_map(
      pos.detach().view(pos.numel()), node_size_x_clamped, node_size_y_clamped, offset_x, offset_y, ratio,
      bin_center_x, bin_center_y, initial_density_map, target, xl, yl, xh, yh, bin_size_x, bin_size_y,
      static_cast<int>(num_movable_nodes), static_cast<int>(num_filler_nodes), static_cast<int>(padding),
      static_cast<int>(num_bins_x), static_cast<int>(num_bins_y), static_cast<int>(num_movable_impacted_bins_x),
      static_cast<int>(num_movable_impacted_bins_y), static_cast<int>(num_filler_impacted_bins_x),
      static_cast<int>(num_filler_impacted_bins_y), static_cast<int>(deterministic_flag), sorted);
  } else
#endif
  {
    output = DREAMPLACE_NAMESPACE::density_map(
      pos.detach().view(pos.numel()), node_size_x_clamped, node_size_y_clamped, offset_x, offset_y, ratio,
      bin_center_x, bin_center_y, initial_density_map, target, xl, yl, xh, yh, bin_size_x, bin_size_y,
      static_cast<int>(num_movable_nodes), static_cast<int>(num_filler_nodes), static_cast<int>(padding),
      static_cast<int>(num_bins_x), static_cast<int>(num_bins_y), static_cast<int>(num_movable_impacted_bins_x),
      static_cast<int>(num_movable_impacted_bins_y), static_cast<int>(num_filler_impacted_bins_x),
      static_cast<int>(num_filler_impacted_bins_y), static_cast<int>(deterministic_flag));
  }

  auto density_map = output.view({num_bins_x, num_bins_y});
  // set padding density
  if (padding > 0) {
    density_map.masked_fill_(padding_mask, target_density * bin_size_x * bin_size_y);
  }
  return density_map;
}

ElectricOverflow::ElectricOverflow(torch::Tensor node_size_x_, torch::Tensor node_size_y_,
                                   torch::Tensor bin_center_x_, torch::Tensor bin_center_y_,
                                   torch::Tensor target_density_, double xl_, double yl_, double xh_, double yh_,
                                   double bin_size_x_, double bin_size_y_, int64_t num_movable_nodes_,
                                   int64_t num_terminals_, int64_t num_filler_nodes_, int64_t padding_,
                                   int64_t deterministic_flag_, torch::Tensor sorted_node_map_,
                                   torch::Tensor movable_macro_mask_, int64_t num_terminal_NIs_,
                                   double iopin_density_weight_, const torch::Tensor& m2_pg_rail_density_boxes_,
                                   double m2_pg_rail_density_weight_)
    : node_size_x(std::move(node_size_x_)),
      node_size_y(std::move(node_size_y_)),
      bin_center_x(std::move(bin_center_x_)),
      bin_center_y(std::move(bin_center_y_)),
      target_density(std::move(target_density_)),
      xl(xl_),
      yl(yl_),
      xh(xh_),
      yh(yh_),
      bin_size_x(bin_size_x_),
      bin_size_y(bin_size_y_),
      num_movable_nodes(num_movable_nodes_),
      num_terminals(num_terminals_),
      num_filler_nodes(num_filler_nodes_),
      padding(padding_),
      sorted_node_map(std::move(sorted_node_map_)),
      movable_macro_mask(std::move(movable_macro_mask_)),
      num_terminal_NIs(num_terminal_NIs_),
      iopin_density_weight(iopin_density_weight_),
      m2_pg_rail_density_boxes(normalize_m2_pg_rail_density_boxes(m2_pg_rail_density_boxes_, node_size_x)),
      m2_pg_rail_density_weight(normalize_m2_pg_rail_density_weight(m2_pg_rail_density_weight_)),
      deterministic_flag(deterministic_flag_) {
  ElectricOverflow::reset();
}

void ElectricOverflow::reset() {
  torch::NoGradGuard no_grad;
  // Node sizes and target density can change after routability-driven
  // inflation.  The fixed-cell density map depends on both, so it must
  // be rebuilt on the next forward pass instead of reusing the old map.
  initial_density_map.reset();
  const double sqrt2 = std::sqrt(2.0);
  // clamped means stretch a cell to bin size
  // clamped = max(bin_size*sqrt2, node_size)
  // offset means half of the stretch size
  // ratio means the original area over the stretched area
  node_size_x_clamped = node_size_x.clamp_min(bin_size_x * sqrt2);
  offset_x = (node_size_x - node_size_x_clamped).mul(0.5);
  node_size_y_clamped = node_size_y.clamp_min(bin_size_y * sqrt2);
  offset_y = (node_size_y - node_size_y_clamped).mul(0.5);
  auto node_areas = node_size_x * node_size_y;
  ratio = node_areas / (node_size_x_clamped * node_size_y_clamped);

  // detect movable macros and scale down the density to avoid halos
  // the definition of movable macros should be different according to algorithms
  num_movable_macros = 0;
  if ((target_density < 1).item<bool>() && movable_macro_mask.defined()) {
    num_movable_macros = movable_macro_mask.sum().item<int64_t>();
    ratio.slice(0, 0, num_movable_nodes).index_put_({movable_macro_mask}, target_density);
  }

  // compute maximum impacted bins
  num_bins_x = static_cast<int64_t>(std::nearbyint((xh - xl) / bin_size_x));
  num_bins_y = static_cast<int64_t>(std::nearbyint((yh - yl) / bin_size_y));
  if (num_movable_nodes) {
    num_movable_impacted_bins_x =
        to_int(((node_size_x.slice(0, 0, num_movable_nodes).max() + 2 * sqrt2 * bin_size_x) / bin_size_x)
                   .ceil()
                   .clamp_max(num_bins_x));
    num_movable_impacted_bins_y =
        to_int(((node_size_y.slice(0, 0, num_movable_nodes).max() + 2 * sqrt2 * bin_size_y) / bin_size_y)
                   .ceil()
                   .clamp_max(num_bins_y));
  } else {
    num_movable_impacted_bins_x = 0;
    num_movable_impacted_bins_y = 0;
  }
  if (num_filler_nodes) {
    const int64_t n = node_size_x.size(0);
    num_filler_impacted_bins_x =
        to_int(((node_size_x.slice(0, n - num_filler_nodes).max() + 2 * sqrt2 * bin_size_x) / bin_size_x)
                   .ceil()
                   .clamp_max(num_bins_x));
    num_filler_impacted_bins_y =
        to_int(((node_size_y.slice(0, n - num_filler_nodes).max() + 2 * sqrt2 * bin_size_y) / bin_size_y)
                   .ceil()
                   .clamp_max(num_bins_y));
  } else {
    num_filler_impacted_bins_x = 0;
    num_filler_impacted_bins_y = 0;
  }
  const auto mask_options = torch::TensorOptions().dtype(torch::kUInt8).device(node_size_x.device());
  if (padding > 0) {
    padding_mask = torch::ones({num_bins_x, num_bins_y}, mask_options);
    padding_mask.slice(0, padding, num_bins_x - padding).slice(1, padding, num_bins_y - padding).fill_(0);
  } else {
    padding_mask = torch::zeros({num_bins_x, num_bins_y}, mask_options);
  }
  // initial density_map due to fixed cells
  initial_density_map.reset();
  m2_pg_rail_fixed_without_rail_raw_map.reset();
  m2_pg_rail_combined_raw_map.reset();
  m2_pg_rail_raw_delta_map.reset();
}

torch::Tensor ElectricOverflow::fixed_density_map(const torch::Tensor& pos, const torch::Tensor& sizes_x,
                                                  const torch::Tensor& sizes_y, int64_t movable,
                                                  int64_t terminals) const {
  int64_t num_fixed_impacted_bins_x = 0;
  int64_t num_fixed_impacted_bins_y = 0;
  if (terminals != 0) {
    const auto max_size_x = sizes_x.slice(0, movable, movable + terminals).max();
    const auto max_size_y = sizes_y.slice(0, movable, movable + terminals).max();
    num_fixed_impacted_bins_x = to_int(((max_size_x + bin_size_x) / bin_size_x).ceil().clamp_max(num_bins_x));
    num_fixed_impacted_bins_y = to_int(((max_size_y + bin_size_y) / bin_size_y).ceil().clamp_max(num_bins_y));
  }
  return ECC_PLACEOPT_DISPATCH(pos, fixed_density_map,
      pos.detach(), sizes_x, sizes_y, bin_center_x, bin_center_y, xl, yl, xh, yh, bin_size_x, bin_size_y,
      static_cast<int>(movable), static_cast<int>(terminals), static_cast<int>(num_bins_x),
      static_cast<int>(num_bins_y), static_cast<int>(num_fixed_impacted_bins_x),
      static_cast<int>(num_fixed_impacted_bins_y), static_cast<int>(deterministic_flag));
}

torch::Tensor ElectricOverflow::compute_iopin_density_map(const torch::Tensor& pos) const {
  const int64_t num_nodes = pos.numel() / 2;
  const int64_t iopin_start = num_movable_nodes + num_terminals;
  const int64_t iopin_end = iopin_start + num_terminal_NIs;
  auto packed_pos = torch::cat({pos.slice(0, iopin_start, iopin_end),
                                pos.slice(0, num_nodes + iopin_start, num_nodes + iopin_end)})
                        .contiguous();
  auto packed_node_size_x = node_size_x.slice(0, iopin_start, iopin_end).contiguous();
  auto packed_node_size_y = node_size_y.slice(0, iopin_start, iopin_end).contiguous();
  return fixed_density_map(packed_pos, packed_node_size_x, packed_node_size_y, 0, num_terminal_NIs);
}

void ElectricOverflow::compute_initial_density_map(const torch::Tensor& pos) {
  torch::NoGradGuard no_grad;
  auto fixed_without_rail_raw_map = fixed_density_map(pos, node_size_x, node_size_y, num_movable_nodes, num_terminals);
  m2_pg_rail_fixed_without_rail_raw_map = fixed_without_rail_raw_map.clone();
  const bool use_rails = has_m2_pg_rail_density_boxes() && m2_pg_rail_density_weight > 0;
  torch::Tensor combined_raw_map;
  if (use_rails) {
    // _pack_combined_fixed_density_terms
    const auto& rail_boxes = m2_pg_rail_density_boxes;
    const int64_t num_nodes = pos.numel() / 2;
    const int64_t fixed_beg = num_movable_nodes;
    const int64_t fixed_end = num_movable_nodes + num_terminals;
    auto packed_pos = torch::cat({pos.slice(0, fixed_beg, fixed_end), rail_boxes.select(1, 0),
                                  pos.slice(0, num_nodes + fixed_beg, num_nodes + fixed_end), rail_boxes.select(1, 1)})
                          .contiguous();
    auto packed_node_size_x =
        torch::cat({node_size_x.slice(0, fixed_beg, fixed_end), rail_boxes.select(1, 2) - rail_boxes.select(1, 0)})
            .contiguous();
    auto packed_node_size_y =
        torch::cat({node_size_y.slice(0, fixed_beg, fixed_end), rail_boxes.select(1, 3) - rail_boxes.select(1, 1)})
            .contiguous();
    combined_raw_map =
        fixed_density_map(packed_pos, packed_node_size_x, packed_node_size_y, 0, num_terminals + rail_boxes.size(0));
  } else {
    combined_raw_map = fixed_without_rail_raw_map;
  }
  m2_pg_rail_combined_raw_map = combined_raw_map.clone();
  m2_pg_rail_raw_delta_map = (combined_raw_map - fixed_without_rail_raw_map).clone();
  if (m2_pg_rail_density_weight == 1.0) {
    initial_density_map = combined_raw_map.clone();
  } else if (m2_pg_rail_density_weight > 0) {
    initial_density_map = fixed_without_rail_raw_map.add(m2_pg_rail_raw_delta_map, m2_pg_rail_density_weight);
  } else {
    initial_density_map = fixed_without_rail_raw_map.clone();
  }
  // scale density of fixed macros
  initial_density_map.mul_(target_density);
  if (iopin_density_weight > 0 && num_terminal_NIs > 0) {
    initial_density_map.add_(compute_iopin_density_map(pos), iopin_density_weight);
  }
}

std::pair<torch::Tensor, torch::Tensor> ElectricOverflow::forward(const torch::Tensor& pos) {
  if (!initial_density_map.defined()) compute_initial_density_map(pos);

  auto density_map = electric_density_map(
      pos, node_size_x_clamped, node_size_y_clamped, offset_x, offset_y, ratio, bin_center_x, bin_center_y,
      initial_density_map, target_density, xl, yl, xh, yh, bin_size_x, bin_size_y, num_movable_nodes,
      num_filler_nodes, padding, padding_mask, num_bins_x, num_bins_y, num_movable_impacted_bins_x,
      num_movable_impacted_bins_y, num_filler_impacted_bins_x, num_filler_impacted_bins_y, deterministic_flag,
      sorted_node_map);
  const double bin_area = bin_size_x * bin_size_y;
  auto density_cost = (density_map - target_density * bin_area).clamp_min_(0.0).sum().unsqueeze(0);
  return {density_cost, density_map.max().unsqueeze(0) / bin_area};
}

}  // namespace ecc_placeopt::ops
