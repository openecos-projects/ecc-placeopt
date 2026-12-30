#include <ecc_placeopt/runtime_profile.h>
// Port of ops/adjust_node_area/adjust_node_area.py (AdjustNodeArea.__init__,
// _scale_filler_nodes, forward without modularity maps and plots;
// ComputeNodeAreaFromRouteMap/PinMap) over the adjust_node_area_cpp and
// update_pin_offset_cpp kernels.

#include <ecc_placeopt/ops/adjust_node_area/adjust_node_area.h>

#include "utility/src/namespace.h"
#include <ecc_placeopt/device_dispatch.h>

#include <cmath>
#include <iostream>
#include <stdexcept>

DREAMPLACE_BEGIN_NAMESPACE
at::Tensor adjust_node_area_forward(at::Tensor pos, at::Tensor node_size_x, at::Tensor node_size_y,
                                    at::Tensor routing_utilization_map, double bin_size_x, double bin_size_y, double xl,
                                    double yl, double xh, double yh, int num_movable_nodes, int num_bins_x, int num_bins_y);
at::Tensor adjust_node_area_forward_average_multiplier(
    at::Tensor pos, at::Tensor node_size_x, at::Tensor node_size_y, at::Tensor routing_utilization_map,
    double bin_size_x, double bin_size_y, double xl, double yl, double xh, double yh,
    int num_movable_nodes, int num_bins_x, int num_bins_y);
void update_pin_offset_forward(at::Tensor node_size_x, at::Tensor node_size_y, at::Tensor flat_node2pin_start_map,
                               at::Tensor flat_node2pin_map, at::Tensor node_ratios, int num_movable_nodes,
                               at::Tensor pin_offset_x, at::Tensor pin_offset_y);
DREAMPLACE_END_NAMESPACE
#if ECC_PLACEOPT_HAS_CUDA
namespace DreamPlaceCuda {
at::Tensor adjust_node_area_forward(at::Tensor pos, at::Tensor node_size_x, at::Tensor node_size_y,
                                    at::Tensor routing_utilization_map, double bin_size_x, double bin_size_y, double xl,
                                    double yl, double xh, double yh, int num_movable_nodes, int num_bins_x, int num_bins_y);
at::Tensor adjust_node_area_forward_average_multiplier(
    at::Tensor pos, at::Tensor node_size_x, at::Tensor node_size_y, at::Tensor routing_utilization_map,
    double bin_size_x, double bin_size_y, double xl, double yl, double xh, double yh,
    int num_movable_nodes, int num_bins_x, int num_bins_y);
void update_pin_offset_forward(at::Tensor node_size_x, at::Tensor node_size_y, at::Tensor flat_node2pin_start_map,
                               at::Tensor flat_node2pin_map, at::Tensor node_ratios, int num_movable_nodes,
                               at::Tensor pin_offset_x, at::Tensor pin_offset_y);
}
#endif

namespace ecc_placeopt::ops {

namespace {

/// ComputeNodeAreaFromRouteMap.forward (the pin variant only differs in bins)
torch::Tensor compute_node_area(const AdjustNodeArea::Options& o, const torch::Tensor& pos, const torch::Tensor& node_size_x,
                                const torch::Tensor& node_size_y, const torch::Tensor& map, int64_t bins_x, int64_t bins_y) {
  return ECC_PLACEOPT_DISPATCH(pos, adjust_node_area_forward, pos, node_size_x, node_size_y, map.to(pos.options()).contiguous(),
                               (o.xh - o.xl) / bins_x, (o.yh - o.yl) / bins_y, o.xl, o.yl, o.xh, o.yh,
                               static_cast<int>(o.num_movable_nodes), static_cast<int>(bins_x), static_cast<int>(bins_y));
}

torch::Tensor compute_node_area_average_multiplier(const AdjustNodeArea::Options& o, const torch::Tensor& pos,
                                                   const torch::Tensor& node_size_x, const torch::Tensor& node_size_y,
                                                   const torch::Tensor& map, int64_t bins_x, int64_t bins_y) {
  return ECC_PLACEOPT_DISPATCH(pos, adjust_node_area_forward_average_multiplier, pos.contiguous(),
                               node_size_x.contiguous(), node_size_y.contiguous(), map.to(pos.options()).contiguous(),
                               (o.xh - o.xl) / bins_x, (o.yh - o.yl) / bins_y, o.xl, o.yl, o.xh, o.yh,
                               static_cast<int>(o.num_movable_nodes), static_cast<int>(bins_x), static_cast<int>(bins_y));
}

/// _scale_filler_nodes
void scale_filler_nodes(torch::Tensor& pos, torch::Tensor size_x, torch::Tensor size_y, const torch::Tensor& area_ratio) {
  const int64_t count = size_x.numel();
  if (!count) return;
  auto linear = torch::clamp(area_ratio, 0.0, 1.0).sqrt();
  if (torch::isclose(linear, torch::ones_like(linear)).item<bool>()) return;
  const int64_t num_nodes = pos.numel() / 2, begin = num_nodes - count;
  auto p = pos.detach();
  p.slice(0, begin, num_nodes).add_(size_x * 0.5);
  p.slice(0, num_nodes + begin, num_nodes * 2).add_(size_y * 0.5);
  size_x.mul_(linear);
  size_y.mul_(linear);
  p.slice(0, begin, num_nodes).sub_(size_x * 0.5);
  p.slice(0, num_nodes + begin, num_nodes * 2).sub_(size_y * 0.5);
}

}  // namespace

AdjustNodeArea::AdjustNodeArea(Options o) : options(std::move(o)) {
  if (!std::isfinite(options.inflation_area_budget_ratio) || options.inflation_area_budget_ratio < 0) {
    throw std::invalid_argument("inflation_area_budget_ratio must be finite and non-negative");
  }
  const auto& mode = options.inflation_filler_consumption_mode;
  if (mode != "filler_first" && mode != "proportional" && mode != "capacity_only") {
    throw std::invalid_argument("inflation_filler_consumption_mode must be one of: filler_first, proportional, capacity_only");
  }
}

torch::Tensor AdjustNodeArea::compute_average_multiplier(const torch::Tensor& pos, const torch::Tensor& node_size_x,
                                                         const torch::Tensor& node_size_y,
                                                         const torch::Tensor& utilization_map) const {
  return compute_node_area_average_multiplier(options, pos, node_size_x, node_size_y, utilization_map,
                                              options.route_num_bins_x, options.route_num_bins_y);
}

std::tuple<bool, bool, bool> AdjustNodeArea::forward(torch::Tensor pos, torch::Tensor node_size_x, torch::Tensor node_size_y,
                                                     torch::Tensor pin_offset_x, torch::Tensor pin_offset_y,
                                                     torch::Tensor target_density, const torch::Tensor& route_map,
                                                     const torch::Tensor& pin_map, std::optional<double> fixed_target_area,
                                                     const torch::Tensor& node_inflation_scale,
                                                     const torch::Tensor& original_node_area,
                                                     const torch::Tensor& ref_node_size_x,
                                                     const torch::Tensor& ref_node_size_y) const {
  ECC_PLACEOPT_PROFILE_SCOPE("routability.inflation");
  torch::NoGradGuard no_grad;
  const auto& o = options;
  bool adjust_route = route_map.defined(), adjust_pin = pin_map.defined();
  if (!adjust_route && !adjust_pin) return {false, false, false};
  const int64_t nm = o.num_movable_nodes;
  auto sx = node_size_x.slice(0, 0, nm), sy = node_size_y.slice(0, 0, nm);
  auto old_sx = sx.clone(), old_sy = sy.clone();
  auto old_area = sx * sy;
  auto old_area_sum = old_area.sum();
  auto old_combined = old_area_sum + o.virtual_cell_area;
  auto fsx = o.num_filler_nodes > 0 ? node_size_x.slice(0, -o.num_filler_nodes) : node_size_x.slice(0, 0, 0);
  auto fsy = o.num_filler_nodes > 0 ? node_size_y.slice(0, -o.num_filler_nodes) : node_size_y.slice(0, 0, 0);
  auto old_filler = (fsx * fsy).sum();
  std::optional<torch::Tensor> fixed_target;
  if (fixed_target_area) fixed_target = old_area_sum.new_full({}, std::max(0.0, std::min(*fixed_target_area, o.total_place_area)));

  torch::Tensor route_opt, pin_opt;
  if (adjust_route) {
    auto effective = route_map.pow(o.route_opt_adjust_exponent).clamp(1.0 / o.max_route_opt_adjust_rate, o.max_route_opt_adjust_rate);
    if (o.use_overlap_average_reference) {
      // Sample congestion with physical cell footprints recentered at live
      // cell centers + overlap averaging so cells do not dilate single-bin
      // spikes or snowball their sampling footprint across inflation rounds.
      torch::Tensor ref_w, ref_h;
      if (ref_node_size_x.defined() && ref_node_size_y.defined()
          && ref_node_size_x.numel() >= nm && ref_node_size_y.numel() >= nm) {
        ref_w = ref_node_size_x.slice(0, 0, nm).to(pos.options()).contiguous();
        ref_h = ref_node_size_y.slice(0, 0, nm).to(pos.options()).contiguous();
      } else if (o.original_node_size_x.defined() && o.original_node_size_y.defined()
                 && o.original_node_size_x.numel() >= nm && o.original_node_size_y.numel() >= nm) {
        ref_w = o.original_node_size_x.slice(0, 0, nm).to(pos.options()).contiguous();
        ref_h = o.original_node_size_y.slice(0, 0, nm).to(pos.options()).contiguous();
      } else {
        ref_w = sx.contiguous();
        ref_h = sy.contiguous();
      }
      const int64_t num_nodes = pos.numel() / 2;
      auto ref_pos = pos.clone();
      ref_pos.slice(0, 0, nm).copy_(pos.slice(0, 0, nm) + 0.5 * (sx - ref_w));
      ref_pos.slice(0, num_nodes, num_nodes + nm).copy_(
          pos.slice(0, num_nodes, num_nodes + nm) + 0.5 * (sy - ref_h));
      auto mean_mult = compute_node_area_average_multiplier(
          o, ref_pos, ref_w, ref_h, effective, o.route_num_bins_x, o.route_num_bins_y);
      route_opt = old_area * mean_mult;
    } else {
      route_opt = compute_node_area(o, pos, node_size_x, node_size_y, effective, o.route_num_bins_x, o.route_num_bins_y);
    }
  }
  if (adjust_pin) {
    pin_opt = compute_node_area(o, pos, node_size_x, node_size_y,
                                pin_map.clamp(1.0 / o.max_pin_opt_adjust_rate, o.max_pin_opt_adjust_rate), o.pin_num_bins_x,
                                o.pin_num_bins_y);
  }
  torch::Tensor increment = adjust_route && adjust_pin ? torch::relu(torch::max(route_opt, pin_opt) - old_area)
                            : adjust_route              ? torch::relu(route_opt - old_area)
                                                        : torch::relu(pin_opt - old_area);
  if (node_inflation_scale.defined() && node_inflation_scale.numel() >= nm) {
    increment = increment * node_inflation_scale.slice(0, 0, nm).to(increment.options()).clamp(0.0, 1.0);
  }
  auto increment_sum = increment.sum();
  const auto opts = old_area_sum.options();
  const double old_comb_val = std::max(old_combined.item<double>(), 1.0);
  // Keep a small physical headroom (1.2%) below 100% placeable area so inflated
  // cells and subsequent S5B1 buffer insertions never exceed die capacity.
  const double safe_remaining_val = std::max(0.0, 0.988 * o.total_place_area - old_comb_val);
  double ws_budget_val = o.inflation_area_budget_ratio * o.total_whitespace_area;
  // High-density designs (util >= 88%, whitespace < 12%) otherwise suffer a
  // structural contradiction where 0.1 * whitespace < area_adjust_stop_ratio (1%),
  // causing round-1 inflation abort with zero congestion relief.
  if (o.total_place_area > 0.0 && (o.total_whitespace_area / o.total_place_area) < 0.12
      && safe_remaining_val > 0.0) {
    ws_budget_val = std::max(ws_budget_val, 0.25 * safe_remaining_val);
  }
  const double budget_val = std::min(ws_budget_val, safe_remaining_val);
  const double inc_sum_val = increment_sum.item<double>();
  const double scale = inc_sum_val <= 0.0 ? 0.0 : (budget_val / inc_sum_val);
  torch::Tensor new_area;
  double applied_inc_val = 0.0;
  if (scale <= 0.0) {
    new_area = old_area.clone();
    increment_sum = torch::zeros_like(increment_sum);
  } else if (scale >= 1.0) {
    new_area = old_area + increment;
    applied_inc_val = inc_sum_val;
  } else {
    new_area = old_area + increment * scale;
    increment_sum = increment_sum * scale;
    applied_inc_val = budget_val;
  }

  // Constant-area cold-to-hot virtual redistribution when whitespace is nearly
  // exhausted (e.g. util >= 95% or late inflation rounds with residual demand):
  // gently deflate previously inflated cold cells down toward their physical
  // LEF footprint (never below original_node_area or 0.85 * old_area) and
  // transfer that exact surplus virtual area to hot cells without exceeding
  // the 0.988 * placeable_area cap.
  torch::Tensor orig_area;
  if (original_node_area.defined() && original_node_area.numel() >= nm) {
    orig_area = original_node_area.slice(0, 0, nm).to(old_area.options());
  } else if (o.original_node_area.defined() && o.original_node_area.numel() >= nm) {
    orig_area = o.original_node_area.slice(0, 0, nm).to(old_area.options());
  } else {
    orig_area = old_area;
  }
  double redist_val = 0.0;
  const double raw_inc_ratio = inc_sum_val / old_comb_val;
  const double remaining_inc_val = std::max(0.0, inc_sum_val - applied_inc_val);
  if (adjust_route && route_opt.defined() && remaining_inc_val > 1e-6 &&
      raw_inc_ratio > o.route_area_adjust_stop_ratio &&
      (budget_val / old_comb_val) < 0.015) {
    auto area_floor = torch::maximum(orig_area, old_area * 0.85);
    auto deflate_cap = torch::relu(old_area - torch::maximum(route_opt, area_floor));
    if (adjust_pin) {
      deflate_cap = deflate_cap * (increment <= 0).to(deflate_cap.options());
    }
    const double deflate_cap_sum = deflate_cap.sum().item<double>();
    const double max_redist = 0.025 * old_comb_val;
    redist_val = std::min({remaining_inc_val, deflate_cap_sum, max_redist});
    if (redist_val > 0.001 * old_comb_val && deflate_cap_sum > 1e-9 && inc_sum_val > 1e-9) {
      const double hot_add_scale = redist_val / inc_sum_val;
      const double cold_sub_scale = redist_val / deflate_cap_sum;
      new_area = new_area + increment * hot_add_scale - deflate_cap * cold_sub_scale;
      new_area = torch::maximum(new_area, torch::minimum(old_area, orig_area));
      std::clog << "[INFLATION-REDIST] cold_to_hot=" << redist_val
                << " (" << (100.0 * redist_val / old_comb_val) << "% movable)"
                << " raw_inc_ratio=" << raw_inc_ratio
                << " ws_budget_ratio=" << (budget_val / old_comb_val) << "\n";
    } else {
      redist_val = 0.0;
    }
  }

  auto new_area_sum = new_area.sum();
  const double effective_inc_val = applied_inc_val + redist_val;
  const double effective_inc_ratio = effective_inc_val / old_comb_val;
  const double max_possible_ratio = budget_val / old_comb_val;
  const double effective_stop_ratio =
      (max_possible_ratio > 0.0 && max_possible_ratio < o.area_adjust_stop_ratio * 2.0)
          ? std::min(o.area_adjust_stop_ratio, std::max(0.001, 0.20 * max_possible_ratio))
          : o.area_adjust_stop_ratio;
  std::clog << "area_increment = " << increment_sum.item<double>() << ", area_increment / movable = "
            << (applied_inc_val / old_comb_val) << ", effective_ratio = " << effective_inc_ratio
            << ", area_adjust_stop_ratio = " << effective_stop_ratio
            << " (base=" << o.area_adjust_stop_ratio << ", max_possible=" << max_possible_ratio
            << ", redist=" << redist_val << ")\n";
  if (adjust_route) {
    auto ratio = torch::relu(route_opt - old_area).sum() / old_combined;
    adjust_route = ratio.item<double>() > o.route_area_adjust_stop_ratio;
    std::clog << "route_area_increment_ratio = " << ratio.item<double>() << ", route_area_adjust_stop_ratio = "
              << o.route_area_adjust_stop_ratio << "\n";
  }
  if (adjust_pin) {
    auto ratio = torch::relu(pin_opt - old_area).sum() / old_combined;
    adjust_pin = ratio.item<double>() > o.pin_area_adjust_stop_ratio;
  }
  const bool adjust_area = (effective_inc_ratio > effective_stop_ratio || redist_val > 0.0) &&
                           (adjust_route || adjust_pin);
  if (!adjust_area) return {adjust_area, adjust_route, adjust_pin};

  auto remaining_budget = torch::scalar_tensor(o.total_place_area, opts) - old_combined;

  const int64_t num_nodes = pos.numel() / 2;
  auto ratio = torch::where(old_area > 0.0, new_area / old_area.clamp_min(1e-12), torch::ones_like(old_area));
  ratio.sqrt_();
  auto p = pos.detach();
  p.slice(0, 0, nm).add_(sx * 0.5);
  p.slice(0, num_nodes, num_nodes + nm).add_(sy * 0.5);
  sx.mul_(ratio);
  sy.mul_(ratio);
  p.slice(0, 0, nm).sub_(sx * 0.5);
  p.slice(0, num_nodes, num_nodes + nm).sub_(sy * 0.5);

  auto new_filler = old_filler;
  if (o.num_filler_nodes > 0 && (old_filler > 0).item<bool>()) {
    auto target_total = old_area_sum + old_filler;
    if (fixed_target) target_total = torch::minimum(target_total, *fixed_target);
    auto max_filler = torch::clamp_min(torch::scalar_tensor(o.total_place_area, opts) - new_area_sum - o.virtual_cell_area, 0.0);
    if (o.inflation_filler_consumption_mode == "filler_first") {
      new_filler = torch::clamp_min(target_total - new_area_sum, 0.0);
    } else if (o.inflation_filler_consumption_mode == "proportional") {
      auto old_whitespace = torch::clamp_min(remaining_budget, 0.0);
      auto consumption = torch::clamp(increment_sum / torch::clamp_min(old_whitespace, 1e-12), 0.0, 1.0);
      new_filler = old_filler * (1.0 - consumption);
    }
    new_filler = torch::minimum(new_filler, max_filler);
    scale_filler_nodes(pos, fsx, fsy, new_filler / old_filler);
  }
  // Inflation keeps density headroom; raise the target only if area needs it.
  target_density.copy_(torch::maximum(target_density, (new_area_sum + o.virtual_cell_area + new_filler) / o.total_place_area));
  std::clog << "new target_density " << target_density.item<double>() << "\n";
  // update_pin_offset requires node_size before adjustment
  ECC_PLACEOPT_DISPATCH(pos, update_pin_offset_forward,old_sx, old_sy, o.flat_node2pin_start_map, o.flat_node2pin_map, ratio,
                                                   static_cast<int>(nm), pin_offset_x, pin_offset_y);
  return {adjust_area, adjust_route, adjust_pin};
}

}  // namespace ecc_placeopt::ops
