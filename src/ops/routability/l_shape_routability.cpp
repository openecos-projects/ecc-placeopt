// Port of the CPU discrete/translation L-shape routability objective:
//   ops/routability/l_shape_segment.py: _build_gather_plan,
//     _DeterministicGather1DFunction, _SegmentPositionCompactionFunction
//     (segment_compaction_cpp), LShapeSegmentOp._compute_topology /
//     _compute_segments_discrete / __call__                    :62-1544
//   ops/routability/l_shape_electric_overflow.py: segment_domain_mask,
//     SegmentDensityMapFunction.forward, LShapeElectricOverflow
//     _init_bins/_prepare_segment_data/compute_density_map     :23-505
//   ops/routability/l_shape_electric_potential.py: compute_track_rho_components,
//     build_fixed_macro_source_maps / compute_macro_fixed_usage,
//     SegmentElectricPotentialFunction forward/backward (H/V split),
//     LShapeElectricPotential _init_bins/_init_dct/_prepare_segment_data/forward
//   ops/routability/l_shape_energy_gradient.py: solve_poisson_maps
//   ops/routability/l_shape_routability.py: LShapeRoutabilityOp.__init__,
//     update_targets, forward, get_density_map               :94-2240

#include <ecc_placeopt/ops/dct/discrete_spectral_transform.h>
#include <ecc_placeopt/ops/electric_potential/electric_overflow.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/ops/routability/l_shape_routability.h>
#include <ecc_placeopt/ops/steiner_topo/egr_l_direction.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>

#include "utility/src/namespace.h"
#include <ecc_placeopt/device_dispatch.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

DREAMPLACE_BEGIN_NAMESPACE
std::vector<at::Tensor> segment_compaction_forward(at::Tensor seg1_llx, at::Tensor seg1_lly, at::Tensor seg2_llx,
                                                   at::Tensor seg2_lly, at::Tensor seg1_indices, at::Tensor seg2_indices);
std::vector<at::Tensor> segment_compaction_backward(at::Tensor grad_segment_llx, at::Tensor grad_segment_lly,
                                                    at::Tensor seg1_indices, at::Tensor seg2_indices, int seg1_numel,
                                                    int seg2_numel);
std::vector<at::Tensor> scatter_hv(at::Tensor segment_pos, at::Tensor segment_size_x, at::Tensor segment_size_y,
                                   at::Tensor offset_x, at::Tensor offset_y, at::Tensor ratio,
                                   at::Tensor segment_is_horizontal, double xl, double yl, double bin_size_x,
                                   double bin_size_y, int num_bins_x, int num_bins_y, bool deterministic_flag);
at::Tensor gather_hv(at::Tensor grad_output, at::Tensor field_map_x_h, at::Tensor field_map_y_h,
                     at::Tensor field_map_x_v, at::Tensor field_map_y_v, at::Tensor segment_pos,
                     at::Tensor segment_size_x, at::Tensor segment_size_y, at::Tensor offset_x, at::Tensor offset_y,
                     at::Tensor ratio, at::Tensor segment_is_horizontal, double xl, double yl, double bin_size_x,
                     double bin_size_y, int num_bins_x, int num_bins_y);
std::vector<at::Tensor> score_soft_2pin(at::Tensor x1, at::Tensor y1, at::Tensor x2, at::Tensor y2,
                                        at::Tensor cost_map_h, at::Tensor cost_map_v, double xl, double yl,
                                        double bin_size_x, double bin_size_y, double wire_width_h,
                                        double wire_width_v, int num_bins_x, int num_bins_y);
at::Tensor electric_force(at::Tensor grad_pos, int num_bins_x, int num_bins_y, int num_movable_impacted_bins_x,
                          int num_movable_impacted_bins_y, int num_filler_impacted_bins_x,
                          int num_filler_impacted_bins_y, at::Tensor field_map_x, at::Tensor field_map_y,
                          at::Tensor pos, at::Tensor node_size_x_clamped, at::Tensor node_size_y_clamped,
                          at::Tensor offset_x, at::Tensor offset_y, at::Tensor ratio, at::Tensor bin_center_x,
                          at::Tensor bin_center_y, double xl, double yl, double xh, double yh, double bin_size_x,
                          double bin_size_y, int num_movable_nodes, int num_filler_nodes);
DREAMPLACE_END_NAMESPACE
#if ECC_PLACEOPT_HAS_CUDA
namespace DreamPlaceCuda {
std::vector<at::Tensor> segment_compaction_forward(at::Tensor seg1_llx, at::Tensor seg1_lly, at::Tensor seg2_llx,
                                                   at::Tensor seg2_lly, at::Tensor seg1_indices, at::Tensor seg2_indices);
std::vector<at::Tensor> segment_compaction_backward(at::Tensor grad_segment_llx, at::Tensor grad_segment_lly,
                                                    at::Tensor seg1_indices, at::Tensor seg2_indices, int seg1_numel,
                                                    int seg2_numel);
std::vector<at::Tensor> scatter_hv(at::Tensor segment_pos, at::Tensor segment_size_x, at::Tensor segment_size_y,
                                   at::Tensor offset_x, at::Tensor offset_y, at::Tensor ratio,
                                   at::Tensor segment_is_horizontal, double xl, double yl, double bin_size_x,
                                   double bin_size_y, int num_bins_x, int num_bins_y, bool deterministic_flag);
at::Tensor gather_hv(at::Tensor grad_output, at::Tensor field_map_x_h, at::Tensor field_map_y_h,
                     at::Tensor field_map_x_v, at::Tensor field_map_y_v, at::Tensor segment_pos,
                     at::Tensor segment_size_x, at::Tensor segment_size_y, at::Tensor offset_x, at::Tensor offset_y,
                     at::Tensor ratio, at::Tensor segment_is_horizontal, double xl, double yl, double bin_size_x,
                     double bin_size_y, int num_bins_x, int num_bins_y);
std::vector<at::Tensor> score_soft_2pin(at::Tensor x1, at::Tensor y1, at::Tensor x2, at::Tensor y2,
                                        at::Tensor cost_map_h, at::Tensor cost_map_v, double xl, double yl,
                                        double bin_size_x, double bin_size_y, double wire_width_h,
                                        double wire_width_v, int num_bins_x, int num_bins_y);
}
#endif

namespace ecc_placeopt::ops {

#if ECC_PLACEOPT_HAS_CUDA
at::Tensor deterministic_gather_backward_cuda(
    const at::Tensor& grad_output,
    const at::Tensor& order,
    const at::Tensor& unique_indices,
    const at::Tensor& offsets,
    int64_t input_numel);
#endif

namespace prefix_segment {

bool has_backend(const torch::Device& device) {
  if (device.is_cuda()) {
#if ECC_PLACEOPT_HAS_CUDA
    return true;
#else
    return false;
#endif
  }
  return true;
}

std::pair<torch::Tensor, torch::Tensor> scatter_hv(
    const torch::Tensor& segment_pos, const torch::Tensor& segment_size_x,
    const torch::Tensor& segment_size_y, const torch::Tensor& ratio,
    const torch::Tensor& segment_is_horizontal, double xl, double yl,
    double bin_size_x, double bin_size_y, int64_t num_bins_x, int64_t num_bins_y,
    bool deterministic_flag, const torch::Tensor& offset_x,
    const torch::Tensor& offset_y) {
  auto empty = segment_pos.new_empty({0});
  auto off_x = (offset_x.defined() && offset_x.numel() > 0) ? offset_x.contiguous() : empty;
  auto off_y = (offset_y.defined() && offset_y.numel() > 0) ? offset_y.contiguous() : empty;
  auto out = ECC_PLACEOPT_DISPATCH(
      segment_pos, scatter_hv, segment_pos.contiguous(), segment_size_x.contiguous(),
      segment_size_y.contiguous(), off_x, off_y, ratio.contiguous(),
      segment_is_horizontal.contiguous(), xl, yl, bin_size_x, bin_size_y,
      static_cast<int>(num_bins_x), static_cast<int>(num_bins_y), deterministic_flag);
  return {out[0], out[1]};
}

torch::Tensor gather_hv(
    const torch::Tensor& grad_output, const torch::Tensor& field_map_x_h,
    const torch::Tensor& field_map_y_h, const torch::Tensor& field_map_x_v,
    const torch::Tensor& field_map_y_v, const torch::Tensor& segment_pos,
    const torch::Tensor& segment_size_x, const torch::Tensor& segment_size_y,
    const torch::Tensor& ratio, const torch::Tensor& segment_is_horizontal,
    double xl, double yl, double bin_size_x, double bin_size_y,
    int64_t num_bins_x, int64_t num_bins_y, const torch::Tensor& offset_x,
    const torch::Tensor& offset_y) {
  auto empty = segment_pos.new_empty({0});
  auto off_x = (offset_x.defined() && offset_x.numel() > 0) ? offset_x.contiguous() : empty;
  auto off_y = (offset_y.defined() && offset_y.numel() > 0) ? offset_y.contiguous() : empty;
  auto grad_scalar = grad_output.to(segment_pos.options()).contiguous();
  return ECC_PLACEOPT_DISPATCH(
      segment_pos, gather_hv, grad_scalar, field_map_x_h.contiguous(),
      field_map_y_h.contiguous(), field_map_x_v.contiguous(), field_map_y_v.contiguous(),
      segment_pos.contiguous(), segment_size_x.contiguous(), segment_size_y.contiguous(),
      off_x, off_y, ratio.contiguous(), segment_is_horizontal.contiguous(), xl, yl,
      bin_size_x, bin_size_y, static_cast<int>(num_bins_x), static_cast<int>(num_bins_y));
}

std::pair<torch::Tensor, torch::Tensor> score_soft_2pin(
    const torch::Tensor& x1, const torch::Tensor& y1,
    const torch::Tensor& x2, const torch::Tensor& y2,
    const torch::Tensor& cost_map_h, const torch::Tensor& cost_map_v,
    double xl, double yl, double bin_size_x, double bin_size_y,
    double wire_width_h, double wire_width_v, int64_t num_bins_x,
    int64_t num_bins_y) {
  auto out = ECC_PLACEOPT_DISPATCH(
      x1, score_soft_2pin, x1.contiguous(), y1.contiguous(), x2.contiguous(), y2.contiguous(),
      cost_map_h.to(x1.options()).contiguous(), cost_map_v.to(x1.options()).contiguous(),
      xl, yl, bin_size_x, bin_size_y, wire_width_h, wire_width_v,
      static_cast<int>(num_bins_x), static_cast<int>(num_bins_y));
  return {out[0], out[1]};
}

}  // namespace prefix_segment

using torch::autograd::AutogradContext;
using torch::autograd::variable_list;

namespace {

[[noreturn]] void unsupported(const std::string& what) {
  throw std::runtime_error("ecc-placeopt: " + what + " is not migrated yet");
}

/// segment_domain_mask
torch::Tensor segment_domain_mask(const torch::Tensor& x, const torch::Tensor& y, const torch::Tensor& width,
                                  const torch::Tensor& height, double xl, double yl, double xh, double yh) {
  return (x + width > xl) & (x < xh) & (y + height > yl) & (y < yh) & (width > 0) & (height > 0);
}

template <typename scalar_t>
void deterministic_gather_backward_cpu_impl(
    const scalar_t* g_p,
    const int64_t* ord_p,
    const int64_t* uniq_p,
    const int64_t* off_p,
    int64_t num_unique,
    scalar_t* out_p) {
#pragma omp parallel for schedule(static) if (num_unique > 512)
  for (int64_t u = 0; u < num_unique; ++u) {
    const int64_t beg = off_p[u];
    const int64_t end = off_p[u + 1];
    double acc = 0.0;
    for (int64_t k = beg; k < end; ++k) {
      acc += static_cast<double>(g_p[ord_p[k]]);
    }
    out_p[uniq_p[u]] = static_cast<scalar_t>(acc);
  }
}

/// _DeterministicGather1DFunction — fused OpenMP CPU + CUDA CSR gather-scatter backward.
struct DeterministicGather1D : public torch::autograd::Function<DeterministicGather1D> {
  static torch::Tensor forward(AutogradContext* ctx, const torch::Tensor& values, const torch::Tensor& indices,
                               const torch::Tensor& order, const torch::Tensor& unique_indices, const torch::Tensor& offsets) {
    ctx->saved_data["input_numel"] = values.numel();
    ctx->save_for_backward({order, unique_indices, offsets});
    return values.index_select(0, indices);
  }
  static variable_list backward(AutogradContext* ctx, variable_list grad_outputs) {
    auto saved = ctx->get_saved_variables();
    const auto& order = saved[0];
    const auto& unique_indices = saved[1];
    const auto& offsets = saved[2];
    auto grad_output = grad_outputs[0];
    const int64_t input_numel = ctx->saved_data["input_numel"].toInt();
    const int64_t num_unique = unique_indices.numel();
    if (num_unique == 0 || grad_output.numel() == 0) {
      return {grad_output.new_zeros({input_numel}), {}, {}, {}, {}};
    }
#if ECC_PLACEOPT_HAS_CUDA
    if (grad_output.is_cuda()) {
      auto grad_values = deterministic_gather_backward_cuda(
          grad_output, order, unique_indices, offsets, input_numel);
      return {grad_values, {}, {}, {}, {}};
    }
#endif
    auto g_c = grad_output.contiguous();
    auto ord_c = order.contiguous();
    auto uniq_c = unique_indices.contiguous();
    auto off_c = offsets.contiguous();
    auto grad_values = g_c.new_zeros({input_numel});
    const int64_t* ord_p = ord_c.data_ptr<int64_t>();
    const int64_t* uniq_p = uniq_c.data_ptr<int64_t>();
    const int64_t* off_p = off_c.data_ptr<int64_t>();
    AT_DISPATCH_FLOATING_TYPES(g_c.scalar_type(), "DeterministicGather1D_cpu_backward", [&] {
      deterministic_gather_backward_cpu_impl<scalar_t>(
          g_c.data_ptr<scalar_t>(), ord_p, uniq_p, off_p, num_unique, grad_values.data_ptr<scalar_t>());
    });
    return {grad_values, {}, {}, {}, {}};
  }
};

/// _SegmentPositionCompactionFunction over segment_compaction_cpp
struct SegmentPositionCompaction : public torch::autograd::Function<SegmentPositionCompaction> {
  static variable_list forward(AutogradContext* ctx, const torch::Tensor& seg1_llx, const torch::Tensor& seg1_lly,
                               const torch::Tensor& seg2_llx, const torch::Tensor& seg2_lly, const torch::Tensor& seg1_indices,
                               const torch::Tensor& seg2_indices) {
    ctx->saved_data["seg1_numel"] = seg1_llx.numel();
    ctx->saved_data["seg2_numel"] = seg2_llx.numel();
    ctx->save_for_backward({seg1_indices, seg2_indices});
    auto out = ECC_PLACEOPT_DISPATCH(seg1_llx, segment_compaction_forward, seg1_llx.contiguous(), seg1_lly.contiguous(),
                                                                seg2_llx.contiguous(), seg2_lly.contiguous(),
                                                                seg1_indices.contiguous(), seg2_indices.contiguous());
    return {out[0], out[1]};
  }
  static variable_list backward(AutogradContext* ctx, variable_list grad_outputs) {
    auto saved = ctx->get_saved_variables();
    auto grads = ECC_PLACEOPT_DISPATCH(grad_outputs[0], segment_compaction_backward,
        grad_outputs[0].contiguous(), grad_outputs[1].contiguous(), saved[0], saved[1],
        static_cast<int>(ctx->saved_data["seg1_numel"].toInt()), static_cast<int>(ctx->saved_data["seg2_numel"].toInt()));
    return {grads[0], grads[1], grads[2], grads[3], {}, {}};
  }
};

/// _build_gather_plan (builds CSR offsets of length num_unique + 1 for fused CPU/CUDA backward)
void build_gather_plan(const torch::Tensor& indices, torch::Tensor& order, torch::Tensor& unique, torch::Tensor& offsets) {
  auto idx = indices.to(torch::kLong).contiguous();
  if (idx.numel() == 0) {
    auto opts = idx.options();
    order = unique = torch::empty({0}, opts);
    offsets = torch::zeros({1}, opts);
    return;
  }
  order = std::get<1>(torch::sort(idx, /*stable=*/true, 0, false)).contiguous();
  auto sorted = idx.index_select(0, order);
  auto [u, inverse, c] = torch::unique_consecutive(sorted, false, true);
  unique = u.contiguous();
  auto counts = c.to(torch::kLong);
  offsets = torch::empty({unique.numel() + 1}, idx.options());
  offsets[0].zero_();
  offsets.slice(0, 1).copy_(torch::cumsum(counts, 0));
  offsets = offsets.contiguous();
}

/// The SegmentElectricPotentialFunction subset data of one direction.
struct SubsetData {
  torch::Tensor indices, segment_pos, segment_size_x_clamped, segment_size_y_clamped, offset_x, offset_y, ratio;
  int64_t num_impacted_bins_x = 0, num_impacted_bins_y = 0, num_segments = 0;
};

}  // namespace

// ---------------------------------------------------------------------------
// LShapeSegmentOp

LShapeSegmentOp::LShapeSegmentOp(double wire_width, double wire_width_h, double wire_width_v, bool use_directional_widths,
                                 bool deterministic_backward, int midpoint_anchor_flag)
    : wire_width_(wire_width),
      wire_width_h_(wire_width_h),
      wire_width_v_(wire_width_v),
      use_directional_widths_(use_directional_widths),
      deterministic_backward_(deterministic_backward),
      midpoint_anchor_flag_(midpoint_anchor_flag) {}

void LShapeSegmentOp::reset_cache() {
  cached_topology_.reset();
  cached_tensor_ids_.reset();
}

LShapeSegmentOp::Topology LShapeSegmentOp::compute_topology(const torch::Tensor& flat_from, const torch::Tensor& flat_to,
                                                            const torch::Tensor& l_directions, int64_t num_vertices) const {
  Topology topo;
  const int64_t num_edges = flat_from.numel();
  auto valid_mask = (flat_from >= 0) & (flat_to >= 0) & (flat_from < num_vertices) & (flat_to < num_vertices);
  auto valid_from = flat_from.index({valid_mask});
  if (valid_from.numel() == 0) return topo;
  topo.valid = true;
  topo.valid_mask = valid_mask;
  topo.valid_from = valid_from;
  topo.valid_to = flat_to.index({valid_mask});
  topo.valid_edge_idx = torch::arange(num_edges, flat_from.options().dtype(torch::kLong)).index({valid_mask});
  topo.valid_l_directions = l_directions.index({valid_mask});
  build_gather_plan(topo.valid_from, topo.valid_from_plan_order, topo.valid_from_plan_unique, topo.valid_from_plan_offsets);
  build_gather_plan(topo.valid_to, topo.valid_to_plan_order, topo.valid_to_plan_unique, topo.valid_to_plan_offsets);
  return topo;
}

torch::Tensor LShapeSegmentOp::gather(const torch::Tensor& values, const Topology& topo, bool from) const {
  const auto& indices = from ? topo.valid_from : topo.valid_to;
  if (!deterministic_backward_ || !values.requires_grad()) return values.index({indices.to(torch::kLong)});
  return DeterministicGather1D::apply(values, indices.to(torch::kLong).contiguous(),
                                      from ? topo.valid_from_plan_order : topo.valid_to_plan_order,
                                      from ? topo.valid_from_plan_unique : topo.valid_to_plan_unique,
                                      from ? topo.valid_from_plan_offsets : topo.valid_to_plan_offsets);
}

LShapeSegmentOp::Segments LShapeSegmentOp::operator()(const torch::Tensor& newx, const torch::Tensor& newy,
                                                      const torch::Tensor& flat_from, const torch::Tensor& flat_to,
                                                      const torch::Tensor& l_directions) {
  const std::array<int64_t, 3> meta_key{
      static_cast<int64_t>(newx.device().type()), newx.device().index(), newx.numel()};
  const bool hit = cached_topology_ && cached_tensor_ids_
                   && cached_device_key_ == meta_key
                   && (*cached_tensor_ids_)[0].matches(flat_from)
                   && (*cached_tensor_ids_)[1].matches(flat_to)
                   && (*cached_tensor_ids_)[2].matches(l_directions);
  if (!hit) {
    cached_topology_ = compute_topology(flat_from.to(newx.device()), flat_to.to(newx.device()),
                                       l_directions.to(newx.device()), newx.numel());
    cached_device_key_ = meta_key;
    cached_tensor_ids_ = {TensorIdentity::capture(flat_from),
                          TensorIdentity::capture(flat_to),
                          TensorIdentity::capture(l_directions)};
  }
  const auto& topo = *cached_topology_;
  Segments out;
  const auto opts = newx.options().requires_grad(false);
  if (!topo.valid) {
    out.segment_llx = out.segment_lly = out.segment_size_x = out.segment_size_y = out.segment_weight = torch::empty({0}, opts);
    out.segment_is_horizontal = torch::empty({0}, opts.dtype(torch::kBool));
    out.segment_edge_idx = torch::empty({0}, opts.dtype(torch::kLong));
    return out;
  }
  // _compute_segments_discrete
  const auto& valid_l_dir = topo.valid_l_directions;
  auto is_h_first = (valid_l_dir == H_FIRST) | (valid_l_dir == FAKE_STRAIGHT);
  auto is_v_first = valid_l_dir == V_FIRST;
  auto is_straight_by_dir = valid_l_dir == STRAIGHT;
  auto x1 = gather(newx, topo, true), y1 = gather(newy, topo, true);
  auto x2 = gather(newx, topo, false), y2 = gather(newy, topo, false);
  auto is_horizontal_line = torch::abs(y1 - y2) < 1e-4;
  auto is_vertical_line = torch::abs(x1 - x2) < 1e-4;
  auto diag_straight = is_straight_by_dir & ~(is_horizontal_line | is_vertical_line);
  auto is_straight = (is_horizontal_line | is_vertical_line) | (is_straight_by_dir & ~diag_straight);
  auto is_upper_l = (~is_straight) & (is_h_first | diag_straight);
  auto is_lower_l = (~is_straight) & is_v_first;
  auto corner_x = torch::where(is_upper_l, x2, torch::where(is_lower_l, x1, x1));
  auto corner_y = torch::where(is_upper_l, y1, torch::where(is_lower_l, y2, y1));
  auto seg1_x2 = torch::where(is_straight, x2, corner_x);
  auto seg1_y2 = torch::where(is_straight, y2, corner_y);

  auto make_box = [&](const torch::Tensor& ax, const torch::Tensor& ay, const torch::Tensor& bx, const torch::Tensor& by) {
    auto min_x = torch::minimum(ax, bx), max_x = torch::maximum(ax, bx);
    auto min_y = torch::minimum(ay, by), max_y = torch::maximum(ay, by);
    auto is_h = torch::abs(bx - ax) >= torch::abs(by - ay);
    torch::Tensor llx, lly, size_x, size_y;
    if (use_directional_widths_) {
      const double half_h = wire_width_h_ / 2.0, half_v = wire_width_v_ / 2.0;
      auto width_h = torch::full_like(min_x, wire_width_h_), width_v = torch::full_like(min_x, wire_width_v_);
      size_x = torch::where(is_h, max_x - min_x, width_v);
      size_y = torch::where(is_h, width_h, max_y - min_y);
      if (midpoint_anchor_flag_ == 1) {
        auto center_x = 0.5 * (ax + bx);
        auto center_y = 0.5 * (ay + by);
        llx = center_x - 0.5 * size_x.detach();
        lly = center_y - 0.5 * size_y.detach();
      } else if (midpoint_anchor_flag_ == 2) {
        auto center_x = 0.5 * (ax + bx);
        auto center_y = 0.5 * (ay + by);
        llx = torch::where(is_h, center_x.detach() - 0.5 * size_x.detach(), center_x - half_v);
        lly = torch::where(is_h, center_y - half_h, center_y.detach() - 0.5 * size_y.detach());
      } else {
        llx = torch::where(is_h, min_x, min_x - half_v);
        lly = torch::where(is_h, min_y - half_h, min_y);
      }
    } else {
      const double half = wire_width_ / 2.0;
      size_x = (max_x - min_x) + 2 * half;
      size_y = (max_y - min_y) + 2 * half;
      if (midpoint_anchor_flag_ == 1) {
        llx = 0.5 * (ax + bx) - 0.5 * size_x.detach();
        lly = 0.5 * (ay + by) - 0.5 * size_y.detach();
      } else if (midpoint_anchor_flag_ == 2) {
        auto cx = 0.5 * (ax + bx);
        auto cy = 0.5 * (ay + by);
        llx = torch::where(is_h, cx.detach() - 0.5 * size_x.detach(), cx - 0.5 * size_x.detach());
        lly = torch::where(is_h, cy - 0.5 * size_y.detach(), cy.detach() - 0.5 * size_y.detach());
      } else {
        llx = min_x - half;
        lly = min_y - half;
      }
    }
    return std::array<torch::Tensor, 5>{llx, lly, size_x, size_y, is_h};
  };
  auto [seg1_llx, seg1_lly, seg1_size_x, seg1_size_y, seg1_is_h] = make_box(x1, y1, seg1_x2, seg1_y2);
  auto is_l_shape = is_upper_l | is_lower_l;
  auto seg1_valid = is_straight | is_l_shape;
  auto [seg2_llx, seg2_lly, seg2_size_x, seg2_size_y, seg2_is_h] = make_box(corner_x, corner_y, x2, y2);
  auto seg2_valid = is_l_shape & (seg2_size_x > 1e-6) & (seg2_size_y > 1e-6);
  torch::Tensor seg1_final_valid, seg2_final_valid;
  if (use_directional_widths_) {
    seg1_final_valid = seg1_valid & (seg1_size_x > 1e-6) & (seg1_size_y > 1e-6);
    seg2_final_valid = seg2_valid & (seg2_size_x > 1e-6) & (seg2_size_y > 1e-6);
  } else {
    unsupported("L-shape segments without directional widths");
  }
  auto seg1_indices = torch::nonzero(seg1_final_valid).flatten();
  auto seg2_indices = torch::nonzero(seg2_final_valid).flatten();
  auto compacted = SegmentPositionCompaction::apply(seg1_llx, seg1_lly, seg2_llx, seg2_lly, seg1_indices, seg2_indices);
  out.segment_llx = compacted[0];
  out.segment_lly = compacted[1];
  // differentiate_sizes is False in the translation gradient mode
  out.segment_size_x = torch::cat({seg1_size_x.detach().index_select(0, seg1_indices), seg2_size_x.detach().index_select(0, seg2_indices)});
  out.segment_size_y = torch::cat({seg1_size_y.detach().index_select(0, seg1_indices), seg2_size_y.detach().index_select(0, seg2_indices)});
  out.segment_is_horizontal = torch::cat({seg1_is_h.index_select(0, seg1_indices), seg2_is_h.index_select(0, seg2_indices)});
  out.segment_edge_idx = torch::cat({topo.valid_edge_idx.index_select(0, seg1_indices), topo.valid_edge_idx.index_select(0, seg2_indices)});
  out.segment_weight = torch::ones_like(out.segment_size_x);
  out.num_segments = out.segment_llx.numel();
  return out;
}

// ---------------------------------------------------------------------------
// Segment density map (SegmentDensityMapFunction.forward)

namespace {

/// bin centers, padding mask and the zero initial density of _init_bins
void init_bins(double xl, double yl, double bin_size_x, double bin_size_y, int64_t num_bins_x, int64_t num_bins_y,
               torch::Tensor& bin_center_x, torch::Tensor& bin_center_y, torch::Tensor& padding_mask,
               torch::Tensor& initial_density_map) {
  const auto f = torch::kFloat32;
  bin_center_x = torch::arange(num_bins_x, f).mul_(bin_size_x).add_(xl + bin_size_x / 2);
  bin_center_y = torch::arange(num_bins_y, f).mul_(bin_size_y).add_(yl + bin_size_y / 2);
  // padding is 0
  padding_mask = torch::zeros({num_bins_x, num_bins_y}, torch::kBool);
  initial_density_map = torch::zeros({num_bins_x, num_bins_y}, f);
}

/// int(((size.max() + 2 * sqrt2_bin) / bin).ceil().clamp(max=num_bins).item())
int64_t impacted_bins(const torch::Tensor& size, double bin_size, int64_t num_bins) {
  const double sqrt2_bin = std::sqrt(2.0) * bin_size;
  return static_cast<int64_t>(((size.max() + 2 * sqrt2_bin) / bin_size).ceil().clamp_max(num_bins).item<double>());
}

torch::Tensor segment_density_map(torch::Tensor segment_pos, const torch::Tensor& size_x_clamped_in,
                                  const torch::Tensor& size_y_clamped_in, const torch::Tensor& offset_x_in,
                                  const torch::Tensor& offset_y_in, const torch::Tensor& ratio_in,
                                  const torch::Tensor& bin_center_x, const torch::Tensor& bin_center_y,
                                  const torch::Tensor& initial_density_map, double xl, double yl, double xh, double yh,
                                  double bin_size_x, double bin_size_y, int64_t num_segments, const torch::Tensor& padding_mask,
                                  int64_t num_bins_x, int64_t num_bins_y, int64_t impacted_x, int64_t impacted_y,
                                  bool deterministic_flag) {
  auto size_x_clamped = size_x_clamped_in, size_y_clamped = size_y_clamped_in;
  auto offset_x = offset_x_in, offset_y = offset_y_in, ratio = ratio_in;
  auto valid = segment_domain_mask(segment_pos.slice(0, 0, num_segments) + offset_x, segment_pos.slice(0, num_segments) + offset_y,
                                   size_x_clamped, size_y_clamped, xl, yl, xh, yh);
  if (!valid.all().item<bool>()) {
    segment_pos = torch::cat({segment_pos.slice(0, 0, num_segments).index({valid}), segment_pos.slice(0, num_segments).index({valid})});
    size_x_clamped = size_x_clamped.index({valid});
    size_y_clamped = size_y_clamped.index({valid});
    offset_x = offset_x.index({valid});
    offset_y = offset_y.index({valid});
    ratio = ratio.index({valid});
  }
  const int64_t num_movable = segment_pos.numel() / 2;
  // cpp_target_density = 1.0: the kernel only needs a scalar padding density
  torch::Tensor output;
  if (num_movable == 0) {
    output = initial_density_map.clone();
  } else {
    output = electric_density_map(segment_pos.view({segment_pos.numel()}), size_x_clamped, size_y_clamped, offset_x, offset_y,
                                  ratio, bin_center_x, bin_center_y, initial_density_map,
                                  torch::ones({1}, segment_pos.options()), xl, yl, xh, yh, bin_size_x, bin_size_y, num_movable, 0, 0,
                                  padding_mask, num_bins_x, num_bins_y, impacted_x, impacted_y, 0, 0,
                                  deterministic_flag ? 1 : 0, torch::Tensor());
  }
  return output.view({num_bins_x, num_bins_y});
}

/// Rasterize the fixed macro bodies. The reference uses zero halo and the
/// largest overlap fraction of a single macro in each bin.
torch::Tensor fixed_macro_source(const MacroPlaceDB& placedb, double bin_x, double bin_y,
                                 int64_t nx, int64_t ny) {
  auto source = torch::zeros({nx, ny}, torch::kFloat32);
  auto bins = source.accessor<float, 2>();
  const auto bin_area = std::max(bin_x * bin_y, 1e-30);
  const auto overlap = [](double lo, double hi, double bin_lo, double width) {
    return std::max(0., std::min(hi, bin_lo + width) - std::max(lo, bin_lo));
  };
  for (const auto node : placedb.fixed_macro_idx) {
    const double x0 = placedb.node_x.at(node), y0 = placedb.node_y.at(node);
    const double x1 = x0 + placedb.node_size_x.at(node), y1 = y0 + placedb.node_size_y.at(node);
    if (x1 <= x0 || y1 <= y0) continue;
    const auto ix0 = std::max<int64_t>(0, std::floor((x0 - placedb.xl) / bin_x));
    const auto iy0 = std::max<int64_t>(0, std::floor((y0 - placedb.yl) / bin_y));
    const auto ix1 = std::min<int64_t>(nx, std::ceil((x1 - placedb.xl) / bin_x));
    const auto iy1 = std::min<int64_t>(ny, std::ceil((y1 - placedb.yl) / bin_y));
    for (int64_t x = ix0; x < ix1; ++x) {
      const auto width = overlap(x0, x1, placedb.xl + x * bin_x, bin_x);
      for (int64_t y = iy0; y < iy1; ++y) {
        const auto height = overlap(y0, y1, placedb.yl + y * bin_y, bin_y);
        const auto coverage = static_cast<float>(std::min(1., width * height / bin_area));
        bins[x][y] = std::max(bins[x][y], coverage);
      }
    }
  }
  return source;
}

torch::Tensor compute_macro_usage(const torch::Tensor& capacity, const torch::Tensor& macro_source) {
  if (!macro_source.defined() || !(macro_source > 0.).any().item<bool>()) {
    return torch::zeros_like(capacity);
  }
  auto positive = capacity.masked_select((capacity > 0.) & torch::isfinite(capacity));
  if (positive.numel() == 0) return torch::zeros_like(capacity);
  auto p95 = torch::quantile(positive, 0.95);
  return macro_source.to(capacity.options()) * torch::minimum(capacity.clamp_min(0.), p95);
}

torch::Tensor initial_fixed_tracks(const torch::Tensor& fix_usage, const torch::Tensor& capacity,
                                   const torch::Tensor& macro_source, bool physical_calibration_flag,
                                   bool clamp_initial_density_to_capacity) {
  auto base_fixed = fix_usage.clamp_min(0.);
  auto macro_usage = compute_macro_usage(capacity, macro_source);
  auto out = physical_calibration_flag ? torch::maximum(base_fixed, macro_usage) : (base_fixed + macro_usage);
  if (clamp_initial_density_to_capacity) {
    out = torch::minimum(out, capacity.clamp_min(0.));
  }
  return out;
}

torch::Tensor track_overflow_source(const torch::Tensor& density_seg_area, const torch::Tensor& capacity,
                                    const torch::Tensor& fixed_tracks, double bin_area,
                                    bool physical_calibration_flag) {
  auto occupancy = fixed_tracks + density_seg_area / std::max(bin_area, 1e-30);
  if (physical_calibration_flag) {
    auto valid_cap = capacity > 1.0e-3;
    auto safe_inv_cap = torch::where(valid_cap, 1.0 / capacity.clamp_min(1.0e-3), torch::zeros_like(capacity));
    return ((occupancy - capacity) * safe_inv_cap).clamp_min(0.);
  }
  return ((occupancy - capacity) / capacity.clamp_min(1e-6)).clamp_min(0.);
}

}  // namespace

TrackRhoComponents compute_track_rho_components(
    const torch::Tensor& density_seg_area, const torch::Tensor& supply_original,
    const torch::Tensor& fix_usage, double bin_area,
    const torch::Tensor& macro_source_map, bool physical_calibration_flag,
    bool clamp_initial_density_to_capacity) {
  TrackRhoComponents out;
  auto seg_f32 = density_seg_area.to(torch::kFloat32);
  auto cap = supply_original.to(seg_f32.options()).clamp_min(0.0);
  auto base_fix = fix_usage.defined() ? fix_usage.to(seg_f32.options()).clamp_min(0.0) : torch::zeros_like(cap);
  auto macro_u = compute_macro_usage(cap, macro_source_map);
  auto seg_tracks = seg_f32 / std::max(bin_area, 1e-30);
  torch::Tensor init_tracks, occ, residual, overflow, util;
  if (physical_calibration_flag) {
    init_tracks = torch::maximum(base_fix, macro_u);
    if (clamp_initial_density_to_capacity) {
      init_tracks = torch::minimum(init_tracks, cap);
    }
    occ = init_tracks + seg_tracks;
    auto valid_cap = cap > 1.0e-3;
    auto safe_inv = torch::where(valid_cap, 1.0 / cap.clamp_min(1.0e-3), torch::zeros_like(cap));
    residual = (occ - cap) * safe_inv;
    overflow = torch::where(valid_cap, (occ - cap).clamp_min(0.0), torch::zeros_like(occ));
    util = occ * safe_inv;
  } else {
    init_tracks = base_fix + macro_u;
    if (clamp_initial_density_to_capacity) {
      init_tracks = torch::minimum(init_tracks, cap);
    }
    occ = init_tracks + seg_tracks;
    auto safe_cap = cap.clamp_min(1e-6);
    residual = (occ - cap) / safe_cap;
    overflow = (occ - cap).clamp_min(0.0);
    util = occ / safe_cap;
  }
  out.rho_map = residual;
  out.residual_tracks = residual;
  out.overflow_map = overflow;
  out.utilization = util;
  out.initial_density_tracks = init_tracks;
  out.density_seg_tracks = seg_tracks;
  out.occupancy_tracks = occ;
  out.capacity_tracks = cap;
  out.base_fixed_usage = base_fix;
  out.macro_usage = macro_u;
  return out;
}

LShapeElectricOverflow::LShapeElectricOverflow(const MacroPlaceDB& placedb, int64_t num_bins_x_, int64_t num_bins_y_,
                                               bool deterministic_flag_)
    : xl(placedb.xl), yl(placedb.yl), xh(placedb.xh), yh(placedb.yh),
      bin_size_x((placedb.xh - placedb.xl) / num_bins_x_), bin_size_y((placedb.yh - placedb.yl) / num_bins_y_),
      num_bins_x(num_bins_x_), num_bins_y(num_bins_y_), deterministic_flag(deterministic_flag_) {}

torch::Tensor LShapeElectricOverflow::compute_density_map(const torch::Tensor& segment_pos, const torch::Tensor& segment_size_x,
                                                          const torch::Tensor& segment_size_y, const torch::Tensor& segment_weight) {
  const int64_t num_segments = segment_size_x.numel();
  if (num_segments == 0) return torch::zeros({num_bins_x, num_bins_y}, segment_pos.options());
  if (!bin_center_x.defined()) init_bins(xl, yl, bin_size_x, bin_size_y, num_bins_x, num_bins_y, bin_center_x, bin_center_y, padding_mask, initial_density_map);
  for (auto* t : {&bin_center_x, &bin_center_y, &padding_mask, &initial_density_map})
    *t = t->to(segment_pos.device());
  // _prepare_segment_data: sizes clamped to sqrt(2) bins
  const double sqrt2 = std::sqrt(2.0);
  auto sx_clamped = segment_size_x.clamp_min(bin_size_x * sqrt2);
  auto sy_clamped = segment_size_y.clamp_min(bin_size_y * sqrt2);
  auto offset_x = (segment_size_x - sx_clamped).mul(0.5);
  auto offset_y = (segment_size_y - sy_clamped).mul(0.5);
  auto ratio = (segment_size_x * segment_size_y) / (sx_clamped * sy_clamped).clamp_min(1e-10);
  if (segment_weight.defined()) ratio = ratio * segment_weight;
  return segment_density_map(segment_pos, sx_clamped, sy_clamped, offset_x, offset_y, ratio, bin_center_x, bin_center_y,
                             initial_density_map, xl, yl, xh, yh, bin_size_x, bin_size_y, num_segments, padding_mask, num_bins_x,
                             num_bins_y, impacted_bins(segment_size_x, bin_size_x, num_bins_x),
                             impacted_bins(segment_size_y, bin_size_y, num_bins_y), deterministic_flag);
}

// ---------------------------------------------------------------------------
// LShapeElectricPotential and SegmentElectricPotentialFunction

namespace {

/// SegmentElectricPotentialFunction for the H/V split with directional
/// supply and fixed-usage maps (translation gradient).
struct SegmentElectricPotentialFunction : public torch::autograd::Function<SegmentElectricPotentialFunction> {
  static torch::Tensor forward(AutogradContext* ctx, const torch::Tensor& segment_pos, LShapeElectricPotential* op,
                               const torch::Tensor& segment_size_x, const torch::Tensor& segment_size_y,
                               const torch::Tensor& segment_is_horizontal, const torch::Tensor& segment_weight) {
    const int64_t num_segments = segment_size_x.numel();
    const auto& t = op->targets;
    const bool use_prefix = op->prefix_kernel_flag && prefix_segment::has_backend(segment_pos.device());
    torch::Tensor density_map_h, density_map_v;
    std::optional<SubsetData> prepared_h, prepared_v;
    torch::Tensor prefix_ratio;
    if (use_prefix) {
      auto seg_area = segment_size_x * segment_size_y;
      prefix_ratio = seg_area / seg_area.clamp_min(1e-10);
      if (segment_weight.defined()) prefix_ratio = prefix_ratio * segment_weight;
      std::tie(density_map_h, density_map_v) = prefix_segment::scatter_hv(
          segment_pos, segment_size_x, segment_size_y, prefix_ratio, segment_is_horizontal,
          op->xl, op->yl, op->bin_size_x, op->bin_size_y, op->num_bins_x, op->num_bins_y,
          op->deterministic_flag);
    } else {
      auto build_subset = [&](const torch::Tensor& mask) -> std::optional<SubsetData> {
        if (!mask.defined() || mask.numel() == 0 || mask.sum().item<int64_t>() == 0) return std::nullopt;
        SubsetData d;
        d.indices = torch::nonzero(mask).select(1, 0);
        auto seg_llx = segment_pos.slice(0, 0, num_segments).index({d.indices});
        auto seg_lly = segment_pos.slice(0, num_segments).index({d.indices});
        d.segment_pos = torch::cat({seg_llx, seg_lly});
        auto seg_sx = segment_size_x.index({d.indices});
        auto seg_sy = segment_size_y.index({d.indices});
        d.segment_size_x_clamped = seg_sx;
        d.segment_size_y_clamped = seg_sy;
        d.offset_x = (seg_sx - seg_sx).mul(0.5);
        d.offset_y = (seg_sy - seg_sy).mul(0.5);
        auto seg_ratio = (seg_sx * seg_sy) / (seg_sx * seg_sy).clamp_min(1e-10);
        if (segment_weight.defined()) seg_ratio = seg_ratio * segment_weight.index({d.indices});
        d.ratio = seg_ratio.masked_fill(~segment_domain_mask(seg_llx + d.offset_x, seg_lly + d.offset_y, seg_sx, seg_sy, op->xl,
                                                             op->yl, op->xh, op->yh),
                                        0);
        d.num_impacted_bins_x = impacted_bins(seg_sx, op->bin_size_x, op->num_bins_x);
        d.num_impacted_bins_y = impacted_bins(seg_sy, op->bin_size_y, op->num_bins_y);
        d.num_segments = seg_sx.numel();
        return d;
      };
      auto density_of = [&](const std::optional<SubsetData>& d) {
        if (!d || d->num_segments == 0) return torch::zeros_like(op->initial_density_map);
        return segment_density_map(d->segment_pos, d->segment_size_x_clamped, d->segment_size_y_clamped, d->offset_x, d->offset_y,
                                   d->ratio, op->bin_center_x, op->bin_center_y, op->initial_density_map, op->xl, op->yl,
                                   op->xh, op->yh, op->bin_size_x, op->bin_size_y, d->num_segments, op->padding_mask,
                                   op->num_bins_x, op->num_bins_y, d->num_impacted_bins_x, d->num_impacted_bins_y,
                                   op->deterministic_flag);
      };
      auto mask_h = segment_is_horizontal.to(torch::kBool);
      prepared_h = build_subset(mask_h);
      prepared_v = build_subset(~mask_h);
      density_map_h = density_of(prepared_h);
      density_map_v = density_of(prepared_v);
    }
    op->last_density_map_h = density_map_h.detach();
    op->last_density_map_v = density_map_v.detach();
    const double bin_area = op->bin_size_x * op->bin_size_y;
    auto rho_map_h = track_overflow_source(density_map_h, t.supply_original_h, op->fixed_tracks_h, bin_area,
                                           op->physical_calibration_flag);
    auto rho_map_v = track_overflow_source(density_map_v, t.supply_original_v, op->fixed_tracks_v, bin_area,
                                           op->physical_calibration_flag);
    // solve_poisson_maps (fast_mode off, fields needed)
    auto solve = [&](const torch::Tensor& source) {
      auto normalized = source * (1.0 / bin_area);
      auto spectrum = op->dct2->forward(normalized);
      auto field_x = op->idxst_idct->forward(spectrum * op->wu_by_wu2_plus_wv2_half).clone();
      auto field_y = op->idct_idxst->forward(spectrum * op->wv_by_wu2_plus_wv2_half).clone();
      auto potential = op->idct2->forward(spectrum * op->inv_wu2_plus_wv2).clone();
      potential.mul_(bin_area);
      auto energy = (potential * normalized).sum();
      return std::array<torch::Tensor, 4>{field_x, field_y, potential, energy};
    };
    auto [field_x_h, field_y_h, pot_h, energy_h] = solve(rho_map_h);
    auto [field_x_v, field_y_v, pot_v, energy_v] = solve(rho_map_v);
    op->last_potential_map_h = pot_h.detach();
    op->last_potential_map_v = pot_v.detach();
    ctx->saved_data["prefix_hv_active"] = use_prefix;
    if (use_prefix) {
      ctx->saved_data["segment_pos"] = segment_pos.detach();
      ctx->saved_data["size_x"] = segment_size_x.detach();
      ctx->saved_data["size_y"] = segment_size_y.detach();
      ctx->saved_data["ratio"] = prefix_ratio.detach();
      ctx->saved_data["is_h"] = segment_is_horizontal.detach();
      ctx->saved_data["fx_h"] = field_x_h;
      ctx->saved_data["fy_h"] = field_y_h;
      ctx->saved_data["fx_v"] = field_x_v;
      ctx->saved_data["fy_v"] = field_y_v;
    } else {
      auto save_subset = [&](const char* prefix, const std::optional<SubsetData>& d, const torch::Tensor& fx, const torch::Tensor& fy) {
        const std::string p(prefix);
        ctx->saved_data[p + "present"] = d.has_value() && d->num_segments > 0;
        if (!d || d->num_segments == 0) return;
        ctx->saved_data[p + "indices"] = d->indices;
        ctx->saved_data[p + "segment_pos"] = d->segment_pos;
        ctx->saved_data[p + "size_x"] = d->segment_size_x_clamped;
        ctx->saved_data[p + "size_y"] = d->segment_size_y_clamped;
        ctx->saved_data[p + "offset_x"] = d->offset_x;
        ctx->saved_data[p + "offset_y"] = d->offset_y;
        ctx->saved_data[p + "ratio"] = d->ratio;
        ctx->saved_data[p + "impacted_x"] = d->num_impacted_bins_x;
        ctx->saved_data[p + "impacted_y"] = d->num_impacted_bins_y;
        ctx->saved_data[p + "num_segments"] = d->num_segments;
        ctx->saved_data[p + "field_x"] = fx;
        ctx->saved_data[p + "field_y"] = fy;
      };
      save_subset("h_", prepared_h, field_x_h, field_y_h);
      save_subset("v_", prepared_v, field_x_v, field_y_v);
    }
    ctx->saved_data["op"] = reinterpret_cast<int64_t>(op);
    ctx->saved_data["num_segments"] = num_segments;
    ctx->saved_data["segment_pos_numel"] = segment_pos.numel();
    return energy_h + energy_v;
  }

  static variable_list backward(AutogradContext* ctx, variable_list grad_outputs) {
    auto* op = reinterpret_cast<LShapeElectricPotential*>(ctx->saved_data["op"].toInt());
    const auto& grad_output = grad_outputs[0];
    if (ctx->saved_data["prefix_hv_active"].toBool()) {
      auto output = prefix_segment::gather_hv(
          grad_output, ctx->saved_data["fx_h"].toTensor(), ctx->saved_data["fy_h"].toTensor(),
          ctx->saved_data["fx_v"].toTensor(), ctx->saved_data["fy_v"].toTensor(),
          ctx->saved_data["segment_pos"].toTensor(), ctx->saved_data["size_x"].toTensor(),
          ctx->saved_data["size_y"].toTensor(), ctx->saved_data["ratio"].toTensor(),
          ctx->saved_data["is_h"].toTensor(), op->xl, op->yl, op->bin_size_x, op->bin_size_y,
          op->num_bins_x, op->num_bins_y);
      return {output, {}, {}, {}, {}, {}};
    }
    const int64_t num_segments = ctx->saved_data["num_segments"].toInt();
    auto output = torch::zeros({ctx->saved_data["segment_pos_numel"].toInt()}, grad_output.options());
    for (const char* prefix : {"h_", "v_"}) {
      const std::string p(prefix);
      if (!ctx->saved_data[p + "present"].toBool()) continue;
      auto get = [&](const char* name) { return ctx->saved_data[p + name].toTensor(); };
      const auto num_branch = ctx->saved_data[p + "num_segments"].toInt();
      auto branch = -electric_force(
          grad_output, static_cast<int>(op->num_bins_x), static_cast<int>(op->num_bins_y),
          static_cast<int>(ctx->saved_data[p + "impacted_x"].toInt()), static_cast<int>(ctx->saved_data[p + "impacted_y"].toInt()),
          0, 0, get("field_x").view({-1}), get("field_y").view({-1}), get("segment_pos"), get("size_x"), get("size_y"),
          get("offset_x"), get("offset_y"), get("ratio"), op->bin_center_x, op->bin_center_y, op->xl, op->yl, op->xh, op->yh,
          op->bin_size_x, op->bin_size_y, static_cast<int>(num_branch), 0, op->deterministic_flag,
          get("segment_pos").is_cuda() ? std::get<1>(get("size_x").sort()).to(torch::kInt) : torch::Tensor());
      auto indices = get("indices");
      output.index_put_({indices}, branch.slice(0, 0, num_branch));
      output.index_put_({indices + num_segments}, branch.slice(0, num_branch));
    }
    return {output, {}, {}, {}, {}, {}};
  }
};

}  // namespace

LShapeElectricPotential::LShapeElectricPotential(const MacroPlaceDB& placedb, int64_t num_bins_x_, int64_t num_bins_y_,
                                                 const LShapeTargets& targets_, bool deterministic_flag_,
                                                 bool prefix_kernel_flag_, bool physical_calibration_flag_,
                                                 bool clamp_initial_density_to_capacity_)
    : xl(placedb.xl), yl(placedb.yl), xh(placedb.xh), yh(placedb.yh),
      bin_size_x((placedb.xh - placedb.xl) / num_bins_x_), bin_size_y((placedb.yh - placedb.yl) / num_bins_y_),
      num_bins_x(num_bins_x_), num_bins_y(num_bins_y_), deterministic_flag(deterministic_flag_),
      prefix_kernel_flag(prefix_kernel_flag_), physical_calibration_flag(physical_calibration_flag_),
      clamp_initial_density_to_capacity(clamp_initial_density_to_capacity_) {
  macro_source_map = fixed_macro_source(placedb, bin_size_x, bin_size_y, num_bins_x, num_bins_y);
  update_targets(targets_);
  const auto occupied_bins = (macro_source_map > 0.).sum().item<int64_t>();
  std::clog << "L-shape macro exclusion: macro_exclusion_enabled=True macro_count=" << placedb.fixed_macro_idx.size()
            << " macro_body_bins=" << occupied_bins << " macro_halo_bins=0 macro_source_active_bins=" << occupied_bins << '\n';
}

void LShapeElectricPotential::update_targets(const LShapeTargets& t) {
  const auto device = bin_center_x.defined() ? bin_center_x.device() : t.supply_original_h.device();
  auto f32 = [device](const torch::Tensor& x) { return x.defined() ? x.to(device, torch::kFloat32) : x; };
  for (const auto* map : {&t.supply_original_h, &t.supply_original_v, &t.fix_usage_map_h, &t.fix_usage_map_v}) {
    if (!map->defined()) unsupported("L-shape electric potential without directional capacity maps");
    if (map->dim() != 2 || map->size(0) != num_bins_x || map->size(1) != num_bins_y) {
      unsupported("L-shape target maps on a different grid");
    }
  }
  targets = {f32(t.supply_map), f32(t.demand_map), f32(t.raw_wire_demand_map), f32(t.supply_original),
             f32(t.supply_map_h), f32(t.supply_map_v), f32(t.demand_map_h), f32(t.demand_map_v),
             f32(t.raw_wire_demand_map_h), f32(t.raw_wire_demand_map_v), f32(t.supply_original_h),
             f32(t.supply_original_v), f32(t.fix_usage_map), f32(t.fix_usage_map_h), f32(t.fix_usage_map_v)};
  const auto source = macro_source_map.to(device);
  fixed_tracks_h = initial_fixed_tracks(targets.fix_usage_map_h, targets.supply_original_h, source,
                                        physical_calibration_flag, clamp_initial_density_to_capacity);
  fixed_tracks_v = initial_fixed_tracks(targets.fix_usage_map_v, targets.supply_original_v, source,
                                        physical_calibration_flag, clamp_initial_density_to_capacity);
}

void LShapeElectricPotential::init_bins() {
  ops::init_bins(xl, yl, bin_size_x, bin_size_y, num_bins_x, num_bins_y, bin_center_x, bin_center_y, padding_mask,
                 initial_density_map);
}

void LShapeElectricPotential::init_dct() {
  const auto f = torch::kFloat32;
  const auto M = num_bins_x, N = num_bins_y;
  auto expkM = dct::get_exact_expk(M, f, torch::kCPU);
  auto expkN = dct::get_exact_expk(N, f, torch::kCPU);
  dct2 = std::make_shared<dct::DCT2>(expkM, expkN);
  idct2 = std::make_shared<dct::IDCT2>(expkM, expkN);
  idct_idxst = std::make_shared<dct::IDCT_IDXST>(expkM, expkN);
  idxst_idct = std::make_shared<dct::IDXST_IDCT>(expkM, expkN);
  auto wu = torch::arange(M, f).mul(2 * M_PI / M).view({M, 1});
  auto wv = torch::arange(N, f).mul(2 * M_PI / N).view({1, N});
  wv = wv.mul_(bin_size_x / bin_size_y);
  auto wu2_plus_wv2 = wu.pow(2) + wv.pow(2);
  wu2_plus_wv2.index_put_({0, 0}, 1.0);  // Avoid division by zero
  inv_wu2_plus_wv2 = wu2_plus_wv2.reciprocal() * 1.0;  // 1.0 / wu2_plus_wv2 (Tensor.__rtruediv__)
  inv_wu2_plus_wv2.index_put_({0, 0}, 0.0);  // DC component has zero potential
  wu_by_wu2_plus_wv2_half = wu.mul(inv_wu2_plus_wv2).mul_(0.5);
  wv_by_wu2_plus_wv2_half = wv.mul(inv_wu2_plus_wv2).mul_(0.5);
}

torch::Tensor LShapeElectricPotential::forward(const torch::Tensor& segment_pos, const torch::Tensor& segment_size_x,
                                               const torch::Tensor& segment_size_y, const torch::Tensor& segment_is_horizontal,
                                               const torch::Tensor& segment_weight) {
  if (segment_pos.scalar_type() != torch::kFloat32) unsupported("float64 L-shape segments");
  const int64_t num_segments = segment_size_x.numel();
  if (num_segments == 0) return torch::zeros({1}, segment_pos.options().requires_grad(true));
  if (!bin_center_x.defined()) init_bins();
  if (!dct2) init_dct();
  for (auto* t : {&bin_center_x, &bin_center_y, &padding_mask, &initial_density_map, &inv_wu2_plus_wv2,
                 &wu_by_wu2_plus_wv2_half, &wv_by_wu2_plus_wv2_half})
    *t = t->to(segment_pos.device());
  if (targets.supply_original_h.device() != segment_pos.device()) update_targets(targets);
  if (!segment_is_horizontal.defined() || segment_is_horizontal.numel() != num_segments) {
    unsupported("L-shape electric potential without H/V segment directions");
  }
  return SegmentElectricPotentialFunction::apply(segment_pos, this, segment_size_x, segment_size_y, segment_is_horizontal,
                                                 segment_weight);
}

// ---------------------------------------------------------------------------
// LShapeRoutabilityOp

LShapeRoutabilityOp::LShapeRoutabilityOp(const MacroPlaceDB& placedb, const PlaceOptConfig& cfg, double wire_width_,
                                         int64_t num_bins_x, int64_t num_bins_y, const LShapeTargets& targets)
    : wire_width(wire_width_), placedb_(placedb) {
  gradient_mode = cfg.l_shape.l_shape_gradient_mode;
  if (gradient_mode != "translation" && gradient_mode != "full") {
    throw std::invalid_argument("l_shape_gradient_mode must be translation or full");
  }
  if (gradient_mode == "full") unsupported("l_shape_gradient_mode=full");
  std::clog << "L-shape gradient mode=" << gradient_mode << "\n";
  if (cfg.l_shape.soft_l_assignment) unsupported("soft_l_assignment");
  if (cfg.l_shape.l_shape_fast_mode) unsupported("l_shape_fast_mode");
  if (cfg.l_shape.l_shape_capacity_al_enable) unsupported("l_shape_capacity_al_enable");
  if (cfg.l_shape.l_shape_boundary_source_enable) unsupported("l_shape_boundary_source_enable");
  if (cfg.l_shape.l_shape_use_ggr_topology) unsupported("l_shape_use_ggr_topology");
  const bool deterministic = cfg.device.deterministic_flag;
  deterministic_flag_ = deterministic;
  prefix_kernel_flag = cfg.l_shape.l_shape_prefix_kernel_flag;
  midpoint_anchor_flag = cfg.l_shape.l_shape_midpoint_anchor_flag;
  length_grad_flag = cfg.l_shape.l_shape_length_grad_flag;
  physical_calibration_flag = cfg.l_shape.l_shape_physical_calibration_flag;
  const double bin_size_x = (placedb.xh - placedb.xl) / num_bins_x;
  const double bin_size_y = (placedb.yh - placedb.yl) / num_bins_y;
  // electric density mode with blockage initial density: directional
  // track-space widths of one bin
  segment_builder = std::make_unique<LShapeSegmentOp>(wire_width, bin_size_y, bin_size_x, true, deterministic, midpoint_anchor_flag);
  const bool clamp_init = cfg.routability.fast_egr_l_shape_flag && cfg.routability.fast_egr_clamp_initial_density;
  density_op = std::make_unique<LShapeElectricPotential>(placedb, num_bins_x, num_bins_y, targets, deterministic,
                                                         prefix_kernel_flag, physical_calibration_flag, clamp_init);
  overflow_op = std::make_unique<LShapeElectricOverflow>(placedb, num_bins_x, num_bins_y, deterministic);
  // the routing grid box for the out-of-bound check
  xl_ = placedb.routing_grid_xl;
  yl_ = placedb.routing_grid_yl;
  xh_ = placedb.routing_grid_xh;
  yh_ = placedb.routing_grid_yh;
}

void LShapeRoutabilityOp::update_targets(const LShapeTargets& targets) {
  density_op->update_targets(targets);
  segment_builder->reset_cache();
  fallback_l_directions_ = torch::Tensor();
}

LShapeRoutabilityOp::Tree LShapeRoutabilityOp::live_tree(const torch::Tensor& pos, SteinerTopo& steiner_topo_op, PinPos& pin_pos_op) {
  const int64_t num_nodes = pos.numel() / 2;
  const int64_t num_movable = std::min<int64_t>(placedb_.num_movable_nodes(), num_nodes);
  if (!pos.is_cuda() || (oob_check_counter_++ % 30 == 0)) {
    torch::NoGradGuard no_grad;
    auto pos_x = pos.slice(0, 0, num_movable), pos_y = pos.slice(0, num_nodes, num_nodes + num_movable);
    const auto oob = ((pos_x < xl_) | (pos_x > xh_) | (pos_y < yl_) | (pos_y > yh_)).sum().item<int64_t>();
    if (oob > 0) {
      const double max_dx = torch::max(torch::clamp_min(xl_ - pos_x, 0), torch::clamp_min(pos_x - xh_, 0)).max().item<double>();
      const double max_dy = torch::max(torch::clamp_min(yl_ - pos_y, 0), torch::clamp_min(pos_y - yh_, 0)).max().item<double>();
      std::clog << "WARNING: L-shape: pos OOB " << oob << "/" << num_movable << " (max_dx=" << max_dx << ", max_dy=" << max_dy
                << ")\n";
    }
  }
  auto pin_pos = pin_pos_op(pos);
  const int64_t num_pins = pin_pos.numel() / 2;
  pin_pos = torch::cat({pin_pos.slice(0, 0, num_pins).clamp(xl_, xh_), pin_pos.slice(0, num_pins).clamp(yl_, yh_)});
  auto [newx, newy] = steiner_topo_op(pin_pos.contiguous());
  Tree tree{newx, newy, steiner_topo_op.flat_pin_from, steiner_topo_op.flat_pin_to, steiner_topo_op.edge_l_directions};
  if (!tree.l_directions.defined()) {
    // _get_fallback_l_directions: H_FIRST without soft assignment
    if (!fallback_l_directions_.defined() || fallback_l_directions_.numel() != tree.flat_from.numel()) {
      fallback_l_directions_ = torch::full({tree.flat_from.numel()}, static_cast<int>(H_FIRST), torch::kInt32);
    }
    tree.l_directions = fallback_l_directions_;
  }
  return tree;
}

namespace {

torch::Tensor sample_face_node_h(const torch::Tensor& pot_h, double xl, double yl, double dx, double dy,
                                 int64_t nx, int64_t ny, const torch::Tensor& px, const torch::Tensor& py) {
  auto node_h = pot_h.new_empty({nx + 1, ny});
  node_h.select(0, 0).copy_(pot_h.select(0, 0));
  if (nx >= 2) {
    node_h.slice(0, 1, nx).copy_(0.5 * (pot_h.slice(0, 0, nx - 1) + pot_h.slice(0, 1, nx)));
  }
  node_h.select(0, nx).copy_(pot_h.select(0, nx - 1));

  auto ux = ((px - xl) / std::max(dx, 1.0e-12)).clamp(0.0, static_cast<double>(nx));
  auto kx = ux.floor().to(torch::kLong).clamp(0, std::max<int64_t>(nx - 1, 0));
  auto tx = (ux - kx.to(ux.scalar_type())).to(pot_h.scalar_type());

  auto by = ((py - yl) / std::max(dy, 1.0e-12) - 0.5).clamp(0.0, std::max(static_cast<double>(ny) - 1.0001, 0.0));
  auto ly0 = by.to(torch::kLong);
  auto ly1 = (ly0 + 1).clamp_max(std::max<int64_t>(ny - 1, 0));
  auto wy = (by - ly0.to(by.scalar_type())).to(pot_h.scalar_type());

  auto v0 = node_h.index({kx, ly0}) * (1.0 - tx) + node_h.index({kx + 1, ly0}) * tx;
  auto v1 = node_h.index({kx, ly1}) * (1.0 - tx) + node_h.index({kx + 1, ly1}) * tx;
  return (v0 * (1.0 - wy) + v1 * wy).to(px.scalar_type());
}

torch::Tensor sample_face_node_v(const torch::Tensor& pot_v, double xl, double yl, double dx, double dy,
                                 int64_t nx, int64_t ny, const torch::Tensor& px, const torch::Tensor& py) {
  auto node_v = pot_v.new_empty({nx, ny + 1});
  node_v.select(1, 0).copy_(pot_v.select(1, 0));
  if (ny >= 2) {
    node_v.slice(1, 1, ny).copy_(0.5 * (pot_v.slice(1, 0, ny - 1) + pot_v.slice(1, 1, ny)));
  }
  node_v.select(1, ny).copy_(pot_v.select(1, ny - 1));

  auto bx = ((px - xl) / std::max(dx, 1.0e-12) - 0.5).clamp(0.0, std::max(static_cast<double>(nx) - 1.0001, 0.0));
  auto kx0 = bx.to(torch::kLong);
  auto kx1 = (kx0 + 1).clamp_max(std::max<int64_t>(nx - 1, 0));
  auto wx = (bx - kx0.to(bx.scalar_type())).to(pot_v.scalar_type());

  auto uy = ((py - yl) / std::max(dy, 1.0e-12)).clamp(0.0, static_cast<double>(ny));
  auto ly = uy.floor().to(torch::kLong).clamp(0, std::max<int64_t>(ny - 1, 0));
  auto ty = (uy - ly.to(uy.scalar_type())).to(pot_v.scalar_type());

  auto v0 = node_v.index({kx0, ly}) * (1.0 - ty) + node_v.index({kx0, ly + 1}) * ty;
  auto v1 = node_v.index({kx1, ly}) * (1.0 - ty) + node_v.index({kx1, ly + 1}) * ty;
  return (v0 * (1.0 - wx) + v1 * wx).to(py.scalar_type());
}

}  // namespace

torch::Tensor LShapeRoutabilityOp::compute_leibniz_length_surrogate(
    const torch::Tensor& newx, const torch::Tensor& newy,
    const torch::Tensor& flat_from, const torch::Tensor& flat_to,
    const LShapeSegmentOp::Segments& segments, const torch::Tensor& segment_pos,
    int mode) const {
  if (!density_op) return {};
  const auto& pot_h = density_op->last_potential_map_h;
  const auto& pot_v = density_op->last_potential_map_v;
  if (!pot_h.defined() || !pot_v.defined()) return {};
  const int64_t num_seg = segments.num_segments;
  const int64_t num_edges = flat_from.numel();
  if (num_seg <= 0 || num_edges <= 0 || !segments.segment_edge_idx.defined()) return {};

  torch::Tensor f_sel, t_sel, cx_sel, cy_sel;
  {
    torch::NoGradGuard no_grad;
    const auto dev = pot_h.device();
    const auto f32_opts = torch::TensorOptions().device(dev).dtype(torch::kFloat32);
    auto X1 = segment_pos.slice(0, 0, num_seg).detach().to(f32_opts);
    auto Y1 = segment_pos.slice(0, num_seg, 2 * num_seg).detach().to(f32_opts);
    auto sx = segments.segment_size_x.slice(0, 0, num_seg).detach().to(f32_opts);
    auto sy = segments.segment_size_y.slice(0, 0, num_seg).detach().to(f32_opts);
    auto X2 = X1 + sx;
    auto Y2 = Y1 + sy;
    auto Xc = 0.5 * (X1 + X2);
    auto Yc = 0.5 * (Y1 + Y2);
    auto is_h = segments.segment_is_horizontal.slice(0, 0, num_seg).to(dev, torch::kBool);
    auto w_seg = segments.segment_weight.defined() && segments.segment_weight.numel() >= num_seg
                     ? segments.segment_weight.slice(0, 0, num_seg).detach().to(f32_opts)
                     : torch::ones_like(X1);

    const double xl = density_op->xl, yl = density_op->yl;
    const double dx = density_op->bin_size_x, dy = density_op->bin_size_y;
    const int64_t nx = density_op->num_bins_x, ny = density_op->num_bins_y;
    const double xh_grid = xl + static_cast<double>(nx) * dx;
    const double yh_grid = yl + static_cast<double>(ny) * dy;

    auto in_grid = (sx > 0.0) & (sy > 0.0) & (X2 > xl) & (X1 < xh_grid) & (Y2 > yl) & (Y1 < yh_grid) & (w_seg > 0.0);
    const bool use_cm_subtract = (mode == 2);

    auto ph = pot_h.detach().clamp_min(0.0);
    auto pv = pot_v.detach().clamp_min(0.0);
    auto h_active = is_h & in_grid;
    auto v_active = (~is_h) & in_grid;

    auto vx1 = ((X1 >= xl) & (X1 <= xh_grid)).to(torch::kFloat32);
    auto vx2 = ((X2 >= xl) & (X2 <= xh_grid)).to(torch::kFloat32);
    auto phi_h1 = sample_face_node_h(ph, xl, yl, dx, dy, nx, ny, X1, Yc) * vx1;
    auto phi_h2 = sample_face_node_h(ph, xl, yl, dx, dy, nx, ny, X2, Yc) * vx2;
    torch::Tensor phi_h_term;
    if (use_cm_subtract) {
      auto phi_min = torch::minimum(phi_h1, phi_h2);
      phi_h_term = (phi_h1 - phi_min) + (phi_h2 - phi_min);
    } else {
      phi_h_term = phi_h1 + phi_h2;
    }
    auto c_h = torch::where(h_active, 0.5 * w_seg * sy * phi_h_term, torch::zeros_like(X1));

    auto vy1 = ((Y1 >= yl) & (Y1 <= yh_grid)).to(torch::kFloat32);
    auto vy2 = ((Y2 >= yl) & (Y2 <= yh_grid)).to(torch::kFloat32);
    auto phi_v1 = sample_face_node_v(pv, xl, yl, dx, dy, nx, ny, Xc, Y1) * vy1;
    auto phi_v2 = sample_face_node_v(pv, xl, yl, dx, dy, nx, ny, Xc, Y2) * vy2;
    torch::Tensor phi_v_term;
    if (use_cm_subtract) {
      auto phi_min = torch::minimum(phi_v1, phi_v2);
      phi_v_term = (phi_v1 - phi_min) + (phi_v2 - phi_min);
    } else {
      phi_v_term = phi_v1 + phi_v2;
    }
    auto c_v = torch::where(v_active, 0.5 * w_seg * sx * phi_v_term, torch::zeros_like(X1));

    auto eidx_raw = segments.segment_edge_idx.slice(0, 0, num_seg).to(dev, torch::kLong);
    auto valid_seg_e = (eidx_raw >= 0) & (eidx_raw < num_edges);
    auto safe_eidx = eidx_raw.clamp(0, std::max<int64_t>(num_edges - 1, 0));
    c_h = torch::where(valid_seg_e, c_h, torch::zeros_like(c_h));
    c_v = torch::where(valid_seg_e, c_v, torch::zeros_like(c_v));

    auto edge_cx = torch::zeros({num_edges}, f32_opts);
    auto edge_cy = torch::zeros({num_edges}, f32_opts);
    edge_cx.index_add_(0, safe_eidx, c_h);
    edge_cy.index_add_(0, safe_eidx, c_v);

    const int64_t n_vert = std::min(newx.numel(), newy.numel());
    auto f_dev = flat_from.to(newx.device(), torch::kLong);
    auto t_dev = flat_to.to(newx.device(), torch::kLong);
    auto valid_e = (f_dev >= 0) & (t_dev >= 0) & (f_dev < n_vert) & (t_dev < n_vert);
    f_sel = f_dev.clamp(0, std::max<int64_t>(n_vert - 1, 0));
    t_sel = t_dev.clamp(0, std::max<int64_t>(n_vert - 1, 0));
    cx_sel = torch::where(valid_e, edge_cx.to(newx.options()), torch::zeros({num_edges}, newx.options()));
    cy_sel = torch::where(valid_e, edge_cy.to(newy.options()), torch::zeros({num_edges}, newy.options()));
  }
  auto dx_live = torch::abs(newx.index_select(0, t_sel) - newx.index_select(0, f_sel));
  auto dy_live = torch::abs(newy.index_select(0, t_sel) - newy.index_select(0, f_sel));
  return (cx_sel * dx_live + cy_sel * dy_live).sum();
}

torch::Tensor LShapeRoutabilityOp::forward(const torch::Tensor& pos, SteinerTopo& steiner_topo_op, PinPos& pin_pos_op) {
  auto tree = live_tree(pos, steiner_topo_op, pin_pos_op);
  if (!tree.flat_from.defined() || !tree.flat_to.defined()) {
    std::clog << "WARNING: Steiner edges not available, returning zero cost\n";
    return torch::zeros({1}, pos.options().requires_grad(true));
  }
  auto segments = (*segment_builder)(tree.newx, tree.newy, tree.flat_from, tree.flat_to, tree.l_directions);
  if (segments.num_segments == 0) {
    std::clog << "WARNING: No valid segments built\n";
    return torch::zeros({1}, pos.options().requires_grad(true));
  }
  auto segment_pos = torch::cat({segments.segment_llx, segments.segment_lly});
  auto cost = density_op->forward(segment_pos, segments.segment_size_x, segments.segment_size_y,
                                  segments.segment_is_horizontal, segments.segment_weight);
  if (length_grad_flag > 0 && midpoint_anchor_flag == 1) {
    auto len_surr = compute_leibniz_length_surrogate(tree.newx, tree.newy, tree.flat_from, tree.flat_to,
                                                     segments, segment_pos, length_grad_flag);
    if (len_surr.defined()) {
      len_surr = len_surr.to(cost.options());
      cost = cost + (len_surr - len_surr.detach());
    }
  }
  return cost;
}

std::array<torch::Tensor, 3> LShapeRoutabilityOp::get_density_map(const torch::Tensor& pos, SteinerTopo& steiner_topo_op,
                                                                  PinPos& pin_pos_op) {
  auto tree = live_tree(pos, steiner_topo_op, pin_pos_op);
  const auto nbx = density_op->num_bins_x, nby = density_op->num_bins_y;
  if (!tree.flat_from.defined() || !tree.flat_to.defined()) return {torch::zeros({nbx, nby}, pos.options()), {}, {}};
  auto segments = (*segment_builder)(tree.newx, tree.newy, tree.flat_from, tree.flat_to, tree.l_directions);
  if (segments.num_segments == 0) return {torch::zeros({nbx, nby}, pos.options()), {}, {}};
  if (prefix_kernel_flag && segments.segment_is_horizontal.defined()
      && segments.segment_is_horizontal.numel() == segments.num_segments
      && prefix_segment::has_backend(segments.segment_llx.device())) {
    auto ratio = segments.segment_weight.defined() ? segments.segment_weight : torch::ones_like(segments.segment_size_x);
    auto [density_map_h, density_map_v] = prefix_segment::scatter_hv(
        torch::cat({segments.segment_llx, segments.segment_lly}), segments.segment_size_x, segments.segment_size_y,
        ratio, segments.segment_is_horizontal, density_op->xl, density_op->yl, density_op->bin_size_x,
        density_op->bin_size_y, nbx, nby, deterministic_flag_);
    return {density_map_h + density_map_v, density_map_h, density_map_v};
  }
  // _compute_density_map_from_subset through overflow_op (bin-clamped sizes)
  auto density_of = [&](const torch::Tensor& mask) {
    if (!mask.defined()) {
      return overflow_op->compute_density_map(torch::cat({segments.segment_llx, segments.segment_lly}), segments.segment_size_x,
                                              segments.segment_size_y, segments.segment_weight);
    }
    if (!mask.any().item<bool>()) return torch::zeros({nbx, nby}, segments.segment_llx.options());
    return overflow_op->compute_density_map(
        torch::cat({segments.segment_llx.index({mask}), segments.segment_lly.index({mask})}),
        segments.segment_size_x.index({mask}), segments.segment_size_y.index({mask}), segments.segment_weight.index({mask}));
  };
  auto density_map = density_of(torch::Tensor());
  auto mask_h = segments.segment_is_horizontal.to(torch::kBool);
  return {density_map, density_of(mask_h), density_of(~mask_h)};
}

}  // namespace ecc_placeopt::ops
