// Shared __call__ of dreamplace/ops/{k_reorder,independent_set_matching,
// global_swap}/*.py and ops/utility/star_pairs.py.

#include <ecc_placeopt/ops/detailed_place/detailed_place_op.h>

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace ecc_placeopt::ops {

std::optional<StarPairCSR> scale_star_pairs(const std::optional<StarPairCSR>& star_pairs, double scale_factor) {
  if (!star_pairs || !star_pairs->defined()) return std::nullopt;
  if (scale_factor == 1.0) return star_pairs;
  StarPairCSR out = *star_pairs;
  out.coeff_b = out.coeff_b * scale_factor;
  return out;
}

std::array<torch::Tensor, 5> unpack_star_pairs_for_cpp(const torch::Tensor& pos,
                                                       const std::optional<StarPairCSR>& star_pairs) {
  if (!star_pairs || !star_pairs->defined()) {
    auto empty_i32 = torch::empty({0}, pos.options().dtype(torch::kInt32));
    auto empty_f = torch::empty({0}, pos.options());
    return {empty_i32, empty_i32, empty_i32, empty_f, empty_f};
  }
  if (pos.is_cuda()) {
    throw std::runtime_error(
        "StarTdp 1st+2nd-order star_pairs detailed placement is only implemented on CPU; "
        "pass CPU tensors or disable star_tdp DP mode on CUDA.");
  }
  return {
      star_pairs->node_start.to(pos.device(), torch::kInt32).contiguous(),
      star_pairs->self_pin.to(pos.device(), torch::kInt32).contiguous(),
      star_pairs->other_pin.to(pos.device(), torch::kInt32).contiguous(),
      star_pairs->coeff_a.to(pos.device(), pos.scalar_type()).contiguous(),
      star_pairs->coeff_b.to(pos.device(), pos.scalar_type()).contiguous(),
  };
}

DetailedPlaceArgs DetailedPlaceArgs::clone_to_cpu() const {
  auto cpu_clone = [](const torch::Tensor& t) {
    return t.defined() ? t.detach().to(torch::kCPU).clone().contiguous() : torch::Tensor();
  };
  return DetailedPlaceArgs{
      cpu_clone(node_size_x), cpu_clone(node_size_y), cpu_clone(flat_region_boxes),
      cpu_clone(flat_region_boxes_start), cpu_clone(node2fence_region_map),
      cpu_clone(flat_net2pin_map), cpu_clone(flat_net2pin_start_map), cpu_clone(pin2net_map),
      cpu_clone(flat_node2pin_map), cpu_clone(flat_node2pin_start_map), cpu_clone(pin2node_map),
      cpu_clone(pin_offset_x), cpu_clone(pin_offset_y), cpu_clone(net_mask),
      xl, yl, xh, yh, site_width, row_height,
      num_bins_x, num_bins_y, num_movable_nodes, num_terminal_NIs, num_filler_nodes,
      cpu_clone(row_is_fs), cpu_clone(node_is_fs)};
}

torch::Tensor DetailedPlaceOp::operator()(const torch::Tensor& pos, double scale_factor,
                                          const DetailedPlaceGuidance* guidance) {
  torch::NoGradGuard no_grad;
  auto p = pos.detach();
  auto& a = args;

  torch::Tensor nw;
  torch::Tensor nmd;
  std::optional<StarPairCSR> sp;
  if (guidance) {
    if (guidance->net_weights.defined() && guidance->net_weights.numel() > 0) {
      nw = guidance->net_weights.detach().to(p.device(), p.scalar_type()).contiguous();
    }
    if (guidance->node_max_disp.defined() && guidance->node_max_disp.numel() > 0) {
      nmd = guidance->node_max_disp.detach().to(p.device(), p.scalar_type()).clone().contiguous();
    }
    if (guidance->star_pairs && guidance->star_pairs->defined()) {
      sp = guidance->star_pairs;
    }
  }
  if (!nw.defined()) nw = torch::empty({0}, p.options());
  if (!nmd.defined()) nmd = torch::empty({0}, p.options());

  if (scale_factor != 1.0) {
    const double inv_scale_factor = 1.0 / scale_factor;
    std::clog << "scale coodindate system by " << inv_scale_factor << " for refinement\n";
    p.mul_(inv_scale_factor).round_();
    a.node_size_x.mul_(inv_scale_factor).round_();
    a.node_size_y.mul_(inv_scale_factor).round_();
    a.flat_region_boxes.mul_(inv_scale_factor).round_();
    a.pin_offset_x.mul_(inv_scale_factor);
    a.pin_offset_y.mul_(inv_scale_factor);
    for (double* v : {&a.xl, &a.yl, &a.xh, &a.yh, &a.site_width, &a.row_height}) {
      *v = std::nearbyint(*v * inv_scale_factor);
    }
    if (nmd.numel() > 0) {
      nmd = torch::where(nmd >= 0.0, nmd * inv_scale_factor, nmd).contiguous();
    }
    sp = scale_star_pairs(sp, scale_factor);
  }
  auto out = run(p, nw, nmd, sp);
  // scale back
  if (scale_factor != 1.0) {
    std::clog << "scale back by " << scale_factor << "\n";
    p.mul_(scale_factor);
    a.node_size_x.mul_(scale_factor);
    a.node_size_y.mul_(scale_factor);
    a.flat_region_boxes.mul_(scale_factor);
    a.pin_offset_x.mul_(scale_factor);
    a.pin_offset_y.mul_(scale_factor);
    for (double* v : {&a.xl, &a.yl, &a.xh, &a.yh, &a.site_width, &a.row_height}) *v = *v * scale_factor;
    out.mul_(scale_factor);
  }
  return out;
}

}  // namespace ecc_placeopt::ops
