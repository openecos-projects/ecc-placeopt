// Port of dreamplace/ops/rc_timing/rc_timing.py. The native kernels keep their
// original bottom-up/top-down traversal, floating operations and gradients.

#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/device_dispatch.h>
#include <ecc_placeopt/ops/net_subgraph_timing/segment_count_live_geometry.h>
#include <ecc_placeopt/ops/rc_timing/rc_timing.h>
#include <ecc_placeopt/ops/gr_parasitics/gr_parasitics.h>

#include "rc_timing/src/rc_timing.hh"

#include <algorithm>
#include <stdexcept>

namespace ecc_placeopt::ops {

using torch::autograd::AutogradContext;
using torch::autograd::variable_list;

torch::Tensor LoadOpFunction::forward(AutogradContext* ctx, const torch::Tensor& cap,
                                      const torch::Tensor& pin_start, const torch::Tensor& pin_to,
                                      const torch::Tensor& topo, const torch::Tensor& topo_start) {
  auto c = cap.contiguous();
  auto ps = pin_start.to(c.device(), torch::kInt).contiguous();
  auto pt = pin_to.to(c.device(), torch::kInt).contiguous();
  auto tp = topo.to(c.device(), torch::kInt).contiguous();
  auto tps = topo_start.to(c.device(), torch::kInt).contiguous();
  auto load = ECC_PLACEOPT_NATIVE_DISPATCH(c, load_forward_cpp, load_forward_cuda, c, ps, pt, tp, tps);
  ctx->save_for_backward({ps, pt, tp, tps});
  return load;
}

variable_list LoadOpFunction::backward(AutogradContext* ctx, variable_list gradients) {
  if (!ctx->needs_input_grad(0)) return {{}, {}, {}, {}, {}};
  auto s = ctx->get_saved_variables();
  auto g = gradients[0].contiguous();
  return {ECC_PLACEOPT_NATIVE_DISPATCH(g, load_backward_cpp, load_backward_cuda, g, s[0], s[1], s[2], s[3]),
          {}, {}, {}, {}};
}

torch::Tensor DelayOpFunction::forward(AutogradContext* ctx, const torch::Tensor& res,
                                       const torch::Tensor& load, const torch::Tensor& parent,
                                       const torch::Tensor& topo, const torch::Tensor& topo_start) {
  auto r = res.contiguous();
  auto l = load.contiguous();
  auto p = parent.to(r.device(), torch::kInt).contiguous();
  auto tp = topo.to(r.device(), torch::kInt).contiguous();
  auto tps = topo_start.to(r.device(), torch::kInt).contiguous();
  auto delay = ECC_PLACEOPT_NATIVE_DISPATCH(r, delay_forward_cpp, delay_forward_cuda, r, l, p, tp, tps);
  ctx->save_for_backward({r, l, p, tp, tps});
  return delay;
}

variable_list DelayOpFunction::backward(AutogradContext* ctx, variable_list gradients) {
  if (!ctx->needs_input_grad(0) && !ctx->needs_input_grad(1)) return {{}, {}, {}, {}, {}};
  auto s = ctx->get_saved_variables();
  auto g = gradients[0].contiguous();
  auto grad = ECC_PLACEOPT_NATIVE_DISPATCH(g, delay_backward_cpp, delay_backward_cuda, g, s[0], s[1], s[2], s[3], s[4]);
  return {ctx->needs_input_grad(0) ? grad[0] : torch::Tensor(),
          ctx->needs_input_grad(1) ? grad[1] : torch::Tensor(), {}, {}, {}};
}

torch::Tensor LDelayOpFunction::forward(AutogradContext* ctx, const torch::Tensor& cap,
                                        const torch::Tensor& delay, const torch::Tensor& pin_start,
                                        const torch::Tensor& pin_to, const torch::Tensor& topo,
                                        const torch::Tensor& topo_start) {
  auto c = cap.contiguous();
  auto d = delay.contiguous();
  auto ps = pin_start.to(c.device(), torch::kInt).contiguous();
  auto pt = pin_to.to(c.device(), torch::kInt).contiguous();
  auto tp = topo.to(c.device(), torch::kInt).contiguous();
  auto tps = topo_start.to(c.device(), torch::kInt).contiguous();
  auto ldelay = ECC_PLACEOPT_NATIVE_DISPATCH(c, ldelay_forward_cpp, ldelay_forward_cuda, c, d, ps, pt, tp, tps);
  ctx->save_for_backward({c, d, ps, pt, tp, tps});
  return ldelay;
}

variable_list LDelayOpFunction::backward(AutogradContext* ctx, variable_list gradients) {
  if (!ctx->needs_input_grad(0) && !ctx->needs_input_grad(1)) return {{}, {}, {}, {}, {}, {}};
  auto s = ctx->get_saved_variables();
  auto g = gradients[0].contiguous();
  auto grad = ECC_PLACEOPT_NATIVE_DISPATCH(g, ldelay_backward_cpp, ldelay_backward_cuda, g, s[0], s[1], s[2], s[3], s[4], s[5]);
  return {ctx->needs_input_grad(0) ? grad[0] : torch::Tensor(),
          ctx->needs_input_grad(1) ? grad[1] : torch::Tensor(), {}, {}, {}, {}};
}

torch::Tensor BetaOpFunction::forward(AutogradContext* ctx, const torch::Tensor& res,
                                      const torch::Tensor& ldelay, const torch::Tensor& parent,
                                      const torch::Tensor& topo, const torch::Tensor& topo_start) {
  auto r = res.contiguous();
  auto ld = ldelay.contiguous();
  auto p = parent.to(r.device(), torch::kInt).contiguous();
  auto tp = topo.to(r.device(), torch::kInt).contiguous();
  auto tps = topo_start.to(r.device(), torch::kInt).contiguous();
  auto beta = ECC_PLACEOPT_NATIVE_DISPATCH(r, beta_forward_cpp, beta_forward_cuda, r, ld, p, tp, tps);
  ctx->save_for_backward({r, ld, p, tp, tps});
  return beta;
}

variable_list BetaOpFunction::backward(AutogradContext* ctx, variable_list gradients) {
  if (!ctx->needs_input_grad(0) && !ctx->needs_input_grad(1)) return {{}, {}, {}, {}, {}};
  auto s = ctx->get_saved_variables();
  auto g = gradients[0].contiguous();
  auto grad = ECC_PLACEOPT_NATIVE_DISPATCH(g, beta_backward_cpp, beta_backward_cuda, g, s[0], s[1], s[2], s[3], s[4]);
  return {ctx->needs_input_grad(0) ? grad[0] : torch::Tensor(),
          ctx->needs_input_grad(1) ? grad[1] : torch::Tensor(), {}, {}, {}};
}

RCTreeValues evaluate_rc_tree(const torch::Tensor& cap, const torch::Tensor& resistance,
                               const torch::Tensor& parent, const torch::Tensor& child_start,
                               const torch::Tensor& children, const torch::Tensor& topo, const torch::Tensor& topo_start) {
  auto load = LoadOpFunction::apply(cap, child_start, children, topo, topo_start);
  auto delay = DelayOpFunction::apply(resistance, load, parent, topo, topo_start);
  auto ldelay = LDelayOpFunction::apply(cap, delay, child_start, children, topo, topo_start);
  auto beta = BetaOpFunction::apply(resistance, ldelay, parent, topo, topo_start);
  auto twice_beta = 2 * beta;
  auto delay_squared = delay.pow(2);
  return {load, delay, ldelay, beta, twice_beta - delay_squared};
}

RCValues RCTiming::forward(const torch::Tensor& base, const torch::Tensor& rise, const torch::Tensor& fall) {
  TORCH_CHECK(frozen_gr, "A frozen GR RC snapshot is required");
  auto result = frozen_gr->forward(base, rise, fall);
  loads = result.loads; delays = result.delays; ldelays = result.ldelays;
  betas = result.betas; impulses = result.impulses;
  return result;
}

RCValues RCTiming::forward(const torch::Tensor& new_x, const torch::Tensor& new_y,
                            const torch::Tensor& topo, const torch::Tensor& topo_start,
                            const torch::Tensor& pin_fa, const torch::Tensor& child_start,
                            const torch::Tensor& children, const torch::Tensor& parents,
                            const torch::Tensor& pin_caps_base, const torch::Tensor& pin_rcaps_base,
                            const torch::Tensor& pin_fcaps_base) {
  if (frozen_gr) {
    return forward(pin_caps_base, pin_rcaps_base, pin_fcaps_base);
  }
  const auto dev = new_x.device();
  const auto num_total = new_x.size(0);
  const auto topo_id = TensorIdentity::capture(topo);
  const auto topo_start_id = TensorIdentity::capture(topo_start);
  const auto pin_fa_id = TensorIdentity::capture(pin_fa);
  const auto child_start_id = TensorIdentity::capture(child_start);
  const auto children_id = TensorIdentity::capture(children);
  const auto parents_id = TensorIdentity::capture(parents);
  if (!device_cache_ || !device_cache_->device || *device_cache_->device != dev
      || device_cache_->num_vertices != num_total
      || device_cache_->topo_id != topo_id || device_cache_->topo_start_id != topo_start_id
      || device_cache_->pin_fa_id != pin_fa_id || device_cache_->child_start_id != child_start_id
      || device_cache_->children_id != children_id || device_cache_->parents_id != parents_id) {
    auto p_view = parents.view({-1});
    auto c_view = children.view({-1});
    TORCH_CHECK(p_view.numel() == c_view.numel(), "live edge parents and children size mismatch");
    if (p_view.numel()) {
      const auto minimum = std::min(p_view.min().item<int64_t>(), c_view.min().item<int64_t>());
      const auto maximum = std::max(p_view.max().item<int64_t>(), c_view.max().item<int64_t>());
      if (minimum < 0 || maximum >= num_total) {
        throw std::out_of_range("live edge node ID is outside the coordinate domain");
      }
    }
    DeviceTopologyCache cache;
    cache.device = dev;
    cache.num_vertices = num_total;
    cache.topo_id = topo_id;
    cache.topo_start_id = topo_start_id;
    cache.pin_fa_id = pin_fa_id;
    cache.child_start_id = child_start_id;
    cache.children_id = children_id;
    cache.parents_id = parents_id;
    cache.topo = topo.to(dev, torch::kInt).contiguous();
    cache.topo_start = topo_start.to(dev, torch::kInt).contiguous();
    cache.pin_fa = pin_fa.to(dev, torch::kInt).contiguous();
    cache.child_start = child_start.to(dev, torch::kInt).contiguous();
    cache.children = children.to(dev, torch::kInt).contiguous();
    cache.parents_long = parents.to(dev, torch::kLong).view({-1}).contiguous();
    cache.children_long = children.to(dev, torch::kLong).view({-1}).contiguous();
    device_cache_ = std::move(cache);
  }
  const auto& tc = *device_cache_;
  auto geometry = build_live_edge_geometry(
      new_x, new_y, tc.parents_long, tc.children_long, r_unit, c_unit, scale_factor, dbu, false, false);
  auto net_caps = torch::zeros_like(new_x, new_x.options().dtype(pin_caps_base.scalar_type()));
  auto half_cap = geometry.edge_capacitance / 2;
  net_caps = torch::scatter_add(net_caps, 0, tc.parents_long, half_cap);
  net_caps = torch::scatter_add(net_caps, 0, tc.children_long, half_cap);
  auto to_res = torch::scatter(torch::zeros_like(new_x, geometry.edge_resistance.options()),
                                0, tc.children_long, geometry.edge_resistance);
  const RCModes bases{pin_caps_base, pin_rcaps_base, pin_fcaps_base};
  const bool check_impulse = !new_x.is_cuda() || runtime_env().validate_cuda_rc_impulse;
  RCValues values;
  for (size_t mode = 0; mode < bases.size(); ++mode) {
    auto base_cap = bases[mode];
    if (base_cap.device() != dev) base_cap = base_cap.to(dev);
    if (base_cap.size(0) < num_total) {
      base_cap = torch::cat({base_cap, torch::zeros({num_total - base_cap.size(0)}, base_cap.options())});
    } else if (base_cap.size(0) > num_total) {
      base_cap = base_cap.slice(0, 0, num_total);
    }
    values.pin_caps[mode] = base_cap + net_caps;
    auto result = evaluate_rc_tree(
        values.pin_caps[mode], to_res, tc.pin_fa, tc.child_start, tc.children, tc.topo, tc.topo_start);
    if (check_impulse) {
      TORCH_CHECK((result.impulse >= 0).all().item<bool>(), "Negative inner term detected in ",
                  std::array<const char*, 3>{"generic", "rise", "fall"}[mode], " mode");
    }
    values.loads[mode] = result.load;
    values.delays[mode] = result.delay;
    values.ldelays[mode] = result.ldelay;
    values.betas[mode] = result.beta;
    values.impulses[mode] = result.impulse;
  }
  flat_pin_to_res = to_res.clone().detach();
  net_cap = net_caps.clone().detach();
  edge_resistance = geometry.edge_resistance.clone().detach();
  delays = values.delays;
  loads = values.loads;
  ldelays = values.ldelays;
  betas = values.betas;
  impulses = values.impulses;
  return values;
}

}  // namespace ecc_placeopt::ops
