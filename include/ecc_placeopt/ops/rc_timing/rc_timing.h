#pragma once

/// dreamplace/ops/rc_timing/rc_timing.py: CPU RC moments and autograd.
/// C in pF, R in ohms, delay in ps, beta/impulse in ps^2.

#include <ecc_placeopt/tensor_identity.h>
#include <torch/torch.h>

#include <array>
#include <memory>
#include <optional>

namespace ecc_placeopt::ops {

class GRParasitics;

struct LoadOpFunction : public torch::autograd::Function<LoadOpFunction> {
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx, const torch::Tensor& cap,
                                const torch::Tensor& pin_start, const torch::Tensor& pin_to,
                                const torch::Tensor& topo, const torch::Tensor& topo_start);
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                 torch::autograd::variable_list gradients);
};

struct DelayOpFunction : public torch::autograd::Function<DelayOpFunction> {
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx, const torch::Tensor& res,
                                const torch::Tensor& load, const torch::Tensor& parent,
                                const torch::Tensor& topo, const torch::Tensor& topo_start);
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                 torch::autograd::variable_list gradients);
};

struct LDelayOpFunction : public torch::autograd::Function<LDelayOpFunction> {
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx, const torch::Tensor& cap,
                                const torch::Tensor& delay, const torch::Tensor& pin_start,
                                const torch::Tensor& pin_to, const torch::Tensor& topo, const torch::Tensor& topo_start);
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                 torch::autograd::variable_list gradients);
};

struct BetaOpFunction : public torch::autograd::Function<BetaOpFunction> {
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx, const torch::Tensor& res,
                                const torch::Tensor& ldelay, const torch::Tensor& parent,
                                const torch::Tensor& topo, const torch::Tensor& topo_start);
  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                 torch::autograd::variable_list gradients);
};

struct RCTreeValues {
  torch::Tensor load, delay, ldelay, beta, impulse;
};

RCTreeValues evaluate_rc_tree(const torch::Tensor& cap, const torch::Tensor& resistance,
                               const torch::Tensor& parent, const torch::Tensor& child_start,
                               const torch::Tensor& children, const torch::Tensor& topo, const torch::Tensor& topo_start);

/// Each mode array follows Python's generic, rise, fall insertion order.
using RCModes = std::array<torch::Tensor, 3>;
struct RCValues {
  RCModes pin_caps, loads, delays, ldelays, betas, impulses;
};

class RCTiming {
 public:
  RCTiming(double r_unit = 1.0, double c_unit = 1.0, double scale_factor = 1.0, double dbu = 1.0)
      : r_unit(r_unit), c_unit(c_unit), scale_factor(scale_factor), dbu(dbu) {}

  RCValues forward(const torch::Tensor& new_x, const torch::Tensor& new_y,
                     const torch::Tensor& net_flat_topo_sort, const torch::Tensor& net_flat_topo_sort_start,
                     const torch::Tensor& pin_fa, const torch::Tensor& flat_pin_to_start,
                     const torch::Tensor& flat_pin_to, const torch::Tensor& flat_pin_from,
                     const torch::Tensor& pin_caps_base, const torch::Tensor& pin_rcaps_base,
                     const torch::Tensor& pin_fcaps_base);
  RCValues forward(const torch::Tensor& base, const torch::Tensor& rise, const torch::Tensor& fall);

  double r_unit, c_unit, scale_factor, dbu;
  torch::Tensor flat_pin_to_res, net_cap, edge_resistance;
  RCModes delays, loads, ldelays, betas, impulses;
  std::shared_ptr<GRParasitics> frozen_gr;

 private:
  struct DeviceTopologyCache {
    std::optional<torch::Device> device;
    int64_t num_vertices = -1;
    TensorIdentity topo_id, topo_start_id, pin_fa_id, child_start_id, children_id, parents_id;
    torch::Tensor topo, topo_start, pin_fa, child_start, children;
    torch::Tensor parents_long, children_long;
  };
  std::optional<DeviceTopologyCache> device_cache_;
};

}  // namespace ecc_placeopt::ops
