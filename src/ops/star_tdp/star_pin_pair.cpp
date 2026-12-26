#include <ecc_placeopt/ops/star_tdp/star_pin_pair.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ecc_placeopt::ops {

#if ECC_PLACEOPT_HAS_CUDA
std::pair<at::Tensor, at::Tensor> star_objective_cuda_launch(
    const at::Tensor& pin_pos, const at::Tensor& generic_caps,
    const at::Tensor& delay_weight, const at::Tensor& load_weight,
    const at::Tensor& drivers, const at::Tensor& sinks,
    const at::Tensor& net_pins, const at::Tensor& group_pair_start,
    const at::Tensor& group_pin_start,
    double r_unit, double c_unit, double units_per_um,
    int distance_mode, int geometry_mode, double gamma, bool need_grad);

std::pair<at::Tensor, at::Tensor> star_net_lse_objective_cuda_launch(
    const at::Tensor& pin_pos, const at::Tensor& group_load_weight,
    const at::Tensor& net_pins, const at::Tensor& group_pin_start,
    double units_per_um, double gamma, bool need_grad);

at::Tensor star_rowsum_cuda_launch(
    const at::Tensor& pin_pos, const at::Tensor& generic_caps,
    const at::Tensor& delay_weight, const at::Tensor& load_weight,
    const at::Tensor& pin_to_node,
    const at::Tensor& drivers, const at::Tensor& sinks,
    const at::Tensor& net_pins, const at::Tensor& group_pair_start,
    const at::Tensor& group_pin_start,
    int64_t num_nodes, int64_t num_movable,
    double r_unit, double c_unit, double units_per_um,
    int distance_mode, int geometry_mode, double gamma,
    int elmore_axes, bool full_linear_slope);

at::Tensor star_net_lse_rowsum_cuda_launch(
    const at::Tensor& pin_pos, const at::Tensor& group_load_weight,
    const at::Tensor& pin_to_node, const at::Tensor& net_pins,
    const at::Tensor& group_pin_start, int64_t num_nodes, int64_t num_movable,
    double units_per_um, double gamma);
#endif

namespace {

inline void axis_dist_and_grad(double d, StarDistance distance, double gamma, double inv_2g,
                               double& val, double& grad) {
  if (distance == StarDistance::L1) {
    val = std::abs(d);
    grad = d > 0.0 ? 1.0 : (d < 0.0 ? -1.0 : 0.0);
    return;
  }
  const double z = d * inv_2g;
  const double t = std::tanh(z);
  if (distance == StarDistance::WeightedAverage) {
    val = d * t;
    grad = t + z * (1.0 - t * t);
    return;
  }
  const double az = std::abs(z);
  val = (2.0 * gamma) * (az + std::log1p(std::exp(-2.0 * az)) - 0.693147180559945309417232121458176568);
  grad = t;
}

template <typename scalar_t>
inline double eval_net_lse_group_cpu(
    const scalar_t* px, const scalar_t* py, const int64_t* net_pins,
    int64_t pin_beg, int64_t pin_end, double net_load_w, double inv_u,
    double gamma, double inv_g, bool need_grad, scalar_t* gx, scalar_t* gy,
    std::vector<double>& wp_dyn, std::vector<double>& wm_dyn) {
  const int64_t m = pin_end - pin_beg;
  if (m < 2 || net_load_w == 0.0) return 0.0;
  double wp_stack[64], wm_stack[64];
  double* wp = wp_stack;
  double* wm = wm_stack;
  if (m > 64) {
    wp_dyn.resize(static_cast<size_t>(m));
    wm_dyn.resize(static_cast<size_t>(m));
    wp = wp_dyn.data();
    wm = wm_dyn.data();
  }
  const double scale = net_load_w * inv_u;
  const double zero_offset = 2.0 * gamma * std::log(static_cast<double>(m));
  double obj = 0.0;
  for (int axis = 0; axis != 2; ++axis) {
    const scalar_t* coords = axis == 0 ? px : py;
    scalar_t* g_axis = axis == 0 ? gx : gy;
    double max_c = -std::numeric_limits<double>::infinity();
    double min_c = std::numeric_limits<double>::infinity();
    for (int64_t i = 0; i < m; ++i) {
      const double c = static_cast<double>(coords[net_pins[pin_beg + i]]);
      if (c > max_c) max_c = c;
      if (c < min_c) min_c = c;
    }
    double sp = 0.0, sm = 0.0;
    for (int64_t i = 0; i < m; ++i) {
      const double c = static_cast<double>(coords[net_pins[pin_beg + i]]);
      const double ep = std::exp((c - max_c) * inv_g);
      const double em = std::exp((min_c - c) * inv_g);
      wp[i] = ep;
      wm[i] = em;
      sp += ep;
      sm += em;
    }
    obj += scale * ((max_c - min_c) + gamma * (std::log(sp) + std::log(sm)) - zero_offset);
    if (need_grad) {
      const double inv_sp = 1.0 / sp;
      const double inv_sm = 1.0 / sm;
      for (int64_t i = 0; i < m; ++i) {
        const int64_t pin = net_pins[pin_beg + i];
        g_axis[pin] += static_cast<scalar_t>(scale * (wp[i] * inv_sp - wm[i] * inv_sm));
      }
    }
  }
  return obj;
}

template <typename scalar_t>
inline void eval_net_lse_rowsum_group_cpu(
    const scalar_t* px, const scalar_t* py, const int64_t* pin_to_node,
    const int64_t* net_pins, int64_t pin_beg, int64_t pin_end,
    double net_load_w, int64_t num_movable, double inv_u, double gamma, double inv_g,
    double* out_x, double* out_y,
    std::vector<int64_t>& nodes_dyn, std::vector<uint8_t>& mov_dyn,
    std::vector<double>& exp_dyn, std::vector<double>& prob_dyn,
    std::vector<double>& pcurv_dyn, std::vector<double>& psum_dyn) {
  const int64_t m = pin_end - pin_beg;
  if (m < 2 || net_load_w == 0.0) return;
  int64_t nodes_stack[64];
  uint8_t mov_stack[64];
  int64_t* nodes = nodes_stack;
  uint8_t* mov = mov_stack;
  if (m > 64) {
    nodes_dyn.resize(static_cast<size_t>(m));
    mov_dyn.resize(static_cast<size_t>(m));
    nodes = nodes_dyn.data();
    mov = mov_dyn.data();
  }
  int64_t lo_node = std::numeric_limits<int64_t>::max();
  int64_t hi_node = std::numeric_limits<int64_t>::min();
  double movable_count = 0.0;
  for (int64_t i = 0; i < m; ++i) {
    const int64_t nd = pin_to_node[net_pins[pin_beg + i]];
    nodes[i] = nd;
    if (nd < lo_node) lo_node = nd;
    if (nd > hi_node) hi_node = nd;
    const uint8_t is_mov = (nd < num_movable) ? 1 : 0;
    mov[i] = is_mov;
    if (is_mov) movable_count += 1.0;
  }
  if (hi_node == lo_node || movable_count == 0.0) return;
  const double free_factor = std::min(2.0, std::max(1.0, movable_count));
  const double net_scale = std::abs(net_load_w) * inv_u;
  const double span_floor = 2.0 * gamma;

  double exp_stack[64], prob_stack[64], pcurv_stack[64], psum_stack[64];
  double* exp_arr = exp_stack;
  double* prob = prob_stack;
  double* pcurv = pcurv_stack;
  double* psum_pin = psum_stack;
  if (m > 64) {
    exp_dyn.resize(static_cast<size_t>(m));
    prob_dyn.resize(static_cast<size_t>(m));
    pcurv_dyn.resize(static_cast<size_t>(m));
    psum_dyn.resize(static_cast<size_t>(m));
    exp_arr = exp_dyn.data();
    prob = prob_dyn.data();
    pcurv = pcurv_dyn.data();
    psum_pin = psum_dyn.data();
  }

  for (int axis = 0; axis != 2; ++axis) {
    const scalar_t* coords = axis == 0 ? px : py;
    double* out_axis = axis == 0 ? out_x : out_y;
    double max_c = -std::numeric_limits<double>::infinity();
    double min_c = std::numeric_limits<double>::infinity();
    for (int64_t i = 0; i < m; ++i) {
      const double c = static_cast<double>(coords[net_pins[pin_beg + i]]);
      if (c > max_c) max_c = c;
      if (c < min_c) min_c = c;
      pcurv[i] = 0.0;
      psum_pin[i] = 0.0;
    }
    for (int side = 0; side != 2; ++side) {
      double norm_sum = 0.0;
      for (int64_t i = 0; i < m; ++i) {
        const double c = static_cast<double>(coords[net_pins[pin_beg + i]]);
        const double delta = side == 0 ? (c - max_c) : (min_c - c);
        const double e = std::exp(delta * inv_g);
        exp_arr[i] = e;
        norm_sum += e;
      }
      const double inv_norm = 1.0 / norm_sum;
      double p_mov_sum = 0.0;
      for (int64_t i = 0; i < m; ++i) {
        const double p = exp_arr[i] * inv_norm;
        prob[i] = p;
        if (mov[i]) {
          p_mov_sum += p;
          psum_pin[i] += p;
        }
      }
      for (int64_t i = 0; i < m; ++i) {
        if (!mov[i]) continue;
        const double pm = prob[i];
        const double diag_abs = pm * (1.0 - pm);
        const double off_abs = pm * std::max(0.0, p_mov_sum - pm);
        pcurv[i] += (diag_abs + off_abs) * inv_g;
      }
    }
    const double span = std::max(max_c - min_c, span_floor);
    for (int64_t i = 0; i < m; ++i) {
      if (!mov[i]) continue;
      const double secant = free_factor * psum_pin[i] / span;
      out_axis[nodes[i]] += std::max(pcurv[i], secant) * net_scale;
    }
  }
}

template <typename scalar_t>
void star_objective_cpu_kernel(
    const scalar_t* px, const scalar_t* py,
    const scalar_t* caps, const scalar_t* delay_w, const scalar_t* load_w,
    const int64_t* drivers, const int64_t* sinks, const int64_t* net_pins,
    const int64_t* group_pair_start, const int64_t* group_pin_start,
    int64_t num_groups, double r_unit, double c_unit, double units_per_um,
    StarDistance distance, StarLoadGeometry geometry, double gamma,
    bool need_grad, scalar_t* gx, scalar_t* gy, double& total_obj_out) {
  const double inv_u = 1.0 / units_per_um;
  const double inv_2g = (distance != StarDistance::L1) ? (1.0 / (2.0 * gamma)) : 0.0;
  const bool pair_load = (geometry == StarLoadGeometry::Pair);
  const bool net_lse_load = (geometry == StarLoadGeometry::NetLogSumExp);
  const double inv_g = net_lse_load ? (1.0 / gamma) : 0.0;

  int max_threads = 1;
#ifdef _OPENMP
  max_threads = std::max(1, omp_get_max_threads());
#endif
  std::vector<double> thread_objs(static_cast<size_t>(max_threads), 0.0);

#pragma omp parallel if (num_groups > 256)
  {
    int tid = 0;
#ifdef _OPENMP
    tid = omp_get_thread_num();
#endif
    double local_obj = 0.0;
    std::vector<double> wp_dyn, wm_dyn;

#pragma omp for schedule(static)
    for (int64_t g = 0; g < num_groups; ++g) {
      const int64_t p_beg = group_pair_start[g];
      const int64_t p_end = group_pair_start[g + 1];
      double net_load_w = 0.0;

      for (int64_t k = p_beg; k < p_end; ++k) {
        const double wd = static_cast<double>(delay_w[k]);
        const double wl = static_cast<double>(load_w[k]);
        if (net_lse_load) net_load_w += wl;
        if (wd == 0.0 && (!pair_load || wl == 0.0)) continue;
        const int64_t drv = drivers[k];
        const int64_t snk = sinks[k];
        const double dx = static_cast<double>(px[drv]) - static_cast<double>(px[snk]);
        const double dy = static_cast<double>(py[drv]) - static_cast<double>(py[snk]);
        double fx = 0.0, gxd = 0.0, fy = 0.0, gyd = 0.0;
        axis_dist_and_grad(dx, distance, gamma, inv_2g, fx, gxd);
        axis_dist_and_grad(dy, distance, gamma, inv_2g, fy, gyd);
        const double l = (fx + fy) * inv_u;
        const double cs = static_cast<double>(caps[snk]);
        if (wd != 0.0) {
          local_obj += wd * (r_unit * l) * (cs + 0.5 * c_unit * l);
        }
        if (pair_load && wl != 0.0) {
          local_obj += l * wl;
        }
        if (need_grad) {
          const double dl = wd * r_unit * (cs + c_unit * l) + (pair_load ? wl : 0.0);
          const double gxk = dl * gxd * inv_u;
          const double gyk = dl * gyd * inv_u;
          gx[drv] += static_cast<scalar_t>(gxk);
          gx[snk] -= static_cast<scalar_t>(gxk);
          gy[drv] += static_cast<scalar_t>(gyk);
          gy[snk] -= static_cast<scalar_t>(gyk);
        }
      }

      if (net_lse_load && net_load_w != 0.0) {
        local_obj += eval_net_lse_group_cpu<scalar_t>(
            px, py, net_pins, group_pin_start[g], group_pin_start[g + 1],
            net_load_w, inv_u, gamma, inv_g, need_grad, gx, gy, wp_dyn, wm_dyn);
      }
    }
    thread_objs[static_cast<size_t>(tid)] = local_obj;
  }

  double total = 0.0;
  for (double v : thread_objs) total += v;
  total_obj_out = total;
}

template <typename scalar_t>
void star_net_lse_only_cpu_kernel(
    const scalar_t* px, const scalar_t* py,
    const scalar_t* group_load_w, const int64_t* net_pins,
    const int64_t* group_pin_start, int64_t num_groups,
    double units_per_um, double gamma, bool need_grad,
    scalar_t* gx, scalar_t* gy, double& total_obj_out) {
  const double inv_u = 1.0 / units_per_um;
  const double inv_g = 1.0 / gamma;
  int max_threads = 1;
#ifdef _OPENMP
  max_threads = std::max(1, omp_get_max_threads());
#endif
  std::vector<double> thread_objs(static_cast<size_t>(max_threads), 0.0);

#pragma omp parallel if (num_groups > 256)
  {
    int tid = 0;
#ifdef _OPENMP
    tid = omp_get_thread_num();
#endif
    double local_obj = 0.0;
    std::vector<double> wp_dyn, wm_dyn;
#pragma omp for schedule(static)
    for (int64_t g = 0; g < num_groups; ++g) {
      const double wl = static_cast<double>(group_load_w[g]);
      if (wl != 0.0) {
        local_obj += eval_net_lse_group_cpu<scalar_t>(
            px, py, net_pins, group_pin_start[g], group_pin_start[g + 1],
            wl, inv_u, gamma, inv_g, need_grad, gx, gy, wp_dyn, wm_dyn);
      }
    }
    thread_objs[static_cast<size_t>(tid)] = local_obj;
  }

  double total = 0.0;
  for (double v : thread_objs) total += v;
  total_obj_out = total;
}

class StarObjectiveCpuFunction : public torch::autograd::Function<StarObjectiveCpuFunction> {
 public:
  static torch::Tensor forward(
      torch::autograd::AutogradContext* ctx,
      const torch::Tensor& pin_pos,
      const torch::Tensor& generic_caps,
      const torch::Tensor& delay_weight,
      const torch::Tensor& load_weight,
      const StarPinPair* owner,
      int64_t distance_i,
      int64_t geometry_i,
      double gamma) {
    const auto pin_pos_c = pin_pos.contiguous();
    const auto caps_c = generic_caps.detach().to(pin_pos_c.scalar_type()).contiguous();
    const auto delay_c = delay_weight.detach().to(pin_pos_c.scalar_type()).contiguous();
    const auto load_c = load_weight.detach().to(pin_pos_c.scalar_type()).contiguous();
    const bool need_grad = pin_pos.requires_grad();
    torch::Tensor grad_pin = need_grad ? torch::zeros_like(pin_pos_c) : torch::Tensor();
    const int64_t num_pins = pin_pos_c.numel() / 2;
    const int64_t num_groups = static_cast<int64_t>(owner->group_pair_start_ptr()->size()) - 1;
    const auto distance = static_cast<StarDistance>(distance_i);
    const auto geometry = static_cast<StarLoadGeometry>(geometry_i);
    double total_obj = 0.0;
    AT_DISPATCH_FLOATING_TYPES(pin_pos_c.scalar_type(), "StarObjectiveCpuFunction", [&] {
      const scalar_t* px = pin_pos_c.data_ptr<scalar_t>();
      const scalar_t* py = px + num_pins;
      scalar_t* gx = need_grad ? grad_pin.data_ptr<scalar_t>() : nullptr;
      scalar_t* gy = need_grad ? (gx + num_pins) : nullptr;
      star_objective_cpu_kernel<scalar_t>(
          px, py, caps_c.data_ptr<scalar_t>(), delay_c.data_ptr<scalar_t>(), load_c.data_ptr<scalar_t>(),
          owner->drivers_cpu_ptr()->data(), owner->sinks_cpu_ptr()->data(), owner->net_pins_cpu_ptr()->data(),
          owner->group_pair_start_ptr()->data(), owner->group_pin_start_ptr()->data(),
          num_groups, owner->r_unit, owner->c_unit, owner->units_per_um,
          distance, geometry, gamma, need_grad, gx, gy, total_obj);
    });
    if (need_grad) ctx->save_for_backward({grad_pin});
    return torch::scalar_tensor(total_obj, pin_pos_c.options());
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs) {
    const auto saved = ctx->get_saved_variables();
    torch::Tensor grad_pin;
    if (!saved.empty() && saved[0].defined()) {
      grad_pin = saved[0] * grad_outputs[0].to(saved[0].options());
    }
    return {grad_pin, torch::Tensor(), torch::Tensor(), torch::Tensor(),
            torch::Tensor(), torch::Tensor(), torch::Tensor(), torch::Tensor()};
  }
};

class StarNetLseObjectiveCpuFunction : public torch::autograd::Function<StarNetLseObjectiveCpuFunction> {
 public:
  static torch::Tensor forward(
      torch::autograd::AutogradContext* ctx,
      const torch::Tensor& pin_pos,
      const torch::Tensor& group_load_weight,
      const StarPinPair* owner,
      double gamma) {
    const auto pin_pos_c = pin_pos.contiguous();
    const auto load_c = group_load_weight.detach().to(pin_pos_c.scalar_type()).contiguous();
    const bool need_grad = pin_pos.requires_grad();
    torch::Tensor grad_pin = need_grad ? torch::zeros_like(pin_pos_c) : torch::Tensor();
    const int64_t num_pins = pin_pos_c.numel() / 2;
    const int64_t num_groups = static_cast<int64_t>(owner->group_pin_start_ptr()->size()) - 1;
    double total_obj = 0.0;
    AT_DISPATCH_FLOATING_TYPES(pin_pos_c.scalar_type(), "StarNetLseObjectiveCpuFunction", [&] {
      const scalar_t* px = pin_pos_c.data_ptr<scalar_t>();
      const scalar_t* py = px + num_pins;
      scalar_t* gx = need_grad ? grad_pin.data_ptr<scalar_t>() : nullptr;
      scalar_t* gy = need_grad ? (gx + num_pins) : nullptr;
      star_net_lse_only_cpu_kernel<scalar_t>(
          px, py, load_c.data_ptr<scalar_t>(), owner->net_pins_cpu_ptr()->data(),
          owner->group_pin_start_ptr()->data(), num_groups, owner->units_per_um, gamma,
          need_grad, gx, gy, total_obj);
    });
    if (need_grad) ctx->save_for_backward({grad_pin});
    return torch::scalar_tensor(total_obj, pin_pos_c.options());
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs) {
    const auto saved = ctx->get_saved_variables();
    torch::Tensor grad_pin;
    if (!saved.empty() && saved[0].defined()) {
      grad_pin = saved[0] * grad_outputs[0].to(saved[0].options());
    }
    return {grad_pin, torch::Tensor(), torch::Tensor(), torch::Tensor()};
  }
};

#if ECC_PLACEOPT_HAS_CUDA
class StarObjectiveCudaFunction : public torch::autograd::Function<StarObjectiveCudaFunction> {
 public:
  static torch::Tensor forward(
      torch::autograd::AutogradContext* ctx,
      const torch::Tensor& pin_pos,
      const torch::Tensor& generic_caps,
      const torch::Tensor& delay_weight,
      const torch::Tensor& load_weight,
      const StarPinPair* owner,
      int64_t distance_i,
      int64_t geometry_i,
      double gamma) {
    const bool need_grad = pin_pos.requires_grad();
    auto [obj, grad_pin] = star_objective_cuda_launch(
        pin_pos, generic_caps, delay_weight, load_weight,
        owner->drivers, owner->sinks, owner->net_pins_tensor(),
        owner->group_pair_start_tensor(), owner->group_pin_start_tensor(),
        owner->r_unit, owner->c_unit, owner->units_per_um,
        static_cast<int>(distance_i), static_cast<int>(geometry_i), gamma, need_grad);
    if (need_grad) ctx->save_for_backward({grad_pin});
    return obj;
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs) {
    const auto saved = ctx->get_saved_variables();
    torch::Tensor grad_pin;
    if (!saved.empty() && saved[0].defined()) {
      grad_pin = saved[0] * grad_outputs[0].to(saved[0].options());
    }
    return {grad_pin, torch::Tensor(), torch::Tensor(), torch::Tensor(),
            torch::Tensor(), torch::Tensor(), torch::Tensor(), torch::Tensor()};
  }
};

class StarNetLseObjectiveCudaFunction : public torch::autograd::Function<StarNetLseObjectiveCudaFunction> {
 public:
  static torch::Tensor forward(
      torch::autograd::AutogradContext* ctx,
      const torch::Tensor& pin_pos,
      const torch::Tensor& group_load_weight,
      const StarPinPair* owner,
      double gamma) {
    const bool need_grad = pin_pos.requires_grad();
    auto [obj, grad_pin] = star_net_lse_objective_cuda_launch(
        pin_pos, group_load_weight, owner->net_pins_tensor(),
        owner->group_pin_start_tensor(), owner->units_per_um, gamma, need_grad);
    if (need_grad) ctx->save_for_backward({grad_pin});
    return obj;
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs) {
    const auto saved = ctx->get_saved_variables();
    torch::Tensor grad_pin;
    if (!saved.empty() && saved[0].defined()) {
      grad_pin = saved[0] * grad_outputs[0].to(saved[0].options());
    }
    return {grad_pin, torch::Tensor(), torch::Tensor(), torch::Tensor()};
  }
};
#endif

template <typename scalar_t>
torch::Tensor star_rowsum_cpu_kernel(
    const scalar_t* px, const scalar_t* py,
    const scalar_t* caps, const scalar_t* delay_w, const scalar_t* load_w,
    const int64_t* pin_to_node,
    const int64_t* drivers, const int64_t* sinks, const int64_t* net_pins,
    const int64_t* group_pair_start, const int64_t* group_pin_start,
    int64_t num_groups, int64_t num_nodes, int64_t num_movable,
    double r_unit, double c_unit, double units_per_um,
    StarDistance distance, StarLoadGeometry geometry, double gamma,
    int elmore_axes, bool full_linear_slope, const torch::TensorOptions& opts,
    std::vector<double>& scratch) {
  const double inv_u = 1.0 / units_per_um;
  const double quad_coeff = static_cast<double>(elmore_axes) * r_unit * c_unit * inv_u * inv_u;
  const double floor_val = distance == StarDistance::LogSumExp ? 2.0 * gamma : gamma;
  const double inv_g = 1.0 / gamma;
  const bool pair_load = (geometry == StarLoadGeometry::Pair);
  const bool net_lse_load = (geometry == StarLoadGeometry::NetLogSumExp);

  int max_threads = 1;
#ifdef _OPENMP
  max_threads = std::max(1, omp_get_max_threads());
#endif
  auto result = torch::zeros({2 * num_nodes}, opts);
  if (num_movable <= 0 || num_groups <= 0) return result;

  const bool use_parallel = (num_groups > 256 && max_threads > 1);
  const int num_bufs = use_parallel ? max_threads : 1;
  const int64_t stride = 2 * num_movable;
  const size_t needed = static_cast<size_t>(num_bufs) * static_cast<size_t>(stride);
  if (scratch.size() < needed) scratch.resize(needed);

#pragma omp parallel if (use_parallel)
  {
    int tid = 0;
#ifdef _OPENMP
    tid = omp_get_thread_num();
#endif
    double* out_x = scratch.data() + static_cast<size_t>(use_parallel ? tid : 0) * static_cast<size_t>(stride);
    std::fill_n(out_x, static_cast<size_t>(stride), 0.0);
    double* out_y = out_x + num_movable;
    std::vector<int64_t> nodes_dyn;
    std::vector<uint8_t> mov_dyn;
    std::vector<double> exp_dyn, prob_dyn, pcurv_dyn, psum_dyn;

#pragma omp for schedule(static)
    for (int64_t g = 0; g < num_groups; ++g) {
      const int64_t p_beg = group_pair_start[g];
      const int64_t p_end = group_pair_start[g + 1];
      double net_load_sum = 0.0;

      for (int64_t k = p_beg; k < p_end; ++k) {
        const double wd = static_cast<double>(delay_w[k]);
        const double wl = static_cast<double>(load_w[k]);
        if (net_lse_load) net_load_sum += wl;
        if (wd == 0.0 && (!pair_load || wl <= 0.0)) continue;
        const int64_t drv = drivers[k];
        const int64_t snk = sinks[k];
        const int64_t from = pin_to_node[drv];
        const int64_t to = pin_to_node[snk];
        if (from == to) continue;
        const bool free_from = (from < num_movable);
        const bool free_to = (to < num_movable);
        if (!free_from && !free_to) continue;
        const double free_count = (free_from ? 1.0 : 0.0) + (free_to ? 1.0 : 0.0);
        const double adx = std::abs(static_cast<double>(px[drv]) - static_cast<double>(px[snk]));
        const double ady = std::abs(static_cast<double>(py[drv]) - static_cast<double>(py[snk]));
        const double l = (adx + ady) * inv_u;
        const double quadratic = quad_coeff * std::abs(wd);
        double linear = wd * r_unit * static_cast<double>(caps[snk]);
        if (full_linear_slope) linear += wd * r_unit * c_unit * l;
        if (pair_load && wl > 0.0) linear += wl;
        if (linear < 0.0) linear = 0.0;
        const double lin_u = linear * inv_u;
        const double cx = free_count * (quadratic + lin_u / std::max(adx, floor_val));
        const double cy = free_count * (quadratic + lin_u / std::max(ady, floor_val));
        if (free_from) {
          out_x[from] += cx;
          out_y[from] += cy;
        }
        if (free_to) {
          out_x[to] += cx;
          out_y[to] += cy;
        }
      }

      if (net_lse_load && net_load_sum != 0.0) {
        eval_net_lse_rowsum_group_cpu<scalar_t>(
            px, py, pin_to_node, net_pins, group_pin_start[g], group_pin_start[g + 1],
            net_load_sum, num_movable, inv_u, gamma, inv_g, out_x, out_y,
            nodes_dyn, mov_dyn, exp_dyn, prob_dyn, pcurv_dyn, psum_dyn);
      }
    }
  }

  scalar_t* dst = result.data_ptr<scalar_t>();
  scalar_t* dst_y = dst + num_nodes;
  if (use_parallel) {
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < num_movable; ++i) {
      double sx = 0.0, sy = 0.0;
      for (int t = 0; t < num_bufs; ++t) {
        const double* base = scratch.data() + static_cast<size_t>(t) * static_cast<size_t>(stride);
        sx += base[i];
        sy += base[num_movable + i];
      }
      dst[i] = static_cast<scalar_t>(sx);
      dst_y[i] = static_cast<scalar_t>(sy);
    }
  } else {
    const double* base = scratch.data();
    for (int64_t i = 0; i < num_movable; ++i) {
      dst[i] = static_cast<scalar_t>(base[i]);
      dst_y[i] = static_cast<scalar_t>(base[num_movable + i]);
    }
  }
  return result;
}

template <typename scalar_t>
torch::Tensor star_net_lse_rowsum_cpu_kernel(
    const scalar_t* px, const scalar_t* py, const scalar_t* group_load_w,
    const int64_t* pin_to_node, const int64_t* net_pins, const int64_t* group_pin_start,
    int64_t num_groups, int64_t num_nodes, int64_t num_movable,
    double units_per_um, double gamma, const torch::TensorOptions& opts,
    std::vector<double>& scratch) {
  const double inv_u = 1.0 / units_per_um;
  const double inv_g = 1.0 / gamma;
  int max_threads = 1;
#ifdef _OPENMP
  max_threads = std::max(1, omp_get_max_threads());
#endif
  auto result = torch::zeros({2 * num_nodes}, opts);
  if (num_movable <= 0 || num_groups <= 0) return result;

  const bool use_parallel = (num_groups > 256 && max_threads > 1);
  const int num_bufs = use_parallel ? max_threads : 1;
  const int64_t stride = 2 * num_movable;
  const size_t needed = static_cast<size_t>(num_bufs) * static_cast<size_t>(stride);
  if (scratch.size() < needed) scratch.resize(needed);

#pragma omp parallel if (use_parallel)
  {
    int tid = 0;
#ifdef _OPENMP
    tid = omp_get_thread_num();
#endif
    double* out_x = scratch.data() + static_cast<size_t>(use_parallel ? tid : 0) * static_cast<size_t>(stride);
    std::fill_n(out_x, static_cast<size_t>(stride), 0.0);
    double* out_y = out_x + num_movable;
    std::vector<int64_t> nodes_dyn;
    std::vector<uint8_t> mov_dyn;
    std::vector<double> exp_dyn, prob_dyn, pcurv_dyn, psum_dyn;

#pragma omp for schedule(static)
    for (int64_t g = 0; g < num_groups; ++g) {
      const double wl = static_cast<double>(group_load_w[g]);
      if (wl != 0.0) {
        eval_net_lse_rowsum_group_cpu<scalar_t>(
            px, py, pin_to_node, net_pins, group_pin_start[g], group_pin_start[g + 1],
            wl, num_movable, inv_u, gamma, inv_g, out_x, out_y,
            nodes_dyn, mov_dyn, exp_dyn, prob_dyn, pcurv_dyn, psum_dyn);
      }
    }
  }

  scalar_t* dst = result.data_ptr<scalar_t>();
  scalar_t* dst_y = dst + num_nodes;
  if (use_parallel) {
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < num_movable; ++i) {
      double sx = 0.0, sy = 0.0;
      for (int t = 0; t < num_bufs; ++t) {
        const double* base = scratch.data() + static_cast<size_t>(t) * static_cast<size_t>(stride);
        sx += base[i];
        sy += base[num_movable + i];
      }
      dst[i] = static_cast<scalar_t>(sx);
      dst_y[i] = static_cast<scalar_t>(sy);
    }
  } else {
    const double* base = scratch.data();
    for (int64_t i = 0; i < num_movable; ++i) {
      dst[i] = static_cast<scalar_t>(base[i]);
      dst_y[i] = static_cast<scalar_t>(base[num_movable + i]);
    }
  }
  return result;
}

torch::Tensor index_cpu(const torch::Tensor& value) {
  return value.detach().to(torch::kCPU, torch::kLong).contiguous();
}

torch::Tensor axis_distance(const torch::Tensor& delta, StarDistance distance, double gamma) {
  if (distance == StarDistance::L1) return delta.abs();
  TORCH_CHECK(gamma > 0. && std::isfinite(gamma), "Star TDP requires a positive wirelength gamma");
  const auto z = delta / (2. * gamma);
  if (distance == StarDistance::WeightedAverage) return delta * z.tanh();
  return (2. * gamma) * (torch::logaddexp(z, -z) - std::log(2.));
}

torch::Tensor indexed_sum(const torch::Tensor& value, const torch::Tensor& group, int64_t count) {
  return value.new_zeros({count}).index_add(0, group, value);
}

}  // namespace

StarPinPair::StarPinPair(int64_t num_pins, double resistance_per_um, double capacitance_per_um,
                         double coordinate_units_per_um)
    : r_unit(resistance_per_um), c_unit(capacitance_per_um),
      units_per_um(coordinate_units_per_um), num_pins_(num_pins) {
  TORCH_CHECK(std::isfinite(r_unit) && r_unit >= 0. && std::isfinite(c_unit) && c_unit >= 0.
              && std::isfinite(units_per_um) && units_per_um > 0., "invalid Star TDP RC units");
}

void StarPinPair::finalize_cpu_vectors(
    std::vector<int64_t> driver, std::vector<int64_t> sink,
    std::vector<int64_t> roots_by_group, std::vector<int64_t> groups,
    std::vector<int64_t> degree, std::vector<int64_t> pins_by_group,
    std::vector<int64_t> pin_groups, std::vector<int64_t> group_placement_nets) {
  drivers_cpu_ = driver;
  sinks_cpu_ = sink;
  net_pins_cpu_ = pins_by_group;
  group_placement_nets_ = std::move(group_placement_nets);
  max_group_pins_ = 0;
  for (size_t g = 0; g + 1 < group_pin_start_.size(); ++g) {
    max_group_pins_ = std::max<int64_t>(max_group_pins_, group_pin_start_[g + 1] - group_pin_start_[g]);
  }
  drivers = torch::tensor(driver, torch::kLong);
  sinks = torch::tensor(sink, torch::kLong);
  root_pins = torch::tensor(roots_by_group, torch::kLong);
  pair_net = torch::tensor(groups, torch::kLong);
  pin_net_ = torch::tensor(pin_groups, torch::kLong);
  net_pins_ = torch::tensor(pins_by_group, torch::kLong);
  degree_ = torch::tensor(degree, torch::kLong);
  group_pair_start_dev_ = torch::tensor(group_pair_start_, torch::kLong);
  group_pin_start_dev_ = torch::tensor(group_pin_start_, torch::kLong);
}

StarPinPair::StarPinPair(const torch::Tensor& timing_arcs, const torch::Tensor& timing_starts,
    const torch::Tensor& timing_drivers, const torch::Tensor& pin_to_net,
    const torch::Tensor& placement_net_starts, double ignore_net_degree, double resistance_per_um,
    double capacitance_per_um, double coordinate_units_per_um,
    const std::vector<int32_t>& excluded_placement_nets)
    : StarPinPair(pin_to_net.numel(), resistance_per_um, capacitance_per_um, coordinate_units_per_um) {
  auto arc = index_cpu(timing_arcs);
  const auto starts = index_cpu(timing_starts).reshape({-1});
  const auto roots = index_cpu(timing_drivers).reshape({-1});
  const auto placement_starts = index_cpu(placement_net_starts).reshape({-1});
  const auto pin_net = index_cpu(pin_to_net).reshape({-1});
  if (!arc.numel()) arc = arc.reshape({0, 2});
  TORCH_CHECK(arc.dim() == 2 && arc.size(1) >= 2 && starts.numel() == roots.numel() + 1,
              "invalid Star timing arc CSR");
  const auto* start = starts.data_ptr<int64_t>();
  const auto* root = roots.data_ptr<int64_t>();
  const auto* ps = placement_starts.data_ptr<int64_t>();
  const auto* pn = pin_net.data_ptr<int64_t>();
  auto edges = arc.accessor<int64_t, 2>();
  TORCH_CHECK(start[0] == 0 && start[roots.numel()] == arc.size(0), "invalid Star timing arc offsets");
  const auto num_placement_nets = std::max<int64_t>(0, placement_starts.numel() - 1);
  std::vector<bool> excluded(num_placement_nets, false);
  for (const int32_t net : excluded_placement_nets) {
    TORCH_CHECK(net >= 0 && net < num_placement_nets, "invalid excluded Star placement net ", net);
    excluded[net] = true;
  }

  std::vector<int64_t> driver, sink, roots_by_group, groups, degree, pins_by_group, pin_groups, group_pnets;
  group_pair_start_.clear();
  group_pin_start_.clear();
  group_pair_start_.push_back(0);
  group_pin_start_.push_back(0);
  std::vector<bool> is_sink(num_pins_, false), is_root(num_pins_, false);
  for (int64_t net = 0; net < roots.numel(); ++net) {
    TORCH_CHECK(start[net] >= 0 && start[net] <= start[net + 1] && start[net + 1] <= arc.size(0),
                "non-monotonic Star timing arc offsets");
    if (start[net] == start[net + 1]) continue;
    const auto src = root[net];
    TORCH_CHECK(src >= 0 && src < num_pins_, "invalid Star timing driver pin");
    const auto placed_net = pn[src];
    if (placed_net >= 0 && placed_net < num_placement_nets
        && (excluded[placed_net] || static_cast<double>(ps[placed_net + 1] - ps[placed_net]) >= ignore_net_degree)) continue;
    TORCH_CHECK(!is_root[src], "duplicate Star timing driver pin ", src, " on timing net ", net);
    is_root[src] = true;
    const auto group = static_cast<int64_t>(roots_by_group.size());
    roots_by_group.push_back(src);
    group_pnets.push_back(placed_net);
    degree.push_back(start[net + 1] - start[net]);
    pins_by_group.push_back(src);
    pin_groups.push_back(group);
    for (auto i = start[net]; i < start[net + 1]; ++i) {
      const auto dst = edges[i][1];
      TORCH_CHECK(edges[i][0] == src && dst >= 0 && dst < num_pins_ && dst != src && !is_sink[dst],
                  "invalid or repeated Star timing sink pin ", dst, " on timing net ", net,
                  " (placement net ", placed_net, ", driver ", src, ", arc source ", edges[i][0], ")");
      is_sink[dst] = true;
      driver.push_back(src);
      sink.push_back(dst);
      groups.push_back(group);
      pins_by_group.push_back(dst);
      pin_groups.push_back(group);
    }
    group_pair_start_.push_back(static_cast<int64_t>(driver.size()));
    group_pin_start_.push_back(static_cast<int64_t>(pins_by_group.size()));
  }
  for (int64_t pin = 0; pin < num_pins_; ++pin) {
    TORCH_CHECK(!(is_sink[pin] && is_root[pin]), "Star RC requires depth-one physical nets");
  }
  finalize_cpu_vectors(std::move(driver), std::move(sink), std::move(roots_by_group),
                       std::move(groups), std::move(degree), std::move(pins_by_group),
                       std::move(pin_groups), std::move(group_pnets));
}

StarPinPair StarPinPair::from_compact_domain(
    const torch::Tensor& timing_arcs, const torch::Tensor& timing_starts,
    const torch::Tensor& timing_drivers, int64_t num_compact_pins,
    const std::vector<int64_t>& timing_net_to_placement_net,
    double resistance_per_um, double capacitance_per_um, double coordinate_units_per_um) {
  StarPinPair out(num_compact_pins, resistance_per_um, capacitance_per_um, coordinate_units_per_um);
  auto arc = index_cpu(timing_arcs);
  const auto starts = index_cpu(timing_starts).reshape({-1});
  const auto roots = index_cpu(timing_drivers).reshape({-1});
  if (!arc.numel()) arc = arc.reshape({0, 2});
  TORCH_CHECK(arc.dim() == 2 && arc.size(1) >= 2 && starts.numel() == roots.numel() + 1,
              "invalid compact Star timing arc CSR");
  TORCH_CHECK(static_cast<int64_t>(timing_net_to_placement_net.size()) == roots.numel(),
              "compact Star placement net map size mismatch");
  const auto* start = starts.data_ptr<int64_t>();
  const auto* root = roots.data_ptr<int64_t>();
  auto edges = arc.accessor<int64_t, 2>();
  TORCH_CHECK(start[0] == 0 && start[roots.numel()] == arc.size(0), "invalid compact Star offsets");

  std::vector<int64_t> driver, sink, roots_by_group, groups, degree, pins_by_group, pin_groups, group_pnets;
  out.group_pair_start_.push_back(0);
  out.group_pin_start_.push_back(0);
  std::vector<bool> is_sink(num_compact_pins, false), is_root(num_compact_pins, false);
  for (int64_t net = 0; net < roots.numel(); ++net) {
    if (start[net] == start[net + 1]) continue;
    const auto src = root[net];
    TORCH_CHECK(src >= 0 && src < num_compact_pins && !is_root[src], "invalid compact Star driver");
    is_root[src] = true;
    const auto group = static_cast<int64_t>(roots_by_group.size());
    roots_by_group.push_back(src);
    group_pnets.push_back(timing_net_to_placement_net[static_cast<size_t>(net)]);
    degree.push_back(start[net + 1] - start[net]);
    pins_by_group.push_back(src);
    pin_groups.push_back(group);
    for (auto i = start[net]; i < start[net + 1]; ++i) {
      const auto dst = edges[i][1];
      TORCH_CHECK(edges[i][0] == src && dst >= 0 && dst < num_compact_pins && dst != src && !is_sink[dst],
                  "invalid or duplicate compact Star sink");
      is_sink[dst] = true;
      driver.push_back(src);
      sink.push_back(dst);
      groups.push_back(group);
      pins_by_group.push_back(dst);
      pin_groups.push_back(group);
    }
    out.group_pair_start_.push_back(static_cast<int64_t>(driver.size()));
    out.group_pin_start_.push_back(static_cast<int64_t>(pins_by_group.size()));
  }
  for (int64_t pin = 0; pin < num_compact_pins; ++pin) {
    TORCH_CHECK(!(is_sink[pin] && is_root[pin]), "compact Star RC requires depth-one nets");
  }
  out.finalize_cpu_vectors(std::move(driver), std::move(sink), std::move(roots_by_group),
                           std::move(groups), std::move(degree), std::move(pins_by_group),
                           std::move(pin_groups), std::move(group_pnets));
  return out;
}

std::pair<torch::Tensor, torch::Tensor> filter_non_authoritative_timing_arcs(
    const torch::Tensor& net2driver,
    const torch::Tensor& net_arcs,
    const torch::Tensor& net_arcs_start) {
  if (!net2driver.defined() || !net_arcs.defined() || !net_arcs_start.defined()) {
    return {net_arcs, net_arcs_start};
  }
  const auto starts = net_arcs_start.reshape({-1});
  if (starts.numel() < 2 || net_arcs.dim() != 2 || net_arcs.size(0) == 0 || net_arcs.size(1) < 2) {
    return {net_arcs, net_arcs_start};
  }
  const auto starts_cpu = starts.detach().to(torch::kCPU, torch::kInt64).contiguous();
  const auto arcs_cpu = net_arcs.detach().to(torch::kCPU, torch::kInt64).contiguous();
  const auto drv_cpu = net2driver.reshape({-1}).detach().to(torch::kCPU, torch::kInt64).contiguous();
  const int64_t num_tnets = starts_cpu.numel() - 1;
  if (num_tnets <= 0 || drv_cpu.numel() != num_tnets) {
    return {net_arcs, net_arcs_start};
  }
  const auto* sp = starts_cpu.data_ptr<int64_t>();
  const auto* dp = drv_cpu.data_ptr<int64_t>();
  const auto arcs_acc = arcs_cpu.accessor<int64_t, 2>();
  const int64_t total_arcs = arcs_cpu.size(0);
  if (sp[0] != 0 || sp[num_tnets] != total_arcs) {
    return {net_arcs, net_arcs_start};
  }

  std::vector<int64_t> kept_indices;
  kept_indices.reserve(static_cast<size_t>(total_arcs));
  std::vector<int64_t> new_starts(static_cast<size_t>(num_tnets + 1), 0);
  bool any_dropped = false;
  std::set<int64_t> seen_sinks;
  for (int64_t net = 0; net < num_tnets; ++net) {
    const int64_t expected_drv = dp[net];
    seen_sinks.clear();
    for (int64_t idx = sp[net]; idx < sp[net + 1]; ++idx) {
      const int64_t src = arcs_acc[idx][0];
      const int64_t snk = arcs_acc[idx][1];
      if (src != expected_drv || snk == expected_drv) {
        any_dropped = true;
        continue;
      }
      if (!seen_sinks.insert(snk).second) {
        any_dropped = true;
        continue;
      }
      kept_indices.push_back(idx);
    }
    new_starts[static_cast<size_t>(net + 1)] = static_cast<int64_t>(kept_indices.size());
  }
  if (!any_dropped) {
    return {net_arcs, net_arcs_start};
  }

  const auto idx_tensor = torch::tensor(
      kept_indices, torch::TensorOptions().dtype(torch::kInt64).device(net_arcs.device()));
  auto filtered_arcs = net_arcs.index_select(0, idx_tensor).contiguous();
  auto filtered_starts = torch::tensor(
      new_starts, torch::TensorOptions().dtype(torch::kInt64))
      .to(starts.device(), starts.scalar_type())
      .contiguous();
  std::clog << "StarTdp filtered " << (total_arcs - filtered_arcs.size(0))
            << " non-authoritative multi-driver/INOUT timing arcs ("
            << total_arcs << " -> " << filtered_arcs.size(0) << " pairs)\n";
  return {std::move(filtered_arcs), std::move(filtered_starts)};
}

void StarPinPair::to(const torch::Device& device) {
  for (auto* index : {&drivers, &sinks, &root_pins, &pair_net, &pin_net_, &net_pins_, &degree_,
                      &group_pair_start_dev_, &group_pin_start_dev_}) {
    *index = index->to(device);
  }
}

std::pair<torch::Tensor, torch::Tensor> StarPinPair::deltas(const torch::Tensor& pin_pos) const {
  TORCH_CHECK(pin_pos.dim() == 1 && pin_pos.numel() == 2 * num_pins_, "invalid Star pin coordinates");
  const auto x = pin_pos.narrow(0, 0, num_pins_);
  const auto y = pin_pos.narrow(0, num_pins_, num_pins_);
  return {x.index_select(0, drivers) - x.index_select(0, sinks),
          y.index_select(0, drivers) - y.index_select(0, sinks)};
}

torch::Tensor StarPinPair::length(const torch::Tensor& pin_pos, StarDistance distance, double gamma) const {
  const auto [dx, dy] = deltas(pin_pos);
  return (axis_distance(dx, distance, gamma) + axis_distance(dy, distance, gamma)) / units_per_um;
}

RCValues StarPinPair::rc(const torch::Tensor& length_um, const RCModes& base_caps) const {
  const auto half_wire = length_um * (0.5 * c_unit);
  const auto resistance = length_um * r_unit;
  const auto wire = indexed_sum(half_wire, drivers, num_pins_).index_add(0, sinks, half_wire);
  RCValues result;
  for (std::size_t mode = 0; mode < base_caps.size(); ++mode) {
    const auto& base = base_caps[mode];
    TORCH_CHECK(base.dim() == 1 && base.numel() == num_pins_, "Star base capacitance must cover physical pins");
    const auto cap = base + wire;
    const auto leaf_cap = cap.index_select(0, sinks);
    const auto delay = resistance * leaf_cap;
    const auto ldelay = leaf_cap * delay;
    const auto beta = resistance * ldelay;
    result.pin_caps[mode] = cap;
    result.loads[mode] = cap.index_add(0, drivers, leaf_cap);
    result.delays[mode] = torch::zeros_like(cap).index_copy(0, sinks, delay);
    result.ldelays[mode] = indexed_sum(ldelay, sinks, num_pins_).index_add(0, drivers, ldelay);
    result.betas[mode] = torch::zeros_like(cap).index_copy(0, sinks, beta);
    result.impulses[mode] = torch::zeros_like(cap).index_copy(0, sinks, 2. * beta - delay.square());
  }
  return result;
}

torch::Tensor StarPinPair::load_adjoint(const torch::Tensor& pin_load_adjoint,
    const torch::Tensor& root_scale, StarLoadGeometry geometry) const {
  if (geometry == StarLoadGeometry::NetLogSumExp || geometry == StarLoadGeometry::CoalescedSteinerLse) {
    if (pair_count() == 0) return pin_load_adjoint.new_zeros({0});
    return c_unit * (pin_load_adjoint.index_select(0, drivers)
        / degree_.index_select(0, pair_net).to(pin_load_adjoint.scalar_type())
        + 0.5 * pin_load_adjoint.index_select(0, sinks));
  }
  auto load = pin_load_adjoint;
  if (root_scale.defined()) {
    load = load.index_copy(0, root_pins, load.index_select(0, root_pins) * root_scale);
  }
  const auto cap = load.index_add(0, sinks, load.index_select(0, drivers));
  return (0.5 * c_unit) * (cap.index_select(0, drivers) + cap.index_select(0, sinks));
}

std::pair<torch::Tensor, torch::Tensor> StarPinPair::load_adjoint_split(
    const torch::Tensor& rise_load_adjoint, const torch::Tensor& fall_load_adjoint,
    StarLoadSign sign_mode) const {
  const auto opts = rise_load_adjoint.options();
  const int64_t P = pair_count();
  const int64_t G = num_groups();
  if (P == 0 || sign_mode == StarLoadSign::Zero) {
    return {torch::zeros({P}, opts), torch::zeros({G}, opts)};
  }
  const auto seed = rise_load_adjoint + fall_load_adjoint;
  const auto deg = degree_.index_select(0, pair_net).to(seed.scalar_type());
  auto env_pair = c_unit * (seed.index_select(0, drivers) / deg);
  auto star_pair = (0.5 * c_unit) * seed.index_select(0, sinks);
  if (sign_mode == StarLoadSign::Clamp) {
    const auto env_pos = env_pair.clamp_min(0.0);
    const auto star_pos = star_pair.clamp_min(0.0);
    const auto denom = env_pos + star_pos;
    const auto share = torch::where(denom > 0.0, env_pos / denom.clamp_min(1e-30), torch::ones_like(denom));
    const auto total = (env_pair + star_pair).clamp_min(0.0);
    env_pair = total * share;
    star_pair = total * (1.0 - share);
  }
  auto group_env = indexed_sum(env_pair, pair_net, G);
  return {star_pair, group_env};
}

torch::Tensor StarPinPair::net_lse_wirelength(const torch::Tensor& pin_pos, double gamma) const {
  const auto groups = root_pins.numel();
  if (groups == 0) return pin_pos.new_zeros({0});
  const auto pin_counts = indexed_sum(pin_pos.new_ones({net_pins_.numel()}), pin_net_, groups).clamp_min(1.0);
  const auto zero_offset = (2.0 * gamma) * pin_counts.log();
  auto result = pin_pos.new_zeros({groups});
  for (int axis = 0; axis != 2; ++axis) {
    const auto coords = pin_pos.narrow(0, axis * num_pins_, num_pins_).index_select(0, net_pins_);
    const auto c_max = coords.new_full({groups}, -std::numeric_limits<double>::infinity())
        .scatter_reduce(0, pin_net_, coords.detach(), "amax", false);
    const auto c_min = coords.new_full({groups}, std::numeric_limits<double>::infinity())
        .scatter_reduce(0, pin_net_, coords.detach(), "amin", false);
    const auto z_plus = indexed_sum(((coords - c_max.index_select(0, pin_net_)) / gamma).exp(), pin_net_, groups);
    const auto z_minus = indexed_sum(((c_min.index_select(0, pin_net_) - coords) / gamma).exp(), pin_net_, groups);
    result = result + (c_max - c_min) + gamma * (z_plus.log() + z_minus.log()) - zero_offset;
  }
  return result / units_per_um;
}

torch::Tensor StarPinPair::net_lse_rowsum_fallback(const torch::Tensor& pin_pos,
    const torch::Tensor& group_load_weight, const torch::Tensor& pin_to_node,
    int64_t num_nodes, int64_t num_movable, double gamma) const {
  const int64_t groups = root_pins.numel();
  if (groups == 0 || num_movable <= 0) return pin_pos.new_zeros({2 * num_nodes});
  const auto root_nodes = pin_to_node.index_select(0, root_pins);
  const auto net_nodes = pin_to_node.index_select(0, net_pins_);
  const auto movable = net_nodes < num_movable;
  const auto movable_count = indexed_sum(movable.to(pin_pos.scalar_type()), pin_net_, groups);
  const auto free_factor = movable_count.clamp(1.0, 2.0);
  const auto lo_node = root_nodes.clone().scatter_reduce(0, pin_net_, net_nodes, "amin", true);
  const auto hi_node = root_nodes.clone().scatter_reduce(0, pin_net_, net_nodes, "amax", true);
  const auto net_scale = group_load_weight.detach().abs()
      * (hi_node != lo_node).to(pin_pos.scalar_type()) / units_per_um;
  const auto free_inc = movable.to(pin_pos.scalar_type());
  torch::Tensor result = pin_pos.new_zeros({2, num_nodes});
  for (int axis = 0; axis != 2; ++axis) {
    const auto coords = pin_pos.narrow(0, axis * num_pins_, num_pins_).index_select(0, net_pins_);
    const auto maximum = coords.new_full({groups}, -std::numeric_limits<double>::infinity())
        .scatter_reduce(0, pin_net_, coords.detach(), "amax", false);
    const auto minimum = coords.new_full({groups}, std::numeric_limits<double>::infinity())
        .scatter_reduce(0, pin_net_, coords.detach(), "amin", false);
    auto pin_curvature = coords.new_zeros({net_pins_.numel()});
    auto p_sum_pin = coords.new_zeros({net_pins_.numel()});
    for (int side = 0; side != 2; ++side) {
      const auto delta = side == 0 ? coords - maximum.index_select(0, pin_net_)
                                   : minimum.index_select(0, pin_net_) - coords;
      const auto exponential = (delta / gamma).exp();
      const auto normalizer = indexed_sum(exponential, pin_net_, groups);
      const auto p = exponential / normalizer.index_select(0, pin_net_);
      const auto p_mov = p * free_inc;
      const auto p_mov_sum = indexed_sum(p_mov, pin_net_, groups);
      const auto diag_abs = p_mov * (1.0 - p_mov);
      const auto off_abs = p_mov * (p_mov_sum.index_select(0, pin_net_) - p_mov).clamp_min(0.0);
      pin_curvature = pin_curvature + (diag_abs + off_abs) / gamma;
      p_sum_pin = p_sum_pin + p_mov;
    }
    const auto span = (maximum - minimum).clamp_min(2.0 * gamma);
    const auto secant = (free_factor.index_select(0, pin_net_) * p_sum_pin) / span.index_select(0, pin_net_);
    const auto node_curvature = torch::maximum(pin_curvature, secant) * free_inc
        * net_scale.index_select(0, pin_net_);
    result[axis].index_add_(0, net_nodes.index({movable}), node_curvature.index({movable}));
  }
  return result.reshape({-1});
}

torch::Tensor StarPinPair::net_lse_objective(const torch::Tensor& pin_pos,
    const torch::Tensor& group_load_weight, double gamma) const {
  TORCH_CHECK(pin_pos.dim() == 1 && pin_pos.numel() == 2 * num_pins_, "invalid Star pin coordinates");
  TORCH_CHECK(gamma > 0. && std::isfinite(gamma), "Star net LSE requires a positive wirelength gamma");
  if (group_pin_start_.size() <= 1) return torch::zeros({}, pin_pos.options());
  if (pin_pos.scalar_type() == torch::kFloat32 || pin_pos.scalar_type() == torch::kFloat64) {
    if (pin_pos.is_cpu()) {
      return StarNetLseObjectiveCpuFunction::apply(pin_pos, group_load_weight, this, gamma);
    }
#if ECC_PLACEOPT_HAS_CUDA
    if (pin_pos.is_cuda() && max_group_pins_ <= 128 && net_pins_.device() == pin_pos.device()) {
      return StarNetLseObjectiveCudaFunction::apply(pin_pos, group_load_weight, this, gamma);
    }
#endif
  }
  return (net_lse_wirelength(pin_pos, gamma) * group_load_weight.detach().to(pin_pos.options())).sum();
}

torch::Tensor StarPinPair::net_lse_rowsum(const torch::Tensor& pin_pos,
    const torch::Tensor& group_load_weight, const torch::Tensor& pin_to_node,
    int64_t num_nodes, int64_t num_movable, double gamma) const {
  torch::NoGradGuard no_grad;
  TORCH_CHECK(pin_pos.dim() == 1 && pin_pos.numel() == 2 * num_pins_, "invalid Star pin coordinates");
  TORCH_CHECK(gamma > 0. && std::isfinite(gamma), "Star net LSE requires a positive wirelength gamma");
  if (group_pin_start_.size() <= 1 || num_movable <= 0) return pin_pos.new_zeros({2 * num_nodes});
  if (pin_pos.scalar_type() == torch::kFloat32 || pin_pos.scalar_type() == torch::kFloat64) {
    if (pin_pos.is_cpu()) {
      const auto pin_pos_c = pin_pos.contiguous();
      const auto load_c = group_load_weight.detach().to(pin_pos_c.scalar_type()).contiguous();
      const auto p2n_c = pin_to_node.detach().to(torch::kCPU, torch::kLong).contiguous();
      const int64_t num_groups = static_cast<int64_t>(group_pin_start_.size()) - 1;
      torch::Tensor out;
      AT_DISPATCH_FLOATING_TYPES(pin_pos_c.scalar_type(), "StarNetLseRowsumCpu", [&] {
        const scalar_t* px = pin_pos_c.data_ptr<scalar_t>();
        const scalar_t* py = px + num_pins_;
        out = star_net_lse_rowsum_cpu_kernel<scalar_t>(
            px, py, load_c.data_ptr<scalar_t>(), p2n_c.data_ptr<int64_t>(),
            net_pins_cpu_.data(), group_pin_start_.data(), num_groups, num_nodes, num_movable,
            units_per_um, gamma, pin_pos_c.options(), rowsum_scratch_);
      });
      return out;
    }
#if ECC_PLACEOPT_HAS_CUDA
    if (pin_pos.is_cuda() && max_group_pins_ <= 128 && net_pins_.device() == pin_pos.device()) {
      return star_net_lse_rowsum_cuda_launch(
          pin_pos, group_load_weight, pin_to_node, net_pins_, group_pin_start_dev_,
          num_nodes, num_movable, units_per_um, gamma);
    }
#endif
  }
  return net_lse_rowsum_fallback(pin_pos, group_load_weight, pin_to_node, num_nodes, num_movable, gamma);
}

torch::Tensor StarPinPair::objective(const torch::Tensor& pin_pos, const torch::Tensor& generic_caps,
    const torch::Tensor& delay_weight, const torch::Tensor& load_weight, StarDistance distance,
    StarLoadGeometry geometry, double gamma) const {
  const auto eff_geom = (geometry == StarLoadGeometry::CoalescedSteinerLse)
      ? StarLoadGeometry::NetLogSumExp : geometry;
  if (!generic_caps.requires_grad()
      && (pin_pos.scalar_type() == torch::kFloat32 || pin_pos.scalar_type() == torch::kFloat64)) {
    if (pin_pos.is_cpu()) {
      TORCH_CHECK(pin_pos.dim() == 1 && pin_pos.numel() == 2 * num_pins_, "invalid Star pin coordinates");
      if (distance != StarDistance::L1 || eff_geom == StarLoadGeometry::NetLogSumExp) {
        TORCH_CHECK(gamma > 0. && std::isfinite(gamma), "Star TDP requires a positive wirelength gamma");
      }
      if (group_pair_start_.size() <= 1) return torch::zeros({}, pin_pos.options());
      return StarObjectiveCpuFunction::apply(
          pin_pos, generic_caps, delay_weight, load_weight, this,
          static_cast<int64_t>(distance), static_cast<int64_t>(eff_geom), gamma);
    }
#if ECC_PLACEOPT_HAS_CUDA
    if (pin_pos.is_cuda() && max_group_pins_ <= 128 && drivers.device() == pin_pos.device()) {
      TORCH_CHECK(pin_pos.dim() == 1 && pin_pos.numel() == 2 * num_pins_, "invalid Star pin coordinates");
      if (distance != StarDistance::L1 || eff_geom == StarLoadGeometry::NetLogSumExp) {
        TORCH_CHECK(gamma > 0. && std::isfinite(gamma), "Star TDP requires a positive wirelength gamma");
      }
      if (group_pair_start_.size() <= 1) return torch::zeros({}, pin_pos.options());
      return StarObjectiveCudaFunction::apply(
          pin_pos, generic_caps, delay_weight, load_weight, this,
          static_cast<int64_t>(distance), static_cast<int64_t>(eff_geom), gamma);
    }
#endif
  }
  const auto l = length(pin_pos, distance, gamma);
  const auto delay = (r_unit * l) * (generic_caps.index_select(0, sinks) + 0.5 * c_unit * l);
  auto result = (delay * delay_weight.detach()).sum();
  if (eff_geom == StarLoadGeometry::NetLogSumExp) {
    return result + (net_lse_wirelength(pin_pos, gamma)
        * indexed_sum(load_weight.detach(), pair_net, root_pins.numel())).sum();
  }
  return result + (l * load_weight.detach()).sum();
}

torch::Tensor StarPinPair::rowsum(const torch::Tensor& pin_pos, const torch::Tensor& generic_caps,
    const torch::Tensor& delay_weight, const torch::Tensor& load_weight, const torch::Tensor& pin_to_node,
    int64_t num_nodes, int64_t num_movable, StarDistance distance, StarLoadGeometry geometry, double gamma,
    int elmore_axes, bool full_linear_slope) const {
  torch::NoGradGuard no_grad;
  const auto eff_geom = (geometry == StarLoadGeometry::CoalescedSteinerLse)
      ? StarLoadGeometry::NetLogSumExp : geometry;
  if (pin_pos.scalar_type() == torch::kFloat32 || pin_pos.scalar_type() == torch::kFloat64) {
    if (pin_pos.is_cpu()) {
      TORCH_CHECK(pin_pos.dim() == 1 && pin_pos.numel() == 2 * num_pins_, "invalid Star pin coordinates");
      if (group_pair_start_.size() <= 1) return pin_pos.new_zeros({2 * num_nodes});
      const auto pin_pos_c = pin_pos.contiguous();
      const auto caps_c = generic_caps.detach().to(pin_pos_c.scalar_type()).contiguous();
      const auto delay_c = delay_weight.detach().to(pin_pos_c.scalar_type()).contiguous();
      const auto load_c = load_weight.detach().to(pin_pos_c.scalar_type()).contiguous();
      const auto p2n_c = pin_to_node.detach().to(torch::kCPU, torch::kLong).contiguous();
      const int64_t num_groups = static_cast<int64_t>(group_pair_start_.size()) - 1;
      torch::Tensor out;
      AT_DISPATCH_FLOATING_TYPES(pin_pos_c.scalar_type(), "StarRowsumCpu", [&] {
        const scalar_t* px = pin_pos_c.data_ptr<scalar_t>();
        const scalar_t* py = px + num_pins_;
        out = star_rowsum_cpu_kernel<scalar_t>(
            px, py, caps_c.data_ptr<scalar_t>(), delay_c.data_ptr<scalar_t>(), load_c.data_ptr<scalar_t>(),
            p2n_c.data_ptr<int64_t>(),
            drivers_cpu_.data(), sinks_cpu_.data(), net_pins_cpu_.data(),
            group_pair_start_.data(), group_pin_start_.data(),
            num_groups, num_nodes, num_movable, r_unit, c_unit, units_per_um,
            distance, eff_geom, gamma, elmore_axes, full_linear_slope, pin_pos_c.options(),
            rowsum_scratch_);
      });
      return out;
    }
#if ECC_PLACEOPT_HAS_CUDA
    if (pin_pos.is_cuda() && max_group_pins_ <= 128 && drivers.device() == pin_pos.device()) {
      TORCH_CHECK(pin_pos.dim() == 1 && pin_pos.numel() == 2 * num_pins_, "invalid Star pin coordinates");
      if (group_pair_start_.size() <= 1) return pin_pos.new_zeros({2 * num_nodes});
      return star_rowsum_cuda_launch(
          pin_pos, generic_caps, delay_weight, load_weight, pin_to_node,
          drivers, sinks, net_pins_, group_pair_start_dev_, group_pin_start_dev_,
          num_nodes, num_movable, r_unit, c_unit, units_per_um,
          static_cast<int>(distance), static_cast<int>(eff_geom), gamma,
          elmore_axes, full_linear_slope);
    }
#endif
  }
  const auto [dx, dy] = deltas(pin_pos);
  const auto l = (dx.abs() + dy.abs()) / units_per_um;
  const auto from = pin_to_node.index_select(0, drivers);
  const auto to = pin_to_node.index_select(0, sinks);
  const auto free_from = (from < num_movable) & (from != to);
  const auto free_to = (to < num_movable) & (from != to);
  const auto free_count = free_from.to(l.scalar_type()) + free_to.to(l.scalar_type());
  const auto quadratic = (elmore_axes * r_unit * c_unit / (units_per_um * units_per_um)) * delay_weight.abs();
  auto linear = delay_weight * r_unit * generic_caps.index_select(0, sinks);
  if (full_linear_slope) linear = linear + delay_weight * r_unit * c_unit * l;
  if (eff_geom == StarLoadGeometry::Pair) linear = linear + load_weight.clamp_min(0.);
  linear = linear.clamp_min(0.);
  const auto floor_val = distance == StarDistance::LogSumExp ? 2. * gamma : gamma;
  const auto sum_axis = [&](const torch::Tensor& delta) {
    const auto pair = free_count * (quadratic + (linear / units_per_um) / delta.abs().clamp_min(floor_val));
    return indexed_sum(pair * free_from, from, num_nodes).index_add(0, to, pair * free_to);
  };
  auto result = torch::cat({sum_axis(dx), sum_axis(dy)});
  if (eff_geom == StarLoadGeometry::NetLogSumExp) {
    const auto group_load = indexed_sum(load_weight.detach(), pair_net, root_pins.numel());
    result = result + net_lse_rowsum_fallback(pin_pos, group_load, pin_to_node, num_nodes, num_movable, gamma);
  }
  return result;
}

}  // namespace ecc_placeopt::ops
