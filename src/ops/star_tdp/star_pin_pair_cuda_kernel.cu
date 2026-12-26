#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

namespace ecc_placeopt::ops {
namespace {

constexpr int kMaxStarGroupPins = 128;

__device__ __forceinline__ void atomic_add_double(double* addr, double val) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
  atomicAdd(addr, val);
#else
  unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(addr);
  unsigned long long int old = *address_as_ull, assumed;
  do {
    assumed = old;
    old = atomicCAS(address_as_ull, assumed,
                    __double_as_longlong(val + __longlong_as_double(assumed)));
  } while (assumed != old);
#endif
}

__device__ __forceinline__ void axis_dist_and_grad_dev(
    double d, int distance_mode, double gamma, double inv_2g,
    double& val, double& grad) {
  // 0 = L1, 1 = WeightedAverage, 2 = LogSumExp (matches StarDistance enum order)
  if (distance_mode == 0) {
    val = fabs(d);
    grad = d > 0.0 ? 1.0 : (d < 0.0 ? -1.0 : 0.0);
    return;
  }
  const double z = d * inv_2g;
  const double t = tanh(z);
  if (distance_mode == 1) {
    val = d * t;
    grad = t + z * (1.0 - t * t);
    return;
  }
  const double az = fabs(z);
  val = (2.0 * gamma) * (az + log1p(exp(-2.0 * az)) - 0.693147180559945309417232121458176568);
  grad = t;
}

template <typename scalar_t>
__device__ __forceinline__ double eval_net_lse_group_dev(
    const scalar_t* __restrict__ px,
    const scalar_t* __restrict__ py,
    const int64_t* __restrict__ net_pins,
    int64_t pin_beg,
    int64_t pin_end,
    double net_load_w,
    double inv_u,
    double gamma,
    double inv_g,
    bool need_grad,
    scalar_t* __restrict__ gx,
    scalar_t* __restrict__ gy) {
  const int64_t m = pin_end - pin_beg;
  if (m < 2 || m > kMaxStarGroupPins || net_load_w == 0.0) return 0.0;
  double wp[kMaxStarGroupPins];
  double wm[kMaxStarGroupPins];
  const double scale = net_load_w * inv_u;
  const double zero_offset = 2.0 * gamma * log(static_cast<double>(m));
  double obj = 0.0;
  for (int axis = 0; axis != 2; ++axis) {
    const scalar_t* coords = axis == 0 ? px : py;
    scalar_t* g_axis = axis == 0 ? gx : gy;
    double max_c = -1.0e300;
    double min_c = 1.0e300;
    for (int64_t i = 0; i < m; ++i) {
      const double c = static_cast<double>(coords[net_pins[pin_beg + i]]);
      if (c > max_c) max_c = c;
      if (c < min_c) min_c = c;
    }
    double sp = 0.0, sm = 0.0;
    for (int64_t i = 0; i < m; ++i) {
      const double c = static_cast<double>(coords[net_pins[pin_beg + i]]);
      const double ep = exp((c - max_c) * inv_g);
      const double em = exp((min_c - c) * inv_g);
      wp[i] = ep;
      wm[i] = em;
      sp += ep;
      sm += em;
    }
    const double lse_axis = (max_c - min_c) + gamma * (log(sp) + log(sm)) - zero_offset;
    obj += scale * lse_axis;
    if (need_grad) {
      const double inv_sp = 1.0 / sp;
      const double inv_sm = 1.0 / sm;
      for (int64_t i = 0; i < m; ++i) {
        const int64_t pin = net_pins[pin_beg + i];
        const double grad_c = scale * (wp[i] * inv_sp - wm[i] * inv_sm);
        g_axis[pin] += static_cast<scalar_t>(grad_c);
      }
    }
  }
  return obj;
}

template <typename scalar_t>
__device__ __forceinline__ void eval_net_lse_rowsum_group_dev(
    const scalar_t* __restrict__ px,
    const scalar_t* __restrict__ py,
    const int64_t* __restrict__ pin_to_node,
    const int64_t* __restrict__ net_pins,
    int64_t pin_beg,
    int64_t pin_end,
    double net_load_w,
    int64_t num_movable,
    double inv_u,
    double gamma,
    double inv_g,
    double* __restrict__ out_x,
    double* __restrict__ out_y) {
  const int64_t m = pin_end - pin_beg;
  if (m < 2 || m > kMaxStarGroupPins || net_load_w == 0.0) return;
  int64_t nodes[kMaxStarGroupPins];
  uint8_t mov[kMaxStarGroupPins];
  int64_t lo_node = INT64_MAX;
  int64_t hi_node = INT64_MIN;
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
  const double free_factor = fmin(2.0, fmax(1.0, movable_count));
  const double net_scale = fabs(net_load_w) * inv_u;
  const double span_floor = 2.0 * gamma;

  double exp_arr[kMaxStarGroupPins];
  double prob[kMaxStarGroupPins];
  double pcurv[kMaxStarGroupPins];
  double psum_pin[kMaxStarGroupPins];

  for (int axis = 0; axis != 2; ++axis) {
    const scalar_t* coords = axis == 0 ? px : py;
    double* out_axis = axis == 0 ? out_x : out_y;
    double max_c = -1.0e300;
    double min_c = 1.0e300;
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
        const double e = exp(delta * inv_g);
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
        const double off_abs = pm * fmax(0.0, p_mov_sum - pm);
        pcurv[i] += (diag_abs + off_abs) * inv_g;
      }
    }
    const double span = fmax(max_c - min_c, span_floor);
    for (int64_t i = 0; i < m; ++i) {
      if (!mov[i]) continue;
      const double secant = free_factor * psum_pin[i] / span;
      atomic_add_double(out_axis + nodes[i], fmax(pcurv[i], secant) * net_scale);
    }
  }
}

template <typename scalar_t>
__global__ void star_objective_cuda_kernel(
    const scalar_t* __restrict__ px,
    const scalar_t* __restrict__ py,
    const scalar_t* __restrict__ caps,
    const scalar_t* __restrict__ delay_w,
    const scalar_t* __restrict__ load_w,
    const int64_t* __restrict__ drivers,
    const int64_t* __restrict__ sinks,
    const int64_t* __restrict__ net_pins,
    const int64_t* __restrict__ group_pair_start,
    const int64_t* __restrict__ group_pin_start,
    int64_t num_groups,
    double r_unit,
    double c_unit,
    double units_per_um,
    int distance_mode,
    int geometry_mode,
    double gamma,
    bool need_grad,
    scalar_t* __restrict__ gx,
    scalar_t* __restrict__ gy,
    double* __restrict__ total_obj_out) {
  __shared__ double sdata[256];
  const int tid = threadIdx.x;
  const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;

  double local_obj = 0.0;
  if (g < num_groups) {
    const double inv_u = 1.0 / units_per_um;
    const double inv_2g = (distance_mode != 0) ? (1.0 / (2.0 * gamma)) : 0.0;
    const double inv_g = (geometry_mode == 1) ? (1.0 / gamma) : 0.0;
    const bool pair_load = (geometry_mode == 0);
    const bool net_lse_load = (geometry_mode == 1);

    const int64_t p_beg = group_pair_start[g];
    const int64_t p_end = group_pair_start[g + 1];
    double net_load_w = 0.0;

    int64_t drv_pin = -1;
    double drv_gx = 0.0;
    double drv_gy = 0.0;

    for (int64_t k = p_beg; k < p_end; ++k) {
      const double wd = static_cast<double>(delay_w[k]);
      const double wl = static_cast<double>(load_w[k]);
      if (net_lse_load) net_load_w += wl;
      if (wd == 0.0 && (!pair_load || wl == 0.0)) continue;
      const int64_t drv = drivers[k];
      const int64_t snk = sinks[k];
      drv_pin = drv;
      const double dx = static_cast<double>(px[drv]) - static_cast<double>(px[snk]);
      const double dy = static_cast<double>(py[drv]) - static_cast<double>(py[snk]);
      double fx = 0.0, gxd = 0.0, fy = 0.0, gyd = 0.0;
      axis_dist_and_grad_dev(dx, distance_mode, gamma, inv_2g, fx, gxd);
      axis_dist_and_grad_dev(dy, distance_mode, gamma, inv_2g, fy, gyd);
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
        drv_gx += gxk;
        drv_gy += gyk;
        gx[snk] -= static_cast<scalar_t>(gxk);
        gy[snk] -= static_cast<scalar_t>(gyk);
      }
    }
    if (need_grad && drv_pin >= 0) {
      gx[drv_pin] += static_cast<scalar_t>(drv_gx);
      gy[drv_pin] += static_cast<scalar_t>(drv_gy);
    }

    if (net_lse_load && net_load_w != 0.0) {
      local_obj += eval_net_lse_group_dev<scalar_t>(
          px, py, net_pins, group_pin_start[g], group_pin_start[g + 1],
          net_load_w, inv_u, gamma, inv_g, need_grad, gx, gy);
    }
  }

  sdata[tid] = local_obj;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) sdata[tid] += sdata[tid + s];
    __syncthreads();
  }
  if (tid == 0 && sdata[0] != 0.0) {
    atomic_add_double(total_obj_out, sdata[0]);
  }
}

template <typename scalar_t>
__global__ void star_net_lse_only_cuda_kernel(
    const scalar_t* __restrict__ px,
    const scalar_t* __restrict__ py,
    const scalar_t* __restrict__ group_load_w,
    const int64_t* __restrict__ net_pins,
    const int64_t* __restrict__ group_pin_start,
    int64_t num_groups,
    double units_per_um,
    double gamma,
    bool need_grad,
    scalar_t* __restrict__ gx,
    scalar_t* __restrict__ gy,
    double* __restrict__ total_obj_out) {
  __shared__ double sdata[256];
  const int tid = threadIdx.x;
  const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;

  double local_obj = 0.0;
  if (g < num_groups) {
    const double wl = static_cast<double>(group_load_w[g]);
    if (wl != 0.0) {
      local_obj = eval_net_lse_group_dev<scalar_t>(
          px, py, net_pins, group_pin_start[g], group_pin_start[g + 1],
          wl, 1.0 / units_per_um, gamma, 1.0 / gamma, need_grad, gx, gy);
    }
  }

  sdata[tid] = local_obj;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) sdata[tid] += sdata[tid + s];
    __syncthreads();
  }
  if (tid == 0 && sdata[0] != 0.0) {
    atomic_add_double(total_obj_out, sdata[0]);
  }
}

template <typename scalar_t>
__global__ void star_rowsum_cuda_kernel(
    const scalar_t* __restrict__ px,
    const scalar_t* __restrict__ py,
    const scalar_t* __restrict__ caps,
    const scalar_t* __restrict__ delay_w,
    const scalar_t* __restrict__ load_w,
    const int64_t* __restrict__ pin_to_node,
    const int64_t* __restrict__ drivers,
    const int64_t* __restrict__ sinks,
    const int64_t* __restrict__ net_pins,
    const int64_t* __restrict__ group_pair_start,
    const int64_t* __restrict__ group_pin_start,
    int64_t num_groups,
    int64_t num_movable,
    double r_unit,
    double c_unit,
    double units_per_um,
    int distance_mode,
    int geometry_mode,
    double gamma,
    int elmore_axes,
    bool full_linear_slope,
    double* __restrict__ out_x,
    double* __restrict__ out_y) {
  const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= num_groups) return;

  const double inv_u = 1.0 / units_per_um;
  const double quad_coeff = static_cast<double>(elmore_axes) * r_unit * c_unit * inv_u * inv_u;
  const double floor_val = (distance_mode == 2) ? (2.0 * gamma) : gamma;
  const double inv_g = 1.0 / gamma;
  const bool pair_load = (geometry_mode == 0);
  const bool net_lse_load = (geometry_mode == 1);

  const int64_t p_beg = group_pair_start[g];
  const int64_t p_end = group_pair_start[g + 1];
  double net_load_sum = 0.0;

  int64_t drv_node = -1;
  double drv_cx = 0.0;
  double drv_cy = 0.0;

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
    const double adx = fabs(static_cast<double>(px[drv]) - static_cast<double>(px[snk]));
    const double ady = fabs(static_cast<double>(py[drv]) - static_cast<double>(py[snk]));
    const double l = (adx + ady) * inv_u;
    const double quadratic = quad_coeff * fabs(wd);
    double linear = wd * r_unit * static_cast<double>(caps[snk]);
    if (full_linear_slope) linear += wd * r_unit * c_unit * l;
    if (pair_load && wl > 0.0) linear += wl;
    if (linear < 0.0) linear = 0.0;
    const double lin_u = linear * inv_u;
    const double cx = free_count * (quadratic + lin_u / fmax(adx, floor_val));
    const double cy = free_count * (quadratic + lin_u / fmax(ady, floor_val));
    if (free_from) {
      drv_node = from;
      drv_cx += cx;
      drv_cy += cy;
    }
    if (free_to) {
      atomic_add_double(out_x + to, cx);
      atomic_add_double(out_y + to, cy);
    }
  }
  if (drv_node >= 0) {
    atomic_add_double(out_x + drv_node, drv_cx);
    atomic_add_double(out_y + drv_node, drv_cy);
  }

  if (net_lse_load && net_load_sum != 0.0) {
    eval_net_lse_rowsum_group_dev<scalar_t>(
        px, py, pin_to_node, net_pins, group_pin_start[g], group_pin_start[g + 1],
        net_load_sum, num_movable, inv_u, gamma, inv_g, out_x, out_y);
  }
}

template <typename scalar_t>
__global__ void star_net_lse_rowsum_only_cuda_kernel(
    const scalar_t* __restrict__ px,
    const scalar_t* __restrict__ py,
    const scalar_t* __restrict__ group_load_w,
    const int64_t* __restrict__ pin_to_node,
    const int64_t* __restrict__ net_pins,
    const int64_t* __restrict__ group_pin_start,
    int64_t num_groups,
    int64_t num_movable,
    double units_per_um,
    double gamma,
    double* __restrict__ out_x,
    double* __restrict__ out_y) {
  const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= num_groups) return;
  const double wl = static_cast<double>(group_load_w[g]);
  if (wl == 0.0) return;
  eval_net_lse_rowsum_group_dev<scalar_t>(
      px, py, pin_to_node, net_pins, group_pin_start[g], group_pin_start[g + 1],
      wl, num_movable, 1.0 / units_per_um, gamma, 1.0 / gamma, out_x, out_y);
}

}  // namespace

std::pair<at::Tensor, at::Tensor> star_objective_cuda_launch(
    const at::Tensor& pin_pos,
    const at::Tensor& generic_caps,
    const at::Tensor& delay_weight,
    const at::Tensor& load_weight,
    const at::Tensor& drivers,
    const at::Tensor& sinks,
    const at::Tensor& net_pins,
    const at::Tensor& group_pair_start,
    const at::Tensor& group_pin_start,
    double r_unit,
    double c_unit,
    double units_per_um,
    int distance_mode,
    int geometry_mode,
    double gamma,
    bool need_grad) {
  c10::cuda::CUDAGuard device_guard(pin_pos.device());
  const auto pp_c = pin_pos.contiguous();
  const auto caps_c = generic_caps.detach().to(pp_c.options()).contiguous();
  const auto delay_c = delay_weight.detach().to(pp_c.options()).contiguous();
  const auto load_c = load_weight.detach().to(pp_c.options()).contiguous();
  const int64_t num_pins = pp_c.numel() / 2;
  const int64_t num_groups = group_pair_start.numel() - 1;
  auto obj_f64 = at::zeros({}, pp_c.options().dtype(at::kDouble));
  at::Tensor grad_pin = need_grad ? at::zeros_like(pp_c) : at::Tensor();

  if (num_groups > 0) {
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((num_groups + kThreads - 1) / kThreads);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    AT_DISPATCH_FLOATING_TYPES(pp_c.scalar_type(), "star_objective_cuda", [&] {
      const scalar_t* px = pp_c.data_ptr<scalar_t>();
      const scalar_t* py = px + num_pins;
      scalar_t* gx = need_grad ? grad_pin.data_ptr<scalar_t>() : nullptr;
      scalar_t* gy = need_grad ? (gx + num_pins) : nullptr;
      star_objective_cuda_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
          px, py, caps_c.data_ptr<scalar_t>(), delay_c.data_ptr<scalar_t>(), load_c.data_ptr<scalar_t>(),
          drivers.data_ptr<int64_t>(), sinks.data_ptr<int64_t>(), net_pins.data_ptr<int64_t>(),
          group_pair_start.data_ptr<int64_t>(), group_pin_start.data_ptr<int64_t>(),
          num_groups, r_unit, c_unit, units_per_um, distance_mode, geometry_mode, gamma,
          need_grad, gx, gy, obj_f64.data_ptr<double>());
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {obj_f64.to(pp_c.scalar_type()), grad_pin};
}

std::pair<at::Tensor, at::Tensor> star_net_lse_objective_cuda_launch(
    const at::Tensor& pin_pos,
    const at::Tensor& group_load_weight,
    const at::Tensor& net_pins,
    const at::Tensor& group_pin_start,
    double units_per_um,
    double gamma,
    bool need_grad) {
  c10::cuda::CUDAGuard device_guard(pin_pos.device());
  const auto pp_c = pin_pos.contiguous();
  const auto load_c = group_load_weight.detach().to(pp_c.options()).contiguous();
  const int64_t num_pins = pp_c.numel() / 2;
  const int64_t num_groups = group_pin_start.numel() - 1;
  auto obj_f64 = at::zeros({}, pp_c.options().dtype(at::kDouble));
  at::Tensor grad_pin = need_grad ? at::zeros_like(pp_c) : at::Tensor();

  if (num_groups > 0) {
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((num_groups + kThreads - 1) / kThreads);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    AT_DISPATCH_FLOATING_TYPES(pp_c.scalar_type(), "star_net_lse_objective_cuda", [&] {
      const scalar_t* px = pp_c.data_ptr<scalar_t>();
      const scalar_t* py = px + num_pins;
      scalar_t* gx = need_grad ? grad_pin.data_ptr<scalar_t>() : nullptr;
      scalar_t* gy = need_grad ? (gx + num_pins) : nullptr;
      star_net_lse_only_cuda_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
          px, py, load_c.data_ptr<scalar_t>(), net_pins.data_ptr<int64_t>(),
          group_pin_start.data_ptr<int64_t>(), num_groups, units_per_um, gamma,
          need_grad, gx, gy, obj_f64.data_ptr<double>());
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {obj_f64.to(pp_c.scalar_type()), grad_pin};
}

at::Tensor star_rowsum_cuda_launch(
    const at::Tensor& pin_pos,
    const at::Tensor& generic_caps,
    const at::Tensor& delay_weight,
    const at::Tensor& load_weight,
    const at::Tensor& pin_to_node,
    const at::Tensor& drivers,
    const at::Tensor& sinks,
    const at::Tensor& net_pins,
    const at::Tensor& group_pair_start,
    const at::Tensor& group_pin_start,
    int64_t num_nodes,
    int64_t num_movable,
    double r_unit,
    double c_unit,
    double units_per_um,
    int distance_mode,
    int geometry_mode,
    double gamma,
    int elmore_axes,
    bool full_linear_slope) {
  c10::cuda::CUDAGuard device_guard(pin_pos.device());
  const auto pp_c = pin_pos.contiguous();
  const auto caps_c = generic_caps.detach().to(pp_c.options()).contiguous();
  const auto delay_c = delay_weight.detach().to(pp_c.options()).contiguous();
  const auto load_c = load_weight.detach().to(pp_c.options()).contiguous();
  const auto p2n_c = pin_to_node.detach().to(pp_c.device(), at::kLong).contiguous();
  const int64_t num_pins = pp_c.numel() / 2;
  const int64_t num_groups = group_pair_start.numel() - 1;
  auto out_f64 = at::zeros({2 * num_nodes}, pp_c.options().dtype(at::kDouble));

  if (num_groups > 0 && num_movable > 0) {
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((num_groups + kThreads - 1) / kThreads);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    AT_DISPATCH_FLOATING_TYPES(pp_c.scalar_type(), "star_rowsum_cuda", [&] {
      const scalar_t* px = pp_c.data_ptr<scalar_t>();
      const scalar_t* py = px + num_pins;
      double* ox = out_f64.data_ptr<double>();
      double* oy = ox + num_nodes;
      star_rowsum_cuda_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
          px, py, caps_c.data_ptr<scalar_t>(), delay_c.data_ptr<scalar_t>(), load_c.data_ptr<scalar_t>(),
          p2n_c.data_ptr<int64_t>(),
          drivers.data_ptr<int64_t>(), sinks.data_ptr<int64_t>(), net_pins.data_ptr<int64_t>(),
          group_pair_start.data_ptr<int64_t>(), group_pin_start.data_ptr<int64_t>(),
          num_groups, num_movable, r_unit, c_unit, units_per_um,
          distance_mode, geometry_mode, gamma, elmore_axes, full_linear_slope, ox, oy);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out_f64.to(pp_c.scalar_type());
}

at::Tensor star_net_lse_rowsum_cuda_launch(
    const at::Tensor& pin_pos,
    const at::Tensor& group_load_weight,
    const at::Tensor& pin_to_node,
    const at::Tensor& net_pins,
    const at::Tensor& group_pin_start,
    int64_t num_nodes,
    int64_t num_movable,
    double units_per_um,
    double gamma) {
  c10::cuda::CUDAGuard device_guard(pin_pos.device());
  const auto pp_c = pin_pos.contiguous();
  const auto load_c = group_load_weight.detach().to(pp_c.options()).contiguous();
  const auto p2n_c = pin_to_node.detach().to(pp_c.device(), at::kLong).contiguous();
  const int64_t num_pins = pp_c.numel() / 2;
  const int64_t num_groups = group_pin_start.numel() - 1;
  auto out_f64 = at::zeros({2 * num_nodes}, pp_c.options().dtype(at::kDouble));

  if (num_groups > 0 && num_movable > 0) {
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((num_groups + kThreads - 1) / kThreads);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    AT_DISPATCH_FLOATING_TYPES(pp_c.scalar_type(), "star_net_lse_rowsum_cuda", [&] {
      const scalar_t* px = pp_c.data_ptr<scalar_t>();
      const scalar_t* py = px + num_pins;
      double* ox = out_f64.data_ptr<double>();
      double* oy = ox + num_nodes;
      star_net_lse_rowsum_only_cuda_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
          px, py, load_c.data_ptr<scalar_t>(), p2n_c.data_ptr<int64_t>(),
          net_pins.data_ptr<int64_t>(), group_pin_start.data_ptr<int64_t>(),
          num_groups, num_movable, units_per_um, gamma, ox, oy);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out_f64.to(pp_c.scalar_type());
}

}  // namespace ecc_placeopt::ops
