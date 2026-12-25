#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace ecc_placeopt::ops {
namespace {

__device__ __forceinline__ void atomic_add_scalar(float* addr, float val) {
  atomicAdd(addr, val);
}

__device__ __forceinline__ void atomic_add_scalar(double* addr, double val) {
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

__device__ __forceinline__ void steiner_axis_dist_grad_dev(
    double d, int distance_mode, double gamma, double inv_2g,
    double& val, double& grad) {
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
__global__ void scatter_pair_k_self_kernel(
    const int64_t* __restrict__ sink_edge_idx,
    const scalar_t* __restrict__ delay_weight,
    int64_t num_pairs,
    bool clamp_nonneg,
    double* __restrict__ k_sub) {
  const int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= num_pairs) return;
  const int64_t e = sink_edge_idx[p];
  if (e < 0) return;
  double w = static_cast<double>(delay_weight[p]);
  if (clamp_nonneg && w < 0.0) w = 0.0;
  if (w != 0.0) atomic_add_scalar(k_sub + e, w);
}

template <typename scalar_t>
__global__ void compute_edge_geom_kernel(
    const scalar_t* __restrict__ px,
    const scalar_t* __restrict__ py,
    const int64_t* __restrict__ px_u,
    const int64_t* __restrict__ px_v,
    const int64_t* __restrict__ py_u,
    const int64_t* __restrict__ py_v,
    const uint8_t* __restrict__ active_x,
    const uint8_t* __restrict__ active_y,
    int64_t num_edges,
    double units_per_um,
    int distance_mode,
    double gamma,
    double* __restrict__ elen_um,
    double* __restrict__ gxd_out,
    double* __restrict__ gyd_out,
    double* __restrict__ abs_dx_out,
    double* __restrict__ abs_dy_out) {
  const int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= num_edges) return;
  const double inv_u = 1.0 / units_per_um;
  const double inv_2g = (distance_mode != 0) ? (1.0 / (2.0 * gamma)) : 0.0;
  double fx = 0.0, gxd = 0.0, adx = 0.0;
  if (active_x[e]) {
    const double dx = static_cast<double>(px[px_u[e]]) - static_cast<double>(px[px_v[e]]);
    adx = fabs(dx);
    steiner_axis_dist_grad_dev(dx, distance_mode, gamma, inv_2g, fx, gxd);
  }
  double fy = 0.0, gyd = 0.0, ady = 0.0;
  if (active_y[e]) {
    const double dy = static_cast<double>(py[py_u[e]]) - static_cast<double>(py[py_v[e]]);
    ady = fabs(dy);
    steiner_axis_dist_grad_dev(dy, distance_mode, gamma, inv_2g, fy, gyd);
  }
  elen_um[e] = (fx + fy) * inv_u;
  if (gxd_out) gxd_out[e] = gxd;
  if (gyd_out) gyd_out[e] = gyd;
  if (abs_dx_out) abs_dx_out[e] = adx;
  if (abs_dy_out) abs_dy_out[e] = ady;
}

__global__ void bottom_up_level_kernel(
    const int64_t* __restrict__ level_edges,
    const int64_t* __restrict__ level_parents,
    int64_t beg,
    int64_t count,
    const double* __restrict__ elen_um,
    const double* __restrict__ edge_c,
    double* __restrict__ k_sub,
    double* __restrict__ desc_cap) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int64_t e = level_edges[beg + i];
  const int64_t p = level_parents[beg + i];
  const double ks = k_sub[e];
  if (ks != 0.0) atomic_add_scalar(k_sub + p, ks);
  const double dc = edge_c[e] * elen_um[e] + desc_cap[e];
  if (dc != 0.0) atomic_add_scalar(desc_cap + p, dc);
}

__global__ void top_down_level_kernel(
    const int64_t* __restrict__ level_edges,
    const int64_t* __restrict__ level_parents,
    int64_t beg,
    int64_t count,
    const double* __restrict__ k_sub,
    const double* __restrict__ elen_um,
    const double* __restrict__ edge_r,
    const uint8_t* __restrict__ active_x,
    const uint8_t* __restrict__ active_y,
    double* __restrict__ anc_k_r_len,
    double* __restrict__ anc_k_r) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int64_t e = level_edges[beg + i];
  const int64_t p = level_parents[beg + i];
  const double k_r_p = k_sub[p] * edge_r[p];
  anc_k_r_len[e] = anc_k_r_len[p] + k_r_p * elen_um[p];
  if (anc_k_r) {
    const double act_p = (active_x[p] || active_y[p]) ? k_r_p : 0.0;
    anc_k_r[e] = anc_k_r[p] + act_p;
  }
}

template <typename scalar_t>
__global__ void steiner_elmore_obj_grad_kernel(
    const int64_t* __restrict__ edge_group,
    const int64_t* __restrict__ px_u,
    const int64_t* __restrict__ px_v,
    const int64_t* __restrict__ py_u,
    const int64_t* __restrict__ py_v,
    const uint8_t* __restrict__ active_x,
    const uint8_t* __restrict__ active_y,
    const double* __restrict__ elen_um,
    const double* __restrict__ gxd,
    const double* __restrict__ gyd,
    const double* __restrict__ k_sub,
    const double* __restrict__ desc_cap,
    const double* __restrict__ anc_k_r_len,
    const double* __restrict__ subtree_base_cap,
    const double* __restrict__ edge_r,
    const double* __restrict__ edge_c,
    const scalar_t* __restrict__ group_steiner_load,
    int64_t num_edges,
    double c_unit,
    double units_per_um,
    bool need_grad,
    scalar_t* __restrict__ gx,
    scalar_t* __restrict__ gy,
    double* __restrict__ total_obj_out) {
  __shared__ double sdata[256];
  const int tid = threadIdx.x;
  const int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;

  double local_obj = 0.0;
  if (e < num_edges) {
    const double l = elen_um[e];
    const double ks = k_sub[e];
    const double c_base = subtree_base_cap[e];
    const double r_e = edge_r[e];
    const double c_e = edge_c[e];
    const double dc = desc_cap[e];
    const double b_raw = group_steiner_load ? static_cast<double>(group_steiner_load[edge_group[e]]) : 0.0;
    const double b = (c_unit > 0.0) ? (b_raw * (c_e / c_unit)) : b_raw;
    const double c_sub = c_base + 0.5 * c_e * l + dc;
    local_obj = ks * (r_e * l * c_sub) + b * l;

    if (need_grad) {
      const double g_e = b + ks * r_e * (c_base + c_e * l + dc) + c_e * anc_k_r_len[e];
      if (g_e != 0.0) {
        const double inv_u = 1.0 / units_per_um;
        if (active_x[e]) {
          const scalar_t fx = static_cast<scalar_t>(g_e * gxd[e] * inv_u);
          atomic_add_scalar(gx + px_u[e], fx);
          atomic_add_scalar(gx + px_v[e], -fx);
        }
        if (active_y[e]) {
          const scalar_t fy = static_cast<scalar_t>(g_e * gyd[e] * inv_u);
          atomic_add_scalar(gy + py_u[e], fy);
          atomic_add_scalar(gy + py_v[e], -fy);
        }
      }
    }
  }

  sdata[tid] = local_obj;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) sdata[tid] += sdata[tid + s];
    __syncthreads();
  }
  if (tid == 0 && sdata[0] != 0.0) {
    atomic_add_scalar(total_obj_out, sdata[0]);
  }
}

template <typename scalar_t>
__global__ void steiner_elmore_rowsum_kernel(
    const int64_t* __restrict__ edge_group,
    const int64_t* __restrict__ px_u,
    const int64_t* __restrict__ px_v,
    const int64_t* __restrict__ py_u,
    const int64_t* __restrict__ py_v,
    const uint8_t* __restrict__ active_x,
    const uint8_t* __restrict__ active_y,
    const int64_t* __restrict__ pin_to_node,
    const double* __restrict__ elen_um,
    const double* __restrict__ abs_dx,
    const double* __restrict__ abs_dy,
    const double* __restrict__ k_sub,
    const double* __restrict__ desc_cap,
    const double* __restrict__ desc_active_cap,
    const double* __restrict__ anc_k_r_len,
    const double* __restrict__ anc_k_r,
    const double* __restrict__ subtree_base_cap,
    const double* __restrict__ edge_r,
    const double* __restrict__ edge_c,
    const scalar_t* __restrict__ group_steiner_load,
    int64_t num_edges,
    int64_t num_movable,
    double c_unit,
    double units_per_um,
    double curv_gamma,
    int elmore_axes,
    double* __restrict__ out_x,
    double* __restrict__ out_y) {
  const int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= num_edges) return;

  const int64_t nx_u = pin_to_node[px_u[e]];
  const int64_t nx_v = pin_to_node[px_v[e]];
  const int64_t ny_u = pin_to_node[py_u[e]];
  const int64_t ny_v = pin_to_node[py_v[e]];
  const bool diff_x = active_x[e] && (nx_u != nx_v);
  const bool diff_y = active_y[e] && (ny_u != ny_v);
  if (!diff_x && !diff_y) return;

  const double ks = k_sub[e];
  const double r_e = edge_r[e];
  const double c_e = edge_c[e];
  const double lambda_e = ks * r_e * (c_e + desc_active_cap[e]) + c_e * anc_k_r[e];

  const double b_raw = group_steiner_load ? static_cast<double>(group_steiner_load[edge_group[e]]) : 0.0;
  const double b_scaled = (c_unit > 0.0) ? (b_raw * (c_e / c_unit)) : b_raw;
  const double b = b_scaled > 0.0 ? b_scaled : 0.0;
  double g_e = b + ks * r_e * (subtree_base_cap[e] + c_e * elen_um[e] + desc_cap[e]) + c_e * anc_k_r_len[e];
  if (g_e < 0.0) g_e = 0.0;

  const double inv_u = 1.0 / units_per_um;
  const double inv_u2 = inv_u * inv_u;
  const double axis_mult = (elmore_axes >= 2 && diff_x && diff_y) ? 2.0 : 1.0;

  if (diff_x) {
    const bool um = nx_u < num_movable;
    const bool vm = nx_v < num_movable;
    if (um || vm) {
      const double mult = (um && vm) ? 2.0 : 1.0;
      const double hx = mult * (axis_mult * lambda_e * inv_u2 + (g_e * inv_u) / fmax(abs_dx[e], curv_gamma));
      if (um) atomic_add_scalar(out_x + nx_u, hx);
      if (vm) atomic_add_scalar(out_x + nx_v, hx);
    }
  }
  if (diff_y) {
    const bool um = ny_u < num_movable;
    const bool vm = ny_v < num_movable;
    if (um || vm) {
      const double mult = (um && vm) ? 2.0 : 1.0;
      const double hy = mult * (axis_mult * lambda_e * inv_u2 + (g_e * inv_u) / fmax(abs_dy[e], curv_gamma));
      if (um) atomic_add_scalar(out_y + ny_u, hy);
      if (vm) atomic_add_scalar(out_y + ny_v, hy);
    }
  }
}

__global__ void steiner_edge_slopes_kernel(
    const double* __restrict__ elen_um,
    const double* __restrict__ k_sub,
    const double* __restrict__ desc_cap,
    const double* __restrict__ anc_k_r_len,
    const double* __restrict__ subtree_base_cap,
    const double* __restrict__ edge_r,
    const double* __restrict__ edge_c,
    int64_t num_edges,
    double inv_u,
    float* __restrict__ slopes_out,
    float* __restrict__ elen_out) {
  const int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= num_edges) return;
  const double l = elen_um[e];
  const double r_e = edge_r[e];
  const double c_e = edge_c[e];
  double g = k_sub[e] * r_e * (subtree_base_cap[e] + c_e * l + desc_cap[e]) + c_e * anc_k_r_len[e];
  if (g < 0.0) g = 0.0;
  slopes_out[e] = static_cast<float>(g * inv_u);
  elen_out[e] = static_cast<float>(l);
}

}  // namespace

std::pair<at::Tensor, at::Tensor> coalesced_steiner_elmore_cuda_launch(
    const at::Tensor& pin_pos,
    const at::Tensor& delay_weight,
    const at::Tensor& group_steiner_load,
    const at::Tensor& edge_group,
    const at::Tensor& px_u,
    const at::Tensor& px_v,
    const at::Tensor& py_u,
    const at::Tensor& py_v,
    const at::Tensor& active_x,
    const at::Tensor& active_y,
    const at::Tensor& subtree_base_cap,
    const at::Tensor& edge_r,
    const at::Tensor& edge_c,
    const at::Tensor& sink_edge_idx,
    const at::Tensor& level_edges,
    const at::Tensor& level_parents,
    const std::vector<int64_t>& level_offsets,
    double c_unit,
    double units_per_um,
    int distance_mode,
    double gamma,
    bool need_grad) {
  c10::cuda::CUDAGuard device_guard(pin_pos.device());
  const auto pp_c = pin_pos.contiguous();
  const auto dw_c = delay_weight.detach().to(pp_c.options()).contiguous();
  const auto gl_c = (group_steiner_load.defined() && group_steiner_load.numel() > 0)
      ? group_steiner_load.detach().to(pp_c.options()).contiguous() : at::Tensor();
  const int64_t num_pins = pp_c.numel() / 2;
  const int64_t num_edges = edge_group.numel();
  const int64_t num_pairs = sink_edge_idx.numel();
  auto obj_f64 = at::zeros({}, pp_c.options().dtype(at::kDouble));
  at::Tensor grad_pin = need_grad ? at::zeros_like(pp_c) : at::Tensor();
  if (num_edges <= 0) return {obj_f64.to(pp_c.scalar_type()), grad_pin};

  const auto f64_opts = pp_c.options().dtype(at::kDouble);
  auto elen = at::empty({num_edges}, f64_opts);
  auto gxd = need_grad ? at::empty({num_edges}, f64_opts) : at::Tensor();
  auto gyd = need_grad ? at::empty({num_edges}, f64_opts) : at::Tensor();
  auto k_sub = at::zeros({num_edges}, f64_opts);
  auto desc_cap = at::zeros({num_edges}, f64_opts);
  auto anc_k_r_len = at::zeros({num_edges}, f64_opts);
  auto base_cap_f64 = subtree_base_cap.to(at::kDouble).contiguous();
  auto edge_r_f64 = edge_r.to(at::kDouble).contiguous();
  auto edge_c_f64 = edge_c.to(at::kDouble).contiguous();

  constexpr int kThreads = 256;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  AT_DISPATCH_FLOATING_TYPES(pp_c.scalar_type(), "coalesced_steiner_elmore_cuda", [&] {
    if (num_pairs > 0) {
      const int p_blocks = static_cast<int>((num_pairs + kThreads - 1) / kThreads);
      scatter_pair_k_self_kernel<scalar_t><<<p_blocks, kThreads, 0, stream>>>(
          sink_edge_idx.data_ptr<int64_t>(), dw_c.data_ptr<scalar_t>(),
          num_pairs, /*clamp_nonneg=*/false, k_sub.data_ptr<double>());
    }
    const int e_blocks = static_cast<int>((num_edges + kThreads - 1) / kThreads);
    const scalar_t* px = pp_c.data_ptr<scalar_t>();
    const scalar_t* py = px + num_pins;
    compute_edge_geom_kernel<scalar_t><<<e_blocks, kThreads, 0, stream>>>(
        px, py, px_u.data_ptr<int64_t>(), px_v.data_ptr<int64_t>(),
        py_u.data_ptr<int64_t>(), py_v.data_ptr<int64_t>(),
        active_x.data_ptr<uint8_t>(), active_y.data_ptr<uint8_t>(),
        num_edges, units_per_um, distance_mode, gamma,
        elen.data_ptr<double>(),
        need_grad ? gxd.data_ptr<double>() : nullptr,
        need_grad ? gyd.data_ptr<double>() : nullptr,
        nullptr, nullptr);

    const int64_t max_depth = static_cast<int64_t>(level_offsets.size()) - 1;
    const int64_t* le_ptr = level_edges.data_ptr<int64_t>();
    const int64_t* lp_ptr = level_parents.data_ptr<int64_t>();
    for (int64_t d = max_depth - 1; d >= 1; --d) {
      const int64_t beg = level_offsets[static_cast<size_t>(d)];
      const int64_t cnt = level_offsets[static_cast<size_t>(d + 1)] - beg;
      if (cnt <= 0) continue;
      const int l_blocks = static_cast<int>((cnt + kThreads - 1) / kThreads);
      bottom_up_level_kernel<<<l_blocks, kThreads, 0, stream>>>(
          le_ptr, lp_ptr, beg, cnt, elen.data_ptr<double>(), edge_c_f64.data_ptr<double>(),
          k_sub.data_ptr<double>(), desc_cap.data_ptr<double>());
    }
    if (need_grad) {
      for (int64_t d = 1; d < max_depth; ++d) {
        const int64_t beg = level_offsets[static_cast<size_t>(d)];
        const int64_t cnt = level_offsets[static_cast<size_t>(d + 1)] - beg;
        if (cnt <= 0) continue;
        const int l_blocks = static_cast<int>((cnt + kThreads - 1) / kThreads);
        top_down_level_kernel<<<l_blocks, kThreads, 0, stream>>>(
            le_ptr, lp_ptr, beg, cnt, k_sub.data_ptr<double>(), elen.data_ptr<double>(),
            edge_r_f64.data_ptr<double>(), active_x.data_ptr<uint8_t>(), active_y.data_ptr<uint8_t>(),
            anc_k_r_len.data_ptr<double>(), nullptr);
      }
    }

    scalar_t* gx = need_grad ? grad_pin.data_ptr<scalar_t>() : nullptr;
    scalar_t* gy = need_grad ? (gx + num_pins) : nullptr;
    const scalar_t* gl_ptr = gl_c.defined() ? gl_c.data_ptr<scalar_t>() : nullptr;
    steiner_elmore_obj_grad_kernel<scalar_t><<<e_blocks, kThreads, 0, stream>>>(
        edge_group.data_ptr<int64_t>(), px_u.data_ptr<int64_t>(), px_v.data_ptr<int64_t>(),
        py_u.data_ptr<int64_t>(), py_v.data_ptr<int64_t>(),
        active_x.data_ptr<uint8_t>(), active_y.data_ptr<uint8_t>(),
        elen.data_ptr<double>(),
        need_grad ? gxd.data_ptr<double>() : nullptr,
        need_grad ? gyd.data_ptr<double>() : nullptr,
        k_sub.data_ptr<double>(), desc_cap.data_ptr<double>(), anc_k_r_len.data_ptr<double>(),
        base_cap_f64.data_ptr<double>(), edge_r_f64.data_ptr<double>(), edge_c_f64.data_ptr<double>(),
        gl_ptr, num_edges, c_unit, units_per_um, need_grad, gx, gy, obj_f64.data_ptr<double>());
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {obj_f64.to(pp_c.scalar_type()), grad_pin};
}

at::Tensor coalesced_steiner_rowsum_cuda_launch(
    const at::Tensor& pin_pos,
    const at::Tensor& delay_weight,
    const at::Tensor& group_steiner_load,
    const at::Tensor& pin_to_node,
    const at::Tensor& edge_group,
    const at::Tensor& px_u,
    const at::Tensor& px_v,
    const at::Tensor& py_u,
    const at::Tensor& py_v,
    const at::Tensor& active_x,
    const at::Tensor& active_y,
    const at::Tensor& subtree_base_cap,
    const at::Tensor& desc_active_cap,
    const at::Tensor& edge_r,
    const at::Tensor& edge_c,
    const at::Tensor& sink_edge_idx,
    const at::Tensor& level_edges,
    const at::Tensor& level_parents,
    const std::vector<int64_t>& level_offsets,
    int64_t num_nodes,
    int64_t num_movable,
    double c_unit,
    double units_per_um,
    int distance_mode,
    double gamma,
    int elmore_axes) {
  c10::cuda::CUDAGuard device_guard(pin_pos.device());
  const auto pp_c = pin_pos.contiguous();
  const auto dw_c = delay_weight.detach().to(pp_c.options()).contiguous();
  const auto gl_c = (group_steiner_load.defined() && group_steiner_load.numel() > 0)
      ? group_steiner_load.detach().to(pp_c.options()).contiguous() : at::Tensor();
  const auto p2n_c = pin_to_node.detach().to(pp_c.device(), at::kLong).contiguous();
  const int64_t num_pins = pp_c.numel() / 2;
  const int64_t num_edges = edge_group.numel();
  const int64_t num_pairs = sink_edge_idx.numel();
  auto out_f64 = at::zeros({2 * num_nodes}, pp_c.options().dtype(at::kDouble));
  if (num_edges <= 0 || num_movable <= 0) return out_f64.to(pp_c.scalar_type());

  const auto f64_opts = pp_c.options().dtype(at::kDouble);
  auto elen = at::empty({num_edges}, f64_opts);
  auto abs_dx = at::empty({num_edges}, f64_opts);
  auto abs_dy = at::empty({num_edges}, f64_opts);
  auto k_sub = at::zeros({num_edges}, f64_opts);
  auto desc_cap = at::zeros({num_edges}, f64_opts);
  auto anc_k_r_len = at::zeros({num_edges}, f64_opts);
  auto anc_k_r = at::zeros({num_edges}, f64_opts);
  auto base_cap_f64 = subtree_base_cap.to(at::kDouble).contiguous();
  auto desc_act_cap_f64 = desc_active_cap.to(at::kDouble).contiguous();
  auto edge_r_f64 = edge_r.to(at::kDouble).contiguous();
  auto edge_c_f64 = edge_c.to(at::kDouble).contiguous();

  constexpr int kThreads = 256;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const double curv_gamma = fmax((distance_mode == 2 ? 2.0 * gamma : gamma), 1.0e-12);

  AT_DISPATCH_FLOATING_TYPES(pp_c.scalar_type(), "coalesced_steiner_rowsum_cuda", [&] {
    if (num_pairs > 0) {
      const int p_blocks = static_cast<int>((num_pairs + kThreads - 1) / kThreads);
      scatter_pair_k_self_kernel<scalar_t><<<p_blocks, kThreads, 0, stream>>>(
          sink_edge_idx.data_ptr<int64_t>(), dw_c.data_ptr<scalar_t>(),
          num_pairs, /*clamp_nonneg=*/true, k_sub.data_ptr<double>());
    }
    const int e_blocks = static_cast<int>((num_edges + kThreads - 1) / kThreads);
    const scalar_t* px = pp_c.data_ptr<scalar_t>();
    const scalar_t* py = px + num_pins;
    compute_edge_geom_kernel<scalar_t><<<e_blocks, kThreads, 0, stream>>>(
        px, py, px_u.data_ptr<int64_t>(), px_v.data_ptr<int64_t>(),
        py_u.data_ptr<int64_t>(), py_v.data_ptr<int64_t>(),
        active_x.data_ptr<uint8_t>(), active_y.data_ptr<uint8_t>(),
        num_edges, units_per_um, distance_mode, gamma,
        elen.data_ptr<double>(), nullptr, nullptr,
        abs_dx.data_ptr<double>(), abs_dy.data_ptr<double>());

    const int64_t max_depth = static_cast<int64_t>(level_offsets.size()) - 1;
    const int64_t* le_ptr = level_edges.data_ptr<int64_t>();
    const int64_t* lp_ptr = level_parents.data_ptr<int64_t>();
    for (int64_t d = max_depth - 1; d >= 1; --d) {
      const int64_t beg = level_offsets[static_cast<size_t>(d)];
      const int64_t cnt = level_offsets[static_cast<size_t>(d + 1)] - beg;
      if (cnt <= 0) continue;
      const int l_blocks = static_cast<int>((cnt + kThreads - 1) / kThreads);
      bottom_up_level_kernel<<<l_blocks, kThreads, 0, stream>>>(
          le_ptr, lp_ptr, beg, cnt, elen.data_ptr<double>(), edge_c_f64.data_ptr<double>(),
          k_sub.data_ptr<double>(), desc_cap.data_ptr<double>());
    }
    for (int64_t d = 1; d < max_depth; ++d) {
      const int64_t beg = level_offsets[static_cast<size_t>(d)];
      const int64_t cnt = level_offsets[static_cast<size_t>(d + 1)] - beg;
      if (cnt <= 0) continue;
      const int l_blocks = static_cast<int>((cnt + kThreads - 1) / kThreads);
      top_down_level_kernel<<<l_blocks, kThreads, 0, stream>>>(
          le_ptr, lp_ptr, beg, cnt, k_sub.data_ptr<double>(), elen.data_ptr<double>(),
          edge_r_f64.data_ptr<double>(), active_x.data_ptr<uint8_t>(), active_y.data_ptr<uint8_t>(),
          anc_k_r_len.data_ptr<double>(), anc_k_r.data_ptr<double>());
    }

    double* ox = out_f64.data_ptr<double>();
    double* oy = ox + num_nodes;
    const scalar_t* gl_ptr = gl_c.defined() ? gl_c.data_ptr<scalar_t>() : nullptr;
    steiner_elmore_rowsum_kernel<scalar_t><<<e_blocks, kThreads, 0, stream>>>(
        edge_group.data_ptr<int64_t>(), px_u.data_ptr<int64_t>(), px_v.data_ptr<int64_t>(),
        py_u.data_ptr<int64_t>(), py_v.data_ptr<int64_t>(),
        active_x.data_ptr<uint8_t>(), active_y.data_ptr<uint8_t>(),
        p2n_c.data_ptr<int64_t>(),
        elen.data_ptr<double>(), abs_dx.data_ptr<double>(), abs_dy.data_ptr<double>(),
        k_sub.data_ptr<double>(), desc_cap.data_ptr<double>(), desc_act_cap_f64.data_ptr<double>(),
        anc_k_r_len.data_ptr<double>(), anc_k_r.data_ptr<double>(),
        base_cap_f64.data_ptr<double>(), edge_r_f64.data_ptr<double>(), edge_c_f64.data_ptr<double>(),
        gl_ptr, num_edges, num_movable, c_unit, units_per_um, curv_gamma, elmore_axes, ox, oy);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out_f64.to(pp_c.scalar_type());
}

std::pair<at::Tensor, at::Tensor> coalesced_steiner_edge_slopes_cuda_launch(
    const at::Tensor& pin_pos,
    const at::Tensor& delay_weight,
    const at::Tensor& px_u,
    const at::Tensor& px_v,
    const at::Tensor& py_u,
    const at::Tensor& py_v,
    const at::Tensor& active_x,
    const at::Tensor& active_y,
    const at::Tensor& subtree_base_cap,
    const at::Tensor& edge_r,
    const at::Tensor& edge_c,
    const at::Tensor& sink_edge_idx,
    const at::Tensor& level_edges,
    const at::Tensor& level_parents,
    const std::vector<int64_t>& level_offsets,
    double units_per_um,
    int distance_mode,
    double gamma) {
  c10::cuda::CUDAGuard device_guard(pin_pos.device());
  const auto pp_c = pin_pos.contiguous();
  const auto dw_c = delay_weight.detach().abs().to(pp_c.options()).contiguous();
  const int64_t num_pins = pp_c.numel() / 2;
  const int64_t num_edges = px_u.numel();
  const int64_t num_pairs = sink_edge_idx.numel();
  const auto f32_opts = pp_c.options().dtype(at::kFloat);
  auto slopes_out = at::zeros({num_edges}, f32_opts);
  auto elen_out = at::zeros({num_edges}, f32_opts);
  if (num_edges <= 0) return {slopes_out, elen_out};

  const auto f64_opts = pp_c.options().dtype(at::kDouble);
  auto elen = at::empty({num_edges}, f64_opts);
  auto k_sub = at::zeros({num_edges}, f64_opts);
  auto desc_cap = at::zeros({num_edges}, f64_opts);
  auto anc_k_r_len = at::zeros({num_edges}, f64_opts);
  auto base_cap_f64 = subtree_base_cap.to(at::kDouble).contiguous();
  auto edge_r_f64 = edge_r.to(at::kDouble).contiguous();
  auto edge_c_f64 = edge_c.to(at::kDouble).contiguous();

  constexpr int kThreads = 256;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  AT_DISPATCH_FLOATING_TYPES(pp_c.scalar_type(), "coalesced_steiner_edge_slopes_cuda", [&] {
    if (num_pairs > 0) {
      const int p_blocks = static_cast<int>((num_pairs + kThreads - 1) / kThreads);
      scatter_pair_k_self_kernel<scalar_t><<<p_blocks, kThreads, 0, stream>>>(
          sink_edge_idx.data_ptr<int64_t>(), dw_c.data_ptr<scalar_t>(),
          num_pairs, /*clamp_nonneg=*/true, k_sub.data_ptr<double>());
    }
    const int e_blocks = static_cast<int>((num_edges + kThreads - 1) / kThreads);
    const scalar_t* px = pp_c.data_ptr<scalar_t>();
    const scalar_t* py = px + num_pins;
    compute_edge_geom_kernel<scalar_t><<<e_blocks, kThreads, 0, stream>>>(
        px, py, px_u.data_ptr<int64_t>(), px_v.data_ptr<int64_t>(),
        py_u.data_ptr<int64_t>(), py_v.data_ptr<int64_t>(),
        active_x.data_ptr<uint8_t>(), active_y.data_ptr<uint8_t>(),
        num_edges, units_per_um, distance_mode, gamma,
        elen.data_ptr<double>(), nullptr, nullptr, nullptr, nullptr);

    const int64_t max_depth = static_cast<int64_t>(level_offsets.size()) - 1;
    const int64_t* le_ptr = level_edges.data_ptr<int64_t>();
    const int64_t* lp_ptr = level_parents.data_ptr<int64_t>();
    for (int64_t d = max_depth - 1; d >= 1; --d) {
      const int64_t beg = level_offsets[static_cast<size_t>(d)];
      const int64_t cnt = level_offsets[static_cast<size_t>(d + 1)] - beg;
      if (cnt <= 0) continue;
      const int l_blocks = static_cast<int>((cnt + kThreads - 1) / kThreads);
      bottom_up_level_kernel<<<l_blocks, kThreads, 0, stream>>>(
          le_ptr, lp_ptr, beg, cnt, elen.data_ptr<double>(), edge_c_f64.data_ptr<double>(),
          k_sub.data_ptr<double>(), desc_cap.data_ptr<double>());
    }
    for (int64_t d = 1; d < max_depth; ++d) {
      const int64_t beg = level_offsets[static_cast<size_t>(d)];
      const int64_t cnt = level_offsets[static_cast<size_t>(d + 1)] - beg;
      if (cnt <= 0) continue;
      const int l_blocks = static_cast<int>((cnt + kThreads - 1) / kThreads);
      top_down_level_kernel<<<l_blocks, kThreads, 0, stream>>>(
          le_ptr, lp_ptr, beg, cnt, k_sub.data_ptr<double>(), elen.data_ptr<double>(),
          edge_r_f64.data_ptr<double>(), active_x.data_ptr<uint8_t>(), active_y.data_ptr<uint8_t>(),
          anc_k_r_len.data_ptr<double>(), nullptr);
    }
    steiner_edge_slopes_kernel<<<e_blocks, kThreads, 0, stream>>>(
        elen.data_ptr<double>(), k_sub.data_ptr<double>(), desc_cap.data_ptr<double>(),
        anc_k_r_len.data_ptr<double>(), base_cap_f64.data_ptr<double>(),
        edge_r_f64.data_ptr<double>(), edge_c_f64.data_ptr<double>(),
        num_edges, 1.0 / fmax(units_per_um, 1.0e-6),
        slopes_out.data_ptr<float>(), elen_out.data_ptr<float>());
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {slopes_out, elen_out};
}

}  // namespace ecc_placeopt::ops
