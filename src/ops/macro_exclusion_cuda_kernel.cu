#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/torch.h>

#include <cmath>
#include <cstdint>
#include <tuple>

namespace ecc_placeopt::ops {
namespace {

template <typename scalar_t>
__device__ __forceinline__ void eval_bspline_point(
    const float* __restrict__ grid,
    int64_t ny,
    int64_t nx,
    double cx,
    double cy,
    double g_xl,
    double g_yl,
    double inv_h,
    double& out_val,
    double& out_gx,
    double& out_gy) {
  const double u_max = static_cast<double>(nx - 2) - 1.0e-5;
  const double v_max = static_cast<double>(ny - 2) - 1.0e-5;
  double u = (cx - g_xl) * inv_h - 0.5;
  double v = (cy - g_yl) * inv_h - 0.5;
  if (u < 1.0) u = 1.0;
  else if (u > u_max) u = u_max;
  if (v < 1.0) v = 1.0;
  else if (v > v_max) v = v_max;

  const int64_t ix = static_cast<int64_t>(floor(u));
  const int64_t iy = static_cast<int64_t>(floor(v));
  const double tx = u - static_cast<double>(ix);
  const double ty = v - static_cast<double>(iy);

  const double omt_x = 1.0 - tx;
  const double tx2 = tx * tx;
  const double tx3 = tx2 * tx;
  double bx[4];
  bx[0] = (1.0 / 6.0) * omt_x * omt_x * omt_x;
  bx[1] = (1.0 / 6.0) * (3.0 * tx3 - 6.0 * tx2 + 4.0);
  bx[2] = (1.0 / 6.0) * (-3.0 * tx3 + 3.0 * tx2 + 3.0 * tx + 1.0);
  bx[3] = (1.0 / 6.0) * tx3;

  double dbx[4];
  dbx[0] = -0.5 * omt_x * omt_x;
  dbx[1] = 0.5 * (3.0 * tx2 - 4.0 * tx);
  dbx[2] = 0.5 * (-3.0 * tx2 + 2.0 * tx + 1.0);
  dbx[3] = 0.5 * tx2;

  const double omt_y = 1.0 - ty;
  const double ty2 = ty * ty;
  const double ty3 = ty2 * ty;
  double by[4];
  by[0] = (1.0 / 6.0) * omt_y * omt_y * omt_y;
  by[1] = (1.0 / 6.0) * (3.0 * ty3 - 6.0 * ty2 + 4.0);
  by[2] = (1.0 / 6.0) * (-3.0 * ty3 + 3.0 * ty2 + 3.0 * ty + 1.0);
  by[3] = (1.0 / 6.0) * ty3;

  double dby[4];
  dby[0] = -0.5 * omt_y * omt_y;
  dby[1] = 0.5 * (3.0 * ty2 - 4.0 * ty);
  dby[2] = 0.5 * (-3.0 * ty2 + 2.0 * ty + 1.0);
  dby[3] = 0.5 * ty2;

  double val = 0.0;
  double gx = 0.0;
  double gy = 0.0;
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    const int64_t row_base = (iy + (a - 1)) * nx;
    double row_val = 0.0;
    double row_dx = 0.0;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const double g_ab = static_cast<double>(grid[row_base + (ix + (b - 1))]);
      row_val += bx[b] * g_ab;
      row_dx += dbx[b] * g_ab;
    }
    val += by[a] * row_val;
    gx += by[a] * row_dx;
    gy += dby[a] * row_val;
  }
  out_val = val;
  out_gx = gx * inv_h;
  out_gy = gy * inv_h;
}

template <typename scalar_t>
__global__ void macro_bspline_eval_kernel(
    const float* __restrict__ grid,
    const scalar_t* __restrict__ cx,
    const scalar_t* __restrict__ cy,
    scalar_t* __restrict__ out_val,
    scalar_t* __restrict__ out_gx,
    scalar_t* __restrict__ out_gy,
    int64_t count,
    int64_t ny,
    int64_t nx,
    double g_xl,
    double g_yl,
    double inv_h) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  double val = 0.0, gx = 0.0, gy = 0.0;
  eval_bspline_point<scalar_t>(
      grid, ny, nx, static_cast<double>(cx[idx]), static_cast<double>(cy[idx]),
      g_xl, g_yl, inv_h, val, gx, gy);
  out_val[idx] = static_cast<scalar_t>(val);
  out_gx[idx] = static_cast<scalar_t>(gx);
  out_gy[idx] = static_cast<scalar_t>(gy);
}

template <typename scalar_t>
__global__ void macro_bspline_obj_kernel(
    const scalar_t* __restrict__ pos,
    const float* __restrict__ grid,
    const int64_t* __restrict__ active_idx,
    const scalar_t* __restrict__ weights,
    const scalar_t* __restrict__ half_w,
    const scalar_t* __restrict__ half_h,
    scalar_t* __restrict__ out_wval,
    scalar_t* __restrict__ out_fgx,
    scalar_t* __restrict__ out_fgy,
    int64_t count,
    int64_t num_nodes,
    int64_t ny,
    int64_t nx,
    double g_xl,
    double g_yl,
    double inv_h) {
  const int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= count) return;
  const int64_t nid = active_idx[k];
  const double cx = static_cast<double>(pos[nid]) + static_cast<double>(half_w[k]);
  const double cy = static_cast<double>(pos[num_nodes + nid]) + static_cast<double>(half_h[k]);
  double val = 0.0, gx = 0.0, gy = 0.0;
  eval_bspline_point<scalar_t>(grid, ny, nx, cx, cy, g_xl, g_yl, inv_h, val, gx, gy);
  const double w = static_cast<double>(weights[k]);
  out_wval[k] = static_cast<scalar_t>(w * val);
  out_fgx[k] = static_cast<scalar_t>(w * gx);
  out_fgy[k] = static_cast<scalar_t>(w * gy);
}

template <typename scalar_t>
__global__ void macro_bspline_scatter_grad_kernel(
    const int64_t* __restrict__ active_idx,
    const scalar_t* __restrict__ fgx,
    const scalar_t* __restrict__ fgy,
    const scalar_t* __restrict__ grad_out_scalar,
    scalar_t* __restrict__ grad_pos,
    int64_t count,
    int64_t num_nodes) {
  const int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= count) return;
  const scalar_t s = grad_out_scalar[0];
  const int64_t nid = active_idx[k];
  grad_pos[nid] = s * fgx[k];
  grad_pos[num_nodes + nid] = s * fgy[k];
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> eval_cubic_bspline_2d_cuda_launch(
    const torch::Tensor& grid,
    const torch::Tensor& cx,
    const torch::Tensor& cy,
    double g_xl,
    double g_yl,
    double h_g) {
  c10::cuda::CUDAGuard guard(cx.device());
  const auto grid_c = grid.to(cx.device(), torch::kFloat32).contiguous();
  const auto cx_c = cx.contiguous();
  const auto cy_c = cy.to(cx.device(), cx.scalar_type()).contiguous();
  const int64_t count = cx_c.numel();
  auto out_val = torch::empty_like(cx_c);
  auto out_gx = torch::empty_like(cx_c);
  auto out_gy = torch::empty_like(cx_c);
  if (count <= 0) return {out_val, out_gx, out_gy};

  const int64_t ny = grid_c.size(0);
  const int64_t nx = grid_c.size(1);
  const double inv_h = 1.0 / h_g;
  const int threads = 256;
  const int blocks = static_cast<int>((count + threads - 1) / threads);
  const auto stream = at::cuda::getCurrentCUDAStream(cx.device().index());
  AT_DISPATCH_FLOATING_TYPES(cx_c.scalar_type(), "macro_bspline_eval_cuda", [&] {
    macro_bspline_eval_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
        grid_c.data_ptr<float>(),
        cx_c.data_ptr<scalar_t>(),
        cy_c.data_ptr<scalar_t>(),
        out_val.data_ptr<scalar_t>(),
        out_gx.data_ptr<scalar_t>(),
        out_gy.data_ptr<scalar_t>(),
        count, ny, nx, g_xl, g_yl, inv_h);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out_val, out_gx, out_gy};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> macro_bspline_obj_forward_cuda_launch(
    const torch::Tensor& pos,
    const torch::Tensor& grid,
    const torch::Tensor& active_idx,
    const torch::Tensor& weights,
    const torch::Tensor& half_w,
    const torch::Tensor& half_h,
    int64_t num_nodes,
    double g_xl,
    double g_yl,
    double h_g) {
  c10::cuda::CUDAGuard guard(pos.device());
  const auto pos_c = pos.contiguous();
  const auto grid_c = grid.to(pos.device(), torch::kFloat32).contiguous();
  const auto idx_c = active_idx.to(pos.device(), torch::kLong).contiguous();
  const auto w_c = weights.to(pos.device(), pos.scalar_type()).contiguous();
  const auto hw_c = half_w.to(pos.device(), pos.scalar_type()).contiguous();
  const auto hh_c = half_h.to(pos.device(), pos.scalar_type()).contiguous();
  const int64_t count = idx_c.numel();
  auto wval = torch::empty({count}, pos.options());
  auto fgx = torch::empty({count}, pos.options());
  auto fgy = torch::empty({count}, pos.options());
  if (count <= 0) return {torch::zeros({}, pos.options()), fgx, fgy};

  const int64_t ny = grid_c.size(0);
  const int64_t nx = grid_c.size(1);
  const double inv_h = 1.0 / h_g;
  const int threads = 256;
  const int blocks = static_cast<int>((count + threads - 1) / threads);
  const auto stream = at::cuda::getCurrentCUDAStream(pos.device().index());
  AT_DISPATCH_FLOATING_TYPES(pos_c.scalar_type(), "macro_bspline_obj_cuda", [&] {
    macro_bspline_obj_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
        pos_c.data_ptr<scalar_t>(),
        grid_c.data_ptr<float>(),
        idx_c.data_ptr<int64_t>(),
        w_c.data_ptr<scalar_t>(),
        hw_c.data_ptr<scalar_t>(),
        hh_c.data_ptr<scalar_t>(),
        wval.data_ptr<scalar_t>(),
        fgx.data_ptr<scalar_t>(),
        fgy.data_ptr<scalar_t>(),
        count, num_nodes, ny, nx, g_xl, g_yl, inv_h);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {wval.sum(), fgx, fgy};
}

torch::Tensor macro_bspline_obj_backward_cuda_launch(
    const torch::Tensor& active_idx,
    const torch::Tensor& fgx,
    const torch::Tensor& fgy,
    const torch::Tensor& grad_output,
    int64_t num_nodes,
    int64_t num_total) {
  c10::cuda::CUDAGuard guard(fgx.device());
  auto grad_pos = torch::zeros({num_total}, fgx.options());
  const int64_t count = active_idx.numel();
  if (count <= 0) return grad_pos;

  const auto idx_c = active_idx.to(fgx.device(), torch::kLong).contiguous();
  const auto fgx_c = fgx.contiguous();
  const auto fgy_c = fgy.contiguous();
  const auto g_c = grad_output.to(fgx.device(), fgx.scalar_type()).reshape({1}).contiguous();
  const int threads = 256;
  const int blocks = static_cast<int>((count + threads - 1) / threads);
  const auto stream = at::cuda::getCurrentCUDAStream(fgx.device().index());
  AT_DISPATCH_FLOATING_TYPES(fgx_c.scalar_type(), "macro_bspline_backward_cuda", [&] {
    macro_bspline_scatter_grad_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
        idx_c.data_ptr<int64_t>(),
        fgx_c.data_ptr<scalar_t>(),
        fgy_c.data_ptr<scalar_t>(),
        g_c.data_ptr<scalar_t>(),
        grad_pos.data_ptr<scalar_t>(),
        count, num_nodes);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return grad_pos;
}

}  // namespace ecc_placeopt::ops
