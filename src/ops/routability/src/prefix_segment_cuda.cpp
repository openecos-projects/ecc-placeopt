/**
 * @file   prefix_segment_cuda.cpp
 * @brief  PyTorch CUDA bindings for 1D prefix-sum scatter, suffix-sum gather,
 *         and 2-pin Soft-L candidate path scoring.
 */

#include "utility/src/torch.h"
#include "utility/src/utils.h"

#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <vector>

DREAMPLACE_BEGIN_NAMESPACE

template <typename T>
int scatterHVCudaLauncher(
    const T* seg_x, const T* seg_y, const T* seg_sx, const T* seg_sy,
    const T* off_x, const T* off_y, const T* ratio, const bool* is_h,
    int num_segments, double xl, double yl, double dx, double dy, int M, int N,
    bool deterministic_flag, int64_t* S_h_i64, int64_t* S_v_i64,
    double* S_h_f64, double* S_v_f64, T* density_h, T* density_v,
    cudaStream_t stream);

template <typename T>
int gatherHVCudaLauncher(
    const T* grad_out_ptr, const T* field_xh, const T* field_yh,
    const T* field_xv, const T* field_yv, const T* seg_x, const T* seg_y,
    const T* seg_sx, const T* seg_sy, const T* off_x, const T* off_y,
    const T* ratio, const bool* is_h, int num_segments, double xl, double yl,
    double dx, double dy, int M, int N, double* P_hx, double* P_hy,
    double* P_vx, double* P_vy, T* grad_pos, cudaStream_t stream);

template <typename T>
int scoreSoft2PinCudaLauncher(
    const T* x1, const T* y1, const T* x2, const T* y2, const T* cost_map_h,
    const T* cost_map_v, int num_edges, double xl, double yl, double dx,
    double dy, double wire_width_h, double wire_width_v, int M, int N,
    double* P_h, double* P_v, T* cost_h_first, T* cost_v_first,
    cudaStream_t stream);

std::vector<at::Tensor> scatter_hv(
    at::Tensor segment_pos, at::Tensor segment_size_x,
    at::Tensor segment_size_y, at::Tensor offset_x, at::Tensor offset_y,
    at::Tensor ratio, at::Tensor segment_is_horizontal, double xl, double yl,
    double bin_size_x, double bin_size_y, int num_bins_x, int num_bins_y,
    bool deterministic_flag) {
  CHECK_FLAT_CUDA(segment_pos);
  CHECK_EVEN(segment_pos);
  CHECK_CONTIGUOUS(segment_pos);
  CHECK_FLAT_CUDA(segment_size_x);
  CHECK_CONTIGUOUS(segment_size_x);
  CHECK_FLAT_CUDA(segment_size_y);
  CHECK_CONTIGUOUS(segment_size_y);
  CHECK_FLAT_CUDA(ratio);
  CHECK_CONTIGUOUS(ratio);
  CHECK_FLAT_CUDA(segment_is_horizontal);
  CHECK_CONTIGUOUS(segment_is_horizontal);

  const int num_segments = segment_size_x.numel();
  auto density_h = at::zeros({num_bins_x, num_bins_y}, segment_pos.options());
  auto density_v = at::zeros({num_bins_x, num_bins_y}, segment_pos.options());
  if (num_segments == 0) {
    return {density_h, density_v};
  }

  at::Tensor is_h_bool =
      (segment_is_horizontal.scalar_type() == at::ScalarType::Bool)
          ? segment_is_horizontal
          : segment_is_horizontal.to(at::kBool).contiguous();
  const bool has_off_x = offset_x.defined() && offset_x.numel() == num_segments;
  const bool has_off_y = offset_y.defined() && offset_y.numel() == num_segments;
  if (has_off_x) {
    CHECK_FLAT_CUDA(offset_x);
    CHECK_CONTIGUOUS(offset_x);
  }
  if (has_off_y) {
    CHECK_FLAT_CUDA(offset_y);
    CHECK_CONTIGUOUS(offset_y);
  }

  at::Tensor S_h_i64, S_v_i64, S_h_f64, S_v_f64;
  if (deterministic_flag) {
    auto i64_opts = segment_pos.options().dtype(at::kLong);
    S_h_i64 = at::zeros({num_bins_x + 1, num_bins_y}, i64_opts);
    S_v_i64 = at::zeros({num_bins_y + 1, num_bins_x}, i64_opts);
  } else {
    auto f64_opts = segment_pos.options().dtype(at::kDouble);
    S_h_f64 = at::zeros({num_bins_x + 1, num_bins_y}, f64_opts);
    S_v_f64 = at::zeros({num_bins_y + 1, num_bins_x}, f64_opts);
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  DREAMPLACE_DISPATCH_FLOATING_TYPES(segment_pos, "scatterHVCudaLauncher", [&] {
    scatterHVCudaLauncher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(segment_pos, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(segment_pos, scalar_t) + num_segments,
        DREAMPLACE_TENSOR_DATA_PTR(segment_size_x, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(segment_size_y, scalar_t),
        has_off_x ? DREAMPLACE_TENSOR_DATA_PTR(offset_x, scalar_t) : nullptr,
        has_off_y ? DREAMPLACE_TENSOR_DATA_PTR(offset_y, scalar_t) : nullptr,
        DREAMPLACE_TENSOR_DATA_PTR(ratio, scalar_t),
        is_h_bool.data_ptr<bool>(), num_segments, xl, yl, bin_size_x,
        bin_size_y, num_bins_x, num_bins_y, deterministic_flag,
        deterministic_flag ? S_h_i64.data_ptr<int64_t>() : nullptr,
        deterministic_flag ? S_v_i64.data_ptr<int64_t>() : nullptr,
        deterministic_flag ? nullptr : S_h_f64.data_ptr<double>(),
        deterministic_flag ? nullptr : S_v_f64.data_ptr<double>(),
        DREAMPLACE_TENSOR_DATA_PTR(density_h, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(density_v, scalar_t), stream);
  });

  return {density_h, density_v};
}

at::Tensor gather_hv(
    at::Tensor grad_output, at::Tensor field_map_x_h, at::Tensor field_map_y_h,
    at::Tensor field_map_x_v, at::Tensor field_map_y_v, at::Tensor segment_pos,
    at::Tensor segment_size_x, at::Tensor segment_size_y, at::Tensor offset_x,
    at::Tensor offset_y, at::Tensor ratio, at::Tensor segment_is_horizontal,
    double xl, double yl, double bin_size_x, double bin_size_y, int num_bins_x,
    int num_bins_y) {
  CHECK_CUDA(grad_output);
  CHECK_CONTIGUOUS(grad_output);
  CHECK_CUDA(field_map_x_h);
  CHECK_CONTIGUOUS(field_map_x_h);
  CHECK_CUDA(field_map_y_h);
  CHECK_CONTIGUOUS(field_map_y_h);
  CHECK_CUDA(field_map_x_v);
  CHECK_CONTIGUOUS(field_map_x_v);
  CHECK_CUDA(field_map_y_v);
  CHECK_CONTIGUOUS(field_map_y_v);
  CHECK_FLAT_CUDA(segment_pos);
  CHECK_EVEN(segment_pos);
  CHECK_CONTIGUOUS(segment_pos);
  CHECK_FLAT_CUDA(segment_size_x);
  CHECK_CONTIGUOUS(segment_size_x);
  CHECK_FLAT_CUDA(segment_size_y);
  CHECK_CONTIGUOUS(segment_size_y);
  CHECK_FLAT_CUDA(ratio);
  CHECK_CONTIGUOUS(ratio);
  CHECK_FLAT_CUDA(segment_is_horizontal);
  CHECK_CONTIGUOUS(segment_is_horizontal);

  const int num_segments = segment_size_x.numel();
  auto grad_pos = at::empty_like(segment_pos);
  if (num_segments == 0) {
    return grad_pos;
  }

  at::Tensor is_h_bool =
      (segment_is_horizontal.scalar_type() == at::ScalarType::Bool)
          ? segment_is_horizontal
          : segment_is_horizontal.to(at::kBool).contiguous();
  const bool has_off_x = offset_x.defined() && offset_x.numel() == num_segments;
  const bool has_off_y = offset_y.defined() && offset_y.numel() == num_segments;
  if (has_off_x) {
    CHECK_FLAT_CUDA(offset_x);
    CHECK_CONTIGUOUS(offset_x);
  }
  if (has_off_y) {
    CHECK_FLAT_CUDA(offset_y);
    CHECK_CONTIGUOUS(offset_y);
  }

  auto f64_opts = segment_pos.options().dtype(at::kDouble);
  auto P_hx = at::empty({num_bins_x + 1, num_bins_y}, f64_opts);
  auto P_hy = at::empty({num_bins_x + 1, num_bins_y}, f64_opts);
  auto P_vx = at::empty({num_bins_x, num_bins_y + 1}, f64_opts);
  auto P_vy = at::empty({num_bins_x, num_bins_y + 1}, f64_opts);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  DREAMPLACE_DISPATCH_FLOATING_TYPES(segment_pos, "gatherHVCudaLauncher", [&] {
    gatherHVCudaLauncher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(grad_output, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(field_map_x_h, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(field_map_y_h, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(field_map_x_v, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(field_map_y_v, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(segment_pos, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(segment_pos, scalar_t) + num_segments,
        DREAMPLACE_TENSOR_DATA_PTR(segment_size_x, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(segment_size_y, scalar_t),
        has_off_x ? DREAMPLACE_TENSOR_DATA_PTR(offset_x, scalar_t) : nullptr,
        has_off_y ? DREAMPLACE_TENSOR_DATA_PTR(offset_y, scalar_t) : nullptr,
        DREAMPLACE_TENSOR_DATA_PTR(ratio, scalar_t),
        is_h_bool.data_ptr<bool>(), num_segments, xl, yl, bin_size_x,
        bin_size_y, num_bins_x, num_bins_y, P_hx.data_ptr<double>(),
        P_hy.data_ptr<double>(), P_vx.data_ptr<double>(),
        P_vy.data_ptr<double>(), DREAMPLACE_TENSOR_DATA_PTR(grad_pos, scalar_t),
        stream);
  });

  return grad_pos;
}

std::vector<at::Tensor> score_soft_2pin(
    at::Tensor x1, at::Tensor y1, at::Tensor x2, at::Tensor y2,
    at::Tensor cost_map_h, at::Tensor cost_map_v, double xl, double yl,
    double bin_size_x, double bin_size_y, double wire_width_h,
    double wire_width_v, int num_bins_x, int num_bins_y) {
  CHECK_FLAT_CUDA(x1);
  CHECK_CONTIGUOUS(x1);
  CHECK_FLAT_CUDA(y1);
  CHECK_CONTIGUOUS(y1);
  CHECK_FLAT_CUDA(x2);
  CHECK_CONTIGUOUS(x2);
  CHECK_FLAT_CUDA(y2);
  CHECK_CONTIGUOUS(y2);
  CHECK_CUDA(cost_map_h);
  CHECK_CONTIGUOUS(cost_map_h);
  CHECK_CUDA(cost_map_v);
  CHECK_CONTIGUOUS(cost_map_v);

  const int num_edges = x1.numel();
  auto cost_h_first = at::empty({num_edges}, x1.options());
  auto cost_v_first = at::empty({num_edges}, x1.options());
  if (num_edges == 0) {
    return {cost_h_first, cost_v_first};
  }

  auto f64_opts = x1.options().dtype(at::kDouble);
  auto P_h = at::empty({num_bins_x + 1, num_bins_y}, f64_opts);
  auto P_v = at::empty({num_bins_x, num_bins_y + 1}, f64_opts);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  DREAMPLACE_DISPATCH_FLOATING_TYPES(x1, "scoreSoft2PinCudaLauncher", [&] {
    scoreSoft2PinCudaLauncher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(x1, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(y1, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(x2, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(y2, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(cost_map_h, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(cost_map_v, scalar_t), num_edges, xl, yl,
        bin_size_x, bin_size_y, wire_width_h, wire_width_v, num_bins_x,
        num_bins_y, P_h.data_ptr<double>(), P_v.data_ptr<double>(),
        DREAMPLACE_TENSOR_DATA_PTR(cost_h_first, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(cost_v_first, scalar_t), stream);
  });

  return {cost_h_first, cost_v_first};
}

DREAMPLACE_END_NAMESPACE

