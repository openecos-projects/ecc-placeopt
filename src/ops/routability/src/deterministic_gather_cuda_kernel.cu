#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cstdint>

namespace ecc_placeopt::ops {
namespace {

template <typename scalar_t>
__global__ void deterministic_gather_backward_kernel(
    const scalar_t* __restrict__ grad_output,
    const int64_t* __restrict__ order,
    const int64_t* __restrict__ unique_indices,
    const int64_t* __restrict__ offsets,
    int64_t num_unique,
    scalar_t* __restrict__ grad_values) {
  const int64_t u = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (u >= num_unique) return;
  const int64_t beg = offsets[u];
  const int64_t end = offsets[u + 1];
  double acc = 0.0;
  for (int64_t k = beg; k < end; ++k) {
    acc += static_cast<double>(grad_output[order[k]]);
  }
  grad_values[unique_indices[u]] = static_cast<scalar_t>(acc);
}

}  // namespace

at::Tensor deterministic_gather_backward_cuda(
    const at::Tensor& grad_output,
    const at::Tensor& order,
    const at::Tensor& unique_indices,
    const at::Tensor& offsets,
    int64_t input_numel) {
  c10::cuda::CUDAGuard device_guard(grad_output.device());
  auto grad_values = grad_output.new_zeros({input_numel});
  const int64_t num_unique = unique_indices.numel();
  if (num_unique == 0 || grad_output.numel() == 0) return grad_values;

  auto g_c = grad_output.contiguous();
  auto ord_c = order.contiguous();
  auto uniq_c = unique_indices.contiguous();
  auto off_c = offsets.contiguous();

  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((num_unique + kThreads - 1) / kThreads);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  AT_DISPATCH_FLOATING_TYPES(g_c.scalar_type(), "deterministic_gather_backward_cuda", [&] {
    deterministic_gather_backward_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
        g_c.data_ptr<scalar_t>(),
        ord_c.data_ptr<int64_t>(),
        uniq_c.data_ptr<int64_t>(),
        off_c.data_ptr<int64_t>(),
        num_unique,
        grad_values.data_ptr<scalar_t>());
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return grad_values;
}

}  // namespace ecc_placeopt::ops
