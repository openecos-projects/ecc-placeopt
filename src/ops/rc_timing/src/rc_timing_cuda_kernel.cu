#include "rc_timing_cuda.h"

#include <c10/cuda/CUDAException.h>

namespace {

constexpr int kBlockSize = 256;

__device__ inline float atomicAddCompat(float* addr, float val) {
  return atomicAdd(addr, val);
}

__device__ inline double atomicAddCompat(double* addr, double val) {
#if __CUDA_ARCH__ >= 600
  return atomicAdd(addr, val);
#else
  unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(addr);
  unsigned long long int old = *address_as_ull, assumed;
  do {
    assumed = old;
    old = atomicCAS(address_as_ull, assumed,
                    __double_as_longlong(val + __longlong_as_double(assumed)));
  } while (assumed != old);
  return __longlong_as_double(old);
#endif
}

template <typename scalar_t>
__global__ void rcLoadForwardSmallNetsKernel(
    const int32_t* __restrict__ small_net_ids, int32_t num_small_nets,
    const int32_t* __restrict__ pin_start, const int32_t* __restrict__ pin_to,
    const int32_t* __restrict__ topo_sort, const int32_t* __restrict__ topo_sort_start,
    int32_t num_nodes, int32_t num_edges, int32_t topo_len,
    scalar_t* __restrict__ load) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_small_nets) return;
  const int32_t net = small_net_ids[idx];
  const int32_t start = max(0, topo_sort_start[net]);
  const int32_t end = min(topo_len, topo_sort_start[net + 1]);
  for (int32_t i = end - 1; i >= start; --i) {
    const int32_t u = topo_sort[i];
    if (u < 0 || u >= num_nodes) continue;
    scalar_t acc = load[u];
    const int32_t e0 = max(0, pin_start[u]);
    const int32_t e1 = min(num_edges, pin_start[u + 1]);
    for (int32_t e = e0; e < e1; ++e) {
      const int32_t v = pin_to[e];
      if (v >= 0 && v < num_nodes) acc += load[v];
    }
    load[u] = acc;
  }
}

template <typename scalar_t>
__global__ void rcLoadBackwardSmallNetsKernel(
    const int32_t* __restrict__ small_net_ids, int32_t num_small_nets,
    const int32_t* __restrict__ pin_start, const int32_t* __restrict__ pin_to,
    const int32_t* __restrict__ topo_sort, const int32_t* __restrict__ topo_sort_start,
    int32_t num_nodes, int32_t num_edges, int32_t topo_len,
    scalar_t* __restrict__ grad_cap) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_small_nets) return;
  const int32_t net = small_net_ids[idx];
  const int32_t start = max(0, topo_sort_start[net]);
  const int32_t end = min(topo_len, topo_sort_start[net + 1]);
  for (int32_t i = start; i < end; ++i) {
    const int32_t u = topo_sort[i];
    if (u < 0 || u >= num_nodes) continue;
    const scalar_t g = grad_cap[u];
    const int32_t e0 = max(0, pin_start[u]);
    const int32_t e1 = min(num_edges, pin_start[u + 1]);
    for (int32_t e = e0; e < e1; ++e) {
      const int32_t v = pin_to[e];
      if (v >= 0 && v < num_nodes) grad_cap[v] += g;
    }
  }
}

template <typename scalar_t>
__global__ void rcTreeAffineForwardSmallNetsKernel(
    const int32_t* __restrict__ small_net_ids, int32_t num_small_nets,
    const scalar_t* __restrict__ res, const scalar_t* __restrict__ weight,
    const int32_t* __restrict__ pin_fa, const int32_t* __restrict__ topo_sort,
    const int32_t* __restrict__ topo_sort_start, int32_t num_nodes, int32_t topo_len,
    scalar_t* __restrict__ out) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_small_nets) return;
  const int32_t net = small_net_ids[idx];
  const int32_t start = max(0, topo_sort_start[net]);
  const int32_t end = min(topo_len, topo_sort_start[net + 1]);
  for (int32_t i = start; i < end; ++i) {
    const int32_t u = topo_sort[i];
    if (u < 0 || u >= num_nodes) continue;
    const int32_t p = pin_fa[u];
    if (p >= 0 && p < num_nodes) {
      out[u] = out[p] + res[u] * weight[u];
    }
  }
}

template <typename scalar_t>
__global__ void rcTreeAffineBackwardSmallNetsKernel(
    const int32_t* __restrict__ small_net_ids, int32_t num_small_nets,
    const int32_t* __restrict__ pin_fa, const int32_t* __restrict__ topo_sort,
    const int32_t* __restrict__ topo_sort_start, int32_t num_nodes, int32_t topo_len,
    scalar_t* __restrict__ accum_grad) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_small_nets) return;
  const int32_t net = small_net_ids[idx];
  const int32_t start = max(0, topo_sort_start[net]);
  const int32_t end = min(topo_len, topo_sort_start[net + 1]);
  for (int32_t i = end - 1; i >= start; --i) {
    const int32_t u = topo_sort[i];
    if (u < 0 || u >= num_nodes) continue;
    const int32_t p = pin_fa[u];
    if (p >= 0 && p < num_nodes) {
      accum_grad[p] += accum_grad[u];
    }
  }
}

template <typename scalar_t>
__global__ void rcTreePushUpLevelKernel(
    const int32_t* __restrict__ level_nodes, int32_t count,
    const int32_t* __restrict__ parent, int32_t num_nodes, scalar_t* __restrict__ values) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const int32_t u = level_nodes[idx];
  if (u < 0 || u >= num_nodes) return;
  const int32_t p = parent[u];
  if (p >= 0 && p < num_nodes) {
    atomicAddCompat(&values[p], values[u]);
  }
}

template <typename scalar_t>
__global__ void rcTreePushDownAccumKernel(
    const int32_t* __restrict__ level_nodes, int32_t count,
    const int32_t* __restrict__ parent, int32_t num_nodes, scalar_t* __restrict__ values) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const int32_t u = level_nodes[idx];
  if (u < 0 || u >= num_nodes) return;
  const int32_t p = parent[u];
  if (p >= 0 && p < num_nodes) {
    values[u] += values[p];
  }
}

template <typename scalar_t>
__global__ void rcTreeAffineForwardLevelKernel(
    const int32_t* __restrict__ level_nodes, int32_t count,
    const scalar_t* __restrict__ res, const scalar_t* __restrict__ weight,
    const int32_t* __restrict__ pin_fa, int32_t num_nodes, scalar_t* __restrict__ out) {
  const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const int32_t u = level_nodes[idx];
  if (u < 0 || u >= num_nodes) return;
  const int32_t p = pin_fa[u];
  if (p >= 0 && p < num_nodes) {
    out[u] = out[p] + res[u] * weight[u];
  }
}

template <typename scalar_t>
__global__ void rcTreeAffineBackwardGradsKernel(
    int32_t num_nodes, const scalar_t* __restrict__ accum_grad,
    const scalar_t* __restrict__ res, const scalar_t* __restrict__ weight,
    const int32_t* __restrict__ pin_fa,
    scalar_t* __restrict__ grad_res, scalar_t* __restrict__ grad_weight) {
  const int32_t u = blockIdx.x * blockDim.x + threadIdx.x;
  if (u >= num_nodes) return;
  const int32_t p = pin_fa[u];
  if (p >= 0 && p < num_nodes) {
    const scalar_t g = accum_grad[u];
    grad_res[u] = g * weight[u];
    grad_weight[u] = g * res[u];
  } else {
    grad_res[u] = scalar_t(0);
    grad_weight[u] = scalar_t(0);
  }
}

template <typename scalar_t>
__global__ void rcMulVecKernel(
    int32_t n, const scalar_t* __restrict__ a, const scalar_t* __restrict__ b,
    scalar_t* __restrict__ out) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] * b[i];
}

template <typename scalar_t>
__global__ void rcMulVecTopoKernel(
    int32_t topo_len, const int32_t* __restrict__ topo_sort, int32_t num_nodes,
    const scalar_t* __restrict__ a, const scalar_t* __restrict__ b,
    scalar_t* __restrict__ out) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= topo_len) return;
  const int32_t u = topo_sort[i];
  if (u >= 0 && u < num_nodes) {
    out[u] = a[u] * b[u];
  }
}

template <typename scalar_t>
__global__ void rcLdelayBackwardGradsKernel(
    int32_t num_nodes, const scalar_t* __restrict__ accum_grad,
    const scalar_t* __restrict__ cap, const scalar_t* __restrict__ delay,
    scalar_t* __restrict__ grad_cap, scalar_t* __restrict__ grad_delay) {
  const int32_t u = blockIdx.x * blockDim.x + threadIdx.x;
  if (u >= num_nodes) return;
  const scalar_t g = accum_grad[u];
  grad_cap[u] = g * delay[u];
  grad_delay[u] = g * cap[u];
}

}  // namespace

template <typename scalar_t>
void rcLoadForwardSmallNetsLauncher(
    const int32_t* small_net_ids, int32_t num_small_nets,
    const int32_t* pin_start, const int32_t* pin_to,
    const int32_t* topo_sort, const int32_t* topo_sort_start,
    int32_t num_nodes, int32_t num_edges, int32_t topo_len,
    scalar_t* load, cudaStream_t stream) {
  if (num_small_nets <= 0) return;
  const int grid = (num_small_nets + kBlockSize - 1) / kBlockSize;
  rcLoadForwardSmallNetsKernel<scalar_t><<<grid, kBlockSize, 0, stream>>>(
      small_net_ids, num_small_nets, pin_start, pin_to, topo_sort, topo_sort_start,
      num_nodes, num_edges, topo_len, load);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
void rcLoadBackwardSmallNetsLauncher(
    const int32_t* small_net_ids, int32_t num_small_nets,
    const int32_t* pin_start, const int32_t* pin_to,
    const int32_t* topo_sort, const int32_t* topo_sort_start,
    int32_t num_nodes, int32_t num_edges, int32_t topo_len,
    scalar_t* grad_cap, cudaStream_t stream) {
  if (num_small_nets <= 0) return;
  const int grid = (num_small_nets + kBlockSize - 1) / kBlockSize;
  rcLoadBackwardSmallNetsKernel<scalar_t><<<grid, kBlockSize, 0, stream>>>(
      small_net_ids, num_small_nets, pin_start, pin_to, topo_sort, topo_sort_start,
      num_nodes, num_edges, topo_len, grad_cap);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
void rcTreeAffineForwardSmallNetsLauncher(
    const int32_t* small_net_ids, int32_t num_small_nets,
    const scalar_t* res, const scalar_t* weight,
    const int32_t* pin_fa, const int32_t* topo_sort,
    const int32_t* topo_sort_start, int32_t num_nodes, int32_t topo_len,
    scalar_t* out, cudaStream_t stream) {
  if (num_small_nets <= 0) return;
  const int grid = (num_small_nets + kBlockSize - 1) / kBlockSize;
  rcTreeAffineForwardSmallNetsKernel<scalar_t><<<grid, kBlockSize, 0, stream>>>(
      small_net_ids, num_small_nets, res, weight, pin_fa, topo_sort, topo_sort_start,
      num_nodes, topo_len, out);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
void rcTreeAffineBackwardSmallNetsLauncher(
    const int32_t* small_net_ids, int32_t num_small_nets,
    const int32_t* pin_fa, const int32_t* topo_sort,
    const int32_t* topo_sort_start, int32_t num_nodes, int32_t topo_len,
    scalar_t* accum_grad, cudaStream_t stream) {
  if (num_small_nets <= 0) return;
  const int grid = (num_small_nets + kBlockSize - 1) / kBlockSize;
  rcTreeAffineBackwardSmallNetsKernel<scalar_t><<<grid, kBlockSize, 0, stream>>>(
      small_net_ids, num_small_nets, pin_fa, topo_sort, topo_sort_start,
      num_nodes, topo_len, accum_grad);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
void rcTreePushUpLevelLauncher(
    const int32_t* level_nodes, int32_t count,
    const int32_t* parent, int32_t num_nodes, scalar_t* values, cudaStream_t stream) {
  if (count <= 0) return;
  const int grid = (count + kBlockSize - 1) / kBlockSize;
  rcTreePushUpLevelKernel<scalar_t><<<grid, kBlockSize, 0, stream>>>(
      level_nodes, count, parent, num_nodes, values);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
void rcTreePushDownAccumLauncher(
    const int32_t* level_nodes, int32_t count,
    const int32_t* parent, int32_t num_nodes, scalar_t* values, cudaStream_t stream) {
  if (count <= 0) return;
  const int grid = (count + kBlockSize - 1) / kBlockSize;
  rcTreePushDownAccumKernel<scalar_t><<<grid, kBlockSize, 0, stream>>>(
      level_nodes, count, parent, num_nodes, values);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
void rcTreeAffineForwardLevelLauncher(
    const int32_t* level_nodes, int32_t count,
    const scalar_t* res, const scalar_t* weight, const int32_t* pin_fa,
    int32_t num_nodes, scalar_t* out, cudaStream_t stream) {
  if (count <= 0) return;
  const int grid = (count + kBlockSize - 1) / kBlockSize;
  rcTreeAffineForwardLevelKernel<scalar_t><<<grid, kBlockSize, 0, stream>>>(
      level_nodes, count, res, weight, pin_fa, num_nodes, out);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
void rcTreeAffineBackwardGradsLauncher(
    int32_t num_nodes, const scalar_t* accum_grad, const scalar_t* res,
    const scalar_t* weight, const int32_t* pin_fa,
    scalar_t* grad_res, scalar_t* grad_weight, cudaStream_t stream) {
  if (num_nodes <= 0) return;
  const int grid = (num_nodes + kBlockSize - 1) / kBlockSize;
  rcTreeAffineBackwardGradsKernel<scalar_t><<<grid, kBlockSize, 0, stream>>>(
      num_nodes, accum_grad, res, weight, pin_fa, grad_res, grad_weight);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
void rcMulVecLauncher(
    int32_t n, const scalar_t* a, const scalar_t* b,
    scalar_t* out, cudaStream_t stream) {
  if (n <= 0) return;
  const int grid = (n + kBlockSize - 1) / kBlockSize;
  rcMulVecKernel<scalar_t><<<grid, kBlockSize, 0, stream>>>(n, a, b, out);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
void rcMulVecTopoLauncher(
    int32_t topo_len, const int32_t* topo_sort, int32_t num_nodes,
    const scalar_t* a, const scalar_t* b, scalar_t* out, cudaStream_t stream) {
  if (topo_len <= 0 || num_nodes <= 0) return;
  const int grid = (topo_len + kBlockSize - 1) / kBlockSize;
  rcMulVecTopoKernel<scalar_t><<<grid, kBlockSize, 0, stream>>>(
      topo_len, topo_sort, num_nodes, a, b, out);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
void rcLdelayBackwardGradsLauncher(
    int32_t num_nodes, const scalar_t* accum_grad, const scalar_t* cap,
    const scalar_t* delay, scalar_t* grad_cap, scalar_t* grad_delay,
    cudaStream_t stream) {
  if (num_nodes <= 0) return;
  const int grid = (num_nodes + kBlockSize - 1) / kBlockSize;
  rcLdelayBackwardGradsKernel<scalar_t><<<grid, kBlockSize, 0, stream>>>(
      num_nodes, accum_grad, cap, delay, grad_cap, grad_delay);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#define INSTANTIATE_RC_TIMING(T) \
  template void rcLoadForwardSmallNetsLauncher<T>(const int32_t*, int32_t, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, T*, cudaStream_t); \
  template void rcLoadBackwardSmallNetsLauncher<T>(const int32_t*, int32_t, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t, T*, cudaStream_t); \
  template void rcTreeAffineForwardSmallNetsLauncher<T>(const int32_t*, int32_t, const T*, const T*, const int32_t*, const int32_t*, const int32_t*, int32_t, int32_t, T*, cudaStream_t); \
  template void rcTreeAffineBackwardSmallNetsLauncher<T>(const int32_t*, int32_t, const int32_t*, const int32_t*, const int32_t*, int32_t, int32_t, T*, cudaStream_t); \
  template void rcTreePushUpLevelLauncher<T>(const int32_t*, int32_t, const int32_t*, int32_t, T*, cudaStream_t); \
  template void rcTreePushDownAccumLauncher<T>(const int32_t*, int32_t, const int32_t*, int32_t, T*, cudaStream_t); \
  template void rcTreeAffineForwardLevelLauncher<T>(const int32_t*, int32_t, const T*, const T*, const int32_t*, int32_t, T*, cudaStream_t); \
  template void rcTreeAffineBackwardGradsLauncher<T>(int32_t, const T*, const T*, const T*, const int32_t*, T*, T*, cudaStream_t); \
  template void rcMulVecLauncher<T>(int32_t, const T*, const T*, T*, cudaStream_t); \
  template void rcMulVecTopoLauncher<T>(int32_t, const int32_t*, int32_t, const T*, const T*, T*, cudaStream_t); \
  template void rcLdelayBackwardGradsLauncher<T>(int32_t, const T*, const T*, const T*, T*, T*, cudaStream_t);

INSTANTIATE_RC_TIMING(float)
INSTANTIATE_RC_TIMING(double)
