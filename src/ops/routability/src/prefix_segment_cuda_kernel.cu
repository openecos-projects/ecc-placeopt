/**
 * @file   prefix_segment_cuda_kernel.cu
 * @brief  CUDA kernels for 1D row/col prefix-sum scatter, suffix-sum gather,
 *         and 2-pin Soft-L candidate path scoring.
 */

#include <cstdint>
#include <math.h>
#include <stdio.h>

#include "cuda_runtime.h"
#include "utility/src/utils.cuh"

DREAMPLACE_BEGIN_NAMESPACE

namespace {

constexpr double kFixedPointScale = static_cast<double>(1LL << 36);

__device__ __forceinline__ void computeNodeWeightDevice(
    double coord, double origin, double inv_bin, int num_bins, int& k0,
    double& t) {
  double u = (coord - origin) * inv_bin;
  u = fmin(fmax(u, 0.0), static_cast<double>(num_bins));
  int kf = static_cast<int>(floor(u));
  k0 = min(max(kf, 0), num_bins - 1);
  t = u - static_cast<double>(k0);
}

__device__ __forceinline__ void atomicAddInt64Device(int64_t* address,
                                                     int64_t val) {
  if (val != 0) {
    atomicAdd(reinterpret_cast<unsigned long long*>(address),
              static_cast<unsigned long long>(val));
  }
}

__device__ __forceinline__ void atomicAddDoubleDevice(double* address,
                                                      double val) {
  if (val == 0.0) {
    return;
  }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
  atomicAdd(address, val);
#else
  unsigned long long int* address_as_ull =
      reinterpret_cast<unsigned long long int*>(address);
  unsigned long long int old = *address_as_ull, assumed;
  do {
    assumed = old;
    old = atomicCAS(
        address_as_ull, assumed,
        __double_as_longlong(val + __longlong_as_double(assumed)));
  } while (assumed != old);
#endif
}

template <typename T>
__global__ void splatHVFixedPointKernel(
    const T* __restrict__ seg_x, const T* __restrict__ seg_y,
    const T* __restrict__ seg_sx, const T* __restrict__ seg_sy,
    const T* __restrict__ off_x, const T* __restrict__ off_y,
    const T* __restrict__ ratio, const bool* __restrict__ is_h,
    int num_segments, double xl, double yl, double dx, double dy, double inv_dx,
    double inv_dy, int M, int N, int64_t* __restrict__ S_h,
    int64_t* __restrict__ S_v) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_segments) {
    return;
  }
  const double r = static_cast<double>(ratio[i]);
  if (r == 0.0) {
    return;
  }
  const double X1 =
      static_cast<double>(seg_x[i]) + (off_x ? static_cast<double>(off_x[i]) : 0.0);
  const double Y1 =
      static_cast<double>(seg_y[i]) + (off_y ? static_cast<double>(off_y[i]) : 0.0);
  const double X2 = X1 + static_cast<double>(seg_sx[i]);
  const double Y2 = Y1 + static_cast<double>(seg_sy[i]);
  const double xh_grid = xl + static_cast<double>(M) * dx;
  const double yh_grid = yl + static_cast<double>(N) * dy;
  if (X2 <= X1 || Y2 <= Y1 || X2 <= xl || X1 >= xh_grid || Y2 <= yl ||
      Y1 >= yh_grid) {
    return;
  }

  if (is_h[i]) {
    int k1 = 0, k2 = 0;
    double t1 = 0.0, t2 = 0.0;
    computeNodeWeightDevice(X1, xl, inv_dx, M, k1, t1);
    computeNodeWeightDevice(X2, xl, inv_dx, M, k2, t2);
    const int la = max(static_cast<int>(floor((Y1 - yl) * inv_dy)), 0);
    const int lb = min(static_cast<int>(ceil((Y2 - yl) * inv_dy)), N);
    for (int l = la; l < lb; ++l) {
      const double bin_yl = yl + static_cast<double>(l) * dy;
      const double oy = fmin(Y2, bin_yl + dy) - fmax(Y1, bin_yl);
      if (oy <= 0.0) {
        continue;
      }
      const int64_t Q = llround(r * (oy * inv_dy) * kFixedPointScale);
      if (Q == 0) {
        continue;
      }
      const int64_t q1_hi = llround(static_cast<double>(Q) * t1);
      const int64_t q1_lo = Q - q1_hi;
      const int64_t q2_hi = llround(static_cast<double>(Q) * t2);
      const int64_t q2_lo = Q - q2_hi;
      atomicAddInt64Device(&S_h[static_cast<size_t>(k1) * N + l], q1_lo);
      atomicAddInt64Device(&S_h[static_cast<size_t>(k1 + 1) * N + l], q1_hi);
      atomicAddInt64Device(&S_h[static_cast<size_t>(k2) * N + l], -q2_lo);
      atomicAddInt64Device(&S_h[static_cast<size_t>(k2 + 1) * N + l], -q2_hi);
    }
  } else {
    int l1 = 0, l2 = 0;
    double t1 = 0.0, t2 = 0.0;
    computeNodeWeightDevice(Y1, yl, inv_dy, N, l1, t1);
    computeNodeWeightDevice(Y2, yl, inv_dy, N, l2, t2);
    const int ka = max(static_cast<int>(floor((X1 - xl) * inv_dx)), 0);
    const int kb = min(static_cast<int>(ceil((X2 - xl) * inv_dx)), M);
    for (int k = ka; k < kb; ++k) {
      const double bin_xl = xl + static_cast<double>(k) * dx;
      const double ox = fmin(X2, bin_xl + dx) - fmax(X1, bin_xl);
      if (ox <= 0.0) {
        continue;
      }
      const int64_t Q = llround(r * (ox * inv_dx) * kFixedPointScale);
      if (Q == 0) {
        continue;
      }
      const int64_t q1_hi = llround(static_cast<double>(Q) * t1);
      const int64_t q1_lo = Q - q1_hi;
      const int64_t q2_hi = llround(static_cast<double>(Q) * t2);
      const int64_t q2_lo = Q - q2_hi;
      atomicAddInt64Device(&S_v[static_cast<size_t>(l1) * M + k], q1_lo);
      atomicAddInt64Device(&S_v[static_cast<size_t>(l1 + 1) * M + k], q1_hi);
      atomicAddInt64Device(&S_v[static_cast<size_t>(l2) * M + k], -q2_lo);
      atomicAddInt64Device(&S_v[static_cast<size_t>(l2 + 1) * M + k], -q2_hi);
    }
  }
}

template <typename T>
__global__ void splatHVDoubleKernel(
    const T* __restrict__ seg_x, const T* __restrict__ seg_y,
    const T* __restrict__ seg_sx, const T* __restrict__ seg_sy,
    const T* __restrict__ off_x, const T* __restrict__ off_y,
    const T* __restrict__ ratio, const bool* __restrict__ is_h,
    int num_segments, double xl, double yl, double dx, double dy, double inv_dx,
    double inv_dy, int M, int N, double* __restrict__ S_h,
    double* __restrict__ S_v) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_segments) {
    return;
  }
  const double r = static_cast<double>(ratio[i]);
  if (r == 0.0) {
    return;
  }
  const double X1 =
      static_cast<double>(seg_x[i]) + (off_x ? static_cast<double>(off_x[i]) : 0.0);
  const double Y1 =
      static_cast<double>(seg_y[i]) + (off_y ? static_cast<double>(off_y[i]) : 0.0);
  const double X2 = X1 + static_cast<double>(seg_sx[i]);
  const double Y2 = Y1 + static_cast<double>(seg_sy[i]);
  const double xh_grid = xl + static_cast<double>(M) * dx;
  const double yh_grid = yl + static_cast<double>(N) * dy;
  if (X2 <= X1 || Y2 <= Y1 || X2 <= xl || X1 >= xh_grid || Y2 <= yl ||
      Y1 >= yh_grid) {
    return;
  }

  if (is_h[i]) {
    int k1 = 0, k2 = 0;
    double t1 = 0.0, t2 = 0.0;
    computeNodeWeightDevice(X1, xl, inv_dx, M, k1, t1);
    computeNodeWeightDevice(X2, xl, inv_dx, M, k2, t2);
    const int la = max(static_cast<int>(floor((Y1 - yl) * inv_dy)), 0);
    const int lb = min(static_cast<int>(ceil((Y2 - yl) * inv_dy)), N);
    for (int l = la; l < lb; ++l) {
      const double bin_yl = yl + static_cast<double>(l) * dy;
      const double oy = fmin(Y2, bin_yl + dy) - fmax(Y1, bin_yl);
      if (oy <= 0.0) {
        continue;
      }
      const double w = r * oy * dx;
      atomicAddDoubleDevice(&S_h[static_cast<size_t>(k1) * N + l], w * (1.0 - t1));
      atomicAddDoubleDevice(&S_h[static_cast<size_t>(k1 + 1) * N + l], w * t1);
      atomicAddDoubleDevice(&S_h[static_cast<size_t>(k2) * N + l], -w * (1.0 - t2));
      atomicAddDoubleDevice(&S_h[static_cast<size_t>(k2 + 1) * N + l], -w * t2);
    }
  } else {
    int l1 = 0, l2 = 0;
    double t1 = 0.0, t2 = 0.0;
    computeNodeWeightDevice(Y1, yl, inv_dy, N, l1, t1);
    computeNodeWeightDevice(Y2, yl, inv_dy, N, l2, t2);
    const int ka = max(static_cast<int>(floor((X1 - xl) * inv_dx)), 0);
    const int kb = min(static_cast<int>(ceil((X2 - xl) * inv_dx)), M);
    for (int k = ka; k < kb; ++k) {
      const double bin_xl = xl + static_cast<double>(k) * dx;
      const double ox = fmin(X2, bin_xl + dx) - fmax(X1, bin_xl);
      if (ox <= 0.0) {
        continue;
      }
      const double w = r * ox * dy;
      atomicAddDoubleDevice(&S_v[static_cast<size_t>(l1) * M + k], w * (1.0 - t1));
      atomicAddDoubleDevice(&S_v[static_cast<size_t>(l1 + 1) * M + k], w * t1);
      atomicAddDoubleDevice(&S_v[static_cast<size_t>(l2) * M + k], -w * (1.0 - t2));
      atomicAddDoubleDevice(&S_v[static_cast<size_t>(l2 + 1) * M + k], -w * t2);
    }
  }
}

template <typename T>
__global__ void scanHFixedPointKernel(const int64_t* __restrict__ S_h, int M,
                                      int N, double scale_to_area,
                                      T* __restrict__ density_h) {
  const int l = blockIdx.x * blockDim.x + threadIdx.x;
  if (l >= N) {
    return;
  }
  int64_t acc = 0;
  for (int k = 0; k < M; ++k) {
    acc += S_h[static_cast<size_t>(k) * N + l];
    density_h[static_cast<size_t>(k) * N + l] =
        static_cast<T>(static_cast<double>(acc) * scale_to_area);
  }
}

template <typename T>
__global__ void scanVFixedPointKernel(const int64_t* __restrict__ S_v, int M,
                                      int N, double scale_to_area,
                                      T* __restrict__ density_v) {
  __shared__ T tile[32][33];
  const int tx = threadIdx.x;
  const int k_base = blockIdx.x * 32;
  const int k_own = k_base + tx;
  int64_t acc = 0;

  for (int l_base = 0; l_base < N; l_base += 32) {
    const int chunk_len = min(32, N - l_base);
    if (k_own < M) {
      for (int dl = 0; dl < chunk_len; ++dl) {
        acc += S_v[static_cast<size_t>(l_base + dl) * M + k_own];
        tile[tx][dl] = static_cast<T>(static_cast<double>(acc) * scale_to_area);
      }
    }
    __syncthreads();

    const int l_out = l_base + tx;
    if (l_out < N) {
      for (int dk = 0; dk < 32; ++dk) {
        const int k_out = k_base + dk;
        if (k_out < M) {
          density_v[static_cast<size_t>(k_out) * N + l_out] = tile[dk][tx];
        }
      }
    }
    __syncthreads();
  }
}

template <typename T>
__global__ void scanHDoubleKernel(const double* __restrict__ S_h, int M, int N,
                                  T* __restrict__ density_h) {
  const int l = blockIdx.x * blockDim.x + threadIdx.x;
  if (l >= N) {
    return;
  }
  double acc = 0.0;
  for (int k = 0; k < M; ++k) {
    acc += S_h[static_cast<size_t>(k) * N + l];
    density_h[static_cast<size_t>(k) * N + l] = static_cast<T>(acc);
  }
}

template <typename T>
__global__ void scanVDoubleKernel(const double* __restrict__ S_v, int M, int N,
                                  T* __restrict__ density_v) {
  __shared__ T tile[32][33];
  const int tx = threadIdx.x;
  const int k_base = blockIdx.x * 32;
  const int k_own = k_base + tx;
  double acc = 0.0;

  for (int l_base = 0; l_base < N; l_base += 32) {
    const int chunk_len = min(32, N - l_base);
    if (k_own < M) {
      for (int dl = 0; dl < chunk_len; ++dl) {
        acc += S_v[static_cast<size_t>(l_base + dl) * M + k_own];
        tile[tx][dl] = static_cast<T>(acc);
      }
    }
    __syncthreads();

    const int l_out = l_base + tx;
    if (l_out < N) {
      for (int dk = 0; dk < 32; ++dk) {
        const int k_out = k_base + dk;
        if (k_out < M) {
          density_v[static_cast<size_t>(k_out) * N + l_out] = tile[dk][tx];
        }
      }
    }
    __syncthreads();
  }
}

template <typename T>
__global__ void buildSuffixHKernel(const T* __restrict__ field_h, int M, int N,
                                   double* __restrict__ P_h) {
  const int l = blockIdx.x * blockDim.x + threadIdx.x;
  if (l >= N) {
    return;
  }
  P_h[static_cast<size_t>(M) * N + l] = 0.0;
  double acc = 0.0;
  for (int k = M - 1; k >= 0; --k) {
    acc += static_cast<double>(field_h[static_cast<size_t>(k) * N + l]);
    P_h[static_cast<size_t>(k) * N + l] = acc;
  }
}

template <typename T>
__global__ void buildSuffixVKernel(const T* __restrict__ field_v, int M, int N,
                                   double* __restrict__ P_v) {
  __shared__ double tile[32][33];
  const int tx = threadIdx.x;
  const int k_base = blockIdx.x * 32;
  const int k_own = k_base + tx;
  if (k_own < M) {
    P_v[static_cast<size_t>(k_own) * (N + 1) + N] = 0.0;
  }
  double acc = 0.0;
  const int num_l_tiles = (N + 31) / 32;

  for (int t_idx = num_l_tiles - 1; t_idx >= 0; --t_idx) {
    const int l_base = t_idx * 32;
    const int chunk_len = min(32, N - l_base);
    if (tx < chunk_len) {
      const int l_in = l_base + tx;
      for (int dk = 0; dk < 32; ++dk) {
        const int k_in = k_base + dk;
        tile[tx][dk] = (k_in < M)
                           ? static_cast<double>(
                                 field_v[static_cast<size_t>(k_in) * N + l_in])
                           : 0.0;
      }
    }
    __syncthreads();

    if (k_own < M) {
      for (int dl = chunk_len - 1; dl >= 0; --dl) {
        acc += tile[dl][tx];
        tile[dl][tx] = acc;
      }
    }
    __syncthreads();

    if (tx < chunk_len) {
      const int l_out = l_base + tx;
      for (int dk = 0; dk < 32; ++dk) {
        const int k_out = k_base + dk;
        if (k_out < M) {
          P_v[static_cast<size_t>(k_out) * (N + 1) + l_out] = tile[tx][dk];
        }
      }
    }
    __syncthreads();
  }
}

template <typename T>
__global__ void gatherHVForceKernel(
    const T* __restrict__ grad_out_ptr, const double* __restrict__ P_hx,
    const double* __restrict__ P_hy, const double* __restrict__ P_vx,
    const double* __restrict__ P_vy, const T* __restrict__ seg_x,
    const T* __restrict__ seg_y, const T* __restrict__ seg_sx,
    const T* __restrict__ seg_sy, const T* __restrict__ off_x,
    const T* __restrict__ off_y, const T* __restrict__ ratio,
    const bool* __restrict__ is_h, int num_segments, double xl, double yl,
    double dx, double dy, double inv_dx, double inv_dy, int M, int N,
    T* __restrict__ grad_pos) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_segments) {
    return;
  }
  const double neg_eta = -static_cast<double>(*grad_out_ptr);
  const double r = static_cast<double>(ratio[i]);
  if (r == 0.0 || neg_eta == 0.0) {
    grad_pos[i] = static_cast<T>(0);
    grad_pos[num_segments + i] = static_cast<T>(0);
    return;
  }

  const double X1 =
      static_cast<double>(seg_x[i]) + (off_x ? static_cast<double>(off_x[i]) : 0.0);
  const double Y1 =
      static_cast<double>(seg_y[i]) + (off_y ? static_cast<double>(off_y[i]) : 0.0);
  const double X2 = X1 + static_cast<double>(seg_sx[i]);
  const double Y2 = Y1 + static_cast<double>(seg_sy[i]);
  const double xh_grid = xl + static_cast<double>(M) * dx;
  const double yh_grid = yl + static_cast<double>(N) * dy;
  if (X2 <= X1 || Y2 <= Y1 || X2 <= xl || X1 >= xh_grid || Y2 <= yl ||
      Y1 >= yh_grid) {
    grad_pos[i] = static_cast<T>(0);
    grad_pos[num_segments + i] = static_cast<T>(0);
    return;
  }

  double Gx = 0.0;
  double Gy = 0.0;
  if (is_h[i]) {
    int k1 = 0, k2 = 0;
    double t1 = 0.0, t2 = 0.0;
    computeNodeWeightDevice(X1, xl, inv_dx, M, k1, t1);
    computeNodeWeightDevice(X2, xl, inv_dx, M, k2, t2);
    const int la = max(static_cast<int>(floor((Y1 - yl) * inv_dy)), 0);
    const int lb = min(static_cast<int>(ceil((Y2 - yl) * inv_dy)), N);
    for (int l = la; l < lb; ++l) {
      const double bin_yl = yl + static_cast<double>(l) * dy;
      const double oy = fmin(Y2, bin_yl + dy) - fmax(Y1, bin_yl);
      if (oy <= 0.0) {
        continue;
      }
      const double w = dx * oy;
      const size_t idx10 = static_cast<size_t>(k1) * N + l;
      const size_t idx11 = static_cast<size_t>(k1 + 1) * N + l;
      const size_t idx20 = static_cast<size_t>(k2) * N + l;
      const size_t idx21 = static_cast<size_t>(k2 + 1) * N + l;
      const double vx1 = P_hx[idx10] * (1.0 - t1) + P_hx[idx11] * t1;
      const double vx2 = P_hx[idx20] * (1.0 - t2) + P_hx[idx21] * t2;
      Gx += w * (vx1 - vx2);

      const double vy1 = P_hy[idx10] * (1.0 - t1) + P_hy[idx11] * t1;
      const double vy2 = P_hy[idx20] * (1.0 - t2) + P_hy[idx21] * t2;
      Gy += w * (vy1 - vy2);
    }
  } else {
    int l1 = 0, l2 = 0;
    double t1 = 0.0, t2 = 0.0;
    computeNodeWeightDevice(Y1, yl, inv_dy, N, l1, t1);
    computeNodeWeightDevice(Y2, yl, inv_dy, N, l2, t2);
    const int ka = max(static_cast<int>(floor((X1 - xl) * inv_dx)), 0);
    const int kb = min(static_cast<int>(ceil((X2 - xl) * inv_dx)), M);
    for (int k = ka; k < kb; ++k) {
      const double bin_xl = xl + static_cast<double>(k) * dx;
      const double ox = fmin(X2, bin_xl + dx) - fmax(X1, bin_xl);
      if (ox <= 0.0) {
        continue;
      }
      const double w = dy * ox;
      const size_t row_off = static_cast<size_t>(k) * (N + 1);
      const double vx1 =
          P_vx[row_off + l1] * (1.0 - t1) + P_vx[row_off + l1 + 1] * t1;
      const double vx2 =
          P_vx[row_off + l2] * (1.0 - t2) + P_vx[row_off + l2 + 1] * t2;
      Gx += w * (vx1 - vx2);

      const double vy1 =
          P_vy[row_off + l1] * (1.0 - t1) + P_vy[row_off + l1 + 1] * t1;
      const double vy2 =
          P_vy[row_off + l2] * (1.0 - t2) + P_vy[row_off + l2 + 1] * t2;
      Gy += w * (vy1 - vy2);
    }
  }

  const double scale = neg_eta * r;
  grad_pos[i] = static_cast<T>(scale * Gx);
  grad_pos[num_segments + i] = static_cast<T>(scale * Gy);
}

__device__ __forceinline__ double evalHBandIntegralDevice(
    double X1, double X2, double Y1, double Y2, int k1, double t1, int k2,
    double t2, double xl, double yl, double dx, double dy, double inv_dy, int M,
    int N, const double* __restrict__ P_h) {
  const double xh_grid = xl + static_cast<double>(M) * dx;
  const double yh_grid = yl + static_cast<double>(N) * dy;
  if (X2 <= X1 || Y2 <= Y1 || X2 <= xl || X1 >= xh_grid || Y2 <= yl ||
      Y1 >= yh_grid) {
    return 0.0;
  }
  const int la = max(static_cast<int>(floor((Y1 - yl) * inv_dy)), 0);
  const int lb = min(static_cast<int>(ceil((Y2 - yl) * inv_dy)), N);
  double acc = 0.0;
  for (int l = la; l < lb; ++l) {
    const double bin_yl = yl + static_cast<double>(l) * dy;
    const double oy = fmin(Y2, bin_yl + dy) - fmax(Y1, bin_yl);
    if (oy <= 0.0) {
      continue;
    }
    const double v1 = P_h[static_cast<size_t>(k1) * N + l] * (1.0 - t1) +
                      P_h[static_cast<size_t>(k1 + 1) * N + l] * t1;
    const double v2 = P_h[static_cast<size_t>(k2) * N + l] * (1.0 - t2) +
                      P_h[static_cast<size_t>(k2 + 1) * N + l] * t2;
    acc += (dx * oy) * (v1 - v2);
  }
  return acc;
}

__device__ __forceinline__ double evalVBandIntegralDevice(
    double X1, double X2, double Y1, double Y2, int l1, double t1, int l2,
    double t2, double xl, double yl, double dx, double dy, double inv_dx, int M,
    int N, const double* __restrict__ P_v) {
  const double xh_grid = xl + static_cast<double>(M) * dx;
  const double yh_grid = yl + static_cast<double>(N) * dy;
  if (X2 <= X1 || Y2 <= Y1 || X2 <= xl || X1 >= xh_grid || Y2 <= yl ||
      Y1 >= yh_grid) {
    return 0.0;
  }
  const int ka = max(static_cast<int>(floor((X1 - xl) * inv_dx)), 0);
  const int kb = min(static_cast<int>(ceil((X2 - xl) * inv_dx)), M);
  double acc = 0.0;
  for (int k = ka; k < kb; ++k) {
    const double bin_xl = xl + static_cast<double>(k) * dx;
    const double ox = fmin(X2, bin_xl + dx) - fmax(X1, bin_xl);
    if (ox <= 0.0) {
      continue;
    }
    const size_t row_off = static_cast<size_t>(k) * (N + 1);
    const double v1 =
        P_v[row_off + l1] * (1.0 - t1) + P_v[row_off + l1 + 1] * t1;
    const double v2 =
        P_v[row_off + l2] * (1.0 - t2) + P_v[row_off + l2 + 1] * t2;
    acc += (dy * ox) * (v1 - v2);
  }
  return acc;
}

template <typename T>
__global__ void scoreSoft2PinKernel(
    const T* __restrict__ x1, const T* __restrict__ y1,
    const T* __restrict__ x2, const T* __restrict__ y2,
    const double* __restrict__ P_h, const double* __restrict__ P_v,
    int num_edges, double xl, double yl, double dx, double dy, double inv_dx,
    double inv_dy, double half_wh, double half_wv, int M, int N,
    T* __restrict__ cost_h_first, T* __restrict__ cost_v_first) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= num_edges) {
    return;
  }
  const double px1 = static_cast<double>(x1[e]);
  const double py1 = static_cast<double>(y1[e]);
  const double px2 = static_cast<double>(x2[e]);
  const double py2 = static_cast<double>(y2[e]);
  const double xmin = fmin(px1, px2);
  const double xmax = fmax(px1, px2);
  const double ymin = fmin(py1, py2);
  const double ymax = fmax(py1, py2);

  double ih_y1 = 0.0;
  double ih_y2 = 0.0;
  if (xmax - xmin > 1e-6 && half_wh > 0.5e-6) {
    int k1 = 0, k2 = 0;
    double tx1 = 0.0, tx2 = 0.0;
    computeNodeWeightDevice(xmin, xl, inv_dx, M, k1, tx1);
    computeNodeWeightDevice(xmax, xl, inv_dx, M, k2, tx2);
    ih_y1 = evalHBandIntegralDevice(xmin, xmax, py1 - half_wh, py1 + half_wh,
                                    k1, tx1, k2, tx2, xl, yl, dx, dy, inv_dy, M,
                                    N, P_h);
    ih_y2 = evalHBandIntegralDevice(xmin, xmax, py2 - half_wh, py2 + half_wh,
                                    k1, tx1, k2, tx2, xl, yl, dx, dy, inv_dy, M,
                                    N, P_h);
  }

  double iv_x2 = 0.0;
  double iv_x1 = 0.0;
  if (ymax - ymin > 1e-6 && half_wv > 0.5e-6) {
    int l1 = 0, l2 = 0;
    double ty1 = 0.0, ty2 = 0.0;
    computeNodeWeightDevice(ymin, yl, inv_dy, N, l1, ty1);
    computeNodeWeightDevice(ymax, yl, inv_dy, N, l2, ty2);
    iv_x2 = evalVBandIntegralDevice(px2 - half_wv, px2 + half_wv, ymin, ymax,
                                    l1, ty1, l2, ty2, xl, yl, dx, dy, inv_dx, M,
                                    N, P_v);
    iv_x1 = evalVBandIntegralDevice(px1 - half_wv, px1 + half_wv, ymin, ymax,
                                    l1, ty1, l2, ty2, xl, yl, dx, dy, inv_dx, M,
                                    N, P_v);
  }

  cost_h_first[e] = static_cast<T>(ih_y1 + iv_x2);
  cost_v_first[e] = static_cast<T>(iv_x1 + ih_y2);
}

}  // namespace

template <typename T>
int scatterHVCudaLauncher(
    const T* seg_x, const T* seg_y, const T* seg_sx, const T* seg_sy,
    const T* off_x, const T* off_y, const T* ratio, const bool* is_h,
    int num_segments, double xl, double yl, double dx, double dy, int M, int N,
    bool deterministic_flag, int64_t* S_h_i64, int64_t* S_v_i64,
    double* S_h_f64, double* S_v_f64, T* density_h, T* density_v,
    cudaStream_t stream) {
  const int threads = 256;
  const double inv_dx = 1.0 / dx;
  const double inv_dy = 1.0 / dy;
  const double bin_area = dx * dy;

  if (deterministic_flag) {
    if (num_segments > 0) {
      splatHVFixedPointKernel<T>
          <<<ceilDiv(num_segments, threads), threads, 0, stream>>>(
              seg_x, seg_y, seg_sx, seg_sy, off_x, off_y, ratio, is_h,
              num_segments, xl, yl, dx, dy, inv_dx, inv_dy, M, N, S_h_i64,
              S_v_i64);
    }
    const double scale_to_area = bin_area / kFixedPointScale;
    if (N > 0 && M > 0) {
      scanHFixedPointKernel<T><<<ceilDiv(N, 256), 256, 0, stream>>>(
          S_h_i64, M, N, scale_to_area, density_h);
      scanVFixedPointKernel<T><<<ceilDiv(M, 32), 32, 0, stream>>>(
          S_v_i64, M, N, scale_to_area, density_v);
    }
  } else {
    if (num_segments > 0) {
      splatHVDoubleKernel<T>
          <<<ceilDiv(num_segments, threads), threads, 0, stream>>>(
              seg_x, seg_y, seg_sx, seg_sy, off_x, off_y, ratio, is_h,
              num_segments, xl, yl, dx, dy, inv_dx, inv_dy, M, N, S_h_f64,
              S_v_f64);
    }
    if (N > 0 && M > 0) {
      scanHDoubleKernel<T><<<ceilDiv(N, 256), 256, 0, stream>>>(S_h_f64, M, N,
                                                                density_h);
      scanVDoubleKernel<T><<<ceilDiv(M, 32), 32, 0, stream>>>(S_v_f64, M, N,
                                                              density_v);
    }
  }
  return 0;
}

template <typename T>
int gatherHVCudaLauncher(
    const T* grad_out_ptr, const T* field_xh, const T* field_yh,
    const T* field_xv, const T* field_yv, const T* seg_x, const T* seg_y,
    const T* seg_sx, const T* seg_sy, const T* off_x, const T* off_y,
    const T* ratio, const bool* is_h, int num_segments, double xl, double yl,
    double dx, double dy, int M, int N, double* P_hx, double* P_hy,
    double* P_vx, double* P_vy, T* grad_pos, cudaStream_t stream) {
  if (N > 0 && M > 0) {
    buildSuffixHKernel<T><<<ceilDiv(N, 256), 256, 0, stream>>>(field_xh, M, N,
                                                               P_hx);
    buildSuffixHKernel<T><<<ceilDiv(N, 256), 256, 0, stream>>>(field_yh, M, N,
                                                               P_hy);
    buildSuffixVKernel<T><<<ceilDiv(M, 32), 32, 0, stream>>>(field_xv, M, N,
                                                             P_vx);
    buildSuffixVKernel<T><<<ceilDiv(M, 32), 32, 0, stream>>>(field_yv, M, N,
                                                             P_vy);
  }
  if (num_segments > 0) {
    const int threads = 256;
    gatherHVForceKernel<T>
        <<<ceilDiv(num_segments, threads), threads, 0, stream>>>(
            grad_out_ptr, P_hx, P_hy, P_vx, P_vy, seg_x, seg_y, seg_sx, seg_sy,
            off_x, off_y, ratio, is_h, num_segments, xl, yl, dx, dy, 1.0 / dx,
            1.0 / dy, M, N, grad_pos);
  }
  return 0;
}

template <typename T>
int scoreSoft2PinCudaLauncher(
    const T* x1, const T* y1, const T* x2, const T* y2, const T* cost_map_h,
    const T* cost_map_v, int num_edges, double xl, double yl, double dx,
    double dy, double wire_width_h, double wire_width_v, int M, int N,
    double* P_h, double* P_v, T* cost_h_first, T* cost_v_first,
    cudaStream_t stream) {
  if (N > 0 && M > 0) {
    buildSuffixHKernel<T><<<ceilDiv(N, 256), 256, 0, stream>>>(cost_map_h, M, N,
                                                               P_h);
    buildSuffixVKernel<T><<<ceilDiv(M, 32), 32, 0, stream>>>(cost_map_v, M, N,
                                                             P_v);
  }
  if (num_edges > 0) {
    const int threads = 256;
    scoreSoft2PinKernel<T>
        <<<ceilDiv(num_edges, threads), threads, 0, stream>>>(
            x1, y1, x2, y2, P_h, P_v, num_edges, xl, yl, dx, dy, 1.0 / dx,
            1.0 / dy, 0.5 * wire_width_h, 0.5 * wire_width_v, M, N,
            cost_h_first, cost_v_first);
  }
  return 0;
}

#define REGISTER_PREFIX_SEGMENT_LAUNCHER(T)                                    \
  template int scatterHVCudaLauncher<T>(                                       \
      const T* seg_x, const T* seg_y, const T* seg_sx, const T* seg_sy,        \
      const T* off_x, const T* off_y, const T* ratio, const bool* is_h,        \
      int num_segments, double xl, double yl, double dx, double dy, int M,     \
      int N, bool deterministic_flag, int64_t* S_h_i64, int64_t* S_v_i64,      \
      double* S_h_f64, double* S_v_f64, T* density_h, T* density_v,            \
      cudaStream_t stream);                                                    \
  template int gatherHVCudaLauncher<T>(                                        \
      const T* grad_out_ptr, const T* field_xh, const T* field_yh,             \
      const T* field_xv, const T* field_yv, const T* seg_x, const T* seg_y,    \
      const T* seg_sx, const T* seg_sy, const T* off_x, const T* off_y,        \
      const T* ratio, const bool* is_h, int num_segments, double xl,           \
      double yl, double dx, double dy, int M, int N, double* P_hx,             \
      double* P_hy, double* P_vx, double* P_vy, T* grad_pos,                   \
      cudaStream_t stream);                                                    \
  template int scoreSoft2PinCudaLauncher<T>(                                   \
      const T* x1, const T* y1, const T* x2, const T* y2, const T* cost_map_h, \
      const T* cost_map_v, int num_edges, double xl, double yl, double dx,     \
      double dy, double wire_width_h, double wire_width_v, int M, int N,       \
      double* P_h, double* P_v, T* cost_h_first, T* cost_v_first,              \
      cudaStream_t stream);

REGISTER_PREFIX_SEGMENT_LAUNCHER(float);
REGISTER_PREFIX_SEGMENT_LAUNCHER(double);

DREAMPLACE_END_NAMESPACE
