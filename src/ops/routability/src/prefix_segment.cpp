/**
 * @file   prefix_segment.cpp
 * @brief  Exact 1D row/col prefix-sum scatter and suffix-sum gather for
 *         horizontal and vertical routing segments (CPU OpenMP backend).
 */

#include "utility/src/torch.h"
#include "utility/src/utils.h"

#include <cmath>
#include <cstdint>
#include <omp.h>
#include <vector>

DREAMPLACE_BEGIN_NAMESPACE

namespace {

constexpr double kFixedPointScale = static_cast<double>(1LL << 36);

inline void compute_node_weight(double coord, double origin, double inv_bin,
                                int num_bins, int& k0, double& t) {
  double u = (coord - origin) * inv_bin;
  if (u < 0.0) {
    u = 0.0;
  } else if (u > static_cast<double>(num_bins)) {
    u = static_cast<double>(num_bins);
  }
  int kf = static_cast<int>(std::floor(u));
  k0 = (kf < num_bins - 1) ? kf : (num_bins - 1);
  if (k0 < 0) {
    k0 = 0;
  }
  t = u - static_cast<double>(k0);
}

inline void atomic_add_int64(int64_t* dst, int64_t val) {
  if (val != 0) {
    __atomic_fetch_add(dst, val, __ATOMIC_RELAXED);
  }
}

inline void atomic_add_double_cpu(double* dst, double val) {
  if (val != 0.0) {
#pragma omp atomic
    *dst += val;
  }
}

template <typename T>
void build_suffix_h_cpu(const T* field_h, int M, int N, int num_threads,
                        double* P_h) {
#pragma omp parallel for num_threads(num_threads)
  for (int l = 0; l < N; ++l) {
    P_h[M * N + l] = 0.0;
    double acc = 0.0;
    for (int k = M - 1; k >= 0; --k) {
      acc += static_cast<double>(field_h[k * N + l]);
      P_h[k * N + l] = acc;
    }
  }
}

template <typename T>
void build_suffix_v_cpu(const T* field_v, int M, int N, int num_threads,
                        double* P_v) {
#pragma omp parallel for num_threads(num_threads)
  for (int k = 0; k < M; ++k) {
    const int row_off = k * (N + 1);
    P_v[row_off + N] = 0.0;
    double acc = 0.0;
    for (int l = N - 1; l >= 0; --l) {
      acc += static_cast<double>(field_v[k * N + l]);
      P_v[row_off + l] = acc;
    }
  }
}

inline double eval_h_band_integral(double X1, double X2, double Y1, double Y2,
                                   double xl, double yl, double dx, double dy,
                                   double inv_dx, double inv_dy, int M, int N,
                                   const double* P_h) {
  const double xh_grid = xl + static_cast<double>(M) * dx;
  const double yh_grid = yl + static_cast<double>(N) * dy;
  if (X2 <= X1 || Y2 <= Y1 || X2 <= xl || X1 >= xh_grid || Y2 <= yl ||
      Y1 >= yh_grid) {
    return 0.0;
  }
  int k1 = 0, k2 = 0;
  double t1 = 0.0, t2 = 0.0;
  compute_node_weight(X1, xl, inv_dx, M, k1, t1);
  compute_node_weight(X2, xl, inv_dx, M, k2, t2);

  int la = std::max(static_cast<int>(std::floor((Y1 - yl) * inv_dy)), 0);
  int lb = std::min(static_cast<int>(std::ceil((Y2 - yl) * inv_dy)), N);
  double acc = 0.0;
  for (int l = la; l < lb; ++l) {
    const double bin_yl = yl + static_cast<double>(l) * dy;
    const double oy = std::min(Y2, bin_yl + dy) - std::max(Y1, bin_yl);
    if (oy <= 0.0) {
      continue;
    }
    const double v1 =
        P_h[k1 * N + l] * (1.0 - t1) + P_h[(k1 + 1) * N + l] * t1;
    const double v2 =
        P_h[k2 * N + l] * (1.0 - t2) + P_h[(k2 + 1) * N + l] * t2;
    acc += (dx * oy) * (v1 - v2);
  }
  return acc;
}

inline double eval_v_band_integral(double X1, double X2, double Y1, double Y2,
                                   double xl, double yl, double dx, double dy,
                                   double inv_dx, double inv_dy, int M, int N,
                                   const double* P_v) {
  const double xh_grid = xl + static_cast<double>(M) * dx;
  const double yh_grid = yl + static_cast<double>(N) * dy;
  if (X2 <= X1 || Y2 <= Y1 || X2 <= xl || X1 >= xh_grid || Y2 <= yl ||
      Y1 >= yh_grid) {
    return 0.0;
  }
  int l1 = 0, l2 = 0;
  double t1 = 0.0, t2 = 0.0;
  compute_node_weight(Y1, yl, inv_dy, N, l1, t1);
  compute_node_weight(Y2, yl, inv_dy, N, l2, t2);

  int ka = std::max(static_cast<int>(std::floor((X1 - xl) * inv_dx)), 0);
  int kb = std::min(static_cast<int>(std::ceil((X2 - xl) * inv_dx)), M);
  double acc = 0.0;
  for (int k = ka; k < kb; ++k) {
    const double bin_xl = xl + static_cast<double>(k) * dx;
    const double ox = std::min(X2, bin_xl + dx) - std::max(X1, bin_xl);
    if (ox <= 0.0) {
      continue;
    }
    const int row_off = k * (N + 1);
    const double v1 =
        P_v[row_off + l1] * (1.0 - t1) + P_v[row_off + l1 + 1] * t1;
    const double v2 =
        P_v[row_off + l2] * (1.0 - t2) + P_v[row_off + l2 + 1] * t2;
    acc += (dy * ox) * (v1 - v2);
  }
  return acc;
}

template <typename T>
void scatter_hv_cpu_launcher(
    const T* seg_x, const T* seg_y, const T* seg_sx, const T* seg_sy,
    const T* off_x, const T* off_y, const T* ratio, const bool* is_h,
    int num_segments, double xl, double yl, double dx, double dy, int M, int N,
    bool deterministic_flag, int num_threads, T* density_h, T* density_v) {
  const double inv_dx = 1.0 / dx;
  const double inv_dy = 1.0 / dy;
  const double bin_area = dx * dy;
  const double xh_grid = xl + static_cast<double>(M) * dx;
  const double yh_grid = yl + static_cast<double>(N) * dy;

  if (deterministic_flag) {
    std::vector<int64_t> S_h(static_cast<size_t>(M + 1) * N, 0);
    std::vector<int64_t> S_v(static_cast<size_t>(N + 1) * M, 0);

#pragma omp parallel for num_threads(num_threads)
    for (int i = 0; i < num_segments; ++i) {
      const double r = static_cast<double>(ratio[i]);
      if (r == 0.0) {
        continue;
      }
      const double X1 =
          static_cast<double>(seg_x[i]) + (off_x ? static_cast<double>(off_x[i]) : 0.0);
      const double Y1 =
          static_cast<double>(seg_y[i]) + (off_y ? static_cast<double>(off_y[i]) : 0.0);
      const double X2 = X1 + static_cast<double>(seg_sx[i]);
      const double Y2 = Y1 + static_cast<double>(seg_sy[i]);
      if (X2 <= X1 || Y2 <= Y1 || X2 <= xl || X1 >= xh_grid || Y2 <= yl ||
          Y1 >= yh_grid) {
        continue;
      }

      if (is_h[i]) {
        int k1 = 0, k2 = 0;
        double t1 = 0.0, t2 = 0.0;
        compute_node_weight(X1, xl, inv_dx, M, k1, t1);
        compute_node_weight(X2, xl, inv_dx, M, k2, t2);
        const int la = std::max(static_cast<int>(std::floor((Y1 - yl) * inv_dy)), 0);
        const int lb = std::min(static_cast<int>(std::ceil((Y2 - yl) * inv_dy)), N);
        for (int l = la; l < lb; ++l) {
          const double bin_yl = yl + static_cast<double>(l) * dy;
          const double oy = std::min(Y2, bin_yl + dy) - std::max(Y1, bin_yl);
          if (oy <= 0.0) {
            continue;
          }
          const int64_t Q = std::llround(r * (oy * inv_dy) * kFixedPointScale);
          if (Q == 0) {
            continue;
          }
          const int64_t q1_hi = std::llround(static_cast<double>(Q) * t1);
          const int64_t q1_lo = Q - q1_hi;
          const int64_t q2_hi = std::llround(static_cast<double>(Q) * t2);
          const int64_t q2_lo = Q - q2_hi;
          atomic_add_int64(&S_h[static_cast<size_t>(k1) * N + l], q1_lo);
          atomic_add_int64(&S_h[static_cast<size_t>(k1 + 1) * N + l], q1_hi);
          atomic_add_int64(&S_h[static_cast<size_t>(k2) * N + l], -q2_lo);
          atomic_add_int64(&S_h[static_cast<size_t>(k2 + 1) * N + l], -q2_hi);
        }
      } else {
        int l1 = 0, l2 = 0;
        double t1 = 0.0, t2 = 0.0;
        compute_node_weight(Y1, yl, inv_dy, N, l1, t1);
        compute_node_weight(Y2, yl, inv_dy, N, l2, t2);
        const int ka = std::max(static_cast<int>(std::floor((X1 - xl) * inv_dx)), 0);
        const int kb = std::min(static_cast<int>(std::ceil((X2 - xl) * inv_dx)), M);
        for (int k = ka; k < kb; ++k) {
          const double bin_xl = xl + static_cast<double>(k) * dx;
          const double ox = std::min(X2, bin_xl + dx) - std::max(X1, bin_xl);
          if (ox <= 0.0) {
            continue;
          }
          const int64_t Q = std::llround(r * (ox * inv_dx) * kFixedPointScale);
          if (Q == 0) {
            continue;
          }
          const int64_t q1_hi = std::llround(static_cast<double>(Q) * t1);
          const int64_t q1_lo = Q - q1_hi;
          const int64_t q2_hi = std::llround(static_cast<double>(Q) * t2);
          const int64_t q2_lo = Q - q2_hi;
          atomic_add_int64(&S_v[static_cast<size_t>(l1) * M + k], q1_lo);
          atomic_add_int64(&S_v[static_cast<size_t>(l1 + 1) * M + k], q1_hi);
          atomic_add_int64(&S_v[static_cast<size_t>(l2) * M + k], -q2_lo);
          atomic_add_int64(&S_v[static_cast<size_t>(l2 + 1) * M + k], -q2_hi);
        }
      }
    }

    const double scale_to_area = bin_area / kFixedPointScale;
#pragma omp parallel for num_threads(num_threads)
    for (int l = 0; l < N; ++l) {
      int64_t acc = 0;
      for (int k = 0; k < M; ++k) {
        acc += S_h[static_cast<size_t>(k) * N + l];
        density_h[k * N + l] = static_cast<T>(static_cast<double>(acc) * scale_to_area);
      }
    }

#pragma omp parallel for num_threads(num_threads)
    for (int k = 0; k < M; ++k) {
      int64_t acc = 0;
      for (int l = 0; l < N; ++l) {
        acc += S_v[static_cast<size_t>(l) * M + k];
        density_v[k * N + l] = static_cast<T>(static_cast<double>(acc) * scale_to_area);
      }
    }
  } else {
    std::vector<double> S_h(static_cast<size_t>(M + 1) * N, 0.0);
    std::vector<double> S_v(static_cast<size_t>(N + 1) * M, 0.0);

#pragma omp parallel for num_threads(num_threads)
    for (int i = 0; i < num_segments; ++i) {
      const double r = static_cast<double>(ratio[i]);
      if (r == 0.0) {
        continue;
      }
      const double X1 =
          static_cast<double>(seg_x[i]) + (off_x ? static_cast<double>(off_x[i]) : 0.0);
      const double Y1 =
          static_cast<double>(seg_y[i]) + (off_y ? static_cast<double>(off_y[i]) : 0.0);
      const double X2 = X1 + static_cast<double>(seg_sx[i]);
      const double Y2 = Y1 + static_cast<double>(seg_sy[i]);
      if (X2 <= X1 || Y2 <= Y1 || X2 <= xl || X1 >= xh_grid || Y2 <= yl ||
          Y1 >= yh_grid) {
        continue;
      }

      if (is_h[i]) {
        int k1 = 0, k2 = 0;
        double t1 = 0.0, t2 = 0.0;
        compute_node_weight(X1, xl, inv_dx, M, k1, t1);
        compute_node_weight(X2, xl, inv_dx, M, k2, t2);
        const int la = std::max(static_cast<int>(std::floor((Y1 - yl) * inv_dy)), 0);
        const int lb = std::min(static_cast<int>(std::ceil((Y2 - yl) * inv_dy)), N);
        for (int l = la; l < lb; ++l) {
          const double bin_yl = yl + static_cast<double>(l) * dy;
          const double oy = std::min(Y2, bin_yl + dy) - std::max(Y1, bin_yl);
          if (oy <= 0.0) {
            continue;
          }
          const double w = r * oy * dx;
          atomic_add_double_cpu(&S_h[static_cast<size_t>(k1) * N + l], w * (1.0 - t1));
          atomic_add_double_cpu(&S_h[static_cast<size_t>(k1 + 1) * N + l], w * t1);
          atomic_add_double_cpu(&S_h[static_cast<size_t>(k2) * N + l], -w * (1.0 - t2));
          atomic_add_double_cpu(&S_h[static_cast<size_t>(k2 + 1) * N + l], -w * t2);
        }
      } else {
        int l1 = 0, l2 = 0;
        double t1 = 0.0, t2 = 0.0;
        compute_node_weight(Y1, yl, inv_dy, N, l1, t1);
        compute_node_weight(Y2, yl, inv_dy, N, l2, t2);
        const int ka = std::max(static_cast<int>(std::floor((X1 - xl) * inv_dx)), 0);
        const int kb = std::min(static_cast<int>(std::ceil((X2 - xl) * inv_dx)), M);
        for (int k = ka; k < kb; ++k) {
          const double bin_xl = xl + static_cast<double>(k) * dx;
          const double ox = std::min(X2, bin_xl + dx) - std::max(X1, bin_xl);
          if (ox <= 0.0) {
            continue;
          }
          const double w = r * ox * dy;
          atomic_add_double_cpu(&S_v[static_cast<size_t>(l1) * M + k], w * (1.0 - t1));
          atomic_add_double_cpu(&S_v[static_cast<size_t>(l1 + 1) * M + k], w * t1);
          atomic_add_double_cpu(&S_v[static_cast<size_t>(l2) * M + k], -w * (1.0 - t2));
          atomic_add_double_cpu(&S_v[static_cast<size_t>(l2 + 1) * M + k], -w * t2);
        }
      }
    }

#pragma omp parallel for num_threads(num_threads)
    for (int l = 0; l < N; ++l) {
      double acc = 0.0;
      for (int k = 0; k < M; ++k) {
        acc += S_h[static_cast<size_t>(k) * N + l];
        density_h[k * N + l] = static_cast<T>(acc);
      }
    }

#pragma omp parallel for num_threads(num_threads)
    for (int k = 0; k < M; ++k) {
      double acc = 0.0;
      for (int l = 0; l < N; ++l) {
        acc += S_v[static_cast<size_t>(l) * M + k];
        density_v[k * N + l] = static_cast<T>(acc);
      }
    }
  }
}

template <typename T>
void gather_hv_cpu_launcher(
    const T* grad_out_ptr, const T* field_xh, const T* field_yh,
    const T* field_xv, const T* field_yv, const T* seg_x, const T* seg_y,
    const T* seg_sx, const T* seg_sy, const T* off_x, const T* off_y,
    const T* ratio, const bool* is_h, int num_segments, double xl, double yl,
    double dx, double dy, int M, int N, int num_threads, T* grad_pos) {
  std::vector<double> P_hx(static_cast<size_t>(M + 1) * N, 0.0);
  std::vector<double> P_hy(static_cast<size_t>(M + 1) * N, 0.0);
  std::vector<double> P_vx(static_cast<size_t>(M) * (N + 1), 0.0);
  std::vector<double> P_vy(static_cast<size_t>(M) * (N + 1), 0.0);

  build_suffix_h_cpu<T>(field_xh, M, N, num_threads, P_hx.data());
  build_suffix_h_cpu<T>(field_yh, M, N, num_threads, P_hy.data());
  build_suffix_v_cpu<T>(field_xv, M, N, num_threads, P_vx.data());
  build_suffix_v_cpu<T>(field_yv, M, N, num_threads, P_vy.data());

  const double inv_dx = 1.0 / dx;
  const double inv_dy = 1.0 / dy;
  const double xh_grid = xl + static_cast<double>(M) * dx;
  const double yh_grid = yl + static_cast<double>(N) * dy;
  const double neg_eta = -static_cast<double>(*grad_out_ptr);

#pragma omp parallel for num_threads(num_threads)
  for (int i = 0; i < num_segments; ++i) {
    const double r = static_cast<double>(ratio[i]);
    if (r == 0.0 || neg_eta == 0.0) {
      grad_pos[i] = static_cast<T>(0);
      grad_pos[num_segments + i] = static_cast<T>(0);
      continue;
    }
    const double X1 =
        static_cast<double>(seg_x[i]) + (off_x ? static_cast<double>(off_x[i]) : 0.0);
    const double Y1 =
        static_cast<double>(seg_y[i]) + (off_y ? static_cast<double>(off_y[i]) : 0.0);
    const double X2 = X1 + static_cast<double>(seg_sx[i]);
    const double Y2 = Y1 + static_cast<double>(seg_sy[i]);
    if (X2 <= X1 || Y2 <= Y1 || X2 <= xl || X1 >= xh_grid || Y2 <= yl ||
        Y1 >= yh_grid) {
      grad_pos[i] = static_cast<T>(0);
      grad_pos[num_segments + i] = static_cast<T>(0);
      continue;
    }

    double Gx = 0.0;
    double Gy = 0.0;
    if (is_h[i]) {
      int k1 = 0, k2 = 0;
      double t1 = 0.0, t2 = 0.0;
      compute_node_weight(X1, xl, inv_dx, M, k1, t1);
      compute_node_weight(X2, xl, inv_dx, M, k2, t2);
      const int la = std::max(static_cast<int>(std::floor((Y1 - yl) * inv_dy)), 0);
      const int lb = std::min(static_cast<int>(std::ceil((Y2 - yl) * inv_dy)), N);
      for (int l = la; l < lb; ++l) {
        const double bin_yl = yl + static_cast<double>(l) * dy;
        const double oy = std::min(Y2, bin_yl + dy) - std::max(Y1, bin_yl);
        if (oy <= 0.0) {
          continue;
        }
        const double w = dx * oy;
        const double vx1 =
            P_hx[k1 * N + l] * (1.0 - t1) + P_hx[(k1 + 1) * N + l] * t1;
        const double vx2 =
            P_hx[k2 * N + l] * (1.0 - t2) + P_hx[(k2 + 1) * N + l] * t2;
        Gx += w * (vx1 - vx2);

        const double vy1 =
            P_hy[k1 * N + l] * (1.0 - t1) + P_hy[(k1 + 1) * N + l] * t1;
        const double vy2 =
            P_hy[k2 * N + l] * (1.0 - t2) + P_hy[(k2 + 1) * N + l] * t2;
        Gy += w * (vy1 - vy2);
      }
    } else {
      int l1 = 0, l2 = 0;
      double t1 = 0.0, t2 = 0.0;
      compute_node_weight(Y1, yl, inv_dy, N, l1, t1);
      compute_node_weight(Y2, yl, inv_dy, N, l2, t2);
      const int ka = std::max(static_cast<int>(std::floor((X1 - xl) * inv_dx)), 0);
      const int kb = std::min(static_cast<int>(std::ceil((X2 - xl) * inv_dx)), M);
      for (int k = ka; k < kb; ++k) {
        const double bin_xl = xl + static_cast<double>(k) * dx;
        const double ox = std::min(X2, bin_xl + dx) - std::max(X1, bin_xl);
        if (ox <= 0.0) {
          continue;
        }
        const double w = dy * ox;
        const int row_off = k * (N + 1);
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
}

template <typename T>
void score_soft_2pin_cpu_launcher(
    const T* x1, const T* y1, const T* x2, const T* y2, const T* cost_map_h,
    const T* cost_map_v, int num_edges, double xl, double yl, double dx,
    double dy, double wire_width_h, double wire_width_v, int M, int N,
    int num_threads, T* cost_h_first, T* cost_v_first) {
  std::vector<double> P_h(static_cast<size_t>(M + 1) * N, 0.0);
  std::vector<double> P_v(static_cast<size_t>(M) * (N + 1), 0.0);
  build_suffix_h_cpu<T>(cost_map_h, M, N, num_threads, P_h.data());
  build_suffix_v_cpu<T>(cost_map_v, M, N, num_threads, P_v.data());

  const double inv_dx = 1.0 / dx;
  const double inv_dy = 1.0 / dy;
  const double half_wh = 0.5 * wire_width_h;
  const double half_wv = 0.5 * wire_width_v;

#pragma omp parallel for num_threads(num_threads)
  for (int e = 0; e < num_edges; ++e) {
    const double px1 = static_cast<double>(x1[e]);
    const double py1 = static_cast<double>(y1[e]);
    const double px2 = static_cast<double>(x2[e]);
    const double py2 = static_cast<double>(y2[e]);
    const double xmin = std::min(px1, px2);
    const double xmax = std::max(px1, px2);
    const double ymin = std::min(py1, py2);
    const double ymax = std::max(py1, py2);

    double ih_y1 = 0.0;
    double ih_y2 = 0.0;
    if (xmax - xmin > 1e-6 && wire_width_h > 1e-6) {
      ih_y1 = eval_h_band_integral(xmin, xmax, py1 - half_wh, py1 + half_wh, xl,
                                   yl, dx, dy, inv_dx, inv_dy, M, N, P_h.data());
      ih_y2 = eval_h_band_integral(xmin, xmax, py2 - half_wh, py2 + half_wh, xl,
                                   yl, dx, dy, inv_dx, inv_dy, M, N, P_h.data());
    }

    double iv_x2 = 0.0;
    double iv_x1 = 0.0;
    if (ymax - ymin > 1e-6 && wire_width_v > 1e-6) {
      iv_x2 = eval_v_band_integral(px2 - half_wv, px2 + half_wv, ymin, ymax, xl,
                                   yl, dx, dy, inv_dx, inv_dy, M, N, P_v.data());
      iv_x1 = eval_v_band_integral(px1 - half_wv, px1 + half_wv, ymin, ymax, xl,
                                   yl, dx, dy, inv_dx, inv_dy, M, N, P_v.data());
    }

    cost_h_first[e] = static_cast<T>(ih_y1 + iv_x2);
    cost_v_first[e] = static_cast<T>(iv_x1 + ih_y2);
  }
}

}  // namespace

std::vector<at::Tensor> scatter_hv(
    at::Tensor segment_pos, at::Tensor segment_size_x,
    at::Tensor segment_size_y, at::Tensor offset_x, at::Tensor offset_y,
    at::Tensor ratio, at::Tensor segment_is_horizontal, double xl, double yl,
    double bin_size_x, double bin_size_y, int num_bins_x, int num_bins_y,
    bool deterministic_flag) {
  CHECK_FLAT_CPU(segment_pos);
  CHECK_EVEN(segment_pos);
  CHECK_CONTIGUOUS(segment_pos);
  CHECK_FLAT_CPU(segment_size_x);
  CHECK_CONTIGUOUS(segment_size_x);
  CHECK_FLAT_CPU(segment_size_y);
  CHECK_CONTIGUOUS(segment_size_y);
  CHECK_FLAT_CPU(ratio);
  CHECK_CONTIGUOUS(ratio);
  CHECK_FLAT_CPU(segment_is_horizontal);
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
    CHECK_FLAT_CPU(offset_x);
    CHECK_CONTIGUOUS(offset_x);
  }
  if (has_off_y) {
    CHECK_FLAT_CPU(offset_y);
    CHECK_CONTIGUOUS(offset_y);
  }

  DREAMPLACE_DISPATCH_FLOATING_TYPES(segment_pos, "scatter_hv_cpu", [&] {
    scatter_hv_cpu_launcher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(segment_pos, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(segment_pos, scalar_t) + num_segments,
        DREAMPLACE_TENSOR_DATA_PTR(segment_size_x, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(segment_size_y, scalar_t),
        has_off_x ? DREAMPLACE_TENSOR_DATA_PTR(offset_x, scalar_t) : nullptr,
        has_off_y ? DREAMPLACE_TENSOR_DATA_PTR(offset_y, scalar_t) : nullptr,
        DREAMPLACE_TENSOR_DATA_PTR(ratio, scalar_t),
        is_h_bool.data_ptr<bool>(), num_segments, xl, yl, bin_size_x,
        bin_size_y, num_bins_x, num_bins_y, deterministic_flag,
        at::get_num_threads(), DREAMPLACE_TENSOR_DATA_PTR(density_h, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(density_v, scalar_t));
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
  CHECK_CPU(grad_output);
  CHECK_CONTIGUOUS(grad_output);
  CHECK_CPU(field_map_x_h);
  CHECK_CONTIGUOUS(field_map_x_h);
  CHECK_CPU(field_map_y_h);
  CHECK_CONTIGUOUS(field_map_y_h);
  CHECK_CPU(field_map_x_v);
  CHECK_CONTIGUOUS(field_map_x_v);
  CHECK_CPU(field_map_y_v);
  CHECK_CONTIGUOUS(field_map_y_v);
  CHECK_FLAT_CPU(segment_pos);
  CHECK_EVEN(segment_pos);
  CHECK_CONTIGUOUS(segment_pos);
  CHECK_FLAT_CPU(segment_size_x);
  CHECK_CONTIGUOUS(segment_size_x);
  CHECK_FLAT_CPU(segment_size_y);
  CHECK_CONTIGUOUS(segment_size_y);
  CHECK_FLAT_CPU(ratio);
  CHECK_CONTIGUOUS(ratio);
  CHECK_FLAT_CPU(segment_is_horizontal);
  CHECK_CONTIGUOUS(segment_is_horizontal);

  const int num_segments = segment_size_x.numel();
  auto grad_pos = at::zeros_like(segment_pos);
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
    CHECK_FLAT_CPU(offset_x);
    CHECK_CONTIGUOUS(offset_x);
  }
  if (has_off_y) {
    CHECK_FLAT_CPU(offset_y);
    CHECK_CONTIGUOUS(offset_y);
  }

  DREAMPLACE_DISPATCH_FLOATING_TYPES(segment_pos, "gather_hv_cpu", [&] {
    gather_hv_cpu_launcher<scalar_t>(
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
        bin_size_y, num_bins_x, num_bins_y, at::get_num_threads(),
        DREAMPLACE_TENSOR_DATA_PTR(grad_pos, scalar_t));
  });

  return grad_pos;
}

std::vector<at::Tensor> score_soft_2pin(
    at::Tensor x1, at::Tensor y1, at::Tensor x2, at::Tensor y2,
    at::Tensor cost_map_h, at::Tensor cost_map_v, double xl, double yl,
    double bin_size_x, double bin_size_y, double wire_width_h,
    double wire_width_v, int num_bins_x, int num_bins_y) {
  CHECK_FLAT_CPU(x1);
  CHECK_CONTIGUOUS(x1);
  CHECK_FLAT_CPU(y1);
  CHECK_CONTIGUOUS(y1);
  CHECK_FLAT_CPU(x2);
  CHECK_CONTIGUOUS(x2);
  CHECK_FLAT_CPU(y2);
  CHECK_CONTIGUOUS(y2);
  CHECK_CPU(cost_map_h);
  CHECK_CONTIGUOUS(cost_map_h);
  CHECK_CPU(cost_map_v);
  CHECK_CONTIGUOUS(cost_map_v);

  const int num_edges = x1.numel();
  auto cost_h_first = at::zeros({num_edges}, x1.options());
  auto cost_v_first = at::zeros({num_edges}, x1.options());
  if (num_edges == 0) {
    return {cost_h_first, cost_v_first};
  }

  DREAMPLACE_DISPATCH_FLOATING_TYPES(x1, "score_soft_2pin_cpu", [&] {
    score_soft_2pin_cpu_launcher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(x1, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(y1, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(x2, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(y2, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(cost_map_h, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(cost_map_v, scalar_t), num_edges, xl, yl,
        bin_size_x, bin_size_y, wire_width_h, wire_width_v, num_bins_x,
        num_bins_y, at::get_num_threads(),
        DREAMPLACE_TENSOR_DATA_PTR(cost_h_first, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(cost_v_first, scalar_t));
  });

  return {cost_h_first, cost_v_first};
}

DREAMPLACE_END_NAMESPACE

