/// @file native_gpugr_cpu.cpp
/// @brief OpenMP C++17 CPU implementation + unified CPU/CUDA dispatchers for
///        Native 3D Global Router (RSMT, Exact Movable Obs, Gear 1 Matrix-Free 3D DGR,
///        Stratified Discrete 3D L-Pattern, and Gear 2 3D L/Z + X-Z-Y-Z BSP Maze RRR).

#include <ecc_placeopt/ops/native_gpugr/native_gpugr_common.h>
#include <ecc_placeopt/ops/native_gpugr/native_gpugr_kernels.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ecc_placeopt::ops::native_gpugr {

namespace {

// ============================================================================
// Atomic helpers for OpenMP CPU
// ============================================================================

inline void atomicAddFloat(float* addr, float val) {
  if (val == 0.0f) return;
#ifdef _OPENMP
#pragma omp atomic update
#endif
  *addr += val;
}

inline void atomicAddDouble(double* addr, double val) {
  if (val == 0.0) return;
#ifdef _OPENMP
#pragma omp atomic update
#endif
  *addr += val;
}

inline int32_t atomicFetchAddInt(int32_t* addr, int32_t val) {
#if defined(__GNUC__) || defined(__clang__)
  return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED);
#else
  int32_t old = 0;
#ifdef _OPENMP
#pragma omp atomic capture
#endif
  {
    old = *addr;
    *addr += val;
  }
  return old;
#endif
}

inline void atomicOrU32(uint32_t* addr, uint32_t mask) {
  if (mask == 0u) return;
#if defined(__GNUC__) || defined(__clang__)
  __atomic_fetch_or(addr, mask, __ATOMIC_RELAXED);
#else
#ifdef _OPENMP
#pragma omp critical(native_gpugr_bitset_or)
#endif
  *addr |= mask;
#endif
}

// ============================================================================
// Part 1: Obstacle/Congestion-Aware RSMT (CPU)
// ============================================================================

struct HostMetricGrid {
  const float* w_h = nullptr;      // [nx, ny]
  const float* w_v = nullptr;      // [nx, ny]
  const double* pref_h = nullptr;  // [ny, nx + 1]
  const double* pref_v = nullptr;  // [nx, ny + 1]
  int nx = 0;
  int ny = 0;
  double xl = 0.0;
  double yl = 0.0;
  double dx = 1.0;
  double dy = 1.0;
  double inv_dx = 1.0;
  double inv_dy = 1.0;
  bool enabled = false;

  inline int binX(double x) const {
    int i = static_cast<int>(std::floor((x - xl) * inv_dx));
    return i < 0 ? 0 : (i >= nx ? nx - 1 : i);
  }

  inline int binY(double y) const {
    int j = static_cast<int>(std::floor((y - yl) * inv_dy));
    return j < 0 ? 0 : (j >= ny ? ny - 1 : j);
  }

  inline double antiderivH(double x, int row_j) const {
    const double u = (x - xl) * inv_dx;
    if (u <= 0.0) return x - xl;
    const double xh = xl + static_cast<double>(nx) * dx;
    const size_t base_p = static_cast<size_t>(row_j) * (nx + 1);
    if (u >= static_cast<double>(nx)) {
      return dx * pref_h[base_p + nx] + (x - xh);
    }
    int k = static_cast<int>(u);
    if (k >= nx) k = nx - 1;
    const double frac = u - static_cast<double>(k);
    const double w = std::fmax(static_cast<double>(w_h[static_cast<size_t>(k) * ny + row_j]), 1.0);
    return dx * (pref_h[base_p + k] + frac * w);
  }

  inline double antiderivV(double y, int col_i) const {
    const double v = (y - yl) * inv_dy;
    if (v <= 0.0) return y - yl;
    const double yh = yl + static_cast<double>(ny) * dy;
    const size_t base_p = static_cast<size_t>(col_i) * (ny + 1);
    if (v >= static_cast<double>(ny)) {
      return dy * pref_v[base_p + ny] + (y - yh);
    }
    int l = static_cast<int>(v);
    if (l >= ny) l = ny - 1;
    const double frac = v - static_cast<double>(l);
    const double w = std::fmax(static_cast<double>(w_v[static_cast<size_t>(col_i) * ny + l]), 1.0);
    return dy * (pref_v[base_p + l] + frac * w);
  }

  inline float dist(float x1, float y1, float x2, float y2) const {
    if (!enabled) {
      return std::fabs(x1 - x2) + std::fabs(y1 - y2);
    }
    const double dx1 = static_cast<double>(x1);
    const double dy1 = static_cast<double>(y1);
    const double dx2 = static_cast<double>(x2);
    const double dy2 = static_cast<double>(y2);
    const double xmin = std::fmin(dx1, dx2);
    const double xmax = std::fmax(dx1, dx2);
    const double ymin = std::fmin(dy1, dy2);
    const double ymax = std::fmax(dy1, dy2);

    const int j1 = binY(dy1);
    const int j2 = binY(dy2);
    const int i1 = binX(dx1);
    const int i2 = binX(dx2);
    const double h_y1 = antiderivH(xmax, j1) - antiderivH(xmin, j1);
    const double h_y2 = antiderivH(xmax, j2) - antiderivH(xmin, j2);
    const double v_x2 = antiderivV(ymax, i2) - antiderivV(ymin, i2);
    const double v_x1 = antiderivV(ymax, i1) - antiderivV(ymin, i1);
    return static_cast<float>(std::fmin(h_y1 + v_x2, v_x1 + h_y2));
  }
};

inline void median3WithIdxHost(float a, int ia, float b, int ib, float c, int ic,
                               float& m_val, int& m_idx) {
  if ((a <= b && b <= c) || (c <= b && b <= a)) {
    m_val = b;
    m_idx = ib;
  } else if ((b <= a && a <= c) || (c <= a && a <= b)) {
    m_val = a;
    m_idx = ia;
  } else {
    m_val = c;
    m_idx = ic;
  }
}

// ============================================================================
// Part 2: 3D Router Helper Functions (matching gpu_router_cuda_kernel.cu)
// ============================================================================

inline int lowerBoundIntHost(const int32_t* arr, int lo, int hi, int val) {
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (arr[mid] < val)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

inline int upperBoundIntHost(const int32_t* arr, int lo, int hi, int val) {
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (arr[mid] <= val)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

void stampMovableMacrosCpu(
    const float* node_x, const float* node_y,
    const float* node_sx, const float* node_sy,
    const uint8_t* mov_macro_mask, int num_movable,
    const Grid3DMeta& g,
    const float* cap_3d,
    float* mov_obs_3d) {
  const size_t plane = static_cast<size_t>(g.X) * g.Y;
  const int max_blk_l = std::min(g.L, 4);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
  for (int i = 0; i < num_movable; ++i) {
    if (!mov_macro_mask[i]) continue;
    const float x1 = node_x[i];
    const float y1 = node_y[i];
    const float x2 = x1 + node_sx[i];
    const float y2 = y1 + node_sy[i];
    const int gx0 = coordToBin(x1, g.xl, g.inv_gw, g.X);
    const int gx1 = coordToBin(x2, g.xl, g.inv_gw, g.X);
    const int gy0 = coordToBin(y1, g.yl, g.inv_gh, g.Y);
    const int gy1 = coordToBin(y2, g.yl, g.inv_gh, g.Y);

    for (int l = g.l_start; l < max_blk_l; ++l) {
      for (int gx = gx0; gx <= gx1; ++gx) {
        const float bx0 = g.xl + gx * g.gcell_w;
        const float ox = std::fmax(0.0f, std::fmin(x2, bx0 + g.gcell_w) - std::fmax(x1, bx0)) * g.inv_gw;
        if (ox <= 0.0f) continue;
        for (int gy = gy0; gy <= gy1; ++gy) {
          const float by0 = g.yl + gy * g.gcell_h;
          const float oy = std::fmax(0.0f, std::fmin(y2, by0 + g.gcell_h) - std::fmax(y1, by0)) * g.inv_gh;
          if (oy <= 0.0f) continue;
          const size_t idx = static_cast<size_t>(l) * plane + static_cast<size_t>(gx) * g.Y + gy;
          atomicAddFloat(&mov_obs_3d[idx], 0.8f * ox * oy * cap_3d[idx]);
        }
      }
    }
  }
}

inline float computeInCellUsedAreaCpu(
    int l, int x, int y,
    const float* fix_obs_3d,
    const float* mov_obs_3d,
    const float* raw_wire_dmd_3d,
    const Grid3DMeta& g, size_t plane) {
  const size_t loff = static_cast<size_t>(l) * plane;
  float ans = 0.0f;
  if (g.layer_is_h[l]) {
    if (x > 0) {
      const size_t i0 = loff + static_cast<size_t>(x - 1) * g.Y + y;
      ans += std::fmax(fix_obs_3d[i0], 0.0f) + std::fmax(mov_obs_3d[i0], 0.0f) + std::fmax(raw_wire_dmd_3d[i0], 0.0f);
    }
    if (x + 1 < g.X) {
      const size_t i1 = loff + static_cast<size_t>(x) * g.Y + y;
      ans += std::fmax(fix_obs_3d[i1], 0.0f) + std::fmax(mov_obs_3d[i1], 0.0f) + std::fmax(raw_wire_dmd_3d[i1], 0.0f);
    }
  } else {
    if (y > 0) {
      const size_t i0 = loff + static_cast<size_t>(x) * g.Y + (y - 1);
      ans += std::fmax(fix_obs_3d[i0], 0.0f) + std::fmax(mov_obs_3d[i0], 0.0f) + std::fmax(raw_wire_dmd_3d[i0], 0.0f);
    }
    if (y + 1 < g.Y) {
      const size_t i1 = loff + static_cast<size_t>(x) * g.Y + y;
      ans += std::fmax(fix_obs_3d[i1], 0.0f) + std::fmax(mov_obs_3d[i1], 0.0f) + std::fmax(raw_wire_dmd_3d[i1], 0.0f);
    }
  }
  return 0.5f * ans;
}

inline float computeTwoCellsViaUsageCpu(
    int l, int x, int y,
    const float* via_cnt_3d,
    const Grid3DMeta& g, size_t plane) {
  const size_t loff = static_cast<size_t>(l) * plane;
  const float v0 = std::fmax(via_cnt_3d[loff + static_cast<size_t>(x) * g.Y + y], 0.0f);
  float v1 = 0.0f;
  if (g.layer_is_h[l]) {
    if (x + 1 < g.X) v1 = std::fmax(via_cnt_3d[loff + static_cast<size_t>(x + 1) * g.Y + y], 0.0f);
  } else {
    if (y + 1 < g.Y) v1 = std::fmax(via_cnt_3d[loff + static_cast<size_t>(x) * g.Y + (y + 1)], 0.0f);
  }
  return 1.5f * std::sqrt(0.5f * (v0 + v1));
}

void update3dCongestionCostsCpu(
    const float* cap_3d,
    const float* fix_obs_3d,
    const float* mov_obs_3d,
    const float* raw_wire_dmd_3d,
    const float* via_cnt_3d,
    const Grid3DMeta& g,
    float logistic_slope,
    float ovfl_weight,
    float unit_via_cost,
    float* cost_wire_3d,
    float* cost_via_3d) {
  const size_t plane = static_cast<size_t>(g.X) * g.Y;
  const size_t tot = static_cast<size_t>(g.L) * plane;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t idx_s = 0; idx_s < static_cast<int64_t>(tot); ++idx_s) {
    const size_t idx = static_cast<size_t>(idx_s);
    const int l = static_cast<int>(idx / plane);
    const int rem = static_cast<int>(idx % plane);
    const int x = rem / g.Y;
    const int y = rem % g.Y;

    if (l + 1 < g.L) {
      float v_lo = 0.0f;
      if (l >= g.l_start) {
        const float cap_lo = std::fmax(cap_3d[idx], 0.0f);
        const float used_lo = computeInCellUsedAreaCpu(l, x, y, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, g, plane);
        v_lo = (cap_lo < 0.05f) ? 2.0f : fastSigmoid(logistic_slope * (used_lo - cap_lo));
      }
      const size_t idx_hi = idx + plane;
      const float cap_hi = std::fmax(cap_3d[idx_hi], 0.0f);
      const float used_hi = computeInCellUsedAreaCpu(l + 1, x, y, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, g, plane);
      const float v_hi = (cap_hi < 0.05f) ? 2.0f : fastSigmoid(logistic_slope * (used_hi - cap_hi));
      cost_via_3d[idx] = unit_via_cost * (1.0f + v_lo + v_hi);
    } else {
      cost_via_3d[idx] = unit_via_cost;
    }

    if (l < g.l_start) {
      cost_wire_3d[idx] = 1.0e5f;
      continue;
    }

    const float cap = std::fmax(cap_3d[idx], 0.0f);
    if (cap < 0.05f) {
      cost_wire_3d[idx] = 1.0e5f;
      continue;
    }
    const float obs = std::fmax(fix_obs_3d[idx], 0.0f) + std::fmax(mov_obs_3d[idx], 0.0f);
    const float wires = std::fmax(raw_wire_dmd_3d[idx], 0.0f);
    const float via_eq = computeTwoCellsViaUsageCpu(l, x, y, via_cnt_3d, g, plane);
    const float expected_len_ratio = std::fmax((obs + wires) / std::fmax(cap, 1.0f), 0.25f);
    const float remain = cap - (obs + wires + 1.0f + via_eq);
    const float sig = fastSigmoid(-logistic_slope * remain);
    const float short_w = (g.layer_short_cost[l] > 0.0f) ? g.layer_short_cost[l] : ovfl_weight;
    cost_wire_3d[idx] = 1.0f + expected_len_ratio * short_w * sig;
  }
}

void buildPrefixes3dCpu(
    const float* cost_wire_3d,
    const float* cost_via_3d,
    const Grid3DMeta& g,
    float* pref_h,
    float* pref_v,
    float* pref_via) {
  const size_t plane = static_cast<size_t>(g.X) * g.Y;

  const int total_rows = g.L * g.Y;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int tid = 0; tid < total_rows; ++tid) {
    const int l = tid / g.Y;
    const int y = tid % g.Y;
    const size_t row_p = (static_cast<size_t>(l) * g.Y + y) * (g.X + 1);
    pref_h[row_p] = 0.0f;
    if (!g.layer_is_h[l] || l < g.l_start) {
      std::memset(&pref_h[row_p + 1], 0, static_cast<size_t>(g.X) * sizeof(float));
      continue;
    }
    float acc = 0.0f;
    const size_t layer_off = static_cast<size_t>(l) * plane;
    for (int x = 0; x < g.X; ++x) {
      acc += cost_wire_3d[layer_off + static_cast<size_t>(x) * g.Y + y];
      pref_h[row_p + x + 1] = acc;
    }
  }

  const int total_cols = g.L * g.X;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int tid = 0; tid < total_cols; ++tid) {
    const int l = tid / g.X;
    const int x = tid % g.X;
    const size_t col_p = (static_cast<size_t>(l) * g.X + x) * (g.Y + 1);
    pref_v[col_p] = 0.0f;
    if (g.layer_is_h[l] || l < g.l_start) {
      std::memset(&pref_v[col_p + 1], 0, static_cast<size_t>(g.Y) * sizeof(float));
      continue;
    }
    float acc = 0.0f;
    const size_t col_in = static_cast<size_t>(l) * plane + static_cast<size_t>(x) * g.Y;
    for (int y = 0; y < g.Y; ++y) {
      acc += cost_wire_3d[col_in + y];
      pref_v[col_p + y + 1] = acc;
    }
  }

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t xy_s = 0; xy_s < static_cast<int64_t>(plane); ++xy_s) {
    const size_t xy = static_cast<size_t>(xy_s);
    pref_via[xy] = 0.0f;
    float acc = 0.0f;
    for (int l = 0; l < g.L; ++l) {
      acc += cost_via_3d[static_cast<size_t>(l) * plane + xy];
      pref_via[static_cast<size_t>(l + 1) * plane + xy] = acc;
    }
  }
}

inline float querySegHCpu(const float* pref_h, int l, int y, int x_lo, int x_hi, int X, int Y) {
  if (x_hi <= x_lo) return 0.0f;
  const size_t row_p = (static_cast<size_t>(l) * Y + y) * (X + 1);
  return 0.5f * ((pref_h[row_p + x_hi + 1] - pref_h[row_p + x_lo]) +
                 (pref_h[row_p + x_hi] - pref_h[row_p + x_lo + 1]));
}

inline float querySegVCpu(const float* pref_v, int l, int x, int y_lo, int y_hi, int X, int Y) {
  if (y_hi <= y_lo) return 0.0f;
  const size_t col_p = (static_cast<size_t>(l) * X + x) * (Y + 1);
  return 0.5f * ((pref_v[col_p + y_hi + 1] - pref_v[col_p + y_lo]) +
                 (pref_v[col_p + y_hi] - pref_v[col_p + y_lo + 1]));
}

inline float queryEdgeSegHCpu(const float* pref_h, int l, int y, int x_lo, int x_hi, int X, int Y) {
  if (x_hi <= x_lo) return 0.0f;
  const size_t row_p = (static_cast<size_t>(l) * Y + y) * (X + 1);
  return pref_h[row_p + x_hi] - pref_h[row_p + x_lo];
}

inline float queryEdgeSegVCpu(const float* pref_v, int l, int x, int y_lo, int y_hi, int X, int Y) {
  if (y_hi <= y_lo) return 0.0f;
  const size_t col_p = (static_cast<size_t>(l) * X + x) * (Y + 1);
  return pref_v[col_p + y_hi] - pref_v[col_p + y_lo];
}

inline float queryViaStackCpu(const float* pref_via, int l1, int l2, int x, int y, size_t plane, int Y) {
  if (l1 == l2) return 0.0f;
  const int lo = std::min(l1, l2);
  const int hi = std::max(l1, l2);
  const size_t xy = static_cast<size_t>(x) * Y + y;
  return pref_via[static_cast<size_t>(hi) * plane + xy] -
         pref_via[static_cast<size_t>(lo) * plane + xy];
}

inline void scatterDiffSegHCpu(float* diff_h, int l, int y, int xa, int xb, int X, int Y, float w) {
  const int lo = std::min(xa, xb);
  const int hi = std::max(xa, xb);
  if (hi <= lo || w == 0.0f) return;
  const size_t row_d = (static_cast<size_t>(l) * Y + y) * (X + 1);
  const float hw = 0.5f * w;
  atomicAddFloat(&diff_h[row_d + lo], hw);
  atomicAddFloat(&diff_h[row_d + lo + 1], hw);
  atomicAddFloat(&diff_h[row_d + hi], -hw);
  atomicAddFloat(&diff_h[row_d + hi + 1], -hw);
}

inline void scatterDiffSegVCpu(float* diff_v, int l, int x, int ya, int yb, int X, int Y, float w) {
  const int lo = std::min(ya, yb);
  const int hi = std::max(ya, yb);
  if (hi <= lo || w == 0.0f) return;
  const size_t col_d = (static_cast<size_t>(l) * X + x) * (Y + 1);
  const float hw = 0.5f * w;
  atomicAddFloat(&diff_v[col_d + lo], hw);
  atomicAddFloat(&diff_v[col_d + lo + 1], hw);
  atomicAddFloat(&diff_v[col_d + hi], -hw);
  atomicAddFloat(&diff_v[col_d + hi + 1], -hw);
}

inline void scatterEdgeDiffSegHCpu(float* diff_h, int l, int y, int xa, int xb, int X, int Y, float w) {
  const int lo = std::min(xa, xb);
  const int hi = std::max(xa, xb);
  if (hi <= lo || w == 0.0f) return;
  const size_t row_d = (static_cast<size_t>(l) * Y + y) * (X + 1);
  atomicAddFloat(&diff_h[row_d + lo], w);
  atomicAddFloat(&diff_h[row_d + hi], -w);
}

inline void scatterEdgeDiffSegVCpu(float* diff_v, int l, int x, int ya, int yb, int X, int Y, float w) {
  const int lo = std::min(ya, yb);
  const int hi = std::max(ya, yb);
  if (hi <= lo || w == 0.0f) return;
  const size_t col_d = (static_cast<size_t>(l) * X + x) * (Y + 1);
  atomicAddFloat(&diff_v[col_d + lo], w);
  atomicAddFloat(&diff_v[col_d + hi], -w);
}

inline void addViaStackAtomicCpu(float* via_cnt_3d, int l1, int l2, int x, int y,
                                 size_t plane, int Y, float delta) {
  if (l1 == l2 || delta == 0.0f) return;
  const int lo = std::min(l1, l2);
  const int hi = std::max(l1, l2);
  const size_t xy = static_cast<size_t>(x) * Y + y;
  atomicAddFloat(&via_cnt_3d[static_cast<size_t>(lo) * plane + xy], delta);
  atomicAddFloat(&via_cnt_3d[static_cast<size_t>(hi) * plane + xy], delta);
  for (int l = lo + 1; l < hi; ++l) {
    atomicAddFloat(&via_cnt_3d[static_cast<size_t>(l) * plane + xy], 2.0f * delta);
  }
}

void scanDiffBlendCpu(const float* diff_h, const float* diff_v, const Grid3DMeta& g,
                      float alpha, float* raw_wire_dmd_3d) {
  const size_t plane = static_cast<size_t>(g.X) * g.Y;

  const int total_rows = g.L * g.Y;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int tid = 0; tid < total_rows; ++tid) {
    const int l = tid / g.Y;
    const int y = tid % g.Y;
    if (!g.layer_is_h[l] || l < g.l_start) continue;
    const size_t row_d = (static_cast<size_t>(l) * g.Y + y) * (g.X + 1);
    const size_t layer_off = static_cast<size_t>(l) * plane;
    float acc = 0.0f;
    for (int x = 0; x < g.X; ++x) {
      acc += diff_h[row_d + x];
      const size_t idx = layer_off + static_cast<size_t>(x) * g.Y + y;
      const float cur = std::fmax(acc, 0.0f);
      raw_wire_dmd_3d[idx] = (1.0f - alpha) * raw_wire_dmd_3d[idx] + alpha * cur;
    }
  }

  const int total_cols = g.L * g.X;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int tid = 0; tid < total_cols; ++tid) {
    const int l = tid / g.X;
    const int x = tid % g.X;
    if (g.layer_is_h[l] || l < g.l_start) continue;
    const size_t col_d = (static_cast<size_t>(l) * g.X + x) * (g.Y + 1);
    const size_t col_out = static_cast<size_t>(l) * plane + static_cast<size_t>(x) * g.Y;
    float acc = 0.0f;
    for (int y = 0; y < g.Y; ++y) {
      acc += diff_v[col_d + y];
      const float cur = std::fmax(acc, 0.0f);
      raw_wire_dmd_3d[col_out + y] = (1.0f - alpha) * raw_wire_dmd_3d[col_out + y] + alpha * cur;
    }
  }
}

void scanDiffAccumulateCpu(const float* diff_h, const float* diff_v, const Grid3DMeta& g,
                           float* raw_wire_dmd_3d) {
  const size_t plane = static_cast<size_t>(g.X) * g.Y;

  const int total_rows = g.L * g.Y;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int tid = 0; tid < total_rows; ++tid) {
    const int l = tid / g.Y;
    const int y = tid % g.Y;
    if (!g.layer_is_h[l] || l < g.l_start) continue;
    const size_t row_d = (static_cast<size_t>(l) * g.Y + y) * (g.X + 1);
    const size_t layer_off = static_cast<size_t>(l) * plane;
    float acc = 0.0f;
    for (int x = 0; x < g.X; ++x) {
      acc += diff_h[row_d + x];
      if (acc != 0.0f) {
        raw_wire_dmd_3d[layer_off + static_cast<size_t>(x) * g.Y + y] += acc;
      }
    }
  }

  const int total_cols = g.L * g.X;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int tid = 0; tid < total_cols; ++tid) {
    const int l = tid / g.X;
    const int x = tid % g.X;
    if (g.layer_is_h[l] || l < g.l_start) continue;
    const size_t col_d = (static_cast<size_t>(l) * g.X + x) * (g.Y + 1);
    const size_t col_out = static_cast<size_t>(l) * plane + static_cast<size_t>(x) * g.Y;
    float acc = 0.0f;
    for (int y = 0; y < g.Y; ++y) {
      acc += diff_v[col_d + y];
      if (acc != 0.0f) {
        raw_wire_dmd_3d[col_out + y] += acc;
      }
    }
  }
}

void dgrSoftLStepCpu(
    const float* newx, const float* newy,
    const int32_t* flat_from, const int32_t* flat_to,
    const int32_t* vtx_tree_deg, int num_pins, int num_edges,
    const Grid3DMeta& g,
    const float* cost_wire_3d, const float* pref_h, const float* pref_v, const float* pref_via,
    float dgr_rel_tau, bool scatter_demand, float alpha,
    const float* base_via_cnt_3d,
    float* diff_h, float* diff_v, float* next_via_cnt_3d,
    float* raw_wire_dmd_3d, float* via_cnt_3d,
    float* out_soft_weights, int32_t* out_l_dirs) {
  const size_t plane = static_cast<size_t>(g.X) * g.Y;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int e = 0; e < num_edges; ++e) {
    const int u = flat_from[e];
    const int v = flat_to[e];
    const float x1 = newx[u];
    const float y1 = newy[u];
    const float x2 = newx[v];
    const float y2 = newy[v];

    const bool geom_straight = (std::fabs(x1 - x2) < 1.0e-4f) || (std::fabs(y1 - y2) < 1.0e-4f);
    const int gx1 = coordToBin(x1, g.xl, g.inv_gw, g.X);
    const int gy1 = coordToBin(y1, g.yl, g.inv_gh, g.Y);
    const int gx2 = coordToBin(x2, g.xl, g.inv_gw, g.X);
    const int gy2 = coordToBin(y2, g.yl, g.inv_gh, g.Y);

    const float u_pin_scale = (u < num_pins) ? (1.0f / std::fmax(static_cast<float>(vtx_tree_deg[u]), 1.0f)) : 0.0f;
    const float v_pin_scale = (v < num_pins) ? (1.0f / std::fmax(static_cast<float>(vtx_tree_deg[v]), 1.0f)) : 0.0f;

    if (gx1 == gx2 && gy1 == gy2) {
      if (geom_straight || g.n_h == 0 || g.n_v == 0) {
        out_soft_weights[2 * e + 0] = 1.0f;
        out_soft_weights[2 * e + 1] = 0.0f;
        out_l_dirs[e] = kDirStraight;
        continue;
      }
      float min_ch = 1.0e30f;
      float min_cv = 1.0e30f;
      const size_t xy = static_cast<size_t>(gx1) * g.Y + gy1;
      for (int a = 0; a < g.n_h; ++a) {
        min_ch = std::fmin(min_ch, cost_wire_3d[static_cast<size_t>(g.h_layers[a]) * plane + xy]);
      }
      for (int b = 0; b < g.n_v; ++b) {
        min_cv = std::fmin(min_cv, cost_wire_3d[static_cast<size_t>(g.v_layers[b]) * plane + xy]);
      }
      const float fx = std::fabs(x2 - x1) * g.inv_gw;
      const float fy = std::fabs(y2 - y1) * g.inv_gh;
      const float ch = fx * min_ch + fy * min_cv;
      const float cv = fy * min_cv + fx * min_ch;
      const float tau = std::fmax(dgr_rel_tau * (ch + cv), 0.25f);
      const float ph = fastSigmoid((cv - ch) / tau);
      out_soft_weights[2 * e + 0] = ph;
      out_soft_weights[2 * e + 1] = 1.0f - ph;
      out_l_dirs[e] = (ph >= 0.5f) ? kDirHFirst : kDirVFirst;
      continue;
    }

    const int x_lo = std::min(gx1, gx2);
    const int x_hi = std::max(gx1, gx2);
    const int y_lo = std::min(gy1, gy2);
    const int y_hi = std::max(gy1, gy2);

    if (gy1 == gy2) {
      if (g.n_h > 0) {
        float c_arr[kMaxDirLayers];
        float c_min = 1.0e30f;
        for (int a = 0; a < g.n_h; ++a) {
          const int lh = g.h_layers[a];
          float c = querySegHCpu(pref_h, lh, gy1, x_lo, x_hi, g.X, g.Y);
          if (u_pin_scale > 0.0f) c += u_pin_scale * queryViaStackCpu(pref_via, 0, lh, gx1, gy1, plane, g.Y);
          if (v_pin_scale > 0.0f) c += v_pin_scale * queryViaStackCpu(pref_via, 0, lh, gx2, gy2, plane, g.Y);
          c_arr[a] = c;
          c_min = std::fmin(c_min, c);
        }
        const float tau = std::fmax(dgr_rel_tau, 0.15f);
        float z_sum = 0.0f;
        for (int a = 0; a < g.n_h; ++a) {
          c_arr[a] = std::exp(-std::fmin((c_arr[a] - c_min) / tau, 20.0f));
          z_sum += c_arr[a];
        }
        const float inv_z = 1.0f / std::fmax(z_sum, 1.0e-12f);
        if (scatter_demand) {
          for (int a = 0; a < g.n_h; ++a) {
            const float prob = c_arr[a] * inv_z;
            if (prob < 1.0e-4f) continue;
            const int lh = g.h_layers[a];
            scatterDiffSegHCpu(diff_h, lh, gy1, x_lo, x_hi, g.X, g.Y, prob);
            if (u_pin_scale > 0.0f) addViaStackAtomicCpu(next_via_cnt_3d, 0, lh, gx1, gy1, plane, g.Y, prob * u_pin_scale);
            if (v_pin_scale > 0.0f) addViaStackAtomicCpu(next_via_cnt_3d, 0, lh, gx2, gy2, plane, g.Y, prob * v_pin_scale);
          }
        }
      }
      if (geom_straight || g.n_v == 0) {
        out_soft_weights[2 * e + 0] = 1.0f;
        out_soft_weights[2 * e + 1] = 0.0f;
        out_l_dirs[e] = geom_straight ? kDirStraight : kDirHFirst;
      } else {
        float min_v1 = 1.0e30f, min_v2 = 1.0e30f;
        for (int b = 0; b < g.n_v; ++b) {
          const size_t loff = static_cast<size_t>(g.v_layers[b]) * plane;
          min_v1 = std::fmin(min_v1, cost_wire_3d[loff + static_cast<size_t>(gx1) * g.Y + gy1]);
          min_v2 = std::fmin(min_v2, cost_wire_3d[loff + static_cast<size_t>(gx2) * g.Y + gy1]);
        }
        const float fy = std::fabs(y2 - y1) * g.inv_gh;
        const float ph = fastSigmoid(fy * (min_v1 - min_v2) / std::fmax(dgr_rel_tau, 0.15f));
        out_soft_weights[2 * e + 0] = ph;
        out_soft_weights[2 * e + 1] = 1.0f - ph;
        out_l_dirs[e] = (ph >= 0.5f) ? kDirHFirst : kDirVFirst;
      }
      continue;
    }

    if (gx1 == gx2) {
      if (g.n_v > 0) {
        float c_arr[kMaxDirLayers];
        float c_min = 1.0e30f;
        for (int b = 0; b < g.n_v; ++b) {
          const int lv = g.v_layers[b];
          float c = querySegVCpu(pref_v, lv, gx1, y_lo, y_hi, g.X, g.Y);
          if (u_pin_scale > 0.0f) c += u_pin_scale * queryViaStackCpu(pref_via, 0, lv, gx1, gy1, plane, g.Y);
          if (v_pin_scale > 0.0f) c += v_pin_scale * queryViaStackCpu(pref_via, 0, lv, gx2, gy2, plane, g.Y);
          c_arr[b] = c;
          c_min = std::fmin(c_min, c);
        }
        const float tau = std::fmax(dgr_rel_tau, 0.15f);
        float z_sum = 0.0f;
        for (int b = 0; b < g.n_v; ++b) {
          c_arr[b] = std::exp(-std::fmin((c_arr[b] - c_min) / tau, 20.0f));
          z_sum += c_arr[b];
        }
        const float inv_z = 1.0f / std::fmax(z_sum, 1.0e-12f);
        if (scatter_demand) {
          for (int b = 0; b < g.n_v; ++b) {
            const float prob = c_arr[b] * inv_z;
            if (prob < 1.0e-4f) continue;
            const int lv = g.v_layers[b];
            scatterDiffSegVCpu(diff_v, lv, gx1, y_lo, y_hi, g.X, g.Y, prob);
            if (u_pin_scale > 0.0f) addViaStackAtomicCpu(next_via_cnt_3d, 0, lv, gx1, gy1, plane, g.Y, prob * u_pin_scale);
            if (v_pin_scale > 0.0f) addViaStackAtomicCpu(next_via_cnt_3d, 0, lv, gx2, gy2, plane, g.Y, prob * v_pin_scale);
          }
        }
      }
      if (geom_straight || g.n_h == 0) {
        out_soft_weights[2 * e + 0] = 1.0f;
        out_soft_weights[2 * e + 1] = 0.0f;
        out_l_dirs[e] = kDirStraight;
      } else {
        float min_h1 = 1.0e30f, min_h2 = 1.0e30f;
        for (int a = 0; a < g.n_h; ++a) {
          const size_t loff = static_cast<size_t>(g.h_layers[a]) * plane;
          min_h1 = std::fmin(min_h1, cost_wire_3d[loff + static_cast<size_t>(gx1) * g.Y + gy1]);
          min_h2 = std::fmin(min_h2, cost_wire_3d[loff + static_cast<size_t>(gx1) * g.Y + gy2]);
        }
        const float fx = std::fabs(x2 - x1) * g.inv_gw;
        const float ph = fastSigmoid(fx * (min_h2 - min_h1) / std::fmax(dgr_rel_tau, 0.15f));
        out_soft_weights[2 * e + 0] = ph;
        out_soft_weights[2 * e + 1] = 1.0f - ph;
        out_l_dirs[e] = (ph >= 0.5f) ? kDirHFirst : kDirVFirst;
      }
      continue;
    }

    float h_leg_y1[kMaxDirLayers];
    float h_leg_y2[kMaxDirLayers];
    float v_leg_x2[kMaxDirLayers];
    float v_leg_x1[kMaxDirLayers];

    for (int a = 0; a < g.n_h; ++a) {
      const int lh = g.h_layers[a];
      h_leg_y1[a] = querySegHCpu(pref_h, lh, gy1, x_lo, x_hi, g.X, g.Y);
      h_leg_y2[a] = querySegHCpu(pref_h, lh, gy2, x_lo, x_hi, g.X, g.Y);
      if (u_pin_scale > 0.0f) h_leg_y1[a] += u_pin_scale * queryViaStackCpu(pref_via, 0, lh, gx1, gy1, plane, g.Y);
      if (v_pin_scale > 0.0f) h_leg_y2[a] += v_pin_scale * queryViaStackCpu(pref_via, 0, lh, gx2, gy2, plane, g.Y);
    }
    for (int b = 0; b < g.n_v; ++b) {
      const int lv = g.v_layers[b];
      v_leg_x2[b] = querySegVCpu(pref_v, lv, gx2, y_lo, y_hi, g.X, g.Y);
      v_leg_x1[b] = querySegVCpu(pref_v, lv, gx1, y_lo, y_hi, g.X, g.Y);
      if (v_pin_scale > 0.0f) v_leg_x2[b] += v_pin_scale * queryViaStackCpu(pref_via, 0, lv, gx2, gy2, plane, g.Y);
      if (u_pin_scale > 0.0f) v_leg_x1[b] += u_pin_scale * queryViaStackCpu(pref_via, 0, lv, gx1, gy1, plane, g.Y);
    }

    float c_min = 1.0e30f;
    for (int a = 0; a < g.n_h; ++a) {
      const int lh = g.h_layers[a];
      for (int b = 0; b < g.n_v; ++b) {
        const int lv = g.v_layers[b];
        const float ch = h_leg_y1[a] + v_leg_x2[b] + queryViaStackCpu(pref_via, lh, lv, gx2, gy1, plane, g.Y);
        const float cv = v_leg_x1[b] + h_leg_y2[a] + queryViaStackCpu(pref_via, lv, lh, gx1, gy2, plane, g.Y);
        c_min = std::fmin(c_min, std::fmin(ch, cv));
      }
    }

    const float tau = std::fmax(dgr_rel_tau, 0.15f);
    const float inv_tau = 1.0f / tau;

    float q_h_y1[kMaxDirLayers] = {0.0f};
    float q_h_y2[kMaxDirLayers] = {0.0f};
    float q_v_x2[kMaxDirLayers] = {0.0f};
    float q_v_x1[kMaxDirLayers] = {0.0f};
    float via_c1[kMaxLayers] = {0.0f};
    float via_c2[kMaxLayers] = {0.0f};
    float z_h = 0.0f;
    float z_v = 0.0f;

    for (int a = 0; a < g.n_h; ++a) {
      const int lh = g.h_layers[a];
      for (int b = 0; b < g.n_v; ++b) {
        const int lv = g.v_layers[b];
        const float ch = h_leg_y1[a] + v_leg_x2[b] + queryViaStackCpu(pref_via, lh, lv, gx2, gy1, plane, g.Y);
        const float cv = v_leg_x1[b] + h_leg_y2[a] + queryViaStackCpu(pref_via, lv, lh, gx1, gy2, plane, g.Y);
        const float wh = std::exp(-std::fmin((ch - c_min) * inv_tau, 20.0f));
        const float wv = std::exp(-std::fmin((cv - c_min) * inv_tau, 20.0f));
        z_h += wh;
        z_v += wv;
        q_h_y1[a] += wh;
        q_v_x2[b] += wh;
        q_v_x1[b] += wv;
        q_h_y2[a] += wv;
        if (scatter_demand && lh != lv) {
          const int lo = std::min(lh, lv);
          const int hi = std::max(lh, lv);
          via_c1[lo] += wh;
          via_c1[hi] += wh;
          via_c2[lo] += wv;
          via_c2[hi] += wv;
          for (int l = lo + 1; l < hi; ++l) {
            via_c1[l] += 2.0f * wh;
            via_c2[l] += 2.0f * wv;
          }
        }
      }
    }

    const float z_tot = std::fmax(z_h + z_v, 1.0e-12f);
    const float inv_z = 1.0f / z_tot;
    const float p_h = z_h * inv_z;
    const float p_v = 1.0f - p_h;

    out_soft_weights[2 * e + 0] = p_h;
    out_soft_weights[2 * e + 1] = p_v;
    out_l_dirs[e] = (p_h >= 0.5f) ? kDirHFirst : kDirVFirst;

    if (scatter_demand) {
      for (int a = 0; a < g.n_h; ++a) {
        const int lh = g.h_layers[a];
        const float py1 = q_h_y1[a] * inv_z;
        const float py2 = q_h_y2[a] * inv_z;
        if (py1 > 1.0e-4f) {
          scatterDiffSegHCpu(diff_h, lh, gy1, x_lo, x_hi, g.X, g.Y, py1);
          if (u_pin_scale > 0.0f) addViaStackAtomicCpu(next_via_cnt_3d, 0, lh, gx1, gy1, plane, g.Y, py1 * u_pin_scale);
        }
        if (py2 > 1.0e-4f) {
          scatterDiffSegHCpu(diff_h, lh, gy2, x_lo, x_hi, g.X, g.Y, py2);
          if (v_pin_scale > 0.0f) addViaStackAtomicCpu(next_via_cnt_3d, 0, lh, gx2, gy2, plane, g.Y, py2 * v_pin_scale);
        }
      }
      for (int b = 0; b < g.n_v; ++b) {
        const int lv = g.v_layers[b];
        const float px2 = q_v_x2[b] * inv_z;
        const float px1 = q_v_x1[b] * inv_z;
        if (px2 > 1.0e-4f) {
          scatterDiffSegVCpu(diff_v, lv, gx2, y_lo, y_hi, g.X, g.Y, px2);
          if (v_pin_scale > 0.0f) addViaStackAtomicCpu(next_via_cnt_3d, 0, lv, gx2, gy2, plane, g.Y, px2 * v_pin_scale);
        }
        if (px1 > 1.0e-4f) {
          scatterDiffSegVCpu(diff_v, lv, gx1, y_lo, y_hi, g.X, g.Y, px1);
          if (u_pin_scale > 0.0f) addViaStackAtomicCpu(next_via_cnt_3d, 0, lv, gx1, gy1, plane, g.Y, px1 * u_pin_scale);
        }
      }
      for (int l = 0; l < g.L; ++l) {
        const float vc1 = via_c1[l] * inv_z;
        const float vc2 = via_c2[l] * inv_z;
        if (vc1 > 1.0e-4f) {
          atomicAddFloat(&next_via_cnt_3d[static_cast<size_t>(l) * plane + static_cast<size_t>(gx2) * g.Y + gy1], vc1);
        }
        if (vc2 > 1.0e-4f) {
          atomicAddFloat(&next_via_cnt_3d[static_cast<size_t>(l) * plane + static_cast<size_t>(gx1) * g.Y + gy2], vc2);
        }
      }
    }
  }

  if (scatter_demand) {
    scanDiffBlendCpu(diff_h, diff_v, g, alpha, raw_wire_dmd_3d);
    const size_t tot = static_cast<size_t>(g.L) * plane;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t idx_s = 0; idx_s < static_cast<int64_t>(tot); ++idx_s) {
      const size_t idx = static_cast<size_t>(idx_s);
      const float target = base_via_cnt_3d[idx] + next_via_cnt_3d[idx];
      via_cnt_3d[idx] = (1.0f - alpha) * via_cnt_3d[idx] + alpha * target;
    }
  }
}

inline void addSegHAtomicCpu(float* raw_wire_dmd_3d, int l, int y, int xa, int xb,
                             size_t plane, int Y, float delta) {
  const int lo = std::min(xa, xb);
  const int hi = std::max(xa, xb);
  if (hi <= lo || delta == 0.0f) return;
  const size_t layer_off = static_cast<size_t>(l) * plane;
  atomicAddFloat(&raw_wire_dmd_3d[layer_off + static_cast<size_t>(lo) * Y + y], 0.5f * delta);
  for (int x = lo + 1; x < hi; ++x) {
    atomicAddFloat(&raw_wire_dmd_3d[layer_off + static_cast<size_t>(x) * Y + y], delta);
  }
  atomicAddFloat(&raw_wire_dmd_3d[layer_off + static_cast<size_t>(hi) * Y + y], 0.5f * delta);
}

inline void addSegVAtomicCpu(float* raw_wire_dmd_3d, int l, int x, int ya, int yb,
                             size_t plane, int Y, float delta) {
  const int lo = std::min(ya, yb);
  const int hi = std::max(ya, yb);
  if (hi <= lo || delta == 0.0f) return;
  const size_t col_off = static_cast<size_t>(l) * plane + static_cast<size_t>(x) * Y;
  atomicAddFloat(&raw_wire_dmd_3d[col_off + lo], 0.5f * delta);
  for (int y = lo + 1; y < hi; ++y) {
    atomicAddFloat(&raw_wire_dmd_3d[col_off + y], delta);
  }
  atomicAddFloat(&raw_wire_dmd_3d[col_off + hi], 0.5f * delta);
}

inline void applyCompactRouteDeltaCpu(
    const CompactRoute& rt,
    const MazeSeg* maze_segs,
    int gx1, int gy1, int gx2, int gy2,
    float u_pin_scale, float v_pin_scale,
    const Grid3DMeta& g,
    float delta,
    float* raw_wire_dmd_3d,
    float* via_cnt_3d) {
  const size_t plane = static_cast<size_t>(g.X) * g.Y;
  if (rt.route_type == 0) return;

  if (rt.route_type == 1) {
    addSegHAtomicCpu(raw_wire_dmd_3d, rt.l1, gy1, gx1, gx2, plane, g.Y, delta);
    if (u_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, rt.l1, gx1, gy1, plane, g.Y, delta * u_pin_scale);
    if (v_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, rt.l1, gx2, gy2, plane, g.Y, delta * v_pin_scale);
  } else if (rt.route_type == 2) {
    addSegVAtomicCpu(raw_wire_dmd_3d, rt.l1, gx1, gy1, gy2, plane, g.Y, delta);
    if (u_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, rt.l1, gx1, gy1, plane, g.Y, delta * u_pin_scale);
    if (v_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, rt.l1, gx2, gy2, plane, g.Y, delta * v_pin_scale);
  } else if (rt.route_type == 3) {
    addSegHAtomicCpu(raw_wire_dmd_3d, rt.l1, gy1, gx1, gx2, plane, g.Y, delta);
    addSegVAtomicCpu(raw_wire_dmd_3d, rt.l2, gx2, gy1, gy2, plane, g.Y, delta);
    addViaStackAtomicCpu(via_cnt_3d, rt.l1, rt.l2, gx2, gy1, plane, g.Y, delta);
    if (u_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, rt.l1, gx1, gy1, plane, g.Y, delta * u_pin_scale);
    if (v_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, rt.l2, gx2, gy2, plane, g.Y, delta * v_pin_scale);
  } else if (rt.route_type == 4) {
    addSegVAtomicCpu(raw_wire_dmd_3d, rt.l1, gx1, gy1, gy2, plane, g.Y, delta);
    addSegHAtomicCpu(raw_wire_dmd_3d, rt.l2, gy2, gx1, gx2, plane, g.Y, delta);
    addViaStackAtomicCpu(via_cnt_3d, rt.l1, rt.l2, gx1, gy2, plane, g.Y, delta);
    if (u_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, rt.l1, gx1, gy1, plane, g.Y, delta * u_pin_scale);
    if (v_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, rt.l2, gx2, gy2, plane, g.Y, delta * v_pin_scale);
  } else if (rt.route_type == 5) {
    const int xm = rt.mid;
    addSegHAtomicCpu(raw_wire_dmd_3d, rt.l1, gy1, gx1, xm, plane, g.Y, delta);
    addSegVAtomicCpu(raw_wire_dmd_3d, rt.l2, xm, gy1, gy2, plane, g.Y, delta);
    addSegHAtomicCpu(raw_wire_dmd_3d, rt.l3, gy2, xm, gx2, plane, g.Y, delta);
    addViaStackAtomicCpu(via_cnt_3d, rt.l1, rt.l2, xm, gy1, plane, g.Y, delta);
    addViaStackAtomicCpu(via_cnt_3d, rt.l2, rt.l3, xm, gy2, plane, g.Y, delta);
    if (u_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, rt.l1, gx1, gy1, plane, g.Y, delta * u_pin_scale);
    if (v_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, rt.l3, gx2, gy2, plane, g.Y, delta * v_pin_scale);
  } else if (rt.route_type == 6) {
    const int ym = rt.mid;
    addSegVAtomicCpu(raw_wire_dmd_3d, rt.l1, gx1, gy1, ym, plane, g.Y, delta);
    addSegHAtomicCpu(raw_wire_dmd_3d, rt.l2, ym, gx1, gx2, plane, g.Y, delta);
    addSegVAtomicCpu(raw_wire_dmd_3d, rt.l3, gx2, ym, gy2, plane, g.Y, delta);
    addViaStackAtomicCpu(via_cnt_3d, rt.l1, rt.l2, gx1, ym, plane, g.Y, delta);
    addViaStackAtomicCpu(via_cnt_3d, rt.l2, rt.l3, gx2, ym, plane, g.Y, delta);
    if (u_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, rt.l1, gx1, gy1, plane, g.Y, delta * u_pin_scale);
    if (v_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, rt.l3, gx2, gy2, plane, g.Y, delta * v_pin_scale);
  } else if (rt.route_type == 7 && rt.maze_slot >= 0) {
    const MazeSeg* segs = maze_segs + static_cast<size_t>(rt.maze_slot) * kMaxMazeSegsPerEdge;
    for (int s = 0; s < static_cast<int>(rt.seg_cnt); ++s) {
      const MazeSeg ms = segs[s];
      if (ms.layer_from == ms.layer_to) {
        if (g.layer_is_h[ms.layer_from]) {
          addSegHAtomicCpu(raw_wire_dmd_3d, ms.layer_from, ms.y1, ms.x1, ms.end_coord, plane, g.Y, delta);
        } else {
          addSegVAtomicCpu(raw_wire_dmd_3d, ms.layer_from, ms.x1, ms.y1, ms.end_coord, plane, g.Y, delta);
        }
      } else {
        addViaStackAtomicCpu(via_cnt_3d, ms.layer_from, ms.layer_to, ms.x1, ms.y1, plane, g.Y, delta);
      }
    }
    if (u_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, rt.l1, gx1, gy1, plane, g.Y, delta * u_pin_scale);
    if (v_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, rt.l2, gx2, gy2, plane, g.Y, delta * v_pin_scale);
  }
}

void route3dLzBatchCpu(
    const float* newx, const float* newy,
    const int32_t* flat_from, const int32_t* flat_to,
    const int32_t* vtx_tree_deg, int num_pins, int num_edges,
    int batch_id, int num_batches, bool enable_z,
    const Grid3DMeta& g,
    const float* pref_h, const float* pref_v, const float* pref_via,
    CompactRoute* routes, int32_t* out_l_dirs,
    float* diff_h, float* diff_v,
    float* raw_wire_dmd_3d, float* via_cnt_3d) {
  const size_t plane = static_cast<size_t>(g.X) * g.Y;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int e = 0; e < num_edges; ++e) {
    const int u = flat_from[e];
    const int v = flat_to[e];
    const float x1 = newx[u];
    const float y1 = newy[u];
    const float x2 = newx[v];
    const float y2 = newy[v];
    const bool geom_straight = (std::fabs(x2 - x1) < 1.0e-4f) || (std::fabs(y2 - y1) < 1.0e-4f);
    const int gx1 = coordToBin(x1, g.xl, g.inv_gw, g.X);
    const int gy1 = coordToBin(y1, g.yl, g.inv_gh, g.Y);
    const int gx2 = coordToBin(x2, g.xl, g.inv_gw, g.X);
    const int gy2 = coordToBin(y2, g.yl, g.inv_gh, g.Y);

    const int hval = (((gx1 + gx2) * 7 + (gy1 + gy2) * 13 + e) & 0x7fffffff) % num_batches;
    if (hval != batch_id) continue;

    const float u_pin_scale = (u < num_pins) ? (1.0f / std::fmax(static_cast<float>(vtx_tree_deg[u]), 1.0f)) : 0.0f;
    const float v_pin_scale = (v < num_pins) ? (1.0f / std::fmax(static_cast<float>(vtx_tree_deg[v]), 1.0f)) : 0.0f;

    CompactRoute best{};
    best.route_type = 0;
    best.maze_slot = -1;

    if (gx1 == gx2 && gy1 == gy2) {
      routes[e] = best;
      if (out_l_dirs != nullptr) out_l_dirs[e] = geom_straight ? kDirStraight : kDirHFirst;
      continue;
    }

    const int x_lo = std::min(gx1, gx2);
    const int x_hi = std::max(gx1, gx2);
    const int y_lo = std::min(gy1, gy2);
    const int y_hi = std::max(gy1, gy2);

    if (gy1 == gy2) {
      float best_c = 1.0e30f;
      int best_l = (g.n_h > 0) ? g.h_layers[0] : g.l_start;
      for (int a = 0; a < g.n_h; ++a) {
        const int lh = g.h_layers[a];
        float c = enable_z ? querySegHCpu(pref_h, lh, gy1, x_lo, x_hi, g.X, g.Y)
                           : queryEdgeSegHCpu(pref_h, lh, gy1, x_lo, x_hi, g.X, g.Y);
        if (u_pin_scale > 0.0f) c += u_pin_scale * queryViaStackCpu(pref_via, 0, lh, gx1, gy1, plane, g.Y);
        if (v_pin_scale > 0.0f) c += v_pin_scale * queryViaStackCpu(pref_via, 0, lh, gx2, gy2, plane, g.Y);
        if (c < best_c) { best_c = c; best_l = lh; }
      }
      best.route_type = 1;
      best.l1 = static_cast<uint8_t>(best_l);
      routes[e] = best;
      if (out_l_dirs != nullptr) out_l_dirs[e] = geom_straight ? kDirStraight : kDirHFirst;
      if (enable_z)
        scatterDiffSegHCpu(diff_h, best_l, gy1, x_lo, x_hi, g.X, g.Y, 1.0f);
      else
        scatterEdgeDiffSegHCpu(diff_h, best_l, gy1, x_lo, x_hi, g.X, g.Y, 1.0f);
      if (u_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, best_l, gx1, gy1, plane, g.Y, u_pin_scale);
      if (v_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, best_l, gx2, gy2, plane, g.Y, v_pin_scale);
      continue;
    }

    if (gx1 == gx2) {
      float best_c = 1.0e30f;
      int best_l = (g.n_v > 0) ? g.v_layers[0] : g.l_start;
      for (int b = 0; b < g.n_v; ++b) {
        const int lv = g.v_layers[b];
        float c = enable_z ? querySegVCpu(pref_v, lv, gx1, y_lo, y_hi, g.X, g.Y)
                           : queryEdgeSegVCpu(pref_v, lv, gx1, y_lo, y_hi, g.X, g.Y);
        if (u_pin_scale > 0.0f) c += u_pin_scale * queryViaStackCpu(pref_via, 0, lv, gx1, gy1, plane, g.Y);
        if (v_pin_scale > 0.0f) c += v_pin_scale * queryViaStackCpu(pref_via, 0, lv, gx2, gy2, plane, g.Y);
        if (c < best_c) { best_c = c; best_l = lv; }
      }
      best.route_type = 2;
      best.l1 = static_cast<uint8_t>(best_l);
      routes[e] = best;
      if (out_l_dirs != nullptr) out_l_dirs[e] = geom_straight ? kDirStraight : kDirVFirst;
      if (enable_z)
        scatterDiffSegVCpu(diff_v, best_l, gx1, y_lo, y_hi, g.X, g.Y, 1.0f);
      else
        scatterEdgeDiffSegVCpu(diff_v, best_l, gx1, y_lo, y_hi, g.X, g.Y, 1.0f);
      if (u_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, best_l, gx1, gy1, plane, g.Y, u_pin_scale);
      if (v_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, best_l, gx2, gy2, plane, g.Y, v_pin_scale);
      continue;
    }

    float best_cost = 1.0e30f;
    best.route_type = 3;
    best.l1 = static_cast<uint8_t>((g.n_h > 0) ? g.h_layers[0] : g.l_start);
    best.l2 = static_cast<uint8_t>((g.n_v > 0) ? g.v_layers[0] : g.l_start);

    for (int a = 0; a < g.n_h; ++a) {
      const int lh = g.h_layers[a];
      const float hy1 = (enable_z ? querySegHCpu(pref_h, lh, gy1, x_lo, x_hi, g.X, g.Y)
                                  : queryEdgeSegHCpu(pref_h, lh, gy1, x_lo, x_hi, g.X, g.Y)) +
                        (u_pin_scale > 0.0f ? u_pin_scale * queryViaStackCpu(pref_via, 0, lh, gx1, gy1, plane, g.Y) : 0.0f);
      const float hy2 = (enable_z ? querySegHCpu(pref_h, lh, gy2, x_lo, x_hi, g.X, g.Y)
                                  : queryEdgeSegHCpu(pref_h, lh, gy2, x_lo, x_hi, g.X, g.Y)) +
                        (v_pin_scale > 0.0f ? v_pin_scale * queryViaStackCpu(pref_via, 0, lh, gx2, gy2, plane, g.Y) : 0.0f);
      for (int b = 0; b < g.n_v; ++b) {
        const int lv = g.v_layers[b];
        const float vx2 = (enable_z ? querySegVCpu(pref_v, lv, gx2, y_lo, y_hi, g.X, g.Y)
                                    : queryEdgeSegVCpu(pref_v, lv, gx2, y_lo, y_hi, g.X, g.Y)) +
                          (v_pin_scale > 0.0f ? v_pin_scale * queryViaStackCpu(pref_via, 0, lv, gx2, gy2, plane, g.Y) : 0.0f);
        const float vx1 = (enable_z ? querySegVCpu(pref_v, lv, gx1, y_lo, y_hi, g.X, g.Y)
                                    : queryEdgeSegVCpu(pref_v, lv, gx1, y_lo, y_hi, g.X, g.Y)) +
                          (u_pin_scale > 0.0f ? u_pin_scale * queryViaStackCpu(pref_via, 0, lv, gx1, gy1, plane, g.Y) : 0.0f);

        const float ch = hy1 + vx2 + queryViaStackCpu(pref_via, lh, lv, gx2, gy1, plane, g.Y);
        if (ch < best_cost) {
          best_cost = ch;
          best.route_type = 3;
          best.l1 = static_cast<uint8_t>(lh);
          best.l2 = static_cast<uint8_t>(lv);
        }
        const float cv = vx1 + hy2 + queryViaStackCpu(pref_via, lv, lh, gx1, gy2, plane, g.Y);
        if (cv < best_cost) {
          best_cost = cv;
          best.route_type = 4;
          best.l1 = static_cast<uint8_t>(lv);
          best.l2 = static_cast<uint8_t>(lh);
        }
      }
    }

    const int dx = x_hi - x_lo;
    const int dy = y_hi - y_lo;
    if (enable_z && dx >= 2 && g.n_h > 0 && g.n_v > 0) {
      const int n_z = std::min(dx - 1, 6);
      for (int k = 1; k <= n_z; ++k) {
        const int xm = x_lo + (dx * k) / (n_z + 1);
        float c1 = 1.0e30f, c2 = 1.0e30f, c3 = 1.0e30f;
        int bl1 = g.h_layers[0], bl2 = g.v_layers[0], bl3 = g.h_layers[0];
        for (int a = 0; a < g.n_h; ++a) {
          const int lh = g.h_layers[a];
          float v1 = querySegHCpu(pref_h, lh, gy1, std::min(gx1, xm), std::max(gx1, xm), g.X, g.Y);
          if (u_pin_scale > 0.0f) v1 += u_pin_scale * queryViaStackCpu(pref_via, 0, lh, gx1, gy1, plane, g.Y);
          if (v1 < c1) { c1 = v1; bl1 = lh; }
          float v3 = querySegHCpu(pref_h, lh, gy2, std::min(xm, gx2), std::max(xm, gx2), g.X, g.Y);
          if (v_pin_scale > 0.0f) v3 += v_pin_scale * queryViaStackCpu(pref_via, 0, lh, gx2, gy2, plane, g.Y);
          if (v3 < c3) { c3 = v3; bl3 = lh; }
        }
        for (int b = 0; b < g.n_v; ++b) {
          const int lv = g.v_layers[b];
          const float v2 = querySegVCpu(pref_v, lv, xm, y_lo, y_hi, g.X, g.Y) +
                           queryViaStackCpu(pref_via, bl1, lv, xm, gy1, plane, g.Y) +
                           queryViaStackCpu(pref_via, lv, bl3, xm, gy2, plane, g.Y);
          if (v2 < c2) { c2 = v2; bl2 = lv; }
        }
        if (c1 + c2 + c3 + 0.5f < best_cost) {
          best_cost = c1 + c2 + c3 + 0.5f;
          best.route_type = 5;
          best.l1 = static_cast<uint8_t>(bl1);
          best.l2 = static_cast<uint8_t>(bl2);
          best.l3 = static_cast<uint8_t>(bl3);
          best.mid = static_cast<int16_t>(xm);
        }
      }
    }

    if (enable_z && dy >= 2 && g.n_h > 0 && g.n_v > 0) {
      const int n_z = std::min(dy - 1, 6);
      for (int k = 1; k <= n_z; ++k) {
        const int ym = y_lo + (dy * k) / (n_z + 1);
        float c1 = 1.0e30f, c2 = 1.0e30f, c3 = 1.0e30f;
        int bl1 = g.v_layers[0], bl2 = g.h_layers[0], bl3 = g.v_layers[0];
        for (int b = 0; b < g.n_v; ++b) {
          const int lv = g.v_layers[b];
          float v1 = querySegVCpu(pref_v, lv, gx1, std::min(gy1, ym), std::max(gy1, ym), g.X, g.Y);
          if (u_pin_scale > 0.0f) v1 += u_pin_scale * queryViaStackCpu(pref_via, 0, lv, gx1, gy1, plane, g.Y);
          if (v1 < c1) { c1 = v1; bl1 = lv; }
          float v3 = querySegVCpu(pref_v, lv, gx2, std::min(ym, gy2), std::max(ym, gy2), g.X, g.Y);
          if (v_pin_scale > 0.0f) v3 += v_pin_scale * queryViaStackCpu(pref_via, 0, lv, gx2, gy2, plane, g.Y);
          if (v3 < c3) { c3 = v3; bl3 = lv; }
        }
        for (int a = 0; a < g.n_h; ++a) {
          const int lh = g.h_layers[a];
          const float v2 = querySegHCpu(pref_h, lh, ym, x_lo, x_hi, g.X, g.Y) +
                           queryViaStackCpu(pref_via, bl1, lh, gx1, ym, plane, g.Y) +
                           queryViaStackCpu(pref_via, lh, bl3, gx2, ym, plane, g.Y);
          if (v2 < c2) { c2 = v2; bl2 = lh; }
        }
        if (c1 + c2 + c3 + 0.5f < best_cost) {
          best_cost = c1 + c2 + c3 + 0.5f;
          best.route_type = 6;
          best.l1 = static_cast<uint8_t>(bl1);
          best.l2 = static_cast<uint8_t>(bl2);
          best.l3 = static_cast<uint8_t>(bl3);
          best.mid = static_cast<int16_t>(ym);
        }
      }
    }

    routes[e] = best;
    if (out_l_dirs != nullptr) {
      if (geom_straight) {
        out_l_dirs[e] = kDirStraight;
      } else if (best.route_type == 4 || best.route_type == 6) {
        out_l_dirs[e] = kDirVFirst;
      } else {
        out_l_dirs[e] = kDirHFirst;
      }
    }

    if (best.route_type == 3) {
      if (enable_z) {
        scatterDiffSegHCpu(diff_h, best.l1, gy1, x_lo, x_hi, g.X, g.Y, 1.0f);
        scatterDiffSegVCpu(diff_v, best.l2, gx2, y_lo, y_hi, g.X, g.Y, 1.0f);
      } else {
        scatterEdgeDiffSegHCpu(diff_h, best.l1, gy1, x_lo, x_hi, g.X, g.Y, 1.0f);
        scatterEdgeDiffSegVCpu(diff_v, best.l2, gx2, y_lo, y_hi, g.X, g.Y, 1.0f);
      }
      addViaStackAtomicCpu(via_cnt_3d, best.l1, best.l2, gx2, gy1, plane, g.Y, 1.0f);
      if (u_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, best.l1, gx1, gy1, plane, g.Y, u_pin_scale);
      if (v_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, best.l2, gx2, gy2, plane, g.Y, v_pin_scale);
    } else if (best.route_type == 4) {
      if (enable_z) {
        scatterDiffSegVCpu(diff_v, best.l1, gx1, y_lo, y_hi, g.X, g.Y, 1.0f);
        scatterDiffSegHCpu(diff_h, best.l2, gy2, x_lo, x_hi, g.X, g.Y, 1.0f);
      } else {
        scatterEdgeDiffSegVCpu(diff_v, best.l1, gx1, y_lo, y_hi, g.X, g.Y, 1.0f);
        scatterEdgeDiffSegHCpu(diff_h, best.l2, gy2, x_lo, x_hi, g.X, g.Y, 1.0f);
      }
      addViaStackAtomicCpu(via_cnt_3d, best.l1, best.l2, gx1, gy2, plane, g.Y, 1.0f);
      if (u_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, best.l1, gx1, gy1, plane, g.Y, u_pin_scale);
      if (v_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, best.l2, gx2, gy2, plane, g.Y, v_pin_scale);
    } else if (best.route_type == 5) {
      const int xm = best.mid;
      scatterDiffSegHCpu(diff_h, best.l1, gy1, gx1, xm, g.X, g.Y, 1.0f);
      scatterDiffSegVCpu(diff_v, best.l2, xm, y_lo, y_hi, g.X, g.Y, 1.0f);
      scatterDiffSegHCpu(diff_h, best.l3, gy2, xm, gx2, g.X, g.Y, 1.0f);
      addViaStackAtomicCpu(via_cnt_3d, best.l1, best.l2, xm, gy1, plane, g.Y, 1.0f);
      addViaStackAtomicCpu(via_cnt_3d, best.l2, best.l3, xm, gy2, plane, g.Y, 1.0f);
      if (u_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, best.l1, gx1, gy1, plane, g.Y, u_pin_scale);
      if (v_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, best.l3, gx2, gy2, plane, g.Y, v_pin_scale);
    } else if (best.route_type == 6) {
      const int ym = best.mid;
      scatterDiffSegVCpu(diff_v, best.l1, gx1, gy1, ym, g.X, g.Y, 1.0f);
      scatterDiffSegHCpu(diff_h, best.l2, ym, x_lo, x_hi, g.X, g.Y, 1.0f);
      scatterDiffSegVCpu(diff_v, best.l3, gx2, ym, gy2, g.X, g.Y, 1.0f);
      addViaStackAtomicCpu(via_cnt_3d, best.l1, best.l2, gx1, ym, plane, g.Y, 1.0f);
      addViaStackAtomicCpu(via_cnt_3d, best.l2, best.l3, gx2, ym, plane, g.Y, 1.0f);
      if (u_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, best.l1, gx1, gy1, plane, g.Y, u_pin_scale);
      if (v_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, best.l3, gx2, gy2, plane, g.Y, v_pin_scale);
    }
  }

  scanDiffAccumulateCpu(diff_h, diff_v, g, raw_wire_dmd_3d);
}

inline bool isCellOverflowedCpu(
    int l, int x, int y,
    const float* cap_3d, const float* fix_obs_3d,
    const float* mov_obs_3d, const float* raw_wire_dmd_3d,
    size_t plane, int Y) {
  const size_t idx = static_cast<size_t>(l) * plane + static_cast<size_t>(x) * Y + y;
  return (raw_wire_dmd_3d[idx] + fix_obs_3d[idx] + mov_obs_3d[idx]) > cap_3d[idx] + 1.0e-3f;
}

inline bool checkSegHOverflowCpu(int l, int y, int xa, int xb,
                                 const float* cap_3d, const float* fix_obs_3d,
                                 const float* mov_obs_3d, const float* raw_wire_dmd_3d,
                                 size_t plane, int Y) {
  const int lo = std::min(xa, xb);
  const int hi = std::max(xa, xb);
  for (int x = lo; x <= hi; ++x) {
    if (isCellOverflowedCpu(l, x, y, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, Y))
      return true;
  }
  return false;
}

inline bool checkSegVOverflowCpu(int l, int x, int ya, int yb,
                                 const float* cap_3d, const float* fix_obs_3d,
                                 const float* mov_obs_3d, const float* raw_wire_dmd_3d,
                                 size_t plane, int Y) {
  const int lo = std::min(ya, yb);
  const int hi = std::max(ya, yb);
  for (int y = lo; y <= hi; ++y) {
    if (isCellOverflowedCpu(l, x, y, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, Y))
      return true;
  }
  return false;
}

inline bool checkEdgeSegHOverflowCpu(int l, int y, int xa, int xb,
                                     const float* cap_3d, const float* fix_obs_3d,
                                     const float* mov_obs_3d, const float* raw_wire_dmd_3d,
                                     size_t plane, int Y) {
  const int lo = std::min(xa, xb);
  const int hi = std::max(xa, xb);
  for (int x = lo; x < hi; ++x) {
    if (isCellOverflowedCpu(l, x, y, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, Y))
      return true;
  }
  return false;
}

inline bool checkEdgeSegVOverflowCpu(int l, int x, int ya, int yb,
                                     const float* cap_3d, const float* fix_obs_3d,
                                     const float* mov_obs_3d, const float* raw_wire_dmd_3d,
                                     size_t plane, int Y) {
  const int lo = std::min(ya, yb);
  const int hi = std::max(ya, yb);
  for (int y = lo; y < hi; ++y) {
    if (isCellOverflowedCpu(l, x, y, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, Y))
      return true;
  }
  return false;
}

inline bool isEdgeRouteOverflowedCpu(
    const CompactRoute& rt, int gx1, int gy1, int gx2, int gy2,
    const Grid3DMeta& g,
    const float* cap_3d, const float* fix_obs_3d,
    const float* mov_obs_3d, const float* raw_wire_dmd_3d) {
  const size_t plane = static_cast<size_t>(g.X) * g.Y;
  if (rt.route_type == 0) return false;
  if (rt.route_type == 1)
    return checkEdgeSegHOverflowCpu(rt.l1, gy1, gx1, gx2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y);
  if (rt.route_type == 2)
    return checkEdgeSegVOverflowCpu(rt.l1, gx1, gy1, gy2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y);
  if (rt.route_type == 3)
    return checkEdgeSegHOverflowCpu(rt.l1, gy1, gx1, gx2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y) ||
           checkEdgeSegVOverflowCpu(rt.l2, gx2, gy1, gy2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y);
  if (rt.route_type == 4)
    return checkEdgeSegVOverflowCpu(rt.l1, gx1, gy1, gy2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y) ||
           checkEdgeSegHOverflowCpu(rt.l2, gy2, gx1, gx2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y);
  return false;
}

inline bool isRouteOverflowedCpu(
    const CompactRoute& rt, const MazeSeg* maze_segs,
    int gx1, int gy1, int gx2, int gy2,
    const Grid3DMeta& g,
    const float* cap_3d, const float* fix_obs_3d,
    const float* mov_obs_3d, const float* raw_wire_dmd_3d) {
  const size_t plane = static_cast<size_t>(g.X) * g.Y;
  if (rt.route_type == 0) return false;
  if (rt.route_type == 1)
    return checkSegHOverflowCpu(rt.l1, gy1, gx1, gx2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y);
  if (rt.route_type == 2)
    return checkSegVOverflowCpu(rt.l1, gx1, gy1, gy2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y);
  if (rt.route_type == 3)
    return checkSegHOverflowCpu(rt.l1, gy1, gx1, gx2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y) ||
           checkSegVOverflowCpu(rt.l2, gx2, gy1, gy2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y);
  if (rt.route_type == 4)
    return checkSegVOverflowCpu(rt.l1, gx1, gy1, gy2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y) ||
           checkSegHOverflowCpu(rt.l2, gy2, gx1, gx2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y);
  if (rt.route_type == 5) {
    const int xm = rt.mid;
    return checkSegHOverflowCpu(rt.l1, gy1, gx1, xm, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y) ||
           checkSegVOverflowCpu(rt.l2, xm, gy1, gy2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y) ||
           checkSegHOverflowCpu(rt.l3, gy2, xm, gx2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y);
  }
  if (rt.route_type == 6) {
    const int ym = rt.mid;
    return checkSegVOverflowCpu(rt.l1, gx1, gy1, ym, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y) ||
           checkSegHOverflowCpu(rt.l2, ym, gx1, gx2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y) ||
           checkSegVOverflowCpu(rt.l3, gx2, ym, gy2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y);
  }
  if (rt.route_type == 7 && rt.maze_slot >= 0) {
    const MazeSeg* segs = maze_segs + static_cast<size_t>(rt.maze_slot) * kMaxMazeSegsPerEdge;
    for (int s = 0; s < static_cast<int>(rt.seg_cnt); ++s) {
      const MazeSeg ms = segs[s];
      if (ms.layer_from == ms.layer_to) {
        if (g.layer_is_h[ms.layer_from]) {
          if (checkSegHOverflowCpu(ms.layer_from, ms.y1, ms.x1, ms.end_coord, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y))
            return true;
        } else {
          if (checkSegVOverflowCpu(ms.layer_from, ms.x1, ms.y1, ms.end_coord, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y))
            return true;
        }
      }
    }
  }
  return false;
}

inline float liveMazeWireStepCostCpu(
    int l, int x, int y,
    const float* cap_3d, const float* fix_obs_3d,
    const float* mov_obs_3d, const float* raw_wire_dmd_3d,
    const float* via_cnt_3d, size_t plane, int Y, float vio_penalty) {
  const size_t idx = static_cast<size_t>(l) * plane + static_cast<size_t>(x) * Y + y;
  const float eff_cap = cap_3d[idx] - fix_obs_3d[idx] - mov_obs_3d[idx];
  if (eff_cap < 0.5f) {
    return 1.0f + 4.0f * vio_penalty;
  }
  const float via_eq = 1.5f * std::sqrt(std::fmax(via_cnt_3d[idx], 0.0f));
  const float dmd = std::fmax(raw_wire_dmd_3d[idx], 0.0f) + via_eq + 1.0f;
  const float ov = dmd - eff_cap;
  if (ov > 0.0f) {
    return 1.0f + vio_penalty * (0.5f + ov);
  }
  return 1.0f + 4.0f * fastSigmoid(3.0f * ov / std::fmax(eff_cap * 0.25f, 1.0f));
}

inline float liveMazeViaStepCostCpu(
    int l_lo, int x, int y,
    const float* cap_3d, const float* fix_obs_3d,
    const float* mov_obs_3d, const float* raw_wire_dmd_3d,
    size_t plane, int Y, float base_via_cost) {
  const size_t i0 = static_cast<size_t>(l_lo) * plane + static_cast<size_t>(x) * Y + y;
  const size_t i1 = static_cast<size_t>(l_lo + 1) * plane + static_cast<size_t>(x) * Y + y;
  const float s0 = cap_3d[i0] - fix_obs_3d[i0] - mov_obs_3d[i0] - raw_wire_dmd_3d[i0];
  const float s1 = cap_3d[i1] - fix_obs_3d[i1] - mov_obs_3d[i1] - raw_wire_dmd_3d[i1];
  const float pen = (s0 < 0.5f ? 6.0f : 1.0f) + (s1 < 0.5f ? 6.0f : 1.0f);
  return base_via_cost * 0.5f * pen;
}

void runSingleEdgeXzyzBspMazeCpu(
    int e,
    const float* newx, const float* newy,
    const int32_t* flat_from, const int32_t* flat_to,
    const int32_t* vtx_tree_deg, int num_pins,
    int margin, int num_sweeps, float vio_penalty, float base_via_cost,
    const Grid3DMeta& g,
    const float* cap_3d, const float* fix_obs_3d, const float* mov_obs_3d,
    float* raw_wire_dmd_3d, float* via_cnt_3d,
    CompactRoute* routes, MazeSeg* maze_segs,
    int32_t* maze_slot_counter, int max_maze_slots,
    std::vector<float>& dist_buf, std::vector<uint8_t>& par_buf) {
  const int u = flat_from[e];
  const int v = flat_to[e];
  const int gx1 = coordToBin(newx[u], g.xl, g.inv_gw, g.X);
  const int gy1 = coordToBin(newy[u], g.yl, g.inv_gh, g.Y);
  const int gx2 = coordToBin(newx[v], g.xl, g.inv_gw, g.X);
  const int gy2 = coordToBin(newy[v], g.yl, g.inv_gh, g.Y);

  const int wx0 = std::max(0, std::min(gx1, gx2) - margin);
  const int wx1 = std::min(g.X - 1, std::max(gx1, gx2) + margin);
  const int wy0 = std::max(0, std::min(gy1, gy2) - margin);
  const int wy1 = std::min(g.Y - 1, std::max(gy1, gy2) + margin);
  const int Wx = wx1 - wx0 + 1;
  const int Wy = wy1 - wy0 + 1;
  const int n_act = g.L - g.l_start;
  if (n_act <= 0 || Wx <= 0 || Wy <= 0) return;

  const int sx = gx1 - wx0;
  const int sy = gy1 - wy0;
  const int tx = gx2 - wx0;
  const int ty = gy2 - wy0;
  const size_t plane = static_cast<size_t>(g.X) * g.Y;

  const float u_pin_scale = (u < num_pins) ? (1.0f / std::fmax(static_cast<float>(vtx_tree_deg[u]), 1.0f)) : 0.0f;
  const float v_pin_scale = (v < num_pins) ? (1.0f / std::fmax(static_cast<float>(vtx_tree_deg[v]), 1.0f)) : 0.0f;

  // Step 1: Rip up old route
  applyCompactRouteDeltaCpu(routes[e], maze_segs, gx1, gy1, gx2, gy2,
                            u_pin_scale, v_pin_scale, g, -1.0f,
                            raw_wire_dmd_3d, via_cnt_3d);

  // Step 2: Initialize window buffers
  const size_t win_plane = static_cast<size_t>(Wx) * Wy;
  const size_t tot_cells = static_cast<size_t>(n_act) * win_plane;
  dist_buf.assign(tot_cells, 1.0e28f);
  par_buf.assign(tot_cells, kParentNone);

  auto dIdx = [win_plane, Wy](int lz, int lx, int ly) -> size_t {
    return static_cast<size_t>(lz) * win_plane + static_cast<size_t>(lx) * Wy + ly;
  };

  // Seed source column
  dist_buf[dIdx(0, sx, sy)] = 0.0f;
  par_buf[dIdx(0, sx, sy)] = kParentSource;
  float v_acc = 0.0f;
  for (int lz = 1; lz < n_act; ++lz) {
    v_acc += liveMazeViaStepCostCpu(g.l_start + lz - 1, gx1, gy1,
                                    cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d,
                                    plane, g.Y, base_via_cost) *
             (u_pin_scale > 0.0f ? u_pin_scale : 0.5f);
    const size_t idx = dIdx(lz, sx, sy);
    dist_buf[idx] = v_acc;
    par_buf[idx] = kParentSource;
  }

  // Step 3: X -> Z -> Y -> Z alternating sweeps
  for (int sw = 0; sw < num_sweeps; ++sw) {
    // 3A. X-Sweep on H layers
    for (int a = 0; a < g.n_h; ++a) {
      const int l_phys = g.h_layers[a];
      const int lz = l_phys - g.l_start;
      if (lz < 0 || lz >= n_act) continue;
      for (int ly = 0; ly < Wy; ++ly) {
        const int gy = wy0 + ly;
        for (int lx = 1; lx < Wx; ++lx) {
          const float step = liveMazeWireStepCostCpu(l_phys, wx0 + lx, gy,
                                                     cap_3d, fix_obs_3d, mov_obs_3d,
                                                     raw_wire_dmd_3d, via_cnt_3d, plane, g.Y, vio_penalty);
          const size_t cur = dIdx(lz, lx, ly);
          const float cand = dist_buf[dIdx(lz, lx - 1, ly)] + step;
          if (cand + 1.0e-4f < dist_buf[cur]) {
            dist_buf[cur] = cand;
            par_buf[cur] = kParentXNeg;
          }
        }
        for (int lx = Wx - 2; lx >= 0; --lx) {
          const float step = liveMazeWireStepCostCpu(l_phys, wx0 + lx, gy,
                                                     cap_3d, fix_obs_3d, mov_obs_3d,
                                                     raw_wire_dmd_3d, via_cnt_3d, plane, g.Y, vio_penalty);
          const size_t cur = dIdx(lz, lx, ly);
          const float cand = dist_buf[dIdx(lz, lx + 1, ly)] + step;
          if (cand + 1.0e-4f < dist_buf[cur]) {
            dist_buf[cur] = cand;
            par_buf[cur] = kParentXPos;
          }
        }
      }
    }

    // 3B. Z-Sweep
    for (int lx = 0; lx < Wx; ++lx) {
      const int gx = wx0 + lx;
      for (int ly = 0; ly < Wy; ++ly) {
        const int gy = wy0 + ly;
        for (int lz = 1; lz < n_act; ++lz) {
          const float vc = liveMazeViaStepCostCpu(g.l_start + lz - 1, gx, gy,
                                                  cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d,
                                                  plane, g.Y, base_via_cost);
          const size_t cur = dIdx(lz, lx, ly);
          const float cand = dist_buf[dIdx(lz - 1, lx, ly)] + vc;
          if (cand + 1.0e-4f < dist_buf[cur]) {
            dist_buf[cur] = cand;
            par_buf[cur] = kParentZDown;
          }
        }
        for (int lz = n_act - 2; lz >= 0; --lz) {
          const float vc = liveMazeViaStepCostCpu(g.l_start + lz, gx, gy,
                                                  cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d,
                                                  plane, g.Y, base_via_cost);
          const size_t cur = dIdx(lz, lx, ly);
          const float cand = dist_buf[dIdx(lz + 1, lx, ly)] + vc;
          if (cand + 1.0e-4f < dist_buf[cur]) {
            dist_buf[cur] = cand;
            par_buf[cur] = kParentZUp;
          }
        }
      }
    }

    // 3C. Y-Sweep on V layers
    for (int b = 0; b < g.n_v; ++b) {
      const int l_phys = g.v_layers[b];
      const int lz = l_phys - g.l_start;
      if (lz < 0 || lz >= n_act) continue;
      for (int lx = 0; lx < Wx; ++lx) {
        const int gx = wx0 + lx;
        for (int ly = 1; ly < Wy; ++ly) {
          const float step = liveMazeWireStepCostCpu(l_phys, gx, wy0 + ly,
                                                     cap_3d, fix_obs_3d, mov_obs_3d,
                                                     raw_wire_dmd_3d, via_cnt_3d, plane, g.Y, vio_penalty);
          const size_t cur = dIdx(lz, lx, ly);
          const float cand = dist_buf[dIdx(lz, lx, ly - 1)] + step;
          if (cand + 1.0e-4f < dist_buf[cur]) {
            dist_buf[cur] = cand;
            par_buf[cur] = kParentYNeg;
          }
        }
        for (int ly = Wy - 2; ly >= 0; --ly) {
          const float step = liveMazeWireStepCostCpu(l_phys, gx, wy0 + ly,
                                                     cap_3d, fix_obs_3d, mov_obs_3d,
                                                     raw_wire_dmd_3d, via_cnt_3d, plane, g.Y, vio_penalty);
          const size_t cur = dIdx(lz, lx, ly);
          const float cand = dist_buf[dIdx(lz, lx, ly + 1)] + step;
          if (cand + 1.0e-4f < dist_buf[cur]) {
            dist_buf[cur] = cand;
            par_buf[cur] = kParentYPos;
          }
        }
      }
    }

    // 3D. Z-Sweep
    for (int lx = 0; lx < Wx; ++lx) {
      const int gx = wx0 + lx;
      for (int ly = 0; ly < Wy; ++ly) {
        const int gy = wy0 + ly;
        for (int lz = 1; lz < n_act; ++lz) {
          const float vc = liveMazeViaStepCostCpu(g.l_start + lz - 1, gx, gy,
                                                  cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d,
                                                  plane, g.Y, base_via_cost);
          const size_t cur = dIdx(lz, lx, ly);
          const float cand = dist_buf[dIdx(lz - 1, lx, ly)] + vc;
          if (cand + 1.0e-4f < dist_buf[cur]) {
            dist_buf[cur] = cand;
            par_buf[cur] = kParentZDown;
          }
        }
        for (int lz = n_act - 2; lz >= 0; --lz) {
          const float vc = liveMazeViaStepCostCpu(g.l_start + lz, gx, gy,
                                                  cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d,
                                                  plane, g.Y, base_via_cost);
          const size_t cur = dIdx(lz, lx, ly);
          const float cand = dist_buf[dIdx(lz + 1, lx, ly)] + vc;
          if (cand + 1.0e-4f < dist_buf[cur]) {
            dist_buf[cur] = cand;
            par_buf[cur] = kParentZUp;
          }
        }
      }
    }
  }

  // Step 4: Backtrack collinear runs
  float best_t_cost = 1.0e27f;
  int best_tlz = -1;
  float v_sink_acc = 0.0f;
  for (int lz = 0; lz < n_act; ++lz) {
    if (lz > 0) {
      v_sink_acc += liveMazeViaStepCostCpu(g.l_start + lz - 1, gx2, gy2,
                                           cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d,
                                           plane, g.Y, base_via_cost) *
                    (v_pin_scale > 0.0f ? v_pin_scale : 0.5f);
    }
    const size_t tidx = dIdx(lz, tx, ty);
    const float tot_c = dist_buf[tidx] + v_sink_acc;
    if (tot_c < best_t_cost && par_buf[tidx] != kParentNone) {
      best_t_cost = tot_c;
      best_tlz = lz;
    }
  }

  bool committed = false;
  if (best_tlz >= 0) {
    MazeSeg local_segs[kMaxMazeSegsPerEdge];
    int seg_cnt = 0;
    int clz = best_tlz, clx = tx, cly = ty;
    const int end_phys_l = g.l_start + best_tlz;
    int guard = 0;
    const int max_guard = static_cast<int>(tot_cells) + 4;
    bool ok = true;

    while (par_buf[dIdx(clz, clx, cly)] != kParentSource && guard++ < max_guard) {
      const uint8_t p = par_buf[dIdx(clz, clx, cly)];
      if (p == kParentNone || seg_cnt >= kMaxMazeSegsPerEdge) {
        ok = false;
        break;
      }
      if (p == kParentXNeg || p == kParentXPos) {
        const int start_x = wx0 + clx;
        while ((par_buf[dIdx(clz, clx, cly)] == kParentXNeg || par_buf[dIdx(clz, clx, cly)] == kParentXPos) &&
               guard++ < max_guard) {
          clx += (par_buf[dIdx(clz, clx, cly)] == kParentXNeg) ? -1 : +1;
        }
        MazeSeg ms{};
        ms.layer_from = static_cast<uint8_t>(g.l_start + clz);
        ms.layer_to = ms.layer_from;
        ms.x1 = static_cast<int16_t>(wx0 + clx);
        ms.y1 = static_cast<int16_t>(wy0 + cly);
        ms.end_coord = static_cast<int16_t>(start_x);
        local_segs[seg_cnt++] = ms;
      } else if (p == kParentYNeg || p == kParentYPos) {
        const int start_y = wy0 + cly;
        while ((par_buf[dIdx(clz, clx, cly)] == kParentYNeg || par_buf[dIdx(clz, clx, cly)] == kParentYPos) &&
               guard++ < max_guard) {
          cly += (par_buf[dIdx(clz, clx, cly)] == kParentYNeg) ? -1 : +1;
        }
        MazeSeg ms{};
        ms.layer_from = static_cast<uint8_t>(g.l_start + clz);
        ms.layer_to = ms.layer_from;
        ms.x1 = static_cast<int16_t>(wx0 + clx);
        ms.y1 = static_cast<int16_t>(wy0 + cly);
        ms.end_coord = static_cast<int16_t>(start_y);
        local_segs[seg_cnt++] = ms;
      } else {
        const int start_lz = clz;
        while ((par_buf[dIdx(clz, clx, cly)] == kParentZDown || par_buf[dIdx(clz, clx, cly)] == kParentZUp) &&
               guard++ < max_guard) {
          clz += (par_buf[dIdx(clz, clx, cly)] == kParentZDown) ? -1 : +1;
        }
        MazeSeg ms{};
        ms.layer_from = static_cast<uint8_t>(g.l_start + clz);
        ms.layer_to = static_cast<uint8_t>(g.l_start + start_lz);
        ms.x1 = static_cast<int16_t>(wx0 + clx);
        ms.y1 = static_cast<int16_t>(wy0 + cly);
        ms.end_coord = 0;
        local_segs[seg_cnt++] = ms;
      }
    }

    if (ok && par_buf[dIdx(clz, clx, cly)] == kParentSource && seg_cnt > 0) {
      int slot = routes[e].maze_slot;
      if (slot < 0) {
        slot = atomicFetchAddInt(maze_slot_counter, 1);
      }
      if (slot >= 0 && slot < max_maze_slots) {
        MazeSeg* dst = maze_segs + static_cast<size_t>(slot) * kMaxMazeSegsPerEdge;
        for (int s = 0; s < seg_cnt; ++s) dst[s] = local_segs[s];
        CompactRoute new_rt{};
        new_rt.route_type = 7;
        new_rt.l1 = static_cast<uint8_t>(g.l_start + clz);
        new_rt.l2 = static_cast<uint8_t>(end_phys_l);
        new_rt.seg_cnt = static_cast<uint16_t>(seg_cnt);
        new_rt.maze_slot = slot;
        routes[e] = new_rt;
        applyCompactRouteDeltaCpu(new_rt, maze_segs, gx1, gy1, gx2, gy2,
                                  u_pin_scale, v_pin_scale, g, +1.0f,
                                  raw_wire_dmd_3d, via_cnt_3d);
        committed = true;
      }
    }
  }

  if (!committed) {
    applyCompactRouteDeltaCpu(routes[e], maze_segs, gx1, gy1, gx2, gy2,
                              u_pin_scale, v_pin_scale, g, +1.0f,
                              raw_wire_dmd_3d, via_cnt_3d);
  }
}

void computeEdgeWlViasAndNetOvflCpu(
    const float* newx, const float* newy,
    const int32_t* flat_from, const int32_t* flat_to,
    const int32_t* edge_net_id, const CompactRoute* routes, const MazeSeg* maze_segs,
    int num_edges, int num_nets, bool use_edge_indexing,
    const Grid3DMeta& g,
    const float* cap_3d, const float* fix_obs_3d,
    const float* mov_obs_3d, const float* raw_wire_dmd_3d,
    int32_t* net_is_ovfl, double* out_wl_vias) {
  double total_wl = 0.0;
  double total_vias = 0.0;

#ifdef _OPENMP
#pragma omp parallel for reduction(+:total_wl, total_vias) schedule(static)
#endif
  for (int e = 0; e < num_edges; ++e) {
    const int u = flat_from[e];
    const int v = flat_to[e];
    const int gx1 = coordToBin(newx[u], g.xl, g.inv_gw, g.X);
    const int gy1 = coordToBin(newy[u], g.yl, g.inv_gh, g.Y);
    const int gx2 = coordToBin(newx[v], g.xl, g.inv_gw, g.X);
    const int gy2 = coordToBin(newy[v], g.yl, g.inv_gh, g.Y);

    const CompactRoute rt = routes[e];
    const bool ovfl = use_edge_indexing
                          ? isEdgeRouteOverflowedCpu(rt, gx1, gy1, gx2, gy2, g,
                                                     cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d)
                          : isRouteOverflowedCpu(rt, maze_segs, gx1, gy1, gx2, gy2, g,
                                                 cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d);
    if (ovfl) {
      const int nid = edge_net_id[e];
      if (nid >= 0 && nid < num_nets) {
        net_is_ovfl[nid] = 1;
      }
    }

    double wl = 0.0;
    double nvias = 0.0;
    if (rt.route_type == 7 && rt.maze_slot >= 0) {
      const MazeSeg* segs = maze_segs + static_cast<size_t>(rt.maze_slot) * kMaxMazeSegsPerEdge;
      for (int s = 0; s < static_cast<int>(rt.seg_cnt); ++s) {
        const MazeSeg ms = segs[s];
        if (ms.layer_from == ms.layer_to) {
          if (g.layer_is_h[ms.layer_from]) {
            wl += static_cast<double>(std::abs(static_cast<int>(ms.end_coord) - static_cast<int>(ms.x1))) * g.gcell_w;
          } else {
            wl += static_cast<double>(std::abs(static_cast<int>(ms.end_coord) - static_cast<int>(ms.y1))) * g.gcell_h;
          }
        } else {
          nvias += static_cast<double>(std::abs(static_cast<int>(ms.layer_to) - static_cast<int>(ms.layer_from)));
        }
      }
    } else if (rt.route_type > 0) {
      wl = static_cast<double>(std::abs(gx2 - gx1)) * g.gcell_w +
           static_cast<double>(std::abs(gy2 - gy1)) * g.gcell_h;
      if (rt.route_type == 3 || rt.route_type == 4) {
        nvias = static_cast<double>(std::abs(static_cast<int>(rt.l1) - static_cast<int>(rt.l2)));
      } else if (rt.route_type == 5 || rt.route_type == 6) {
        nvias = static_cast<double>(std::abs(static_cast<int>(rt.l1) - static_cast<int>(rt.l2)) +
                                    std::abs(static_cast<int>(rt.l2) - static_cast<int>(rt.l3)));
      }
    }
    total_wl += wl;
    total_vias += nvias;
  }

  out_wl_vias[0] = total_wl;
  out_wl_vias[1] = total_vias;
}

void route3dTreePatternBatchCpu(
    const int32_t* batch_net_ids, int batch_offset, int num_in_batch,
    const float* newx, const float* newy,
    const int32_t* vtx_fa, const int32_t* flat_to, const int32_t* flat_to_start,
    const int32_t* net_flat_topo_idx, const int32_t* net_topo_start,
    const int32_t* vtx_tree_deg, int num_pins,
    const Grid3DMeta& g,
    const float* pref_h, const float* pref_v, const float* pref_via,
    CompactRoute* routes, int32_t* out_l_dirs,
    float* diff_h, float* diff_v,
    float* raw_wire_dmd_3d, float* via_cnt_3d) {
  constexpr int kMaxTreeDpVtx = 64;
  const size_t plane = static_cast<size_t>(g.X) * g.Y;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
  for (int b_idx = 0; b_idx < num_in_batch; ++b_idx) {
    const int net_id = batch_net_ids[batch_offset + b_idx];
    const int t_start = net_topo_start[net_id];
    const int vtx_cnt = net_topo_start[net_id + 1] - t_start;
    if (vtx_cnt <= 1) continue;

    // High-fanout fallback (> 64 Steiner vertices)
    if (vtx_cnt > kMaxTreeDpVtx) {
      for (int k = 1; k < vtx_cnt; ++k) {
        const int c = net_flat_topo_idx[t_start + k];
        const int u = vtx_fa[c];
        if (u < 0) continue;
        int e = -1;
        for (int ei = flat_to_start[u]; ei < flat_to_start[u + 1]; ++ei) {
          if (flat_to[ei] == c) { e = ei; break; }
        }
        if (e < 0) continue;

        const float x1 = newx[u], y1 = newy[u], x2 = newx[c], y2 = newy[c];
        const bool geom_straight = (std::fabs(x2 - x1) < 1.0e-4f) || (std::fabs(y2 - y1) < 1.0e-4f);
        const int gx1 = coordToBin(x1, g.xl, g.inv_gw, g.X);
        const int gy1 = coordToBin(y1, g.yl, g.inv_gh, g.Y);
        const int gx2 = coordToBin(x2, g.xl, g.inv_gw, g.X);
        const int gy2 = coordToBin(y2, g.yl, g.inv_gh, g.Y);
        const float u_pin_scale = (u < num_pins) ? (1.0f / std::fmax(static_cast<float>(vtx_tree_deg[u]), 1.0f)) : 0.0f;
        const float v_pin_scale = (c < num_pins) ? (1.0f / std::fmax(static_cast<float>(vtx_tree_deg[c]), 1.0f)) : 0.0f;

        CompactRoute best{};
        best.route_type = 0;
        best.maze_slot = -1;
        const int x_lo = std::min(gx1, gx2), x_hi = std::max(gx1, gx2);
        const int y_lo = std::min(gy1, gy2), y_hi = std::max(gy1, gy2);

        if (gx1 == gx2 && gy1 == gy2) {
          routes[e] = best;
          if (out_l_dirs != nullptr) out_l_dirs[e] = geom_straight ? kDirStraight : kDirHFirst;
          continue;
        }
        if (gy1 == gy2) {
          float best_c = 1.0e30f;
          int best_l = (g.n_h > 0) ? g.h_layers[0] : g.l_start;
          for (int a = 0; a < g.n_h; ++a) {
            const int lh = g.h_layers[a];
            float cost = queryEdgeSegHCpu(pref_h, lh, gy1, x_lo, x_hi, g.X, g.Y);
            if (u_pin_scale > 0.0f) cost += u_pin_scale * queryViaStackCpu(pref_via, 0, lh, gx1, gy1, plane, g.Y);
            if (v_pin_scale > 0.0f) cost += v_pin_scale * queryViaStackCpu(pref_via, 0, lh, gx2, gy2, plane, g.Y);
            if (cost < best_c) { best_c = cost; best_l = lh; }
          }
          best.route_type = 1;
          best.l1 = static_cast<uint8_t>(best_l);
          routes[e] = best;
          if (out_l_dirs != nullptr) out_l_dirs[e] = geom_straight ? kDirStraight : kDirHFirst;
          scatterEdgeDiffSegHCpu(diff_h, best_l, gy1, x_lo, x_hi, g.X, g.Y, 1.0f);
          if (u_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, best_l, gx1, gy1, plane, g.Y, u_pin_scale);
          if (v_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, best_l, gx2, gy2, plane, g.Y, v_pin_scale);
          continue;
        }
        if (gx1 == gx2) {
          float best_c = 1.0e30f;
          int best_l = (g.n_v > 0) ? g.v_layers[0] : g.l_start;
          for (int b = 0; b < g.n_v; ++b) {
            const int lv = g.v_layers[b];
            float cost = queryEdgeSegVCpu(pref_v, lv, gx1, y_lo, y_hi, g.X, g.Y);
            if (u_pin_scale > 0.0f) cost += u_pin_scale * queryViaStackCpu(pref_via, 0, lv, gx1, gy1, plane, g.Y);
            if (v_pin_scale > 0.0f) cost += v_pin_scale * queryViaStackCpu(pref_via, 0, lv, gx2, gy2, plane, g.Y);
            if (cost < best_c) { best_c = cost; best_l = lv; }
          }
          best.route_type = 2;
          best.l1 = static_cast<uint8_t>(best_l);
          routes[e] = best;
          if (out_l_dirs != nullptr) out_l_dirs[e] = geom_straight ? kDirStraight : kDirVFirst;
          scatterEdgeDiffSegVCpu(diff_v, best_l, gx1, y_lo, y_hi, g.X, g.Y, 1.0f);
          if (u_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, best_l, gx1, gy1, plane, g.Y, u_pin_scale);
          if (v_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, best_l, gx2, gy2, plane, g.Y, v_pin_scale);
          continue;
        }

        float best_cost = 1.0e30f;
        best.route_type = 3;
        best.l1 = static_cast<uint8_t>((g.n_h > 0) ? g.h_layers[0] : g.l_start);
        best.l2 = static_cast<uint8_t>((g.n_v > 0) ? g.v_layers[0] : g.l_start);
        for (int a = 0; a < g.n_h; ++a) {
          const int lh = g.h_layers[a];
          const float hy1 = queryEdgeSegHCpu(pref_h, lh, gy1, x_lo, x_hi, g.X, g.Y) +
                            (u_pin_scale > 0.0f ? u_pin_scale * queryViaStackCpu(pref_via, 0, lh, gx1, gy1, plane, g.Y) : 0.0f);
          const float hy2 = queryEdgeSegHCpu(pref_h, lh, gy2, x_lo, x_hi, g.X, g.Y) +
                            (v_pin_scale > 0.0f ? v_pin_scale * queryViaStackCpu(pref_via, 0, lh, gx2, gy2, plane, g.Y) : 0.0f);
          for (int b = 0; b < g.n_v; ++b) {
            const int lv = g.v_layers[b];
            const float vx2 = queryEdgeSegVCpu(pref_v, lv, gx2, y_lo, y_hi, g.X, g.Y) +
                              (v_pin_scale > 0.0f ? v_pin_scale * queryViaStackCpu(pref_via, 0, lv, gx2, gy2, plane, g.Y) : 0.0f);
            const float vx1 = queryEdgeSegVCpu(pref_v, lv, gx1, y_lo, y_hi, g.X, g.Y) +
                              (u_pin_scale > 0.0f ? u_pin_scale * queryViaStackCpu(pref_via, 0, lv, gx1, gy1, plane, g.Y) : 0.0f);
            const float ch = hy1 + vx2 + queryViaStackCpu(pref_via, lh, lv, gx2, gy1, plane, g.Y);
            if (ch < best_cost) { best_cost = ch; best.route_type = 3; best.l1 = static_cast<uint8_t>(lh); best.l2 = static_cast<uint8_t>(lv); }
            const float cv = vx1 + hy2 + queryViaStackCpu(pref_via, lv, lh, gx1, gy2, plane, g.Y);
            if (cv < best_cost) { best_cost = cv; best.route_type = 4; best.l1 = static_cast<uint8_t>(lv); best.l2 = static_cast<uint8_t>(lh); }
          }
        }
        routes[e] = best;
        if (out_l_dirs != nullptr) {
          out_l_dirs[e] = geom_straight ? kDirStraight : ((best.route_type == 4) ? kDirVFirst : kDirHFirst);
        }
        if (best.route_type == 3) {
          scatterEdgeDiffSegHCpu(diff_h, best.l1, gy1, x_lo, x_hi, g.X, g.Y, 1.0f);
          scatterEdgeDiffSegVCpu(diff_v, best.l2, gx2, y_lo, y_hi, g.X, g.Y, 1.0f);
          addViaStackAtomicCpu(via_cnt_3d, best.l1, best.l2, gx2, gy1, plane, g.Y, 1.0f);
        } else {
          scatterEdgeDiffSegVCpu(diff_v, best.l1, gx1, y_lo, y_hi, g.X, g.Y, 1.0f);
          scatterEdgeDiffSegHCpu(diff_h, best.l2, gy2, x_lo, x_hi, g.X, g.Y, 1.0f);
          addViaStackAtomicCpu(via_cnt_3d, best.l1, best.l2, gx1, gy2, plane, g.Y, 1.0f);
        }
        if (u_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, best.l1, gx1, gy1, plane, g.Y, u_pin_scale);
        if (v_pin_scale > 0.0f) addViaStackAtomicCpu(via_cnt_3d, 0, best.l2, gx2, gy2, plane, g.Y, v_pin_scale);
      }
      continue;
    }

    // Exact Bottom-Up / Top-Down 3D Steiner Tree Pattern-Route DP
    float arrive_parent[kMaxTreeDpVtx][kMaxLayers];
    float dp_cur[kMaxLayers];
    uint8_t second_leg[kMaxTreeDpVtx][kMaxLayers];
    uint8_t node_span[kMaxTreeDpVtx][kMaxLayers];
    uint8_t chosen_span[kMaxTreeDpVtx];
    uint8_t need_pin[kMaxTreeDpVtx];
    int8_t fa_loc[kMaxTreeDpVtx];
    int8_t cur_children[kMaxTreeDpVtx];
    int32_t topo_gv[kMaxTreeDpVtx];
    int32_t in_edge[kMaxTreeDpVtx];
    int16_t s_gx[kMaxTreeDpVtx];
    int16_t s_gy[kMaxTreeDpVtx];

    for (int k = 0; k < vtx_cnt; ++k) {
      const int gv = net_flat_topo_idx[t_start + k];
      topo_gv[k] = gv;
      s_gx[k] = static_cast<int16_t>(coordToBin(newx[gv], g.xl, g.inv_gw, g.X));
      s_gy[k] = static_cast<int16_t>(coordToBin(newy[gv], g.yl, g.inv_gh, g.Y));
      need_pin[k] = (gv < num_pins) ? 1 : 0;
    }

    fa_loc[0] = -1;
    in_edge[0] = -1;
    for (int k = 1; k < vtx_cnt; ++k) {
      const int gv = topo_gv[k];
      const int fa = vtx_fa[gv];
      int p_loc = 0;
      for (int m = 0; m < k; ++m) {
        if (topo_gv[m] == fa) { p_loc = m; break; }
      }
      fa_loc[k] = static_cast<int8_t>(p_loc);
      int in_e = -1;
      for (int ei = flat_to_start[fa]; ei < flat_to_start[fa + 1]; ++ei) {
        if (flat_to[ei] == gv) { in_e = ei; break; }
      }
      in_edge[k] = in_e;
    }

    // Deduplicate co-located M1 pin access vias across vertices of the net in the same GCell
    for (int k = 1; k < vtx_cnt; ++k) {
      if (!need_pin[k]) continue;
      for (int m = 0; m < k; ++m) {
        if (s_gx[m] == s_gx[k] && s_gy[m] == s_gy[k]) {
          need_pin[m] = 1;
          need_pin[k] = 0;
          break;
        }
      }
    }

    // Bottom-Up Post-Order 3D Tree DP
    for (int k = vtx_cnt - 1; k >= 0; --k) {
      int deg_c = 0;
      for (int m = k + 1; m < vtx_cnt; ++m) {
        if (fa_loc[m] == k) {
          cur_children[deg_c++] = static_cast<int8_t>(m);
        }
      }
      const int gx_u = s_gx[k];
      const int gy_u = s_gy[k];
      const bool has_pin = (need_pin[k] != 0);

      for (int l_u = 0; l_u < g.L; ++l_u) {
        float best_dp = 1.0e30f;
        uint8_t best_span = static_cast<uint8_t>((g.l_start << 4) | g.l_start);
        if (l_u >= g.l_start) {
          const int lo_min = has_pin ? 0 : g.l_start;
          const int lo_max = has_pin ? 0 : l_u;
          const int hi_min = std::max(l_u, g.l_start);
          for (int lo = lo_min; lo <= lo_max; ++lo) {
            for (int hi = hi_min; hi < g.L; ++hi) {
              float c_span = queryViaStackCpu(pref_via, lo, hi, gx_u, gy_u, plane, g.Y);
              const int l_beg = std::max(lo, g.l_start);
              for (int j = 0; j < deg_c; ++j) {
                const int loc_c = cur_children[j];
                float min_c = 1.0e30f;
                for (int l = l_beg; l <= hi; ++l) {
                  min_c = std::fmin(min_c, arrive_parent[loc_c][l]);
                }
                c_span += min_c;
              }
              if (c_span < best_dp) {
                best_dp = c_span;
                best_span = static_cast<uint8_t>((lo << 4) | hi);
              }
            }
          }
        }
        dp_cur[l_u] = best_dp;
        node_span[k][l_u] = best_span;
      }

      if (k > 0) {
        const int p = fa_loc[k];
        const int gx_p = s_gx[p];
        const int gy_p = s_gy[p];
        const int x_lo = std::min(gx_p, gx_u), x_hi = std::max(gx_p, gx_u);
        const int y_lo = std::min(gy_p, gy_u), y_hi = std::max(gy_p, gy_u);

        for (int l_fa = 0; l_fa < g.L; ++l_fa) {
          float arrive = 1.0e30f;
          uint8_t sec_l = static_cast<uint8_t>(g.l_start);
          if (l_fa >= g.l_start) {
            if (gx_p == gx_u && gy_p == gy_u) {
              arrive = dp_cur[l_fa];
              sec_l = static_cast<uint8_t>(l_fa);
            } else if (gy_p == gy_u) {
              if (g.layer_is_h[l_fa]) {
                arrive = queryEdgeSegHCpu(pref_h, l_fa, gy_p, x_lo, x_hi, g.X, g.Y) + dp_cur[l_fa];
                sec_l = static_cast<uint8_t>(l_fa);
              }
            } else if (gx_p == gx_u) {
              if (!g.layer_is_h[l_fa]) {
                arrive = queryEdgeSegVCpu(pref_v, l_fa, gx_p, y_lo, y_hi, g.X, g.Y) + dp_cur[l_fa];
                sec_l = static_cast<uint8_t>(l_fa);
              }
            } else {
              if (g.layer_is_h[l_fa]) {
                const float seg1 = queryEdgeSegHCpu(pref_h, l_fa, gy_p, x_lo, x_hi, g.X, g.Y);
                for (int b = 0; b < g.n_v; ++b) {
                  const int lv = g.v_layers[b];
                  const float cand = seg1 + queryViaStackCpu(pref_via, l_fa, lv, gx_u, gy_p, plane, g.Y) +
                                     queryEdgeSegVCpu(pref_v, lv, gx_u, y_lo, y_hi, g.X, g.Y) + dp_cur[lv];
                  if (cand < arrive) {
                    arrive = cand;
                    sec_l = static_cast<uint8_t>(lv);
                  }
                }
              } else {
                const float seg1 = queryEdgeSegVCpu(pref_v, l_fa, gx_p, y_lo, y_hi, g.X, g.Y);
                for (int a = 0; a < g.n_h; ++a) {
                  const int lh = g.h_layers[a];
                  const float cand = seg1 + queryViaStackCpu(pref_via, l_fa, lh, gx_p, gy_u, plane, g.Y) +
                                     queryEdgeSegHCpu(pref_h, lh, gy_u, x_lo, x_hi, g.X, g.Y) + dp_cur[lh];
                  if (cand < arrive) {
                    arrive = cand;
                    sec_l = static_cast<uint8_t>(lh);
                  }
                }
              }
            }
          }
          arrive_parent[k][l_fa] = arrive;
          second_leg[k][l_fa] = sec_l;
        }
      }
    }

    // Top-Down Traceback & Demand Commit
    float best_root = 1.0e30f;
    int best_l = g.l_start;
    for (int l = g.l_start; l < g.L; ++l) {
      if (dp_cur[l] < best_root) {
        best_root = dp_cur[l];
        best_l = l;
      }
    }
    const uint8_t root_span = node_span[0][best_l];
    chosen_span[0] = root_span;
    const int r_lo = root_span >> 4;
    const int r_hi = root_span & 0x0f;
    if (r_hi > r_lo) {
      addViaStackAtomicCpu(via_cnt_3d, r_lo, r_hi, s_gx[0], s_gy[0], plane, g.Y, 1.0f);
    }

    for (int k = 1; k < vtx_cnt; ++k) {
      const int p = fa_loc[k];
      const uint8_t p_span = chosen_span[p];
      const int p_lo = std::max(static_cast<int>(p_span >> 4), g.l_start);
      const int p_hi = static_cast<int>(p_span & 0x0f);

      float best_arr = 1.0e30f;
      int l_first = p_lo;
      for (int l = p_lo; l <= p_hi; ++l) {
        if (arrive_parent[k][l] < best_arr) {
          best_arr = arrive_parent[k][l];
          l_first = l;
        }
      }
      const int l_sec = second_leg[k][l_first];
      const uint8_t k_span = node_span[k][l_sec];
      chosen_span[k] = k_span;
      const int k_lo = k_span >> 4;
      const int k_hi = k_span & 0x0f;
      if (k_hi > k_lo) {
        addViaStackAtomicCpu(via_cnt_3d, k_lo, k_hi, s_gx[k], s_gy[k], plane, g.Y, 1.0f);
      }

      const int e = in_edge[k];
      if (e >= 0) {
        const int u_gv = topo_gv[p];
        const int c_gv = topo_gv[k];
        const bool geom_straight = (std::fabs(newx[c_gv] - newx[u_gv]) < 1.0e-4f) ||
                                   (std::fabs(newy[c_gv] - newy[u_gv]) < 1.0e-4f);
        const int gx1 = s_gx[p], gy1 = s_gy[p];
        const int gx2 = s_gx[k], gy2 = s_gy[k];
        const int x_lo = std::min(gx1, gx2), x_hi = std::max(gx1, gx2);
        const int y_lo = std::min(gy1, gy2), y_hi = std::max(gy1, gy2);

        CompactRoute rt{};
        rt.maze_slot = -1;
        if (gx1 == gx2 && gy1 == gy2) {
          rt.route_type = 0;
          if (out_l_dirs != nullptr) out_l_dirs[e] = geom_straight ? kDirStraight : kDirHFirst;
        } else if (gy1 == gy2) {
          rt.route_type = 1;
          rt.l1 = static_cast<uint8_t>(l_first);
          scatterEdgeDiffSegHCpu(diff_h, l_first, gy1, x_lo, x_hi, g.X, g.Y, 1.0f);
          if (out_l_dirs != nullptr) out_l_dirs[e] = geom_straight ? kDirStraight : kDirHFirst;
        } else if (gx1 == gx2) {
          rt.route_type = 2;
          rt.l1 = static_cast<uint8_t>(l_first);
          scatterEdgeDiffSegVCpu(diff_v, l_first, gx1, y_lo, y_hi, g.X, g.Y, 1.0f);
          if (out_l_dirs != nullptr) out_l_dirs[e] = geom_straight ? kDirStraight : kDirVFirst;
        } else if (g.layer_is_h[l_first]) {
          rt.route_type = 3;
          rt.l1 = static_cast<uint8_t>(l_first);
          rt.l2 = static_cast<uint8_t>(l_sec);
          scatterEdgeDiffSegHCpu(diff_h, l_first, gy1, x_lo, x_hi, g.X, g.Y, 1.0f);
          scatterEdgeDiffSegVCpu(diff_v, l_sec, gx2, y_lo, y_hi, g.X, g.Y, 1.0f);
          addViaStackAtomicCpu(via_cnt_3d, l_first, l_sec, gx2, gy1, plane, g.Y, 1.0f);
          if (out_l_dirs != nullptr) out_l_dirs[e] = geom_straight ? kDirStraight : kDirHFirst;
        } else {
          rt.route_type = 4;
          rt.l1 = static_cast<uint8_t>(l_first);
          rt.l2 = static_cast<uint8_t>(l_sec);
          scatterEdgeDiffSegVCpu(diff_v, l_first, gx1, y_lo, y_hi, g.X, g.Y, 1.0f);
          scatterEdgeDiffSegHCpu(diff_h, l_sec, gy2, x_lo, x_hi, g.X, g.Y, 1.0f);
          addViaStackAtomicCpu(via_cnt_3d, l_first, l_sec, gx1, gy2, plane, g.Y, 1.0f);
          if (out_l_dirs != nullptr) out_l_dirs[e] = geom_straight ? kDirStraight : kDirVFirst;
        }
        routes[e] = rt;
      }
    }
  }

  scanDiffAccumulateCpu(diff_h, diff_v, g, raw_wire_dmd_3d);
}

void finalizeViaDemandCpu(const float* via_cnt_3d, size_t tot, float* via_dmd_3d) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t idx = 0; idx < static_cast<int64_t>(tot); ++idx) {
    via_dmd_3d[idx] = 1.5f * std::sqrt(std::fmax(via_cnt_3d[idx], 0.0f));
  }
}

void finalizeViaDemandGridCpu(const float* via_cnt_3d, const Grid3DMeta& g, float* via_dmd_3d) {
  const size_t plane = static_cast<size_t>(g.X) * g.Y;
  const size_t tot = static_cast<size_t>(g.L) * plane;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t idx_s = 0; idx_s < static_cast<int64_t>(tot); ++idx_s) {
    const size_t idx = static_cast<size_t>(idx_s);
    const int l = static_cast<int>(idx / plane);
    const int rem = static_cast<int>(idx % plane);
    const int x = rem / g.Y;
    const int y = rem % g.Y;
    if ((g.layer_is_h[l] && x + 1 >= g.X) || (!g.layer_is_h[l] && y + 1 >= g.Y)) {
      via_dmd_3d[idx] = 0.0f;
    } else {
      via_dmd_3d[idx] = computeTwoCellsViaUsageCpu(l, x, y, via_cnt_3d, g, plane);
    }
  }
}

}  // namespace

// ============================================================================
// Public OpenMP CPU Backend Implementations
// ============================================================================

bool cuda_enabled() {
#if defined(ECC_PLACEOPT_HAS_CUDA) && ECC_PLACEOPT_HAS_CUDA
  return true;
#else
  return false;
#endif
}

std::vector<at::Tensor> build_rsmt_cpu(
    at::Tensor pin_pos,
    at::Tensor flat_netpin,
    at::Tensor netpin_start,
    int ignore_net_degree,
    c10::optional<at::Tensor> weight_map_h_opt,
    c10::optional<at::Tensor> weight_map_v_opt,
    double xl,
    double yl,
    double bin_size_x,
    double bin_size_y) {
  TORCH_CHECK(!pin_pos.is_cuda(), "build_rsmt_cpu: pin_pos must be a CPU tensor");
  TORCH_CHECK(pin_pos.dim() == 1 && (pin_pos.numel() % 2) == 0,
              "build_rsmt_cpu: pin_pos must be 1D with even length");
  TORCH_CHECK(!flat_netpin.is_cuda() && flat_netpin.dim() == 1,
              "build_rsmt_cpu: flat_netpin must be a 1D CPU tensor");
  TORCH_CHECK(!netpin_start.is_cuda() && netpin_start.dim() == 1,
              "build_rsmt_cpu: netpin_start must be a 1D CPU tensor");

  auto orig_dtype = pin_pos.scalar_type();
  auto opts_f32 = at::TensorOptions().dtype(at::kFloat).device(at::kCPU);
  auto opts_f64 = at::TensorOptions().dtype(at::kDouble).device(at::kCPU);
  auto opts_i32 = at::TensorOptions().dtype(at::kInt).device(at::kCPU);

  const int num_pins = static_cast<int>(pin_pos.numel() / 2);
  const int num_nets = std::max(static_cast<int>(netpin_start.numel()) - 1, 0);
  const int num_netpins = static_cast<int>(flat_netpin.numel());

  at::Tensor pp_f32 = (orig_dtype == at::kFloat) ? pin_pos.contiguous()
                                                 : pin_pos.to(at::kFloat).contiguous();
  at::Tensor fnp_i32 = (flat_netpin.scalar_type() == at::kInt)
                           ? flat_netpin.contiguous()
                           : flat_netpin.to(at::kInt).contiguous();
  at::Tensor nps_i32 = (netpin_start.scalar_type() == at::kInt)
                           ? netpin_start.contiguous()
                           : netpin_start.to(at::kInt).contiguous();

  const float* pin_x = pp_f32.data_ptr<float>();
  const float* pin_y = pp_f32.data_ptr<float>() + num_pins;
  const int32_t* fnp = fnp_i32.data_ptr<int32_t>();
  const int32_t* nps = nps_i32.data_ptr<int32_t>();

  HostMetricGrid metric{};
  at::Tensor wh_f32, wv_f32, pref_h_t, pref_v_t;
  at::Tensor weight_map_h = weight_map_h_opt.has_value() ? weight_map_h_opt.value() : at::Tensor();
  at::Tensor weight_map_v = weight_map_v_opt.has_value() ? weight_map_v_opt.value() : at::Tensor();
  if (weight_map_h.defined() && weight_map_v.defined() &&
      weight_map_h.numel() > 0 && weight_map_h.dim() == 2 &&
      weight_map_v.dim() == 2 &&
      weight_map_h.size(0) == weight_map_v.size(0) &&
      weight_map_h.size(1) == weight_map_v.size(1) &&
      bin_size_x > 1.0e-12 && bin_size_y > 1.0e-12) {
    const int nx = static_cast<int>(weight_map_h.size(0));
    const int ny = static_cast<int>(weight_map_h.size(1));
    wh_f32 = weight_map_h.to(at::kCPU, at::kFloat).contiguous();
    wv_f32 = weight_map_v.to(at::kCPU, at::kFloat).contiguous();
    pref_h_t = at::empty({ny, nx + 1}, opts_f64);
    pref_v_t = at::empty({nx, ny + 1}, opts_f64);
    const float* wh_ptr = wh_f32.data_ptr<float>();
    const float* wv_ptr = wv_f32.data_ptr<float>();
    double* ph_ptr = pref_h_t.data_ptr<double>();
    double* pv_ptr = pref_v_t.data_ptr<double>();

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int j = 0; j < ny; ++j) {
      const size_t base_p = static_cast<size_t>(j) * (nx + 1);
      ph_ptr[base_p] = 0.0;
      double acc = 0.0;
      for (int i = 0; i < nx; ++i) {
        double w = static_cast<double>(wh_ptr[static_cast<size_t>(i) * ny + j]);
        if (!(w >= 1.0)) w = 1.0;
        acc += w;
        ph_ptr[base_p + i + 1] = acc;
      }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < nx; ++i) {
      const size_t base_p = static_cast<size_t>(i) * (ny + 1);
      pv_ptr[base_p] = 0.0;
      double acc = 0.0;
      for (int j = 0; j < ny; ++j) {
        double w = static_cast<double>(wv_ptr[static_cast<size_t>(i) * ny + j]);
        if (!(w >= 1.0)) w = 1.0;
        acc += w;
        pv_ptr[base_p + j + 1] = acc;
      }
    }

    metric.enabled = true;
    metric.w_h = wh_ptr;
    metric.w_v = wv_ptr;
    metric.pref_h = ph_ptr;
    metric.pref_v = pv_ptr;
    metric.nx = nx;
    metric.ny = ny;
    metric.xl = xl;
    metric.yl = yl;
    metric.dx = bin_size_x;
    metric.dy = bin_size_y;
    metric.inv_dx = 1.0 / bin_size_x;
    metric.inv_dy = 1.0 / bin_size_y;
  }

  std::vector<int32_t> tmp_st_offset(num_nets + 1, 0);
  for (int n = 0; n < num_nets; ++n) {
    const int deg = nps[n + 1] - nps[n];
    const int cap = (deg < 3 || (ignore_net_degree > 0 && deg >= ignore_net_degree) || deg > kMaxSmallDeg)
                        ? 0
                        : std::min(deg - 2, 24);
    tmp_st_offset[n + 1] = tmp_st_offset[n] + cap;
  }
  const int max_tmp_st = std::max(tmp_st_offset[num_nets], 1);

  std::vector<int32_t> actual_st_cnt(std::max(num_nets, 1), 0);
  std::vector<int32_t> actual_vtx_cnt(std::max(num_nets, 1), 0);
  std::vector<int32_t> pin_local_fa(std::max(num_netpins, 1), -1);
  std::vector<int32_t> pin_local_topo(std::max(num_netpins, 1), 0);
  std::vector<float> tmp_st_x(max_tmp_st, 0.0f);
  std::vector<float> tmp_st_y(max_tmp_st, 0.0f);
  std::vector<int32_t> tmp_st_rx(max_tmp_st, 0);
  std::vector<int32_t> tmp_st_ry(max_tmp_st, 0);
  std::vector<int32_t> tmp_st_local_fa(max_tmp_st, -1);
  std::vector<int32_t> tmp_st_topo(max_tmp_st, 0);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
  for (int n = 0; n < num_nets; ++n) {
    const int p_start = nps[n];
    const int p_end = nps[n + 1];
    const int deg = p_end - p_start;

    if (deg <= 0) {
      actual_st_cnt[n] = 0;
      actual_vtx_cnt[n] = 0;
      continue;
    }

    if (deg == 1 || (ignore_net_degree > 0 && deg >= ignore_net_degree)) {
      actual_st_cnt[n] = 0;
      actual_vtx_cnt[n] = deg;
      for (int i = 0; i < deg; ++i) {
        pin_local_fa[p_start + i] = -1;
        pin_local_topo[p_start + i] = i;
      }
      continue;
    }

    if (deg == 2) {
      actual_st_cnt[n] = 0;
      actual_vtx_cnt[n] = 2;
      pin_local_fa[p_start + 0] = -1;
      pin_local_fa[p_start + 1] = 0;
      pin_local_topo[p_start + 0] = 0;
      pin_local_topo[p_start + 1] = 1;
      continue;
    }

    if (deg == 3) {
      int gp[3];
      float px[3], py[3];
      for (int i = 0; i < 3; ++i) {
        gp[i] = fnp[p_start + i];
        px[i] = pin_x[gp[i]];
        py[i] = pin_y[gp[i]];
      }
      float best_cost = 1.0e30f;
      int best_a = 0, best_b = 0;
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          const float sx = px[a];
          const float sy = py[b];
          const float c = metric.dist(px[0], py[0], sx, sy) +
                          metric.dist(px[1], py[1], sx, sy) +
                          metric.dist(px[2], py[2], sx, sy);
          if (c < best_cost) {
            best_cost = c;
            best_a = a;
            best_b = b;
          }
        }
      }
      const float sx = px[best_a];
      const float sy = py[best_b];
      int coinc = -1;
      for (int i = 0; i < 3; ++i) {
        if (std::fabs(px[i] - sx) < 1.0e-4f && std::fabs(py[i] - sy) < 1.0e-4f) {
          coinc = i;
          break;
        }
      }
      if (coinc >= 0) {
        actual_st_cnt[n] = 0;
        actual_vtx_cnt[n] = 3;
        pin_local_fa[p_start + coinc] = -1;
        pin_local_topo[p_start + 0] = coinc;
        int t_pos = 1;
        for (int i = 0; i < 3; ++i) {
          if (i != coinc) {
            pin_local_fa[p_start + i] = coinc;
            pin_local_topo[p_start + t_pos++] = i;
          }
        }
      } else {
        const int st_off = tmp_st_offset[n];
        actual_st_cnt[n] = 1;
        actual_vtx_cnt[n] = 4;
        tmp_st_x[st_off] = sx;
        tmp_st_y[st_off] = sy;
        tmp_st_rx[st_off] = gp[best_a];
        tmp_st_ry[st_off] = gp[best_b];
        pin_local_fa[p_start + 0] = -1;
        tmp_st_local_fa[st_off] = 0;
        pin_local_fa[p_start + 1] = 3;
        pin_local_fa[p_start + 2] = 3;
        pin_local_topo[p_start + 0] = 0;
        pin_local_topo[p_start + 1] = 3;
        pin_local_topo[p_start + 2] = 1;
        tmp_st_topo[st_off] = 2;
      }
      continue;
    }

    if (deg > kMaxSmallDeg) {
      constexpr int kMaxPrimRmstDeg = 2048;
      actual_st_cnt[n] = 0;
      actual_vtx_cnt[n] = deg;
      std::vector<float> px_local(deg);
      std::vector<float> py_local(deg);
      for (int i = 0; i < deg; ++i) {
        const int gp = fnp[p_start + i];
        px_local[i] = pin_x[gp];
        py_local[i] = pin_y[gp];
      }

      if (deg > kMaxPrimRmstDeg) {
        // O(deg log deg) deterministic Morton-ordered sliding-window spanning tree
        // rooted at pin 0 to avoid O(deg^2) Prim's blowup on unignored ultra-HFNs.
        float min_x = px_local[0], max_x = px_local[0];
        float min_y = py_local[0], max_y = py_local[0];
        for (int i = 1; i < deg; ++i) {
          min_x = std::min(min_x, px_local[i]);
          max_x = std::max(max_x, px_local[i]);
          min_y = std::min(min_y, py_local[i]);
          max_y = std::max(max_y, py_local[i]);
        }
        const double inv_dx = (max_x > min_x) ? (65535.0 / static_cast<double>(max_x - min_x)) : 0.0;
        const double inv_dy = (max_y > min_y) ? (65535.0 / static_cast<double>(max_y - min_y)) : 0.0;
        auto split_bits = [](uint32_t v) -> uint32_t {
          v &= 0xFFFFu;
          v = (v | (v << 8)) & 0x00FF00FFu;
          v = (v | (v << 4)) & 0x0F0F0F0Fu;
          v = (v | (v << 2)) & 0x33333333u;
          v = (v | (v << 1)) & 0x55555555u;
          return v;
        };
        std::vector<uint32_t> morton(deg, 0u);
        std::vector<int32_t> order(deg);
        for (int i = 0; i < deg; ++i) {
          const uint32_t qx = static_cast<uint32_t>(
              std::clamp(static_cast<double>(px_local[i] - min_x) * inv_dx, 0.0, 65535.0));
          const uint32_t qy = static_cast<uint32_t>(
              std::clamp(static_cast<double>(py_local[i] - min_y) * inv_dy, 0.0, 65535.0));
          morton[i] = split_bits(qx) | (split_bits(qy) << 1);
          order[i] = i;
        }
        std::sort(order.begin() + 1, order.end(), [&](int32_t a, int32_t b) {
          if (morton[a] != morton[b]) return morton[a] < morton[b];
          return a < b;
        });

        constexpr int kMortonWindow = 16;
        pin_local_fa[p_start + 0] = -1;
        pin_local_topo[p_start + 0] = 0;
        for (int step = 1; step < deg; ++step) {
          const int32_t u = order[step];
          const float ux = px_local[u];
          const float uy = py_local[u];
          int32_t best_p = 0;
          float best_d = metric.dist(px_local[0], py_local[0], ux, uy);
          const int j_beg = std::max(1, step - kMortonWindow);
          for (int j = j_beg; j < step; ++j) {
            const int32_t cand = order[j];
            const float d = metric.dist(px_local[cand], py_local[cand], ux, uy);
            if (d < best_d || (d == best_d && cand < best_p)) {
              best_d = d;
              best_p = cand;
            }
          }
          pin_local_fa[p_start + u] = best_p;
          pin_local_topo[p_start + step] = u;
        }
        continue;
      }

      // Exact deterministic Prim's RMST matching buildLargeNetPrimRmstBlockKernel
      std::vector<float> min_dist(deg, 0.0f);
      std::vector<int32_t> best_from(deg, 0);
      std::vector<uint8_t> in_tree(deg, 0);
      in_tree[0] = 1;
      best_from[0] = -1;
      pin_local_fa[p_start + 0] = -1;
      pin_local_topo[p_start + 0] = 0;
      const float x0 = px_local[0];
      const float y0 = py_local[0];
      for (int i = 1; i < deg; ++i) {
        min_dist[i] = metric.dist(x0, y0, px_local[i], py_local[i]);
        best_from[i] = 0;
      }
      for (int step = 1; step < deg; ++step) {
        float best_val = 1.0e30f;
        int32_t u = -1;
        for (int i = 1; i < deg; ++i) {
          if (!in_tree[i]) {
            const float d = min_dist[i];
            if (u < 0 || d < best_val || (d == best_val && i < u)) {
              best_val = d;
              u = i;
            }
          }
        }
        if (u < 0) {
          for (int i = 1; i < deg; ++i) {
            if (!in_tree[i]) { u = i; break; }
          }
        }
        if (u < 0) break;
        in_tree[u] = 1;
        pin_local_fa[p_start + u] = best_from[u];
        pin_local_topo[p_start + step] = u;
        const float ux = px_local[u];
        const float uy = py_local[u];
        for (int i = 1; i < deg; ++i) {
          if (!in_tree[i]) {
            const float d = metric.dist(ux, uy, px_local[i], py_local[i]);
            const float cur = min_dist[i];
            if (d < cur || (d == cur && u < best_from[i])) {
              min_dist[i] = d;
              best_from[i] = u;
            }
          }
        }
      }
      continue;
    }

    // 4 <= deg <= kMaxSmallDeg: Prim RMST + Greedy Steiner Gain Refinement
    constexpr int kMaxVtx = kMaxSmallDeg + 24;
    constexpr int kMaxEdges = kMaxSmallDeg + 24;
    float vx[kMaxVtx];
    float vy[kMaxVtx];
    int32_t vrx[kMaxVtx];
    int32_t vry[kMaxVtx];

    for (int i = 0; i < deg; ++i) {
      const int gp = fnp[p_start + i];
      vx[i] = pin_x[gp];
      vy[i] = pin_y[gp];
      vrx[i] = gp;
      vry[i] = gp;
    }

    bool in_tree[kMaxSmallDeg];
    float min_d[kMaxSmallDeg];
    int16_t near_v[kMaxSmallDeg];
    in_tree[0] = true;
    for (int i = 1; i < deg; ++i) {
      in_tree[i] = false;
      min_d[i] = metric.dist(vx[0], vy[0], vx[i], vy[i]);
      near_v[i] = 0;
    }

    int16_t eu[kMaxEdges];
    int16_t ev[kMaxEdges];
    int num_e = 0;

    for (int step = 1; step < deg; ++step) {
      int best_u = -1;
      float best_val = 1.0e30f;
      for (int i = 1; i < deg; ++i) {
        if (!in_tree[i] && min_d[i] < best_val) {
          best_val = min_d[i];
          best_u = i;
        }
      }
      if (best_u < 0) break;
      in_tree[best_u] = true;
      eu[num_e] = near_v[best_u];
      ev[num_e] = static_cast<int16_t>(best_u);
      ++num_e;

      for (int i = 1; i < deg; ++i) {
        if (!in_tree[i]) {
          const float d = metric.dist(vx[best_u], vy[best_u], vx[i], vy[i]);
          if (d < min_d[i]) {
            min_d[i] = d;
            near_v[i] = static_cast<int16_t>(best_u);
          }
        }
      }
    }

    const int max_st = std::min(deg - 2, 24);
    int num_st = 0;
    int total_local_v = deg;

    for (int iter = 0; iter < max_st; ++iter) {
      float best_gain = 1.0e-4f;
      int best_e1 = -1, best_e2 = -1;
      int best_center = -1, best_n1 = -1, best_n2 = -1;
      float best_mx = 0.0f, best_my = 0.0f;
      int best_mrx = 0, best_mry = 0;

      for (int e1 = 0; e1 < num_e; ++e1) {
        for (int e2 = e1 + 1; e2 < num_e; ++e2) {
          int u = -1, v = -1, w = -1;
          if (eu[e1] == eu[e2]) {
            u = eu[e1]; v = ev[e1]; w = ev[e2];
          } else if (eu[e1] == ev[e2]) {
            u = eu[e1]; v = ev[e1]; w = eu[e2];
          } else if (ev[e1] == eu[e2]) {
            u = ev[e1]; v = eu[e1]; w = ev[e2];
          } else if (ev[e1] == ev[e2]) {
            u = ev[e1]; v = eu[e1]; w = eu[e2];
          } else {
            continue;
          }
          float mx, my;
          int mrx, mry;
          median3WithIdxHost(vx[u], vrx[u], vx[v], vrx[v], vx[w], vrx[w], mx, mrx);
          median3WithIdxHost(vy[u], vry[u], vy[v], vry[v], vy[w], vry[w], my, mry);

          if (std::fabs(mx - vx[u]) < 1.0e-4f && std::fabs(my - vy[u]) < 1.0e-4f) continue;
          const float old_c = metric.dist(vx[u], vy[u], vx[v], vy[v]) +
                              metric.dist(vx[u], vy[u], vx[w], vy[w]);
          const float new_c = metric.dist(vx[u], vy[u], mx, my) +
                              metric.dist(vx[v], vy[v], mx, my) +
                              metric.dist(vx[w], vy[w], mx, my);
          const float gain = old_c - new_c;
          if (gain > best_gain) {
            best_gain = gain;
            best_e1 = e1;
            best_e2 = e2;
            best_center = u;
            best_n1 = v;
            best_n2 = w;
            best_mx = mx;
            best_my = my;
            best_mrx = mrx;
            best_mry = mry;
          }
        }
      }

      if (best_e1 < 0) break;

      if (std::fabs(best_mx - vx[best_n1]) < 1.0e-4f && std::fabs(best_my - vy[best_n1]) < 1.0e-4f) {
        eu[best_e2] = static_cast<int16_t>(best_n1);
        ev[best_e2] = static_cast<int16_t>(best_n2);
      } else if (std::fabs(best_mx - vx[best_n2]) < 1.0e-4f && std::fabs(best_my - vy[best_n2]) < 1.0e-4f) {
        eu[best_e1] = static_cast<int16_t>(best_n2);
        ev[best_e1] = static_cast<int16_t>(best_n1);
      } else if (num_e + 1 < kMaxEdges && total_local_v < kMaxVtx) {
        const int s = total_local_v++;
        ++num_st;
        vx[s] = best_mx;
        vy[s] = best_my;
        vrx[s] = best_mrx;
        vry[s] = best_mry;

        eu[best_e1] = static_cast<int16_t>(best_center);
        ev[best_e1] = static_cast<int16_t>(s);
        eu[best_e2] = static_cast<int16_t>(s);
        ev[best_e2] = static_cast<int16_t>(best_n1);
        eu[num_e] = static_cast<int16_t>(s);
        ev[num_e] = static_cast<int16_t>(best_n2);
        ++num_e;
      } else {
        break;
      }
    }

    int16_t fa[kMaxVtx];
    int16_t bfs_q[kMaxVtx];
    bool visited[kMaxVtx];
    for (int i = 0; i < total_local_v; ++i) {
      fa[i] = -1;
      visited[i] = false;
    }
    visited[0] = true;
    bfs_q[0] = 0;
    int q_head = 0, q_tail = 1;
    while (q_head < q_tail) {
      const int u = bfs_q[q_head++];
      for (int e = 0; e < num_e; ++e) {
        int nb = -1;
        if (eu[e] == u) nb = ev[e];
        else if (ev[e] == u) nb = eu[e];
        if (nb >= 0 && !visited[nb]) {
          visited[nb] = true;
          fa[nb] = static_cast<int16_t>(u);
          bfs_q[q_tail++] = static_cast<int16_t>(nb);
        }
      }
    }
    for (int i = 0; i < total_local_v; ++i) {
      if (!visited[i]) {
        fa[i] = 0;
        bfs_q[q_tail++] = static_cast<int16_t>(i);
      }
    }

    actual_st_cnt[n] = num_st;
    actual_vtx_cnt[n] = total_local_v;
    for (int i = 0; i < deg; ++i) {
      pin_local_fa[p_start + i] = fa[i];
      pin_local_topo[p_start + i] = bfs_q[i];
    }
    const int st_off = tmp_st_offset[n];
    for (int s = 0; s < num_st; ++s) {
      const int loc_v = deg + s;
      tmp_st_x[st_off + s] = vx[loc_v];
      tmp_st_y[st_off + s] = vy[loc_v];
      tmp_st_rx[st_off + s] = vrx[loc_v];
      tmp_st_ry[st_off + s] = vry[loc_v];
      tmp_st_local_fa[st_off + s] = fa[loc_v];
      tmp_st_topo[st_off + s] = bfs_q[loc_v];
    }
  }

  auto net_steiner_start = at::full({num_nets + 1}, num_pins, opts_i32);
  auto net_topo_start = at::zeros({num_nets + 1}, opts_i32);
  int32_t* nss_ptr = net_steiner_start.data_ptr<int32_t>();
  int32_t* nts_ptr = net_topo_start.data_ptr<int32_t>();
  for (int n = 0; n < num_nets; ++n) {
    nss_ptr[n + 1] = nss_ptr[n] + actual_st_cnt[n];
    nts_ptr[n + 1] = nts_ptr[n] + actual_vtx_cnt[n];
  }
  auto net_vertex_start = net_topo_start.clone();

  const int total_vtx = nss_ptr[num_nets];
  const int total_topo = nts_ptr[num_nets];

  auto newx_f32 = at::zeros({total_vtx}, opts_f32);
  auto newy_f32 = at::zeros({total_vtx}, opts_f32);
  auto relate_x = at::zeros({total_vtx}, opts_i32);
  auto relate_y = at::zeros({total_vtx}, opts_i32);
  auto vtx_fa = at::full({total_vtx}, -1, opts_i32);
  auto vtx_net_id = at::full({total_vtx}, -1, opts_i32);
  auto net_flat_topo_idx = at::zeros({std::max(total_topo, 0)}, opts_i32);
  std::vector<int32_t> out_deg(total_vtx, 0);

  float* nx_ptr = newx_f32.data_ptr<float>();
  float* ny_ptr = newy_f32.data_ptr<float>();
  int32_t* rx_ptr = relate_x.data_ptr<int32_t>();
  int32_t* ry_ptr = relate_y.data_ptr<int32_t>();
  int32_t* vfa_ptr = vtx_fa.data_ptr<int32_t>();
  int32_t* vnid_ptr = vtx_net_id.data_ptr<int32_t>();
  int32_t* nft_ptr = net_flat_topo_idx.data_ptr<int32_t>();

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int p = 0; p < num_pins; ++p) {
    nx_ptr[p] = pin_x[p];
    ny_ptr[p] = pin_y[p];
    rx_ptr[p] = p;
    ry_ptr[p] = p;
  }

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int n = 0; n < num_nets; ++n) {
    const int p_start = nps[n];
    const int deg = nps[n + 1] - p_start;
    const int st_global_start = nss_ptr[n];
    const int num_st = nss_ptr[n + 1] - st_global_start;
    const int topo_start = nts_ptr[n];
    const int tmp_off = tmp_st_offset[n];

    auto loc2glob = [&](int loc) -> int32_t {
      if (loc < 0) return -1;
      if (loc < deg) return fnp[p_start + loc];
      return st_global_start + (loc - deg);
    };

    for (int i = 0; i < deg; ++i) {
      const int gp = fnp[p_start + i];
      const int32_t g_fa = loc2glob(pin_local_fa[p_start + i]);
      vfa_ptr[gp] = g_fa;
      vnid_ptr[gp] = n;
      if (g_fa >= 0) atomicFetchAddInt(&out_deg[g_fa], 1);
      nft_ptr[topo_start + i] = loc2glob(pin_local_topo[p_start + i]);
    }

    for (int s = 0; s < num_st; ++s) {
      const int gv = st_global_start + s;
      nx_ptr[gv] = tmp_st_x[tmp_off + s];
      ny_ptr[gv] = tmp_st_y[tmp_off + s];
      rx_ptr[gv] = tmp_st_rx[tmp_off + s];
      ry_ptr[gv] = tmp_st_ry[tmp_off + s];
      const int32_t g_fa = loc2glob(tmp_st_local_fa[tmp_off + s]);
      vfa_ptr[gv] = g_fa;
      vnid_ptr[gv] = n;
      if (g_fa >= 0) atomicFetchAddInt(&out_deg[g_fa], 1);
      nft_ptr[topo_start + deg + s] = loc2glob(tmp_st_topo[tmp_off + s]);
    }
  }

  auto flat_vtx_to_start = at::zeros({total_vtx + 1}, opts_i32);
  int32_t* fts_ptr = flat_vtx_to_start.data_ptr<int32_t>();
  for (int v = 0; v < total_vtx; ++v) {
    fts_ptr[v + 1] = fts_ptr[v] + out_deg[v];
  }
  const int num_edges = fts_ptr[total_vtx];

  auto flat_vtx_from = at::empty({num_edges}, opts_i32);
  auto flat_vtx_to = at::empty({num_edges}, opts_i32);
  auto edge_net_id = at::empty({num_edges}, opts_i32);
  auto vtx_tree_deg = at::zeros({total_vtx}, opts_i32);

  if (total_vtx > 0 && num_edges > 0) {
    std::vector<int32_t> write_cursor(fts_ptr, fts_ptr + total_vtx);
    int32_t* ff_ptr = flat_vtx_from.data_ptr<int32_t>();
    int32_t* ft_ptr = flat_vtx_to.data_ptr<int32_t>();
    int32_t* en_ptr = edge_net_id.data_ptr<int32_t>();
    int32_t* vd_ptr = vtx_tree_deg.data_ptr<int32_t>();

    for (int v = 0; v < total_vtx; ++v) {
      const int32_t fa = vfa_ptr[v];
      if (fa >= 0) {
        const int32_t pos = write_cursor[fa]++;
        ff_ptr[pos] = fa;
        ft_ptr[pos] = v;
        en_ptr[pos] = vnid_ptr[v];
        ++vd_ptr[fa];
        ++vd_ptr[v];
      }
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int u = 0; u < total_vtx; ++u) {
      const int beg = fts_ptr[u];
      const int end = fts_ptr[u + 1];
      if (end - beg > 1) {
        std::sort(ft_ptr + beg, ft_ptr + end);
      }
    }
  }

  at::Tensor newx = (orig_dtype == at::kFloat) ? newx_f32 : newx_f32.to(orig_dtype).contiguous();
  at::Tensor newy = (orig_dtype == at::kFloat) ? newy_f32 : newy_f32.to(orig_dtype).contiguous();

  return {
      newx,
      newy,
      relate_x,
      relate_y,
      net_vertex_start,
      net_steiner_start,
      vtx_fa,
      flat_vtx_to,
      flat_vtx_from,
      flat_vtx_to_start,
      net_flat_topo_idx,
      net_topo_start,
      edge_net_id,
      vtx_tree_deg,
  };
}

at::Tensor compute_mov_obs_3d_exact_cpu(
    at::Tensor node_pos,
    double scale_factor,
    double shift_x,
    double shift_y,
    at::Tensor mov_obs_node_ids,
    at::Tensor mov_obs_layer,
    at::Tensor mov_obs_rel_box_dbu,
    at::Tensor tracks_flat,
    at::Tensor track_layer_offsets,
    at::Tensor grid_track_starts,
    at::Tensor grid_track_ends,
    at::Tensor centers_x,
    at::Tensor centers_y,
    int die_xl,
    int die_yl,
    int die_xh,
    int die_yh,
    int num_layers,
    int route_xsize,
    int route_ysize,
    at::Tensor layer_is_h) {
  TORCH_CHECK(!node_pos.is_cuda(), "compute_mov_obs_3d_exact_cpu: node_pos must be a CPU tensor");
  auto opts_f32 = at::TensorOptions().dtype(at::kFloat).device(at::kCPU);

  const int L = std::max(num_layers, 1);
  const int X = std::max(route_xsize, 1);
  const int Y = std::max(route_ysize, 1);
  auto mov_obs_3d = at::zeros({L, X, Y}, opts_f32);

  const int num_mov_rects = mov_obs_node_ids.defined() ? static_cast<int>(mov_obs_node_ids.numel()) : 0;
  const int total_tracks = tracks_flat.defined() ? static_cast<int>(tracks_flat.numel()) : 0;
  if (num_mov_rects <= 0 || total_tracks <= 0 || !node_pos.defined() || node_pos.numel() <= 0) {
    return mov_obs_3d;
  }

  auto h_cpu = layer_is_h.to(at::kCPU, at::kByte).contiguous();
  std::vector<uint8_t> h_vec(h_cpu.data_ptr<uint8_t>(),
                             h_cpu.data_ptr<uint8_t>() + h_cpu.numel());
  Grid3DMeta g = makeGrid3DMetaHost(L, X, Y, 0.0, 0.0, 1.0, 1.0, true, h_vec);

  const int num_nodes = static_cast<int>(node_pos.numel() / 2);
  at::Tensor np = node_pos.to(at::kCPU, at::kFloat).contiguous();
  at::Tensor nids = mov_obs_node_ids.to(at::kCPU, at::kInt).contiguous();
  at::Tensor lyrs = mov_obs_layer.to(at::kCPU, at::kInt).contiguous();
  at::Tensor rbox = mov_obs_rel_box_dbu.to(at::kCPU, at::kInt).contiguous();
  at::Tensor tflat = tracks_flat.to(at::kCPU, at::kInt).contiguous();
  at::Tensor toff = track_layer_offsets.to(at::kCPU, at::kInt).contiguous();
  at::Tensor gts = grid_track_starts.to(at::kCPU, at::kInt).contiguous();
  at::Tensor gte = grid_track_ends.to(at::kCPU, at::kInt).contiguous();
  at::Tensor cx = centers_x.to(at::kCPU, at::kInt).contiguous();
  at::Tensor cy = centers_y.to(at::kCPU, at::kInt).contiguous();

  const float* node_x = np.data_ptr<float>();
  const float* node_y = np.data_ptr<float>() + num_nodes;
  const int32_t* nids_p = nids.data_ptr<int32_t>();
  const int32_t* lyrs_p = lyrs.data_ptr<int32_t>();
  const int32_t* rbox_p = rbox.data_ptr<int32_t>();
  const int32_t* tflat_p = tflat.data_ptr<int32_t>();
  const int32_t* toff_p = toff.data_ptr<int32_t>();
  const int32_t* gts_p = gts.data_ptr<int32_t>();
  const int32_t* gte_p = gte.data_ptr<int32_t>();
  const int32_t* cx_p = cx.data_ptr<int32_t>();
  const int32_t* cy_p = cy.data_ptr<int32_t>();

  const int max_grid = static_cast<int>(gts.size(1));
  const int words_per_track = (std::max(X, Y) + 31) / 32;
  std::vector<uint32_t> track_bits(static_cast<size_t>(total_tracks) * words_per_track, 0u);
  const double inv_scale = 1.0 / std::max(scale_factor, 1.0e-12);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int m = 0; m < num_mov_rects; ++m) {
    const int nid = nids_p[m];
    const int l = lyrs_p[m];
    if (nid < 0 || nid >= num_nodes || l < 1 || l >= g.L) continue;

    const int t_base = toff_p[l];
    const int t_end = toff_p[l + 1];
    if (t_end <= t_base) continue;

    const int ix_dbu = static_cast<int>(std::llround(static_cast<double>(node_x[nid]) * inv_scale + shift_x));
    const int iy_dbu = static_cast<int>(std::llround(static_cast<double>(node_y[nid]) * inv_scale + shift_y));

    const int bx0 = ix_dbu + rbox_p[4 * m + 0];
    const int by0 = iy_dbu + rbox_p[4 * m + 1];
    const int bx1 = ix_dbu + rbox_p[4 * m + 2];
    const int by1 = iy_dbu + rbox_p[4 * m + 3];
    if (bx1 <= die_xl || by1 <= die_yl || bx0 >= die_xh || by0 >= die_yh) continue;

    const bool is_h = (g.layer_is_h[l] != 0);
    const int inner_size = is_h ? g.X : g.Y;
    if (inner_size <= 1) continue;

    const int c_lo = is_h ? by0 : bx0;
    const int c_hi = is_h ? by1 : bx1;
    const int a_lo = is_h ? bx0 : by0;
    const int a_hi = is_h ? bx1 : by1;

    int t_lo = lowerBoundIntHost(tflat_p, t_base, t_end, c_lo);
    int t_hi = upperBoundIntHost(tflat_p, t_base, t_end, c_hi) - 1;
    if (t_lo > t_hi || t_lo >= t_end || t_hi < t_base) continue;
    t_lo = std::max(t_lo, t_base);
    t_hi = std::min(t_hi, t_end - 1);

    const int32_t* centers_along = is_h ? cx_p : cy_p;
    int j_lo = upperBoundIntHost(centers_along + 1, 0, inner_size - 1, a_lo);
    int j_hi = lowerBoundIntHost(centers_along, 0, inner_size - 1, a_hi) - 1;
    if (j_lo > j_hi) continue;
    j_lo = std::max(j_lo, 0);
    j_hi = std::min(j_hi, inner_size - 2);
    if (j_lo > j_hi) continue;

    const int w_lo = j_lo >> 5;
    const int w_hi = j_hi >> 5;
    for (int t = t_lo; t <= t_hi; ++t) {
      uint32_t* row = track_bits.data() + static_cast<size_t>(t) * words_per_track;
      for (int w = w_lo; w <= w_hi; ++w) {
        const int b0 = (w == w_lo) ? (j_lo & 31) : 0;
        const int b1 = (w == w_hi) ? (j_hi & 31) : 31;
        const uint32_t width_bits = static_cast<uint32_t>(b1 - b0 + 1);
        const uint32_t mask = (width_bits >= 32u) ? 0xffffffffu : (((1u << width_bits) - 1u) << b0);
        atomicOrU32(&row[w], mask);
      }
    }
  }

  float* out_ptr = mov_obs_3d.data_ptr<float>();
  const size_t plane = static_cast<size_t>(g.X) * g.Y;
  const size_t tot = static_cast<size_t>(g.L) * plane;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t idx_s = 0; idx_s < static_cast<int64_t>(tot); ++idx_s) {
    const size_t idx = static_cast<size_t>(idx_s);
    const int l = static_cast<int>(idx / plane);
    if (l < 1) continue;
    const int rem = static_cast<int>(idx % plane);
    const int x = rem / g.Y;
    const int y = rem % g.Y;
    const bool is_h = (g.layer_is_h[l] != 0);
    const int i = is_h ? y : x;
    const int j = is_h ? x : y;
    const int inner_size = is_h ? g.X : g.Y;
    if (j >= inner_size - 1) continue;

    const int t0 = gts_p[l * max_grid + i];
    const int t1 = gte_p[l * max_grid + i];
    if (t1 <= t0) continue;

    const int w = j >> 5;
    const uint32_t bit = 1u << (j & 31);
    int n_blocked = 0;
    for (int t = t0; t < t1; ++t) {
      if (track_bits[static_cast<size_t>(t) * words_per_track + w] & bit) {
        ++n_blocked;
      }
    }
    if (n_blocked > 0) {
      out_ptr[idx] = static_cast<float>(n_blocked);
    }
  }

  return mov_obs_3d;
}

std::vector<at::Tensor> run_gear1_dgr_cpu(
    at::Tensor pin_pos,
    at::Tensor node_pos,
    at::Tensor node_size_x,
    at::Tensor node_size_y,
    at::Tensor mov_macro_mask,
    at::Tensor newx,
    at::Tensor newy,
    at::Tensor flat_from,
    at::Tensor flat_to,
    at::Tensor vtx_tree_deg,
    at::Tensor cap_3d,
    at::Tensor fix_obs_3d,
    at::Tensor layer_is_h,
    double xl,
    double yl,
    double gcell_w,
    double gcell_h,
    bool skip_m1_route,
    int dgr_iters,
    double dgr_temp,
    double unit_via_cost,
    c10::optional<at::Tensor> precomputed_mov_obs_opt) {
  TORCH_CHECK(!cap_3d.is_cuda() && cap_3d.dim() == 3,
              "run_gear1_dgr_cpu: cap_3d must be a 3D CPU tensor");
  auto opts_f32 = at::TensorOptions().dtype(at::kFloat).device(at::kCPU);
  auto opts_i32 = at::TensorOptions().dtype(at::kInt).device(at::kCPU);

  const int L = static_cast<int>(cap_3d.size(0));
  const int X = static_cast<int>(cap_3d.size(1));
  const int Y = static_cast<int>(cap_3d.size(2));
  const size_t tot = static_cast<size_t>(L) * X * Y;

  auto h_cpu = layer_is_h.to(at::kCPU, at::kByte).contiguous();
  std::vector<uint8_t> h_vec(h_cpu.data_ptr<uint8_t>(),
                             h_cpu.data_ptr<uint8_t>() + h_cpu.numel());
  Grid3DMeta g = makeGrid3DMetaHost(L, X, Y, xl, yl, gcell_w, gcell_h, skip_m1_route, h_vec);

  at::Tensor cap_f = cap_3d.to(at::kCPU, at::kFloat).contiguous();
  at::Tensor fix_f = fix_obs_3d.to(at::kCPU, at::kFloat).contiguous();

  const bool has_pre_mov =
      precomputed_mov_obs_opt.has_value() && precomputed_mov_obs_opt.value().defined() &&
      precomputed_mov_obs_opt.value().numel() == static_cast<int64_t>(tot);
  auto mov_obs_3d = has_pre_mov
                        ? precomputed_mov_obs_opt.value().to(at::kCPU, at::kFloat).contiguous()
                        : at::zeros({L, X, Y}, opts_f32);
  auto base_via_cnt_3d = at::zeros({L, X, Y}, opts_f32);
  auto via_cnt_3d = at::zeros({L, X, Y}, opts_f32);
  auto raw_wire_dmd_3d = at::zeros({L, X, Y}, opts_f32);

  const int num_pins = pin_pos.defined() ? static_cast<int>(pin_pos.numel() / 2) : 0;
  if (!has_pre_mov && node_pos.defined() && mov_macro_mask.defined() &&
      mov_macro_mask.numel() > 0 && node_pos.numel() > 0) {
    const int num_nodes = static_cast<int>(node_pos.numel() / 2);
    const int num_mov = static_cast<int>(mov_macro_mask.numel());
    at::Tensor np = node_pos.to(at::kCPU, at::kFloat).contiguous();
    at::Tensor nsx = node_size_x.to(at::kCPU, at::kFloat).contiguous();
    at::Tensor nsy = node_size_y.to(at::kCPU, at::kFloat).contiguous();
    at::Tensor mm = mov_macro_mask.to(at::kCPU, at::kByte).contiguous();
    stampMovableMacrosCpu(
        np.data_ptr<float>(), np.data_ptr<float>() + num_nodes,
        nsx.data_ptr<float>(), nsy.data_ptr<float>(),
        mm.data_ptr<uint8_t>(), num_mov, g,
        cap_f.data_ptr<float>(), mov_obs_3d.data_ptr<float>());
  }
  via_cnt_3d.copy_(base_via_cnt_3d);

  const int num_edges = static_cast<int>(flat_from.numel());
  auto soft_weights = at::zeros({num_edges, 2}, opts_f32);
  auto l_dirs = at::zeros({num_edges}, opts_i32);
  if (num_edges == 0) {
    auto via_dmd_3d = at::zeros({L, X, Y}, opts_f32);
    finalizeViaDemandCpu(via_cnt_3d.data_ptr<float>(), tot, via_dmd_3d.data_ptr<float>());
    return {soft_weights, l_dirs, raw_wire_dmd_3d, via_dmd_3d, mov_obs_3d};
  }

  at::Tensor nx_f = newx.to(at::kCPU, at::kFloat).contiguous();
  at::Tensor ny_f = newy.to(at::kCPU, at::kFloat).contiguous();
  at::Tensor ff_i = flat_from.to(at::kCPU, at::kInt).contiguous();
  at::Tensor ft_i = flat_to.to(at::kCPU, at::kInt).contiguous();
  at::Tensor vd_i = vtx_tree_deg.to(at::kCPU, at::kInt).contiguous();

  std::vector<float> cost_wire_3d(tot, 0.0f);
  std::vector<float> cost_via_3d(tot, 0.0f);
  std::vector<float> pref_h(static_cast<size_t>(L) * Y * (X + 1), 0.0f);
  std::vector<float> pref_v(static_cast<size_t>(L) * X * (Y + 1), 0.0f);
  std::vector<float> pref_via(static_cast<size_t>(L + 1) * X * Y, 0.0f);
  std::vector<float> diff_h(static_cast<size_t>(L) * Y * (X + 1), 0.0f);
  std::vector<float> diff_v(static_cast<size_t>(L) * X * (Y + 1), 0.0f);
  std::vector<float> next_via_cnt(tot, 0.0f);

  const int n_iters = std::max(dgr_iters, 1);
  for (int it = 0; it < n_iters; ++it) {
    const float slope = 0.8f * static_cast<float>(1 << std::min(it, 3));
    const float ovfl_w = 4.0f + 4.0f * static_cast<float>(it);
    update3dCongestionCostsCpu(
        cap_f.data_ptr<float>(), fix_f.data_ptr<float>(), mov_obs_3d.data_ptr<float>(),
        raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(),
        g, slope, ovfl_w, static_cast<float>(unit_via_cost),
        cost_wire_3d.data(), cost_via_3d.data());
    buildPrefixes3dCpu(
        cost_wire_3d.data(), cost_via_3d.data(), g,
        pref_h.data(), pref_v.data(), pref_via.data());

    std::fill(diff_h.begin(), diff_h.end(), 0.0f);
    std::fill(diff_v.begin(), diff_v.end(), 0.0f);
    std::fill(next_via_cnt.begin(), next_via_cnt.end(), 0.0f);

    const float alpha = (it == 0) ? 1.0f : 0.5f;
    dgrSoftLStepCpu(
        nx_f.data_ptr<float>(), ny_f.data_ptr<float>(),
        ff_i.data_ptr<int32_t>(), ft_i.data_ptr<int32_t>(),
        vd_i.data_ptr<int32_t>(), num_pins, num_edges, g,
        cost_wire_3d.data(), pref_h.data(), pref_v.data(), pref_via.data(),
        static_cast<float>(dgr_temp), true, alpha,
        base_via_cnt_3d.data_ptr<float>(),
        diff_h.data(), diff_v.data(), next_via_cnt.data(),
        raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(),
        soft_weights.data_ptr<float>(), l_dirs.data_ptr<int32_t>());
  }

  auto via_dmd_3d = at::empty({L, X, Y}, opts_f32);
  finalizeViaDemandCpu(via_cnt_3d.data_ptr<float>(), tot, via_dmd_3d.data_ptr<float>());

  return {soft_weights, l_dirs, raw_wire_dmd_3d, via_dmd_3d, mov_obs_3d};
}

std::vector<at::Tensor> run_discrete_l_pattern_3d_cpu(
    at::Tensor pin_pos,
    at::Tensor node_pos,
    at::Tensor node_size_x,
    at::Tensor node_size_y,
    at::Tensor mov_macro_mask,
    at::Tensor newx,
    at::Tensor newy,
    at::Tensor flat_from,
    at::Tensor flat_to,
    at::Tensor edge_net_id,
    at::Tensor vtx_tree_deg,
    int num_nets,
    at::Tensor cap_3d,
    at::Tensor fix_obs_3d,
    at::Tensor layer_is_h,
    double xl,
    double yl,
    double gcell_w,
    double gcell_h,
    bool skip_m1_route,
    int num_batches,
    double unit_via_cost,
    c10::optional<at::Tensor> vtx_fa_opt,
    c10::optional<at::Tensor> flat_to_start_opt,
    c10::optional<at::Tensor> net_flat_topo_idx_opt,
    c10::optional<at::Tensor> net_topo_start_opt,
    c10::optional<at::Tensor> precomputed_mov_obs_opt,
    c10::optional<at::Tensor> layer_short_cost_opt) {
  TORCH_CHECK(!cap_3d.is_cuda() && cap_3d.dim() == 3,
              "run_discrete_l_pattern_3d_cpu: cap_3d must be a 3D CPU tensor");
  auto opts_f32 = at::TensorOptions().dtype(at::kFloat).device(at::kCPU);
  auto opts_f64 = at::TensorOptions().dtype(at::kDouble).device(at::kCPU);
  auto opts_i32 = at::TensorOptions().dtype(at::kInt).device(at::kCPU);

  const int L = static_cast<int>(cap_3d.size(0));
  const int X = static_cast<int>(cap_3d.size(1));
  const int Y = static_cast<int>(cap_3d.size(2));
  const size_t tot = static_cast<size_t>(L) * X * Y;

  auto h_cpu = layer_is_h.to(at::kCPU, at::kByte).contiguous();
  std::vector<uint8_t> h_vec(h_cpu.data_ptr<uint8_t>(),
                             h_cpu.data_ptr<uint8_t>() + h_cpu.numel());
  std::vector<float> sc_vec;
  if (layer_short_cost_opt.has_value() && layer_short_cost_opt.value().defined() &&
      layer_short_cost_opt.value().numel() > 0) {
    auto sc_cpu = layer_short_cost_opt.value().to(at::kCPU, at::kFloat).contiguous();
    sc_vec.assign(sc_cpu.data_ptr<float>(), sc_cpu.data_ptr<float>() + sc_cpu.numel());
  }
  Grid3DMeta g = makeGrid3DMetaHost(L, X, Y, xl, yl, gcell_w, gcell_h, skip_m1_route, h_vec, sc_vec);

  at::Tensor cap_f = cap_3d.to(at::kCPU, at::kFloat).contiguous();
  at::Tensor fix_f = fix_obs_3d.to(at::kCPU, at::kFloat).contiguous();

  const bool has_pre_mov =
      precomputed_mov_obs_opt.has_value() && precomputed_mov_obs_opt.value().defined() &&
      precomputed_mov_obs_opt.value().numel() == static_cast<int64_t>(tot);
  auto mov_obs_3d = has_pre_mov
                        ? precomputed_mov_obs_opt.value().to(at::kCPU, at::kFloat).contiguous()
                        : at::zeros({L, X, Y}, opts_f32);
  auto base_via_cnt_3d = at::zeros({L, X, Y}, opts_f32);
  auto via_cnt_3d = at::zeros({L, X, Y}, opts_f32);
  auto raw_wire_dmd_3d = at::zeros({L, X, Y}, opts_f32);

  const int num_pins = pin_pos.defined() ? static_cast<int>(pin_pos.numel() / 2) : 0;
  if (!has_pre_mov && node_pos.defined() && mov_macro_mask.defined() &&
      mov_macro_mask.numel() > 0 && node_pos.numel() > 0) {
    const int num_nodes = static_cast<int>(node_pos.numel() / 2);
    const int num_mov = static_cast<int>(mov_macro_mask.numel());
    at::Tensor np = node_pos.to(at::kCPU, at::kFloat).contiguous();
    at::Tensor nsx = node_size_x.to(at::kCPU, at::kFloat).contiguous();
    at::Tensor nsy = node_size_y.to(at::kCPU, at::kFloat).contiguous();
    at::Tensor mm = mov_macro_mask.to(at::kCPU, at::kByte).contiguous();
    stampMovableMacrosCpu(
        np.data_ptr<float>(), np.data_ptr<float>() + num_nodes,
        nsx.data_ptr<float>(), nsy.data_ptr<float>(),
        mm.data_ptr<uint8_t>(), num_mov, g,
        cap_f.data_ptr<float>(), mov_obs_3d.data_ptr<float>());
  }

  const int num_edges = static_cast<int>(flat_from.numel());
  auto l_dirs = at::full({num_edges}, kDirStraight, opts_i32);
  if (num_edges == 0) {
    auto via_dmd_3d = at::zeros({L, X, Y}, opts_f32);
    finalizeViaDemandGridCpu(base_via_cnt_3d.data_ptr<float>(), g, via_dmd_3d.data_ptr<float>());
    auto stats = at::zeros({3}, opts_f64);
    return {l_dirs, raw_wire_dmd_3d, via_dmd_3d, mov_obs_3d, stats};
  }

  at::Tensor nx_f = newx.to(at::kCPU, at::kFloat).contiguous();
  at::Tensor ny_f = newy.to(at::kCPU, at::kFloat).contiguous();
  at::Tensor ff_i = flat_from.to(at::kCPU, at::kInt).contiguous();
  at::Tensor ft_i = flat_to.to(at::kCPU, at::kInt).contiguous();
  at::Tensor en_i = edge_net_id.to(at::kCPU, at::kInt).contiguous();
  at::Tensor vd_i = vtx_tree_deg.to(at::kCPU, at::kInt).contiguous();

  std::vector<float> cost_wire_3d(tot, 0.0f);
  std::vector<float> cost_via_3d(tot, 0.0f);
  std::vector<float> pref_h(static_cast<size_t>(L) * Y * (X + 1), 0.0f);
  std::vector<float> pref_v(static_cast<size_t>(L) * X * (Y + 1), 0.0f);
  std::vector<float> pref_via(static_cast<size_t>(L + 1) * X * Y, 0.0f);
  std::vector<float> diff_h(static_cast<size_t>(L) * Y * (X + 1), 0.0f);
  std::vector<float> diff_v(static_cast<size_t>(L) * X * (Y + 1), 0.0f);

  via_cnt_3d.copy_(base_via_cnt_3d);

  std::vector<CompactRoute> routes(num_edges);
  std::memset(routes.data(), 0, static_cast<size_t>(num_edges) * sizeof(CompactRoute));
  for (int e = 0; e < num_edges; ++e) routes[e].maze_slot = -1;

  const bool use_tree_dp =
      vtx_fa_opt.has_value() && vtx_fa_opt.value().defined() &&
      flat_to_start_opt.has_value() && flat_to_start_opt.value().defined() &&
      net_flat_topo_idx_opt.has_value() && net_flat_topo_idx_opt.value().defined() &&
      net_topo_start_opt.has_value() && net_topo_start_opt.value().defined() &&
      num_nets > 0;

  if (use_tree_dp) {
    at::Tensor vfa_i = vtx_fa_opt.value().to(at::kCPU, at::kInt).contiguous();
    at::Tensor fts_i = flat_to_start_opt.value().to(at::kCPU, at::kInt).contiguous();
    at::Tensor nft_i = net_flat_topo_idx_opt.value().to(at::kCPU, at::kInt).contiguous();
    at::Tensor nts_i = net_topo_start_opt.value().to(at::kCPU, at::kInt).contiguous();

    constexpr int kNumTileColors = 4;
    constexpr int kNumOccSlots = 6;
    constexpr int kMaxBatches = 144;
    const int occ_tx = std::max((X + 3) / 4, 1);
    const int occ_ty = std::max((Y + 3) / 4, 1);
    std::vector<int32_t> tile_occ(6 * occ_tx * occ_ty, 0);
    std::vector<int32_t> net_batch_id(num_nets, -1);
    std::vector<int32_t> batch_counts(kMaxBatches, 0);

    const float* nx_p = nx_f.data_ptr<float>();
    const float* ny_p = ny_f.data_ptr<float>();
    const int32_t* nft_p = nft_i.data_ptr<int32_t>();
    const int32_t* nts_p = nts_i.data_ptr<int32_t>();

    // Deterministic stratified spatial scheduling
    for (int n = 0; n < num_nets; ++n) {
      const int t0 = nts_p[n];
      const int t1 = nts_p[n + 1];
      if (t1 - t0 <= 1) continue;
      int gx_lo = g.X, gx_hi = -1, gy_lo = g.Y, gy_hi = -1;
      for (int k = t0; k < t1; ++k) {
        const int gv = nft_p[k];
        const int gx = coordToBin(nx_p[gv], g.xl, g.inv_gw, g.X);
        const int gy = coordToBin(ny_p[gv], g.yl, g.inv_gh, g.Y);
        gx_lo = std::min(gx_lo, gx);
        gx_hi = std::max(gx_hi, gx);
        gy_lo = std::min(gy_lo, gy);
        gy_hi = std::max(gy_hi, gy);
      }
      if (gx_hi <= gx_lo && gy_hi <= gy_lo) continue;

      const int span = (gx_hi - gx_lo) + (gy_hi - gy_lo);
      int tier = 5;
      int tile_sz = 64;
      if (span <= 2) { tier = 0; tile_sz = 4; }
      else if (span <= 6) { tier = 1; tile_sz = 8; }
      else if (span <= 16) { tier = 2; tile_sz = 16; }
      else if (span <= 40) { tier = 3; tile_sz = 32; }
      else if (span <= 96) { tier = 4; tile_sz = 48; }

      const int cx = (gx_lo + gx_hi) >> 1;
      const int cy = (gy_lo + gy_hi) >> 1;
      const int tx = std::min(cx / tile_sz, occ_tx - 1);
      const int ty = std::min(cy / tile_sz, occ_ty - 1);
      const int color = ((tx & 1) << 1) | (ty & 1);
      const int occ_idx = (tier * occ_tx + tx) * occ_ty + ty;
      const int occ = tile_occ[occ_idx]++;
      const int slot = occ % kNumOccSlots;
      const int bid = (tier * kNumTileColors + color) * kNumOccSlots + slot;
      net_batch_id[n] = bid;
      ++batch_counts[bid];
    }

    std::vector<int32_t> batch_offsets(kMaxBatches + 1, 0);
    for (int b = 0; b < kMaxBatches; ++b) {
      batch_offsets[b + 1] = batch_offsets[b] + batch_counts[b];
    }
    const int total_scheduled = batch_offsets[kMaxBatches];
    if (total_scheduled > 0) {
      std::vector<int32_t> batch_cursors(batch_offsets.begin(), batch_offsets.begin() + kMaxBatches);
      std::vector<int32_t> batch_net_ids(total_scheduled);
      for (int n = 0; n < num_nets; ++n) {
        const int bid = net_batch_id[n];
        if (bid >= 0) {
          batch_net_ids[batch_cursors[bid]++] = n;
        }
      }

      for (int b = 0; b < kMaxBatches; ++b) {
        const int b_off = batch_offsets[b];
        const int b_cnt = batch_offsets[b + 1] - b_off;
        if (b_cnt <= 0) continue;
        update3dCongestionCostsCpu(
            cap_f.data_ptr<float>(), fix_f.data_ptr<float>(), mov_obs_3d.data_ptr<float>(),
            raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(),
            g, 1.0f, 40.0f, static_cast<float>(unit_via_cost),
            cost_wire_3d.data(), cost_via_3d.data());
        buildPrefixes3dCpu(
            cost_wire_3d.data(), cost_via_3d.data(), g,
            pref_h.data(), pref_v.data(), pref_via.data());
        std::fill(diff_h.begin(), diff_h.end(), 0.0f);
        std::fill(diff_v.begin(), diff_v.end(), 0.0f);
        route3dTreePatternBatchCpu(
            batch_net_ids.data(), b_off, b_cnt,
            nx_p, ny_p,
            vfa_i.data_ptr<int32_t>(), ft_i.data_ptr<int32_t>(), fts_i.data_ptr<int32_t>(),
            nft_p, nts_p, vd_i.data_ptr<int32_t>(), num_pins, g,
            pref_h.data(), pref_v.data(), pref_via.data(),
            routes.data(), l_dirs.data_ptr<int32_t>(),
            diff_h.data(), diff_v.data(),
            raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>());
      }
    }
  } else {
    const int n_batches = std::max(num_batches, 1);
    for (int b = 0; b < n_batches; ++b) {
      update3dCongestionCostsCpu(
          cap_f.data_ptr<float>(), fix_f.data_ptr<float>(), mov_obs_3d.data_ptr<float>(),
          raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(),
          g, 1.0f, 40.0f, static_cast<float>(unit_via_cost),
          cost_wire_3d.data(), cost_via_3d.data());
      buildPrefixes3dCpu(
          cost_wire_3d.data(), cost_via_3d.data(), g,
          pref_h.data(), pref_v.data(), pref_via.data());
      std::fill(diff_h.begin(), diff_h.end(), 0.0f);
      std::fill(diff_v.begin(), diff_v.end(), 0.0f);
      route3dLzBatchCpu(
          nx_f.data_ptr<float>(), ny_f.data_ptr<float>(),
          ff_i.data_ptr<int32_t>(), ft_i.data_ptr<int32_t>(),
          vd_i.data_ptr<int32_t>(), num_pins, num_edges,
          b, n_batches, false, g,
          pref_h.data(), pref_v.data(), pref_via.data(),
          routes.data(), l_dirs.data_ptr<int32_t>(),
          diff_h.data(), diff_v.data(),
          raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>());
    }
  }

  auto via_dmd_3d = at::empty({L, X, Y}, opts_f32);
  finalizeViaDemandGridCpu(via_cnt_3d.data_ptr<float>(), g, via_dmd_3d.data_ptr<float>());

  std::vector<int32_t> net_is_ovfl(std::max(num_nets, 1), 0);
  double wl_vias[2] = {0.0, 0.0};
  computeEdgeWlViasAndNetOvflCpu(
      nx_f.data_ptr<float>(), ny_f.data_ptr<float>(),
      ff_i.data_ptr<int32_t>(), ft_i.data_ptr<int32_t>(),
      en_i.data_ptr<int32_t>(), routes.data(), nullptr,
      num_edges, std::max(num_nets, 1), true, g,
      cap_f.data_ptr<float>(), fix_f.data_ptr<float>(),
      mov_obs_3d.data_ptr<float>(), raw_wire_dmd_3d.data_ptr<float>(),
      net_is_ovfl.data(), wl_vias);

  int64_t ovfl_cnt = 0;
  for (int32_t v : net_is_ovfl) ovfl_cnt += v;

  auto out_stats = at::zeros({3}, opts_f64);
  double* st_p = out_stats.data_ptr<double>();
  st_p[0] = static_cast<double>(ovfl_cnt);
  st_p[1] = wl_vias[0];
  st_p[2] = wl_vias[1];

  return {l_dirs, raw_wire_dmd_3d, via_dmd_3d, mov_obs_3d, out_stats};
}

std::vector<at::Tensor> run_gear2_lz_maze_cpu(
    at::Tensor pin_pos,
    at::Tensor node_pos,
    at::Tensor node_size_x,
    at::Tensor node_size_y,
    at::Tensor mov_macro_mask,
    at::Tensor newx,
    at::Tensor newy,
    at::Tensor flat_from,
    at::Tensor flat_to,
    at::Tensor edge_net_id,
    at::Tensor vtx_tree_deg,
    int num_nets,
    at::Tensor cap_3d,
    at::Tensor fix_obs_3d,
    at::Tensor layer_is_h,
    double xl,
    double yl,
    double gcell_w,
    double gcell_h,
    bool skip_m1_route,
    int dgr_warm_iters,
    int maze_iters,
    int maze_sweeps,
    double unit_via_cost,
    c10::optional<at::Tensor> precomputed_mov_obs_opt) {
  TORCH_CHECK(!cap_3d.is_cuda() && cap_3d.dim() == 3,
              "run_gear2_lz_maze_cpu: cap_3d must be a 3D CPU tensor");
  auto opts_f32 = at::TensorOptions().dtype(at::kFloat).device(at::kCPU);
  auto opts_f64 = at::TensorOptions().dtype(at::kDouble).device(at::kCPU);

  const int L = static_cast<int>(cap_3d.size(0));
  const int X = static_cast<int>(cap_3d.size(1));
  const int Y = static_cast<int>(cap_3d.size(2));
  const size_t tot = static_cast<size_t>(L) * X * Y;

  auto h_cpu = layer_is_h.to(at::kCPU, at::kByte).contiguous();
  std::vector<uint8_t> h_vec(h_cpu.data_ptr<uint8_t>(),
                             h_cpu.data_ptr<uint8_t>() + h_cpu.numel());
  Grid3DMeta g = makeGrid3DMetaHost(L, X, Y, xl, yl, gcell_w, gcell_h, skip_m1_route, h_vec);

  at::Tensor cap_f = cap_3d.to(at::kCPU, at::kFloat).contiguous();
  at::Tensor fix_f = fix_obs_3d.to(at::kCPU, at::kFloat).contiguous();

  const bool has_pre_mov =
      precomputed_mov_obs_opt.has_value() && precomputed_mov_obs_opt.value().defined() &&
      precomputed_mov_obs_opt.value().numel() == static_cast<int64_t>(tot);
  auto mov_obs_3d = has_pre_mov
                        ? precomputed_mov_obs_opt.value().to(at::kCPU, at::kFloat).contiguous()
                        : at::zeros({L, X, Y}, opts_f32);
  auto base_via_cnt_3d = at::zeros({L, X, Y}, opts_f32);
  auto via_cnt_3d = at::zeros({L, X, Y}, opts_f32);
  auto raw_wire_dmd_3d = at::zeros({L, X, Y}, opts_f32);

  const int num_pins = pin_pos.defined() ? static_cast<int>(pin_pos.numel() / 2) : 0;
  if (!has_pre_mov && node_pos.defined() && mov_macro_mask.defined() &&
      mov_macro_mask.numel() > 0 && node_pos.numel() > 0) {
    const int num_nodes = static_cast<int>(node_pos.numel() / 2);
    const int num_mov = static_cast<int>(mov_macro_mask.numel());
    at::Tensor np = node_pos.to(at::kCPU, at::kFloat).contiguous();
    at::Tensor nsx = node_size_x.to(at::kCPU, at::kFloat).contiguous();
    at::Tensor nsy = node_size_y.to(at::kCPU, at::kFloat).contiguous();
    at::Tensor mm = mov_macro_mask.to(at::kCPU, at::kByte).contiguous();
    stampMovableMacrosCpu(
        np.data_ptr<float>(), np.data_ptr<float>() + num_nodes,
        nsx.data_ptr<float>(), nsy.data_ptr<float>(),
        mm.data_ptr<uint8_t>(), num_mov, g,
        cap_f.data_ptr<float>(), mov_obs_3d.data_ptr<float>());
  }

  const int num_edges = static_cast<int>(flat_from.numel());
  if (num_edges == 0) {
    auto via_dmd_3d = at::zeros({L, X, Y}, opts_f32);
    finalizeViaDemandCpu(base_via_cnt_3d.data_ptr<float>(), tot, via_dmd_3d.data_ptr<float>());
    auto stats = at::zeros({3}, opts_f64);
    return {raw_wire_dmd_3d, via_dmd_3d, mov_obs_3d, stats};
  }

  at::Tensor nx_f = newx.to(at::kCPU, at::kFloat).contiguous();
  at::Tensor ny_f = newy.to(at::kCPU, at::kFloat).contiguous();
  at::Tensor ff_i = flat_from.to(at::kCPU, at::kInt).contiguous();
  at::Tensor ft_i = flat_to.to(at::kCPU, at::kInt).contiguous();
  at::Tensor en_i = edge_net_id.to(at::kCPU, at::kInt).contiguous();
  at::Tensor vd_i = vtx_tree_deg.to(at::kCPU, at::kInt).contiguous();

  std::vector<float> cost_wire_3d(tot, 0.0f);
  std::vector<float> cost_via_3d(tot, 0.0f);
  std::vector<float> pref_h(static_cast<size_t>(L) * Y * (X + 1), 0.0f);
  std::vector<float> pref_v(static_cast<size_t>(L) * X * (Y + 1), 0.0f);
  std::vector<float> pref_via(static_cast<size_t>(L + 1) * X * Y, 0.0f);
  std::vector<float> diff_h(static_cast<size_t>(L) * Y * (X + 1), 0.0f);
  std::vector<float> diff_v(static_cast<size_t>(L) * X * (Y + 1), 0.0f);

  via_cnt_3d.copy_(base_via_cnt_3d);

  // Step 1: Fast DGR Warm-Start
  if (dgr_warm_iters > 0) {
    std::vector<float> warm_w(static_cast<size_t>(num_edges) * 2, 0.0f);
    std::vector<int32_t> warm_d(num_edges, 0);
    std::vector<float> next_via(tot, 0.0f);
    for (int it = 0; it < dgr_warm_iters; ++it) {
      update3dCongestionCostsCpu(
          cap_f.data_ptr<float>(), fix_f.data_ptr<float>(), mov_obs_3d.data_ptr<float>(),
          raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(),
          g, 1.0f * static_cast<float>(1 << std::min(it, 2)), 6.0f,
          static_cast<float>(unit_via_cost),
          cost_wire_3d.data(), cost_via_3d.data());
      buildPrefixes3dCpu(
          cost_wire_3d.data(), cost_via_3d.data(), g,
          pref_h.data(), pref_v.data(), pref_via.data());
      std::fill(diff_h.begin(), diff_h.end(), 0.0f);
      std::fill(diff_v.begin(), diff_v.end(), 0.0f);
      std::fill(next_via.begin(), next_via.end(), 0.0f);
      const float alpha = (it == 0) ? 1.0f : 0.5f;
      dgrSoftLStepCpu(
          nx_f.data_ptr<float>(), ny_f.data_ptr<float>(),
          ff_i.data_ptr<int32_t>(), ft_i.data_ptr<int32_t>(),
          vd_i.data_ptr<int32_t>(), num_pins, num_edges, g,
          cost_wire_3d.data(), pref_h.data(), pref_v.data(), pref_via.data(),
          0.25f, true, alpha, base_via_cnt_3d.data_ptr<float>(),
          diff_h.data(), diff_v.data(), next_via.data(),
          raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(),
          warm_w.data(), warm_d.data());
    }
  }

  // Step 2: 16-Batch Discrete 3D L/Z Pattern Routing
  update3dCongestionCostsCpu(
      cap_f.data_ptr<float>(), fix_f.data_ptr<float>(), mov_obs_3d.data_ptr<float>(),
      raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(),
      g, 2.0f, 12.0f, static_cast<float>(unit_via_cost),
      cost_wire_3d.data(), cost_via_3d.data());

  raw_wire_dmd_3d.zero_();
  via_cnt_3d.copy_(base_via_cnt_3d);

  std::vector<CompactRoute> routes(num_edges);
  std::memset(routes.data(), 0, static_cast<size_t>(num_edges) * sizeof(CompactRoute));
  for (int e = 0; e < num_edges; ++e) routes[e].maze_slot = -1;

  const int num_lz_batches = 16;
  for (int b = 0; b < num_lz_batches; ++b) {
    if (b > 0) {
      update3dCongestionCostsCpu(
          cap_f.data_ptr<float>(), fix_f.data_ptr<float>(), mov_obs_3d.data_ptr<float>(),
          raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(),
          g, 2.5f, 16.0f, static_cast<float>(unit_via_cost),
          cost_wire_3d.data(), cost_via_3d.data());
    }
    buildPrefixes3dCpu(
        cost_wire_3d.data(), cost_via_3d.data(), g,
        pref_h.data(), pref_v.data(), pref_via.data());
    std::fill(diff_h.begin(), diff_h.end(), 0.0f);
    std::fill(diff_v.begin(), diff_v.end(), 0.0f);
    route3dLzBatchCpu(
        nx_f.data_ptr<float>(), ny_f.data_ptr<float>(),
        ff_i.data_ptr<int32_t>(), ft_i.data_ptr<int32_t>(),
        vd_i.data_ptr<int32_t>(), num_pins, num_edges,
        b, num_lz_batches, true, g,
        pref_h.data(), pref_v.data(), pref_via.data(),
        routes.data(), nullptr,
        diff_h.data(), diff_v.data(),
        raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>());
  }

  // Step 3: 9-Color Disjoint X-Z-Y-Z Alternating-Sweep BSP Maze RRR
  const int max_maze_slots = std::min(std::max(num_edges / 3, 4096), num_edges);
  std::vector<MazeSeg> maze_segs(static_cast<size_t>(max_maze_slots) * kMaxMazeSegsPerEdge);
  int32_t maze_slot_counter = 0;

  if (maze_iters > 0) {
    const int margin = 6;
    const int tiles_x = (X + kSmemWinX - 1) / kSmemWinX;
    const int tiles_y = (Y + kSmemWinY - 1) / kSmemWinY;
    std::vector<int32_t> tile_counters(std::max(tiles_x * tiles_y, 1), 0);
    std::vector<int32_t> large_queue;
    large_queue.reserve(2048);

    const int n_sweeps = std::max(maze_sweeps, 1);
    const float* nx_p = nx_f.data_ptr<float>();
    const float* ny_p = ny_f.data_ptr<float>();
    const int32_t* ff_p = ff_i.data_ptr<int32_t>();
    const int32_t* ft_p = ft_i.data_ptr<int32_t>();
    const int32_t* vd_p = vd_i.data_ptr<int32_t>();

    for (int rrr = 0; rrr < maze_iters; ++rrr) {
      std::fill(tile_counters.begin(), tile_counters.end(), 0);
      large_queue.clear();

      // Classify overflowed edges into [sub < 24][color < 9] buckets and large_queue
      constexpr int kMaxSubDepth = 24;
      std::array<std::array<std::vector<int32_t>, 9>, kMaxSubDepth> smem_buckets;
      int max_tile_depth = 0;
      const int n_act = g.L - g.l_start;

      for (int e = 0; e < num_edges; ++e) {
        const int u = ff_p[e];
        const int v = ft_p[e];
        const int gx1 = coordToBin(nx_p[u], g.xl, g.inv_gw, g.X);
        const int gy1 = coordToBin(ny_p[u], g.yl, g.inv_gh, g.Y);
        const int gx2 = coordToBin(nx_p[v], g.xl, g.inv_gw, g.X);
        const int gy2 = coordToBin(ny_p[v], g.yl, g.inv_gh, g.Y);
        if (!isRouteOverflowedCpu(routes[e], maze_segs.data(), gx1, gy1, gx2, gy2, g,
                                  cap_f.data_ptr<float>(), fix_f.data_ptr<float>(),
                                  mov_obs_3d.data_ptr<float>(), raw_wire_dmd_3d.data_ptr<float>())) {
          continue;
        }
        const int wx0 = std::max(0, std::min(gx1, gx2) - margin);
        const int wx1 = std::min(g.X - 1, std::max(gx1, gx2) + margin);
        const int wy0 = std::max(0, std::min(gy1, gy2) - margin);
        const int wy1 = std::min(g.Y - 1, std::max(gy1, gy2) + margin);
        const int wx = wx1 - wx0 + 1;
        const int wy = wy1 - wy0 + 1;
        if (wx <= kSmemWinX && wy <= kSmemWinY && n_act <= kSmemActLayers) {
          const int tx = wx0 / kSmemWinX;
          const int ty = wy0 / kSmemWinY;
          const int color = (tx % 3) * 3 + (ty % 3);
          const int sub = tile_counters[tx * tiles_y + ty]++;
          if (sub + 1 > max_tile_depth) max_tile_depth = sub + 1;
          if (sub < kMaxSubDepth) {
            smem_buckets[sub][color].push_back(e);
          }
        } else {
          large_queue.push_back(e);
        }
      }

      max_tile_depth = std::min(max_tile_depth, kMaxSubDepth);
      const float vio_pen = 40.0f * static_cast<float>(1 + rrr);

      for (int sub = 0; sub < max_tile_depth; ++sub) {
        for (int color = 0; color < 9; ++color) {
          const auto& active = smem_buckets[sub][color];
          const int n_act_edges = static_cast<int>(active.size());
          if (n_act_edges <= 0) continue;

#ifdef _OPENMP
#pragma omp parallel
#endif
          {
            std::vector<float> dist_buf;
            std::vector<uint8_t> par_buf;
            dist_buf.reserve(static_cast<size_t>(kSmemActLayers) * kSmemWinX * kSmemWinY);
            par_buf.reserve(static_cast<size_t>(kSmemActLayers) * kSmemWinX * kSmemWinY);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
            for (int idx = 0; idx < n_act_edges; ++idx) {
              runSingleEdgeXzyzBspMazeCpu(
                  active[idx], nx_p, ny_p, ff_p, ft_p, vd_p, num_pins,
                  margin, n_sweeps, vio_pen, static_cast<float>(unit_via_cost), g,
                  cap_f.data_ptr<float>(), fix_f.data_ptr<float>(), mov_obs_3d.data_ptr<float>(),
                  raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(),
                  routes.data(), maze_segs.data(),
                  &maze_slot_counter, max_maze_slots, dist_buf, par_buf);
            }
          }
        }
      }

      const int n_large = std::min(static_cast<int>(large_queue.size()), 2048);
      if (n_large > 0) {
        const int large_margin = 8;
        for (int off = 0; off < n_large; off += kLargeMazeSlots) {
          const int cur_b = std::min(kLargeMazeSlots, n_large - off);
#ifdef _OPENMP
#pragma omp parallel
#endif
          {
            std::vector<float> dist_buf;
            std::vector<uint8_t> par_buf;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (int k = 0; k < cur_b; ++k) {
              runSingleEdgeXzyzBspMazeCpu(
                  large_queue[off + k], nx_p, ny_p, ff_p, ft_p, vd_p, num_pins,
                  large_margin, n_sweeps, vio_pen, static_cast<float>(unit_via_cost), g,
                  cap_f.data_ptr<float>(), fix_f.data_ptr<float>(), mov_obs_3d.data_ptr<float>(),
                  raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(),
                  routes.data(), maze_segs.data(),
                  &maze_slot_counter, max_maze_slots, dist_buf, par_buf);
            }
          }
        }
      }
    }
  }

  auto via_dmd_3d = at::empty({L, X, Y}, opts_f32);
  finalizeViaDemandCpu(via_cnt_3d.data_ptr<float>(), tot, via_dmd_3d.data_ptr<float>());

  std::vector<int32_t> net_is_ovfl(std::max(num_nets, 1), 0);
  double wl_vias[2] = {0.0, 0.0};
  computeEdgeWlViasAndNetOvflCpu(
      nx_f.data_ptr<float>(), ny_f.data_ptr<float>(),
      ff_i.data_ptr<int32_t>(), ft_i.data_ptr<int32_t>(),
      en_i.data_ptr<int32_t>(), routes.data(), maze_segs.data(),
      num_edges, std::max(num_nets, 1), false, g,
      cap_f.data_ptr<float>(), fix_f.data_ptr<float>(),
      mov_obs_3d.data_ptr<float>(), raw_wire_dmd_3d.data_ptr<float>(),
      net_is_ovfl.data(), wl_vias);

  int64_t ovfl_cnt = 0;
  for (int32_t v : net_is_ovfl) ovfl_cnt += v;

  auto out_stats = at::zeros({3}, opts_f64);
  double* st_p = out_stats.data_ptr<double>();
  st_p[0] = static_cast<double>(ovfl_cnt);
  st_p[1] = wl_vias[0];
  st_p[2] = wl_vias[1];

  return {raw_wire_dmd_3d, via_dmd_3d, mov_obs_3d, out_stats};
}

// ============================================================================
// Unified Device-Dispatching Entry Points
// ============================================================================

std::vector<at::Tensor> build_rsmt(
    at::Tensor pin_pos,
    at::Tensor flat_netpin,
    at::Tensor netpin_start,
    int ignore_net_degree,
    c10::optional<at::Tensor> weight_map_h_opt,
    c10::optional<at::Tensor> weight_map_v_opt,
    double xl,
    double yl,
    double bin_size_x,
    double bin_size_y) {
  if (pin_pos.is_cuda()) {
#if defined(ECC_PLACEOPT_HAS_CUDA) && ECC_PLACEOPT_HAS_CUDA
    return build_rsmt_cuda(
        pin_pos, flat_netpin, netpin_start, ignore_net_degree,
        weight_map_h_opt, weight_map_v_opt, xl, yl, bin_size_x, bin_size_y);
#else
    TORCH_CHECK(false, "native_gpugr::build_rsmt: CUDA tensor passed to CPU-only build");
#endif
  }
  return build_rsmt_cpu(
      pin_pos, flat_netpin, netpin_start, ignore_net_degree,
      weight_map_h_opt, weight_map_v_opt, xl, yl, bin_size_x, bin_size_y);
}

at::Tensor compute_mov_obs_3d_exact(
    at::Tensor node_pos,
    double scale_factor,
    double shift_x,
    double shift_y,
    at::Tensor mov_obs_node_ids,
    at::Tensor mov_obs_layer,
    at::Tensor mov_obs_rel_box_dbu,
    at::Tensor tracks_flat,
    at::Tensor track_layer_offsets,
    at::Tensor grid_track_starts,
    at::Tensor grid_track_ends,
    at::Tensor centers_x,
    at::Tensor centers_y,
    int die_xl,
    int die_yl,
    int die_xh,
    int die_yh,
    int num_layers,
    int route_xsize,
    int route_ysize,
    at::Tensor layer_is_h) {
  if (node_pos.is_cuda()) {
#if defined(ECC_PLACEOPT_HAS_CUDA) && ECC_PLACEOPT_HAS_CUDA
    return compute_mov_obs_3d_exact_cuda(
        node_pos, scale_factor, shift_x, shift_y,
        mov_obs_node_ids, mov_obs_layer, mov_obs_rel_box_dbu,
        tracks_flat, track_layer_offsets, grid_track_starts, grid_track_ends,
        centers_x, centers_y, die_xl, die_yl, die_xh, die_yh,
        num_layers, route_xsize, route_ysize, layer_is_h);
#else
    TORCH_CHECK(false, "native_gpugr::compute_mov_obs_3d_exact: CUDA tensor passed to CPU-only build");
#endif
  }
  return compute_mov_obs_3d_exact_cpu(
      node_pos, scale_factor, shift_x, shift_y,
      mov_obs_node_ids, mov_obs_layer, mov_obs_rel_box_dbu,
      tracks_flat, track_layer_offsets, grid_track_starts, grid_track_ends,
      centers_x, centers_y, die_xl, die_yl, die_xh, die_yh,
      num_layers, route_xsize, route_ysize, layer_is_h);
}

std::vector<at::Tensor> run_gear1_dgr(
    at::Tensor pin_pos,
    at::Tensor node_pos,
    at::Tensor node_size_x,
    at::Tensor node_size_y,
    at::Tensor mov_macro_mask,
    at::Tensor newx,
    at::Tensor newy,
    at::Tensor flat_from,
    at::Tensor flat_to,
    at::Tensor vtx_tree_deg,
    at::Tensor cap_3d,
    at::Tensor fix_obs_3d,
    at::Tensor layer_is_h,
    double xl,
    double yl,
    double gcell_w,
    double gcell_h,
    bool skip_m1_route,
    int dgr_iters,
    double dgr_temp,
    double unit_via_cost,
    c10::optional<at::Tensor> precomputed_mov_obs_opt) {
  if (cap_3d.is_cuda()) {
#if defined(ECC_PLACEOPT_HAS_CUDA) && ECC_PLACEOPT_HAS_CUDA
    return run_gear1_dgr_cuda(
        pin_pos, node_pos, node_size_x, node_size_y, mov_macro_mask,
        newx, newy, flat_from, flat_to, vtx_tree_deg,
        cap_3d, fix_obs_3d, layer_is_h, xl, yl, gcell_w, gcell_h,
        skip_m1_route, dgr_iters, dgr_temp, unit_via_cost, precomputed_mov_obs_opt);
#else
    TORCH_CHECK(false, "native_gpugr::run_gear1_dgr: CUDA tensor passed to CPU-only build");
#endif
  }
  return run_gear1_dgr_cpu(
      pin_pos, node_pos, node_size_x, node_size_y, mov_macro_mask,
      newx, newy, flat_from, flat_to, vtx_tree_deg,
      cap_3d, fix_obs_3d, layer_is_h, xl, yl, gcell_w, gcell_h,
      skip_m1_route, dgr_iters, dgr_temp, unit_via_cost, precomputed_mov_obs_opt);
}

std::vector<at::Tensor> run_discrete_l_pattern_3d(
    at::Tensor pin_pos,
    at::Tensor node_pos,
    at::Tensor node_size_x,
    at::Tensor node_size_y,
    at::Tensor mov_macro_mask,
    at::Tensor newx,
    at::Tensor newy,
    at::Tensor flat_from,
    at::Tensor flat_to,
    at::Tensor edge_net_id,
    at::Tensor vtx_tree_deg,
    int num_nets,
    at::Tensor cap_3d,
    at::Tensor fix_obs_3d,
    at::Tensor layer_is_h,
    double xl,
    double yl,
    double gcell_w,
    double gcell_h,
    bool skip_m1_route,
    int num_batches,
    double unit_via_cost,
    c10::optional<at::Tensor> vtx_fa_opt,
    c10::optional<at::Tensor> flat_to_start_opt,
    c10::optional<at::Tensor> net_flat_topo_idx_opt,
    c10::optional<at::Tensor> net_topo_start_opt,
    c10::optional<at::Tensor> precomputed_mov_obs_opt,
    c10::optional<at::Tensor> layer_short_cost_opt) {
  if (cap_3d.is_cuda()) {
#if defined(ECC_PLACEOPT_HAS_CUDA) && ECC_PLACEOPT_HAS_CUDA
    return run_discrete_l_pattern_3d_cuda(
        pin_pos, node_pos, node_size_x, node_size_y, mov_macro_mask,
        newx, newy, flat_from, flat_to, edge_net_id, vtx_tree_deg, num_nets,
        cap_3d, fix_obs_3d, layer_is_h, xl, yl, gcell_w, gcell_h,
        skip_m1_route, num_batches, unit_via_cost,
        vtx_fa_opt, flat_to_start_opt, net_flat_topo_idx_opt, net_topo_start_opt,
        precomputed_mov_obs_opt, layer_short_cost_opt);
#else
    TORCH_CHECK(false, "native_gpugr::run_discrete_l_pattern_3d: CUDA tensor passed to CPU-only build");
#endif
  }
  return run_discrete_l_pattern_3d_cpu(
      pin_pos, node_pos, node_size_x, node_size_y, mov_macro_mask,
      newx, newy, flat_from, flat_to, edge_net_id, vtx_tree_deg, num_nets,
      cap_3d, fix_obs_3d, layer_is_h, xl, yl, gcell_w, gcell_h,
      skip_m1_route, num_batches, unit_via_cost,
      vtx_fa_opt, flat_to_start_opt, net_flat_topo_idx_opt, net_topo_start_opt,
      precomputed_mov_obs_opt, layer_short_cost_opt);
}

std::vector<at::Tensor> run_gear2_lz_maze(
    at::Tensor pin_pos,
    at::Tensor node_pos,
    at::Tensor node_size_x,
    at::Tensor node_size_y,
    at::Tensor mov_macro_mask,
    at::Tensor newx,
    at::Tensor newy,
    at::Tensor flat_from,
    at::Tensor flat_to,
    at::Tensor edge_net_id,
    at::Tensor vtx_tree_deg,
    int num_nets,
    at::Tensor cap_3d,
    at::Tensor fix_obs_3d,
    at::Tensor layer_is_h,
    double xl,
    double yl,
    double gcell_w,
    double gcell_h,
    bool skip_m1_route,
    int dgr_warm_iters,
    int maze_iters,
    int maze_sweeps,
    double unit_via_cost,
    c10::optional<at::Tensor> precomputed_mov_obs_opt) {
  if (cap_3d.is_cuda()) {
#if defined(ECC_PLACEOPT_HAS_CUDA) && ECC_PLACEOPT_HAS_CUDA
    return run_gear2_lz_maze_cuda(
        pin_pos, node_pos, node_size_x, node_size_y, mov_macro_mask,
        newx, newy, flat_from, flat_to, edge_net_id, vtx_tree_deg, num_nets,
        cap_3d, fix_obs_3d, layer_is_h, xl, yl, gcell_w, gcell_h,
        skip_m1_route, dgr_warm_iters, maze_iters, maze_sweeps,
        unit_via_cost, precomputed_mov_obs_opt);
#else
    TORCH_CHECK(false, "native_gpugr::run_gear2_lz_maze: CUDA tensor passed to CPU-only build");
#endif
  }
  return run_gear2_lz_maze_cpu(
      pin_pos, node_pos, node_size_x, node_size_y, mov_macro_mask,
      newx, newy, flat_from, flat_to, edge_net_id, vtx_tree_deg, num_nets,
      cap_3d, fix_obs_3d, layer_is_h, xl, yl, gcell_w, gcell_h,
      skip_m1_route, dgr_warm_iters, maze_iters, maze_sweeps,
      unit_via_cost, precomputed_mov_obs_opt);
}

}  // namespace ecc_placeopt::ops::native_gpugr
