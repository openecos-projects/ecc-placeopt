/**
 * @file   gpu_router_cuda_kernel.cu
 * @brief  Pure-GPU Native 3D Global Router Kernels:
 *         - Gear 1: Matrix-Free All-Parallel 3D DGR L-Pattern (outputs (p_H, p_V) + 3D maps)
 *         - Gear 2: 3D L/Z-Pattern + 9-Color Disjoint X-Z-Y-Z Alternating-Sweep BSP Maze RRR
 */

#include <ecc_placeopt/ops/native_gpugr/native_gpugr_common.h>

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace ecc_placeopt::ops::native_gpugr {

namespace {

// Stamp movable macros & pin-access M1->M2 vias/M2 pin shapes directly from GPU tensors
__global__ void stampPinAccessKernel(
    const float* __restrict__ pin_x,
    const float* __restrict__ pin_y,
    int num_pins,
    Grid3DMeta g,
    float pin_m2_obs_per_pin,
    float* __restrict__ mov_obs_3d,
    float* __restrict__ base_via_cnt_3d) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= num_pins) return;
  const int gx = coordToBin(pin_x[p], g.xl, g.inv_gw, g.X);
  const int gy = coordToBin(pin_y[p], g.yl, g.inv_gh, g.Y);
  const size_t cell_xy = static_cast<size_t>(gx) * g.Y + gy;
  const size_t plane = static_cast<size_t>(g.X) * g.Y;

  // Every physical pin on M1 requires access into M2 (layer 1 if L > 1)
  if (g.L > 1) {
    atomicAdd(&base_via_cnt_3d[0 * plane + cell_xy], 0.5f);
    atomicAdd(&base_via_cnt_3d[1 * plane + cell_xy], 0.5f);
    if (pin_m2_obs_per_pin > 0.0f) {
      atomicAdd(&mov_obs_3d[1 * plane + cell_xy], pin_m2_obs_per_pin);
    }
  }
}

__global__ void stampMovableMacrosKernel(
    const float* __restrict__ node_x,
    const float* __restrict__ node_y,
    const float* __restrict__ node_sx,
    const float* __restrict__ node_sy,
    const uint8_t* __restrict__ mov_macro_mask,
    int num_movable,
    Grid3DMeta g,
    const float* __restrict__ cap_3d,
    float* __restrict__ mov_obs_3d) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_movable) return;
  if (!mov_macro_mask[i]) return;

  const float x1 = node_x[i];
  const float y1 = node_y[i];
  const float x2 = x1 + node_sx[i];
  const float y2 = y1 + node_sy[i];
  const int gx0 = coordToBin(x1, g.xl, g.inv_gw, g.X);
  const int gx1 = coordToBin(x2, g.xl, g.inv_gw, g.X);
  const int gy0 = coordToBin(y1, g.yl, g.inv_gh, g.Y);
  const int gy1 = coordToBin(y2, g.yl, g.inv_gh, g.Y);
  const size_t plane = static_cast<size_t>(g.X) * g.Y;

  // Movable macros typically block lower routing layers M2..M4
  const int max_blk_l = min(g.L, 4);
  for (int l = g.l_start; l < max_blk_l; ++l) {
    for (int gx = gx0; gx <= gx1; ++gx) {
      const float bx0 = g.xl + gx * g.gcell_w;
      const float ox = fmaxf(0.0f, fminf(x2, bx0 + g.gcell_w) - fmaxf(x1, bx0)) * g.inv_gw;
      if (ox <= 0.0f) continue;
      for (int gy = gy0; gy <= gy1; ++gy) {
        const float by0 = g.yl + gy * g.gcell_h;
        const float oy = fmaxf(0.0f, fminf(y2, by0 + g.gcell_h) - fmaxf(y1, by0)) * g.inv_gh;
        if (oy <= 0.0f) continue;
        const size_t idx = static_cast<size_t>(l) * plane + static_cast<size_t>(gx) * g.Y + gy;
        atomicAdd(&mov_obs_3d[idx], 0.8f * ox * oy * cap_3d[idx]);
      }
    }
  }
}

// Exact GRDatabase::markObs GPU whole-track bitset stamping for movable cells with M2+ shapes
__device__ __forceinline__ int lowerBoundInt(const int32_t* __restrict__ arr, int lo, int hi, int val) {
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (arr[mid] < val)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

__device__ __forceinline__ int upperBoundInt(const int32_t* __restrict__ arr, int lo, int hi, int val) {
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (arr[mid] <= val)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

__global__ void stampMovableObsTrackBitsKernel(
    const float* __restrict__ node_x,
    const float* __restrict__ node_y,
    int num_nodes,
    double inv_scale,
    double shift_x,
    double shift_y,
    const int32_t* __restrict__ mov_obs_node_ids,
    const int32_t* __restrict__ mov_obs_layer,
    const int32_t* __restrict__ mov_obs_rel_box_dbu,  // [M * 4]
    int num_mov_rects,
    const int32_t* __restrict__ tracks_flat,
    const int32_t* __restrict__ track_layer_offsets,  // [L + 1]
    const int32_t* __restrict__ centers_x,            // [X]
    const int32_t* __restrict__ centers_y,            // [Y]
    int die_xl,
    int die_yl,
    int die_xh,
    int die_yh,
    int words_per_track,
    Grid3DMeta g,
    uint32_t* __restrict__ track_edge_bits) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= num_mov_rects) return;

  const int nid = mov_obs_node_ids[m];
  const int l = mov_obs_layer[m];
  if (nid < 0 || nid >= num_nodes || l < 1 || l >= g.L) return;

  const int t_base = track_layer_offsets[l];
  const int t_end = track_layer_offsets[l + 1];
  if (t_end <= t_base) return;

  const int ix_dbu = static_cast<int>(llround(static_cast<double>(node_x[nid]) * inv_scale + shift_x));
  const int iy_dbu = static_cast<int>(llround(static_cast<double>(node_y[nid]) * inv_scale + shift_y));

  const int bx0 = ix_dbu + mov_obs_rel_box_dbu[4 * m + 0];
  const int by0 = iy_dbu + mov_obs_rel_box_dbu[4 * m + 1];
  const int bx1 = ix_dbu + mov_obs_rel_box_dbu[4 * m + 2];
  const int by1 = iy_dbu + mov_obs_rel_box_dbu[4 * m + 3];
  if (bx1 <= die_xl || by1 <= die_yl || bx0 >= die_xh || by0 >= die_yh) return;

  const bool is_h = (g.layer_is_h[l] != 0);
  const int inner_size = is_h ? g.X : g.Y;
  if (inner_size <= 1) return;

  const int c_lo = is_h ? by0 : bx0;
  const int c_hi = is_h ? by1 : bx1;
  const int a_lo = is_h ? bx0 : by0;
  const int a_hi = is_h ? bx1 : by1;

  int t_lo = lowerBoundInt(tracks_flat, t_base, t_end, c_lo);
  int t_hi = upperBoundInt(tracks_flat, t_base, t_end, c_hi) - 1;
  if (t_lo > t_hi || t_lo >= t_end || t_hi < t_base) return;
  t_lo = max(t_lo, t_base);
  t_hi = min(t_hi, t_end - 1);

  const int32_t* centers_along = is_h ? centers_x : centers_y;
  // Edge j = [centers_along[j], centers_along[j+1]] has positive overlap iff
  // centers_along[j+1] > a_lo and centers_along[j] < a_hi
  int j_lo = upperBoundInt(centers_along + 1, 0, inner_size - 1, a_lo);
  int j_hi = lowerBoundInt(centers_along, 0, inner_size - 1, a_hi) - 1;
  if (j_lo > j_hi) return;
  j_lo = max(j_lo, 0);
  j_hi = min(j_hi, inner_size - 2);
  if (j_lo > j_hi) return;

  const int w_lo = j_lo >> 5;
  const int w_hi = j_hi >> 5;
  for (int t = t_lo; t <= t_hi; ++t) {
    uint32_t* row = track_edge_bits + static_cast<size_t>(t) * words_per_track;
    for (int w = w_lo; w <= w_hi; ++w) {
      const int b0 = (w == w_lo) ? (j_lo & 31) : 0;
      const int b1 = (w == w_hi) ? (j_hi & 31) : 31;
      const uint32_t width_bits = static_cast<uint32_t>(b1 - b0 + 1);
      const uint32_t mask = (width_bits >= 32u) ? 0xffffffffu : (((1u << width_bits) - 1u) << b0);
      atomicOr(&row[w], mask);
    }
  }
}

__global__ void reduceTrackBitsToMovObs3dKernel(
    const uint32_t* __restrict__ track_edge_bits,
    const int32_t* __restrict__ grid_track_starts,  // [L, max_grid]
    const int32_t* __restrict__ grid_track_ends,    // [L, max_grid]
    int max_grid,
    int words_per_track,
    Grid3DMeta g,
    float* __restrict__ mov_obs_3d) {
  const size_t plane = static_cast<size_t>(g.X) * g.Y;
  const size_t tot = static_cast<size_t>(g.L) * plane;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= tot) return;

  const int l = static_cast<int>(idx / plane);
  if (l < 1) return;
  const int rem = static_cast<int>(idx % plane);
  const int x = rem / g.Y;
  const int y = rem % g.Y;
  const bool is_h = (g.layer_is_h[l] != 0);
  const int i = is_h ? y : x;
  const int j = is_h ? x : y;
  const int inner_size = is_h ? g.X : g.Y;
  if (j >= inner_size - 1) return;

  const int t0 = grid_track_starts[l * max_grid + i];
  const int t1 = grid_track_ends[l * max_grid + i];
  if (t1 <= t0) return;

  const int w = j >> 5;
  const uint32_t bit = 1u << (j & 31);
  int n_blocked = 0;
  for (int t = t0; t < t1; ++t) {
    if (track_edge_bits[static_cast<size_t>(t) * words_per_track + w] & bit) {
      ++n_blocked;
    }
  }
  if (n_blocked > 0) {
    mov_obs_3d[idx] = static_cast<float>(n_blocked);
  }
}

// Helper matching InCellUsage.cuh::inCellUsedArea on GCell edges
__device__ __forceinline__ float computeInCellUsedArea(
    int l, int x, int y,
    const float* __restrict__ fix_obs_3d,
    const float* __restrict__ mov_obs_3d,
    const float* __restrict__ raw_wire_dmd_3d,
    Grid3DMeta g, size_t plane) {
  const size_t loff = static_cast<size_t>(l) * plane;
  float ans = 0.0f;
  if (g.layer_is_h[l]) {
    if (x > 0) {
      const size_t i0 = loff + static_cast<size_t>(x - 1) * g.Y + y;
      ans += fmaxf(fix_obs_3d[i0], 0.0f) + fmaxf(mov_obs_3d[i0], 0.0f) + fmaxf(raw_wire_dmd_3d[i0], 0.0f);
    }
    if (x + 1 < g.X) {
      const size_t i1 = loff + static_cast<size_t>(x) * g.Y + y;
      ans += fmaxf(fix_obs_3d[i1], 0.0f) + fmaxf(mov_obs_3d[i1], 0.0f) + fmaxf(raw_wire_dmd_3d[i1], 0.0f);
    }
  } else {
    if (y > 0) {
      const size_t i0 = loff + static_cast<size_t>(x) * g.Y + (y - 1);
      ans += fmaxf(fix_obs_3d[i0], 0.0f) + fmaxf(mov_obs_3d[i0], 0.0f) + fmaxf(raw_wire_dmd_3d[i0], 0.0f);
    }
    if (y + 1 < g.Y) {
      const size_t i1 = loff + static_cast<size_t>(x) * g.Y + y;
      ans += fmaxf(fix_obs_3d[i1], 0.0f) + fmaxf(mov_obs_3d[i1], 0.0f) + fmaxf(raw_wire_dmd_3d[i1], 0.0f);
    }
  }
  return 0.5f * ans;
}

__device__ __forceinline__ float computeTwoCellsViaUsage(
    int l, int x, int y,
    const float* __restrict__ via_cnt_3d,
    Grid3DMeta g, size_t plane) {
  const size_t loff = static_cast<size_t>(l) * plane;
  const float v0 = fmaxf(via_cnt_3d[loff + static_cast<size_t>(x) * g.Y + y], 0.0f);
  float v1 = 0.0f;
  if (g.layer_is_h[l]) {
    if (x + 1 < g.X) v1 = fmaxf(via_cnt_3d[loff + static_cast<size_t>(x + 1) * g.Y + y], 0.0f);
  } else {
    if (y + 1 < g.Y) v1 = fmaxf(via_cnt_3d[loff + static_cast<size_t>(x) * g.Y + (y + 1)], 0.0f);
  }
  return 1.5f * sqrtf(0.5f * (v0 + v1));
}

// Compute 3D GCell marginal wire & via costs from current 3D demand & capacity
// Calibrated to CUGR/GPUGR (GPURouter.cu + InCellUsage.cuh):
// - +1.0 marginal wire track lookahead in absolute track units
// - Inter-layer cut-via cost[l] between layer l and l+1 using inCellUsedArea
// - Edge via blockage using twoCellsViaUsage
__global__ void update3dCongestionCostsKernel(
    const float* __restrict__ cap_3d,
    const float* __restrict__ fix_obs_3d,
    const float* __restrict__ mov_obs_3d,
    const float* __restrict__ raw_wire_dmd_3d,
    const float* __restrict__ via_cnt_3d,
    Grid3DMeta g,
    float logistic_slope,
    float ovfl_weight,
    float unit_via_cost,
    float* __restrict__ cost_wire_3d,
    float* __restrict__ cost_via_3d) {
  const size_t plane = static_cast<size_t>(g.X) * g.Y;
  const size_t tot = static_cast<size_t>(g.L) * plane;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= tot) return;

  const int l = static_cast<int>(idx / plane);
  const int rem = static_cast<int>(idx % plane);
  const int x = rem / g.Y;
  const int y = rem % g.Y;

  // Inter-layer cut via cost between layer l and layer l + 1
  if (l + 1 < g.L) {
    float v_lo = 0.0f;
    if (l >= g.l_start) {
      const float cap_lo = fmaxf(cap_3d[idx], 0.0f);
      const float used_lo = computeInCellUsedArea(l, x, y, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, g, plane);
      v_lo = (cap_lo < 0.05f) ? 2.0f : fastSigmoid(logistic_slope * (used_lo - cap_lo));
    }
    const size_t idx_hi = idx + plane;
    const float cap_hi = fmaxf(cap_3d[idx_hi], 0.0f);
    const float used_hi = computeInCellUsedArea(l + 1, x, y, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, g, plane);
    const float v_hi = (cap_hi < 0.05f) ? 2.0f : fastSigmoid(logistic_slope * (used_hi - cap_hi));
    cost_via_3d[idx] = unit_via_cost * (1.0f + v_lo + v_hi);
  } else {
    cost_via_3d[idx] = unit_via_cost;
  }

  if (l < g.l_start) {
    cost_wire_3d[idx] = 1.0e5f;
    return;
  }

  const float cap = fmaxf(cap_3d[idx], 0.0f);
  if (cap < 0.05f) {
    cost_wire_3d[idx] = 1.0e5f;
    return;
  }
  const float obs = fmaxf(fix_obs_3d[idx], 0.0f) + fmaxf(mov_obs_3d[idx], 0.0f);
  const float wires = fmaxf(raw_wire_dmd_3d[idx], 0.0f);
  const float via_eq = computeTwoCellsViaUsage(l, x, y, via_cnt_3d, g, plane);
  const float expected_len_ratio = fmaxf((obs + wires) / fmaxf(cap, 1.0f), 0.25f);
  const float remain = cap - (obs + wires + 1.0f + via_eq);
  const float sig = fastSigmoid(-logistic_slope * remain);
  const float short_w = (g.layer_short_cost[l] > 0.0f) ? g.layer_short_cost[l] : ovfl_weight;
  cost_wire_3d[idx] = 1.0f + expected_len_ratio * short_w * sig;
}

// Build 1D row prefix sums for H layers: pref_h[l, y, x+1], size [L, Y, X+1]
__global__ void buildPrefH3dKernel(const float* __restrict__ cost_wire_3d,
                                   Grid3DMeta g,
                                   float* __restrict__ pref_h) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_rows = g.L * g.Y;
  if (tid >= total_rows) return;
  const int l = tid / g.Y;
  const int y = tid % g.Y;

  const size_t plane = static_cast<size_t>(g.X) * g.Y;
  const size_t row_p = (static_cast<size_t>(l) * g.Y + y) * (g.X + 1);
  pref_h[row_p] = 0.0f;
  if (!g.layer_is_h[l] || l < g.l_start) {
    for (int x = 0; x < g.X; ++x) pref_h[row_p + x + 1] = 0.0f;
    return;
  }
  float acc = 0.0f;
  const size_t layer_off = static_cast<size_t>(l) * plane;
  for (int x = 0; x < g.X; ++x) {
    acc += cost_wire_3d[layer_off + static_cast<size_t>(x) * g.Y + y];
    pref_h[row_p + x + 1] = acc;
  }
}

// Build 1D col prefix sums for V layers: pref_v[l, x, y+1], size [L, X, Y+1]
__global__ void buildPrefV3dKernel(const float* __restrict__ cost_wire_3d,
                                   Grid3DMeta g,
                                   float* __restrict__ pref_v) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_cols = g.L * g.X;
  if (tid >= total_cols) return;
  const int l = tid / g.X;
  const int x = tid % g.X;

  const size_t plane = static_cast<size_t>(g.X) * g.Y;
  const size_t col_p = (static_cast<size_t>(l) * g.X + x) * (g.Y + 1);
  pref_v[col_p] = 0.0f;
  if (g.layer_is_h[l] || l < g.l_start) {
    for (int y = 0; y < g.Y; ++y) pref_v[col_p + y + 1] = 0.0f;
    return;
  }
  float acc = 0.0f;
  const size_t col_in = static_cast<size_t>(l) * plane + static_cast<size_t>(x) * g.Y;
  for (int y = 0; y < g.Y; ++y) {
    acc += cost_wire_3d[col_in + y];
    pref_v[col_p + y + 1] = acc;
  }
}

// Build Z-prefix of via cost: pref_via[l+1, x, y], size [L+1, X, Y]
__global__ void buildPrefVia3dKernel(const float* __restrict__ cost_via_3d,
                                     Grid3DMeta g,
                                     float* __restrict__ pref_via) {
  const size_t plane = static_cast<size_t>(g.X) * g.Y;
  const size_t xy = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (xy >= plane) return;
  pref_via[xy] = 0.0f;
  float acc = 0.0f;
  for (int l = 0; l < g.L; ++l) {
    acc += cost_via_3d[static_cast<size_t>(l) * plane + xy];
    pref_via[static_cast<size_t>(l + 1) * plane + xy] = acc;
  }
}

__device__ __forceinline__ float querySegH(const float* __restrict__ pref_h,
                                           int l, int y, int x_lo, int x_hi, int X, int Y) {
  if (x_hi <= x_lo) return 0.0f;
  const size_t row_p = (static_cast<size_t>(l) * Y + y) * (X + 1);
  // Half-endpoint GCell boundary integral matching InCellUsage.cuh
  return 0.5f * ((pref_h[row_p + x_hi + 1] - pref_h[row_p + x_lo]) +
                 (pref_h[row_p + x_hi] - pref_h[row_p + x_lo + 1]));
}

__device__ __forceinline__ float querySegV(const float* __restrict__ pref_v,
                                           int l, int x, int y_lo, int y_hi, int X, int Y) {
  if (y_hi <= y_lo) return 0.0f;
  const size_t col_p = (static_cast<size_t>(l) * X + x) * (Y + 1);
  return 0.5f * ((pref_v[col_p + y_hi + 1] - pref_v[col_p + y_lo]) +
                 (pref_v[col_p + y_hi] - pref_v[col_p + y_lo + 1]));
}

__device__ __forceinline__ float queryViaStack(const float* __restrict__ pref_via,
                                               int l1, int l2, int x, int y, size_t plane, int Y) {
  if (l1 == l2) return 0.0f;
  const int lo = min(l1, l2);
  const int hi = max(l1, l2);
  const size_t xy = static_cast<size_t>(x) * Y + y;
  return pref_via[static_cast<size_t>(hi) * plane + xy] -
         pref_via[static_cast<size_t>(lo) * plane + xy];
}

__device__ __forceinline__ void scatterDiffSegH(float* __restrict__ diff_h,
                                                int l, int y, int xa, int xb,
                                                int X, int Y, float w) {
  const int lo = min(xa, xb);
  const int hi = max(xa, xb);
  if (hi <= lo || w == 0.0f) return;
  const size_t row_d = (static_cast<size_t>(l) * Y + y) * (X + 1);
  const float hw = 0.5f * w;
  atomicAdd(&diff_h[row_d + lo], hw);
  atomicAdd(&diff_h[row_d + lo + 1], hw);
  atomicAdd(&diff_h[row_d + hi], -hw);
  atomicAdd(&diff_h[row_d + hi + 1], -hw);
}

__device__ __forceinline__ void scatterDiffSegV(float* __restrict__ diff_v,
                                                int l, int x, int ya, int yb,
                                                int X, int Y, float w) {
  const int lo = min(ya, yb);
  const int hi = max(ya, yb);
  if (hi <= lo || w == 0.0f) return;
  const size_t col_d = (static_cast<size_t>(l) * X + x) * (Y + 1);
  const float hw = 0.5f * w;
  atomicAdd(&diff_v[col_d + lo], hw);
  atomicAdd(&diff_v[col_d + lo + 1], hw);
  atomicAdd(&diff_v[col_d + hi], -hw);
  atomicAdd(&diff_v[col_d + hi + 1], -hw);
}

// Exact GCell-edge [lo .. hi - 1] query & scatter matching CUGR/GPUGR wires[lo..hi-1]
__device__ __forceinline__ float queryEdgeSegH(const float* __restrict__ pref_h,
                                               int l, int y, int x_lo, int x_hi, int X, int Y) {
  if (x_hi <= x_lo) return 0.0f;
  const size_t row_p = (static_cast<size_t>(l) * Y + y) * (X + 1);
  return pref_h[row_p + x_hi] - pref_h[row_p + x_lo];
}

__device__ __forceinline__ float queryEdgeSegV(const float* __restrict__ pref_v,
                                               int l, int x, int y_lo, int y_hi, int X, int Y) {
  if (y_hi <= y_lo) return 0.0f;
  const size_t col_p = (static_cast<size_t>(l) * X + x) * (Y + 1);
  return pref_v[col_p + y_hi] - pref_v[col_p + y_lo];
}

__device__ __forceinline__ void scatterEdgeDiffSegH(float* __restrict__ diff_h,
                                                    int l, int y, int xa, int xb,
                                                    int X, int Y, float w) {
  const int lo = min(xa, xb);
  const int hi = max(xa, xb);
  if (hi <= lo || w == 0.0f) return;
  const size_t row_d = (static_cast<size_t>(l) * Y + y) * (X + 1);
  atomicAdd(&diff_h[row_d + lo], w);
  atomicAdd(&diff_h[row_d + hi], -w);
}

__device__ __forceinline__ void scatterEdgeDiffSegV(float* __restrict__ diff_v,
                                                    int l, int x, int ya, int yb,
                                                    int X, int Y, float w) {
  const int lo = min(ya, yb);
  const int hi = max(ya, yb);
  if (hi <= lo || w == 0.0f) return;
  const size_t col_d = (static_cast<size_t>(l) * X + x) * (Y + 1);
  atomicAdd(&diff_v[col_d + lo], w);
  atomicAdd(&diff_v[col_d + hi], -w);
}

__device__ __forceinline__ void addViaStackAtomic(float* __restrict__ via_cnt_3d,
                                                  int l1, int l2, int x, int y,
                                                  size_t plane, int Y, float delta) {
  if (l1 == l2 || delta == 0.0f) return;
  const int lo = min(l1, l2);
  const int hi = max(l1, l2);
  const size_t xy = static_cast<size_t>(x) * Y + y;
  atomicAdd(&via_cnt_3d[static_cast<size_t>(lo) * plane + xy], delta);
  atomicAdd(&via_cnt_3d[static_cast<size_t>(hi) * plane + xy], delta);
  for (int l = lo + 1; l < hi; ++l) {
    atomicAdd(&via_cnt_3d[static_cast<size_t>(l) * plane + xy], 2.0f * delta);
  }
}

// ============================================================================
// GEAR 1: Matrix-Free All-Parallel 3D DGR L-Pattern Forward + Demand Scatter
// ============================================================================
__global__ void dgrSoftLPatternForwardScatterKernel(
    const float* __restrict__ newx,
    const float* __restrict__ newy,
    const int32_t* __restrict__ flat_from,
    const int32_t* __restrict__ flat_to,
    const int32_t* __restrict__ vtx_tree_deg,
    int num_pins,
    int num_edges,
    Grid3DMeta g,
    const float* __restrict__ cost_wire_3d,
    const float* __restrict__ pref_h,
    const float* __restrict__ pref_v,
    const float* __restrict__ pref_via,
    float dgr_rel_tau,
    bool scatter_demand,
    float* __restrict__ diff_h,          // [L, Y, X+1]
    float* __restrict__ diff_v,          // [L, X, Y+1]
    float* __restrict__ next_via_cnt_3d, // [L, X, Y]
    float* __restrict__ out_soft_weights,// [num_edges, 2]
    int32_t* __restrict__ out_l_dirs     // [num_edges]
) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= num_edges) return;

  const int u = flat_from[e];
  const int v = flat_to[e];
  const float x1 = newx[u];
  const float y1 = newy[u];
  const float x2 = newx[v];
  const float y2 = newy[v];

  const bool geom_straight = (fabsf(x1 - x2) < 1.0e-4f) || (fabsf(y1 - y2) < 1.0e-4f);
  const int gx1 = coordToBin(x1, g.xl, g.inv_gw, g.X);
  const int gy1 = coordToBin(y1, g.yl, g.inv_gh, g.Y);
  const int gx2 = coordToBin(x2, g.xl, g.inv_gw, g.X);
  const int gy2 = coordToBin(y2, g.yl, g.inv_gh, g.Y);
  const size_t plane = static_cast<size_t>(g.X) * g.Y;

  const float u_pin_scale = (u < num_pins) ? (1.0f / fmaxf(static_cast<float>(vtx_tree_deg[u]), 1.0f)) : 0.0f;
  const float v_pin_scale = (v < num_pins) ? (1.0f / fmaxf(static_cast<float>(vtx_tree_deg[v]), 1.0f)) : 0.0f;

  // Case 1: Intra-GCell edge (gx1 == gx2 && gy1 == gy2)
  if (gx1 == gx2 && gy1 == gy2) {
    if (geom_straight || g.n_h == 0 || g.n_v == 0) {
      out_soft_weights[2 * e + 0] = 1.0f;
      out_soft_weights[2 * e + 1] = 0.0f;
      out_l_dirs[e] = kDirStraight;
      return;
    }
    // Sub-GCell diagonal: compare best local H vs V layer costs
    float min_ch = 1.0e30f;
    float min_cv = 1.0e30f;
    const size_t xy = static_cast<size_t>(gx1) * g.Y + gy1;
    for (int a = 0; a < g.n_h; ++a) {
      min_ch = fminf(min_ch, cost_wire_3d[static_cast<size_t>(g.h_layers[a]) * plane + xy]);
    }
    for (int b = 0; b < g.n_v; ++b) {
      min_cv = fminf(min_cv, cost_wire_3d[static_cast<size_t>(g.v_layers[b]) * plane + xy]);
    }
    const float fx = fabsf(x2 - x1) * g.inv_gw;
    const float fy = fabsf(y2 - y1) * g.inv_gh;
    const float ch = fx * min_ch + fy * min_cv;
    const float cv = fy * min_cv + fx * min_ch;
    // Within a uniform GCell ch == cv => exact (0.5, 0.5)!
    const float tau = fmaxf(dgr_rel_tau * (ch + cv), 0.25f);
    const float ph = fastSigmoid((cv - ch) / tau);
    out_soft_weights[2 * e + 0] = ph;
    out_soft_weights[2 * e + 1] = 1.0f - ph;
    out_l_dirs[e] = (ph >= 0.5f) ? kDirHFirst : kDirVFirst;
    return;
  }

  const int x_lo = min(gx1, gx2);
  const int x_hi = max(gx1, gx2);
  const int y_lo = min(gy1, gy2);
  const int y_hi = max(gy1, gy2);

  // Case 2: Straight H across GCells (gy1 == gy2, gx1 != gx2)
  if (gy1 == gy2) {
    if (g.n_h > 0) {
      float c_arr[kMaxDirLayers];
      float c_min = 1.0e30f;
      for (int a = 0; a < g.n_h; ++a) {
        const int lh = g.h_layers[a];
        float c = querySegH(pref_h, lh, gy1, x_lo, x_hi, g.X, g.Y);
        if (u_pin_scale > 0.0f) c += u_pin_scale * queryViaStack(pref_via, 0, lh, gx1, gy1, plane, g.Y);
        if (v_pin_scale > 0.0f) c += v_pin_scale * queryViaStack(pref_via, 0, lh, gx2, gy2, plane, g.Y);
        c_arr[a] = c;
        c_min = fminf(c_min, c);
      }
      const float tau = fmaxf(dgr_rel_tau, 0.15f);
      float z_sum = 0.0f;
      for (int a = 0; a < g.n_h; ++a) {
        c_arr[a] = expf(-fminf((c_arr[a] - c_min) / tau, 20.0f));
        z_sum += c_arr[a];
      }
      const float inv_z = 1.0f / fmaxf(z_sum, 1.0e-12f);
      if (scatter_demand) {
        for (int a = 0; a < g.n_h; ++a) {
          const float prob = c_arr[a] * inv_z;
          if (prob < 1.0e-4f) continue;
          const int lh = g.h_layers[a];
          scatterDiffSegH(diff_h, lh, gy1, x_lo, x_hi, g.X, g.Y, prob);
          if (u_pin_scale > 0.0f) addViaStackAtomic(next_via_cnt_3d, 0, lh, gx1, gy1, plane, g.Y, prob * u_pin_scale);
          if (v_pin_scale > 0.0f) addViaStackAtomic(next_via_cnt_3d, 0, lh, gx2, gy2, plane, g.Y, prob * v_pin_scale);
        }
      }
    }
    if (geom_straight || g.n_v == 0) {
      out_soft_weights[2 * e + 0] = 1.0f;
      out_soft_weights[2 * e + 1] = 0.0f;
      out_l_dirs[e] = geom_straight ? kDirStraight : kDirHFirst;
    } else {
      // Sub-GCell Y offset across GCell X span: compare vertical corner at gx2 vs gx1
      float min_v1 = 1.0e30f, min_v2 = 1.0e30f;
      for (int b = 0; b < g.n_v; ++b) {
        const size_t loff = static_cast<size_t>(g.v_layers[b]) * plane;
        min_v1 = fminf(min_v1, cost_wire_3d[loff + static_cast<size_t>(gx1) * g.Y + gy1]);
        min_v2 = fminf(min_v2, cost_wire_3d[loff + static_cast<size_t>(gx2) * g.Y + gy1]);
      }
      const float fy = fabsf(y2 - y1) * g.inv_gh;
      const float ph = fastSigmoid(fy * (min_v1 - min_v2) / fmaxf(dgr_rel_tau, 0.15f));
      out_soft_weights[2 * e + 0] = ph;
      out_soft_weights[2 * e + 1] = 1.0f - ph;
      out_l_dirs[e] = (ph >= 0.5f) ? kDirHFirst : kDirVFirst;
    }
    return;
  }

  // Case 3: Straight V across GCells (gx1 == gx2, gy1 != gy2)
  if (gx1 == gx2) {
    if (g.n_v > 0) {
      float c_arr[kMaxDirLayers];
      float c_min = 1.0e30f;
      for (int b = 0; b < g.n_v; ++b) {
        const int lv = g.v_layers[b];
        float c = querySegV(pref_v, lv, gx1, y_lo, y_hi, g.X, g.Y);
        if (u_pin_scale > 0.0f) c += u_pin_scale * queryViaStack(pref_via, 0, lv, gx1, gy1, plane, g.Y);
        if (v_pin_scale > 0.0f) c += v_pin_scale * queryViaStack(pref_via, 0, lv, gx2, gy2, plane, g.Y);
        c_arr[b] = c;
        c_min = fminf(c_min, c);
      }
      const float tau = fmaxf(dgr_rel_tau, 0.15f);
      float z_sum = 0.0f;
      for (int b = 0; b < g.n_v; ++b) {
        c_arr[b] = expf(-fminf((c_arr[b] - c_min) / tau, 20.0f));
        z_sum += c_arr[b];
      }
      const float inv_z = 1.0f / fmaxf(z_sum, 1.0e-12f);
      if (scatter_demand) {
        for (int b = 0; b < g.n_v; ++b) {
          const float prob = c_arr[b] * inv_z;
          if (prob < 1.0e-4f) continue;
          const int lv = g.v_layers[b];
          scatterDiffSegV(diff_v, lv, gx1, y_lo, y_hi, g.X, g.Y, prob);
          if (u_pin_scale > 0.0f) addViaStackAtomic(next_via_cnt_3d, 0, lv, gx1, gy1, plane, g.Y, prob * u_pin_scale);
          if (v_pin_scale > 0.0f) addViaStackAtomic(next_via_cnt_3d, 0, lv, gx2, gy2, plane, g.Y, prob * v_pin_scale);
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
        min_h1 = fminf(min_h1, cost_wire_3d[loff + static_cast<size_t>(gx1) * g.Y + gy1]);
        min_h2 = fminf(min_h2, cost_wire_3d[loff + static_cast<size_t>(gx1) * g.Y + gy2]);
      }
      const float fx = fabsf(x2 - x1) * g.inv_gw;
      const float ph = fastSigmoid(fx * (min_h2 - min_h1) / fmaxf(dgr_rel_tau, 0.15f));
      out_soft_weights[2 * e + 0] = ph;
      out_soft_weights[2 * e + 1] = 1.0f - ph;
      out_l_dirs[e] = (ph >= 0.5f) ? kDirHFirst : kDirVFirst;
    }
    return;
  }

  // Case 4: General 3D Diagonal Edge (gx1 != gx2 && gy1 != gy2)
  // Evaluate all 2 * n_h * n_v 3D L-pattern candidates in registers!
  float h_leg_y1[kMaxDirLayers];
  float h_leg_y2[kMaxDirLayers];
  float v_leg_x2[kMaxDirLayers];
  float v_leg_x1[kMaxDirLayers];

  for (int a = 0; a < g.n_h; ++a) {
    const int lh = g.h_layers[a];
    h_leg_y1[a] = querySegH(pref_h, lh, gy1, x_lo, x_hi, g.X, g.Y);
    h_leg_y2[a] = querySegH(pref_h, lh, gy2, x_lo, x_hi, g.X, g.Y);
    if (u_pin_scale > 0.0f) h_leg_y1[a] += u_pin_scale * queryViaStack(pref_via, 0, lh, gx1, gy1, plane, g.Y);
    if (v_pin_scale > 0.0f) h_leg_y2[a] += v_pin_scale * queryViaStack(pref_via, 0, lh, gx2, gy2, plane, g.Y);
  }
  for (int b = 0; b < g.n_v; ++b) {
    const int lv = g.v_layers[b];
    v_leg_x2[b] = querySegV(pref_v, lv, gx2, y_lo, y_hi, g.X, g.Y);
    v_leg_x1[b] = querySegV(pref_v, lv, gx1, y_lo, y_hi, g.X, g.Y);
    if (v_pin_scale > 0.0f) v_leg_x2[b] += v_pin_scale * queryViaStack(pref_via, 0, lv, gx2, gy2, plane, g.Y);
    if (u_pin_scale > 0.0f) v_leg_x1[b] += u_pin_scale * queryViaStack(pref_via, 0, lv, gx1, gy1, plane, g.Y);
  }

  float c_min = 1.0e30f;
  for (int a = 0; a < g.n_h; ++a) {
    const int lh = g.h_layers[a];
    for (int b = 0; b < g.n_v; ++b) {
      const int lv = g.v_layers[b];
      const float ch = h_leg_y1[a] + v_leg_x2[b] + queryViaStack(pref_via, lh, lv, gx2, gy1, plane, g.Y);
      const float cv = v_leg_x1[b] + h_leg_y2[a] + queryViaStack(pref_via, lv, lh, gx1, gy2, plane, g.Y);
      c_min = fminf(c_min, fminf(ch, cv));
    }
  }

  // Absolute congestion-excess temperature: base Manhattan wirelength (dx + dy) cancels
  // identically in (c - c_min), so tau must NOT be multiplied by c_min!
  const float tau = fmaxf(dgr_rel_tau, 0.15f);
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
      const float ch = h_leg_y1[a] + v_leg_x2[b] + queryViaStack(pref_via, lh, lv, gx2, gy1, plane, g.Y);
      const float cv = v_leg_x1[b] + h_leg_y2[a] + queryViaStack(pref_via, lv, lh, gx1, gy2, plane, g.Y);
      const float wh = expf(-fminf((ch - c_min) * inv_tau, 20.0f));
      const float wv = expf(-fminf((cv - c_min) * inv_tau, 20.0f));
      z_h += wh;
      z_v += wv;
      q_h_y1[a] += wh;
      q_v_x2[b] += wh;
      q_v_x1[b] += wv;
      q_h_y2[a] += wv;
      if (scatter_demand && lh != lv) {
        const int lo = min(lh, lv);
        const int hi = max(lh, lv);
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

  const float z_tot = fmaxf(z_h + z_v, 1.0e-12f);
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
        scatterDiffSegH(diff_h, lh, gy1, x_lo, x_hi, g.X, g.Y, py1);
        if (u_pin_scale > 0.0f) addViaStackAtomic(next_via_cnt_3d, 0, lh, gx1, gy1, plane, g.Y, py1 * u_pin_scale);
      }
      if (py2 > 1.0e-4f) {
        scatterDiffSegH(diff_h, lh, gy2, x_lo, x_hi, g.X, g.Y, py2);
        if (v_pin_scale > 0.0f) addViaStackAtomic(next_via_cnt_3d, 0, lh, gx2, gy2, plane, g.Y, py2 * v_pin_scale);
      }
    }
    for (int b = 0; b < g.n_v; ++b) {
      const int lv = g.v_layers[b];
      const float px2 = q_v_x2[b] * inv_z;
      const float px1 = q_v_x1[b] * inv_z;
      if (px2 > 1.0e-4f) {
        scatterDiffSegV(diff_v, lv, gx2, y_lo, y_hi, g.X, g.Y, px2);
        if (v_pin_scale > 0.0f) addViaStackAtomic(next_via_cnt_3d, 0, lv, gx2, gy2, plane, g.Y, px2 * v_pin_scale);
      }
      if (px1 > 1.0e-4f) {
        scatterDiffSegV(diff_v, lv, gx1, y_lo, y_hi, g.X, g.Y, px1);
        if (u_pin_scale > 0.0f) addViaStackAtomic(next_via_cnt_3d, 0, lv, gx1, gy1, plane, g.Y, px1 * u_pin_scale);
      }
    }
    for (int l = 0; l < g.L; ++l) {
      const float vc1 = via_c1[l] * inv_z;
      const float vc2 = via_c2[l] * inv_z;
      if (vc1 > 1.0e-4f)
        atomicAdd(&next_via_cnt_3d[static_cast<size_t>(l) * plane + static_cast<size_t>(gx2) * g.Y + gy1], vc1);
      if (vc2 > 1.0e-4f)
        atomicAdd(&next_via_cnt_3d[static_cast<size_t>(l) * plane + static_cast<size_t>(gx1) * g.Y + gy2], vc2);
    }
  }
}

__global__ void scanDiffHBlendKernel(const float* __restrict__ diff_h,
                                     Grid3DMeta g,
                                     float alpha,
                                     float* __restrict__ raw_wire_dmd_3d) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_rows = g.L * g.Y;
  if (tid >= total_rows) return;
  const int l = tid / g.Y;
  const int y = tid % g.Y;
  if (!g.layer_is_h[l] || l < g.l_start) return;

  const size_t plane = static_cast<size_t>(g.X) * g.Y;
  const size_t row_d = (static_cast<size_t>(l) * g.Y + y) * (g.X + 1);
  const size_t layer_off = static_cast<size_t>(l) * plane;
  float acc = 0.0f;
  for (int x = 0; x < g.X; ++x) {
    acc += diff_h[row_d + x];
    const size_t idx = layer_off + static_cast<size_t>(x) * g.Y + y;
    const float cur = fmaxf(acc, 0.0f);
    raw_wire_dmd_3d[idx] = (1.0f - alpha) * raw_wire_dmd_3d[idx] + alpha * cur;
  }
}

__global__ void scanDiffVBlendKernel(const float* __restrict__ diff_v,
                                     Grid3DMeta g,
                                     float alpha,
                                     float* __restrict__ raw_wire_dmd_3d) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_cols = g.L * g.X;
  if (tid >= total_cols) return;
  const int l = tid / g.X;
  const int x = tid % g.X;
  if (g.layer_is_h[l] || l < g.l_start) return;

  const size_t plane = static_cast<size_t>(g.X) * g.Y;
  const size_t col_d = (static_cast<size_t>(l) * g.X + x) * (g.Y + 1);
  const size_t col_out = static_cast<size_t>(l) * plane + static_cast<size_t>(x) * g.Y;
  float acc = 0.0f;
  for (int y = 0; y < g.Y; ++y) {
    acc += diff_v[col_d + y];
    const float cur = fmaxf(acc, 0.0f);
    raw_wire_dmd_3d[col_out + y] = (1.0f - alpha) * raw_wire_dmd_3d[col_out + y] + alpha * cur;
  }
}

__global__ void blendViaCntKernel(const float* __restrict__ base_via_cnt_3d,
                                  const float* __restrict__ next_via_cnt_3d,
                                  size_t tot,
                                  float alpha,
                                  float* __restrict__ via_cnt_3d) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= tot) return;
  const float target = base_via_cnt_3d[idx] + next_via_cnt_3d[idx];
  via_cnt_3d[idx] = (1.0f - alpha) * via_cnt_3d[idx] + alpha * target;
}

// ============================================================================
// GEAR 2: Discrete 3D L/Z Pattern + 9-Color Disjoint X-Z-Y-Z BSP Maze RRR
// ============================================================================

__device__ __forceinline__ void addSegHAtomic(float* __restrict__ raw_wire_dmd_3d,
                                              int l, int y, int xa, int xb,
                                              size_t plane, int Y, float delta) {
  const int lo = min(xa, xb);
  const int hi = max(xa, xb);
  if (hi <= lo || delta == 0.0f) return;
  const size_t layer_off = static_cast<size_t>(l) * plane;
  atomicAdd(&raw_wire_dmd_3d[layer_off + static_cast<size_t>(lo) * Y + y], 0.5f * delta);
  for (int x = lo + 1; x < hi; ++x) {
    atomicAdd(&raw_wire_dmd_3d[layer_off + static_cast<size_t>(x) * Y + y], delta);
  }
  atomicAdd(&raw_wire_dmd_3d[layer_off + static_cast<size_t>(hi) * Y + y], 0.5f * delta);
}

__device__ __forceinline__ void addSegVAtomic(float* __restrict__ raw_wire_dmd_3d,
                                              int l, int x, int ya, int yb,
                                              size_t plane, int Y, float delta) {
  const int lo = min(ya, yb);
  const int hi = max(ya, yb);
  if (hi <= lo || delta == 0.0f) return;
  const size_t col_off = static_cast<size_t>(l) * plane + static_cast<size_t>(x) * Y;
  atomicAdd(&raw_wire_dmd_3d[col_off + lo], 0.5f * delta);
  for (int y = lo + 1; y < hi; ++y) {
    atomicAdd(&raw_wire_dmd_3d[col_off + y], delta);
  }
  atomicAdd(&raw_wire_dmd_3d[col_off + hi], 0.5f * delta);
}

__device__ __forceinline__ void applyCompactRouteDelta(
    const CompactRoute& rt,
    const MazeSeg* __restrict__ maze_segs,
    int gx1, int gy1, int gx2, int gy2,
    float u_pin_scale, float v_pin_scale,
    Grid3DMeta g,
    float delta,
    float* __restrict__ raw_wire_dmd_3d,
    float* __restrict__ via_cnt_3d) {
  const size_t plane = static_cast<size_t>(g.X) * g.Y;
  if (rt.route_type == 0) return;

  if (rt.route_type == 1) {
    addSegHAtomic(raw_wire_dmd_3d, rt.l1, gy1, gx1, gx2, plane, g.Y, delta);
    if (u_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, rt.l1, gx1, gy1, plane, g.Y, delta * u_pin_scale);
    if (v_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, rt.l1, gx2, gy2, plane, g.Y, delta * v_pin_scale);
  } else if (rt.route_type == 2) {
    addSegVAtomic(raw_wire_dmd_3d, rt.l1, gx1, gy1, gy2, plane, g.Y, delta);
    if (u_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, rt.l1, gx1, gy1, plane, g.Y, delta * u_pin_scale);
    if (v_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, rt.l1, gx2, gy2, plane, g.Y, delta * v_pin_scale);
  } else if (rt.route_type == 3) {
    // H-first: (gx1,gy1)->(gx2,gy1) on l1, (gx2,gy1)->(gx2,gy2) on l2
    addSegHAtomic(raw_wire_dmd_3d, rt.l1, gy1, gx1, gx2, plane, g.Y, delta);
    addSegVAtomic(raw_wire_dmd_3d, rt.l2, gx2, gy1, gy2, plane, g.Y, delta);
    addViaStackAtomic(via_cnt_3d, rt.l1, rt.l2, gx2, gy1, plane, g.Y, delta);
    if (u_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, rt.l1, gx1, gy1, plane, g.Y, delta * u_pin_scale);
    if (v_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, rt.l2, gx2, gy2, plane, g.Y, delta * v_pin_scale);
  } else if (rt.route_type == 4) {
    // V-first: (gx1,gy1)->(gx1,gy2) on l1, (gx1,gy2)->(gx2,gy2) on l2
    addSegVAtomic(raw_wire_dmd_3d, rt.l1, gx1, gy1, gy2, plane, g.Y, delta);
    addSegHAtomic(raw_wire_dmd_3d, rt.l2, gy2, gx1, gx2, plane, g.Y, delta);
    addViaStackAtomic(via_cnt_3d, rt.l1, rt.l2, gx1, gy2, plane, g.Y, delta);
    if (u_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, rt.l1, gx1, gy1, plane, g.Y, delta * u_pin_scale);
    if (v_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, rt.l2, gx2, gy2, plane, g.Y, delta * v_pin_scale);
  } else if (rt.route_type == 5) {
    // Z H-V-H via xm = rt.mid
    const int xm = rt.mid;
    addSegHAtomic(raw_wire_dmd_3d, rt.l1, gy1, gx1, xm, plane, g.Y, delta);
    addSegVAtomic(raw_wire_dmd_3d, rt.l2, xm, gy1, gy2, plane, g.Y, delta);
    addSegHAtomic(raw_wire_dmd_3d, rt.l3, gy2, xm, gx2, plane, g.Y, delta);
    addViaStackAtomic(via_cnt_3d, rt.l1, rt.l2, xm, gy1, plane, g.Y, delta);
    addViaStackAtomic(via_cnt_3d, rt.l2, rt.l3, xm, gy2, plane, g.Y, delta);
    if (u_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, rt.l1, gx1, gy1, plane, g.Y, delta * u_pin_scale);
    if (v_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, rt.l3, gx2, gy2, plane, g.Y, delta * v_pin_scale);
  } else if (rt.route_type == 6) {
    // Z V-H-V via ym = rt.mid
    const int ym = rt.mid;
    addSegVAtomic(raw_wire_dmd_3d, rt.l1, gx1, gy1, ym, plane, g.Y, delta);
    addSegHAtomic(raw_wire_dmd_3d, rt.l2, ym, gx1, gx2, plane, g.Y, delta);
    addSegVAtomic(raw_wire_dmd_3d, rt.l3, gx2, ym, gy2, plane, g.Y, delta);
    addViaStackAtomic(via_cnt_3d, rt.l1, rt.l2, gx1, ym, plane, g.Y, delta);
    addViaStackAtomic(via_cnt_3d, rt.l2, rt.l3, gx2, ym, plane, g.Y, delta);
    if (u_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, rt.l1, gx1, gy1, plane, g.Y, delta * u_pin_scale);
    if (v_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, rt.l3, gx2, gy2, plane, g.Y, delta * v_pin_scale);
  } else if (rt.route_type == 7 && rt.maze_slot >= 0) {
    const MazeSeg* segs = maze_segs + static_cast<size_t>(rt.maze_slot) * kMaxMazeSegsPerEdge;
    for (int s = 0; s < static_cast<int>(rt.seg_cnt); ++s) {
      const MazeSeg ms = segs[s];
      if (ms.layer_from == ms.layer_to) {
        if (g.layer_is_h[ms.layer_from]) {
          addSegHAtomic(raw_wire_dmd_3d, ms.layer_from, ms.y1, ms.x1, ms.end_coord, plane, g.Y, delta);
        } else {
          addSegVAtomic(raw_wire_dmd_3d, ms.layer_from, ms.x1, ms.y1, ms.end_coord, plane, g.Y, delta);
        }
      } else {
        addViaStackAtomic(via_cnt_3d, ms.layer_from, ms.layer_to, ms.x1, ms.y1, plane, g.Y, delta);
      }
    }
    if (u_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, rt.l1, gx1, gy1, plane, g.Y, delta * u_pin_scale);
    if (v_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, rt.l2, gx2, gy2, plane, g.Y, delta * v_pin_scale);
  }
}

// Batched 3D L/Z Pattern Routing (evaluates L + optional Z trunks in O(n_h + n_v) per trunk)
__global__ void route3dLzBatchKernel(
    const float* __restrict__ newx,
    const float* __restrict__ newy,
    const int32_t* __restrict__ flat_from,
    const int32_t* __restrict__ flat_to,
    const int32_t* __restrict__ vtx_tree_deg,
    int num_pins,
    int num_edges,
    int batch_id,
    int num_batches,
    bool enable_z,
    Grid3DMeta g,
    const float* __restrict__ pref_h,
    const float* __restrict__ pref_v,
    const float* __restrict__ pref_via,
    CompactRoute* __restrict__ routes,
    int32_t* __restrict__ out_l_dirs,
    float* __restrict__ diff_h,
    float* __restrict__ diff_v,
    float* __restrict__ via_cnt_3d) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= num_edges) return;

  const int u = flat_from[e];
  const int v = flat_to[e];
  const float x1 = newx[u];
  const float y1 = newy[u];
  const float x2 = newx[v];
  const float y2 = newy[v];
  const bool geom_straight = (fabsf(x2 - x1) < 1.0e-4f) || (fabsf(y2 - y1) < 1.0e-4f);
  const int gx1 = coordToBin(x1, g.xl, g.inv_gw, g.X);
  const int gy1 = coordToBin(y1, g.yl, g.inv_gh, g.Y);
  const int gx2 = coordToBin(x2, g.xl, g.inv_gw, g.X);
  const int gy2 = coordToBin(y2, g.yl, g.inv_gh, g.Y);

  const int hval = (((gx1 + gx2) * 7 + (gy1 + gy2) * 13 + e) & 0x7fffffff) % num_batches;
  if (hval != batch_id) return;

  const size_t plane = static_cast<size_t>(g.X) * g.Y;
  const float u_pin_scale = (u < num_pins) ? (1.0f / fmaxf(static_cast<float>(vtx_tree_deg[u]), 1.0f)) : 0.0f;
  const float v_pin_scale = (v < num_pins) ? (1.0f / fmaxf(static_cast<float>(vtx_tree_deg[v]), 1.0f)) : 0.0f;

  CompactRoute best{};
  best.route_type = 0;
  best.maze_slot = -1;

  if (gx1 == gx2 && gy1 == gy2) {
    routes[e] = best;
    if (out_l_dirs != nullptr) out_l_dirs[e] = geom_straight ? kDirStraight : kDirHFirst;
    return;
  }

  const int x_lo = min(gx1, gx2);
  const int x_hi = max(gx1, gx2);
  const int y_lo = min(gy1, gy2);
  const int y_hi = max(gy1, gy2);

  if (gy1 == gy2) {
    float best_c = 1.0e30f;
    int best_l = (g.n_h > 0) ? g.h_layers[0] : g.l_start;
    for (int a = 0; a < g.n_h; ++a) {
      const int lh = g.h_layers[a];
      float c = enable_z ? querySegH(pref_h, lh, gy1, x_lo, x_hi, g.X, g.Y)
                         : queryEdgeSegH(pref_h, lh, gy1, x_lo, x_hi, g.X, g.Y);
      if (u_pin_scale > 0.0f) c += u_pin_scale * queryViaStack(pref_via, 0, lh, gx1, gy1, plane, g.Y);
      if (v_pin_scale > 0.0f) c += v_pin_scale * queryViaStack(pref_via, 0, lh, gx2, gy2, plane, g.Y);
      if (c < best_c) { best_c = c; best_l = lh; }
    }
    best.route_type = 1;
    best.l1 = static_cast<uint8_t>(best_l);
    routes[e] = best;
    if (out_l_dirs != nullptr) out_l_dirs[e] = geom_straight ? kDirStraight : kDirHFirst;
    if (enable_z)
      scatterDiffSegH(diff_h, best_l, gy1, x_lo, x_hi, g.X, g.Y, 1.0f);
    else
      scatterEdgeDiffSegH(diff_h, best_l, gy1, x_lo, x_hi, g.X, g.Y, 1.0f);
    if (u_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, best_l, gx1, gy1, plane, g.Y, u_pin_scale);
    if (v_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, best_l, gx2, gy2, plane, g.Y, v_pin_scale);
    return;
  }

  if (gx1 == gx2) {
    float best_c = 1.0e30f;
    int best_l = (g.n_v > 0) ? g.v_layers[0] : g.l_start;
    for (int b = 0; b < g.n_v; ++b) {
      const int lv = g.v_layers[b];
      float c = enable_z ? querySegV(pref_v, lv, gx1, y_lo, y_hi, g.X, g.Y)
                         : queryEdgeSegV(pref_v, lv, gx1, y_lo, y_hi, g.X, g.Y);
      if (u_pin_scale > 0.0f) c += u_pin_scale * queryViaStack(pref_via, 0, lv, gx1, gy1, plane, g.Y);
      if (v_pin_scale > 0.0f) c += v_pin_scale * queryViaStack(pref_via, 0, lv, gx2, gy2, plane, g.Y);
      if (c < best_c) { best_c = c; best_l = lv; }
    }
    best.route_type = 2;
    best.l1 = static_cast<uint8_t>(best_l);
    routes[e] = best;
    if (out_l_dirs != nullptr) out_l_dirs[e] = geom_straight ? kDirStraight : kDirVFirst;
    if (enable_z)
      scatterDiffSegV(diff_v, best_l, gx1, y_lo, y_hi, g.X, g.Y, 1.0f);
    else
      scatterEdgeDiffSegV(diff_v, best_l, gx1, y_lo, y_hi, g.X, g.Y, 1.0f);
    if (u_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, best_l, gx1, gy1, plane, g.Y, u_pin_scale);
    if (v_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, best_l, gx2, gy2, plane, g.Y, v_pin_scale);
    return;
  }

  // Evaluate 3D L-candidates first
  float best_cost = 1.0e30f;
  best.route_type = 3;
  best.l1 = static_cast<uint8_t>((g.n_h > 0) ? g.h_layers[0] : g.l_start);
  best.l2 = static_cast<uint8_t>((g.n_v > 0) ? g.v_layers[0] : g.l_start);

  for (int a = 0; a < g.n_h; ++a) {
    const int lh = g.h_layers[a];
    const float hy1 = (enable_z ? querySegH(pref_h, lh, gy1, x_lo, x_hi, g.X, g.Y)
                                : queryEdgeSegH(pref_h, lh, gy1, x_lo, x_hi, g.X, g.Y)) +
                      (u_pin_scale > 0.0f ? u_pin_scale * queryViaStack(pref_via, 0, lh, gx1, gy1, plane, g.Y) : 0.0f);
    const float hy2 = (enable_z ? querySegH(pref_h, lh, gy2, x_lo, x_hi, g.X, g.Y)
                                : queryEdgeSegH(pref_h, lh, gy2, x_lo, x_hi, g.X, g.Y)) +
                      (v_pin_scale > 0.0f ? v_pin_scale * queryViaStack(pref_via, 0, lh, gx2, gy2, plane, g.Y) : 0.0f);
    for (int b = 0; b < g.n_v; ++b) {
      const int lv = g.v_layers[b];
      const float vx2 = (enable_z ? querySegV(pref_v, lv, gx2, y_lo, y_hi, g.X, g.Y)
                                  : queryEdgeSegV(pref_v, lv, gx2, y_lo, y_hi, g.X, g.Y)) +
                        (v_pin_scale > 0.0f ? v_pin_scale * queryViaStack(pref_via, 0, lv, gx2, gy2, plane, g.Y) : 0.0f);
      const float vx1 = (enable_z ? querySegV(pref_v, lv, gx1, y_lo, y_hi, g.X, g.Y)
                                  : queryEdgeSegV(pref_v, lv, gx1, y_lo, y_hi, g.X, g.Y)) +
                        (u_pin_scale > 0.0f ? u_pin_scale * queryViaStack(pref_via, 0, lv, gx1, gy1, plane, g.Y) : 0.0f);

      const float ch = hy1 + vx2 + queryViaStack(pref_via, lh, lv, gx2, gy1, plane, g.Y);
      if (ch < best_cost) {
        best_cost = ch;
        best.route_type = 3;
        best.l1 = static_cast<uint8_t>(lh);
        best.l2 = static_cast<uint8_t>(lv);
      }
      const float cv = vx1 + hy2 + queryViaStack(pref_via, lv, lh, gx1, gy2, plane, g.Y);
      if (cv < best_cost) {
        best_cost = cv;
        best.route_type = 4;
        best.l1 = static_cast<uint8_t>(lv);
        best.l2 = static_cast<uint8_t>(lh);
      }
    }
  }

  // Evaluate 3D Z-candidates (up to 6 H-V-H trunks and 6 V-H-V trunks) when enabled
  const int dx = x_hi - x_lo;
  const int dy = y_hi - y_lo;
  if (enable_z && dx >= 2 && g.n_h > 0 && g.n_v > 0) {
    const int n_z = min(dx - 1, 6);
    for (int k = 1; k <= n_z; ++k) {
      const int xm = x_lo + (dx * k) / (n_z + 1);
      // Pick best l1 for [gx1..xm] at gy1, best l2 for [gy1..gy2] at xm, best l3 for [xm..gx2] at gy2
      float c1 = 1.0e30f, c2 = 1.0e30f, c3 = 1.0e30f;
      int bl1 = g.h_layers[0], bl2 = g.v_layers[0], bl3 = g.h_layers[0];
      for (int a = 0; a < g.n_h; ++a) {
        const int lh = g.h_layers[a];
        float v1 = querySegH(pref_h, lh, gy1, min(gx1, xm), max(gx1, xm), g.X, g.Y);
        if (u_pin_scale > 0.0f) v1 += u_pin_scale * queryViaStack(pref_via, 0, lh, gx1, gy1, plane, g.Y);
        if (v1 < c1) { c1 = v1; bl1 = lh; }
        float v3 = querySegH(pref_h, lh, gy2, min(xm, gx2), max(xm, gx2), g.X, g.Y);
        if (v_pin_scale > 0.0f) v3 += v_pin_scale * queryViaStack(pref_via, 0, lh, gx2, gy2, plane, g.Y);
        if (v3 < c3) { c3 = v3; bl3 = lh; }
      }
      for (int b = 0; b < g.n_v; ++b) {
        const int lv = g.v_layers[b];
        const float v2 = querySegV(pref_v, lv, xm, y_lo, y_hi, g.X, g.Y) +
                         queryViaStack(pref_via, bl1, lv, xm, gy1, plane, g.Y) +
                         queryViaStack(pref_via, lv, bl3, xm, gy2, plane, g.Y);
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
    const int n_z = min(dy - 1, 6);
    for (int k = 1; k <= n_z; ++k) {
      const int ym = y_lo + (dy * k) / (n_z + 1);
      float c1 = 1.0e30f, c2 = 1.0e30f, c3 = 1.0e30f;
      int bl1 = g.v_layers[0], bl2 = g.h_layers[0], bl3 = g.v_layers[0];
      for (int b = 0; b < g.n_v; ++b) {
        const int lv = g.v_layers[b];
        float v1 = querySegV(pref_v, lv, gx1, min(gy1, ym), max(gy1, ym), g.X, g.Y);
        if (u_pin_scale > 0.0f) v1 += u_pin_scale * queryViaStack(pref_via, 0, lv, gx1, gy1, plane, g.Y);
        if (v1 < c1) { c1 = v1; bl1 = lv; }
        float v3 = querySegV(pref_v, lv, gx2, min(ym, gy2), max(ym, gy2), g.X, g.Y);
        if (v_pin_scale > 0.0f) v3 += v_pin_scale * queryViaStack(pref_via, 0, lv, gx2, gy2, plane, g.Y);
        if (v3 < c3) { c3 = v3; bl3 = lv; }
      }
      for (int a = 0; a < g.n_h; ++a) {
        const int lh = g.h_layers[a];
        const float v2 = querySegH(pref_h, lh, ym, x_lo, x_hi, g.X, g.Y) +
                         queryViaStack(pref_via, bl1, lh, gx1, ym, plane, g.Y) +
                         queryViaStack(pref_via, lh, bl3, gx2, ym, plane, g.Y);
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

  // Commit into difference arrays & via_cnt_3d
  if (best.route_type == 3) {
    if (enable_z) {
      scatterDiffSegH(diff_h, best.l1, gy1, x_lo, x_hi, g.X, g.Y, 1.0f);
      scatterDiffSegV(diff_v, best.l2, gx2, y_lo, y_hi, g.X, g.Y, 1.0f);
    } else {
      scatterEdgeDiffSegH(diff_h, best.l1, gy1, x_lo, x_hi, g.X, g.Y, 1.0f);
      scatterEdgeDiffSegV(diff_v, best.l2, gx2, y_lo, y_hi, g.X, g.Y, 1.0f);
    }
    addViaStackAtomic(via_cnt_3d, best.l1, best.l2, gx2, gy1, plane, g.Y, 1.0f);
    if (u_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, best.l1, gx1, gy1, plane, g.Y, u_pin_scale);
    if (v_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, best.l2, gx2, gy2, plane, g.Y, v_pin_scale);
  } else if (best.route_type == 4) {
    if (enable_z) {
      scatterDiffSegV(diff_v, best.l1, gx1, y_lo, y_hi, g.X, g.Y, 1.0f);
      scatterDiffSegH(diff_h, best.l2, gy2, x_lo, x_hi, g.X, g.Y, 1.0f);
    } else {
      scatterEdgeDiffSegV(diff_v, best.l1, gx1, y_lo, y_hi, g.X, g.Y, 1.0f);
      scatterEdgeDiffSegH(diff_h, best.l2, gy2, x_lo, x_hi, g.X, g.Y, 1.0f);
    }
    addViaStackAtomic(via_cnt_3d, best.l1, best.l2, gx1, gy2, plane, g.Y, 1.0f);
    if (u_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, best.l1, gx1, gy1, plane, g.Y, u_pin_scale);
    if (v_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, best.l2, gx2, gy2, plane, g.Y, v_pin_scale);
  } else if (best.route_type == 5) {
    const int xm = best.mid;
    scatterDiffSegH(diff_h, best.l1, gy1, gx1, xm, g.X, g.Y, 1.0f);
    scatterDiffSegV(diff_v, best.l2, xm, y_lo, y_hi, g.X, g.Y, 1.0f);
    scatterDiffSegH(diff_h, best.l3, gy2, xm, gx2, g.X, g.Y, 1.0f);
    addViaStackAtomic(via_cnt_3d, best.l1, best.l2, xm, gy1, plane, g.Y, 1.0f);
    addViaStackAtomic(via_cnt_3d, best.l2, best.l3, xm, gy2, plane, g.Y, 1.0f);
    if (u_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, best.l1, gx1, gy1, plane, g.Y, u_pin_scale);
    if (v_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, best.l3, gx2, gy2, plane, g.Y, v_pin_scale);
  } else if (best.route_type == 6) {
    const int ym = best.mid;
    scatterDiffSegV(diff_v, best.l1, gx1, gy1, ym, g.X, g.Y, 1.0f);
    scatterDiffSegH(diff_h, best.l2, ym, x_lo, x_hi, g.X, g.Y, 1.0f);
    scatterDiffSegV(diff_v, best.l3, gx2, ym, gy2, g.X, g.Y, 1.0f);
    addViaStackAtomic(via_cnt_3d, best.l1, best.l2, gx1, ym, plane, g.Y, 1.0f);
    addViaStackAtomic(via_cnt_3d, best.l2, best.l3, gx2, ym, plane, g.Y, 1.0f);
    if (u_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, best.l1, gx1, gy1, plane, g.Y, u_pin_scale);
    if (v_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, best.l3, gx2, gy2, plane, g.Y, v_pin_scale);
  }
}

__global__ void scanDiffAccumulateHKernel(const float* __restrict__ diff_h,
                                          Grid3DMeta g,
                                          float* __restrict__ raw_wire_dmd_3d) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_rows = g.L * g.Y;
  if (tid >= total_rows) return;
  const int l = tid / g.Y;
  const int y = tid % g.Y;
  if (!g.layer_is_h[l] || l < g.l_start) return;
  const size_t plane = static_cast<size_t>(g.X) * g.Y;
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

__global__ void scanDiffAccumulateVKernel(const float* __restrict__ diff_v,
                                          Grid3DMeta g,
                                          float* __restrict__ raw_wire_dmd_3d) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_cols = g.L * g.X;
  if (tid >= total_cols) return;
  const int l = tid / g.X;
  const int x = tid % g.X;
  if (g.layer_is_h[l] || l < g.l_start) return;
  const size_t plane = static_cast<size_t>(g.X) * g.Y;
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

__device__ __forceinline__ bool isCellOverflowed(
    int l, int x, int y,
    const float* __restrict__ cap_3d,
    const float* __restrict__ fix_obs_3d,
    const float* __restrict__ mov_obs_3d,
    const float* __restrict__ raw_wire_dmd_3d,
    size_t plane, int Y) {
  const size_t idx = static_cast<size_t>(l) * plane + static_cast<size_t>(x) * Y + y;
  return (raw_wire_dmd_3d[idx] + fix_obs_3d[idx] + mov_obs_3d[idx]) > cap_3d[idx] + 1.0e-3f;
}

__device__ __forceinline__ bool checkSegHOverflow(
    int l, int y, int xa, int xb,
    const float* __restrict__ cap_3d,
    const float* __restrict__ fix_obs_3d,
    const float* __restrict__ mov_obs_3d,
    const float* __restrict__ raw_wire_dmd_3d,
    size_t plane, int Y) {
  const int lo = min(xa, xb);
  const int hi = max(xa, xb);
  for (int x = lo; x <= hi; ++x) {
    if (isCellOverflowed(l, x, y, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, Y))
      return true;
  }
  return false;
}

__device__ __forceinline__ bool checkSegVOverflow(
    int l, int x, int ya, int yb,
    const float* __restrict__ cap_3d,
    const float* __restrict__ fix_obs_3d,
    const float* __restrict__ mov_obs_3d,
    const float* __restrict__ raw_wire_dmd_3d,
    size_t plane, int Y) {
  const int lo = min(ya, yb);
  const int hi = max(ya, yb);
  for (int y = lo; y <= hi; ++y) {
    if (isCellOverflowed(l, x, y, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, Y))
      return true;
  }
  return false;
}

__device__ __forceinline__ bool checkEdgeSegHOverflow(
    int l, int y, int xa, int xb,
    const float* __restrict__ cap_3d,
    const float* __restrict__ fix_obs_3d,
    const float* __restrict__ mov_obs_3d,
    const float* __restrict__ raw_wire_dmd_3d,
    size_t plane, int Y) {
  const int lo = min(xa, xb);
  const int hi = max(xa, xb);
  for (int x = lo; x < hi; ++x) {
    if (isCellOverflowed(l, x, y, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, Y))
      return true;
  }
  return false;
}

__device__ __forceinline__ bool checkEdgeSegVOverflow(
    int l, int x, int ya, int yb,
    const float* __restrict__ cap_3d,
    const float* __restrict__ fix_obs_3d,
    const float* __restrict__ mov_obs_3d,
    const float* __restrict__ raw_wire_dmd_3d,
    size_t plane, int Y) {
  const int lo = min(ya, yb);
  const int hi = max(ya, yb);
  for (int y = lo; y < hi; ++y) {
    if (isCellOverflowed(l, x, y, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, Y))
      return true;
  }
  return false;
}

__device__ __forceinline__ bool isEdgeRouteOverflowed(
    const CompactRoute& rt,
    int gx1, int gy1, int gx2, int gy2,
    Grid3DMeta g,
    const float* __restrict__ cap_3d,
    const float* __restrict__ fix_obs_3d,
    const float* __restrict__ mov_obs_3d,
    const float* __restrict__ raw_wire_dmd_3d) {
  const size_t plane = static_cast<size_t>(g.X) * g.Y;
  if (rt.route_type == 0) return false;
  if (rt.route_type == 1)
    return checkEdgeSegHOverflow(rt.l1, gy1, gx1, gx2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y);
  if (rt.route_type == 2)
    return checkEdgeSegVOverflow(rt.l1, gx1, gy1, gy2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y);
  if (rt.route_type == 3)
    return checkEdgeSegHOverflow(rt.l1, gy1, gx1, gx2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y) ||
           checkEdgeSegVOverflow(rt.l2, gx2, gy1, gy2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y);
  if (rt.route_type == 4)
    return checkEdgeSegVOverflow(rt.l1, gx1, gy1, gy2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y) ||
           checkEdgeSegHOverflow(rt.l2, gy2, gx1, gx2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y);
  return false;
}

__device__ __forceinline__ bool isRouteOverflowed(
    const CompactRoute& rt,
    const MazeSeg* __restrict__ maze_segs,
    int gx1, int gy1, int gx2, int gy2,
    Grid3DMeta g,
    const float* __restrict__ cap_3d,
    const float* __restrict__ fix_obs_3d,
    const float* __restrict__ mov_obs_3d,
    const float* __restrict__ raw_wire_dmd_3d) {
  const size_t plane = static_cast<size_t>(g.X) * g.Y;
  if (rt.route_type == 0) return false;
  if (rt.route_type == 1)
    return checkSegHOverflow(rt.l1, gy1, gx1, gx2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y);
  if (rt.route_type == 2)
    return checkSegVOverflow(rt.l1, gx1, gy1, gy2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y);
  if (rt.route_type == 3)
    return checkSegHOverflow(rt.l1, gy1, gx1, gx2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y) ||
           checkSegVOverflow(rt.l2, gx2, gy1, gy2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y);
  if (rt.route_type == 4)
    return checkSegVOverflow(rt.l1, gx1, gy1, gy2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y) ||
           checkSegHOverflow(rt.l2, gy2, gx1, gx2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y);
  if (rt.route_type == 5) {
    const int xm = rt.mid;
    return checkSegHOverflow(rt.l1, gy1, gx1, xm, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y) ||
           checkSegVOverflow(rt.l2, xm, gy1, gy2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y) ||
           checkSegHOverflow(rt.l3, gy2, xm, gx2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y);
  }
  if (rt.route_type == 6) {
    const int ym = rt.mid;
    return checkSegVOverflow(rt.l1, gx1, gy1, ym, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y) ||
           checkSegHOverflow(rt.l2, ym, gx1, gx2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y) ||
           checkSegVOverflow(rt.l3, gx2, ym, gy2, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y);
  }
  if (rt.route_type == 7 && rt.maze_slot >= 0) {
    const MazeSeg* segs = maze_segs + static_cast<size_t>(rt.maze_slot) * kMaxMazeSegsPerEdge;
    for (int s = 0; s < static_cast<int>(rt.seg_cnt); ++s) {
      const MazeSeg ms = segs[s];
      if (ms.layer_from == ms.layer_to) {
        if (g.layer_is_h[ms.layer_from]) {
          if (checkSegHOverflow(ms.layer_from, ms.y1, ms.x1, ms.end_coord, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y))
            return true;
        } else {
          if (checkSegVOverflow(ms.layer_from, ms.x1, ms.y1, ms.end_coord, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y))
            return true;
        }
      }
    }
  }
  return false;
}

// Classify overflowed edges into 9-color super-tile buckets (small/med) and large-bbox queue
__global__ void classifyOverflowEdgesKernel(
    const float* __restrict__ newx,
    const float* __restrict__ newy,
    const int32_t* __restrict__ flat_from,
    const int32_t* __restrict__ flat_to,
    const CompactRoute* __restrict__ routes,
    const MazeSeg* __restrict__ maze_segs,
    int num_edges,
    int margin,
    int tiles_y,
    Grid3DMeta g,
    const float* __restrict__ cap_3d,
    const float* __restrict__ fix_obs_3d,
    const float* __restrict__ mov_obs_3d,
    const float* __restrict__ raw_wire_dmd_3d,
    int32_t* __restrict__ tile_counters,  // [tiles_x * tiles_y]
    int32_t* __restrict__ smem_color,     // [num_edges] -1 if not smem ovfl
    int32_t* __restrict__ smem_sub,       // [num_edges] sub-wave within tile
    int32_t* __restrict__ large_queue,    // [num_edges]
    int32_t* __restrict__ large_cnt) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= num_edges) return;
  smem_color[e] = -1;
  smem_sub[e] = -1;

  const int u = flat_from[e];
  const int v = flat_to[e];
  const int gx1 = coordToBin(newx[u], g.xl, g.inv_gw, g.X);
  const int gy1 = coordToBin(newy[u], g.yl, g.inv_gh, g.Y);
  const int gx2 = coordToBin(newx[v], g.xl, g.inv_gw, g.X);
  const int gy2 = coordToBin(newy[v], g.yl, g.inv_gh, g.Y);

  if (!isRouteOverflowed(routes[e], maze_segs, gx1, gy1, gx2, gy2, g,
                         cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d)) {
    return;
  }

  const int wx0 = max(0, min(gx1, gx2) - margin);
  const int wx1 = min(g.X - 1, max(gx1, gx2) + margin);
  const int wy0 = max(0, min(gy1, gy2) - margin);
  const int wy1 = min(g.Y - 1, max(gy1, gy2) + margin);
  const int wx = wx1 - wx0 + 1;
  const int wy = wy1 - wy0 + 1;
  const int n_act = g.L - g.l_start;

  if (wx <= kSmemWinX && wy <= kSmemWinY && n_act <= kSmemActLayers) {
    const int tx = wx0 / kSmemWinX;
    const int ty = wy0 / kSmemWinY;
    const int color = (tx % 3) * 3 + (ty % 3);
    const int sub = atomicAdd(&tile_counters[tx * tiles_y + ty], 1);
    smem_color[e] = color;
    smem_sub[e] = sub;
  } else {
    const int pos = atomicAdd(large_cnt, 1);
    large_queue[pos] = e;
  }
}

__device__ __forceinline__ float liveMazeWireStepCost(
    int l, int x, int y,
    const float* __restrict__ cap_3d,
    const float* __restrict__ fix_obs_3d,
    const float* __restrict__ mov_obs_3d,
    const float* __restrict__ raw_wire_dmd_3d,
    const float* __restrict__ via_cnt_3d,
    size_t plane, int Y, float vio_penalty) {
  const size_t idx = static_cast<size_t>(l) * plane + static_cast<size_t>(x) * Y + y;
  const float eff_cap = cap_3d[idx] - fix_obs_3d[idx] - mov_obs_3d[idx];
  if (eff_cap < 0.5f) {
    return 1.0f + 4.0f * vio_penalty;
  }
  const float via_eq = 1.5f * sqrtf(fmaxf(via_cnt_3d[idx], 0.0f));
  const float dmd = fmaxf(raw_wire_dmd_3d[idx], 0.0f) + via_eq + 1.0f;  // +1 marginal wire!
  const float ov = dmd - eff_cap;
  if (ov > 0.0f) {
    return 1.0f + vio_penalty * (0.5f + ov);
  }
  return 1.0f + 4.0f * fastSigmoid(3.0f * ov / fmaxf(eff_cap * 0.25f, 1.0f));
}

__device__ __forceinline__ float liveMazeViaStepCost(
    int l_lo, int x, int y,
    const float* __restrict__ cap_3d,
    const float* __restrict__ fix_obs_3d,
    const float* __restrict__ mov_obs_3d,
    const float* __restrict__ raw_wire_dmd_3d,
    size_t plane, int Y, float base_via_cost) {
  const size_t i0 = static_cast<size_t>(l_lo) * plane + static_cast<size_t>(x) * Y + y;
  const size_t i1 = static_cast<size_t>(l_lo + 1) * plane + static_cast<size_t>(x) * Y + y;
  const float s0 = cap_3d[i0] - fix_obs_3d[i0] - mov_obs_3d[i0] - raw_wire_dmd_3d[i0];
  const float s1 = cap_3d[i1] - fix_obs_3d[i1] - mov_obs_3d[i1] - raw_wire_dmd_3d[i1];
  const float pen = (s0 < 0.5f ? 6.0f : 1.0f) + (s1 < 0.5f ? 6.0f : 1.0f);
  return base_via_cost * 0.5f * pen;
}

// ============================================================================
// Shared-Memory Preferred-Direction X-Z-Y-Z Alternating-Sweep BSP Maze Kernel
// 1 Block (128 threads) = 1 Disjoint Overflowed Edge in [wx0..wx1] x [wy0..wy1]
// ============================================================================
__global__ void smemXzyzBspMazeKernel(
    const int32_t* __restrict__ active_edges,
    int num_active,
    const float* __restrict__ newx,
    const float* __restrict__ newy,
    const int32_t* __restrict__ flat_from,
    const int32_t* __restrict__ flat_to,
    const int32_t* __restrict__ vtx_tree_deg,
    int num_pins,
    int margin,
    int num_sweeps,
    float vio_penalty,
    float base_via_cost,
    Grid3DMeta g,
    const float* __restrict__ cap_3d,
    const float* __restrict__ fix_obs_3d,
    const float* __restrict__ mov_obs_3d,
    float* __restrict__ raw_wire_dmd_3d,
    float* __restrict__ via_cnt_3d,
    CompactRoute* __restrict__ routes,
    MazeSeg* __restrict__ maze_segs,
    int32_t* __restrict__ maze_slot_counter,
    int max_maze_slots) {
  if (blockIdx.x >= static_cast<unsigned>(num_active)) return;

  __shared__ float s_dist[kSmemActLayers][kSmemWinX][kSmemWinY];
  __shared__ uint8_t s_par[kSmemActLayers][kSmemWinX][kSmemWinY];

  const int e = active_edges[blockIdx.x];
  const int u = flat_from[e];
  const int v = flat_to[e];
  const int gx1 = coordToBin(newx[u], g.xl, g.inv_gw, g.X);
  const int gy1 = coordToBin(newy[u], g.yl, g.inv_gh, g.Y);
  const int gx2 = coordToBin(newx[v], g.xl, g.inv_gw, g.X);
  const int gy2 = coordToBin(newy[v], g.yl, g.inv_gh, g.Y);

  const int wx0 = max(0, min(gx1, gx2) - margin);
  const int wx1 = min(g.X - 1, max(gx1, gx2) + margin);
  const int wy0 = max(0, min(gy1, gy2) - margin);
  const int wy1 = min(g.Y - 1, max(gy1, gy2) + margin);
  const int Wx = wx1 - wx0 + 1;
  const int Wy = wy1 - wy0 + 1;
  const int n_act = g.L - g.l_start;
  const int sx = gx1 - wx0;
  const int sy = gy1 - wy0;
  const int tx = gx2 - wx0;
  const int ty = gy2 - wy0;
  const size_t plane = static_cast<size_t>(g.X) * g.Y;

  const float u_pin_scale = (u < num_pins) ? (1.0f / fmaxf(static_cast<float>(vtx_tree_deg[u]), 1.0f)) : 0.0f;
  const float v_pin_scale = (v < num_pins) ? (1.0f / fmaxf(static_cast<float>(vtx_tree_deg[v]), 1.0f)) : 0.0f;

  // Step 1: Thread 0 rips up the old route
  if (threadIdx.x == 0) {
    applyCompactRouteDelta(routes[e], maze_segs, gx1, gy1, gx2, gy2,
                           u_pin_scale, v_pin_scale, g, -1.0f,
                           raw_wire_dmd_3d, via_cnt_3d);
  }
  __syncthreads();

  // Step 2: Initialize s_dist = INF, seed source column (sx, sy)
  const int tot_cells = n_act * Wx * Wy;
  for (int idx = threadIdx.x; idx < tot_cells; idx += blockDim.x) {
    const int lz = idx / (Wx * Wy);
    const int rem = idx % (Wx * Wy);
    const int lx = rem / Wy;
    const int ly = rem % Wy;
    s_dist[lz][lx][ly] = 1.0e28f;
    s_par[lz][lx][ly] = kParentNone;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    // Seed lowest active layer at (sx, sy); Z-sweep immediately propagates up source stack
    s_dist[0][sx][sy] = 0.0f;
    s_par[0][sx][sy] = kParentSource;
    float v_acc = 0.0f;
    for (int lz = 1; lz < n_act; ++lz) {
      v_acc += liveMazeViaStepCost(g.l_start + lz - 1, gx1, gy1,
                                   cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d,
                                   plane, g.Y, base_via_cost) *
               (u_pin_scale > 0.0f ? u_pin_scale : 0.5f);
      s_dist[lz][sx][sy] = v_acc;
      s_par[lz][sx][sy] = kParentSource;
    }
  }
  __syncthreads();

  // Step 3: Alternating Preferred-Direction X -> Z -> Y -> Z BSP Sweeps
  for (int sw = 0; sw < num_sweeps; ++sw) {
    // 3A. X-Sweep (ONLY on horizontal layers!)
    const int num_h_rows = g.n_h * Wy;
    for (int r = threadIdx.x; r < num_h_rows; r += blockDim.x) {
      const int a = r / Wy;
      const int ly = r % Wy;
      const int l_phys = g.h_layers[a];
      const int lz = l_phys - g.l_start;
      if (lz < 0 || lz >= n_act) continue;
      const int gy = wy0 + ly;
      // Left-to-right
      for (int lx = 1; lx < Wx; ++lx) {
        const float step = liveMazeWireStepCost(l_phys, wx0 + lx, gy,
                                                cap_3d, fix_obs_3d, mov_obs_3d,
                                                raw_wire_dmd_3d, via_cnt_3d, plane, g.Y, vio_penalty);
        const float cand = s_dist[lz][lx - 1][ly] + step;
        if (cand + 1.0e-4f < s_dist[lz][lx][ly]) {
          s_dist[lz][lx][ly] = cand;
          s_par[lz][lx][ly] = kParentXNeg;
        }
      }
      // Right-to-left
      for (int lx = Wx - 2; lx >= 0; --lx) {
        const float step = liveMazeWireStepCost(l_phys, wx0 + lx, gy,
                                                cap_3d, fix_obs_3d, mov_obs_3d,
                                                raw_wire_dmd_3d, via_cnt_3d, plane, g.Y, vio_penalty);
        const float cand = s_dist[lz][lx + 1][ly] + step;
        if (cand + 1.0e-4f < s_dist[lz][lx][ly]) {
          s_dist[lz][lx][ly] = cand;
          s_par[lz][lx][ly] = kParentXPos;
        }
      }
    }
    __syncthreads();

    // 3B. Z-Via-Sweep (1 thread per (lx, ly) column, registers/smem up & down)
    const int num_cols = Wx * Wy;
    for (int c = threadIdx.x; c < num_cols; c += blockDim.x) {
      const int lx = c / Wy;
      const int ly = c % Wy;
      const int gx = wx0 + lx;
      const int gy = wy0 + ly;
      for (int lz = 1; lz < n_act; ++lz) {
        const float vc = liveMazeViaStepCost(g.l_start + lz - 1, gx, gy,
                                             cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d,
                                             plane, g.Y, base_via_cost);
        const float cand = s_dist[lz - 1][lx][ly] + vc;
        if (cand + 1.0e-4f < s_dist[lz][lx][ly]) {
          s_dist[lz][lx][ly] = cand;
          s_par[lz][lx][ly] = kParentZDown;
        }
      }
      for (int lz = n_act - 2; lz >= 0; --lz) {
        const float vc = liveMazeViaStepCost(g.l_start + lz, gx, gy,
                                             cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d,
                                             plane, g.Y, base_via_cost);
        const float cand = s_dist[lz + 1][lx][ly] + vc;
        if (cand + 1.0e-4f < s_dist[lz][lx][ly]) {
          s_dist[lz][lx][ly] = cand;
          s_par[lz][lx][ly] = kParentZUp;
        }
      }
    }
    __syncthreads();

    // 3C. Y-Sweep (ONLY on vertical layers!)
    const int num_v_cols = g.n_v * Wx;
    for (int c = threadIdx.x; c < num_v_cols; c += blockDim.x) {
      const int b = c / Wx;
      const int lx = c % Wx;
      const int l_phys = g.v_layers[b];
      const int lz = l_phys - g.l_start;
      if (lz < 0 || lz >= n_act) continue;
      const int gx = wx0 + lx;
      // Bottom-to-top
      for (int ly = 1; ly < Wy; ++ly) {
        const float step = liveMazeWireStepCost(l_phys, gx, wy0 + ly,
                                                cap_3d, fix_obs_3d, mov_obs_3d,
                                                raw_wire_dmd_3d, via_cnt_3d, plane, g.Y, vio_penalty);
        const float cand = s_dist[lz][lx][ly - 1] + step;
        if (cand + 1.0e-4f < s_dist[lz][lx][ly]) {
          s_dist[lz][lx][ly] = cand;
          s_par[lz][lx][ly] = kParentYNeg;
        }
      }
      // Top-to-bottom
      for (int ly = Wy - 2; ly >= 0; --ly) {
        const float step = liveMazeWireStepCost(l_phys, gx, wy0 + ly,
                                                cap_3d, fix_obs_3d, mov_obs_3d,
                                                raw_wire_dmd_3d, via_cnt_3d, plane, g.Y, vio_penalty);
        const float cand = s_dist[lz][lx][ly + 1] + step;
        if (cand + 1.0e-4f < s_dist[lz][lx][ly]) {
          s_dist[lz][lx][ly] = cand;
          s_par[lz][lx][ly] = kParentYPos;
        }
      }
    }
    __syncthreads();

    // 3D. Z-Via-Sweep
    for (int c = threadIdx.x; c < num_cols; c += blockDim.x) {
      const int lx = c / Wy;
      const int ly = c % Wy;
      const int gx = wx0 + lx;
      const int gy = wy0 + ly;
      for (int lz = 1; lz < n_act; ++lz) {
        const float vc = liveMazeViaStepCost(g.l_start + lz - 1, gx, gy,
                                             cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d,
                                             plane, g.Y, base_via_cost);
        const float cand = s_dist[lz - 1][lx][ly] + vc;
        if (cand + 1.0e-4f < s_dist[lz][lx][ly]) {
          s_dist[lz][lx][ly] = cand;
          s_par[lz][lx][ly] = kParentZDown;
        }
      }
      for (int lz = n_act - 2; lz >= 0; --lz) {
        const float vc = liveMazeViaStepCost(g.l_start + lz, gx, gy,
                                             cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d,
                                             plane, g.Y, base_via_cost);
        const float cand = s_dist[lz + 1][lx][ly] + vc;
        if (cand + 1.0e-4f < s_dist[lz][lx][ly]) {
          s_dist[lz][lx][ly] = cand;
          s_par[lz][lx][ly] = kParentZUp;
        }
      }
    }
    __syncthreads();
  }

  // Step 4: Thread 0 backtracks collinear runs from target (tx, ty) -> source (sx, sy)
  if (threadIdx.x == 0) {
    float best_t_cost = 1.0e27f;
    int best_tlz = -1;
    float v_sink_acc = 0.0f;
    for (int lz = 0; lz < n_act; ++lz) {
      if (lz > 0) {
        v_sink_acc += liveMazeViaStepCost(g.l_start + lz - 1, gx2, gy2,
                                          cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d,
                                          plane, g.Y, base_via_cost) *
                      (v_pin_scale > 0.0f ? v_pin_scale : 0.5f);
      }
      const float tot_c = s_dist[lz][tx][ty] + v_sink_acc;
      if (tot_c < best_t_cost && s_par[lz][tx][ty] != kParentNone) {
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
      const int max_guard = tot_cells + 4;
      bool ok = true;

      while (s_par[clz][clx][cly] != kParentSource && guard++ < max_guard) {
        const uint8_t p = s_par[clz][clx][cly];
        if (p == kParentNone) { ok = false; break; }
        if (seg_cnt >= kMaxMazeSegsPerEdge) { ok = false; break; }

        if (p == kParentXNeg || p == kParentXPos) {
          const int start_x = wx0 + clx;
          while ((s_par[clz][clx][cly] == kParentXNeg || s_par[clz][clx][cly] == kParentXPos) &&
                 guard++ < max_guard) {
            clx += (s_par[clz][clx][cly] == kParentXNeg) ? -1 : +1;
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
          while ((s_par[clz][clx][cly] == kParentYNeg || s_par[clz][clx][cly] == kParentYPos) &&
                 guard++ < max_guard) {
            cly += (s_par[clz][clx][cly] == kParentYNeg) ? -1 : +1;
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
          while ((s_par[clz][clx][cly] == kParentZDown || s_par[clz][clx][cly] == kParentZUp) &&
                 guard++ < max_guard) {
            clz += (s_par[clz][clx][cly] == kParentZDown) ? -1 : +1;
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

      if (ok && s_par[clz][clx][cly] == kParentSource && seg_cnt > 0) {
        int slot = routes[e].maze_slot;
        if (slot < 0) {
          slot = atomicAdd(maze_slot_counter, 1);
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
          applyCompactRouteDelta(new_rt, maze_segs, gx1, gy1, gx2, gy2,
                                 u_pin_scale, v_pin_scale, g, +1.0f,
                                 raw_wire_dmd_3d, via_cnt_3d);
          committed = true;
        }
      }
    }

    if (!committed) {
      // Restore previous route cleanly if slot full or exceeded kMaxMazeSegsPerEdge
      applyCompactRouteDelta(routes[e], maze_segs, gx1, gy1, gx2, gy2,
                             u_pin_scale, v_pin_scale, g, +1.0f,
                             raw_wire_dmd_3d, via_cnt_3d);
    }
  }
}

// Global-Slot X-Z-Y-Z BSP Maze Kernel for Long Overflowed Edges (wx > 32 or wy > 32)
__global__ void globalSlotXzyzBspMazeKernel(
    const int32_t* __restrict__ batch_edges,
    int num_in_batch,
    const float* __restrict__ newx,
    const float* __restrict__ newy,
    const int32_t* __restrict__ flat_from,
    const int32_t* __restrict__ flat_to,
    const int32_t* __restrict__ vtx_tree_deg,
    int num_pins,
    int margin,
    int num_sweeps,
    float vio_penalty,
    float base_via_cost,
    Grid3DMeta g,
    const float* __restrict__ cap_3d,
    const float* __restrict__ fix_obs_3d,
    const float* __restrict__ mov_obs_3d,
    float* __restrict__ raw_wire_dmd_3d,
    float* __restrict__ via_cnt_3d,
    float* __restrict__ g_dist_slots,    // [kLargeMazeSlots, L, X, Y]
    uint8_t* __restrict__ g_par_slots,   // [kLargeMazeSlots, L, X, Y]
    CompactRoute* __restrict__ routes,
    MazeSeg* __restrict__ maze_segs,
    int32_t* __restrict__ maze_slot_counter,
    int max_maze_slots) {
  const int slot_id = blockIdx.x;
  if (slot_id >= num_in_batch) return;

  const int e = batch_edges[slot_id];
  const int u = flat_from[e];
  const int v = flat_to[e];
  const int gx1 = coordToBin(newx[u], g.xl, g.inv_gw, g.X);
  const int gy1 = coordToBin(newy[u], g.yl, g.inv_gh, g.Y);
  const int gx2 = coordToBin(newx[v], g.xl, g.inv_gw, g.X);
  const int gy2 = coordToBin(newy[v], g.yl, g.inv_gh, g.Y);

  const int wx0 = max(0, min(gx1, gx2) - margin);
  const int wx1 = min(g.X - 1, max(gx1, gx2) + margin);
  const int wy0 = max(0, min(gy1, gy2) - margin);
  const int wy1 = min(g.Y - 1, max(gy1, gy2) + margin);
  const int Wx = wx1 - wx0 + 1;
  const int Wy = wy1 - wy0 + 1;
  const int n_act = g.L - g.l_start;
  const size_t plane = static_cast<size_t>(g.X) * g.Y;
  const size_t slot_stride = static_cast<size_t>(g.L) * plane;
  float* d_buf = g_dist_slots + static_cast<size_t>(slot_id) * slot_stride;
  uint8_t* p_buf = g_par_slots + static_cast<size_t>(slot_id) * slot_stride;

  const float u_pin_scale = (u < num_pins) ? (1.0f / fmaxf(static_cast<float>(vtx_tree_deg[u]), 1.0f)) : 0.0f;
  const float v_pin_scale = (v < num_pins) ? (1.0f / fmaxf(static_cast<float>(vtx_tree_deg[v]), 1.0f)) : 0.0f;

  if (threadIdx.x == 0) {
    applyCompactRouteDelta(routes[e], maze_segs, gx1, gy1, gx2, gy2,
                           u_pin_scale, v_pin_scale, g, -1.0f,
                           raw_wire_dmd_3d, via_cnt_3d);
  }
  __syncthreads();

  const int tot_win = n_act * Wx * Wy;
  for (int idx = threadIdx.x; idx < tot_win; idx += blockDim.x) {
    const int lz = idx / (Wx * Wy);
    const int rem = idx % (Wx * Wy);
    const int gx = wx0 + (rem / Wy);
    const int gy = wy0 + (rem % Wy);
    const size_t gidx = static_cast<size_t>(g.l_start + lz) * plane + static_cast<size_t>(gx) * g.Y + gy;
    d_buf[gidx] = 1.0e28f;
    p_buf[gidx] = kParentNone;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    float v_acc = 0.0f;
    for (int lz = 0; lz < n_act; ++lz) {
      const int lp = g.l_start + lz;
      if (lz > 0) {
        v_acc += liveMazeViaStepCost(lp - 1, gx1, gy1, cap_3d, fix_obs_3d, mov_obs_3d,
                                     raw_wire_dmd_3d, plane, g.Y, base_via_cost) *
                 (u_pin_scale > 0.0f ? u_pin_scale : 0.5f);
      }
      const size_t gidx = static_cast<size_t>(lp) * plane + static_cast<size_t>(gx1) * g.Y + gy1;
      d_buf[gidx] = v_acc;
      p_buf[gidx] = kParentSource;
    }
  }
  __syncthreads();

  const int num_cols = Wx * Wy;
  for (int sw = 0; sw < num_sweeps; ++sw) {
    // X-Sweep
    const int num_h_rows = g.n_h * Wy;
    for (int r = threadIdx.x; r < num_h_rows; r += blockDim.x) {
      const int lp = g.h_layers[r / Wy];
      if (lp < g.l_start) continue;
      const int gy = wy0 + (r % Wy);
      const size_t loff = static_cast<size_t>(lp) * plane;
      for (int gx = wx0 + 1; gx <= wx1; ++gx) {
        const size_t cur = loff + static_cast<size_t>(gx) * g.Y + gy;
        const size_t prv = loff + static_cast<size_t>(gx - 1) * g.Y + gy;
        const float cand = d_buf[prv] + liveMazeWireStepCost(lp, gx, gy, cap_3d, fix_obs_3d, mov_obs_3d,
                                                             raw_wire_dmd_3d, via_cnt_3d, plane, g.Y, vio_penalty);
        if (cand + 1.0e-4f < d_buf[cur]) { d_buf[cur] = cand; p_buf[cur] = kParentXNeg; }
      }
      for (int gx = wx1 - 1; gx >= wx0; --gx) {
        const size_t cur = loff + static_cast<size_t>(gx) * g.Y + gy;
        const size_t nxt = loff + static_cast<size_t>(gx + 1) * g.Y + gy;
        const float cand = d_buf[nxt] + liveMazeWireStepCost(lp, gx, gy, cap_3d, fix_obs_3d, mov_obs_3d,
                                                             raw_wire_dmd_3d, via_cnt_3d, plane, g.Y, vio_penalty);
        if (cand + 1.0e-4f < d_buf[cur]) { d_buf[cur] = cand; p_buf[cur] = kParentXPos; }
      }
    }
    __syncthreads();

    // Z-Sweep
    for (int c = threadIdx.x; c < num_cols; c += blockDim.x) {
      const int gx = wx0 + (c / Wy);
      const int gy = wy0 + (c % Wy);
      const size_t xy = static_cast<size_t>(gx) * g.Y + gy;
      for (int lp = g.l_start + 1; lp < g.L; ++lp) {
        const float vc = liveMazeViaStepCost(lp - 1, gx, gy, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y, base_via_cost);
        const float cand = d_buf[static_cast<size_t>(lp - 1) * plane + xy] + vc;
        const size_t cur = static_cast<size_t>(lp) * plane + xy;
        if (cand + 1.0e-4f < d_buf[cur]) { d_buf[cur] = cand; p_buf[cur] = kParentZDown; }
      }
      for (int lp = g.L - 2; lp >= g.l_start; --lp) {
        const float vc = liveMazeViaStepCost(lp, gx, gy, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y, base_via_cost);
        const float cand = d_buf[static_cast<size_t>(lp + 1) * plane + xy] + vc;
        const size_t cur = static_cast<size_t>(lp) * plane + xy;
        if (cand + 1.0e-4f < d_buf[cur]) { d_buf[cur] = cand; p_buf[cur] = kParentZUp; }
      }
    }
    __syncthreads();

    // Y-Sweep
    const int num_v_cols = g.n_v * Wx;
    for (int c = threadIdx.x; c < num_v_cols; c += blockDim.x) {
      const int lp = g.v_layers[c / Wx];
      if (lp < g.l_start) continue;
      const int gx = wx0 + (c % Wx);
      const size_t coff = static_cast<size_t>(lp) * plane + static_cast<size_t>(gx) * g.Y;
      for (int gy = wy0 + 1; gy <= wy1; ++gy) {
        const float cand = d_buf[coff + gy - 1] + liveMazeWireStepCost(lp, gx, gy, cap_3d, fix_obs_3d, mov_obs_3d,
                                                                       raw_wire_dmd_3d, via_cnt_3d, plane, g.Y, vio_penalty);
        if (cand + 1.0e-4f < d_buf[coff + gy]) { d_buf[coff + gy] = cand; p_buf[coff + gy] = kParentYNeg; }
      }
      for (int gy = wy1 - 1; gy >= wy0; --gy) {
        const float cand = d_buf[coff + gy + 1] + liveMazeWireStepCost(lp, gx, gy, cap_3d, fix_obs_3d, mov_obs_3d,
                                                                       raw_wire_dmd_3d, via_cnt_3d, plane, g.Y, vio_penalty);
        if (cand + 1.0e-4f < d_buf[coff + gy]) { d_buf[coff + gy] = cand; p_buf[coff + gy] = kParentYPos; }
      }
    }
    __syncthreads();

    // Z-Sweep
    for (int c = threadIdx.x; c < num_cols; c += blockDim.x) {
      const int gx = wx0 + (c / Wy);
      const int gy = wy0 + (c % Wy);
      const size_t xy = static_cast<size_t>(gx) * g.Y + gy;
      for (int lp = g.l_start + 1; lp < g.L; ++lp) {
        const float vc = liveMazeViaStepCost(lp - 1, gx, gy, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y, base_via_cost);
        const float cand = d_buf[static_cast<size_t>(lp - 1) * plane + xy] + vc;
        const size_t cur = static_cast<size_t>(lp) * plane + xy;
        if (cand + 1.0e-4f < d_buf[cur]) { d_buf[cur] = cand; p_buf[cur] = kParentZDown; }
      }
      for (int lp = g.L - 2; lp >= g.l_start; --lp) {
        const float vc = liveMazeViaStepCost(lp, gx, gy, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, plane, g.Y, base_via_cost);
        const float cand = d_buf[static_cast<size_t>(lp + 1) * plane + xy] + vc;
        const size_t cur = static_cast<size_t>(lp) * plane + xy;
        if (cand + 1.0e-4f < d_buf[cur]) { d_buf[cur] = cand; p_buf[cur] = kParentZUp; }
      }
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    float best_t_cost = 1.0e27f;
    int best_lp = -1;
    float v_sink_acc = 0.0f;
    const size_t t_xy = static_cast<size_t>(gx2) * g.Y + gy2;
    for (int lp = g.l_start; lp < g.L; ++lp) {
      if (lp > g.l_start) {
        v_sink_acc += liveMazeViaStepCost(lp - 1, gx2, gy2, cap_3d, fix_obs_3d, mov_obs_3d,
                                          raw_wire_dmd_3d, plane, g.Y, base_via_cost) *
                      (v_pin_scale > 0.0f ? v_pin_scale : 0.5f);
      }
      const size_t idx = static_cast<size_t>(lp) * plane + t_xy;
      if (d_buf[idx] + v_sink_acc < best_t_cost && p_buf[idx] != kParentNone) {
        best_t_cost = d_buf[idx] + v_sink_acc;
        best_lp = lp;
      }
    }

    bool committed = false;
    if (best_lp >= 0) {
      MazeSeg local_segs[kMaxMazeSegsPerEdge];
      int seg_cnt = 0;
      int cl = best_lp, cx = gx2, cy = gy2;
      int guard = 0;
      const int max_guard = tot_win + 4;
      bool ok = true;
      auto getP = [&](int l, int x, int y) -> uint8_t {
        return p_buf[static_cast<size_t>(l) * plane + static_cast<size_t>(x) * g.Y + y];
      };

      while (getP(cl, cx, cy) != kParentSource && guard++ < max_guard) {
        const uint8_t p = getP(cl, cx, cy);
        if (p == kParentNone || seg_cnt >= kMaxMazeSegsPerEdge) { ok = false; break; }
        if (p == kParentXNeg || p == kParentXPos) {
          const int sx_seg = cx;
          while ((getP(cl, cx, cy) == kParentXNeg || getP(cl, cx, cy) == kParentXPos) && guard++ < max_guard) {
            cx += (getP(cl, cx, cy) == kParentXNeg) ? -1 : +1;
          }
          local_segs[seg_cnt++] = MazeSeg{static_cast<uint8_t>(cl), static_cast<uint8_t>(cl),
                                          static_cast<int16_t>(cx), static_cast<int16_t>(cy), static_cast<int16_t>(sx_seg)};
        } else if (p == kParentYNeg || p == kParentYPos) {
          const int sy_seg = cy;
          while ((getP(cl, cx, cy) == kParentYNeg || getP(cl, cx, cy) == kParentYPos) && guard++ < max_guard) {
            cy += (getP(cl, cx, cy) == kParentYNeg) ? -1 : +1;
          }
          local_segs[seg_cnt++] = MazeSeg{static_cast<uint8_t>(cl), static_cast<uint8_t>(cl),
                                          static_cast<int16_t>(cx), static_cast<int16_t>(cy), static_cast<int16_t>(sy_seg)};
        } else {
          const int sl_seg = cl;
          while ((getP(cl, cx, cy) == kParentZDown || getP(cl, cx, cy) == kParentZUp) && guard++ < max_guard) {
            cl += (getP(cl, cx, cy) == kParentZDown) ? -1 : +1;
          }
          local_segs[seg_cnt++] = MazeSeg{static_cast<uint8_t>(cl), static_cast<uint8_t>(sl_seg),
                                          static_cast<int16_t>(cx), static_cast<int16_t>(cy), 0};
        }
      }

      if (ok && getP(cl, cx, cy) == kParentSource && seg_cnt > 0) {
        int slot = routes[e].maze_slot;
        if (slot < 0) slot = atomicAdd(maze_slot_counter, 1);
        if (slot >= 0 && slot < max_maze_slots) {
          MazeSeg* dst = maze_segs + static_cast<size_t>(slot) * kMaxMazeSegsPerEdge;
          for (int s = 0; s < seg_cnt; ++s) dst[s] = local_segs[s];
          CompactRoute new_rt{};
          new_rt.route_type = 7;
          new_rt.l1 = static_cast<uint8_t>(cl);
          new_rt.l2 = static_cast<uint8_t>(best_lp);
          new_rt.seg_cnt = static_cast<uint16_t>(seg_cnt);
          new_rt.maze_slot = slot;
          routes[e] = new_rt;
          applyCompactRouteDelta(new_rt, maze_segs, gx1, gy1, gx2, gy2,
                                 u_pin_scale, v_pin_scale, g, +1.0f,
                                 raw_wire_dmd_3d, via_cnt_3d);
          committed = true;
        }
      }
    }

    if (!committed) {
      applyCompactRouteDelta(routes[e], maze_segs, gx1, gy1, gx2, gy2,
                             u_pin_scale, v_pin_scale, g, +1.0f,
                             raw_wire_dmd_3d, via_cnt_3d);
    }
  }
}

__global__ void finalizeViaDemandAndStatsKernel(
    const float* __restrict__ via_cnt_3d,
    size_t tot,
    float* __restrict__ via_dmd_3d) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= tot) return;
  via_dmd_3d[idx] = 1.5f * sqrtf(fmaxf(via_cnt_3d[idx], 0.0f));
}

__global__ void finalizeViaDemandGridKernel(
    const float* __restrict__ via_cnt_3d,
    Grid3DMeta g,
    float* __restrict__ via_dmd_3d) {
  const size_t plane = static_cast<size_t>(g.X) * g.Y;
  const size_t tot = static_cast<size_t>(g.L) * plane;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= tot) return;
  const int l = static_cast<int>(idx / plane);
  const int rem = static_cast<int>(idx % plane);
  const int x = rem / g.Y;
  const int y = rem % g.Y;
  if ((g.layer_is_h[l] && x + 1 >= g.X) || (!g.layer_is_h[l] && y + 1 >= g.Y)) {
    via_dmd_3d[idx] = 0.0f;
    return;
  }
  via_dmd_3d[idx] = computeTwoCellsViaUsage(l, x, y, via_cnt_3d, g, plane);
}

__global__ void computeEdgeWlViasAndNetOvflKernel(
    const float* __restrict__ newx,
    const float* __restrict__ newy,
    const int32_t* __restrict__ flat_from,
    const int32_t* __restrict__ flat_to,
    const int32_t* __restrict__ edge_net_id,
    const CompactRoute* __restrict__ routes,
    const MazeSeg* __restrict__ maze_segs,
    int num_edges,
    int num_nets,
    bool use_edge_indexing,
    Grid3DMeta g,
    const float* __restrict__ cap_3d,
    const float* __restrict__ fix_obs_3d,
    const float* __restrict__ mov_obs_3d,
    const float* __restrict__ raw_wire_dmd_3d,
    int32_t* __restrict__ net_is_ovfl,
    double* __restrict__ out_wl_vias  // [2]: [0]=wl_scaled, [1]=num_vias
) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= num_edges) return;
  const int u = flat_from[e];
  const int v = flat_to[e];
  const int gx1 = coordToBin(newx[u], g.xl, g.inv_gw, g.X);
  const int gy1 = coordToBin(newy[u], g.yl, g.inv_gh, g.Y);
  const int gx2 = coordToBin(newx[v], g.xl, g.inv_gw, g.X);
  const int gy2 = coordToBin(newy[v], g.yl, g.inv_gh, g.Y);

  const CompactRoute rt = routes[e];
  const bool ovfl = use_edge_indexing
                        ? isEdgeRouteOverflowed(rt, gx1, gy1, gx2, gy2, g,
                                                cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d)
                        : isRouteOverflowed(rt, maze_segs, gx1, gy1, gx2, gy2, g,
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
          wl += static_cast<double>(abs(static_cast<int>(ms.end_coord) - static_cast<int>(ms.x1))) * g.gcell_w;
        } else {
          wl += static_cast<double>(abs(static_cast<int>(ms.end_coord) - static_cast<int>(ms.y1))) * g.gcell_h;
        }
      } else {
        nvias += static_cast<double>(abs(static_cast<int>(ms.layer_to) - static_cast<int>(ms.layer_from)));
      }
    }
  } else if (rt.route_type > 0) {
    wl = static_cast<double>(abs(gx2 - gx1)) * g.gcell_w +
         static_cast<double>(abs(gy2 - gy1)) * g.gcell_h;
    if (rt.route_type == 3 || rt.route_type == 4) {
      nvias = static_cast<double>(abs(static_cast<int>(rt.l1) - static_cast<int>(rt.l2)));
    } else if (rt.route_type == 5 || rt.route_type == 6) {
      nvias = static_cast<double>(abs(static_cast<int>(rt.l1) - static_cast<int>(rt.l2)) +
                                  abs(static_cast<int>(rt.l2) - static_cast<int>(rt.l3)));
    }
  }
  if (wl > 0.0) atomicAdd(&out_wl_vias[0], wl);
  if (nvias > 0.0) atomicAdd(&out_wl_vias[1], nvias);
}

// ============================================================================
// CUGR/GPUGR-Faithful Stratified Spatial-Disjoint Net Scheduler +
// Exact Bottom-Up / Top-Down 3D Steiner Tree Pattern-Route DP on GPU
// ============================================================================

constexpr int kNumSpanTiers = 6;
constexpr int kNumTileColors = 4;
constexpr int kNumOccSlots = 6;
constexpr int kMaxTreeBatches = kNumSpanTiers * kNumTileColors * kNumOccSlots;  // 144
constexpr int kMaxTreeDpVtx = 64;
constexpr int kTreeNetsPerBlock = 2;

__global__ void computeNetScheduleBatchKernel(
    const float* __restrict__ newx,
    const float* __restrict__ newy,
    const int32_t* __restrict__ net_flat_topo_idx,
    const int32_t* __restrict__ net_topo_start,
    int num_nets,
    int occ_tiles_x,
    int occ_tiles_y,
    Grid3DMeta g,
    int32_t* __restrict__ tile_occ,
    int32_t* __restrict__ net_batch_id,
    int32_t* __restrict__ batch_counts) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= num_nets) return;

  const int t0 = net_topo_start[n];
  const int t1 = net_topo_start[n + 1];
  const int vcnt = t1 - t0;
  if (vcnt <= 1) {
    net_batch_id[n] = -1;
    return;
  }

  int gx_lo = g.X, gx_hi = -1, gy_lo = g.Y, gy_hi = -1;
  for (int k = t0; k < t1; ++k) {
    const int gv = net_flat_topo_idx[k];
    const int gx = coordToBin(newx[gv], g.xl, g.inv_gw, g.X);
    const int gy = coordToBin(newy[gv], g.yl, g.inv_gh, g.Y);
    gx_lo = min(gx_lo, gx);
    gx_hi = max(gx_hi, gx);
    gy_lo = min(gy_lo, gy);
    gy_hi = max(gy_hi, gy);
  }

  // Single-GCell intra-cell nets require 0 inter-GCell wires (matches GPURouter.cu noroute)
  if (gx_hi <= gx_lo && gy_hi <= gy_lo) {
    net_batch_id[n] = -1;
    return;
  }

  const int span = (gx_hi - gx_lo) + (gy_hi - gy_lo);
  int tier = 5;
  int tile_sz = 64;
  if (span <= 2) {
    tier = 0; tile_sz = 4;
  } else if (span <= 6) {
    tier = 1; tile_sz = 8;
  } else if (span <= 16) {
    tier = 2; tile_sz = 16;
  } else if (span <= 40) {
    tier = 3; tile_sz = 32;
  } else if (span <= 96) {
    tier = 4; tile_sz = 48;
  }

  const int cx = (gx_lo + gx_hi) >> 1;
  const int cy = (gy_lo + gy_hi) >> 1;
  const int tx = min(cx / tile_sz, occ_tiles_x - 1);
  const int ty = min(cy / tile_sz, occ_tiles_y - 1);
  const int color = ((tx & 1) << 1) | (ty & 1);
  const int occ_idx = (tier * occ_tiles_x + tx) * occ_tiles_y + ty;
  const int occ = atomicAdd(&tile_occ[occ_idx], 1);
  const int slot = occ % kNumOccSlots;

  const int bid = (tier * kNumTileColors + color) * kNumOccSlots + slot;
  net_batch_id[n] = bid;
  atomicAdd(&batch_counts[bid], 1);
}

__global__ void scatterNetsToBatchesKernel(
    const int32_t* __restrict__ net_batch_id,
    int num_nets,
    int32_t* __restrict__ batch_cursors,
    int32_t* __restrict__ batch_net_ids) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= num_nets) return;
  const int bid = net_batch_id[n];
  if (bid < 0) return;
  const int pos = atomicAdd(&batch_cursors[bid], 1);
  batch_net_ids[pos] = n;
}

// Warp-per-net (dim3(32, 2)) Exact 3D Steiner Tree Pattern-Route DP
__global__ void route3dTreePatternBatchKernel(
    const int32_t* __restrict__ batch_net_ids,
    int batch_offset,
    int num_in_batch,
    const float* __restrict__ newx,
    const float* __restrict__ newy,
    const int32_t* __restrict__ vtx_fa,
    const int32_t* __restrict__ flat_to,
    const int32_t* __restrict__ flat_to_start,
    const int32_t* __restrict__ net_flat_topo_idx,
    const int32_t* __restrict__ net_topo_start,
    const int32_t* __restrict__ vtx_tree_deg,
    int num_pins,
    Grid3DMeta g,
    const float* __restrict__ pref_h,
    const float* __restrict__ pref_v,
    const float* __restrict__ pref_via,
    CompactRoute* __restrict__ routes,
    int32_t* __restrict__ out_l_dirs,
    float* __restrict__ diff_h,
    float* __restrict__ diff_v,
    float* __restrict__ via_cnt_3d) {
  __shared__ float s_arrive_parent[kTreeNetsPerBlock][kMaxTreeDpVtx][kMaxLayers];
  __shared__ float s_dp_cur[kTreeNetsPerBlock][kMaxLayers];
  __shared__ uint8_t s_second_leg[kTreeNetsPerBlock][kMaxTreeDpVtx][kMaxLayers];
  __shared__ uint8_t s_node_span[kTreeNetsPerBlock][kMaxTreeDpVtx][kMaxLayers];
  __shared__ uint8_t s_chosen_span[kTreeNetsPerBlock][kMaxTreeDpVtx];
  __shared__ uint8_t s_need_pin[kTreeNetsPerBlock][kMaxTreeDpVtx];
  __shared__ int8_t s_fa_loc[kTreeNetsPerBlock][kMaxTreeDpVtx];
  __shared__ int8_t s_cur_children[kTreeNetsPerBlock][kMaxTreeDpVtx];
  __shared__ int32_t s_cur_deg[kTreeNetsPerBlock];
  __shared__ int32_t s_topo_gv[kTreeNetsPerBlock][kMaxTreeDpVtx];
  __shared__ int32_t s_in_edge[kTreeNetsPerBlock][kMaxTreeDpVtx];
  __shared__ int16_t s_gx[kTreeNetsPerBlock][kMaxTreeDpVtx];
  __shared__ int16_t s_gy[kTreeNetsPerBlock][kMaxTreeDpVtx];

  const int lane = threadIdx.x;
  const int slot = threadIdx.y;
  const int b_idx = blockIdx.x * kTreeNetsPerBlock + slot;
  if (b_idx >= num_in_batch) return;

  const int net_id = batch_net_ids[batch_offset + b_idx];
  const int t_start = net_topo_start[net_id];
  const int vtx_cnt = net_topo_start[net_id + 1] - t_start;
  if (vtx_cnt <= 1) return;

  const size_t plane = static_cast<size_t>(g.X) * g.Y;

  // High-fanout fallback (> 64 Steiner vertices): parallel warp 3D L-pattern with Steiner via sharing
  if (vtx_cnt > kMaxTreeDpVtx) {
    for (int k = 1 + lane; k < vtx_cnt; k += 32) {
      const int c = net_flat_topo_idx[t_start + k];
      const int u = vtx_fa[c];
      if (u < 0) continue;
      int e = -1;
      for (int ei = flat_to_start[u]; ei < flat_to_start[u + 1]; ++ei) {
        if (flat_to[ei] == c) { e = ei; break; }
      }
      if (e < 0) continue;

      const float x1 = newx[u], y1 = newy[u], x2 = newx[c], y2 = newy[c];
      const bool geom_straight = (fabsf(x2 - x1) < 1.0e-4f) || (fabsf(y2 - y1) < 1.0e-4f);
      const int gx1 = coordToBin(x1, g.xl, g.inv_gw, g.X);
      const int gy1 = coordToBin(y1, g.yl, g.inv_gh, g.Y);
      const int gx2 = coordToBin(x2, g.xl, g.inv_gw, g.X);
      const int gy2 = coordToBin(y2, g.yl, g.inv_gh, g.Y);
      const float u_pin_scale = (u < num_pins) ? (1.0f / fmaxf(static_cast<float>(vtx_tree_deg[u]), 1.0f)) : 0.0f;
      const float v_pin_scale = (c < num_pins) ? (1.0f / fmaxf(static_cast<float>(vtx_tree_deg[c]), 1.0f)) : 0.0f;

      CompactRoute best{};
      best.route_type = 0;
      best.maze_slot = -1;
      const int x_lo = min(gx1, gx2), x_hi = max(gx1, gx2);
      const int y_lo = min(gy1, gy2), y_hi = max(gy1, gy2);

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
          float cost = queryEdgeSegH(pref_h, lh, gy1, x_lo, x_hi, g.X, g.Y);
          if (u_pin_scale > 0.0f) cost += u_pin_scale * queryViaStack(pref_via, 0, lh, gx1, gy1, plane, g.Y);
          if (v_pin_scale > 0.0f) cost += v_pin_scale * queryViaStack(pref_via, 0, lh, gx2, gy2, plane, g.Y);
          if (cost < best_c) { best_c = cost; best_l = lh; }
        }
        best.route_type = 1;
        best.l1 = static_cast<uint8_t>(best_l);
        routes[e] = best;
        if (out_l_dirs != nullptr) out_l_dirs[e] = geom_straight ? kDirStraight : kDirHFirst;
        scatterEdgeDiffSegH(diff_h, best_l, gy1, x_lo, x_hi, g.X, g.Y, 1.0f);
        if (u_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, best_l, gx1, gy1, plane, g.Y, u_pin_scale);
        if (v_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, best_l, gx2, gy2, plane, g.Y, v_pin_scale);
        continue;
      }
      if (gx1 == gx2) {
        float best_c = 1.0e30f;
        int best_l = (g.n_v > 0) ? g.v_layers[0] : g.l_start;
        for (int b = 0; b < g.n_v; ++b) {
          const int lv = g.v_layers[b];
          float cost = queryEdgeSegV(pref_v, lv, gx1, y_lo, y_hi, g.X, g.Y);
          if (u_pin_scale > 0.0f) cost += u_pin_scale * queryViaStack(pref_via, 0, lv, gx1, gy1, plane, g.Y);
          if (v_pin_scale > 0.0f) cost += v_pin_scale * queryViaStack(pref_via, 0, lv, gx2, gy2, plane, g.Y);
          if (cost < best_c) { best_c = cost; best_l = lv; }
        }
        best.route_type = 2;
        best.l1 = static_cast<uint8_t>(best_l);
        routes[e] = best;
        if (out_l_dirs != nullptr) out_l_dirs[e] = geom_straight ? kDirStraight : kDirVFirst;
        scatterEdgeDiffSegV(diff_v, best_l, gx1, y_lo, y_hi, g.X, g.Y, 1.0f);
        if (u_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, best_l, gx1, gy1, plane, g.Y, u_pin_scale);
        if (v_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, best_l, gx2, gy2, plane, g.Y, v_pin_scale);
        continue;
      }

      float best_cost = 1.0e30f;
      best.route_type = 3;
      best.l1 = static_cast<uint8_t>((g.n_h > 0) ? g.h_layers[0] : g.l_start);
      best.l2 = static_cast<uint8_t>((g.n_v > 0) ? g.v_layers[0] : g.l_start);
      for (int a = 0; a < g.n_h; ++a) {
        const int lh = g.h_layers[a];
        const float hy1 = queryEdgeSegH(pref_h, lh, gy1, x_lo, x_hi, g.X, g.Y) +
                          (u_pin_scale > 0.0f ? u_pin_scale * queryViaStack(pref_via, 0, lh, gx1, gy1, plane, g.Y) : 0.0f);
        const float hy2 = queryEdgeSegH(pref_h, lh, gy2, x_lo, x_hi, g.X, g.Y) +
                          (v_pin_scale > 0.0f ? v_pin_scale * queryViaStack(pref_via, 0, lh, gx2, gy2, plane, g.Y) : 0.0f);
        for (int b = 0; b < g.n_v; ++b) {
          const int lv = g.v_layers[b];
          const float vx2 = queryEdgeSegV(pref_v, lv, gx2, y_lo, y_hi, g.X, g.Y) +
                            (v_pin_scale > 0.0f ? v_pin_scale * queryViaStack(pref_via, 0, lv, gx2, gy2, plane, g.Y) : 0.0f);
          const float vx1 = queryEdgeSegV(pref_v, lv, gx1, y_lo, y_hi, g.X, g.Y) +
                            (u_pin_scale > 0.0f ? u_pin_scale * queryViaStack(pref_via, 0, lv, gx1, gy1, plane, g.Y) : 0.0f);
          const float ch = hy1 + vx2 + queryViaStack(pref_via, lh, lv, gx2, gy1, plane, g.Y);
          if (ch < best_cost) { best_cost = ch; best.route_type = 3; best.l1 = lh; best.l2 = lv; }
          const float cv = vx1 + hy2 + queryViaStack(pref_via, lv, lh, gx1, gy2, plane, g.Y);
          if (cv < best_cost) { best_cost = cv; best.route_type = 4; best.l1 = lv; best.l2 = lh; }
        }
      }
      routes[e] = best;
      if (out_l_dirs != nullptr) {
        out_l_dirs[e] = geom_straight ? kDirStraight : ((best.route_type == 4) ? kDirVFirst : kDirHFirst);
      }
      if (best.route_type == 3) {
        scatterEdgeDiffSegH(diff_h, best.l1, gy1, x_lo, x_hi, g.X, g.Y, 1.0f);
        scatterEdgeDiffSegV(diff_v, best.l2, gx2, y_lo, y_hi, g.X, g.Y, 1.0f);
        addViaStackAtomic(via_cnt_3d, best.l1, best.l2, gx2, gy1, plane, g.Y, 1.0f);
      } else {
        scatterEdgeDiffSegV(diff_v, best.l1, gx1, y_lo, y_hi, g.X, g.Y, 1.0f);
        scatterEdgeDiffSegH(diff_h, best.l2, gy2, x_lo, x_hi, g.X, g.Y, 1.0f);
        addViaStackAtomic(via_cnt_3d, best.l1, best.l2, gx1, gy2, plane, g.Y, 1.0f);
      }
      if (u_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, best.l1, gx1, gy1, plane, g.Y, u_pin_scale);
      if (v_pin_scale > 0.0f) addViaStackAtomic(via_cnt_3d, 0, best.l2, gx2, gy2, plane, g.Y, v_pin_scale);
    }
    return;
  }

  // Step 1: Load tree vertices, GCell coords, parent local index, and incoming edge ID
  for (int k = lane; k < vtx_cnt; k += 32) {
    const int gv = net_flat_topo_idx[t_start + k];
    s_topo_gv[slot][k] = gv;
    s_gx[slot][k] = static_cast<int16_t>(coordToBin(newx[gv], g.xl, g.inv_gw, g.X));
    s_gy[slot][k] = static_cast<int16_t>(coordToBin(newy[gv], g.yl, g.inv_gh, g.Y));
    s_need_pin[slot][k] = (gv < num_pins) ? 1 : 0;
  }
  __syncwarp();

  for (int k = lane; k < vtx_cnt; k += 32) {
    if (k == 0) {
      s_fa_loc[slot][0] = -1;
      s_in_edge[slot][0] = -1;
    } else {
      const int gv = s_topo_gv[slot][k];
      const int fa = vtx_fa[gv];
      int p_loc = 0;
      for (int m = 0; m < k; ++m) {
        if (s_topo_gv[slot][m] == fa) { p_loc = m; break; }
      }
      s_fa_loc[slot][k] = static_cast<int8_t>(p_loc);
      int in_e = -1;
      for (int ei = flat_to_start[fa]; ei < flat_to_start[fa + 1]; ++ei) {
        if (flat_to[ei] == gv) { in_e = ei; break; }
      }
      s_in_edge[slot][k] = in_e;
    }
  }
  __syncwarp();

  // Deduplicate co-located M1 pin access vias across ALL vertices of the net in the same GCell
  // (matches GRDatabase::setupGrNets selectedAccessPoints)
  if (lane == 0) {
    for (int k = 1; k < vtx_cnt; ++k) {
      if (!s_need_pin[slot][k]) continue;
      for (int m = 0; m < k; ++m) {
        if (s_gx[slot][m] == s_gx[slot][k] && s_gy[slot][m] == s_gy[slot][k]) {
          s_need_pin[slot][m] = 1;
          s_need_pin[slot][k] = 0;
          break;
        }
      }
    }
  }
  __syncwarp();

  // Step 2: Bottom-Up Post-Order 3D Tree DP (exact CUGR/GPUGR PatternRoute.cu)
  for (int k = vtx_cnt - 1; k >= 0; --k) {
    if (lane == 0) {
      int cnt = 0;
      for (int m = k + 1; m < vtx_cnt; ++m) {
        if (s_fa_loc[slot][m] == k) {
          s_cur_children[slot][cnt++] = static_cast<int8_t>(m);
        }
      }
      s_cur_deg[slot] = cnt;
    }
    __syncwarp();

    const int deg_c = s_cur_deg[slot];
    const int gx_u = s_gx[slot][k];
    const int gy_u = s_gy[slot][k];
    const bool need_pin = (s_need_pin[slot][k] != 0);

    if (lane < g.L) {
      float best_dp = 1.0e30f;
      uint8_t best_span = static_cast<uint8_t>((g.l_start << 4) | g.l_start);
      if (lane >= g.l_start) {
        const int lo_min = need_pin ? 0 : g.l_start;
        const int lo_max = need_pin ? 0 : lane;
        const int hi_min = max(lane, g.l_start);
        for (int lo = lo_min; lo <= lo_max; ++lo) {
          for (int hi = hi_min; hi < g.L; ++hi) {
            float c_span = queryViaStack(pref_via, lo, hi, gx_u, gy_u, plane, g.Y);
            const int l_beg = max(lo, g.l_start);
            for (int j = 0; j < deg_c; ++j) {
              const int loc_c = s_cur_children[slot][j];
              float min_c = 1.0e30f;
              for (int l = l_beg; l <= hi; ++l) {
                min_c = fminf(min_c, s_arrive_parent[slot][loc_c][l]);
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
      s_dp_cur[slot][lane] = best_dp;
      s_node_span[slot][k][lane] = best_span;
    }
    __syncwarp();

    // Transition vertex k along its parent edge (fa -> k) into s_arrive_parent[k][l_fa]
    if (k > 0 && lane < g.L) {
      const int p = s_fa_loc[slot][k];
      const int gx_p = s_gx[slot][p];
      const int gy_p = s_gy[slot][p];
      const int x_lo = min(gx_p, gx_u), x_hi = max(gx_p, gx_u);
      const int y_lo = min(gy_p, gy_u), y_hi = max(gy_p, gy_u);

      float arrive = 1.0e30f;
      uint8_t sec_l = static_cast<uint8_t>(g.l_start);

      if (lane >= g.l_start) {
        if (gx_p == gx_u && gy_p == gy_u) {
          arrive = s_dp_cur[slot][lane];
          sec_l = static_cast<uint8_t>(lane);
        } else if (gy_p == gy_u) {
          if (g.layer_is_h[lane]) {
            arrive = queryEdgeSegH(pref_h, lane, gy_p, x_lo, x_hi, g.X, g.Y) + s_dp_cur[slot][lane];
            sec_l = static_cast<uint8_t>(lane);
          }
        } else if (gx_p == gx_u) {
          if (!g.layer_is_h[lane]) {
            arrive = queryEdgeSegV(pref_v, lane, gx_p, y_lo, y_hi, g.X, g.Y) + s_dp_cur[slot][lane];
            sec_l = static_cast<uint8_t>(lane);
          }
        } else {
          if (g.layer_is_h[lane]) {
            // H-first from parent p: (gx_p, gy_p)->(gx_u, gy_p) on lh=lane, then V on lv to (gx_u, gy_u)
            const float seg1 = queryEdgeSegH(pref_h, lane, gy_p, x_lo, x_hi, g.X, g.Y);
            for (int b = 0; b < g.n_v; ++b) {
              const int lv = g.v_layers[b];
              const float cand = seg1 + queryViaStack(pref_via, lane, lv, gx_u, gy_p, plane, g.Y) +
                                 queryEdgeSegV(pref_v, lv, gx_u, y_lo, y_hi, g.X, g.Y) + s_dp_cur[slot][lv];
              if (cand < arrive) {
                arrive = cand;
                sec_l = static_cast<uint8_t>(lv);
              }
            }
          } else {
            // V-first from parent p: (gx_p, gy_p)->(gx_p, gy_u) on lv=lane, then H on lh to (gx_u, gy_u)
            const float seg1 = queryEdgeSegV(pref_v, lane, gx_p, y_lo, y_hi, g.X, g.Y);
            for (int a = 0; a < g.n_h; ++a) {
              const int lh = g.h_layers[a];
              const float cand = seg1 + queryViaStack(pref_via, lane, lh, gx_p, gy_u, plane, g.Y) +
                                 queryEdgeSegH(pref_h, lh, gy_u, x_lo, x_hi, g.X, g.Y) + s_dp_cur[slot][lh];
              if (cand < arrive) {
                arrive = cand;
                sec_l = static_cast<uint8_t>(lh);
              }
            }
          }
        }
      }
      s_arrive_parent[slot][k][lane] = arrive;
      s_second_leg[slot][k][lane] = sec_l;
    }
    __syncwarp();
  }

  // Step 3: Top-Down Traceback & Demand Commit
  if (lane == 0) {
    float best_root = 1.0e30f;
    int best_l = g.l_start;
    for (int l = g.l_start; l < g.L; ++l) {
      if (s_dp_cur[slot][l] < best_root) {
        best_root = s_dp_cur[slot][l];
        best_l = l;
      }
    }
    const uint8_t root_span = s_node_span[slot][0][best_l];
    s_chosen_span[slot][0] = root_span;
    const int r_lo = root_span >> 4;
    const int r_hi = root_span & 0x0f;
    if (r_hi > r_lo) {
      addViaStackAtomic(via_cnt_3d, r_lo, r_hi, s_gx[slot][0], s_gy[slot][0], plane, g.Y, 1.0f);
    }

    for (int k = 1; k < vtx_cnt; ++k) {
      const int p = s_fa_loc[slot][k];
      const uint8_t p_span = s_chosen_span[slot][p];
      const int p_lo = max(static_cast<int>(p_span >> 4), g.l_start);
      const int p_hi = static_cast<int>(p_span & 0x0f);

      float best_arr = 1.0e30f;
      int l_first = p_lo;
      for (int l = p_lo; l <= p_hi; ++l) {
        if (s_arrive_parent[slot][k][l] < best_arr) {
          best_arr = s_arrive_parent[slot][k][l];
          l_first = l;
        }
      }
      const int l_sec = s_second_leg[slot][k][l_first];
      const uint8_t k_span = s_node_span[slot][k][l_sec];
      s_chosen_span[slot][k] = k_span;
      const int k_lo = k_span >> 4;
      const int k_hi = k_span & 0x0f;
      if (k_hi > k_lo) {
        addViaStackAtomic(via_cnt_3d, k_lo, k_hi, s_gx[slot][k], s_gy[slot][k], plane, g.Y, 1.0f);
      }

      const int e = s_in_edge[slot][k];
      if (e >= 0) {
        const int u_gv = s_topo_gv[slot][p];
        const int c_gv = s_topo_gv[slot][k];
        const bool geom_straight = (fabsf(newx[c_gv] - newx[u_gv]) < 1.0e-4f) ||
                                   (fabsf(newy[c_gv] - newy[u_gv]) < 1.0e-4f);
        const int gx1 = s_gx[slot][p], gy1 = s_gy[slot][p];
        const int gx2 = s_gx[slot][k], gy2 = s_gy[slot][k];
        const int x_lo = min(gx1, gx2), x_hi = max(gx1, gx2);
        const int y_lo = min(gy1, gy2), y_hi = max(gy1, gy2);

        CompactRoute rt{};
        rt.maze_slot = -1;
        if (gx1 == gx2 && gy1 == gy2) {
          rt.route_type = 0;
          if (out_l_dirs != nullptr) out_l_dirs[e] = geom_straight ? kDirStraight : kDirHFirst;
        } else if (gy1 == gy2) {
          rt.route_type = 1;
          rt.l1 = static_cast<uint8_t>(l_first);
          scatterEdgeDiffSegH(diff_h, l_first, gy1, x_lo, x_hi, g.X, g.Y, 1.0f);
          if (out_l_dirs != nullptr) out_l_dirs[e] = geom_straight ? kDirStraight : kDirHFirst;
        } else if (gx1 == gx2) {
          rt.route_type = 2;
          rt.l1 = static_cast<uint8_t>(l_first);
          scatterEdgeDiffSegV(diff_v, l_first, gx1, y_lo, y_hi, g.X, g.Y, 1.0f);
          if (out_l_dirs != nullptr) out_l_dirs[e] = geom_straight ? kDirStraight : kDirVFirst;
        } else if (g.layer_is_h[l_first]) {
          rt.route_type = 3;
          rt.l1 = static_cast<uint8_t>(l_first);
          rt.l2 = static_cast<uint8_t>(l_sec);
          scatterEdgeDiffSegH(diff_h, l_first, gy1, x_lo, x_hi, g.X, g.Y, 1.0f);
          scatterEdgeDiffSegV(diff_v, l_sec, gx2, y_lo, y_hi, g.X, g.Y, 1.0f);
          addViaStackAtomic(via_cnt_3d, l_first, l_sec, gx2, gy1, plane, g.Y, 1.0f);
          if (out_l_dirs != nullptr) out_l_dirs[e] = geom_straight ? kDirStraight : kDirHFirst;
        } else {
          rt.route_type = 4;
          rt.l1 = static_cast<uint8_t>(l_first);
          rt.l2 = static_cast<uint8_t>(l_sec);
          scatterEdgeDiffSegV(diff_v, l_first, gx1, y_lo, y_hi, g.X, g.Y, 1.0f);
          scatterEdgeDiffSegH(diff_h, l_sec, gy2, x_lo, x_hi, g.X, g.Y, 1.0f);
          addViaStackAtomic(via_cnt_3d, l_first, l_sec, gx1, gy2, plane, g.Y, 1.0f);
          if (out_l_dirs != nullptr) out_l_dirs[e] = geom_straight ? kDirStraight : kDirVFirst;
        }
        routes[e] = rt;
      }
    }
  }
}

}  // namespace

// ============================================================================
// Pure-CUDA Raw-Pointer Host Launchers exposed to native_gpugr_cuda.cpp
// ============================================================================

void launchStampPinAndMacrosCuda(
    const float* pin_x, const float* pin_y, int num_pins,
    const float* node_x, const float* node_y,
    const float* node_sx, const float* node_sy,
    const uint8_t* mov_macro_mask, int num_mov,
    Grid3DMeta g, float pin_m2_obs_per_pin,
    const float* cap_3d, float* mov_obs_3d, float* base_via_cnt_3d,
    cudaStream_t stream) {
  if (num_pins > 0 && pin_x != nullptr && pin_y != nullptr) {
    stampPinAccessKernel<<<(num_pins + 255) / 256, 256, 0, stream>>>(
        pin_x, pin_y, num_pins, g, pin_m2_obs_per_pin, mov_obs_3d, base_via_cnt_3d);
  }
  if (num_mov > 0 && node_x != nullptr && mov_macro_mask != nullptr) {
    stampMovableMacrosKernel<<<(num_mov + 255) / 256, 256, 0, stream>>>(
        node_x, node_y, node_sx, node_sy, mov_macro_mask, num_mov, g, cap_3d, mov_obs_3d);
  }
}

void launchUpdate3dCostsOnlyCuda(
    const float* cap_3d, const float* fix_obs_3d, const float* mov_obs_3d,
    const float* raw_wire_dmd_3d, const float* via_cnt_3d,
    Grid3DMeta g, float slope, float ovfl_w, float unit_via_cost,
    float* cost_wire_3d, float* cost_via_3d, cudaStream_t stream) {
  const size_t tot = static_cast<size_t>(g.L) * g.X * g.Y;
  update3dCongestionCostsKernel<<<(tot + 255) / 256, 256, 0, stream>>>(
      cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, via_cnt_3d,
      g, slope, ovfl_w, unit_via_cost, cost_wire_3d, cost_via_3d);
}

void launchBuildPrefixes3dOnlyCuda(
    const float* cost_wire_3d, const float* cost_via_3d, Grid3DMeta g,
    float* pref_h, float* pref_v, float* pref_via, cudaStream_t stream) {
  buildPrefH3dKernel<<<(g.L * g.Y + 255) / 256, 256, 0, stream>>>(cost_wire_3d, g, pref_h);
  buildPrefV3dKernel<<<(g.L * g.X + 255) / 256, 256, 0, stream>>>(cost_wire_3d, g, pref_v);
  buildPrefVia3dKernel<<<(g.X * g.Y + 255) / 256, 256, 0, stream>>>(cost_via_3d, g, pref_via);
}

void launchDgrSoftLStepCuda(
    const float* nx_f, const float* ny_f,
    const int32_t* flat_from, const int32_t* flat_to,
    const int32_t* vtx_tree_deg, int num_pins, int num_edges, Grid3DMeta g,
    const float* cost_wire_3d, const float* pref_h, const float* pref_v, const float* pref_via,
    float dgr_temp, bool scatter_demand, float alpha,
    const float* base_via_cnt_3d,
    float* diff_h, float* diff_v, float* next_via_cnt,
    float* raw_wire_dmd_3d, float* via_cnt_3d,
    float* soft_weights, int32_t* l_dirs, cudaStream_t stream) {
  dgrSoftLPatternForwardScatterKernel<<<(num_edges + 255) / 256, 256, 0, stream>>>(
      nx_f, ny_f, flat_from, flat_to, vtx_tree_deg, num_pins, num_edges, g,
      cost_wire_3d, pref_h, pref_v, pref_via,
      dgr_temp, scatter_demand, diff_h, diff_v, next_via_cnt,
      soft_weights, l_dirs);
  if (scatter_demand) {
    const size_t tot = static_cast<size_t>(g.L) * g.X * g.Y;
    scanDiffHBlendKernel<<<(g.L * g.Y + 255) / 256, 256, 0, stream>>>(
        diff_h, g, alpha, raw_wire_dmd_3d);
    scanDiffVBlendKernel<<<(g.L * g.X + 255) / 256, 256, 0, stream>>>(
        diff_v, g, alpha, raw_wire_dmd_3d);
    blendViaCntKernel<<<(tot + 255) / 256, 256, 0, stream>>>(
        base_via_cnt_3d, next_via_cnt, tot, alpha, via_cnt_3d);
  }
}

void launchLzBatchStepCuda(
    const float* nx_f, const float* ny_f,
    const int32_t* flat_from, const int32_t* flat_to,
    const int32_t* vtx_tree_deg, int num_pins, int num_edges,
    int batch_id, int num_batches, bool enable_z, Grid3DMeta g,
    const float* pref_h, const float* pref_v, const float* pref_via,
    CompactRoute* routes, int32_t* out_l_dirs, float* diff_h, float* diff_v,
    float* raw_wire_dmd_3d, float* via_cnt_3d, cudaStream_t stream) {
  route3dLzBatchKernel<<<(num_edges + 255) / 256, 256, 0, stream>>>(
      nx_f, ny_f, flat_from, flat_to, vtx_tree_deg, num_pins, num_edges,
      batch_id, num_batches, enable_z, g, pref_h, pref_v, pref_via,
      routes, out_l_dirs, diff_h, diff_v, via_cnt_3d);
  scanDiffAccumulateHKernel<<<(g.L * g.Y + 255) / 256, 256, 0, stream>>>(
      diff_h, g, raw_wire_dmd_3d);
  scanDiffAccumulateVKernel<<<(g.L * g.X + 255) / 256, 256, 0, stream>>>(
      diff_v, g, raw_wire_dmd_3d);
}

void launchClassifyOverflowEdgesCuda(
    const float* nx_f, const float* ny_f,
    const int32_t* flat_from, const int32_t* flat_to,
    const CompactRoute* routes, const MazeSeg* maze_segs,
    int num_edges, int margin, int tiles_y, Grid3DMeta g,
    const float* cap_3d, const float* fix_obs_3d,
    const float* mov_obs_3d, const float* raw_wire_dmd_3d,
    int32_t* tile_counters, int32_t* smem_color, int32_t* smem_sub,
    int32_t* large_queue, int32_t* large_cnt, cudaStream_t stream) {
  classifyOverflowEdgesKernel<<<(num_edges + 255) / 256, 256, 0, stream>>>(
      nx_f, ny_f, flat_from, flat_to, routes, maze_segs,
      num_edges, margin, tiles_y, g, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d,
      tile_counters, smem_color, smem_sub, large_queue, large_cnt);
}

void launchSmemXzyzBspMazeCuda(
    const int32_t* active_edges, int num_active,
    const float* nx_f, const float* ny_f,
    const int32_t* flat_from, const int32_t* flat_to,
    const int32_t* vtx_tree_deg, int num_pins,
    int margin, int num_sweeps, float vio_penalty, float base_via_cost, Grid3DMeta g,
    const float* cap_3d, const float* fix_obs_3d, const float* mov_obs_3d,
    float* raw_wire_dmd_3d, float* via_cnt_3d,
    CompactRoute* routes, MazeSeg* maze_segs,
    int32_t* maze_slot_counter, int max_maze_slots, cudaStream_t stream) {
  if (num_active <= 0) return;
  smemXzyzBspMazeKernel<<<num_active, 128, 0, stream>>>(
      active_edges, num_active, nx_f, ny_f, flat_from, flat_to,
      vtx_tree_deg, num_pins, margin, num_sweeps, vio_penalty, base_via_cost, g,
      cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, via_cnt_3d,
      routes, maze_segs, maze_slot_counter, max_maze_slots);
}

void launchGlobalSlotXzyzBspMazeCuda(
    const int32_t* batch_edges, int num_in_batch,
    const float* nx_f, const float* ny_f,
    const int32_t* flat_from, const int32_t* flat_to,
    const int32_t* vtx_tree_deg, int num_pins,
    int margin, int num_sweeps, float vio_penalty, float base_via_cost, Grid3DMeta g,
    const float* cap_3d, const float* fix_obs_3d, const float* mov_obs_3d,
    float* raw_wire_dmd_3d, float* via_cnt_3d,
    float* g_dist_slots, uint8_t* g_par_slots,
    CompactRoute* routes, MazeSeg* maze_segs,
    int32_t* maze_slot_counter, int max_maze_slots, cudaStream_t stream) {
  if (num_in_batch <= 0) return;
  globalSlotXzyzBspMazeKernel<<<num_in_batch, 256, 0, stream>>>(
      batch_edges, num_in_batch, nx_f, ny_f, flat_from, flat_to,
      vtx_tree_deg, num_pins, margin, num_sweeps, vio_penalty, base_via_cost, g,
      cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d, via_cnt_3d,
      g_dist_slots, g_par_slots, routes, maze_segs, maze_slot_counter, max_maze_slots);
}

void launchFinalizeViaDemandCuda(
    const float* via_cnt_3d, size_t tot, float* via_dmd_3d, cudaStream_t stream) {
  finalizeViaDemandAndStatsKernel<<<(tot + 255) / 256, 256, 0, stream>>>(
      via_cnt_3d, tot, via_dmd_3d);
}

void launchFinalizeViaDemandGridCuda(
    const float* via_cnt_3d, Grid3DMeta g, float* via_dmd_3d, cudaStream_t stream) {
  const size_t tot = static_cast<size_t>(g.L) * g.X * g.Y;
  finalizeViaDemandGridKernel<<<(tot + 255) / 256, 256, 0, stream>>>(
      via_cnt_3d, g, via_dmd_3d);
}

void launchStampMovableCellObsExactCuda(
    const float* node_x, const float* node_y, int num_nodes,
    double inv_scale, double shift_x, double shift_y,
    const int32_t* mov_obs_node_ids,
    const int32_t* mov_obs_layer,
    const int32_t* mov_obs_rel_box_dbu,
    int num_mov_rects,
    const int32_t* tracks_flat,
    const int32_t* track_layer_offsets,
    const int32_t* grid_track_starts,
    const int32_t* grid_track_ends,
    const int32_t* centers_x,
    const int32_t* centers_y,
    int die_xl, int die_yl, int die_xh, int die_yh,
    int max_grid, int words_per_track, Grid3DMeta g,
    uint32_t* track_edge_bits,
    float* mov_obs_3d,
    cudaStream_t stream) {
  if (num_mov_rects <= 0 || words_per_track <= 0) return;
  stampMovableObsTrackBitsKernel<<<(num_mov_rects + 255) / 256, 256, 0, stream>>>(
      node_x, node_y, num_nodes, inv_scale, shift_x, shift_y,
      mov_obs_node_ids, mov_obs_layer, mov_obs_rel_box_dbu, num_mov_rects,
      tracks_flat, track_layer_offsets, centers_x, centers_y,
      die_xl, die_yl, die_xh, die_yh, words_per_track, g, track_edge_bits);
  const size_t tot = static_cast<size_t>(g.L) * g.X * g.Y;
  reduceTrackBitsToMovObs3dKernel<<<(tot + 255) / 256, 256, 0, stream>>>(
      track_edge_bits, grid_track_starts, grid_track_ends,
      max_grid, words_per_track, g, mov_obs_3d);
}

void launchComputeEdgeWlViasAndNetOvflCuda(
    const float* nx_f, const float* ny_f,
    const int32_t* flat_from, const int32_t* flat_to,
    const int32_t* edge_net_id, const CompactRoute* routes, const MazeSeg* maze_segs,
    int num_edges, int num_nets, bool use_edge_indexing, Grid3DMeta g,
    const float* cap_3d, const float* fix_obs_3d, const float* mov_obs_3d,
    const float* raw_wire_dmd_3d,
    int32_t* net_is_ovfl, double* out_wl_vias, cudaStream_t stream) {
  computeEdgeWlViasAndNetOvflKernel<<<(num_edges + 255) / 256, 256, 0, stream>>>(
      nx_f, ny_f, flat_from, flat_to, edge_net_id, routes, maze_segs,
      num_edges, num_nets, use_edge_indexing, g, cap_3d, fix_obs_3d, mov_obs_3d, raw_wire_dmd_3d,
      net_is_ovfl, out_wl_vias);
}

void launchScheduleNetsStratifiedSpatialCuda(
    const float* nx_f, const float* ny_f,
    const int32_t* net_flat_topo_idx, const int32_t* net_topo_start,
    int num_nets, int occ_tiles_x, int occ_tiles_y, Grid3DMeta g,
    int32_t* tile_occ, int32_t* net_batch_id, int32_t* batch_counts,
    cudaStream_t stream) {
  if (num_nets <= 0) return;
  computeNetScheduleBatchKernel<<<(num_nets + 255) / 256, 256, 0, stream>>>(
      nx_f, ny_f, net_flat_topo_idx, net_topo_start,
      num_nets, occ_tiles_x, occ_tiles_y, g,
      tile_occ, net_batch_id, batch_counts);
}

void launchScatterNetsToBatchesCuda(
    const int32_t* net_batch_id, int num_nets,
    int32_t* batch_cursors, int32_t* batch_net_ids,
    cudaStream_t stream) {
  if (num_nets <= 0) return;
  scatterNetsToBatchesKernel<<<(num_nets + 255) / 256, 256, 0, stream>>>(
      net_batch_id, num_nets, batch_cursors, batch_net_ids);
}

void launchTreePatternBatchStepCuda(
    const int32_t* batch_net_ids, int batch_offset, int num_in_batch,
    const float* nx_f, const float* ny_f,
    const int32_t* vtx_fa, const int32_t* flat_to, const int32_t* flat_to_start,
    const int32_t* net_flat_topo_idx, const int32_t* net_topo_start,
    const int32_t* vtx_tree_deg, int num_pins, Grid3DMeta g,
    const float* pref_h, const float* pref_v, const float* pref_via,
    CompactRoute* routes, int32_t* out_l_dirs,
    float* diff_h, float* diff_v,
    float* raw_wire_dmd_3d, float* via_cnt_3d, cudaStream_t stream) {
  if (num_in_batch <= 0) return;
  dim3 block(32, kTreeNetsPerBlock);
  const int blocks = (num_in_batch + kTreeNetsPerBlock - 1) / kTreeNetsPerBlock;
  route3dTreePatternBatchKernel<<<blocks, block, 0, stream>>>(
      batch_net_ids, batch_offset, num_in_batch,
      nx_f, ny_f, vtx_fa, flat_to, flat_to_start,
      net_flat_topo_idx, net_topo_start, vtx_tree_deg, num_pins, g,
      pref_h, pref_v, pref_via, routes, out_l_dirs,
      diff_h, diff_v, via_cnt_3d);
  scanDiffAccumulateHKernel<<<(g.L * g.Y + 255) / 256, 256, 0, stream>>>(
      diff_h, g, raw_wire_dmd_3d);
  scanDiffAccumulateVKernel<<<(g.L * g.X + 255) / 256, 256, 0, stream>>>(
      diff_v, g, raw_wire_dmd_3d);
}

}  // namespace ecc_placeopt::ops::native_gpugr
