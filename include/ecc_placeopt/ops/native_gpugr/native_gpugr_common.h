#pragma once

/// @file native_gpugr_common.h
/// @brief Shared host/device structures and utilities for Dual-Backend (CUDA + OpenMP CPU)
///        Native 3D Global Router (Gear 1 Matrix-Free 3D DGR L-Pattern, Stratified Discrete
///        3D Steiner Tree Pattern Router, and Gear 2 3D L/Z + X-Z-Y-Z BSP Maze RRR).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define ECC_NGR_HD __host__ __device__ __forceinline__
#else
#define ECC_NGR_HD inline
#endif

namespace ecc_placeopt::ops::native_gpugr {

constexpr int kMaxLayers = 16;
constexpr int kMaxDirLayers = 12;
constexpr int kMaxSmallDeg = 64;
constexpr int kSmemWinX = 32;
constexpr int kSmemWinY = 32;
constexpr int kSmemActLayers = 9;   // 9 * 32 * 32 * (4B + 1B) = 46,080 B < 48 KB default smem
constexpr int kLargeMazeSlots = 8;
constexpr int kMaxMazeSegsPerEdge = 24;

struct Grid3DMeta {
  int L;
  int l_start;  // 1 if skip_m1_route and L > 1 else 0
  int X;
  int Y;
  float xl;
  float yl;
  float gcell_w;
  float gcell_h;
  float inv_gw;
  float inv_gh;
  int n_h;
  int n_v;
  int h_layers[kMaxLayers];
  int v_layers[kMaxLayers];
  uint8_t layer_is_h[kMaxLayers];
  float layer_short_cost[kMaxLayers];
};

// L-shape direction codes matching SteinerTopo / LShapeSegmentOp
constexpr int32_t kDirHFirst = 0;
constexpr int32_t kDirVFirst = 1;
constexpr int32_t kDirStraight = 2;

// Compact route representation (16 bytes aligned) for Gear 2 L/Z + Maze
// route_type:
//   0 = degenerate (same GCell)
//   1 = straight H on l1: (gx1..gx2) at gy1
//   2 = straight V on l1: (gy1..gy2) at gx1
//   3 = L-shape H-first: H on l1 at gy1 (gx1->gx2), V on l2 at gx2 (gy1->gy2)
//   4 = L-shape V-first: V on l1 at gx1 (gy1->gy2), H on l2 at gy2 (gx1->gx2)
//   5 = Z-shape H-V-H:   H on l1 at gy1 (gx1->mid), V on l2 at mid (gy1->gy2), H on l3 at gy2 (mid->gx2)
//   6 = Z-shape V-H-V:   V on l1 at gx1 (gy1->mid), H on l2 at mid (gx1->gx2), V on l3 at gx2 (mid->gy2)
//   7 = Maze multi-bend: segments stored in maze_segs[maze_slot * kMaxMazeSegsPerEdge .. + seg_cnt]
struct alignas(8) CompactRoute {
  uint8_t route_type;
  uint8_t l1;
  uint8_t l2;
  uint8_t l3;
  int16_t mid;
  uint16_t seg_cnt;
  int32_t maze_slot;
};

// Compressed 3D rectilinear wire/via segment emitted by Maze backtracking (8 bytes)
// If layer_from == layer_to: 1D wire segment on layer_from from (x1, y1) to (x2, y2).
// If layer_from != layer_to: vertical Z-via stack at (x1, y1) between layer_from and layer_to.
struct alignas(8) MazeSeg {
  uint8_t layer_from;
  uint8_t layer_to;
  int16_t x1;
  int16_t y1;
  int16_t end_coord;  // x2 if H wire, y2 if V wire, unused if via
};

// Parent step codes for X-Z-Y-Z BSP Maze
enum MazeParent : uint8_t {
  kParentNone = 0,
  kParentSource = 1,
  kParentXNeg = 2,   // came from x - 1
  kParentXPos = 3,   // came from x + 1
  kParentYNeg = 4,   // came from y - 1
  kParentYPos = 5,   // came from y + 1
  kParentZDown = 6,  // came from l - 1
  kParentZUp = 7     // came from l + 1
};

ECC_NGR_HD int clampInt(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

ECC_NGR_HD float fastSigmoid(float x) {
  if (x >= 16.0f) return 1.0f;
  if (x <= -16.0f) return 0.0f;
  return 1.0f / (1.0f + expf(-x));
}

ECC_NGR_HD int coordToBin(float c, float low, float inv_step, int n_bins) {
  int b = static_cast<int>(floorf((c - low) * inv_step));
  return clampInt(b, 0, n_bins - 1);
}

inline Grid3DMeta makeGrid3DMetaHost(int L, int X, int Y, double xl, double yl,
                                     double gcell_w, double gcell_h, bool skip_m1_route,
                                     const std::vector<uint8_t>& h_mask_vec,
                                     const std::vector<float>& short_cost_vec = {}) {
  Grid3DMeta g{};
  g.L = std::min(std::max(L, 1), kMaxLayers);
  g.l_start = (skip_m1_route && g.L > 1) ? 1 : 0;
  g.X = std::max(X, 1);
  g.Y = std::max(Y, 1);
  g.xl = static_cast<float>(xl);
  g.yl = static_cast<float>(yl);
  g.gcell_w = static_cast<float>(std::max(gcell_w, 1.0e-6));
  g.gcell_h = static_cast<float>(std::max(gcell_h, 1.0e-6));
  g.inv_gw = 1.0f / g.gcell_w;
  g.inv_gh = 1.0f / g.gcell_h;
  g.n_h = 0;
  g.n_v = 0;
  for (int l = 0; l < g.L; ++l) {
    const uint8_t is_h = (l < static_cast<int>(h_mask_vec.size()))
                             ? h_mask_vec[l]
                             : static_cast<uint8_t>((l % 2) == 0);
    g.layer_is_h[l] = is_h;
    g.layer_short_cost[l] = (l < static_cast<int>(short_cost_vec.size()))
                                ? short_cost_vec[l]
                                : 0.0f;
    if (l >= g.l_start) {
      if (is_h && g.n_h < kMaxDirLayers) g.h_layers[g.n_h++] = l;
      if (!is_h && g.n_v < kMaxDirLayers) g.v_layers[g.n_v++] = l;
    }
  }
  return g;
}

}  // namespace ecc_placeopt::ops::native_gpugr
