/**
 * @file   gpu_rsmt_cuda_kernel.cu
 * @brief  Pure CUDA kernels (zero PyTorch headers for nvcc C++14 compatibility)
 *         for Congestion/Obstacle-Aware RSMT and deterministic CSR topology.
 */

#include <ecc_placeopt/ops/native_gpugr/native_gpugr_common.h>

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace ecc_placeopt::ops::native_gpugr {

namespace {

struct DeviceMetricGrid {
  const float* w_h;      // [nx, ny]
  const float* w_v;      // [nx, ny]
  const double* pref_h;  // [ny, nx + 1]
  const double* pref_v;  // [nx, ny + 1]
  int nx;
  int ny;
  double xl;
  double yl;
  double dx;
  double dy;
  double inv_dx;
  double inv_dy;
  bool enabled;

  __device__ __forceinline__ int binX(double x) const {
    int i = static_cast<int>(floor((x - xl) * inv_dx));
    return i < 0 ? 0 : (i >= nx ? nx - 1 : i);
  }

  __device__ __forceinline__ int binY(double y) const {
    int j = static_cast<int>(floor((y - yl) * inv_dy));
    return j < 0 ? 0 : (j >= ny ? ny - 1 : j);
  }

  __device__ __forceinline__ double antiderivH(double x, int row_j) const {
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
    const double w = fmax(static_cast<double>(w_h[static_cast<size_t>(k) * ny + row_j]), 1.0);
    return dx * (pref_h[base_p + k] + frac * w);
  }

  __device__ __forceinline__ double antiderivV(double y, int col_i) const {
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
    const double w = fmax(static_cast<double>(w_v[static_cast<size_t>(col_i) * ny + l]), 1.0);
    return dy * (pref_v[base_p + l] + frac * w);
  }

  __device__ __forceinline__ float dist(float x1, float y1, float x2, float y2) const {
    if (!enabled) {
      return fabsf(x1 - x2) + fabsf(y1 - y2);
    }
    const double dx1 = static_cast<double>(x1);
    const double dy1 = static_cast<double>(y1);
    const double dx2 = static_cast<double>(x2);
    const double dy2 = static_cast<double>(y2);
    const double xmin = fmin(dx1, dx2);
    const double xmax = fmax(dx1, dx2);
    const double ymin = fmin(dy1, dy2);
    const double ymax = fmax(dy1, dy2);

    const int j1 = binY(dy1);
    const int j2 = binY(dy2);
    const int i1 = binX(dx1);
    const int i2 = binX(dx2);
    const double h_y1 = antiderivH(xmax, j1) - antiderivH(xmin, j1);
    const double h_y2 = antiderivH(xmax, j2) - antiderivH(xmin, j2);
    const double v_x2 = antiderivV(ymax, i2) - antiderivV(ymin, i2);
    const double v_x1 = antiderivV(ymax, i1) - antiderivV(ymin, i1);
    return static_cast<float>(fmin(h_y1 + v_x2, v_x1 + h_y2));
  }
};

__global__ void buildMetricPrefHKernel(const float* __restrict__ w_h, int nx, int ny,
                                       double* __restrict__ pref_h) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= ny) return;
  const size_t base_p = static_cast<size_t>(j) * (nx + 1);
  pref_h[base_p] = 0.0;
  double acc = 0.0;
  for (int i = 0; i < nx; ++i) {
    double w = static_cast<double>(w_h[static_cast<size_t>(i) * ny + j]);
    if (!(w >= 1.0)) w = 1.0;
    acc += w;
    pref_h[base_p + i + 1] = acc;
  }
}

__global__ void buildMetricPrefVKernel(const float* __restrict__ w_v, int nx, int ny,
                                       double* __restrict__ pref_v) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nx) return;
  const size_t base_p = static_cast<size_t>(i) * (ny + 1);
  pref_v[base_p] = 0.0;
  double acc = 0.0;
  for (int j = 0; j < ny; ++j) {
    double w = static_cast<double>(w_v[static_cast<size_t>(i) * ny + j]);
    if (!(w >= 1.0)) w = 1.0;
    acc += w;
    pref_v[base_p + j + 1] = acc;
  }
}

__global__ void initPinIdentityKernel(const float* __restrict__ pin_x,
                                      const float* __restrict__ pin_y,
                                      int num_pins,
                                      float* __restrict__ newx,
                                      float* __restrict__ newy,
                                      int32_t* __restrict__ relate_x,
                                      int32_t* __restrict__ relate_y) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= num_pins) return;
  newx[p] = pin_x[p];
  newy[p] = pin_y[p];
  relate_x[p] = p;
  relate_y[p] = p;
}

__global__ void computeMaxSteinerCapKernel(const int32_t* __restrict__ netpin_start,
                                           int num_nets,
                                           int ignore_net_degree,
                                           int32_t* __restrict__ max_st_cap) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= num_nets) return;
  const int deg = netpin_start[n + 1] - netpin_start[n];
  if (deg < 3 || (ignore_net_degree > 0 && deg >= ignore_net_degree) || deg > kMaxSmallDeg) {
    max_st_cap[n] = 0;
  } else {
    max_st_cap[n] = min(deg - 2, 24);
  }
}

__device__ __forceinline__ void median3WithIdx(float a, int ia, float b, int ib, float c, int ic,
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

__global__ void buildRsmtPerNetKernel(
    const float* __restrict__ pin_x,
    const float* __restrict__ pin_y,
    const int32_t* __restrict__ flat_netpin,
    const int32_t* __restrict__ netpin_start,
    const int32_t* __restrict__ tmp_st_offset,
    int num_nets,
    int ignore_net_degree,
    DeviceMetricGrid metric,
    int32_t* __restrict__ actual_st_cnt,
    int32_t* __restrict__ actual_vtx_cnt,
    int32_t* __restrict__ pin_local_fa,
    int32_t* __restrict__ pin_local_topo,
    float* __restrict__ tmp_st_x,
    float* __restrict__ tmp_st_y,
    int32_t* __restrict__ tmp_st_rx,
    int32_t* __restrict__ tmp_st_ry,
    int32_t* __restrict__ tmp_st_local_fa,
    int32_t* __restrict__ tmp_st_topo) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= num_nets) return;

  const int p_start = netpin_start[n];
  const int p_end = netpin_start[n + 1];
  const int deg = p_end - p_start;

  if (deg <= 0) {
    actual_st_cnt[n] = 0;
    actual_vtx_cnt[n] = 0;
    return;
  }

  if (deg == 1 || (ignore_net_degree > 0 && deg >= ignore_net_degree)) {
    actual_st_cnt[n] = 0;
    actual_vtx_cnt[n] = deg;
    for (int i = 0; i < deg; ++i) {
      pin_local_fa[p_start + i] = -1;
      pin_local_topo[p_start + i] = i;
    }
    return;
  }

  if (deg == 2) {
    actual_st_cnt[n] = 0;
    actual_vtx_cnt[n] = 2;
    pin_local_fa[p_start + 0] = -1;
    pin_local_fa[p_start + 1] = 0;
    pin_local_topo[p_start + 0] = 0;
    pin_local_topo[p_start + 1] = 1;
    return;
  }

  if (deg == 3) {
    int gp[3];
    float px[3], py[3];
    for (int i = 0; i < 3; ++i) {
      gp[i] = flat_netpin[p_start + i];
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
      if (fabsf(px[i] - sx) < 1.0e-4f && fabsf(py[i] - sy) < 1.0e-4f) {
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
    return;
  }

  if (deg > kMaxSmallDeg) {
    // Handled by exact block-cooperative Prim's RMST kernel (buildLargeNetPrimRmstBlockKernel)
    actual_st_cnt[n] = 0;
    actual_vtx_cnt[n] = deg;
    return;
  }

  constexpr int kMaxVtx = kMaxSmallDeg + 24;
  constexpr int kMaxEdges = kMaxSmallDeg + 24;
  float vx[kMaxVtx];
  float vy[kMaxVtx];
  int32_t vrx[kMaxVtx];
  int32_t vry[kMaxVtx];

  for (int i = 0; i < deg; ++i) {
    const int gp = flat_netpin[p_start + i];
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

  const int max_st = min(deg - 2, 24);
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
        median3WithIdx(vx[u], vrx[u], vx[v], vrx[v], vx[w], vrx[w], mx, mrx);
        median3WithIdx(vy[u], vry[u], vy[v], vry[v], vy[w], vry[w], my, mry);

        if (fabsf(mx - vx[u]) < 1.0e-4f && fabsf(my - vy[u]) < 1.0e-4f) continue;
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

    if (fabsf(best_mx - vx[best_n1]) < 1.0e-4f && fabsf(best_my - vy[best_n1]) < 1.0e-4f) {
      eu[best_e2] = static_cast<int16_t>(best_n1);
      ev[best_e2] = static_cast<int16_t>(best_n2);
    } else if (fabsf(best_mx - vx[best_n2]) < 1.0e-4f && fabsf(best_my - vy[best_n2]) < 1.0e-4f) {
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

__global__ void scatterGlobalSteinerVerticesKernel(
    const int32_t* __restrict__ flat_netpin,
    const int32_t* __restrict__ netpin_start,
    const int32_t* __restrict__ tmp_st_offset,
    const int32_t* __restrict__ net_steiner_start,
    const int32_t* __restrict__ net_topo_start,
    const int32_t* __restrict__ pin_local_fa,
    const int32_t* __restrict__ pin_local_topo,
    const float* __restrict__ tmp_st_x,
    const float* __restrict__ tmp_st_y,
    const int32_t* __restrict__ tmp_st_rx,
    const int32_t* __restrict__ tmp_st_ry,
    const int32_t* __restrict__ tmp_st_local_fa,
    const int32_t* __restrict__ tmp_st_topo,
    int num_nets,
    float* __restrict__ newx,
    float* __restrict__ newy,
    int32_t* __restrict__ relate_x,
    int32_t* __restrict__ relate_y,
    int32_t* __restrict__ vtx_fa,
    int32_t* __restrict__ vtx_net_id,
    int32_t* __restrict__ net_flat_topo_idx,
    int32_t* __restrict__ out_deg) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= num_nets) return;

  const int p_start = netpin_start[n];
  const int deg = netpin_start[n + 1] - p_start;
  const int st_global_start = net_steiner_start[n];
  const int num_st = net_steiner_start[n + 1] - st_global_start;
  const int topo_start = net_topo_start[n];
  const int tmp_off = tmp_st_offset[n];

  auto loc2glob = [&](int loc) -> int32_t {
    if (loc < 0) return -1;
    if (loc < deg) return flat_netpin[p_start + loc];
    return st_global_start + (loc - deg);
  };

  for (int i = 0; i < deg; ++i) {
    const int gp = flat_netpin[p_start + i];
    const int32_t g_fa = loc2glob(pin_local_fa[p_start + i]);
    vtx_fa[gp] = g_fa;
    vtx_net_id[gp] = n;
    if (g_fa >= 0) atomicAdd(&out_deg[g_fa], 1);
    net_flat_topo_idx[topo_start + i] = loc2glob(pin_local_topo[p_start + i]);
  }

  for (int s = 0; s < num_st; ++s) {
    const int gv = st_global_start + s;
    newx[gv] = tmp_st_x[tmp_off + s];
    newy[gv] = tmp_st_y[tmp_off + s];
    relate_x[gv] = tmp_st_rx[tmp_off + s];
    relate_y[gv] = tmp_st_ry[tmp_off + s];
    const int32_t g_fa = loc2glob(tmp_st_local_fa[tmp_off + s]);
    vtx_fa[gv] = g_fa;
    vtx_net_id[gv] = n;
    if (g_fa >= 0) atomicAdd(&out_deg[g_fa], 1);
    net_flat_topo_idx[topo_start + deg + s] = loc2glob(tmp_st_topo[tmp_off + s]);
  }
}

__global__ void emitCsrEdgesKernel(const int32_t* __restrict__ vtx_fa,
                                   const int32_t* __restrict__ vtx_net_id,
                                   int total_vtx,
                                   int32_t* __restrict__ write_cursor,
                                   int32_t* __restrict__ flat_vtx_from,
                                   int32_t* __restrict__ flat_vtx_to,
                                   int32_t* __restrict__ edge_net_id,
                                   int32_t* __restrict__ vtx_tree_deg) {
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= total_vtx) return;
  const int32_t fa = vtx_fa[v];
  if (fa >= 0) {
    const int32_t pos = atomicAdd(&write_cursor[fa], 1);
    flat_vtx_from[pos] = fa;
    flat_vtx_to[pos] = v;
    edge_net_id[pos] = vtx_net_id[v];
    atomicAdd(&vtx_tree_deg[fa], 1);
    atomicAdd(&vtx_tree_deg[v], 1);
  }
}

__global__ void sortCsrChildrenKernel(const int32_t* __restrict__ flat_vtx_to_start,
                                      int total_vtx,
                                      int32_t* __restrict__ flat_vtx_to) {
  const int u = blockIdx.x * blockDim.x + threadIdx.x;
  if (u >= total_vtx) return;
  const int beg = flat_vtx_to_start[u];
  const int end = flat_vtx_to_start[u + 1];
  if (end - beg <= 1) return;
  for (int i = beg + 1; i < end; ++i) {
    const int32_t key = flat_vtx_to[i];
    int j = i - 1;
    while (j >= beg && flat_vtx_to[j] > key) {
      flat_vtx_to[j + 1] = flat_vtx_to[j];
      --j;
    }
    flat_vtx_to[j + 1] = key;
  }
}

// Exact deterministic block-cooperative O(deg^2) Prim's RMST for high-fanout nets (deg > kMaxSmallDeg)
__global__ void buildLargeNetPrimRmstBlockKernel(
    const int32_t* __restrict__ large_net_ids,
    int num_large_nets,
    const float* __restrict__ pin_x,
    const float* __restrict__ pin_y,
    const int32_t* __restrict__ flat_netpin,
    const int32_t* __restrict__ netpin_start,
    DeviceMetricGrid metric,
    float* __restrict__ g_min_dist,
    int32_t* __restrict__ g_best_from,
    uint8_t* __restrict__ g_in_tree,
    int32_t* __restrict__ actual_st_cnt,
    int32_t* __restrict__ actual_vtx_cnt,
    int32_t* __restrict__ pin_local_fa,
    int32_t* __restrict__ pin_local_topo) {
  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];
  __shared__ float s_ux;
  __shared__ float s_uy;
  __shared__ int32_t s_u;

  const int bid = blockIdx.x;
  if (bid >= num_large_nets) return;
  const int tid = threadIdx.x;
  const int n = large_net_ids[bid];
  const int p_start = netpin_start[n];
  const int deg = netpin_start[n + 1] - p_start;
  if (deg <= 0) return;

  const int gp0 = flat_netpin[p_start];
  const float x0 = pin_x[gp0];
  const float y0 = pin_y[gp0];

  if (tid == 0) {
    actual_st_cnt[n] = 0;
    actual_vtx_cnt[n] = deg;
    pin_local_fa[p_start] = -1;
    pin_local_topo[p_start] = 0;
  }

  // Cap dense O(deg^2) Prim's RMST so unignored ultra-high-fanout nets do not
  // stall a single CUDA block for seconds; use an O(deg) banded spanning tree.
  constexpr int kMaxPrimRmstDeg = 2048;
  if (deg > kMaxPrimRmstDeg) {
    constexpr int kCudaBand = 16;
    for (int i = tid + 1; i < deg; i += 256) {
      const int gpi = flat_netpin[p_start + i];
      const float xi = pin_x[gpi];
      const float yi = pin_y[gpi];
      int32_t best_p = 0;
      float best_d = metric.dist(x0, y0, xi, yi);
      const int j_beg = (i > kCudaBand) ? (i - kCudaBand) : 1;
      for (int j = j_beg; j < i; ++j) {
        const int gpj = flat_netpin[p_start + j];
        const float d = metric.dist(pin_x[gpj], pin_y[gpj], xi, yi);
        if (d < best_d || (d == best_d && j < best_p)) {
          best_d = d;
          best_p = j;
        }
      }
      pin_local_fa[p_start + i] = best_p;
      pin_local_topo[p_start + i] = i;
    }
    return;
  }

  for (int i = tid; i < deg; i += 256) {
    if (i == 0) {
      g_in_tree[p_start] = 1;
      g_min_dist[p_start] = 0.0f;
      g_best_from[p_start] = -1;
    } else {
      const int gpi = flat_netpin[p_start + i];
      g_in_tree[p_start + i] = 0;
      g_min_dist[p_start + i] = metric.dist(x0, y0, pin_x[gpi], pin_y[gpi]);
      g_best_from[p_start + i] = 0;
    }
  }
  __syncthreads();

  for (int step = 1; step < deg; ++step) {
    float local_val = 1.0e30f;
    int32_t local_idx = -1;
    for (int i = tid; i < deg; i += 256) {
      if (!g_in_tree[p_start + i]) {
        const float d = g_min_dist[p_start + i];
        if (local_idx < 0 || d < local_val || (d == local_val && i < local_idx)) {
          local_val = d;
          local_idx = i;
        }
      }
    }
    s_val[tid] = local_val;
    s_idx[tid] = local_idx;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
      if (tid < stride) {
        const int32_t r_idx = s_idx[tid + stride];
        if (r_idx >= 0) {
          const float r_val = s_val[tid + stride];
          const int32_t l_idx = s_idx[tid];
          const float l_val = s_val[tid];
          if (l_idx < 0 || r_val < l_val || (r_val == l_val && r_idx < l_idx)) {
            s_val[tid] = r_val;
            s_idx[tid] = r_idx;
          }
        }
      }
      __syncthreads();
    }

    if (tid == 0) {
      int32_t u = s_idx[0];
      if (u < 0) {
        for (int i = 1; i < deg; ++i) {
          if (!g_in_tree[p_start + i]) { u = i; break; }
        }
      }
      s_u = u;
      if (u >= 0) {
        g_in_tree[p_start + u] = 1;
        pin_local_fa[p_start + u] = g_best_from[p_start + u];
        pin_local_topo[p_start + step] = u;
        const int gpu = flat_netpin[p_start + u];
        s_ux = pin_x[gpu];
        s_uy = pin_y[gpu];
      }
    }
    __syncthreads();

    const int32_t u = s_u;
    if (u < 0) break;
    const float ux = s_ux;
    const float uy = s_uy;
    for (int i = tid; i < deg; i += 256) {
      if (!g_in_tree[p_start + i]) {
        const int gpi = flat_netpin[p_start + i];
        const float d = metric.dist(ux, uy, pin_x[gpi], pin_y[gpi]);
        const float cur = g_min_dist[p_start + i];
        if (d < cur || (d == cur && u < g_best_from[p_start + i])) {
          g_min_dist[p_start + i] = d;
          g_best_from[p_start + i] = u;
        }
      }
    }
    __syncthreads();
  }
}

}  // namespace

void launchBuildLargeNetPrimRmstCuda(
    const int32_t* large_net_ids, int num_large_nets,
    const float* pin_x, const float* pin_y,
    const int32_t* flat_netpin, const int32_t* netpin_start,
    bool metric_enabled, const float* w_h, const float* w_v,
    const double* pref_h, const double* pref_v,
    int nx, int ny, double xl, double yl, double dx, double dy,
    float* g_min_dist, int32_t* g_best_from, uint8_t* g_in_tree,
    int32_t* actual_st_cnt, int32_t* actual_vtx_cnt,
    int32_t* pin_local_fa, int32_t* pin_local_topo,
    cudaStream_t stream) {
  if (num_large_nets <= 0) return;
  DeviceMetricGrid metric{};
  metric.enabled = metric_enabled;
  metric.w_h = w_h;
  metric.w_v = w_v;
  metric.pref_h = pref_h;
  metric.pref_v = pref_v;
  metric.nx = nx;
  metric.ny = ny;
  metric.xl = xl;
  metric.yl = yl;
  metric.dx = dx;
  metric.dy = dy;
  metric.inv_dx = (dx > 1.0e-12) ? (1.0 / dx) : 1.0;
  metric.inv_dy = (dy > 1.0e-12) ? (1.0 / dy) : 1.0;

  buildLargeNetPrimRmstBlockKernel<<<num_large_nets, 256, 0, stream>>>(
      large_net_ids, num_large_nets, pin_x, pin_y, flat_netpin, netpin_start, metric,
      g_min_dist, g_best_from, g_in_tree,
      actual_st_cnt, actual_vtx_cnt, pin_local_fa, pin_local_topo);
}

void launchBuildMetricPrefCuda(const float* w_h, const float* w_v, int nx, int ny,
                               double* pref_h, double* pref_v, cudaStream_t stream) {
  buildMetricPrefHKernel<<<(ny + 255) / 256, 256, 0, stream>>>(w_h, nx, ny, pref_h);
  buildMetricPrefVKernel<<<(nx + 255) / 256, 256, 0, stream>>>(w_v, nx, ny, pref_v);
}

void launchComputeMaxSteinerCapCuda(const int32_t* netpin_start, int num_nets,
                                    int ignore_net_degree, int32_t* max_st_cap,
                                    cudaStream_t stream) {
  computeMaxSteinerCapKernel<<<(num_nets + 255) / 256, 256, 0, stream>>>(
      netpin_start, num_nets, ignore_net_degree, max_st_cap);
}

void launchBuildRsmtPerNetCuda(
    const float* pin_x, const float* pin_y,
    const int32_t* flat_netpin, const int32_t* netpin_start, const int32_t* tmp_st_offset,
    int num_nets, int ignore_net_degree,
    bool metric_enabled, const float* w_h, const float* w_v,
    const double* pref_h, const double* pref_v,
    int nx, int ny, double xl, double yl, double dx, double dy,
    int32_t* actual_st_cnt, int32_t* actual_vtx_cnt,
    int32_t* pin_local_fa, int32_t* pin_local_topo,
    float* tmp_st_x, float* tmp_st_y, int32_t* tmp_st_rx, int32_t* tmp_st_ry,
    int32_t* tmp_st_local_fa, int32_t* tmp_st_topo,
    cudaStream_t stream) {
  DeviceMetricGrid metric{};
  metric.enabled = metric_enabled;
  metric.w_h = w_h;
  metric.w_v = w_v;
  metric.pref_h = pref_h;
  metric.pref_v = pref_v;
  metric.nx = nx;
  metric.ny = ny;
  metric.xl = xl;
  metric.yl = yl;
  metric.dx = dx;
  metric.dy = dy;
  metric.inv_dx = (dx > 1.0e-12) ? (1.0 / dx) : 1.0;
  metric.inv_dy = (dy > 1.0e-12) ? (1.0 / dy) : 1.0;

  buildRsmtPerNetKernel<<<(num_nets + 255) / 256, 256, 0, stream>>>(
      pin_x, pin_y, flat_netpin, netpin_start, tmp_st_offset,
      num_nets, ignore_net_degree, metric,
      actual_st_cnt, actual_vtx_cnt, pin_local_fa, pin_local_topo,
      tmp_st_x, tmp_st_y, tmp_st_rx, tmp_st_ry, tmp_st_local_fa, tmp_st_topo);
}

void launchInitAndScatterSteinerCuda(
    const float* pin_x, const float* pin_y, int num_pins,
    const int32_t* flat_netpin, const int32_t* netpin_start,
    const int32_t* tmp_st_offset, const int32_t* net_steiner_start, const int32_t* net_topo_start,
    const int32_t* pin_local_fa, const int32_t* pin_local_topo,
    const float* tmp_st_x, const float* tmp_st_y,
    const int32_t* tmp_st_rx, const int32_t* tmp_st_ry,
    const int32_t* tmp_st_local_fa, const int32_t* tmp_st_topo,
    int num_nets,
    float* newx, float* newy, int32_t* relate_x, int32_t* relate_y,
    int32_t* vtx_fa, int32_t* vtx_net_id, int32_t* net_flat_topo_idx, int32_t* out_deg,
    cudaStream_t stream) {
  initPinIdentityKernel<<<(num_pins + 255) / 256, 256, 0, stream>>>(
      pin_x, pin_y, num_pins, newx, newy, relate_x, relate_y);
  scatterGlobalSteinerVerticesKernel<<<(num_nets + 255) / 256, 256, 0, stream>>>(
      flat_netpin, netpin_start, tmp_st_offset, net_steiner_start, net_topo_start,
      pin_local_fa, pin_local_topo, tmp_st_x, tmp_st_y, tmp_st_rx, tmp_st_ry,
      tmp_st_local_fa, tmp_st_topo, num_nets,
      newx, newy, relate_x, relate_y, vtx_fa, vtx_net_id, net_flat_topo_idx, out_deg);
}

void launchEmitAndSortCsrEdgesCuda(
    const int32_t* vtx_fa, const int32_t* vtx_net_id,
    const int32_t* flat_vtx_to_start, int total_vtx,
    int32_t* write_cursor, int32_t* flat_vtx_from, int32_t* flat_vtx_to,
    int32_t* edge_net_id, int32_t* vtx_tree_deg,
    cudaStream_t stream) {
  emitCsrEdgesKernel<<<(total_vtx + 255) / 256, 256, 0, stream>>>(
      vtx_fa, vtx_net_id, total_vtx, write_cursor, flat_vtx_from, flat_vtx_to,
      edge_net_id, vtx_tree_deg);
  sortCsrChildrenKernel<<<(total_vtx + 255) / 256, 256, 0, stream>>>(
      flat_vtx_to_start, total_vtx, flat_vtx_to);
}

}  // namespace ecc_placeopt::ops::native_gpugr
