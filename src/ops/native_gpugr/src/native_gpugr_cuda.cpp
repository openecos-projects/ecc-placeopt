/// @file native_gpugr_cuda.cpp
/// @brief Pure-C++17 LibTorch/ATen CUDA host wrappers for Native 3D Global Router
///        (RSMT, Exact Movable Obs, Gear 1 Matrix-Free 3D DGR, Discrete 3D L-Pattern,
///        and Gear 2 3D L/Z + X-Z-Y-Z BSP Maze RRR). Zero Python / pybind11.

#include <ecc_placeopt/ops/native_gpugr/native_gpugr_common.h>
#include <ecc_placeopt/ops/native_gpugr/native_gpugr_kernels.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace ecc_placeopt::ops::native_gpugr {

// ============================================================================
// Raw-pointer CUDA kernel launchers (implemented in *.cu)
// ============================================================================

void launchBuildMetricPrefCuda(const float* w_h, const float* w_v, int nx, int ny,
                               double* pref_h, double* pref_v, cudaStream_t stream);

void launchComputeMaxSteinerCapCuda(const int32_t* netpin_start, int num_nets,
                                    int ignore_net_degree, int32_t* max_st_cap,
                                    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

void launchEmitAndSortCsrEdgesCuda(
    const int32_t* vtx_fa, const int32_t* vtx_net_id,
    const int32_t* flat_vtx_to_start, int total_vtx,
    int32_t* write_cursor, int32_t* flat_vtx_from, int32_t* flat_vtx_to,
    int32_t* edge_net_id, int32_t* vtx_tree_deg,
    cudaStream_t stream);

void launchStampPinAndMacrosCuda(
    const float* pin_x, const float* pin_y, int num_pins,
    const float* node_x, const float* node_y,
    const float* node_sx, const float* node_sy,
    const uint8_t* mov_macro_mask, int num_mov,
    Grid3DMeta g, float pin_m2_obs_per_pin,
    const float* cap_3d, float* mov_obs_3d, float* base_via_cnt_3d,
    cudaStream_t stream);

void launchUpdate3dCostsOnlyCuda(
    const float* cap_3d, const float* fix_obs_3d, const float* mov_obs_3d,
    const float* raw_wire_dmd_3d, const float* via_cnt_3d,
    Grid3DMeta g, float slope, float ovfl_w, float unit_via_cost,
    float* cost_wire_3d, float* cost_via_3d, cudaStream_t stream);

void launchBuildPrefixes3dOnlyCuda(
    const float* cost_wire_3d, const float* cost_via_3d, Grid3DMeta g,
    float* pref_h, float* pref_v, float* pref_via, cudaStream_t stream);

void launchDgrSoftLStepCuda(
    const float* nx_f, const float* ny_f,
    const int32_t* flat_from, const int32_t* flat_to,
    const int32_t* vtx_tree_deg, int num_pins, int num_edges, Grid3DMeta g,
    const float* cost_wire_3d, const float* pref_h, const float* pref_v, const float* pref_via,
    float dgr_temp, bool scatter_demand, float alpha,
    const float* base_via_cnt_3d,
    float* diff_h, float* diff_v, float* next_via_cnt,
    float* raw_wire_dmd_3d, float* via_cnt_3d,
    float* soft_weights, int32_t* l_dirs, cudaStream_t stream);

void launchLzBatchStepCuda(
    const float* nx_f, const float* ny_f,
    const int32_t* flat_from, const int32_t* flat_to,
    const int32_t* vtx_tree_deg, int num_pins, int num_edges,
    int batch_id, int num_batches, bool enable_z, Grid3DMeta g,
    const float* pref_h, const float* pref_v, const float* pref_via,
    CompactRoute* routes, int32_t* out_l_dirs, float* diff_h, float* diff_v,
    float* raw_wire_dmd_3d, float* via_cnt_3d, cudaStream_t stream);

void launchScheduleNetsStratifiedSpatialCuda(
    const float* nx_f, const float* ny_f,
    const int32_t* net_flat_topo_idx, const int32_t* net_topo_start,
    int num_nets, int occ_tiles_x, int occ_tiles_y, Grid3DMeta g,
    int32_t* tile_occ, int32_t* net_batch_id, int32_t* batch_counts,
    cudaStream_t stream);

void launchScatterNetsToBatchesCuda(
    const int32_t* net_batch_id, int num_nets,
    int32_t* batch_cursors, int32_t* batch_net_ids,
    cudaStream_t stream);

void launchTreePatternBatchStepCuda(
    const int32_t* batch_net_ids, int batch_offset, int num_in_batch,
    const float* nx_f, const float* ny_f,
    const int32_t* vtx_fa, const int32_t* flat_to, const int32_t* flat_to_start,
    const int32_t* net_flat_topo_idx, const int32_t* net_topo_start,
    const int32_t* vtx_tree_deg, int num_pins, Grid3DMeta g,
    const float* pref_h, const float* pref_v, const float* pref_via,
    CompactRoute* routes, int32_t* out_l_dirs,
    float* diff_h, float* diff_v,
    float* raw_wire_dmd_3d, float* via_cnt_3d, cudaStream_t stream);

void launchClassifyOverflowEdgesCuda(
    const float* nx_f, const float* ny_f,
    const int32_t* flat_from, const int32_t* flat_to,
    const CompactRoute* routes, const MazeSeg* maze_segs,
    int num_edges, int margin, int tiles_y, Grid3DMeta g,
    const float* cap_3d, const float* fix_obs_3d,
    const float* mov_obs_3d, const float* raw_wire_dmd_3d,
    int32_t* tile_counters, int32_t* smem_color, int32_t* smem_sub,
    int32_t* large_queue, int32_t* large_cnt, cudaStream_t stream);

void launchSmemXzyzBspMazeCuda(
    const int32_t* active_edges, int num_active,
    const float* nx_f, const float* ny_f,
    const int32_t* flat_from, const int32_t* flat_to,
    const int32_t* vtx_tree_deg, int num_pins,
    int margin, int num_sweeps, float vio_penalty, float base_via_cost, Grid3DMeta g,
    const float* cap_3d, const float* fix_obs_3d, const float* mov_obs_3d,
    float* raw_wire_dmd_3d, float* via_cnt_3d,
    CompactRoute* routes, MazeSeg* maze_segs,
    int32_t* maze_slot_counter, int max_maze_slots, cudaStream_t stream);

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
    int32_t* maze_slot_counter, int max_maze_slots, cudaStream_t stream);

void launchFinalizeViaDemandCuda(
    const float* via_cnt_3d, size_t tot, float* via_dmd_3d, cudaStream_t stream);

void launchFinalizeViaDemandGridCuda(
    const float* via_cnt_3d, Grid3DMeta g, float* via_dmd_3d, cudaStream_t stream);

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
    cudaStream_t stream);

void launchComputeEdgeWlViasAndNetOvflCuda(
    const float* nx_f, const float* ny_f,
    const int32_t* flat_from, const int32_t* flat_to,
    const int32_t* edge_net_id, const CompactRoute* routes, const MazeSeg* maze_segs,
    int num_edges, int num_nets, bool use_edge_indexing, Grid3DMeta g,
    const float* cap_3d, const float* fix_obs_3d, const float* mov_obs_3d,
    const float* raw_wire_dmd_3d,
    int32_t* net_is_ovfl, double* out_wl_vias, cudaStream_t stream);

// ============================================================================
// Public C++17 ATen Entry Points (CUDA backend)
// ============================================================================

std::vector<at::Tensor> build_rsmt_cuda(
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
  TORCH_CHECK(pin_pos.is_cuda(), "build_rsmt_cuda: pin_pos must be a CUDA tensor");
  TORCH_CHECK(pin_pos.dim() == 1 && (pin_pos.numel() % 2) == 0,
              "build_rsmt_cuda: pin_pos must be 1D with even length");
  TORCH_CHECK(flat_netpin.is_cuda() && flat_netpin.dim() == 1,
              "build_rsmt_cuda: flat_netpin must be a 1D CUDA tensor");
  TORCH_CHECK(netpin_start.is_cuda() && netpin_start.dim() == 1,
              "build_rsmt_cuda: netpin_start must be a 1D CUDA tensor");

  const c10::cuda::CUDAGuard device_guard(pin_pos.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  auto dev = pin_pos.device();
  auto orig_dtype = pin_pos.scalar_type();
  auto opts_f32 = at::TensorOptions().dtype(at::kFloat).device(dev);
  auto opts_f64 = at::TensorOptions().dtype(at::kDouble).device(dev);
  auto opts_i32 = at::TensorOptions().dtype(at::kInt).device(dev);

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

  at::Tensor weight_map_h = weight_map_h_opt.has_value() ? weight_map_h_opt.value() : at::Tensor();
  at::Tensor weight_map_v = weight_map_v_opt.has_value() ? weight_map_v_opt.value() : at::Tensor();

  bool metric_enabled = false;
  int nx = 0, ny = 0;
  at::Tensor wh_f32, wv_f32, pref_h, pref_v;
  if (weight_map_h.defined() && weight_map_v.defined() &&
      weight_map_h.numel() > 0 && weight_map_h.dim() == 2 &&
      weight_map_v.dim() == 2 &&
      weight_map_h.size(0) == weight_map_v.size(0) &&
      weight_map_h.size(1) == weight_map_v.size(1) &&
      bin_size_x > 1.0e-12 && bin_size_y > 1.0e-12) {
    nx = static_cast<int>(weight_map_h.size(0));
    ny = static_cast<int>(weight_map_h.size(1));
    wh_f32 = weight_map_h.to(dev, at::kFloat).contiguous();
    wv_f32 = weight_map_v.to(dev, at::kFloat).contiguous();
    pref_h = at::empty({ny, nx + 1}, opts_f64);
    pref_v = at::empty({nx, ny + 1}, opts_f64);
    launchBuildMetricPrefCuda(
        wh_f32.data_ptr<float>(), wv_f32.data_ptr<float>(), nx, ny,
        pref_h.data_ptr<double>(), pref_v.data_ptr<double>(), stream);
    metric_enabled = true;
  }

  auto max_st_cap = at::zeros({std::max(num_nets, 1)}, opts_i32);
  if (num_nets > 0) {
    launchComputeMaxSteinerCapCuda(
        nps_i32.data_ptr<int32_t>(), num_nets, ignore_net_degree,
        max_st_cap.data_ptr<int32_t>(), stream);
  }
  auto tmp_st_offset = at::zeros({num_nets + 1}, opts_i32);
  if (num_nets > 0) {
    tmp_st_offset.slice(0, 1, num_nets + 1)
        .copy_(at::cumsum(max_st_cap.slice(0, 0, num_nets), 0, at::kInt));
  }
  const int max_tmp_st = std::max(static_cast<int>(tmp_st_offset[num_nets].item<int32_t>()), 1);

  auto actual_st_cnt = at::zeros({std::max(num_nets, 1)}, opts_i32);
  auto actual_vtx_cnt = at::zeros({std::max(num_nets, 1)}, opts_i32);
  auto pin_local_fa = at::full({std::max(num_netpins, 1)}, -1, opts_i32);
  auto pin_local_topo = at::zeros({std::max(num_netpins, 1)}, opts_i32);
  auto tmp_st_x = at::zeros({max_tmp_st}, opts_f32);
  auto tmp_st_y = at::zeros({max_tmp_st}, opts_f32);
  auto tmp_st_rx = at::zeros({max_tmp_st}, opts_i32);
  auto tmp_st_ry = at::zeros({max_tmp_st}, opts_i32);
  auto tmp_st_local_fa = at::full({max_tmp_st}, -1, opts_i32);
  auto tmp_st_topo = at::zeros({max_tmp_st}, opts_i32);

  if (num_nets > 0) {
    launchBuildRsmtPerNetCuda(
        pp_f32.data_ptr<float>(), pp_f32.data_ptr<float>() + num_pins,
        fnp_i32.data_ptr<int32_t>(), nps_i32.data_ptr<int32_t>(),
        tmp_st_offset.data_ptr<int32_t>(), num_nets, ignore_net_degree,
        metric_enabled,
        metric_enabled ? wh_f32.data_ptr<float>() : nullptr,
        metric_enabled ? wv_f32.data_ptr<float>() : nullptr,
        metric_enabled ? pref_h.data_ptr<double>() : nullptr,
        metric_enabled ? pref_v.data_ptr<double>() : nullptr,
        nx, ny, xl, yl, bin_size_x, bin_size_y,
        actual_st_cnt.data_ptr<int32_t>(), actual_vtx_cnt.data_ptr<int32_t>(),
        pin_local_fa.data_ptr<int32_t>(), pin_local_topo.data_ptr<int32_t>(),
        tmp_st_x.data_ptr<float>(), tmp_st_y.data_ptr<float>(),
        tmp_st_rx.data_ptr<int32_t>(), tmp_st_ry.data_ptr<int32_t>(),
        tmp_st_local_fa.data_ptr<int32_t>(), tmp_st_topo.data_ptr<int32_t>(),
        stream);

    auto deg_t = nps_i32.slice(0, 1, num_nets + 1) - nps_i32.slice(0, 0, num_nets);
    auto large_mask = deg_t > kMaxSmallDeg;
    if (ignore_net_degree > 0) {
      large_mask = large_mask & (deg_t < ignore_net_degree);
    }
    auto large_net_ids = at::nonzero(large_mask).flatten().to(at::kInt).contiguous();
    const int num_large_nets = static_cast<int>(large_net_ids.numel());
    if (num_large_nets > 0 && num_netpins > 0) {
      auto opts_u8 = at::TensorOptions().dtype(at::kByte).device(dev);
      auto g_min_dist = at::empty({num_netpins}, opts_f32);
      auto g_best_from = at::empty({num_netpins}, opts_i32);
      auto g_in_tree = at::empty({num_netpins}, opts_u8);
      launchBuildLargeNetPrimRmstCuda(
          large_net_ids.data_ptr<int32_t>(), num_large_nets,
          pp_f32.data_ptr<float>(), pp_f32.data_ptr<float>() + num_pins,
          fnp_i32.data_ptr<int32_t>(), nps_i32.data_ptr<int32_t>(),
          metric_enabled,
          metric_enabled ? wh_f32.data_ptr<float>() : nullptr,
          metric_enabled ? wv_f32.data_ptr<float>() : nullptr,
          metric_enabled ? pref_h.data_ptr<double>() : nullptr,
          metric_enabled ? pref_v.data_ptr<double>() : nullptr,
          nx, ny, xl, yl, bin_size_x, bin_size_y,
          g_min_dist.data_ptr<float>(), g_best_from.data_ptr<int32_t>(),
          g_in_tree.data_ptr<uint8_t>(),
          actual_st_cnt.data_ptr<int32_t>(), actual_vtx_cnt.data_ptr<int32_t>(),
          pin_local_fa.data_ptr<int32_t>(), pin_local_topo.data_ptr<int32_t>(),
          stream);
    }
  }

  auto net_steiner_start = at::full({num_nets + 1}, num_pins, opts_i32);
  auto net_topo_start = at::zeros({num_nets + 1}, opts_i32);
  if (num_nets > 0) {
    net_steiner_start.slice(0, 1, num_nets + 1)
        .copy_(at::cumsum(actual_st_cnt.slice(0, 0, num_nets), 0, at::kInt) + num_pins);
    net_topo_start.slice(0, 1, num_nets + 1)
        .copy_(at::cumsum(actual_vtx_cnt.slice(0, 0, num_nets), 0, at::kInt));
  }
  auto net_vertex_start = net_topo_start.clone();

  const int total_vtx = static_cast<int>(net_steiner_start[num_nets].item<int32_t>());
  const int total_topo = static_cast<int>(net_topo_start[num_nets].item<int32_t>());

  auto newx_f32 = at::zeros({total_vtx}, opts_f32);
  auto newy_f32 = at::zeros({total_vtx}, opts_f32);
  auto relate_x = at::zeros({total_vtx}, opts_i32);
  auto relate_y = at::zeros({total_vtx}, opts_i32);
  auto vtx_fa = at::full({total_vtx}, -1, opts_i32);
  auto vtx_net_id = at::full({total_vtx}, -1, opts_i32);
  auto net_flat_topo_idx = at::zeros({std::max(total_topo, 0)}, opts_i32);
  auto out_deg = at::zeros({total_vtx}, opts_i32);

  if (num_pins > 0 || num_nets > 0) {
    launchInitAndScatterSteinerCuda(
        pp_f32.data_ptr<float>(), pp_f32.data_ptr<float>() + num_pins, num_pins,
        fnp_i32.data_ptr<int32_t>(), nps_i32.data_ptr<int32_t>(),
        tmp_st_offset.data_ptr<int32_t>(), net_steiner_start.data_ptr<int32_t>(),
        net_topo_start.data_ptr<int32_t>(),
        pin_local_fa.data_ptr<int32_t>(), pin_local_topo.data_ptr<int32_t>(),
        tmp_st_x.data_ptr<float>(), tmp_st_y.data_ptr<float>(),
        tmp_st_rx.data_ptr<int32_t>(), tmp_st_ry.data_ptr<int32_t>(),
        tmp_st_local_fa.data_ptr<int32_t>(), tmp_st_topo.data_ptr<int32_t>(),
        num_nets,
        newx_f32.data_ptr<float>(), newy_f32.data_ptr<float>(),
        relate_x.data_ptr<int32_t>(), relate_y.data_ptr<int32_t>(),
        vtx_fa.data_ptr<int32_t>(), vtx_net_id.data_ptr<int32_t>(),
        net_flat_topo_idx.data_ptr<int32_t>(), out_deg.data_ptr<int32_t>(),
        stream);
  }

  auto flat_vtx_to_start = at::zeros({total_vtx + 1}, opts_i32);
  if (total_vtx > 0) {
    flat_vtx_to_start.slice(0, 1, total_vtx + 1)
        .copy_(at::cumsum(out_deg, 0, at::kInt));
  }
  const int num_edges = static_cast<int>(flat_vtx_to_start[total_vtx].item<int32_t>());
  auto write_cursor = flat_vtx_to_start.slice(0, 0, total_vtx).clone();
  auto flat_vtx_from = at::empty({num_edges}, opts_i32);
  auto flat_vtx_to = at::empty({num_edges}, opts_i32);
  auto edge_net_id = at::empty({num_edges}, opts_i32);
  auto vtx_tree_deg = at::zeros({total_vtx}, opts_i32);

  if (total_vtx > 0 && num_edges > 0) {
    launchEmitAndSortCsrEdgesCuda(
        vtx_fa.data_ptr<int32_t>(), vtx_net_id.data_ptr<int32_t>(),
        flat_vtx_to_start.data_ptr<int32_t>(), total_vtx,
        write_cursor.data_ptr<int32_t>(),
        flat_vtx_from.data_ptr<int32_t>(), flat_vtx_to.data_ptr<int32_t>(),
        edge_net_id.data_ptr<int32_t>(), vtx_tree_deg.data_ptr<int32_t>(),
        stream);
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

at::Tensor compute_mov_obs_3d_exact_cuda(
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
  TORCH_CHECK(node_pos.is_cuda(), "compute_mov_obs_3d_exact_cuda: node_pos must be a CUDA tensor");
  const c10::cuda::CUDAGuard device_guard(node_pos.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  auto dev = node_pos.device();
  auto opts_f32 = at::TensorOptions().dtype(at::kFloat).device(dev);
  auto opts_i32 = at::TensorOptions().dtype(at::kInt).device(dev);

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
  at::Tensor np = node_pos.to(dev, at::kFloat).contiguous();
  at::Tensor nids = mov_obs_node_ids.to(dev, at::kInt).contiguous();
  at::Tensor lyrs = mov_obs_layer.to(dev, at::kInt).contiguous();
  at::Tensor rbox = mov_obs_rel_box_dbu.to(dev, at::kInt).contiguous();
  at::Tensor tflat = tracks_flat.to(dev, at::kInt).contiguous();
  at::Tensor toff = track_layer_offsets.to(dev, at::kInt).contiguous();
  at::Tensor gts = grid_track_starts.to(dev, at::kInt).contiguous();
  at::Tensor gte = grid_track_ends.to(dev, at::kInt).contiguous();
  at::Tensor cx = centers_x.to(dev, at::kInt).contiguous();
  at::Tensor cy = centers_y.to(dev, at::kInt).contiguous();

  const int max_grid = static_cast<int>(gts.size(1));
  const int words_per_track = (std::max(X, Y) + 31) / 32;
  auto track_bits = at::zeros({static_cast<int64_t>(total_tracks) * words_per_track}, opts_i32);

  const double inv_scale = 1.0 / std::max(scale_factor, 1.0e-12);
  launchStampMovableCellObsExactCuda(
      np.data_ptr<float>(), np.data_ptr<float>() + num_nodes, num_nodes,
      inv_scale, shift_x, shift_y,
      nids.data_ptr<int32_t>(), lyrs.data_ptr<int32_t>(), rbox.data_ptr<int32_t>(), num_mov_rects,
      tflat.data_ptr<int32_t>(), toff.data_ptr<int32_t>(),
      gts.data_ptr<int32_t>(), gte.data_ptr<int32_t>(),
      cx.data_ptr<int32_t>(), cy.data_ptr<int32_t>(),
      die_xl, die_yl, die_xh, die_yh,
      max_grid, words_per_track, g,
      reinterpret_cast<uint32_t*>(track_bits.data_ptr<int32_t>()),
      mov_obs_3d.data_ptr<float>(), stream);

  return mov_obs_3d;
}

std::vector<at::Tensor> run_gear1_dgr_cuda(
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
  TORCH_CHECK(cap_3d.is_cuda() && cap_3d.dim() == 3,
              "run_gear1_dgr_cuda: cap_3d must be a 3D CUDA tensor");
  const c10::cuda::CUDAGuard device_guard(cap_3d.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  auto dev = cap_3d.device();
  auto opts_f32 = at::TensorOptions().dtype(at::kFloat).device(dev);
  auto opts_i32 = at::TensorOptions().dtype(at::kInt).device(dev);

  const int L = static_cast<int>(cap_3d.size(0));
  const int X = static_cast<int>(cap_3d.size(1));
  const int Y = static_cast<int>(cap_3d.size(2));
  const size_t tot = static_cast<size_t>(L) * X * Y;

  auto h_cpu = layer_is_h.to(at::kCPU, at::kByte).contiguous();
  std::vector<uint8_t> h_vec(h_cpu.data_ptr<uint8_t>(),
                             h_cpu.data_ptr<uint8_t>() + h_cpu.numel());
  Grid3DMeta g = makeGrid3DMetaHost(L, X, Y, xl, yl, gcell_w, gcell_h, skip_m1_route, h_vec);

  at::Tensor cap_f = cap_3d.to(dev, at::kFloat).contiguous();
  at::Tensor fix_f = fix_obs_3d.to(dev, at::kFloat).contiguous();

  const bool has_pre_mov =
      precomputed_mov_obs_opt.has_value() && precomputed_mov_obs_opt.value().defined() &&
      precomputed_mov_obs_opt.value().numel() == static_cast<int64_t>(tot);
  auto mov_obs_3d = has_pre_mov
                        ? precomputed_mov_obs_opt.value().to(dev, at::kFloat).contiguous()
                        : at::zeros({L, X, Y}, opts_f32);
  auto base_via_cnt_3d = at::zeros({L, X, Y}, opts_f32);
  auto via_cnt_3d = at::zeros({L, X, Y}, opts_f32);
  auto raw_wire_dmd_3d = at::zeros({L, X, Y}, opts_f32);

  const int num_pins = pin_pos.defined() ? static_cast<int>(pin_pos.numel() / 2) : 0;
  at::Tensor np, nsx, nsy, mm;
  int num_mov = 0;
  const float* nx_node = nullptr;
  const float* ny_node = nullptr;
  const float* sx_ptr = nullptr;
  const float* sy_ptr = nullptr;
  const uint8_t* mm_ptr = nullptr;
  if (!has_pre_mov && node_pos.defined() && mov_macro_mask.defined() &&
      mov_macro_mask.numel() > 0 && node_pos.numel() > 0) {
    const int num_nodes = static_cast<int>(node_pos.numel() / 2);
    num_mov = static_cast<int>(mov_macro_mask.numel());
    np = node_pos.to(dev, at::kFloat).contiguous();
    nsx = node_size_x.to(dev, at::kFloat).contiguous();
    nsy = node_size_y.to(dev, at::kFloat).contiguous();
    mm = mov_macro_mask.to(dev, at::kByte).contiguous();
    nx_node = np.data_ptr<float>();
    ny_node = np.data_ptr<float>() + num_nodes;
    sx_ptr = nsx.data_ptr<float>();
    sy_ptr = nsy.data_ptr<float>();
    mm_ptr = mm.data_ptr<uint8_t>();
  }

  if (!has_pre_mov && num_mov > 0) {
    launchStampPinAndMacrosCuda(
        nullptr, nullptr, 0,
        nx_node, ny_node, sx_ptr, sy_ptr, mm_ptr, num_mov,
        g, 0.0f, cap_f.data_ptr<float>(),
        mov_obs_3d.data_ptr<float>(), base_via_cnt_3d.data_ptr<float>(), stream);
  }
  via_cnt_3d.copy_(base_via_cnt_3d);

  const int num_edges = static_cast<int>(flat_from.numel());
  auto soft_weights = at::zeros({num_edges, 2}, opts_f32);
  auto l_dirs = at::zeros({num_edges}, opts_i32);
  if (num_edges == 0) {
    auto via_dmd_3d = at::zeros({L, X, Y}, opts_f32);
    launchFinalizeViaDemandCuda(
        via_cnt_3d.data_ptr<float>(), tot, via_dmd_3d.data_ptr<float>(), stream);
    return {soft_weights, l_dirs, raw_wire_dmd_3d, via_dmd_3d, mov_obs_3d};
  }

  at::Tensor nx_f = newx.to(dev, at::kFloat).contiguous();
  at::Tensor ny_f = newy.to(dev, at::kFloat).contiguous();
  at::Tensor ff_i = flat_from.to(dev, at::kInt).contiguous();
  at::Tensor ft_i = flat_to.to(dev, at::kInt).contiguous();
  at::Tensor vd_i = vtx_tree_deg.to(dev, at::kInt).contiguous();

  auto cost_wire_3d = at::empty({L, X, Y}, opts_f32);
  auto cost_via_3d = at::empty({L, X, Y}, opts_f32);
  auto pref_h = at::empty({L, Y, X + 1}, opts_f32);
  auto pref_v = at::empty({L, X, Y + 1}, opts_f32);
  auto pref_via = at::empty({L + 1, X, Y}, opts_f32);
  auto diff_h = at::empty({L, Y, X + 1}, opts_f32);
  auto diff_v = at::empty({L, X, Y + 1}, opts_f32);
  auto next_via_cnt = at::empty({L, X, Y}, opts_f32);

  const int n_iters = std::max(dgr_iters, 1);
  for (int it = 0; it < n_iters; ++it) {
    const float slope = 0.8f * static_cast<float>(1 << std::min(it, 3));
    const float ovfl_w = 4.0f + 4.0f * static_cast<float>(it);
    launchUpdate3dCostsOnlyCuda(
        cap_f.data_ptr<float>(), fix_f.data_ptr<float>(), mov_obs_3d.data_ptr<float>(),
        raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(),
        g, slope, ovfl_w, static_cast<float>(unit_via_cost),
        cost_wire_3d.data_ptr<float>(), cost_via_3d.data_ptr<float>(), stream);
    launchBuildPrefixes3dOnlyCuda(
        cost_wire_3d.data_ptr<float>(), cost_via_3d.data_ptr<float>(), g,
        pref_h.data_ptr<float>(), pref_v.data_ptr<float>(), pref_via.data_ptr<float>(), stream);

    diff_h.zero_();
    diff_v.zero_();
    next_via_cnt.zero_();

    const float alpha = (it == 0) ? 1.0f : 0.5f;
    launchDgrSoftLStepCuda(
        nx_f.data_ptr<float>(), ny_f.data_ptr<float>(),
        ff_i.data_ptr<int32_t>(), ft_i.data_ptr<int32_t>(),
        vd_i.data_ptr<int32_t>(), num_pins, num_edges, g,
        cost_wire_3d.data_ptr<float>(),
        pref_h.data_ptr<float>(), pref_v.data_ptr<float>(), pref_via.data_ptr<float>(),
        static_cast<float>(dgr_temp), true, alpha,
        base_via_cnt_3d.data_ptr<float>(),
        diff_h.data_ptr<float>(), diff_v.data_ptr<float>(), next_via_cnt.data_ptr<float>(),
        raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(),
        soft_weights.data_ptr<float>(), l_dirs.data_ptr<int32_t>(), stream);
  }

  auto via_dmd_3d = at::empty({L, X, Y}, opts_f32);
  launchFinalizeViaDemandCuda(
      via_cnt_3d.data_ptr<float>(), tot, via_dmd_3d.data_ptr<float>(), stream);

  return {soft_weights, l_dirs, raw_wire_dmd_3d, via_dmd_3d, mov_obs_3d};
}

std::vector<at::Tensor> run_discrete_l_pattern_3d_cuda(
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
  TORCH_CHECK(cap_3d.is_cuda() && cap_3d.dim() == 3,
              "run_discrete_l_pattern_3d_cuda: cap_3d must be a 3D CUDA tensor");
  const c10::cuda::CUDAGuard device_guard(cap_3d.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  auto dev = cap_3d.device();
  auto opts_f32 = at::TensorOptions().dtype(at::kFloat).device(dev);
  auto opts_f64 = at::TensorOptions().dtype(at::kDouble).device(dev);
  auto opts_i32 = at::TensorOptions().dtype(at::kInt).device(dev);
  auto opts_u8 = at::TensorOptions().dtype(at::kByte).device(dev);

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

  at::Tensor cap_f = cap_3d.to(dev, at::kFloat).contiguous();
  at::Tensor fix_f = fix_obs_3d.to(dev, at::kFloat).contiguous();

  const bool has_pre_mov =
      precomputed_mov_obs_opt.has_value() && precomputed_mov_obs_opt.value().defined() &&
      precomputed_mov_obs_opt.value().numel() == static_cast<int64_t>(tot);
  auto mov_obs_3d = has_pre_mov
                        ? precomputed_mov_obs_opt.value().to(dev, at::kFloat).contiguous()
                        : at::zeros({L, X, Y}, opts_f32);
  auto base_via_cnt_3d = at::zeros({L, X, Y}, opts_f32);
  auto via_cnt_3d = at::zeros({L, X, Y}, opts_f32);
  auto raw_wire_dmd_3d = at::zeros({L, X, Y}, opts_f32);

  const int num_pins = pin_pos.defined() ? static_cast<int>(pin_pos.numel() / 2) : 0;
  at::Tensor np, nsx, nsy, mm;
  int num_mov = 0;
  const float* nx_node = nullptr;
  const float* ny_node = nullptr;
  const float* sx_ptr = nullptr;
  const float* sy_ptr = nullptr;
  const uint8_t* mm_ptr = nullptr;
  if (!has_pre_mov && node_pos.defined() && mov_macro_mask.defined() &&
      mov_macro_mask.numel() > 0 && node_pos.numel() > 0) {
    const int num_nodes = static_cast<int>(node_pos.numel() / 2);
    num_mov = static_cast<int>(mov_macro_mask.numel());
    np = node_pos.to(dev, at::kFloat).contiguous();
    nsx = node_size_x.to(dev, at::kFloat).contiguous();
    nsy = node_size_y.to(dev, at::kFloat).contiguous();
    mm = mov_macro_mask.to(dev, at::kByte).contiguous();
    nx_node = np.data_ptr<float>();
    ny_node = np.data_ptr<float>() + num_nodes;
    sx_ptr = nsx.data_ptr<float>();
    sy_ptr = nsy.data_ptr<float>();
    mm_ptr = mm.data_ptr<uint8_t>();
  }

  if (!has_pre_mov && num_mov > 0) {
    launchStampPinAndMacrosCuda(
        nullptr, nullptr, 0,
        nx_node, ny_node, sx_ptr, sy_ptr, mm_ptr, num_mov,
        g, 0.0f, cap_f.data_ptr<float>(),
        mov_obs_3d.data_ptr<float>(), base_via_cnt_3d.data_ptr<float>(), stream);
  }

  const int num_edges = static_cast<int>(flat_from.numel());
  auto l_dirs = at::full({num_edges}, kDirStraight, opts_i32);
  if (num_edges == 0) {
    auto via_dmd_3d = at::zeros({L, X, Y}, opts_f32);
    launchFinalizeViaDemandGridCuda(
        base_via_cnt_3d.data_ptr<float>(), g, via_dmd_3d.data_ptr<float>(), stream);
    auto stats = at::zeros({3}, opts_f64);
    return {l_dirs, raw_wire_dmd_3d, via_dmd_3d, mov_obs_3d, stats};
  }

  at::Tensor nx_f = newx.to(dev, at::kFloat).contiguous();
  at::Tensor ny_f = newy.to(dev, at::kFloat).contiguous();
  at::Tensor ff_i = flat_from.to(dev, at::kInt).contiguous();
  at::Tensor ft_i = flat_to.to(dev, at::kInt).contiguous();
  at::Tensor en_i = edge_net_id.to(dev, at::kInt).contiguous();
  at::Tensor vd_i = vtx_tree_deg.to(dev, at::kInt).contiguous();

  auto cost_wire_3d = at::empty({L, X, Y}, opts_f32);
  auto cost_via_3d = at::empty({L, X, Y}, opts_f32);
  auto pref_h = at::empty({L, Y, X + 1}, opts_f32);
  auto pref_v = at::empty({L, X, Y + 1}, opts_f32);
  auto pref_via = at::empty({L + 1, X, Y}, opts_f32);
  auto diff_h = at::empty({L, Y, X + 1}, opts_f32);
  auto diff_v = at::empty({L, X, Y + 1}, opts_f32);

  via_cnt_3d.copy_(base_via_cnt_3d);

  auto routes_buf = at::zeros({static_cast<int64_t>(num_edges * sizeof(CompactRoute))}, opts_u8);
  CompactRoute* routes_ptr = reinterpret_cast<CompactRoute*>(routes_buf.data_ptr<uint8_t>());

  const bool use_tree_dp =
      vtx_fa_opt.has_value() && vtx_fa_opt.value().defined() &&
      flat_to_start_opt.has_value() && flat_to_start_opt.value().defined() &&
      net_flat_topo_idx_opt.has_value() && net_flat_topo_idx_opt.value().defined() &&
      net_topo_start_opt.has_value() && net_topo_start_opt.value().defined() &&
      num_nets > 0;

  if (use_tree_dp) {
    at::Tensor vfa_i = vtx_fa_opt.value().to(dev, at::kInt).contiguous();
    at::Tensor fts_i = flat_to_start_opt.value().to(dev, at::kInt).contiguous();
    at::Tensor nft_i = net_flat_topo_idx_opt.value().to(dev, at::kInt).contiguous();
    at::Tensor nts_i = net_topo_start_opt.value().to(dev, at::kInt).contiguous();

    constexpr int kMaxBatches = 144;
    const int occ_tx = std::max((X + 3) / 4, 1);
    const int occ_ty = std::max((Y + 3) / 4, 1);
    auto tile_occ = at::zeros({6 * occ_tx * occ_ty}, opts_i32);
    auto net_batch_id = at::full({num_nets}, -1, opts_i32);
    auto batch_counts = at::zeros({kMaxBatches}, opts_i32);

    launchScheduleNetsStratifiedSpatialCuda(
        nx_f.data_ptr<float>(), ny_f.data_ptr<float>(),
        nft_i.data_ptr<int32_t>(), nts_i.data_ptr<int32_t>(),
        num_nets, occ_tx, occ_ty, g,
        tile_occ.data_ptr<int32_t>(),
        net_batch_id.data_ptr<int32_t>(),
        batch_counts.data_ptr<int32_t>(), stream);

    auto batch_offsets = at::zeros({kMaxBatches + 1}, opts_i32);
    batch_offsets.slice(0, 1, kMaxBatches + 1)
        .copy_(at::cumsum(batch_counts, 0, at::kInt));
    auto offsets_cpu = batch_offsets.to(at::kCPU);
    const int32_t* off_ptr = offsets_cpu.data_ptr<int32_t>();
    const int total_scheduled = static_cast<int>(off_ptr[kMaxBatches]);

    if (total_scheduled > 0) {
      auto batch_cursors = batch_offsets.slice(0, 0, kMaxBatches).clone();
      auto batch_net_ids = at::empty({total_scheduled}, opts_i32);
      launchScatterNetsToBatchesCuda(
          net_batch_id.data_ptr<int32_t>(), num_nets,
          batch_cursors.data_ptr<int32_t>(),
          batch_net_ids.data_ptr<int32_t>(), stream);

      for (int b = 0; b < kMaxBatches; ++b) {
        const int b_off = static_cast<int>(off_ptr[b]);
        const int b_cnt = static_cast<int>(off_ptr[b + 1]) - b_off;
        if (b_cnt <= 0) continue;
        launchUpdate3dCostsOnlyCuda(
            cap_f.data_ptr<float>(), fix_f.data_ptr<float>(), mov_obs_3d.data_ptr<float>(),
            raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(),
            g, 1.0f, 40.0f, static_cast<float>(unit_via_cost),
            cost_wire_3d.data_ptr<float>(), cost_via_3d.data_ptr<float>(), stream);
        launchBuildPrefixes3dOnlyCuda(
            cost_wire_3d.data_ptr<float>(), cost_via_3d.data_ptr<float>(), g,
            pref_h.data_ptr<float>(), pref_v.data_ptr<float>(), pref_via.data_ptr<float>(), stream);
        diff_h.zero_();
        diff_v.zero_();
        launchTreePatternBatchStepCuda(
            batch_net_ids.data_ptr<int32_t>(), b_off, b_cnt,
            nx_f.data_ptr<float>(), ny_f.data_ptr<float>(),
            vfa_i.data_ptr<int32_t>(), ft_i.data_ptr<int32_t>(), fts_i.data_ptr<int32_t>(),
            nft_i.data_ptr<int32_t>(), nts_i.data_ptr<int32_t>(),
            vd_i.data_ptr<int32_t>(), num_pins, g,
            pref_h.data_ptr<float>(), pref_v.data_ptr<float>(), pref_via.data_ptr<float>(),
            routes_ptr, l_dirs.data_ptr<int32_t>(),
            diff_h.data_ptr<float>(), diff_v.data_ptr<float>(),
            raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(), stream);
      }
    }
  } else {
    const int n_batches = std::max(num_batches, 1);
    for (int b = 0; b < n_batches; ++b) {
      launchUpdate3dCostsOnlyCuda(
          cap_f.data_ptr<float>(), fix_f.data_ptr<float>(), mov_obs_3d.data_ptr<float>(),
          raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(),
          g, 1.0f, 40.0f, static_cast<float>(unit_via_cost),
          cost_wire_3d.data_ptr<float>(), cost_via_3d.data_ptr<float>(), stream);
      launchBuildPrefixes3dOnlyCuda(
          cost_wire_3d.data_ptr<float>(), cost_via_3d.data_ptr<float>(), g,
          pref_h.data_ptr<float>(), pref_v.data_ptr<float>(), pref_via.data_ptr<float>(), stream);
      diff_h.zero_();
      diff_v.zero_();
      launchLzBatchStepCuda(
          nx_f.data_ptr<float>(), ny_f.data_ptr<float>(),
          ff_i.data_ptr<int32_t>(), ft_i.data_ptr<int32_t>(),
          vd_i.data_ptr<int32_t>(), num_pins, num_edges,
          b, n_batches, false, g,
          pref_h.data_ptr<float>(), pref_v.data_ptr<float>(), pref_via.data_ptr<float>(),
          routes_ptr, l_dirs.data_ptr<int32_t>(), diff_h.data_ptr<float>(), diff_v.data_ptr<float>(),
          raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(), stream);
    }
  }

  auto via_dmd_3d = at::empty({L, X, Y}, opts_f32);
  launchFinalizeViaDemandGridCuda(
      via_cnt_3d.data_ptr<float>(), g, via_dmd_3d.data_ptr<float>(), stream);

  auto net_is_ovfl = at::zeros({std::max(num_nets, 1)}, opts_i32);
  auto wl_vias = at::zeros({2}, opts_f64);
  launchComputeEdgeWlViasAndNetOvflCuda(
      nx_f.data_ptr<float>(), ny_f.data_ptr<float>(),
      ff_i.data_ptr<int32_t>(), ft_i.data_ptr<int32_t>(),
      en_i.data_ptr<int32_t>(), routes_ptr, nullptr,
      num_edges, std::max(num_nets, 1), true, g,
      cap_f.data_ptr<float>(), fix_f.data_ptr<float>(), mov_obs_3d.data_ptr<float>(),
      raw_wire_dmd_3d.data_ptr<float>(),
      net_is_ovfl.data_ptr<int32_t>(), wl_vias.data_ptr<double>(), stream);

  auto out_stats = at::zeros({3}, opts_f64);
  out_stats[0] = net_is_ovfl.sum(at::kDouble);
  out_stats[1] = wl_vias[0];
  out_stats[2] = wl_vias[1];

  return {l_dirs, raw_wire_dmd_3d, via_dmd_3d, mov_obs_3d, out_stats};
}

std::vector<at::Tensor> run_gear2_lz_maze_cuda(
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
  TORCH_CHECK(cap_3d.is_cuda() && cap_3d.dim() == 3,
              "run_gear2_lz_maze_cuda: cap_3d must be a 3D CUDA tensor");
  const c10::cuda::CUDAGuard device_guard(cap_3d.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  auto dev = cap_3d.device();
  auto opts_f32 = at::TensorOptions().dtype(at::kFloat).device(dev);
  auto opts_f64 = at::TensorOptions().dtype(at::kDouble).device(dev);
  auto opts_i32 = at::TensorOptions().dtype(at::kInt).device(dev);
  auto opts_u8 = at::TensorOptions().dtype(at::kByte).device(dev);

  const int L = static_cast<int>(cap_3d.size(0));
  const int X = static_cast<int>(cap_3d.size(1));
  const int Y = static_cast<int>(cap_3d.size(2));
  const size_t tot = static_cast<size_t>(L) * X * Y;

  auto h_cpu = layer_is_h.to(at::kCPU, at::kByte).contiguous();
  std::vector<uint8_t> h_vec(h_cpu.data_ptr<uint8_t>(),
                             h_cpu.data_ptr<uint8_t>() + h_cpu.numel());
  Grid3DMeta g = makeGrid3DMetaHost(L, X, Y, xl, yl, gcell_w, gcell_h, skip_m1_route, h_vec);

  at::Tensor cap_f = cap_3d.to(dev, at::kFloat).contiguous();
  at::Tensor fix_f = fix_obs_3d.to(dev, at::kFloat).contiguous();

  const bool has_pre_mov =
      precomputed_mov_obs_opt.has_value() && precomputed_mov_obs_opt.value().defined() &&
      precomputed_mov_obs_opt.value().numel() == static_cast<int64_t>(tot);
  auto mov_obs_3d = has_pre_mov
                        ? precomputed_mov_obs_opt.value().to(dev, at::kFloat).contiguous()
                        : at::zeros({L, X, Y}, opts_f32);
  auto base_via_cnt_3d = at::zeros({L, X, Y}, opts_f32);
  auto via_cnt_3d = at::zeros({L, X, Y}, opts_f32);
  auto raw_wire_dmd_3d = at::zeros({L, X, Y}, opts_f32);

  const int num_pins = pin_pos.defined() ? static_cast<int>(pin_pos.numel() / 2) : 0;
  at::Tensor np, nsx, nsy, mm;
  int num_mov = 0;
  const float* nx_node = nullptr;
  const float* ny_node = nullptr;
  const float* sx_ptr = nullptr;
  const float* sy_ptr = nullptr;
  const uint8_t* mm_ptr = nullptr;
  if (!has_pre_mov && node_pos.defined() && mov_macro_mask.defined() &&
      mov_macro_mask.numel() > 0 && node_pos.numel() > 0) {
    const int num_nodes = static_cast<int>(node_pos.numel() / 2);
    num_mov = static_cast<int>(mov_macro_mask.numel());
    np = node_pos.to(dev, at::kFloat).contiguous();
    nsx = node_size_x.to(dev, at::kFloat).contiguous();
    nsy = node_size_y.to(dev, at::kFloat).contiguous();
    mm = mov_macro_mask.to(dev, at::kByte).contiguous();
    nx_node = np.data_ptr<float>();
    ny_node = np.data_ptr<float>() + num_nodes;
    sx_ptr = nsx.data_ptr<float>();
    sy_ptr = nsy.data_ptr<float>();
    mm_ptr = mm.data_ptr<uint8_t>();
  }

  if (!has_pre_mov && num_mov > 0) {
    launchStampPinAndMacrosCuda(
        nullptr, nullptr, 0,
        nx_node, ny_node, sx_ptr, sy_ptr, mm_ptr, num_mov,
        g, 0.0f, cap_f.data_ptr<float>(),
        mov_obs_3d.data_ptr<float>(), base_via_cnt_3d.data_ptr<float>(), stream);
  }

  const int num_edges = static_cast<int>(flat_from.numel());
  if (num_edges == 0) {
    auto via_dmd_3d = at::zeros({L, X, Y}, opts_f32);
    launchFinalizeViaDemandCuda(
        base_via_cnt_3d.data_ptr<float>(), tot, via_dmd_3d.data_ptr<float>(), stream);
    auto stats = at::zeros({3}, opts_f64);
    return {raw_wire_dmd_3d, via_dmd_3d, mov_obs_3d, stats};
  }

  at::Tensor nx_f = newx.to(dev, at::kFloat).contiguous();
  at::Tensor ny_f = newy.to(dev, at::kFloat).contiguous();
  at::Tensor ff_i = flat_from.to(dev, at::kInt).contiguous();
  at::Tensor ft_i = flat_to.to(dev, at::kInt).contiguous();
  at::Tensor en_i = edge_net_id.to(dev, at::kInt).contiguous();
  at::Tensor vd_i = vtx_tree_deg.to(dev, at::kInt).contiguous();

  auto cost_wire_3d = at::empty({L, X, Y}, opts_f32);
  auto cost_via_3d = at::empty({L, X, Y}, opts_f32);
  auto pref_h = at::empty({L, Y, X + 1}, opts_f32);
  auto pref_v = at::empty({L, X, Y + 1}, opts_f32);
  auto pref_via = at::empty({L + 1, X, Y}, opts_f32);
  auto diff_h = at::empty({L, Y, X + 1}, opts_f32);
  auto diff_v = at::empty({L, X, Y + 1}, opts_f32);

  via_cnt_3d.copy_(base_via_cnt_3d);

  // Step 1: Fast DGR Warm-Start
  if (dgr_warm_iters > 0) {
    auto warm_w = at::empty({num_edges, 2}, opts_f32);
    auto warm_d = at::empty({num_edges}, opts_i32);
    auto next_via = at::empty({L, X, Y}, opts_f32);
    for (int it = 0; it < dgr_warm_iters; ++it) {
      launchUpdate3dCostsOnlyCuda(
          cap_f.data_ptr<float>(), fix_f.data_ptr<float>(), mov_obs_3d.data_ptr<float>(),
          raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(),
          g, 1.0f * static_cast<float>(1 << std::min(it, 2)), 6.0f,
          static_cast<float>(unit_via_cost),
          cost_wire_3d.data_ptr<float>(), cost_via_3d.data_ptr<float>(), stream);
      launchBuildPrefixes3dOnlyCuda(
          cost_wire_3d.data_ptr<float>(), cost_via_3d.data_ptr<float>(), g,
          pref_h.data_ptr<float>(), pref_v.data_ptr<float>(), pref_via.data_ptr<float>(), stream);
      diff_h.zero_();
      diff_v.zero_();
      next_via.zero_();
      const float alpha = (it == 0) ? 1.0f : 0.5f;
      launchDgrSoftLStepCuda(
          nx_f.data_ptr<float>(), ny_f.data_ptr<float>(),
          ff_i.data_ptr<int32_t>(), ft_i.data_ptr<int32_t>(),
          vd_i.data_ptr<int32_t>(), num_pins, num_edges, g,
          cost_wire_3d.data_ptr<float>(),
          pref_h.data_ptr<float>(), pref_v.data_ptr<float>(), pref_via.data_ptr<float>(),
          0.25f, true, alpha, base_via_cnt_3d.data_ptr<float>(),
          diff_h.data_ptr<float>(), diff_v.data_ptr<float>(), next_via.data_ptr<float>(),
          raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(),
          warm_w.data_ptr<float>(), warm_d.data_ptr<int32_t>(), stream);
    }
  }

  // Step 2: 16-Batch Discrete 3D L/Z Pattern Routing
  launchUpdate3dCostsOnlyCuda(
      cap_f.data_ptr<float>(), fix_f.data_ptr<float>(), mov_obs_3d.data_ptr<float>(),
      raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(),
      g, 2.0f, 12.0f, static_cast<float>(unit_via_cost),
      cost_wire_3d.data_ptr<float>(), cost_via_3d.data_ptr<float>(), stream);

  raw_wire_dmd_3d.zero_();
  via_cnt_3d.copy_(base_via_cnt_3d);

  auto routes_buf = at::zeros({static_cast<int64_t>(num_edges * sizeof(CompactRoute))}, opts_u8);
  CompactRoute* routes_ptr = reinterpret_cast<CompactRoute*>(routes_buf.data_ptr<uint8_t>());

  const int num_lz_batches = 16;
  for (int b = 0; b < num_lz_batches; ++b) {
    if (b > 0) {
      launchUpdate3dCostsOnlyCuda(
          cap_f.data_ptr<float>(), fix_f.data_ptr<float>(), mov_obs_3d.data_ptr<float>(),
          raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(),
          g, 2.5f, 16.0f, static_cast<float>(unit_via_cost),
          cost_wire_3d.data_ptr<float>(), cost_via_3d.data_ptr<float>(), stream);
    }
    launchBuildPrefixes3dOnlyCuda(
        cost_wire_3d.data_ptr<float>(), cost_via_3d.data_ptr<float>(), g,
        pref_h.data_ptr<float>(), pref_v.data_ptr<float>(), pref_via.data_ptr<float>(), stream);
    diff_h.zero_();
    diff_v.zero_();
    launchLzBatchStepCuda(
        nx_f.data_ptr<float>(), ny_f.data_ptr<float>(),
        ff_i.data_ptr<int32_t>(), ft_i.data_ptr<int32_t>(),
        vd_i.data_ptr<int32_t>(), num_pins, num_edges,
        b, num_lz_batches, true, g,
        pref_h.data_ptr<float>(), pref_v.data_ptr<float>(), pref_via.data_ptr<float>(),
        routes_ptr, nullptr, diff_h.data_ptr<float>(), diff_v.data_ptr<float>(),
        raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(), stream);
  }

  // Step 3: 9-Color Disjoint X-Z-Y-Z Alternating-Sweep BSP Maze RRR
  const int max_maze_slots = std::min(std::max(num_edges / 3, 4096), num_edges);
  auto maze_segs_buf = at::zeros(
      {static_cast<int64_t>(static_cast<size_t>(max_maze_slots) * kMaxMazeSegsPerEdge * sizeof(MazeSeg))},
      opts_u8);
  MazeSeg* maze_segs_ptr = reinterpret_cast<MazeSeg*>(maze_segs_buf.data_ptr<uint8_t>());
  auto maze_slot_counter = at::zeros({1}, opts_i32);

  if (maze_iters > 0) {
    const int margin = 6;
    const int tiles_x = (X + kSmemWinX - 1) / kSmemWinX;
    const int tiles_y = (Y + kSmemWinY - 1) / kSmemWinY;
    auto tile_counters = at::zeros({std::max(tiles_x * tiles_y, 1)}, opts_i32);
    auto smem_color = at::empty({num_edges}, opts_i32);
    auto smem_sub = at::empty({num_edges}, opts_i32);
    auto large_queue = at::empty({num_edges}, opts_i32);
    auto large_cnt = at::zeros({1}, opts_i32);

    at::Tensor g_dist_slots, g_par_slots;
    const int n_sweeps = std::max(maze_sweeps, 1);

    for (int rrr = 0; rrr < maze_iters; ++rrr) {
      tile_counters.zero_();
      large_cnt.zero_();
      launchClassifyOverflowEdgesCuda(
          nx_f.data_ptr<float>(), ny_f.data_ptr<float>(),
          ff_i.data_ptr<int32_t>(), ft_i.data_ptr<int32_t>(),
          routes_ptr, maze_segs_ptr, num_edges, margin, tiles_y, g,
          cap_f.data_ptr<float>(), fix_f.data_ptr<float>(),
          mov_obs_3d.data_ptr<float>(), raw_wire_dmd_3d.data_ptr<float>(),
          tile_counters.data_ptr<int32_t>(),
          smem_color.data_ptr<int32_t>(), smem_sub.data_ptr<int32_t>(),
          large_queue.data_ptr<int32_t>(), large_cnt.data_ptr<int32_t>(), stream);

      const int max_tile_depth = std::min(static_cast<int>(tile_counters.max().item<int32_t>()), 24);
      const float vio_pen = 40.0f * static_cast<float>(1 + rrr);

      for (int sub = 0; sub < max_tile_depth; ++sub) {
        for (int color = 0; color < 9; ++color) {
          auto mask = (smem_color == color) & (smem_sub == sub);
          auto active = at::nonzero(mask).flatten().to(at::kInt).contiguous();
          const int n_act_edges = static_cast<int>(active.numel());
          if (n_act_edges <= 0) continue;
          launchSmemXzyzBspMazeCuda(
              active.data_ptr<int32_t>(), n_act_edges,
              nx_f.data_ptr<float>(), ny_f.data_ptr<float>(),
              ff_i.data_ptr<int32_t>(), ft_i.data_ptr<int32_t>(),
              vd_i.data_ptr<int32_t>(), num_pins,
              margin, n_sweeps, vio_pen, static_cast<float>(unit_via_cost), g,
              cap_f.data_ptr<float>(), fix_f.data_ptr<float>(), mov_obs_3d.data_ptr<float>(),
              raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(),
              routes_ptr, maze_segs_ptr,
              maze_slot_counter.data_ptr<int32_t>(), max_maze_slots, stream);
        }
      }

      const int n_large = std::min(static_cast<int>(large_cnt.item<int32_t>()), 2048);
      if (n_large > 0) {
        if (!g_dist_slots.defined()) {
          g_dist_slots = at::empty({kLargeMazeSlots, L, X, Y}, opts_f32);
          g_par_slots = at::empty({kLargeMazeSlots, L, X, Y}, opts_u8);
        }
        const int large_margin = 8;
        for (int off = 0; off < n_large; off += kLargeMazeSlots) {
          const int cur_b = std::min(kLargeMazeSlots, n_large - off);
          launchGlobalSlotXzyzBspMazeCuda(
              large_queue.data_ptr<int32_t>() + off, cur_b,
              nx_f.data_ptr<float>(), ny_f.data_ptr<float>(),
              ff_i.data_ptr<int32_t>(), ft_i.data_ptr<int32_t>(),
              vd_i.data_ptr<int32_t>(), num_pins,
              large_margin, n_sweeps, vio_pen, static_cast<float>(unit_via_cost), g,
              cap_f.data_ptr<float>(), fix_f.data_ptr<float>(), mov_obs_3d.data_ptr<float>(),
              raw_wire_dmd_3d.data_ptr<float>(), via_cnt_3d.data_ptr<float>(),
              g_dist_slots.data_ptr<float>(), g_par_slots.data_ptr<uint8_t>(),
              routes_ptr, maze_segs_ptr,
              maze_slot_counter.data_ptr<int32_t>(), max_maze_slots, stream);
        }
      }
    }
  }

  auto via_dmd_3d = at::empty({L, X, Y}, opts_f32);
  launchFinalizeViaDemandCuda(
      via_cnt_3d.data_ptr<float>(), tot, via_dmd_3d.data_ptr<float>(), stream);

  auto net_is_ovfl = at::zeros({std::max(num_nets, 1)}, opts_i32);
  auto wl_vias = at::zeros({2}, opts_f64);
  launchComputeEdgeWlViasAndNetOvflCuda(
      nx_f.data_ptr<float>(), ny_f.data_ptr<float>(),
      ff_i.data_ptr<int32_t>(), ft_i.data_ptr<int32_t>(),
      en_i.data_ptr<int32_t>(), routes_ptr, maze_segs_ptr,
      num_edges, std::max(num_nets, 1), false, g,
      cap_f.data_ptr<float>(), fix_f.data_ptr<float>(), mov_obs_3d.data_ptr<float>(),
      raw_wire_dmd_3d.data_ptr<float>(),
      net_is_ovfl.data_ptr<int32_t>(), wl_vias.data_ptr<double>(), stream);

  auto out_stats = at::zeros({3}, opts_f64);
  out_stats[0] = net_is_ovfl.sum(at::kDouble);
  out_stats[1] = wl_vias[0];
  out_stats[2] = wl_vias[1];

  return {raw_wire_dmd_3d, via_dmd_3d, mov_obs_3d, out_stats};
}

}  // namespace ecc_placeopt::ops::native_gpugr
