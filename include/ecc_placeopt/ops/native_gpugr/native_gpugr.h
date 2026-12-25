#pragma once

/// @file native_gpugr.h
/// @brief High-level Dual-Backend (CUDA + OpenMP CPU) Native 3D Global Router
///        operator class for ecc-placeopt:
///        - Gear 1: RSMT + Matrix-Free 3D DGR L-Pattern or Stratified Discrete 3D L-Pattern
///        - Gear 2: RSMT + Stratified Discrete 3D L-Pattern or 3D L/Z + X-Z-Y-Z BSP Maze RRR

#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/gpugr/xplace_router.h>
#include <ecc_placeopt/ops/native_gpugr/routing_maps.h>
#include <ecc_placeopt/ops/pin_pos/pin_pos.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>

#include <torch/torch.h>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ecc_placeopt {
struct PlaceDataCollection;
}

namespace ecc_placeopt::ops::native_gpugr {

struct RsmtMetricMaps {
  torch::Tensor weight_map_h;  // [nx, ny] float32
  torch::Tensor weight_map_v;  // [nx, ny] float32
  double xl = 0.0;
  double yl = 0.0;
  double bin_size_x = 1.0;
  double bin_size_y = 1.0;
};

struct NativeRoutingMaps {
  // 2D congestion planes [X, Y]
  torch::Tensor cg_map_h_raw;
  torch::Tensor cg_map_v_raw;
  torch::Tensor cg_map_union_raw;
  torch::Tensor cg_map_h_overflow;
  torch::Tensor cg_map_v_overflow;
  torch::Tensor cg_map_union_overflow;
  torch::Tensor cg_map_layer_3d_shorts_overflow;
  torch::Tensor cg_map_layer_3d_max_overflow;
  torch::Tensor cg_map_active_dir_shorts_overflow;
  torch::Tensor cg_map_h_effective_raw;
  torch::Tensor cg_map_v_effective_raw;
  torch::Tensor cg_map_h_effective_overflow;
  torch::Tensor cg_map_v_effective_overflow;
  torch::Tensor cg_map_h_effective_valid;
  torch::Tensor cg_map_v_effective_valid;

  // 3D layer maps [L, X, Y]
  torch::Tensor dmd_map;
  torch::Tensor route_demand_map;
  torch::Tensor raw_wire_demand_map;
  torch::Tensor wire_demand_map;
  torch::Tensor via_demand_map;
  torch::Tensor fix_usage_map;
  torch::Tensor mov_usage_map;
  torch::Tensor capacity_map;
  torch::Tensor effective_capacity_map;
  int32_t m1direction = 0;

  /// Convert to ops::CongestionMaps for seamless compatibility with GPUGR / L-shape.
  ops::CongestionMaps to_congestion_maps() const;
};

struct Gear1Result {
  NativeRoutingMaps maps;
  std::map<std::string, double> metrics;
  torch::Tensor dgr_soft_l_weights;  // defined iff native_gpugr_use_dgr_soft_weights
  torch::Tensor edge_l_directions;   // [num_edges] int32
  std::vector<torch::Tensor> cache_tuple;  // 12 tensors matching SteinerTopo::update_cache
};

struct Gear2Result {
  NativeRoutingMaps maps;
  std::map<std::string, double> metrics;
  int64_t num_overflow_nets = 0;
  double gr_wirelength = 0.0;
  double gr_num_vias = 0.0;
  double gr_est_shorts = 0.0;
};

/// Persistent Dual-Backend (CUDA or OpenMP CPU) 3D Global Router & RSMT engine.
class NativeGPUGR {
 public:
  NativeGPUGR(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb, torch::Device device);

  void update_config(const PlaceOptConfig& cfg) { cfg_ = &cfg; }
  void release_cache();

  torch::Device device() const { return device_; }

  /// Compute clamped pin positions on device_.
  torch::Tensor compute_pin_pos(const torch::Tensor& pos);

  /// Build RSMT on device_. Returns {cache_tuple(12), edge_net_id, vtx_tree_deg}.
  struct RsmtOutput {
    std::vector<torch::Tensor> cache_tuple;
    torch::Tensor edge_net_id;
    torch::Tensor vtx_tree_deg;
  };
  RsmtOutput build_rsmt(const torch::Tensor& pin_pos,
                        int32_t ignore_net_degree = 0,
                        const std::optional<RsmtMetricMaps>& obstacle_cost_maps = std::nullopt);

  /// Gear 1 (for differentiable L-shape routability): RSMT + DGR or Stratified 3D Tree L-Pattern.
  /// Populates steiner_topo_op (and optional data_collections) directly on device_.
  Gear1Result run_gear1_dgr(const torch::Tensor& pos,
                            int32_t route_xsize,
                            int32_t route_ysize,
                            const torch::Tensor& pin_pos = torch::Tensor(),
                            SteinerTopo* steiner_topo_op = nullptr,
                            PlaceDataCollection* data_collections = nullptr,
                            const std::optional<RsmtMetricMaps>& obstacle_cost_maps = std::nullopt,
                            bool skip_m1_route = true);

  /// Gear 2 (for cell inflation): RSMT + Stratified 3D Tree L-Pattern or 3D L/Z + BSP Maze RRR.
  Gear2Result run_gear2_lz_maze(const torch::Tensor& pos,
                                int32_t route_xsize,
                                int32_t route_ysize,
                                const torch::Tensor& pin_pos = torch::Tensor(),
                                bool skip_m1_route = true);

  const std::optional<NativeRoutingMaps>& last_maps() const { return last_maps_; }
  const std::map<std::string, double>& last_metrics() const { return last_metrics_; }

 private:
  void ensure_netlist_on_device(torch::ScalarType dtype);
  void ensure_3d_grid_on_device(int32_t route_xsize, int32_t route_ysize, bool skip_m1_route);
  c10::optional<torch::Tensor> compute_mov_obs_3d(const torch::Tensor& pos_dev);
  std::optional<RsmtMetricMaps> build_rsmt_metric(double xl, double yl, double gcell_w, double gcell_h) const;
  std::pair<NativeRoutingMaps, std::map<std::string, double>> build_3d_maps_and_metrics(
      const torch::Tensor& raw_wire_dmd_3d,
      const torch::Tensor& via_dmd_3d,
      const torch::Tensor& mov_obs_3d,
      bool skip_m1_route,
      int64_t num_overflow_nets,
      double gr_wirelength,
      double gr_num_vias,
      double elapsed_sec) const;

  const PlaceOptConfig* cfg_ = nullptr;
  const MacroPlaceDB& placedb_;
  torch::Device device_;

  // Cached static 3D grid state
  bool grid_initialized_ = false;
  int32_t cached_route_x_ = 0;
  int32_t cached_route_y_ = 0;
  bool cached_skip_m1_ = true;
  int64_t cached_topo_gen_ = -1;

  torch::Tensor cap_3d_;
  torch::Tensor fix_obs_3d_;
  torch::Tensor layer_is_h_;
  int32_t m1direction_ = 0;
  std::vector<int32_t> active_layers_;
  std::vector<int32_t> active_h_layers_;
  std::vector<int32_t> active_v_layers_;

  torch::Tensor mov_obs_node_ids_;
  torch::Tensor mov_obs_layer_;
  torch::Tensor mov_obs_rel_box_dbu_;
  torch::Tensor tracks_flat_;
  torch::Tensor track_layer_offsets_;
  torch::Tensor grid_track_starts_;
  torch::Tensor grid_track_ends_;
  torch::Tensor centers_x_;
  torch::Tensor centers_y_;
  std::array<int32_t, 4> die_bounds_dbu_ = {0, 0, 1, 1};
  std::vector<float> est_shorts_layer_area_;
  torch::Tensor unit_short_cost_;
  double unit_via_cost_ = 1.5;

  // Cached static netlist/pin tensors on device_
  torch::Tensor flat_net2pin_;
  torch::Tensor net2pin_start_;
  torch::Tensor node_size_x_;
  torch::Tensor node_size_y_;
  torch::Tensor mov_macro_mask_;
  std::unique_ptr<PinPos> pin_pos_op_;
  int64_t cached_netlist_gen_ = -1;

  std::optional<NativeRoutingMaps> last_maps_;
  std::map<std::string, double> last_metrics_;
};

}  // namespace ecc_placeopt::ops::native_gpugr
