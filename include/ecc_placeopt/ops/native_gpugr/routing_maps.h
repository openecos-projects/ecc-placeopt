#pragma once

/// @file routing_maps.h
/// @brief Pure-C++ in-memory 3D static routing map & track-grid builder for
///        NativeGPUGR (reads live iDB layout/design in memory, with fallback
///        to MacroPlaceDB unit capacities for offline unit tests).

#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/macro_place_db.h>

#include <torch/torch.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace ecc_placeopt::ops::native_gpugr {

struct StaticRoutingMaps {
  torch::Tensor capacity_map;           // [L, X, Y] float32 (CPU)
  torch::Tensor fix_usage_map;          // [L, X, Y] float32 (CPU)
  std::vector<uint8_t> h_mask;          // [L] 1=horizontal, 0=vertical
  int32_t m1direction = 0;              // 0=M1 is H, 1=M1 is V
  std::string source;                   // "idb_in_memory" or "placedb_fallback"

  // Exact movable M2+ cell obstacle descriptors (empty when unavailable)
  torch::Tensor mov_obs_node_ids;       // [M] int32
  torch::Tensor mov_obs_layer;          // [M] int32
  torch::Tensor mov_obs_rel_box_dbu;    // [M, 4] int32
  torch::Tensor tracks_flat;            // [T] int32
  torch::Tensor track_layer_offsets;    // [L + 1] int32
  torch::Tensor grid_track_starts;      // [L, max(X,Y)] int32
  torch::Tensor grid_track_ends;        // [L, max(X,Y)] int32
  torch::Tensor centers_x;              // [X] int32
  torch::Tensor centers_y;              // [Y] int32
  std::array<int32_t, 4> die_bounds_dbu = {0, 0, 1, 1};  // xl, yl, xh, yh

  // RouteForce-calibrated per-layer area/short/via costs
  std::vector<float> est_shorts_layer_area;  // [L]
  torch::Tensor unit_short_cost;             // [L] float32 (CPU)
  double unit_via_cost = 1.5;
};

/// Build static 3D [L, route_xsize, route_ysize] routing maps directly from
/// live iDB (if active) or fallback to MacroPlaceDB capacities.
StaticRoutingMaps build_static_routing_maps(const PlaceOptConfig& cfg,
                                            const MacroPlaceDB& placedb,
                                            int32_t route_xsize,
                                            int32_t route_ysize);

}  // namespace ecc_placeopt::ops::native_gpugr
