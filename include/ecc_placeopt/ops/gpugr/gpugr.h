#pragma once

/// @file gpugr.h
/// @brief ops/gpugr/gpugr.py (GPUGR congestion map for inflation) with the
/// ops/routability/gpugr_context.py helpers it uses and the Python glue of
/// xplace_backend.XplaceGPUGR.run_gpugr around the native router
/// (run_xplace_gpugr): write the movable positions back to the ECC design,
/// export it as a temporary DEF, route, and summarize the maps.
///
/// Parser cache, profiling, artifacts, topology/route-entry packs and the
/// native log capture are not ported; they do not change the maps.

#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/gpugr/xplace_router.h>

#include <torch/torch.h>

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ecc_placeopt::ops {

class PinPos;

/// Collect deduplicated clock net names for GPUGR / L-shape routing requests,
/// safely skipping floating clock pins (pin2net_map[pin] < 0) and any
/// out-of-range pin or net indices.
std::vector<std::string> collect_gpugr_clock_net_names(const MacroPlaceDB& placedb);

/// gpugr_context.compute_route_grid_like_xplace
std::pair<int32_t, int32_t> compute_route_grid_like_xplace(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb);

/// gpugr_context.sync_route_grid_to_autodmp without the operator rebuild:
/// sets cfg.routability.route_num_bins_x/y and placedb.num_routing_grids_x/y and
/// returns whether the grid changed (the caller rebuilds the
/// routing-grid operators then).
bool sync_route_grid_to_autodmp(PlaceOptConfig& cfg, MacroPlaceDB& placedb);

/// gpugr_context.write_back_movable_lpos: the movable lower-left positions,
/// shifted by cell padding and unscaled, written to the ECC design.
void write_back_movable_lpos(const torch::Tensor& pos, const PlaceOptConfig& cfg, const MacroPlaceDB& placedb);

/// result_maps.summarize_congestion_tensor
std::map<std::string, double> summarize_congestion_tensor(const torch::Tensor& tensor, double overflow_threshold);

/// GPUGR: forward(pos) routes the current placement and returns
/// route_utilization_map = selected overflow + 1, route_num_bins_x by _y.
class GPUGR {
 public:
  GPUGR(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb, std::shared_ptr<PinPos> pin_pos_op = nullptr);

  torch::Tensor forward(const torch::Tensor& pos);
  torch::Tensor operator()(const torch::Tensor& pos) { return forward(pos); }

  /// run_gpugr's metrics dict: the core metrics and the congestion summaries.
  std::map<std::string, double> last_metrics;

 private:
  const PlaceOptConfig& cfg_;
  const MacroPlaceDB& placedb_;
  std::shared_ptr<PinPos> pin_pos_op_;
  ops::XplaceParserCache parser_cache_;
};

}  // namespace ecc_placeopt::ops
