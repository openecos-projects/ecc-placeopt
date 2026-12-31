#pragma once

/// @file fast_egr_adapter.h
/// @brief Pure-C++ adapter bridging ecc-placeopt GP L-shape routability
/// (Scenario 1) and cell inflation (Scenario 2) directly to ecc-tools
/// irt::FastEgrSession without Python or temporary DEF I/O.

#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/star_tdp/coalesced_steiner.h>
#include <ecc_placeopt/ops/rc_timing/rc_timing.h>
#include <ecc_placeopt/ops/routability/l_shape_routability.h>
#include <ecc_placeopt/ops/routability/exact_egr_rc.h>
#include <ecc_placeopt/ops/gr_parasitics/gr_parasitics.h>
#include <ecc_placeopt/parasitics/captbl_3d_model.hpp>

#include <torch/torch.h>

#include <array>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ecc_placeopt::ops {

class PinPos;
class SteinerTopo;
struct FastEgrAdapterState;

/// Cached 3D ExactEgr congestion summary + H/V overflow maps populated as a
/// zero-cost byproduct of StarTdp 3D ExactEgr calibration or 3D ExactEgr inflation.
struct ExactEgrCongestionSnapshot {
  bool valid = false;
  double overflow_tracks = 0.0;
  double overflow_threshold = 50.0;
  double max_util = 0.0;
  int64_t routed_nets = 0;
  int64_t overflow_edges = 0;
  int32_t nx = 0;
  int32_t ny = 0;
  std::array<double, 4> bounds_dbu{0.0, 0.0, 0.0, 0.0};
  std::vector<float> h_ovfl_xy;
  std::vector<float> v_ovfl_xy;
};

/// Return the latest cached 3D ExactEgr congestion snapshot for `placedb`, if available.
std::optional<ExactEgrCongestionSnapshot> query_cached_exact_egr_congestion(const MacroPlaceDB& placedb);

/// Slot-preserving `+ PLACED` IO pin assignment matching standard P&R conventions
/// `-place_global_place_io_pins true`: strictly permutes non-FIXED, non-clock,
/// non-PG boundary IO pins among their existing legal `post_fp`
/// `(x, y, layer, shape, orient)` slots to minimize weighted Manhattan distance
/// to connected movable cell centroids. Updates iDB, MacroPlaceDB, and live GP `pos`.
/// Returns true if pins were reassigned.
bool assign_placed_io_pins(const PlaceOptConfig& cfg, MacroPlaceDB& placedb,
                           torch::Tensor& pos, int pass_id,
                           const torch::Tensor& pin_slack = torch::Tensor());

struct FastEgrLShapeOutput {
  LShapeTargets targets;
  torch::Tensor hard_l_dir;  // int32 CPU tensor [num_edges]
  std::map<std::string, double> metrics;
};

/// Area-weighted spatial projection from uniform src_bounds onto uniform
/// dst_bounds (exact port of route_map_utils.project_xy_map).
torch::Tensor project_xy_map(const torch::Tensor& map_xy,
                             const std::array<double, 4>& src_bounds,
                             const std::array<double, 4>& dst_bounds,
                             int64_t target_x, int64_t target_y);

/// Sync route_num_bins_x/y for FastEGR area adjustment (returns true if changed).
bool sync_route_grid_for_fast_egr(PlaceOptConfig& cfg, MacroPlaceDB& placedb);

/// Collect sorted unique net IDs ignored by FastEGR (clock nets plus, when
/// `max_net_degree > 0`, any net whose pin degree strictly exceeds `max_net_degree`).
std::vector<int32_t> collect_fast_egr_ignored_net_ids(const MacroPlaceDB& placedb,
                                                      int32_t max_net_degree = 0);

/// Build per-pin mobility flags (1 for movable standard-cell pins, 0 for fixed
/// macro / IO pins) for FastEGR external Steiner and pin-netlist refreshes.
std::vector<uint8_t> build_fast_egr_pin_movable_mask(const MacroPlaceDB& placedb,
                                                     int32_t num_pins);

/// Invalidate cached FastEGR / ExactEGR sessions and congestion snapshots on
/// `placedb` (e.g. after MacroLegalize updates movable macro coordinates).
void invalidate_fast_egr_sessions(const MacroPlaceDB& placedb);

/// Scenario 1: refresh Core-BBox persistent irt::FastEgrSession from live
/// DreamPlace FLUTE Steiner edges and populate directional L-shape targets +
/// hard L-directions.
FastEgrLShapeOutput prepare_fast_egr_l_shape_inputs(
    const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
    const torch::Tensor& live_node_size_x, const torch::Tensor& live_node_size_y,
    const torch::Tensor& pos, SteinerTopo& steiner_topo_op, bool reset_history = false);

/// Mid-interval direction resolver (e.g. timing FLUTE rebuilds) using the
/// persistent Core-BBox FastEGR session with update_history=false.
torch::Tensor resolve_fast_egr_l_directions(
    const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
    SteinerTopo& steiner_topo_op);

/// Scenario 2: refresh DIEAREA persistent irt::FastEgrSession (v5_die_congZ)
/// from live PinPos coordinates via external Pin-CSR input, project overflow
/// onto the placement routing grid, and return route_utilization_map = ovfl + 1.
torch::Tensor forward_fast_egr_area_adjust(
    const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
    PinPos& pin_pos_op, const torch::Tensor& pos,
    std::map<std::string, double>& last_metrics);

/// Common per-layer parameters for the GR teacher and segment calibration.
GRRCParameters build_star_gr_rc(const DesignInputsConfig& design,
                                const std::vector<parasitics::LayerGeometry>& layers,
                                const nlohmann::json& sizer, const ExactEgrRcInputs& inputs,
                                parasitics::CapTable3DModel& model, double fallback_r, double fallback_c);

/// Output of one live 3D ExactEgr calibration pass for Fine GP StarTdp:
///   - `teacher_rc`: 3D layer-assigned RCValues (loads/delays/impulses) for STA & adjoints
///   - `seg_rc_cal`: per-net directional layer RC, routed H/V lengths (for detour inflation),
///     and routed 3D wire segments for local segment-level (r_e, c_e) matching in CoalescedSteiner.
struct ExactEgrStarTdpCalibration {
  bool active = false;
  RCValues teacher_rc;
  SteinerSegmentRcCalibration seg_rc_cal;
  int64_t routed_nets = 0;
  double overflow_tracks = 0.0;
  double elapsed_ms = 0.0;
};

/// Run a fast in-memory 3D ExactEgr global route on live GP pin coordinates and
/// extract both exact 3D teacher RCValues (merged onto `fallback_teacher` for any
/// clock/excluded/unrouted nets) and per-segment RC calibration for CoalescedSteiner.
/// Gracefully returns `{active=false}` if iDB layout or >=3 routing layers are unavailable.
ExactEgrStarTdpCalibration compute_exact_egr_star_tdp_calibration(
    const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
    const torch::Tensor& pin_pos, const RCModes& caps,
    const RCValues& fallback_teacher);

}  // namespace ecc_placeopt::ops
