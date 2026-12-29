#pragma once

/// @file legalizer.h
/// @brief Standalone placement legalizer and detailed placer built directly on
/// BasicPlace + LegalityCheck without constructing PlaceObj or NonLinearPlace.

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/flows/detailed_place_timing.h>
#include <ecc_placeopt/non_linear_place.h>

#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ecc_placeopt {
class PlaceObj;
namespace ops {
class LegalityCheck;
class PinPos;
}  // namespace ops

std::shared_ptr<ops::LegalityCheck> make_legality_check(const MacroPlaceDB& placedb,
                                                        const PlaceDataCollection& data);

struct DMetricLegalizeOptions {
  torch::Tensor node_weights;  ///< [num_nodes] isotropic D-metric curvature weights in [1, max_weight]
  double anchor_boost = 0.0;
};

/// Compute effective placeable utilization for legalization D-metric anchoring,
/// subtracting fixed obstacle/macro area rather than dividing by raw core area.
double compute_legalize_effective_utilization(double core_area,
                                              double movable_area,
                                              double fixed_obstacle_area,
                                              double total_space_area = 0.0);

/// Internal spring edge inside a connected critical chain (k in [2, 4]) for joint DP relocation.
struct CriticalChainInternalEdge {
  int u = 0;            ///< Local chain index in [0, k-1]
  int v = 0;            ///< Local chain index in [0, k-1], v != u
  double weight = 0.0;  ///< Symmetric coupling stiffness (> 0)
  double offset_x = 0.0; ///< pin_offset_x[p_u] - pin_offset_x[p_v]
  double offset_y = 0.0; ///< pin_offset_y[p_u] - pin_offset_y[p_v]
};

/// External anchor pulling a cell in a connected critical chain toward an external pin.
struct CriticalChainExternalAnchor {
  int u = 0;             ///< Local chain index in [0, k-1]
  double target_x = 0.0; ///< x_other + pin_offset_x[p_other] - pin_offset_x[p_u]
  double target_y = 0.0; ///< y_other + pin_offset_y[p_other] - pin_offset_y[p_u]
  double weight = 0.0;   ///< Anchor stiffness (> 0)
};

/// Row occupancy interval used by legal DP critical-hop and critical-chain relocation.
struct LegalRowInterval {
  double l = 0.0;
  double r = 0.0;
  int64_t nid = -1;
};

/// Result of atomic legal multi-cell connected-chain relocation into row whitespace.
struct ConnectedChainRelocateResult {
  bool moved = false;
  double cost_before = 0.0;
  double cost_after = 0.0;
  std::vector<std::pair<double, double>> new_pos;
};

/// Solve the exact k x k SPD equilibrium for a connected k-cell critical subgraph
/// (k in [2, 32]) coupled by internal springs and pinned to external anchors.
/// Returns `k` target coordinates `(x*, y*)`, or empty if invalid/degenerate.
std::vector<std::pair<double, double>> solve_connected_chain_targets(
    int k,
    const std::vector<std::pair<double, double>>& init_pos,
    const std::vector<CriticalChainInternalEdge>& internal_edges,
    const std::vector<CriticalChainExternalAnchor>& external_anchors,
    double anchor_damping = 1.0e-4);

/// Solve the exact convex smoothed-Manhattan + quadratic pairwise equilibrium
/// `min sum_e (a_e * d_e + b_e * d_e^2)` for a connected k-cell frontier subgraph
/// (k in [2, 32]) via decoupled x/y iteratively reweighted least squares (IRLS).
std::vector<std::pair<double, double>> solve_frontier_subgraph_irls(
    int k,
    const std::vector<std::pair<double, double>>& init_pos,
    const std::vector<std::tuple<int, int, double, double, double, double>>& exact_internal_terms,
    const std::vector<std::tuple<int, double, double, double, double>>& exact_external_terms,
    double row_height = 1.0,
    int irls_iters = 5,
    double anchor_damping = 1.0e-4);

/// Attempt to open a legal interval `[placed_x, placed_x + cell_width]` near `target_x` in
/// `target_row` inside a dense region by either:
///   (a) rippling 1..4 contiguous displaceable neighbors horizontally within `target_row`, or
///   (b) evicting 1..2 contiguous displaceable neighbors into free gaps in nearby rows
///       (`target_row +/- 1..4` or `preferred_evict_row`).
/// Returns true and records all displaced `(nid, new_x, new_y)` moves on success; leaves
/// `rows` unchanged on failure.
bool try_ripple_open_row_interval(
    int64_t target_row,
    double target_x,
    double cell_width,
    double xl, double yl, double xh,
    double site_width, double row_height,
    int64_t preferred_evict_row,
    double max_neighbor_disp,
    const std::function<bool(int64_t)>& can_displace_fn,
    std::vector<std::vector<LegalRowInterval>>& rows,
    double& placed_x_out,
    std::vector<std::tuple<int64_t, double, double>>& displaced_out);

/// Timing baseline + ExactEgr route epoch tracked across DP critical-hop/chain waves.
struct ChainWaveTimingBaseline {
  double wns = 0.0;
  double tns = 0.0;
  uint64_t route_epoch = 0;
};

/// If `current_route_epoch != baseline.route_epoch` (e.g. after `invalidate_dp_exact_egr_cache()`),
/// invoke `eval_fn()` to refresh `baseline.wns`/`baseline.tns` and sync `baseline.route_epoch`
/// so subsequent DP chain waves are never compared against a stale pre-invalidation baseline.
bool refresh_chain_baseline_if_epoch_stale(
    ChainWaveTimingBaseline& baseline,
    uint64_t current_route_epoch,
    const std::function<std::optional<std::pair<double, double>>()>& eval_fn);

/// Attempt atomic legal relocation of a connected k-cell frontier subgraph (k in [2, 32])
/// around its exact convex IRLS equilibrium targets (using direct whitespace gaps and
/// optional dense-row neighbor-ripple / cross-row eviction when `can_displace_fn` is set).
/// Optional `validate_ripple_fn` guards displaced neighbors (e.g. WHPWL & side-slack checks).
/// Mutates `rows` in place ONLY when all k cells fit legally without overlap and reduce
/// the exact joint pairwise cost by at least `min_improve_ratio`.
ConnectedChainRelocateResult try_relocate_connected_chain_whitespace(
    const std::vector<int64_t>& chain_nodes,
    const std::vector<double>& chain_widths,
    const std::vector<std::pair<double, double>>& init_pos,
    const std::vector<CriticalChainInternalEdge>& internal_edges,
    const std::vector<CriticalChainExternalAnchor>& external_anchors,
    const std::vector<std::tuple<int, int, double, double, double, double>>& exact_internal_terms,
    const std::vector<std::tuple<int, double, double, double, double>>& exact_external_terms,
    std::vector<std::vector<LegalRowInterval>>& rows,
    double xl, double yl, double xh, double yh,
    double site_width, double row_height,
    double max_hop_step,
    double min_improve_ratio = 0.03,
    const std::function<bool(int64_t)>& can_displace_fn = {},
    std::vector<std::tuple<int64_t, double, double>>* displaced_neighbors_out = nullptr,
    const std::function<bool(const std::vector<std::tuple<int64_t, double, double>>&)>& validate_ripple_fn = {});

struct NamedDMetricWeights {
  std::unordered_map<std::string, double> movable_weights;
  double anchor_boost = 0.0;
  double max_weight = 64.0;
};

std::optional<DMetricLegalizeOptions> build_d_metric_legalize_options(
    const PlaceOptConfig& cfg, const MacroPlaceDB& db, PlaceObj* model,
    const ops::PinPos* pin_pos_op, const torch::Tensor& pos,
    torch::ScalarType target_dtype);

std::optional<NamedDMetricWeights> capture_named_d_metric_weights(
    const PlaceOptConfig& cfg, const MacroPlaceDB& db, PlaceObj* model,
    const ops::PinPos* pin_pos_op, const torch::Tensor& pos);

std::optional<DMetricLegalizeOptions> resolve_named_d_metric_weights(
    const NamedDMetricWeights& named, const MacroPlaceDB& db,
    torch::ScalarType target_dtype);

torch::Tensor run_ordinary_legalize(const MacroPlaceDB& placedb, const PlaceDataCollection& data,
                                    const ops::LegalityCheck& check_op, const torch::Tensor& pos_in,
                                    bool row_gap_blockages_enabled = false,
                                    const DMetricLegalizeOptions* d_metric = nullptr);

torch::Tensor run_legalize_with_padding_fallback(PlaceOptConfig& cfg, MacroPlaceDB& placedb,
                                                 PlaceDataCollection& data,
                                                 std::shared_ptr<ops::LegalityCheck>& check_op,
                                                 torch::Tensor& pos,
                                                 const DMetricLegalizeOptions* d_metric = nullptr);

/// Synchronize single-row movable cells' vertical pin offsets (`pin_offset_y`)
/// and flip bits (`node_is_fs`) to match the row vertical-flip parity (`row_is_fs`)
/// of their snapped rows in `pos`. Multi-row cells and fixed/hard macros are never
/// flipped. Safe no-op when row parity metadata is absent.
/// Returns the number of cells whose flip parity changed.
int64_t sync_row_parity_pin_offsets(const MacroPlaceDB& placedb,
                                    PlaceDataCollection& data,
                                    const torch::Tensor& pos,
                                    MacroPlaceDB* mutable_placedb = nullptr);

torch::Tensor run_detailed_placement(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb,
                                     PlaceDataCollection& data, const ops::LegalityCheck& check_op,
                                     const torch::Tensor& pos,
                                     const flows::DetailedPlaceGuidanceFn& guidance_fn = {});

void restore_cell_padding_x(PlaceOptConfig& cfg, MacroPlaceDB& placedb,
                            PlaceDataCollection& data, torch::Tensor& pos);

void apply_placement_to_placedb(const PlaceOptConfig& cfg, MacroPlaceDB& placedb, const torch::Tensor& pos);

/// Standalone placement legalizer built on BasicPlace without PlaceObj/GP.
class PlacementLegalizer : public BasicPlace {
 public:
  struct Result {
    double rsmt_wl = 0.0;
    double hpwl = 0.0;
    bool legal = false;
    std::string status = "ok";
  };

  PlacementLegalizer(const PlaceOptConfig& cfg, MacroPlaceDB& placedb);

  Result run(PlaceOptConfig& cfg, MacroPlaceDB& placedb, bool apply_to_placedb = true,
             const DMetricLegalizeOptions* d_metric = nullptr);

  bool check_legality() const;
  double compute_hpwl() const;
  double compute_rsmt_wl(const MacroPlaceDB& placedb);

  NonLinearPlace::StageHook stage_hook;
  std::shared_ptr<ops::LegalityCheck> legality_check_op;
};

}  // namespace ecc_placeopt
