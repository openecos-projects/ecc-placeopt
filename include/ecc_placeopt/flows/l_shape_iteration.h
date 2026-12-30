#pragma once

/// @file l_shape_iteration.h
/// @brief flows/l_shape_iteration.py (L-shape activation and periodic
/// feedback before objective evaluation) with what it calls:
///   ops/routability/l_shape_inputs.py prepare_l_shape_inputs_from_gpugr /
///     resolve_l_directions_for_l_shape (gpugr route entries)
///   ops/routability/route_map_utils.py split_gpugr_maps_by_direction /
///     resample_xy_map / resolve_l_shape_wire_width
///   ops/routability/l_shape_policy.py (re-enable, overflow target, recovery)
///   ops/routability/l_shape_overflow_update.py update_overflow
///   ops/routability/gpugr_context.py build_parser_cache_inputs
///
/// GGR topology packs, soft L assignment, the EGR guide path, plots and the
/// gradient checks are rejected or not ported.

#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/gpugr/xplace_router.h>

#include <torch/torch.h>

#include <array>
#include <optional>
#include <string>

namespace ecc_placeopt {

class PlaceObj;
struct PlaceDataCollection;
struct PlaceOpCollection;
struct EvalMetrics;

namespace ops { class LShapeElectricPotential; }

namespace flows {

/// Compute L-shape track overflow ratio from H/V segment density maps and
/// density_op targets, clamping fixed initial usage to capacity when enabled.
double compute_l_shape_overflow_ratio(const ops::LShapeElectricPotential& density_op,
                                      const torch::Tensor& density_map_h,
                                      const torch::Tensor& density_map_v);

/// The L-shape state NonLinearPlace keeps across iterations.
struct LShapeIterationContext {
  PlaceDataCollection& data_collections;
  PlaceOpCollection& op_collections;
  ops::XplaceParserCache& parser_cache;
};

struct DynamicRefreshDecision {
  bool trigger = false;
  std::string reason;
  double d_gcell = 0.0;
};

struct AutoActivateDecision {
  bool activate = false;
  std::string reason;
  double ov_drop = 0.0;
  double peak_drop = 0.0;
};

struct ResumeDecision {
  bool resume = false;
  double last_overflow = 0.0;
  int64_t descend_streak = 0;
};

struct AutoResumeDecision {
  bool resume = false;
  std::string reason;
  double ov_drop = 0.0;
  double bounce_peak = 0.0;
  int64_t descend_streak = 0;
};

struct AutoInflationDecision {
  bool trigger = false;
  std::string reason;
  double ov_drop = 0.0;
  int64_t dt_diff = 0;
};

/// Bilinear resampling of a 2D [x, y] map to [target_x, target_y].
torch::Tensor resample_xy_map(const torch::Tensor& map_xy, int64_t target_x, int64_t target_y);

/// Split 3D [layers, x, y] capacity and demand maps into (supply_h, supply_v, demand_h, demand_v),
/// optionally skipping lower layers (start_layer = 1 skips M1).
std::array<torch::Tensor, 4> split_gpugr_maps_by_direction(
    const MacroPlaceDB& placedb, torch::Tensor capacity_map, torch::Tensor demand_map,
    int64_t start_layer = 0);

/// Record current movable cell centers as reference for 1-GCell trust-region refresh.
void record_l_shape_ggr_reference_state(PlaceObj& model, const MacroPlaceDB& placedb,
                                        const PlaceDataCollection& data, const torch::Tensor& pos,
                                        int64_t iteration);

/// Decide whether to refresh L-shape routing topology/maps (fixed interval or 1-GCell trust region).
DynamicRefreshDecision should_trigger_dynamic_l_shape_refresh(
    const PlaceOptConfig& cfg, const MacroPlaceDB& placedb, const PlaceDataCollection& data,
    PlaceObj& model, const torch::Tensor& pos, int64_t iteration, double current_overflow,
    int64_t infla_done = 0);

/// Check and commit a dynamic L-shape refresh (updating reference state when triggered).
bool check_and_commit_l_shape_refresh(
    const PlaceOptConfig& cfg, const MacroPlaceDB& placedb, const PlaceDataCollection& data,
    PlaceObj& model, const torch::Tensor& pos, int64_t iteration, double current_overflow,
    int64_t infla_done = 0);

/// Zero-magic physical auto-activation gate for L-shape routability.
AutoActivateDecision should_auto_activate_l_shape_routability(
    const PlaceOptConfig& cfg, PlaceObj& model, double current_overflow,
    std::optional<double> current_hpwl = std::nullopt,
    std::optional<double> current_max_density = std::nullopt,
    std::optional<double> current_density_weight = std::nullopt,
    int64_t infla_done = 0);

/// Post-inflation recovery gate (fixed-threshold mode): wait until overflow < threshold,
/// strictly descending (streak >= 3), and density_weight recovers (or deadman floor).
ResumeDecision should_resume_l_shape_after_inflation(
    double current_overflow, double current_density_weight,
    std::optional<double> activation_density_weight, double overflow_threshold,
    std::optional<double> last_overflow, int64_t descend_streak,
    double deadman_overflow = 0.17);

/// Zero-magic post-inflation bounce recovery gate (auto-activation mode).
AutoResumeDecision should_auto_resume_l_shape_after_inflation(
    const PlaceOptConfig& cfg, PlaceObj& model, double current_overflow,
    std::optional<double> current_max_density = std::nullopt);

/// Zero-magic sequential diff->inflation handoff gate (replaces fixed node_area_adjust_overflow).
AutoInflationDecision should_auto_trigger_inflation(
    const PlaceOptConfig& cfg, PlaceObj& model, int64_t num_area_adjust,
    double current_overflow, std::optional<double> current_max_density = std::nullopt,
    int64_t iteration = 0);

/// LShapePolicy reset_auto_disable_state + reset_reenable_state at stage start.
void reset_l_shape_policy(const PlaceOptConfig& cfg, PlaceObj& model);
/// LShapePolicy.disable_for_recovery(reason="inflation", update_threshold=True)
void disable_l_shape_for_inflation(const PlaceOptConfig& cfg, PlaceObj& model, int64_t inflation_round,
                                   bool force = false);
/// Temporarily pause L-shape after inflation when l_shape_inflation_recovery_gate_flag is set.
void pause_l_shape_for_inflation_recovery(const PlaceOptConfig& cfg, PlaceObj& model,
                                          int64_t inflation_round, double start_overflow);
/// Update activation from overflow before building or refreshing routing feedback.
void update_l_shape_activation(const PlaceOptConfig& cfg, PlaceObj& model, double overflow, int64_t iteration,
                               std::optional<double> current_hpwl = std::nullopt,
                               std::optional<double> current_max_density = std::nullopt,
                               int64_t infla_done = 0);

/// update_iteration: returns whether the routing feedback was refreshed.
bool update_l_shape_iteration(LShapeIterationContext& context, PlaceOptConfig& cfg, MacroPlaceDB& placedb, PlaceObj& model,
                              const torch::Tensor& pos, int64_t iteration, EvalMetrics& cur_metric,
                              int64_t infla_done = 0);

}  // namespace flows
}  // namespace ecc_placeopt
