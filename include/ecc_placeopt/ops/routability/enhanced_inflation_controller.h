#pragma once

/// @file enhanced_inflation_controller.h
/// @brief ops/routability/enhanced_inflation_controller.py: inflation state,
/// per-round records, geometry snapshots and the trigger/flag helpers of the
/// ordinary (legacy_area_adjust) and enhanced inflation controllers.
///
/// The low-utilization budget expansion never triggers in the original
/// (_detect_low_utilization returns triggered=False), so only its context
/// values are kept. The cooptimization_area branch of the snapshot belongs
/// to the S5B1 timing windows (P6.4) and is not migrated.

#include <ecc_placeopt/config/placeopt_config.h>
#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/macro_place_db.h>

#include <torch/torch.h>

#include <map>
#include <optional>
#include <string>
#include <vector>

namespace ecc_placeopt::ops::routability {

struct InflationGeometrySnapshot {
  double target_density = 0, movable_area = 0, filler_area = 0, total_place_area = 0, whitespace_area = 0;
  int64_t num_filler_nodes = 0;
};

struct InflationRoundRecord {
  int64_t round_idx = 0, stage_idx = 0, iteration = 0;
  double trigger_overflow = 0;
  std::string route_map_source;
  bool adjust_area_flag_before = false, adjust_route_area_flag_before = false, adjust_pin_area_flag_before = false;
  std::optional<InflationGeometrySnapshot> before, after;
  std::optional<bool> adjust_area_flag_after, adjust_route_area_flag_after, adjust_pin_area_flag_after;
  std::map<std::string, double> gr_metrics;
  std::string status = "pending";
  std::string notes;
  torch::Tensor position_snapshot, trigger_position_snapshot, inflated_position_snapshot;
};

struct InflationState {
  bool enabled = false;
  std::string controller_mode;
  int64_t route_round_idx = 0, stage_idx = 0, num_area_adjust = 0;
  std::optional<double> target_area;
  std::optional<InflationGeometrySnapshot> baseline, current_snapshot;
  std::optional<InflationRoundRecord> current_round;
  std::vector<InflationRoundRecord> round_records;
  std::optional<int64_t> selected_round_idx;
  std::optional<std::string> selected_metric_name;
  std::optional<double> selected_metric_value;
  torch::Tensor original_model_init_density, original_density_weight_grad_precond, original_quad_penalty_coeff;
};

/// The model fields maybe_capture_model_density_state / restore_model_density_state touch.
struct ModelDensityState {
  torch::Tensor& init_density;
  torch::Tensor& density_weight_grad_precond;
  torch::Tensor& quad_penalty_coeff;
};

bool is_enhanced_inflation_enabled(const PlaceOptConfig& cfg);
bool is_node_areas_sync_enabled(const PlaceOptConfig& cfg);
int64_t get_inflation_round_limit(const PlaceOptConfig& cfg);
InflationGeometrySnapshot capture_inflation_snapshot(const PlaceDataCollection& data, const MacroPlaceDB& placedb);
/// node_areas = node_size_x * node_size_y (in-place when shape matches)
bool sync_node_areas(PlaceDataCollection& data, bool enabled = true);
void maybe_capture_model_density_state(InflationState* state, const ModelDensityState& model);
void restore_model_density_state(const InflationState* state, const ModelDensityState& model);
InflationState create_inflation_state(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb, const PlaceDataCollection& data);
/// data_collections.inflation_state is created on first use and kept across stages.
InflationState& ensure_inflation_state(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb, PlaceDataCollection& data,
                                       std::optional<InflationState>& slot, int64_t stage_idx = 0);
InflationRoundRecord& begin_inflation_round(InflationState& state, const PlaceDataCollection& data, const MacroPlaceDB& placedb,
                                            const torch::Tensor& pos, int64_t round_idx, int64_t stage_idx, int64_t iteration,
                                            double overflow, const std::string& route_map_source, bool adjust_area_flag,
                                            bool adjust_route_area_flag, bool adjust_pin_area_flag, const std::string& notes);
InflationRoundRecord* finish_inflation_round(InflationState& state, const PlaceDataCollection& data, const MacroPlaceDB& placedb,
                                             bool adjust_area_flag, bool adjust_route_area_flag, bool adjust_pin_area_flag,
                                             const std::string& status, const std::map<std::string, double>& gr_metrics,
                                             const torch::Tensor& pos);
std::optional<double> get_round_metric(const InflationRoundRecord& record, const std::string& metric_name);
const InflationRoundRecord* select_best_gr_solution(InflationState* state, const std::string& metric_name = "est_shorts");

/// prepare_low_util_inflation's context: _detect_low_utilization never triggers.
struct LowUtilContext {
  bool triggered = false, expanded_budget = false;
  InflationGeometrySnapshot snapshot;
  double filler_ratio = 0, overflow_nets = 0, overflow_ratio = 0, target_density_before = 0;
};
LowUtilContext prepare_low_util_inflation(const InflationState* state, const MacroPlaceDB& placedb,
                                          const PlaceDataCollection& data, const std::map<std::string, double>& gr_metrics);

/// rollback_inflation_state: restore target_density, optionally sync node_areas, and reset the baseline snapshot.
void rollback_inflation_state(PlaceDataCollection& data, InflationState* state, bool sync_areas = true);
bool should_trigger_enhanced_inflation(const PlaceOptConfig& cfg, int64_t num_area_adjust, double overflow);
struct AreaAdjustFlags {
  bool adjust_area_flag = false, adjust_route_area_flag = false, adjust_pin_area_flag = false;
};
AreaAdjustFlags get_area_adjust_flags(const PlaceOptConfig& cfg);

}  // namespace ecc_placeopt::ops::routability
