#pragma once

/// @file continuation.h
/// @brief Port of dreamplace/flows/gp/continuation.py: GP warm-restart schedule
///   snapshots, PlacementCursor, ContinuationSeed builders, and L-shape / S5B1 /
///   timing-objective state preservation across mid-placement rebuilds.

#include <ecc_placeopt/eval_metrics.h>
#include <ecc_placeopt/flows/discrete_timing_owner.h>
#include <ecc_placeopt/flows/congestion_inflation.h>
#include <ecc_placeopt/flows/timing_placement.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/routability/routability_controller.h>
#include <ecc_placeopt/params.h>

#include <torch/torch.h>

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace ecc_placeopt {
class NonLinearPlace;
class PlaceObj;
}  // namespace ecc_placeopt

namespace ecc_placeopt::flows {

/// Explicit control-flow outcome for one NonLinearPlace global-placement pass,
/// replacing legacy exception-based restart / bounded-stop unwinding.
enum class GpRunOutcome {
  kCompleted = 0,
  kRestartRequired,
  kBoundedStop,
};

struct PlacementCursor {
  int64_t stage = 0;
  int64_t gamma = 0;
  int64_t density = 0;
  int64_t sub = 0;
  int64_t raw_iteration = 0;

  int64_t start(int64_t cur_stage, std::optional<int64_t> cur_gamma = std::nullopt,
                std::optional<int64_t> cur_density = std::nullopt) const;
  PlacementCursor after_step(int64_t gamma_count, int64_t density_count, int64_t sub_count) const;
  Params::Json to_json() const;
};

std::vector<int64_t> stage_budgets(const std::vector<GlobalPlaceStageConfig>& stages);
int64_t remaining_steps(const std::vector<GlobalPlaceStageConfig>& stages, const PlacementCursor& cursor,
                        std::optional<int64_t> sub_iteration = std::nullopt);

/// Identify fixed non-filler physical instances by name (excluding synthetic blockage* obstacles).
std::map<std::string, std::array<double, 2>> fixed_positions(
    const MacroPlaceDB& placedb, const torch::Tensor* pos = nullptr);

/// Capture current movable + filler placement positions before physical repair commit.
MacroPlaceDB::ContinuationSeed capture_fillers(const MacroPlaceDB& placedb, const torch::Tensor& pos);

/// Build post-commit continuation seed using newly committed movable coords + old filler coords.
MacroPlaceDB::ContinuationSeed committed_seed(
    const MacroPlaceDB& placedb, const MacroPlaceDB::ContinuationSeed& old_seed);

/// Capture density_weight schedule state for warm_schedule restarts.
MacroPlaceDB::WarmScheduleState capture_warm_schedule_state(const PlaceObj* model);
Params::Json apply_warm_schedule_state(PlaceObj& model, const MacroPlaceDB::WarmScheduleState& state);

struct LShapeStateSnapshot {
  double l_shape_grad_target_ratio = 0.2;
  std::optional<double> l_shape_overflow_ema;
  std::optional<double> l_shape_overflow_last;
  bool l_shape_auto_disabled = false;
  double l_shape_reenable_threshold_base = 0.2;
  double l_shape_reenable_threshold = 0.2;
  int64_t l_shape_reenable_count = 0;
  int64_t l_shape_reenable_descend_streak = 0;
  std::optional<double> l_shape_reenable_last_overflow;
  bool l_shape_ratio_guard_disabled = false;
  bool l_shape_inflation_guard_disabled = false;
  bool l_shape_paused_for_inflation = false;
};

struct TimingCoeffSnapshot {
  std::optional<std::array<double, 2>> growth_base;
  double growth_multiplier = 1.0;
  double wns_coeff = 0.01;
  double tns_coeff = 0.0001;
};

struct MidplaceSchedule {
  std::optional<TimingOptWindowSchedule> timing_schedule;
  int64_t timing_round = 0;
  Params::Json timing_summaries = Params::Json::array();
  std::optional<CellOscillationState::Snapshot> oscillation_snapshot;

  int64_t gp_steps = 0;
  std::optional<int64_t> last_inflation_step;
  std::map<int64_t, int64_t> inflation_rounds;
  bool use_restart_density_weight = false;
  bool area_adjusted_at_window = true;
  std::optional<double> density_weight_before_window;
  std::optional<double> gamma_before_window;
  std::optional<int64_t> trigger_lgamma_step;
  torch::Tensor trigger_overflow;
  torch::Tensor trigger_goverflow;
  int64_t llambda_flat_iteration = 0;
  std::shared_ptr<EvalMetrics> last_llambda_metric;

  DiffTdpGateSummary diff_tdp_gate_summary;
  std::optional<TimingGateStatus> diff_tdp_step_status;
  LegacyNetWeightGateSummary legacy_net_weight_gate_summary;
  bool legacy_net_weight_gate_open = false;
  int64_t legacy_net_weight_update_count = 0;
  bool use_timing_obj = false;
  std::optional<TimingCoeffSnapshot> timing_coeff_state;
  std::optional<double> star_base_lambda;
  std::optional<double> star_vjp_tau;
  std::optional<TimingGradBalanceSummary> timing_grad_balance_state;

  bool enable_l_shape_routability = false;
  bool use_l_shape_routability = false;
  LShapeStateSnapshot l_shape_state;
  std::map<std::string, std::array<double, 2>> inflated_movable_sizes;

  void capture(const NonLinearPlace& placer, const PlaceObj* model, int64_t stage,
               bool consume_inflation_window = false, std::optional<int64_t> iteration = std::nullopt,
               const Params::Json* window_summary = nullptr, const PlacementCursor* cursor = nullptr,
               const std::shared_ptr<EvalMetrics>& metric = nullptr,
               const ops::routability::RoutabilityController* controller = nullptr,
               int64_t cur_llambda_flat_iteration = 0);

  void record_inflation_window(int64_t stage, std::optional<int64_t> iteration = std::nullopt,
                               const Params::Json* window_summary = nullptr,
                               bool count_inflation = true);

  void restore_l_shape_state(PlaceObj& model, const PlaceOptConfig& cfg) const;
  void restore_model_state(NonLinearPlace& placer, PlaceObj& model, const PlaceOptConfig& cfg) const;
  Params::Json restore(InflationS5B1* owner, ops::routability::RoutabilityController& controller) const;
  Params::Json restore_inflated_geometry(NonLinearPlace& placer, MacroPlaceDB& placedb,
                                         InflationS5B1* cooptimization = nullptr) const;
};

}  // namespace ecc_placeopt::flows
