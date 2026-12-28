#pragma once

/// @file non_linear_place.h
/// @brief dreamplace/NonLinearPlace.py, CPU place_only with optional
/// fixed-master sparse LUT timing and ordinary GPUGR-driven cell inflation.
/// L-shape routability, enhanced inflation, fence regions, joint flows and
/// OpenROAD handoff are migrated in their later phases.
///
/// The hooks receive the state the Python baseline dump writes
/// (baseline_dump.dump_gp_iteration and dump_stage), so a run can be compared
/// iteration by iteration and stage by stage.

#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/eval_metrics.h>
#include <ecc_placeopt/nesterov_accelerated_gradient_optimizer.h>
#include <ecc_placeopt/ops/routability/enhanced_inflation_controller.h>
#include <ecc_placeopt/place_obj.h>
#include <ecc_placeopt/flows/gp/continuation.h>
#include <ecc_placeopt/flows/congestion_inflation.h>
#include <ecc_placeopt/flows/timing_placement.h>
#include <ecc_placeopt/ops/gate_projection/gate_projection.h>

#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace python_interface {
struct PlaceDB;
struct PlaceDBTiming;
}  // namespace python_interface

namespace ecc_placeopt {

namespace flows {
class DirectBufferCommitSession;
class MidplaceRepairSession;
}
namespace ops {
class LegalityCheck;
namespace routability {
class RoutabilityController;
}
}

class NonLinearPlace : public BasicPlace {
 public:
  /// Called after each GP iteration once the metric holds its objective,
  /// where Python calls baseline_dump.dump_gp_iteration.
  using IterationHook = std::function<void(const EvalMetrics& metric, const torch::Tensor& pos,
                                           const NesterovAcceleratedGradientOptimizer& optimizer)>;

  /// Called where Python calls baseline_dump.dump_stage(name, pos):
  /// "global_place", "legalize", "detailed_place", "final".
  using StageHook = std::function<void(const std::string& name, const torch::Tensor& pos)>;

  NonLinearPlace(const PlaceOptConfig& cfg, MacroPlaceDB& placedb);

  /// __call__'s processed_metrics, placement-only fields.
  struct ProcessedMetrics {
    std::vector<double> objective, hpwl, overflow, density;
  };
  struct Result {
    double rsmt_wl, hpwl;  ///< inf when placement failed
    ProcessedMetrics processed_metrics;
    std::string status;  ///< last_placement_debug_summary status: ok | failed | cancelled
    flows::GpRunOutcome outcome = flows::GpRunOutcome::kCompleted;
  };

  /// NonLinearPlace.__call__: global placement, legalization, cell padding
  /// restore, detailed placement, write-back to the ECC database and the
  /// final RSMT/HPWL. Updates cfg as Python does (cell_padding_x is reset
  /// to 0).
  Result operator()(PlaceOptConfig& cfg, MacroPlaceDB& placedb);

  /// Global placement stages of NonLinearPlace.__call__; ends where Python
  /// dumps stages/global_place.pt. Returns the flattened GP metrics.
  /// With macro_place_flag, the first stage places macros and restores their
  /// halos (cfg.geometry.macro_halo_x/y and macro_pin_halo_x/y are reset to 0).
  std::vector<std::shared_ptr<EvalMetrics>> global_place(PlaceOptConfig& cfg, MacroPlaceDB& placedb);

  /// Legalization, cell padding restore and detailed placement; appends
  /// their metrics and advances iteration.
  void legalize_and_detailed_place(PlaceOptConfig& cfg, MacroPlaceDB& placedb,
                                   std::vector<std::shared_ptr<EvalMetrics>>& all_metrics, int64_t& iteration);

  std::function<bool()> cancel_requested_fn;
  bool gp_cancelled = false;
  IterationHook iteration_hook;
  StageHook stage_hook;
  std::unique_ptr<PlaceObj> model;
  std::shared_ptr<ops::LegalityCheck> legality_check_op;

  struct LastTimingMetrics {
    double wns = 0.0;
    double tns = 0.0;
    double ws = 0.0;
    double ts = 0.0;

    Params::Json to_json() const {
      return {{"wns", wns}, {"tns", tns}, {"ws", ws}, {"ts", ts}};
    }
  };

  flows::TimingGateStatus diff_tdp_step_status;
  flows::DiffTdpGateSummary diff_tdp_gate_summary;
  std::optional<LastTimingMetrics> last_timing_metrics;
  /// Python writes size-only timing artifacts from the continuous GP state,
  /// before the final real-size projection and its projected-state check.
  TimingObjectiveTerms pre_projection_timing_objective_terms;
  std::optional<TimingGradBalanceSummary> timing_grad_balance_state;
  bool live_timing_topology_initialized = false;
  /// data_collections.inflation_state (routability_opt_flag)
  std::optional<ops::routability::InflationState> inflation_state;
  /// self.inflation_s5b1 (timing_opt_enabled sizing windows)
  std::unique_ptr<flows::InflationS5B1> inflation_s5b1;
  /// The S5B1 terminal request is ready; PlacementEngine finalizes it.
  bool s5b1_safe_stopped = false;
  /// Optional mid-placement repair / direct commit session and raw ECC PlaceDB bindings.
  flows::MidplaceRepairSession* midplace_repair = nullptr;
  flows::DirectBufferCommitSession* direct_buffer_commit = nullptr;
  flows::GpRunOutcome last_gp_outcome = flows::GpRunOutcome::kCompleted;
  python_interface::PlaceDB* rawdb_ref = nullptr;
  std::optional<python_interface::PlaceDBTiming>* rawdb_timing_ref = nullptr;
  ops::routability::RoutabilityController* active_routability_controller = nullptr;
  int64_t llambda_flat_iteration = 0;
  int64_t initial_iteration = 0;
  bool skip_idb_writeback = false;
  /// placedb._autodmp_gpugr_op._parser_db_cache of the L-shape GPUGR runs
  ops::XplaceParserCache gpugr_parser_cache;
  bool diff_tdp_net_weights_are_projected = false;
  Params::Json last_diff_tdp_net_weight_artifact;
  flows::LegacyNetWeightGateSummary legacy_net_weight_gate_summary;
  Params::Json last_legacy_net_weight_artifact;
  bool legacy_net_weight_gate_open = false;
  int64_t legacy_net_weight_update_count = 0;

  /// NonLinearPlace timing adapters, used at the original GP boundaries.
  flows::TimingTopology& refresh_live_timing_topology(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb, const torch::Tensor& pos);
  void reset_timing_schedule(const PlaceOptConfig& cfg);
  void update_timing_before_objective(const PlaceOptConfig& cfg, MacroPlaceDB& placedb, int64_t iteration);
  void update_timing_after_optimizer(const PlaceOptConfig& cfg, MacroPlaceDB& placedb, int64_t iteration, EvalMetrics& metric);
  void record_timing_metrics(const ops::TimingMetrics& metrics);
  void refresh_timing_metrics(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb, const torch::Tensor& pos, EvalMetrics* metric = nullptr);
  void write_flute_lengths(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb) const;
  void write_timing_output_artifacts(const PlaceOptConfig& cfg, const Result& result, int64_t iteration,
    const EvalMetrics& last_metric, bool entered_legalization, const std::optional<std::string>& skipped_reason = std::nullopt) const;

  /// run_sta_only: STA-only timing of the current placement (a fresh PlaceObj);
  /// writes <result_dir>/<design>_timing_stage_summary.json and returns its sta record.
  Params::Json run_sta_only(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb);

  /// The real_size part of the post-optimization projection (nearest legal
  /// library size per sizeable instance); summary of the last call.
  Params::Json sync_projected_real_size(const PlaceOptConfig& cfg);
  Params::Json apply_projection_runtime_refresh(const PlaceOptConfig& cfg, MacroPlaceDB& placedb);
  /// _project_real_size_after_optimizer_step: project_continuous_size (clamp
  /// real_size to its bounds, reset fixed instances) after each step.
  Params::Json project_real_size_after_optimizer_step(const PlaceOptConfig& cfg);
  Params::Json last_projection_sync;
  std::optional<ops::GateProjectionResult> last_projection_result;

  /// _size_only_frozen_topology_enabled / _activate_... / _release_...
  bool size_only_frozen_topology_enabled(const PlaceOptConfig& cfg) const;
  void activate_size_only_frozen_topology(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb);
  void release_size_only_frozen_topology(const PlaceOptConfig& cfg);

 private:
  void build_legality_check(const MacroPlaceDB& placedb);
  /// restore_macro_pin_halo (ops/macro_overlap/macro_pin_geometry.py)
  void restore_macro_pin_halo(PlaceOptConfig& cfg, const MacroPlaceDB& placedb);
  /// op_collections.legalize_op (ordinary path)
  torch::Tensor legalize(const MacroPlaceDB& placedb, const torch::Tensor& pos);
  /// op_collections.detailed_place_op (ABCDPlace)
  torch::Tensor detailed_place(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb, const torch::Tensor& pos);
};

enum class GpDivergenceReason {
  kNone,
  kOverflowIncrease,
  kOverflowPlateau,
  kOverflowFluctuate,
};

/// Check trailing GP (hpwl, overflow) history against the best recorded metric.
/// Returns kNone when the history is shorter than window or when the current
/// iterate is still at/near best overflow and HPWL (e.g. monotonic rapid descent).
GpDivergenceReason detect_gp_divergence(
    const std::vector<std::array<double, 2>>& history,
    std::size_t window,
    double threshold,
    double best_hpwl,
    double best_overflow,
    double stop_overflow,
    bool routability);

inline constexpr int64_t kMaxEarlyRescueDiscontinuityRefreshes = 2;

/// Check the Lgamma outer-loop early-stop divergence heuristic while enforcing a
/// post-discontinuity settling window after entropy injection, IO pin assignment,
/// or inflation restarts so pre-discontinuity metrics cannot trigger a false abort.
/// Non-finite current overflow or HPWL always triggers early stop.
bool should_stop_lgamma_divergence(
    std::size_t metrics_size,
    std::size_t lookback,
    int64_t lgamma_step,
    int64_t last_discontinuity_lgamma_step,
    double cur_overflow,
    double prev_overflow,
    double cur_hpwl,
    double best_hpwl);

/// Record an early-stage high-overflow rescue discontinuity marker at most
/// max_refreshes times per GP stage so repeated rescues cannot defer Lgamma
/// divergence early-stopping indefinitely. Returns true if the marker was updated.
bool record_early_rescue_lgamma_discontinuity(
    int64_t lgamma_step,
    int64_t& last_discontinuity_lgamma_step,
    int64_t& rescue_refresh_count,
    int64_t max_refreshes = kMaxEarlyRescueDiscontinuityRefreshes);

/// Restore `pos` from `best_pos` on GP divergence rollback when `best_pos` is
/// defined, matches `pos.numel()`, and contains only finite values.
/// Returns true if `pos` was restored; returns false without mutating `pos` otherwise.
bool rollback_pos_to_best_snapshot(torch::Tensor& pos, const torch::Tensor& best_pos);

}  // namespace ecc_placeopt
