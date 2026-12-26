#pragma once

/// @file midplace_repair.h
/// @brief Port of dreamplace/flows/baselines/midplace_repair.py:
///   mid-placement overflow-triggered repair session, inflation-window
///   deferral/buffering, in-place size-only runtime sync, and GP warm-restart.

#include <ecc_placeopt/eval_metrics.h>
#include <ecc_placeopt/flows/gp/continuation.h>
#include <ecc_placeopt/flows/congestion_inflation.h>
#include <ecc_placeopt/flows/repair_buffering.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/discrete_gradient_topk/runtime_cells.h>
#include <ecc_placeopt/ops/routability/routability_controller.h>
#include <ecc_placeopt/params.h>

#include "PlaceDB.h"
#include "PlaceDBTiming.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace ecc_placeopt {
class NonLinearPlace;
class PlaceObj;
class PlacementEngine;
}  // namespace ecc_placeopt

namespace ecc_placeopt::flows {

struct MidplaceConfig {
  double overflow = 0.4;
  std::string mode = "repair_design";
  bool resume_s5b1 = false;
  std::string resume_policy = "cold";
  bool continue_placement = true;
  int max_passes = 20;
  int bounded_steps = 20;
  std::string artifact = "midplace_handoff.json";
  double max_buffer_fraction = 0.001;

  static MidplaceConfig from_config(const PlaceOptConfig& cfg);
  Params::Json to_json() const;
};

struct OverflowObservation {
  double overflow = 0.0;
  int64_t topology_generation = 0;
  PlacementCursor cursor;
  int64_t completed_effective_steps = 0;
  int64_t total_effective_steps = 0;

  Params::Json to_json() const;
};

struct MidplaceRequest {
  std::string request_id;
  double threshold = 0.0;
  std::optional<double> previous_overflow;
  OverflowObservation crossing;
  OverflowObservation execution;

  Params::Json to_json() const;
};

class OverflowTracker {
 public:
  explicit OverflowTracker(double threshold) : threshold_(threshold) {}

  void observe_initial(const OverflowObservation& observation);
  std::optional<MidplaceRequest> observe(const OverflowObservation& observation,
                                         bool pending_transaction = false);

  double threshold() const { return threshold_; }
  std::optional<double> previous_overflow;
  std::optional<std::pair<std::optional<double>, OverflowObservation>> pending;
  bool consumed = false;

 private:
  double threshold_ = 0.4;
};

struct InsertedBufferView {
  std::string name;
  int64_t node_id = -1;
  std::array<double, 2> seed_position{0.0, 0.0};
};

class MidplaceRepairSession {
 public:
  MidplaceRepairSession(PlaceOptConfig& cfg, MacroPlaceDB& placedb, python_interface::PlaceDB& rawdb,
                        std::optional<python_interface::PlaceDBTiming>& rawdb_timing,
                        bool sync_from_idb = true);
  explicit MidplaceRepairSession(PlacementEngine& engine, bool sync_from_idb = true);

  bool needs_bounded_steps() const {
    return active && config.bounded_steps > 0 && continuation_steps < config.bounded_steps;
  }

  void runtime_ready(NonLinearPlace& placer, InflationS5B1* cooptimization,
                     ops::routability::RoutabilityController& controller);

  void observe_initial(const EvalMetrics& metric, const PlacementCursor& cursor);

  GpRunOutcome after_step(NonLinearPlace& placer, PlaceObj& model, const EvalMetrics& metric,
                          const PlacementCursor& cursor, double elapsed_ms, bool pending_transaction = false);

  bool defers_to_first_inflation_window(const NonLinearPlace& placer) const;
  bool supports_inflation_window_repair_timing(const NonLinearPlace& placer) const;
  bool supports_s5b1_cone_opt(const NonLinearPlace& placer) const;
  bool s5b1_cone_opt_waiting_cooldown(int64_t raw_iteration) const;
  bool should_stop_tail_inflation() const;

  GpRunOutcome replace_first_inflation_window(NonLinearPlace& placer, PlaceObj& model,
                                      const std::shared_ptr<EvalMetrics>& metric,
                                      const PlacementCursor& cursor);

  GpRunOutcome after_inflation_window(NonLinearPlace& placer, PlaceObj& model,
                                      const std::shared_ptr<EvalMetrics>& metric,
                                      const PlacementCursor& cursor, int64_t window_index,
                                      const analysis::PhysicalFieldPort* external_field = nullptr,
                                      bool area_adjusted = true);

  void fail(const std::string& error_message);
  Params::Json placement_finished();
  Params::Json finish_terminal(const std::function<Params::Json()>& finalize);

  void write() const;

  MidplaceConfig config;
  OverflowTracker tracker;
  MidplaceSchedule schedule;
  PlacementCursor resume_cursor;
  std::optional<int64_t> resume_sub_iteration;
  int64_t completed_steps = 0;
  bool initial_observed = false;
  int64_t total_steps = 0;
  int64_t continuation_steps = 0;
  bool active = false;
  bool restarted = false;
  bool runtime_pending = false;
  bool objectives_pending_after_repair = false;
  int64_t cone_opt_windows_executed = 0;
  int64_t cone_opt_last_window_raw_iter = -1;
  int64_t cone_opt_last_inflation_round = -1;
  std::optional<double> cone_opt_last_exact_egr_overflow;
  std::optional<double> cone_opt_prev_exact_egr_overflow;
  int64_t cone_opt_last_exact_egr_nets = 0;
  double cone_opt_last_exact_egr_max_gcell_overflow = 0.0;
  std::filesystem::path artifact_path;
  Params::Json record = Params::Json::object();

 private:
  GpRunOutcome execute(NonLinearPlace& placer, PlaceObj& model, const MidplaceRequest& request,
                       bool consume_inflation_window, const std::shared_ptr<EvalMetrics>& metric,
                       const std::optional<std::string>& mode_override = std::nullopt,
                       const std::optional<std::string>& artifact_subdir = std::nullopt,
                       std::optional<int64_t> window_index = std::nullopt,
                       const analysis::PhysicalFieldPort* external_field = nullptr,
                       bool area_adjusted = true);

  bool can_sync_size_only_inplace(const NonLinearPlace& placer) const;
  Params::Json sync_size_only_runtime(NonLinearPlace& placer, PlaceObj& model,
                                      const RepairBufferingStageResult& stage);

  PlaceOptConfig& cfg_;
  MacroPlaceDB& placedb_;
  python_interface::PlaceDB& rawdb_;
  std::optional<python_interface::PlaceDBTiming>& rawdb_timing_;
  bool sync_from_idb_ = true;
  std::set<std::string> previous_names_;
  std::vector<InsertedBufferView> buffers_;
  std::optional<MacroPlaceDB::ContinuationSeed> seed_;
  ops::RuntimeArcCache runtime_arc_cache_;
  bool has_latest_step_ = false;
  Params::Json latest_step_;

  // Cached fixed-node position verification state (avoid O(N) map rebuild & D2H copy per step).
  int64_t cached_fixed_topo_gen_ = -1;
  torch::Device cached_fixed_device_{torch::kCPU};
  torch::Tensor cached_fixed_indices_;
  torch::Tensor cached_fixed_x_;
  torch::Tensor cached_fixed_y_;
  int64_t cached_fixed_count_ = 0;

  // Lightweight scalar tracking for non-checkpoint steps so placement_finished() can build latest_step_ lazily.
  bool has_last_step_summary_ = false;
  int64_t last_step_num_ = 0;
  int64_t last_step_raw_iter_ = 0;
  double last_step_overflow_ = 0.0;
  double last_step_wall_ms_ = 0.0;
  bool last_step_timing_enabled_ = false;
  bool last_step_routability_enabled_ = false;
  std::optional<double> last_step_objective_;
  std::optional<double> last_step_hpwl_;
};

/// Create a MidplaceRepairSession when repair_buffering_midplace_enable is set; nullptr otherwise.
std::unique_ptr<MidplaceRepairSession> create_midplace_session(PlacementEngine& engine, bool sync_from_idb = true);

}  // namespace ecc_placeopt::flows
