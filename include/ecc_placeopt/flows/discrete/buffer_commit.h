#pragma once

/// @file buffer_commit.h
/// @brief Port of dreamplace/flows/discrete/buffer_commit.py:
///   DirectBufferCommitSession, supports_direct_buffer_commit, and
///   commit_buffer_request_to_ecc for immediate post-B1 ECC commits and
///   GP warm-restart continuation.

#include <ecc_placeopt/eval_metrics.h>
#include <ecc_placeopt/flows/gp/continuation.h>
#include <ecc_placeopt/flows/congestion_inflation.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/buffer_insertion/buffer_commit.h>
#include <ecc_placeopt/ops/routability/routability_controller.h>
#include <ecc_placeopt/params.h>

#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace ecc_placeopt {
class NonLinearPlace;
class PlaceObj;
class PlacementEngine;
}  // namespace ecc_placeopt

namespace ecc_placeopt::flows {

/// Callback override for offline tests without a live iDB session.
using DirectBufferCommitCallback = std::function<Params::Json(
    PlacementEngine& engine, const ops::BufferCommitRequest& request)>;

/// Normalize legacy buffer commit count aliases (`action_count`, `accepted_count`,
/// `rejected_count`, `failed_count`) into canonical `*_action_count` fields without
/// coercing malformed types. When `removing` is true and `accepted_action_count` is
/// absent or 0, a valid nonnegative `removed_count` is promoted to `accepted_action_count`.
Params::Json normalize_buffer_commit_summary(const Params::Json& summary, bool removing = false);

/// Return true iff a non-empty atomic buffer commit JSON summary succeeded completely:
/// status in {"accepted", "ok"}, ok != false, strict nonnegative integer counts with
/// requested > 0, accepted == requested, rejected == 0, rejected_actions empty, and failed == 0.
bool is_complete_buffer_commit(const Params::Json& summary,
                               std::optional<int64_t> expected_count = std::nullopt);

/// Typed completeness check for native `applyBufferActions` summaries.
bool is_complete_buffer_summary(const python_interface::BufferSummary& summary,
                                std::size_t expected_count);

/// Return true when post-B1 buffers can commit directly to an ECC carrier DB.
bool supports_direct_buffer_commit(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb);

/// Commit projected buffer request to ECC backend and rebuild the timing carrier.
Params::Json commit_buffer_request_to_ecc(
    PlacementEngine& engine, InflationS5B1& cooptimization,
    const ops::BufferCommitRequest& request, const torch::Tensor* pos = nullptr,
    bool sync_from_idb = true, const DirectBufferCommitCallback& callback = {});

/// Mid-placement session that commits accepted B1 buffers immediately to ECC DB
/// and signals GP restart (`GpRunOutcome::kRestartRequired`).
class DirectBufferCommitSession {
 public:
  explicit DirectBufferCommitSession(PlacementEngine& engine, bool sync_from_idb = true);

  void set_commit_callback_override(DirectBufferCommitCallback cb) {
    commit_callback_override_ = std::move(cb);
  }

  void runtime_ready(NonLinearPlace& placer, InflationS5B1* cooptimization,
                     ops::routability::RoutabilityController& controller);

  bool after_timing_window_step(NonLinearPlace& placer, PlaceObj& model,
                                InflationS5B1* cooptimization,
                                const std::shared_ptr<EvalMetrics>& metric,
                                const PlacementCursor& cursor);

  bool after_inflation_window(NonLinearPlace& placer, PlaceObj& model,
                              InflationS5B1* cooptimization,
                              const std::shared_ptr<EvalMetrics>& metric,
                              const PlacementCursor& cursor, bool adjust_area_flag);

  Params::Json placement_finished();
  Params::Json finish_terminal(const std::function<Params::Json()>& fn);
  void fail(const std::string& error_message);

  MidplaceSchedule schedule;
  std::optional<PlacementCursor> resume_cursor;
  std::optional<int64_t> resume_sub_iteration;
  bool restarted = false;
  bool runtime_pending = false;
  bool active = false;
  Params::Json record = Params::Json::object();

 private:
  bool commit_and_restart(NonLinearPlace& placer, PlaceObj& model,
                          InflationS5B1& cooptimization,
                          const std::shared_ptr<EvalMetrics>& metric,
                          const PlacementCursor& cursor,
                          const PlacementCursor& next_resume_cursor,
                          bool use_restart_density_weight,
                          int64_t next_resume_sub_iteration);

  PlacementEngine& engine_;
  bool sync_from_idb_ = true;
  DirectBufferCommitCallback commit_callback_override_;
};

/// Return DirectBufferCommitSession when direct post-B1 ECC commit is active; nullptr otherwise.
std::unique_ptr<DirectBufferCommitSession> create_direct_commit_session(
    PlacementEngine& engine, bool sync_from_idb = true);

}  // namespace ecc_placeopt::flows
