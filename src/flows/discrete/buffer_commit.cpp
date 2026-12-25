#include <ecc_placeopt/runtime_profile.h>
// Port of dreamplace/flows/discrete/buffer_commit.py.

#include <ecc_placeopt/flows/discrete/buffer_commit.h>
#include <ecc_placeopt/flows/discrete/buffering_filter.h>
#include <ecc_placeopt/flows/discrete/sizing_filter.h>
#include <ecc_placeopt/flows/diff_sizing.h>
#include <ecc_placeopt/non_linear_place.h>
#include <ecc_placeopt/ops/buffer_insertion/segment_count_commit.h>
#include <ecc_placeopt/placer.h>

#include "PlaceoptSession.h"

#include <stdexcept>

namespace ecc_placeopt::flows {

using Json = Params::Json;

bool supports_direct_buffer_commit(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb) {
  if (!cfg.discrete.timing_buffering_direct_commit) return false;
  if (cfg.io.place_io_engine != PlaceIoEngine::Ecc) return false;
  if (!placedb.rawdb() || !placedb.timing) return false;
  return true;
}

Json commit_buffer_request_to_ecc(
    PlacementEngine& engine, InflationS5B1& cooptimization,
    const ops::BufferCommitRequest& request, const torch::Tensor* pos,
    bool sync_from_idb, const DirectBufferCommitCallback& callback) {
  ECC_PLACEOPT_PROFILE_SCOPE("commit.direct_buffer");
  auto& cfg = engine.cfg;
  auto& placedb = engine.placedb;
  Json sizing_sync = cooptimization.sync_native_sizing();
  if (sync_from_idb && pos && pos->defined()) {
    ops::write_back_movable_lpos(*pos, cfg, placedb);
  }

  Json commit_json, refresh_json;
  int64_t accepted = 0;
  if (callback) {
    Json res = callback(engine, request);
    accepted = res.value("accepted_count", static_cast<int64_t>(request.actions.size()));
    commit_json = res.value("commit", Json{{"status", "accepted"}, {"accepted_action_count", accepted}});
    refresh_json = res.value("refresh", Json{{"status", "ok"}, {"refresh_mode", "offline_callback"}});
  } else {
    TORCH_CHECK(sync_from_idb, "direct buffer commit requires live iDB or offline callback override");
    const auto result = ecc_placeopt_native::applyBufferActions(request.actions);
    Json rejected = Json::array();
    for (const auto& action : result.rejected_actions) {
      rejected.push_back({{"index", action.index}, {"reason", action.reason}});
    }
    accepted = static_cast<int64_t>(result.accepted_count);
    commit_json = {
        {"status", result.status},
        {"ok", result.ok},
        {"backend", "ecc"},
        {"commit_enabled", true},
        {"action_count", request.actions.size()},
        {"accepted_action_count", accepted},
        {"failed_count", result.failed_count},
        {"rejected_actions", rejected},
        {"requires_refresh", result.requires_refresh},
        {"message", result.message},
        {"committed_buffer_instance_names", result.committed_buffer_instance_names},
    };
    if (!result.ok || accepted != static_cast<int64_t>(request.actions.size()) || result.status != "accepted") {
      std::unordered_map<std::string, int> sim_net;
      int conflicts = 0;
      for (size_t idx = 0; idx < request.actions.size() && conflicts < 10; ++idx) {
        const auto& a = request.actions[idx];
        std::unordered_map<int, int> counts;
        for (const auto& p : a.load_pin_names) {
          auto it = sim_net.find(p);
          counts[it == sim_net.end() ? -1 : it->second]++;
        }
        if (counts.size() > 1) {
          std::clog << "[buffer_commit_conflict] idx=" << idx << " net=" << a.net_name
                    << " depth=" << a.segment_tree_depth << " n_loads=" << a.load_pin_names.size()
                    << " parent=" << a.segment_parent_node_id << " child=" << a.segment_child_node_id
                    << " ratio=" << a.segment_split_ratio << " groups={";
          for (const auto& [src, cnt] : counts) {
            std::clog << src << ":" << cnt << " ";
            if (src >= 0 && static_cast<size_t>(src) < request.actions.size()) {
              const auto& pa = request.actions[static_cast<size_t>(src)];
              std::clog << "(d=" << pa.segment_tree_depth << ",nl=" << pa.load_pin_names.size()
                        << ",p=" << pa.segment_parent_node_id << ",c=" << pa.segment_child_node_id
                        << ",r=" << pa.segment_split_ratio << ") ";
            }
          }
          std::clog << "}\n";
          ++conflicts;
        }
        for (const auto& p : a.load_pin_names) sim_net[p] = static_cast<int>(idx);
      }
      throw std::runtime_error("Direct post-B1 buffer commit failed: " + commit_json.dump());
    }
    const bool fillers_enabled = cfg.geometry.enable_fillers;
    cfg.geometry.enable_fillers = false;
    refresh_json = refresh_from_ecc_backend(
        engine, sizing_sync.value("accepted_count", 0) > 0, accepted > 0);
    cfg.geometry.enable_fillers = fillers_enabled;
    if (refresh_json.value("status", "") != "ok") {
      throw std::runtime_error("Direct post-B1 carrier refresh failed: " + refresh_json.dump());
    }
  }

  cooptimization.committed_buffer_count += accepted;
  if (commit_json.contains("committed_buffer_instance_names")
      && commit_json["committed_buffer_instance_names"].is_array()) {
    for (const auto& name : commit_json["committed_buffer_instance_names"]) {
      cooptimization.committed_buffer_records.push_back(
          {{"inserted_buffer_name", name}, {"accepted", true}});
    }
  }
  cooptimization.owner().incremental_sizing_cache().valid = false;
  cooptimization.owner().incremental_sizing_cache().engine.reset();

  return {
      {"status", "committed"},
      {"accepted_count", accepted},
      {"cumulative_committed_count", cooptimization.committed_buffer_count},
      {"sizing", sizing_sync},
      {"commit", commit_json},
      {"refresh", refresh_json},
  };
}

DirectBufferCommitSession::DirectBufferCommitSession(PlacementEngine& engine, bool sync_from_idb)
    : engine_(engine), sync_from_idb_(sync_from_idb) {
  record = {
      {"artifact", "direct_buffer_commit"},
      {"status", "placement_running"},
      {"window_commits", Json::array()},
  };
}

void DirectBufferCommitSession::runtime_ready(
    NonLinearPlace& placer, InflationS5B1* cooptimization,
    ops::routability::RoutabilityController& controller) {
  if (cooptimization) cooptimization->direct_commit_enabled = true;
  if (!runtime_pending) return;
  schedule.restore(cooptimization, controller);
  schedule.restore_inflated_geometry(placer, engine_.placedb, cooptimization);
  runtime_pending = false;
  record["status"] = "placement_continuing";
}

bool DirectBufferCommitSession::commit_and_restart(
    NonLinearPlace& placer, PlaceObj& model, InflationS5B1& cooptimization,
    const std::shared_ptr<EvalMetrics>& metric, const PlacementCursor& cursor,
    const PlacementCursor& next_resume_cursor, bool use_restart_density_weight,
    int64_t next_resume_sub_iteration) {
  auto request = cooptimization.consume_pending_window_commit_request();
  if (!request) return false;

  auto& placedb = engine_.placedb;
  const auto old_seed = capture_fillers(placedb, placer.pos);
  std::optional<MacroPlaceDB::WarmScheduleState> warm;
  if (!use_restart_density_weight) {
    warm = capture_warm_schedule_state(&model);
  }

  const Json commit_summary = commit_buffer_request_to_ecc(
      engine_, cooptimization, *request, &placer.pos, sync_from_idb_, commit_callback_override_);
  if (cooptimization.summaries.is_array() && !cooptimization.summaries.empty()) {
    cooptimization.summaries.back()["direct_buffer_commit"] = commit_summary;
    cooptimization.flush_summaries();
  }

  schedule.capture(placer, &model, cursor.stage, /*consume_inflation_window=*/false,
                   std::nullopt, nullptr, &cursor, metric);
  schedule.use_restart_density_weight = use_restart_density_weight;

  placedb.pending_continuation_seed = committed_seed(placedb, old_seed);
  placedb.pending_warm_schedule_state = std::move(warm);
  placedb.cooptimization_geometry = nullptr;
  resume_cursor = next_resume_cursor;
  resume_sub_iteration = next_resume_sub_iteration;
  restarted = true;
  runtime_pending = true;
  active = true;
  record["window_commits"].push_back({
      {"stage", cursor.stage},
      {"raw_iteration", cursor.raw_iteration},
      {"accepted_count", commit_summary.value("accepted_count", int64_t{0})},
      {"cumulative_committed_count", commit_summary.value("cumulative_committed_count", int64_t{0})},
  });
  return true;
}

bool DirectBufferCommitSession::after_timing_window_step(
    NonLinearPlace& placer, PlaceObj& model, InflationS5B1* cooptimization,
    const std::shared_ptr<EvalMetrics>& metric, const PlacementCursor& cursor) {
  if (!cooptimization) return false;
  return commit_and_restart(
      placer, model, *cooptimization, metric, cursor, cursor, false, model.Lsub_iteration);
}

bool DirectBufferCommitSession::after_inflation_window(
    NonLinearPlace& placer, PlaceObj& model, InflationS5B1* cooptimization,
    const std::shared_ptr<EvalMetrics>& metric, const PlacementCursor& cursor,
    bool adjust_area_flag) {
  if (!cooptimization) return false;
  const PlacementCursor next_cursor = cursor.after_step(
      model.Lgamma_iteration, model.Llambda_density_weight_iteration, model.Lsub_iteration);
  const int64_t sub_iter = adjust_area_flag ? model.routability_Lsub_iteration : model.Lsub_iteration;
  return commit_and_restart(
      placer, model, *cooptimization, metric, cursor, next_cursor, adjust_area_flag, sub_iter);
}

Json DirectBufferCommitSession::placement_finished() {
  record["status"] = "completed";
  return record;
}

Json DirectBufferCommitSession::finish_terminal(const std::function<Json()>& fn) {
  return fn();
}

void DirectBufferCommitSession::fail(const std::string& error_message) {
  record["status"] = "failed";
  record["error"] = error_message;
}

std::unique_ptr<DirectBufferCommitSession> create_direct_commit_session(
    PlacementEngine& engine, bool sync_from_idb) {
  const auto& cfg = engine.cfg;
  const bool buffering_active =
      (cfg.discrete.timing_opt_enabled && cfg.discrete.timing_opt_buffering_enabled)
      || (cfg.discrete.joint_quality_profile == "discrete_alternating_sizing_buffering_v1");
  if (buffering_active && supports_direct_buffer_commit(cfg, engine.placedb)) {
    return std::make_unique<DirectBufferCommitSession>(engine, sync_from_idb);
  }
  return nullptr;
}

}  // namespace ecc_placeopt::flows
