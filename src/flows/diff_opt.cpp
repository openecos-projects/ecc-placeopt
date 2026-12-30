#include <ecc_placeopt/runtime_profile.h>
// Native placement-parasitic diff_opt owner (P7.4).
//
// The virtual candidate state is owned by CandidateBufferRunner.  This file
// only orchestrates the ordered phases and the explicit ECC-Tools mutation /
// rebuild / terminal evaluation boundaries.

#include <ecc_placeopt/flows/diff_opt.h>

#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/flows/candidate_buffering.h>
#include <ecc_placeopt/flows/diff_sizing.h>
#include <ecc_placeopt/flows/discrete/buffer_commit.h>
#include <ecc_placeopt/flows/discrete_timing_owner.h>
#include <ecc_placeopt/ops/buffer_insertion/buffer_commit.h>
#include <ecc_placeopt/ops/steiner_topo/steiner_topo.h>
#include <ecc_placeopt/placer.h>
#include <ecc_placeopt/timing_model.h>

#include "PlaceoptSession.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ecc_placeopt::flows {

using Json = Params::Json;

namespace {

using DiffPhase = DiffOptPhaseConfig;

std::vector<DiffPhase> resolve_phases(const PlaceOptConfig& cfg, std::string& mode) {
  mode = cfg.discrete.diff_optimization_mode;
  if (mode != "sizing" && mode != "buffering" && mode != "joint") {
    throw std::invalid_argument("unsupported diff_optimization_mode: " + mode);
  }
  std::vector<DiffPhase> phases;
  if (!cfg.discrete.diff_optimization_flows) {
    if (mode == "sizing") phases.push_back({"sz", 50});
    if (mode == "buffering") phases.push_back({"bf", 10});
    if (mode == "joint") {
      phases.push_back({"sz", 5});
      phases.push_back({"bf", 1});
    }
  } else {
    if (cfg.discrete.diff_optimization_flows->empty()) {
      throw std::invalid_argument("diff_optimization_flows must be a non-empty list");
    }
    phases = *cfg.discrete.diff_optimization_flows;
  }
  for (const auto& phase : phases) {
    if (mode == "sizing" && phase.action != "sz") {
      throw std::invalid_argument("diff_optimization_mode=sizing only permits sz phases");
    }
    if (mode == "buffering" && phase.action != "bf") {
      throw std::invalid_argument("diff_optimization_mode=buffering only permits bf phases");
    }
  }
  return phases;
}

std::vector<int64_t> tensor_i64(const torch::Tensor& value) {
  if (!value.defined()) return {};
  const auto cpu = value.detach().to(torch::kCPU, torch::kLong).contiguous();
  const auto* begin = cpu.data_ptr<int64_t>();
  return {begin, begin + cpu.numel()};
}

std::vector<double> tensor_f64(const torch::Tensor& value) {
  if (!value.defined()) return {};
  const auto cpu = value.detach().to(torch::kCPU, torch::kDouble).contiguous();
  const auto* begin = cpu.data_ptr<double>();
  return {begin, begin + cpu.numel()};
}

Json snapshot_json(const ops::CandidateObjectiveSnapshot& snapshot) {
  auto optional = [](double value) -> Json {
    return std::isfinite(value) ? Json(value) : Json(nullptr);
  };
  return {{"loss", snapshot.loss.defined() ? Json(snapshot.loss.detach().item<double>()) : Json(nullptr)},
          {"restore_score", optional(snapshot.restore_score)}, {"wns", optional(snapshot.wns)},
          {"tns", optional(snapshot.tns)}, {"slew_violation", optional(snapshot.slew_violation)},
          {"cap_violation", optional(snapshot.cap_violation)}};
}

Json candidate_phase_json(const ops::CandidateBufferRunResult& result) {
  Json rounds = Json::array();
  for (const auto& round : result.rounds) {
    const auto& transition = round.transition;
    Json selected_raw_grad_vectors = Json::array();
    if (round.raw_grad.defined() && transition.selected_candidate_indices.defined()) {
      const auto selected = round.raw_grad.index_select(
          0, transition.selected_candidate_indices.to(round.raw_grad.device(), torch::kLong));
      const auto selected_cpu = selected.detach().to(torch::kCPU, torch::kDouble).contiguous();
      const auto* values = selected_cpu.data_ptr<double>();
      for (int64_t row = 0; row < selected_cpu.size(0); ++row) {
        Json vector = Json::array();
        for (int64_t type = 0; type < selected_cpu.size(1); ++type) {
          vector.push_back(values[row * selected_cpu.size(1) + type]);
        }
        selected_raw_grad_vectors.push_back(std::move(vector));
      }
    }
    rounds.push_back({
        {"round", round.round},
        {"snapshot", snapshot_json(round.snapshot)},
        {"activation_count", round.activation_before.detach().sum().item<int64_t>()},
        {"selected_candidate_indices", tensor_i64(transition.selected_candidate_indices)},
        {"selected_candidate_ids", tensor_i64(transition.selected_candidate_ids)},
        {"selected_drive_type_ids", tensor_i64(transition.selected_drive_type_ids)},
        {"selected_net_indices", tensor_i64(transition.selected_net_indices)},
        {"selected_raw_grads", tensor_f64(transition.selected_raw_grads)},
        {"selected_raw_grad_vectors", selected_raw_grad_vectors},
        {"selected_predicted_improvements", tensor_f64(transition.selected_predicted_improvements)},
        {"affected_net_count", transition.affected_net_count},
        {"eligible_net_count", transition.eligible_net_count},
        {"prefix_size", transition.prefix_size},
        {"positive_prefix_count", transition.positive_prefix_count},
        {"accepted_count", transition.accepted_count()},
        {"objective_forward_ms", round.objective_forward_ms},
        {"objective_grad_ms", round.objective_grad_ms},
        {"scheduler_wall_ms", round.scheduler_wall_ms},
    });
  }
  return {{"rounds", rounds}, {"iterations", result.iterations}, {"best_round", result.best_round},
          {"terminal_reason", result.terminal_reason}, {"restore_needed", result.restore_needed},
          {"best_snapshot", snapshot_json(result.best_snapshot)},
          {"terminal_snapshot", snapshot_json(result.terminal)},
          {"runtime", {{"terminal_forward_ms", result.terminal_forward_ms},
                        {"restored_forward_ms", result.restored_forward_ms},
                        {"total_ms", result.runtime_ms}}}};
}

Json buffer_summary_json(const python_interface::BufferSummary& summary) {
  Json rejected = Json::array();
  for (const auto& item : summary.rejected_actions) {
    rejected.push_back({{"index", item.index}, {"reason", item.reason}});
  }
  return {{"status", summary.status}, {"ok", summary.ok}, {"accepted_count", summary.accepted_count},
          {"failed_count", summary.failed_count},
          {"committed_buffer_instance_names", summary.committed_buffer_instance_names},
          {"committed_downstream_net_names", summary.committed_downstream_net_names},
          {"moved_load_pin_names", summary.moved_load_pin_names}, {"rejected_actions", rejected},
          {"topology_mutated", summary.topology_mutated}, {"requires_refresh", summary.requires_refresh},
          {"message", summary.message}};
}

Json request_summary(const ops::BufferCommitRequest& request) {
  Json actions = Json::array();
  for (const auto& action : request.actions) {
    actions.push_back({{"action_kind", action.action_kind}, {"net_name", action.net_name},
                       {"driver_pin_name", action.driver_pin_name}, {"load_pin_names", action.load_pin_names},
                       {"buffer_master_name", action.buffer_master_name},
                       {"x", action.x ? Json(*action.x) : Json(nullptr)},
                       {"y", action.y ? Json(*action.y) : Json(nullptr)},
                       {"segment_tree_depth", action.segment_tree_depth},
                       {"segment_parent_node_id", action.segment_parent_node_id},
                       {"segment_child_node_id", action.segment_child_node_id},
                       {"segment_split_ratio", action.segment_split_ratio}});
  }
  return {{"version", request.version}, {"mode", request.mode}, {"iteration", request.iteration},
          {"reason", request.reason}, {"commit_enabled", request.commit_enabled},
          {"action_count", request.actions.size()}, {"action_digest", request.action_digest}, {"actions", actions}};
}

void write_json(const std::filesystem::path& path, const Json& payload) {
  if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
  std::ofstream stream(path);
  stream.exceptions(std::ios::failbit | std::ios::badbit);
  stream << payload.dump(2) << '\n';
}

void validate_input(const PlaceOptConfig& cfg, const MacroPlaceDB& placedb) {
  if (cfg.io.place_io_engine != PlaceIoEngine::Ecc) {
    throw std::invalid_argument("diff_opt requires place_io_engine=ecc");
  }
  if (!cfg.timing.with_sta) throw std::invalid_argument("diff_opt requires with_sta=1");
  if (cfg.timing.timing_rc_mode != TimingRcMode::Placement) {
    throw std::invalid_argument("diff_opt requires timing_rc_mode=placement");
  }
  if (cfg.gp.stages.empty()) throw std::invalid_argument("diff_opt requires global_place_stages");
  for (const auto& stage : cfg.gp.stages) {
    if (stage.iteration != 0) {
      throw std::invalid_argument("diff_opt requires zero GP iterations");
    }
  }
  const double die_span = std::max({placedb.width(), placedb.height(), 1.0});
  const double limit = std::max(1.0e6, 100.0 * die_span);
  auto check = [&](const std::vector<float>& values, const char* axis) {
    double maximum = 0.0;
    for (const auto value : values) {
      if (!std::isfinite(value) || std::abs(static_cast<double>(value)) > limit) {
        maximum = std::max(maximum, std::abs(static_cast<double>(value)));
      }
    }
    if (maximum != 0.0) {
      throw std::invalid_argument(std::string("diff_opt requires a placed input DEF with finite ") + axis
                                  + " coordinates; max_abs=" + std::to_string(maximum)
                                  + " limit=" + std::to_string(limit));
    }
  };
  check(placedb.node_x, "x");
  check(placedb.node_y, "y");
}

/// Build the standalone placement timing model without running a 0-iter GP loop.
void build_zero_iteration_model(PlacementEngine& engine) {
  ECC_PLACEOPT_PROFILE_SCOPE("model.build");
  engine.timing_model = std::make_unique<TimingModel>(engine.cfg, engine.placedb);
  if (!engine.timing_model || !engine.timing_model->model) {
    throw std::runtime_error("diff_opt did not construct a placement timing model");
  }
}

struct CoefficientsLease {
  PlaceObj& model;
  double wns, tns, slew, cap, balance;
  std::optional<std::pair<double, double>> hold;
  CoefficientsLease(PlaceObj& model_, const DiffPhase& phase) : model(model_), wns(model_.timing_wns_coeff),
      tns(model_.timing_tns_coeff), slew(model_.timing_slew_weight), cap(model_.timing_cap_weight),
      balance(model_.timing_grad_balance_weight) {
    model.timing_wns_coeff = phase.wns;
    model.timing_tns_coeff = phase.tns;
    model.timing_slew_weight = phase.slew;
    model.timing_cap_weight = phase.cap;
    model.timing_grad_balance_weight = 1.0;
    if (model.hold_objective) {
      hold = std::make_pair(model.hold_objective->wns, model.hold_objective->tns);
      model.hold_objective->wns = phase.hold_wns;
      model.hold_objective->tns = phase.hold_tns;
    } else if (phase.hold_wns != 0.0 || phase.hold_tns != 0.0) {
      throw std::invalid_argument("nonzero diff_opt hold weights require timing_hold_enabled");
    }
  }
  ~CoefficientsLease() {
    model.timing_wns_coeff = wns;
    model.timing_tns_coeff = tns;
    model.timing_slew_weight = slew;
    model.timing_cap_weight = cap;
    model.timing_grad_balance_weight = balance;
    if (hold && model.hold_objective) {
      model.hold_objective->wns = hold->first;
      model.hold_objective->tns = hold->second;
    }
  }
};

ops::CandidateBufferRunner::Objective make_candidate_objective(PlaceObj& model, const torch::Tensor& pos) {
  return [&model, pos]() {
    const auto metrics = model.timing_obj(pos.detach(), std::string("lut_only"));
    const auto loss = model.timing_loss(metrics);
    TORCH_CHECK(torch::isfinite(loss).item<bool>(), "diff_opt candidate loss is non-finite");
    const auto& timing = model.op_collections().timing_propagation_op;
    ops::CandidateObjectiveSnapshot snapshot;
    snapshot.loss = loss;
    snapshot.restore_score = loss.detach().item<double>();
    snapshot.wns = metrics.wns.detach().item<double>();
    snapshot.tns = metrics.tns.detach().item<double>();
    std::tie(snapshot.slew_violation, snapshot.cap_violation) = candidate_objective_electrical_metrics(
        model.last_timing_objective_terms,
        timing ? timing->last_total_slew_violation : std::nullopt,
        timing ? timing->last_total_cap_violation : std::nullopt);
    return snapshot;
  };
}

void reinstall_after_sizing(std::unique_ptr<CandidateBufferRuntime>& runtime, PlaceObj& model,
                            const python_interface::PlaceDBTiming& timing, const std::filesystem::path& table) {
  TORCH_CHECK(runtime, "diff_opt sizing refresh has no candidate runtime");
  refresh_candidate_buffer_runtime(*runtime, model, timing, table);
}

}  // namespace

Params::Json run_diff_opt(PlacementEngine& engine) {
  ECC_PLACEOPT_PROFILE_SCOPE("diff_opt");
  using Clock = std::chrono::steady_clock;
  const auto flow_started = Clock::now();
  auto stage_started = flow_started;
  Json runtime_profile = Json::object();
  const auto checkpoint = [&](const char* name) {
    const auto now = Clock::now();
    runtime_profile[name] = std::chrono::duration<double, std::milli>(now - stage_started).count();
    stage_started = now;
  };
  auto& cfg = engine.cfg;
  std::string mode;
  const auto phases = resolve_phases(cfg, mode);
  read_rawdb(cfg, engine.rawdb, engine.rawdb_timing);
  checkpoint("read_database_and_sta_ms");
  engine.placedb.init_db(cfg, engine.rawdb, engine.rawdb_timing ? &*engine.rawdb_timing : nullptr);
  validate_input(cfg, engine.placedb);
  checkpoint("initialize_placedb_ms");

  build_zero_iteration_model(engine);
  checkpoint("build_timing_model_ms");
  std::clog << "diff_opt: zero_iteration_model_ready\n";
  auto& timing_model = *engine.timing_model;
  auto& model = *timing_model.model;
  auto& pos = timing_model.pos;
  {
    torch::NoGradGuard guard;
    timing_model.refresh_topology(engine.placedb);
    auto& topology = *timing_model.op_collections.steiner_topo_op;
    if (!topology.topology_frozen()) topology.freeze_topology();
  }

  checkpoint("refresh_and_freeze_topology_ms");
  const auto table = std::filesystem::path(cfg.discrete.buffering_candidate_drive_strength_table);
  if (table.empty()) throw std::invalid_argument("diff_opt requires buffering_candidate_drive_strength_table");
  if (!engine.rawdb_timing) throw std::runtime_error("diff_opt requires a timing export");
  std::clog << "diff_opt: install_candidate_runtime_begin\n";
  auto runtime = std::make_unique<CandidateBufferRuntime>(
      install_candidate_buffer_runtime(model, *engine.rawdb_timing, table));
  std::clog << "diff_opt: install_candidate_runtime_done candidates="
            << runtime->candidates.candidates.size() << " nets=" << runtime->candidates.nets.size() << "\n";
  const bool has_sizing = std::any_of(phases.begin(), phases.end(), [](const DiffPhase& phase) { return phase.action == "sz"; });
  std::unique_ptr<DiscreteTimingOwner> sizing_owner;
  if (has_sizing) sizing_owner = std::make_unique<DiscreteTimingOwner>(
      cfg, engine.placedb, *timing_model.data_collections, timing_model.op_collections);
  checkpoint("prepare_candidate_runtime_ms");

  Json phase_records = Json::array();
  const auto started = std::chrono::steady_clock::now();
  const auto result_dir = std::filesystem::path(cfg.io.result_dir.empty() ? "." : cfg.io.result_dir);
  const double selection = cfg.discrete.diff_buffering_selection_fraction;
  if (!std::isfinite(selection) || selection <= 0.0 || selection > 1.0) {
    throw std::invalid_argument("diff_opt buffering selection fraction must be in (0, 1]");
  }

  for (std::size_t phase_index = 0; phase_index < phases.size(); ++phase_index) {
    const auto& phase = phases[phase_index];
    CoefficientsLease coefficients(model, phase);
    const auto phase_started = std::chrono::steady_clock::now();
    Json record{{"phase_index", phase_index + 1}, {"action", phase.action}, {"steps", phase.steps},
                {"coefficients", {{"wns", phase.wns}, {"tns", phase.tns}, {"slew", phase.slew}, {"cap", phase.cap},
                                    {"hold_wns", phase.hold_wns}, {"hold_tns", phase.hold_tns}}}};
    if (phase.action == "bf") {
      if (!runtime->runner) activate_candidate_buffer_runtime(*runtime, model);
      std::clog << "diff_opt: phase " << (phase_index + 1) << " bf begin\n";
      const auto run = runtime->runner->run(phase.steps, selection, make_candidate_objective(model, pos));
      std::clog << "diff_opt: phase " << (phase_index + 1) << " bf done\n";
      record["buffering"] = candidate_phase_json(run);
      record["accepted_count"] = run.rounds.empty() ? 0 : run.rounds.back().transition.accepted_count();
    } else {
      if (!runtime->provider) {
        // Python's first prepare(active_only=true) creates a fresh lane with
        // timing_active_only=false. Even zero activation retains candidate
        // split-point RC. Later sizing phases reuse the accepted-net view.
        activate_candidate_buffer_runtime(*runtime, model);
        runtime->provider->set_timing_active_only(false);
      }
      std::clog << "diff_opt: phase " << (phase_index + 1) << " sz begin\n";
      TORCH_CHECK(sizing_owner, "diff_opt sizing phase has no sizing owner");
      const int64_t previous_rounds = cfg.discrete.timing_opt_sizing_rounds;
      const double previous_budget = cfg.discrete.discrete_gradient_topk_shared_budget_percent;
      cfg.discrete.timing_opt_sizing_rounds = phase.steps;
      cfg.discrete.discrete_gradient_topk_shared_budget_percent = 1.0;
      Json sizing;
      {
        ElectricalWindow window(cfg, *timing_model.data_collections);
        ops::SizingWindowGeometry geometry(*timing_model.data_collections, engine.placedb, pos);
        sizing = sizing_owner->run_sizing(model, pos, geometry, sizing_owner->capacity, std::nullopt);
      }
      sizing_owner->publish_geometry(model);
      cfg.discrete.timing_opt_sizing_rounds = previous_rounds;
      cfg.discrete.discrete_gradient_topk_shared_budget_percent = previous_budget;
      reinstall_after_sizing(runtime, model, *engine.rawdb_timing, table);
      std::clog << "diff_opt: phase " << (phase_index + 1) << " sz done\n";
      record["sizing"] = sizing;
    }
    record["runtime_ms"] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - phase_started).count();
    phase_records.push_back(std::move(record));
  }
  checkpoint("phases_ms");

  Json sizing_commit = Json{{"ok", true}, {"accepted_count", 0}, {"requested_count", 0}};
  if (sizing_owner) sizing_commit = sizing_owner->sync_native_sizing();
  checkpoint("sizing_commit_ms");

  const auto candidate_ids = torch::arange(static_cast<int64_t>(runtime->candidates.candidates.size()), torch::kLong);
  auto request = ops::build_buffer_commit_request(runtime->candidates, runtime->state, runtime->drive_library,
                                                  candidate_ids, engine.rawdb.pin_names, 0,
                                                  "diff_opt_final_commit", true);
  Json commit_request = request_summary(request);
  if (const auto& path = runtime_env().diff_opt_terminal_trace_json; !path.empty()) {
    const auto values = [](const torch::Tensor& tensor) {
      auto cpu = tensor.detach().to(torch::kCPU, torch::kFloat64).contiguous();
      return std::vector<double>(cpu.data_ptr<double>(), cpu.data_ptr<double>() + cpu.numel());
    };
    const auto& data = *timing_model.data_collections;
    write_json(path, {{"position", values(pos)}, {"node_size_x", values(data.geom.node_size_x)},
        {"node_size_y", values(data.geom.node_size_y)}, {"request", commit_request}});
  }
  Json buffer_commit = {{"status", "skipped"}, {"ok", true}, {"accepted_count", 0}, {"failed_count", 0},
                        {"reason", "no_buffer_actions"}};
  bool buffer_mutated = false;
  checkpoint("project_actions_ms");
  if (!request.actions.empty()) {
    ECC_PLACEOPT_PROFILE_SCOPE("commit.buffer");
    const auto summary = ecc_placeopt_native::applyBufferActions(request.actions);
    buffer_commit = normalize_buffer_commit_summary(buffer_summary_json(summary));
    if (!is_complete_buffer_summary(summary, request.actions.size()) ||
        !is_complete_buffer_commit(buffer_commit, static_cast<int64_t>(request.actions.size()))) {
      if (summary.requires_refresh || summary.topology_mutated) {
        try {
          buffer_commit["dirty_recovery_refresh"] = refresh_from_ecc_backend(
              engine, sizing_commit.value("accepted_count", 0) > 0, /*buffer_mutated=*/true);
        } catch (const std::exception& e) {
          buffer_commit["dirty_recovery_refresh"] = {{"status", "failed"}, {"error", e.what()}};
        }
      }
      throw std::runtime_error("diff_opt native buffer transaction failed: " + buffer_commit.dump());
    }
    buffer_mutated = summary.accepted_count != 0;
  }
  checkpoint("physical_buffer_commit_ms");

  const auto refresh = refresh_from_ecc_backend(engine, sizing_commit.value("accepted_count", 0) > 0,
                                                buffer_mutated);
  checkpoint("full_rebuild_ms");
  const auto terminal = terminal_legalize_and_measure(engine, cfg);
  checkpoint("terminal_legalize_sta_ms");
  runtime_profile["total_ms"] = std::chrono::duration<double, std::milli>(Clock::now() - flow_started).count();
  Json summary{{"artifact", "diff_opt"}, {"artifact_version", 1}, {"status", "ok"}, {"mode", mode},
               {"parasitic_source", "placement"}, {"phase_count", phase_records.size()}, {"phases", phase_records},
               {"sizing_commit", sizing_commit}, {"terminal_request", commit_request}, {"buffer_commit", buffer_commit},
               {"refresh", refresh}, {"terminal_timing", terminal}, {"runtime_profile", runtime_profile},
               {"runtime_ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count()}};
  write_json(result_dir / "diff_opt_flow_summary.json", summary);
  return summary;
}

}  // namespace ecc_placeopt::flows
