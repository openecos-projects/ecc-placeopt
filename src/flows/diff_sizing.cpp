#include <ecc_placeopt/runtime_profile.h>
// flows/diff_sizing.py (run_diff_sizing, DiffSizingController.run,
// _build_timing_model, _legalize_and_measure, _write_summary) with
// diff_sizing_spec.py, the ECC RefreshController.refresh /
// macroPlaceDB.refresh_from_ecc_backend boundary and NonLinearPlace.run_sta_only
// (metric record and the STA-only summary artifact). Placement or frozen GR RC.

#include <ecc_placeopt/flows/diff_sizing.h>
#include <ecc_placeopt/flows/gr_sizing.h>
#include <ecc_placeopt/flows/discrete_timing_owner.h>
#include <ecc_placeopt/legalizer.h>
#include <ecc_placeopt/ops/legality_check/legality_check.h>
#include <ecc_placeopt/placer.h>
#include <ecc_placeopt/timing_model.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace ecc_placeopt::flows {

using Json = Params::Json;

namespace {

double elapsed_ms(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void write_json(const std::filesystem::path& path, const Json& payload) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream stream(path);
  stream.exceptions(std::ios::failbit | std::ios::badbit);
  stream << payload.dump(2) << "\n";
}

/// _build_timing_model: construct the standalone LUT timing model without
/// mutating GP config or entering NonLinearPlace.
TimingModel& build_timing_model(PlacementEngine& engine) {
  ECC_PLACEOPT_PROFILE_SCOPE("model.build");
  TimingModel::Options options;
  options.surrogate_override = SurrogateMode::LutOnly;
  options.refresh_topology = !engine.placedb.gr_sizing;
  engine.timing_model = std::make_unique<TimingModel>(engine.cfg, engine.placedb, options);
  if (!engine.timing_model->model) throw std::runtime_error("diff_sizing did not construct a timing model");
  return *engine.timing_model;
}

}  // namespace

/// physical_mutation ECCBufferMutationBackend.refresh ->
/// macroPlaceDB.refresh_from_ecc_backend -> RefreshController.refresh
Json refresh_from_ecc_backend(PlacementEngine& engine, bool sizing_promoted, bool buffer_commit_promoted) {
  auto& cfg = engine.cfg;
  if (!buffer_commit_promoted && engine.placedb.can_refresh_sizing_masters_in_place(cfg)) {
    ECC_PLACEOPT_PROFILE_SCOPE("database.refresh_master_only");
    ecc_placeopt_native::syncPlacementFromIdb(engine.rawdb);
    auto rebuild = engine.placedb.refresh_sizing_masters_in_place(cfg, engine.rawdb);
    Json counts = {{"nodes", engine.rawdb.num_nodes},
                   {"pins", engine.rawdb.pin_names.size()},
                   {"nets", engine.rawdb.net_names.size()}};
    Json caps = {{"backend", "ecc"}, {"has_sta", true}, {"supports_sta_pydb", true}, {"has_libcell_timing", true},
                 {"has_diff_sizing_metadata", true}, {"has_buffer_optimizer_metadata", true}, {"has_diff_optimizer_metadata", true},
                 {"supports_apply_placement", true}, {"supports_apply_sizing", sizing_promoted},
                 {"supports_buffer_commit", false}, {"supports_committed_refresh", false},
                 {"supports_tcl_save", true}, {"coordinate_source", "ecc_idb"},
                 {"sta_reference_role", "native_current_main"},
                 {"parasitics_initialization", "master_only_incremental"},
                 {"sta_state_status", "native_master_only_refreshed"}};
    ++engine.refresh_generation;
    const int64_t schema_version = engine.rawdb_timing ? engine.rawdb_timing->timing_schema_version : 0;
    return {{"status", "ok"}, {"mode", "model_only"}, {"rcx", {{"status", "skipped"}, {"reason", "no_rcx_config"}}},
            {"refresh_mode", "master_only_incremental"}, {"rebuild_mode", "master_only_incremental"},
            {"generation", engine.refresh_generation}, {"pydb_replaced", false},
            {"timing_schema_version", schema_version}, {"backend_capabilities", caps},
            {"pydb_counts", counts}, {"rebuild", rebuild}, {"macro_pydb_replaced", false}};
  }

  // Full native iDM/iSTA refresh (retired legacy rebuffer carrier shortcut).

  ECC_PLACEOPT_PROFILE_SCOPE("database.refresh_rebuild");
  const auto summary_native = start_place_timing(cfg);
  const bool model_only = summary_native.mode == "model_only";
  python_interface::PlaceDBOptions options;
  options.with_sta = true;
  engine.rawdb = ecc_placeopt_native::buildPlaceDB(options);
  engine.rawdb_timing = ecc_placeopt_native::buildPlaceDBTiming(
      engine.rawdb, model_only, cfg.timing.timing_hold_enabled);
  auto rebuild = engine.placedb.rebuild(cfg, engine.rawdb, &*engine.rawdb_timing);
  // The pydb counts of the refreshed export (PlaceDB node/pin/net names).
  Json counts = {{"nodes", engine.rawdb.num_nodes}, {"pins", engine.rawdb.pin_names.size()}, {"nets", engine.rawdb.net_names.size()}};
  Json caps = {{"backend", "ecc"}, {"has_sta", true}, {"supports_sta_pydb", true}, {"has_libcell_timing", true},
               {"has_diff_sizing_metadata", true}, {"has_buffer_optimizer_metadata", true}, {"has_diff_optimizer_metadata", true},
               {"supports_apply_placement", true}, {"supports_apply_sizing", sizing_promoted},
               {"supports_buffer_commit", buffer_commit_promoted},
               // RCX is not migrated, so a refresh never has fresh RC.
               {"supports_committed_refresh", false}, {"supports_tcl_save", true}, {"coordinate_source", "ecc_idb"},
               {"sta_reference_role", "native_current_main"}, {"parasitics_initialization", summary_native.parasitics_initialization},
               {"sta_state_status", "native_rebuilt_without_fresh_rc"}};
  ++engine.refresh_generation;
  return {{"status", "ok"}, {"mode", summary_native.mode}, {"lib_count", summary_native.lib_count},
          {"sdc_path", summary_native.sdc_path}, {"spef_path", summary_native.spef_path},
          {"parasitics_initialization", summary_native.parasitics_initialization},
          {"rcx", {{"status", "skipped"}, {"reason", "no_rcx_config"}}}, {"refresh_mode", "full_rebuild"},
          {"rebuild_mode", "full_rebuild"}, {"generation", engine.refresh_generation}, {"pydb_replaced", true},
          {"timing_schema_version", engine.rawdb_timing->timing_schema_version}, {"backend_capabilities", caps},
          {"pydb_counts", counts}, {"rebuild", rebuild}, {"macro_pydb_replaced", true}};
}

namespace {

/// _legalize_and_measure: legalize the committed masters, then STA-only timing.
Json terminal_legalize_and_measure_impl(PlacementEngine& engine, const PlaceOptConfig& cfg, TerminalTimingMode mode) {
  ECC_PLACEOPT_PROFILE_SCOPE("terminal.legalize_and_measure");
  PlaceOptConfig terminal = cfg;
  terminal.gp.flow_kind = flows::FlowKind::PLACEMENT;
  terminal.gp.global_place_flag = false;
  terminal.gp.legalize_flag = true;
  terminal.gp.detailed_place_flag = false;
  // diff_sizing preserves its sizing/surrogate and aggregation settings.
  // finalize_diff_buffering retains sizing/projection policy after commit.
  terminal.timing.differentiable_timing_obj = false;
  terminal.timing.diff_timing_driven_placement = false;
  terminal.discrete.timing_opt_enabled = false;
  terminal.discrete.timing_action_gradient_mode = ActionGradientMode::Off;
  if (mode == TerminalTimingMode::Buffering) {
    terminal.discrete.enable_relaxed_buffer_timing = false;
    terminal.discrete.buffering_continuous_relaxed_optimization = false;
    terminal.timing.timing_aggregation_mode = AggregationMode::Hard;
  } else {
    terminal.timing.timing_surrogate_mode = SurrogateMode::LutOnly;
  }
  terminal.io.result_dir = (std::filesystem::path(cfg.io.result_dir) / "terminal").string();
  std::filesystem::create_directories(terminal.io.result_dir);
  engine.placedb.cooptimization_geometry = nullptr;
  PlacementLegalizer legalizer(terminal, engine.placedb);
  legalizer.stage_hook = engine.stage_hook;
  const bool preserve_routed_placement = mode == TerminalTimingMode::Sizing
                                         && cfg.timing.timing_rc_mode == TimingRcMode::Spef
                                         && legalizer.check_legality();
  if (preserve_routed_placement) {
    engine.rsmt = -1.0;
    engine.hpwl = legalizer.compute_hpwl();
  } else {
    const auto result = legalizer.run(terminal, engine.placedb, /*apply_to_placedb=*/true);
    engine.rsmt = result.rsmt_wl;
    engine.hpwl = result.hpwl;
    if (!result.legal) throw std::runtime_error("diff_sizing terminal placement is not legal");
  }
  const auto record = evaluate_sta_only_state(
      terminal, engine.placedb, *legalizer.data_collections, legalizer.op_collections, legalizer.pos);
  if (!std::isfinite(record["wns"].get<double>()) || !std::isfinite(record["tns"].get<double>())) {
    throw std::runtime_error("diff_sizing terminal STA produced non-finite WNS/TNS");
  }
  return record;
}

}  // namespace

Json terminal_legalize_and_measure(PlacementEngine& engine, const PlaceOptConfig& cfg, TerminalTimingMode mode) {
  return terminal_legalize_and_measure_impl(engine, cfg, mode);
}

std::array<bool, 4> DiffSizingFlowSpec::action_mask() const { return diff_sizing_action_mask(action); }

Json DiffSizingFlowSpec::coefficients_json() const {
  Json values = {{"wns", wns}, {"tns", tns}, {"slew", slew}, {"cap", cap}};
  if (hold_wns) values["hold_wns"] = hold_wns;
  if (hold_tns) values["hold_tns"] = hold_tns;
  return values;
}

std::vector<DiffSizingFlowSpec> resolve_diff_sizing_phases(const PlaceOptConfig& cfg) {
  std::vector<DiffSizingFlowSpec> phases;
  if (!cfg.discrete.diff_sizing_optimization_flows) {
    DiffSizingFlowSpec spec;
    spec.action = "up";
    spec.rounds = !cfg.gp.stages.empty() ? cfg.gp.stages[0].iteration : 0;
    spec.wns = cfg.timing.timing_wns_coeff;
    spec.tns = cfg.timing.timing_tns_coeff;
    spec.slew = cfg.timing.timing_slew_weight;
    spec.cap = cfg.timing.timing_cap_weight;
    spec.selection_percent = cfg.discrete.discrete_gradient_topk_shared_budget_percent;
    phases.push_back(spec);
    return phases;
  }
  for (const auto& item : *cfg.discrete.diff_sizing_optimization_flows) {
    DiffSizingFlowSpec spec;
    spec.action = item.action;
    spec.rounds = item.rounds;
    spec.wns = item.wns;
    spec.tns = item.tns;
    spec.slew = item.slew;
    spec.cap = item.cap;
    spec.hold_wns = item.hold_wns;
    spec.hold_tns = item.hold_tns;
    spec.selection_percent = item.selection_percent;
    phases.push_back(spec);
  }
  return phases;
}

DiffSizingReport run_diff_sizing(PlacementEngine& engine) {
  ECC_PLACEOPT_PROFILE_SCOPE("diff_sizing");
  const auto started_at = std::chrono::steady_clock::now();
  auto& cfg = engine.cfg;
  // _validate_action_profile
  if (cfg.discrete.timing_action_gradient_mode != ActionGradientMode::LutAction) {
    throw std::invalid_argument("diff_sizing action path requires timing_action_gradient_mode=lut_action");
  }
  if (cfg.gp.flow_kind != flows::FlowKind::SIZING) throw std::invalid_argument("diff_sizing action path requires flow_kind=sizing");
  const auto timing_rc_mode = cfg.timing.timing_rc_mode;
  const std::string timing_rc_mode_str = to_string(timing_rc_mode);
  if (cfg.discrete.placement_sizing_mode != PlacementSizingMode::SizeOnly) {
    throw std::invalid_argument("diff_sizing action path requires placement_sizing_mode=size_only");
  }
  if (cfg.discrete.diff_sizing_continuous_steps != 0) {
    throw std::invalid_argument("lut_action standalone diff_sizing requires diff_sizing_continuous_steps=0");
  }
  const auto phases = resolve_diff_sizing_phases(cfg);
  int64_t rounds = 0;
  for (const auto& spec : phases) rounds += spec.rounds;
  if (rounds <= 0) throw std::invalid_argument("diff_sizing action path requires a positive stage iteration count");
  const int64_t previous_rounds = cfg.discrete.timing_opt_sizing_rounds;
  cfg.discrete.timing_opt_sizing_rounds = rounds;

  // setup_placedb
  read_rawdb(cfg, engine.rawdb, engine.rawdb_timing);
  engine.placedb.init_db(cfg, engine.rawdb, engine.rawdb_timing ? &*engine.rawdb_timing : nullptr);
  if (timing_rc_mode == TimingRcMode::Gr) prepare_gr_sizing(cfg, engine.placedb);
  else if (timing_rc_mode == TimingRcMode::Spef) prepare_spef_sizing(cfg, engine.placedb);
  const auto gr_session = engine.placedb.gr_sizing;

  auto& timing_model = build_timing_model(engine);
  auto& model = *timing_model.model;
  auto& data = *timing_model.data_collections;
  auto pos = timing_model.pos;

  // DiffSizingController.run
  const auto controller_started_at = std::chrono::steady_clock::now();
  DiscreteTimingOwner owner(cfg, engine.placedb, data, timing_model.op_collections);
  ops::SizingWindowGeometry geometry(data, engine.placedb, pos);
  Json phase_records = Json::array(), all_rounds = Json::array();
  for (std::size_t index = 0; index < phases.size(); ++index) {
    const auto& spec = phases[index];
    if (!model.hold_objective && (spec.hold_wns || spec.hold_tns)) {
      throw std::invalid_argument("nonzero diff_sizing hold weights require timing_hold_enabled");
    }
    const double previous_percent = cfg.discrete.discrete_gradient_topk_shared_budget_percent;
    const auto previous_wns = model.timing_wns_coeff, previous_tns = model.timing_tns_coeff;
    const auto previous_slew = model.timing_slew_weight, previous_cap = model.timing_cap_weight;
    const auto previous_hold = model.hold_objective;
    cfg.discrete.timing_opt_sizing_rounds = spec.rounds;
    cfg.discrete.discrete_gradient_topk_shared_budget_percent = spec.selection_percent;
    model.timing_wns_coeff = spec.wns;
    model.timing_tns_coeff = spec.tns;
    model.timing_slew_weight = spec.slew;
    model.timing_cap_weight = spec.cap;
    if (model.hold_objective) {
      model.hold_objective->wns = spec.hold_wns;
      model.hold_objective->tns = spec.hold_tns;
    }
    Json phase_sizing;
    {
      ElectricalWindow window(cfg, data);
      phase_sizing = owner.run_sizing(model, pos, geometry, owner.capacity, spec.action_mask());
    }
    cfg.discrete.timing_opt_sizing_rounds = rounds;
    cfg.discrete.discrete_gradient_topk_shared_budget_percent = previous_percent;
    model.timing_wns_coeff = previous_wns;
    model.timing_tns_coeff = previous_tns;
    model.timing_slew_weight = previous_slew;
    model.timing_cap_weight = previous_cap;
    model.hold_objective = previous_hold;
    for (auto& record : phase_sizing["rounds"]) {
      record["phase"] = index + 1;
      record["phase_action"] = spec.action;
      all_rounds.push_back(record);
    }
    phase_records.push_back({{"phase", index + 1}, {"action", spec.action}, {"rounds", spec.rounds},
                             {"selection_percent", spec.selection_percent}, {"coefficients", spec.coefficients_json()},
                             {"sizing", phase_sizing}});
  }
  Json sizing = phase_records.back()["sizing"];
  sizing["phases"] = phase_records;
  sizing["phase_count"] = phase_records.size();
  sizing["rounds"] = all_rounds;
  sizing["total_rounds"] = rounds;
  sizing["best_phase"] = phase_records.size();
  sizing["initial_objective"] = phase_records.front()["sizing"]["initial_objective"];
  sizing["best_objective"] = phase_records.back()["sizing"]["best_objective"];
  sizing["run_sizing_ms"] = elapsed_ms(controller_started_at);
  // Publish the restored footprint before the native master transaction.
  owner.publish_geometry(model);
  const auto sizing_commit = owner.sync_native_sizing();

  // The refresh rebuilds the PlaceDB from the native design; the terminal
  // placer starts from its (unchanged) placement.
  // PlaceIOFunction.apply_sizing promotes supports_apply_sizing only after
  // a complete accepted commit.
  auto refresh = refresh_from_ecc_backend(engine, sizing_commit.value("accepted_count", 0) > 0);
  engine.placedb.gr_sizing = gr_session;
  const auto terminal_timing = terminal_legalize_and_measure(engine, cfg, TerminalTimingMode::Sizing);
  Json diff_sizing = {{"mode", "lut_action"}, {"rounds", rounds}, {"sizing", sizing}, {"sizing_commit", sizing_commit},
                      {"refresh", refresh}, {"terminal_timing", terminal_timing}, {"phase_count", sizing["phase_count"]},
                      {"phases", sizing["phases"]}, {"timing_rc_mode", timing_rc_mode_str}, {"action_gradient_mode", "lut_action"},
                      {"run_sizing_ms", elapsed_ms(started_at)}};
  const char* gr_skip_reason = "diff_sizing_terminal_gr_sta_disabled";
  if (timing_rc_mode == TimingRcMode::Placement) gr_skip_reason = "diff_sizing_timing_rc_mode_placement";
  else if (timing_rc_mode == TimingRcMode::Spef) gr_skip_reason = "diff_sizing_timing_rc_mode_spef";
  Json result = {{"status", "ok"}, {"flow_kind", "sizing"}, {"rsmt", engine.rsmt}, {"hpwl", engine.hpwl},
                 {"density", cfg.geometry.target_density}, {"iteration", rounds}, {"objective", -1},
                 {"overflow", -1}, {"max_density", -1}, {"diff_sizing", diff_sizing},
                 {"gr_sizing", {{"status", "skipped"}, {"reason", gr_skip_reason},
                                {"terminal_gr_sta_enabled", false}}}};
  if (timing_rc_mode == TimingRcMode::Gr && cfg.discrete.diff_sizing_terminal_gr_sta_enabled) {
    result = finalize_gr_sizing(engine, std::move(result));
  }
  Json summary = diff_sizing;
  summary["artifact"] = "diff_sizing";
  summary["artifact_version"] = 1;
  summary["status"] = "ok";
  summary["final_timing"] = result["gr_sizing"].value("terminal_timing", terminal_timing);
  summary["gr_sizing_artifact"] = result.value("gr_sizing_artifact", Json(nullptr));
  const auto summary_path = std::filesystem::path(cfg.io.result_dir) / "diff_sizing_summary.json";
  write_json(summary_path, summary);
  result["diff_sizing_summary_path"] = summary_path.string();
  cfg.discrete.timing_opt_sizing_rounds = previous_rounds;

  DiffSizingReport report;
  report.status = result.value("status", std::string("ok"));
  report.flow_kind = result.value("flow_kind", std::string("sizing"));
  report.rsmt = engine.rsmt;
  report.hpwl = engine.hpwl;
  report.density = cfg.geometry.target_density;
  report.iteration = rounds;
  report.diff_sizing_summary_path = summary_path;
  report.raw_json = std::move(result);
  return report;
}

}  // namespace ecc_placeopt::flows
