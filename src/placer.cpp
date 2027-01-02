#include <ecc_placeopt/runtime_profile.h>
// Port of dreamplace/Placer.py, ECC backend and CPU fixed-master timing:
//   seed_all                                   Placer.py:103-126
//   PlacementEngine.__init__ / setup_rawdb /
//     setup_placedb / place / write_back /
//     write_verilog                             Placer.py:133-470
//   PlacementEngine.run (no joint, alternating, external DP, congestion
//     map or GR sizing)                         Placer.py:2943-3232
// Python's random/hash state has no native consumer. NumPy's placement RNG
// is owned by BasicPlaceInit; LibTorch's execution policy is process-global.

#include <ecc_placeopt/flows/discrete/buffer_commit.h>
#include <ecc_placeopt/flows/gp/continuation.h>
#include <ecc_placeopt/flows/gp/midplace_repair.h>
#include <ecc_placeopt/flows/gr_sizing.h>
#include <ecc_placeopt/flows/congestion_inflation.h>
#include <ecc_placeopt/io/export_sanitizer.h>
#include <ecc_placeopt/placer.h>
#include <ecc_placeopt/timing_model.h>
#if ECC_PLACEOPT_HAS_IECO
#include <ecc_placeopt/flows/unified_flow_types.hpp>
#endif

#include "PlaceoptSession.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace ecc_placeopt {

namespace {

[[noreturn]] void unsupported(const std::string& what) {
  throw std::runtime_error("ecc-placeopt: " + what + " is not migrated yet");
}

Params::Json number_or_inf(double value) {
  return std::isfinite(value) ? Params::Json(value) : Params::Json(value > 0 ? "inf" : "-inf");
}

}  // namespace

Params::Json FinalPPA::to_json() const {
  if (!executed) return {{"executed", false}, {"candidate_count", 0}, {"reason", reason}};
  Params::Json out = {{"status", status},
                      {"stop_reason", stop_reason ? Params::Json(*stop_reason) : Params::Json(nullptr)},
                      {"rsmt", number_or_inf(rsmt)},
                      {"hpwl", number_or_inf(hpwl)},
                      {"congestion", number_or_inf(congestion)},
                      {"density", number_or_inf(density)},
                      {"iteration", iteration},
                      {"objective", objective},
                      {"overflow", overflow},
                      {"max_density", max_density}};
  if (coarse_gp_only) out["coarse_gp_only"] = true;
  return out;
}

bool prepare_place_timing(const PlaceOptConfig& cfg) { return start_place_timing(cfg).mode == "model_only"; }

// ECCToolsModule.prepare_place_timing(_place_timing_kwargs(design_inputs)).
ecc_placeopt_native::PlaceTimingSummary start_place_timing(const PlaceOptConfig& cfg) {
  ECC_PLACEOPT_PROFILE_SCOPE("database.timing_model_prepare");
  const auto& inputs = cfg.io.design_inputs;
  ecc_placeopt_native::PlaceTimingInputs timing;
  timing.lib_paths = inputs.lib_paths;
  timing.sdc_path = inputs.sdc_path;
  timing.spef_path = inputs.spef_path;
  timing.rcx_config = inputs.rcx_config;
  timing.config = inputs.sta_config;
  timing.work_dir = inputs.work_dir;
  timing.thread_number = inputs.thread_number;
  timing.max_paths = inputs.max_paths;
  timing.timing_mode = inputs.timing_mode.empty() ? "model_only" : inputs.timing_mode;
  return ecc_placeopt_native::preparePlaceTiming(timing);
}

void read_rawdb(const PlaceOptConfig& cfg, python_interface::PlaceDB& rawdb,
                std::optional<python_interface::PlaceDBTiming>& timing) {
  ECC_PLACEOPT_PROFILE_SCOPE("database.export");
  const bool with_sta = cfg.timing.with_sta;
  const bool model_only = with_sta && prepare_place_timing(cfg);
  python_interface::PlaceDBOptions options;
  options.with_sta = with_sta;
  rawdb = ecc_placeopt_native::buildPlaceDB(options);
  timing.reset();
  if (with_sta) {
    timing = ecc_placeopt_native::buildPlaceDBTiming(rawdb, model_only,
                                                     cfg.timing.timing_hold_enabled);
  }
}

void seed_all(uint64_t seed, bool deterministic) {
  torch::manual_seed(seed);
  auto& context = at::globalContext();
  context.setBenchmarkCuDNN(false);
  context.setDeterministicCuDNN(true);
  context.setAllowTF32CuBLAS(false);
  context.setAllowTF32CuDNN(false);
  context.setDeterministicAlgorithms(deterministic, true);
}

PlacementEngine::PlacementEngine(const PlaceOptConfig& cfg_) : cfg(cfg_) {
#if ECC_PLACEOPT_HAS_IECO
  flows::emitOpenStaNoticeOnce();
#endif
  if (cfg.gp.evaluate_pl) unsupported("evaluate_pl");
  seed_all(cfg.device.random_seed, cfg.device.deterministic_flag);
#ifdef _OPENMP
  omp_set_num_threads(cfg.device.num_threads);
#endif
  torch::set_num_threads(cfg.device.num_threads);
#if !ECC_PLACEOPT_HAS_CUDA
  if (cfg.device.gpu) throw std::runtime_error("ecc-placeopt: CUDA placement requires ECC_PLACEOPT_ENABLE_CUDA=ON");
#endif
}

PlacementEngine::~PlacementEngine() = default;

FinalPPA PlacementEngine::run() {
  ECC_PLACEOPT_PROFILE_SCOPE("placement");
  if (cfg.io.place_io_engine != PlaceIoEngine::Ecc) unsupported("place_io_engine other than ecc");
  if (cfg.timing.timing_opt_flag) unsupported("timing_opt_flag");
  if (cfg.gp.flow_kind == flows::FlowKind::STA) unsupported("sta flow");
  if (cfg.timing.timing_rc_mode == TimingRcMode::Gr) unsupported("GR timing");
  if (!cfg.gp.detailed_place_engine.empty()) unsupported("external detailed placer");

  // setup_rawdb + setup_placedb
  read_rawdb(cfg, rawdb, rawdb_timing);
  const auto tt = std::chrono::steady_clock::now();
  if (cfg.gp.macro_only) {
    std::size_t candidate_count = 0;
    for (bool c : rawdb.macro_writeback_candidate) candidate_count += c;
    if (candidate_count == 0) {
      std::clog << "Macro placement skipped: no_unplaced_hard_macros\n";
      FinalPPA skipped;
      skipped.executed = false;
      skipped.reason = "no_unplaced_hard_macros";
      return skipped;
    }
  }
  placedb.init_db(cfg, rawdb, rawdb_timing ? &*rawdb_timing : nullptr);
  if (cfg.timing.timing_rc_mode == TimingRcMode::Spef && !placedb.gr_sizing) {
    flows::prepare_spef_sizing(cfg, placedb);
  }
  midplace_repair = flows::create_midplace_session(*this);
  if (!midplace_repair || midplace_repair->config.resume_s5b1) {
    direct_buffer_commit = flows::create_direct_commit_session(*this);
  }
  if (midplace_repair && midplace_repair->config.resume_s5b1 && !direct_buffer_commit) {
    throw std::invalid_argument("midplace resume_s5b1 requires direct S5B1 buffer commits");
  }

  // place
  NonLinearPlace::Result result{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
                                {{-1}, {-1}, {-1}, {-1}}, "failed"};
  while (true) {
    try {
      placer = std::make_unique<NonLinearPlace>(cfg, placedb);
      placer->cancel_requested_fn = cancel_requested_fn;
      placer->iteration_hook = iteration_hook;
      placer->stage_hook = stage_hook;
      placer->midplace_repair = midplace_repair.get();
      placer->direct_buffer_commit = direct_buffer_commit.get();
      placer->rawdb_ref = &rawdb;
      placer->rawdb_timing_ref = &rawdb_timing;
      result = (*placer)(cfg, placedb);
    } catch (const std::exception& err) {
      if (midplace_repair) midplace_repair->fail(err.what());
      if (direct_buffer_commit) direct_buffer_commit->fail(err.what());
      throw;
    }
    if (placer->gp_cancelled) {
      result.status = "cancelled";
      FinalPPA ppa;
      ppa.status = result.status;
      ppa.stop_reason = "cancelled_by_signal";
      ppa.rsmt = result.rsmt_wl;
      ppa.hpwl = result.hpwl;
      ppa.congestion = ppa.density = std::numeric_limits<double>::infinity();
      last_run_result = ppa.to_json();
      return ppa;
    }
    if (result.outcome == flows::GpRunOutcome::kRestartRequired) {
      placer.reset();
      continue;
    }
    if (result.outcome == flows::GpRunOutcome::kBoundedStop) {
      if (midplace_repair) last_run_result = midplace_repair->record;
      FinalPPA ppa;
      ppa.status = "ok";
      ppa.stop_reason = "midplace_bounded_stop";
      ppa.rsmt = rsmt;
      ppa.hpwl = hpwl;
      ppa.congestion = std::numeric_limits<double>::infinity();
      ppa.density = std::numeric_limits<double>::infinity();
      return ppa;
    }
    break;
  }
  if (midplace_repair) {
    last_run_result = midplace_repair->placement_finished();
    if (midplace_repair->config.bounded_steps > 0) {
      FinalPPA ppa;
      ppa.status = "ok";
      ppa.rsmt = result.rsmt_wl;
      ppa.hpwl = result.hpwl;
      ppa.congestion = std::numeric_limits<double>::infinity();
      ppa.density = std::numeric_limits<double>::infinity();
      return ppa;
    }
  }
  if (direct_buffer_commit && direct_buffer_commit->active) {
    last_run_result = direct_buffer_commit->placement_finished();
  }
  if (cfg.discrete.timing_opt_enabled) {
    // finalize_inflation_s5b1: native sizing commit, refresh, terminal
    // legalization and STA. Placer.run returns engine.last_run_result and
    // logs no Final PPA.
    auto finalize_fn = [this]() { return flows::finalize_inflation_s5b1(*this); };
    const auto finalized =
        midplace_repair ? midplace_repair->finish_terminal(finalize_fn)
                        : (direct_buffer_commit ? direct_buffer_commit->finish_terminal(finalize_fn) : finalize_fn());
    last_run_result = finalized;
    FinalPPA ppa;
    ppa.status = finalized.is_object() ? finalized.value("status", std::string("failed")) : std::string("failed");
    ppa.rsmt = rsmt;
    ppa.hpwl = hpwl;
    ppa.congestion = std::numeric_limits<double>::infinity();
    ppa.density = std::numeric_limits<double>::infinity();
    return ppa;
  }

  FinalPPA ppa;
  ppa.status = result.status;
  ppa.rsmt = result.rsmt_wl;
  ppa.hpwl = result.hpwl;
  ppa.congestion = std::numeric_limits<double>::infinity();
  ppa.density = std::numeric_limits<double>::infinity();
  if (std::isfinite(result.hpwl) && ppa.status == "ok") {
    ppa.density = cfg.geometry.target_density;
    std::clog << "placement takes "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - tt).count() << " seconds\n";
  } else {
    std::clog << "WARNING: placement failed\n";
    if (ppa.status == "ok") ppa.status = "failed";
  }
  const auto& processed = result.processed_metrics;
  ppa.iteration = static_cast<int64_t>(processed.objective.size());
  if (ppa.iteration) {
    ppa.objective = processed.objective.back();
    ppa.overflow = processed.overflow.back();
    ppa.max_density = processed.density.back();
  }
  ppa.coarse_gp_only = cfg.gp.coarse_gp_only_flag;
  std::clog << "Final PPA: " << ppa.to_json().dump() << "\n";
  return ppa;
}

FinalPPA PlacementEngine::run_coarse_gp(std::optional<double> stop_overflow) {
  const double resolved_stop = stop_overflow.value_or(cfg.gp.coarse_gp_stop_overflow);
  if (!std::isfinite(resolved_stop) || !(resolved_stop > 0.0 && resolved_stop < 1.0)) {
    throw std::invalid_argument("coarse_gp_stop_overflow must be a float in (0, 1)");
  }
  cfg.gp.flow_kind = flows::FlowKind::PLACEMENT;
  cfg.discrete.placement_sizing_mode = PlacementSizingMode::PlaceOnly;
  cfg.gp.coarse_gp_only_flag = true;
  cfg.gp.coarse_gp_stop_overflow = resolved_stop;
  cfg.gp.stop_overflow = resolved_stop;
  cfg.gp.global_place_flag = true;
  cfg.gp.legalize_flag = false;
  cfg.gp.detailed_place_flag = false;
  cfg.gp.macro_only = false;
  cfg.gp.macro_place_flag = false;
  cfg.geometry.enable_fillers = false;
  cfg.timing.diff_timing_driven_placement = false;
  cfg.timing.differentiable_timing_obj = false;
  cfg.timing.with_sta = false;
  cfg.timing.timing_opt_flag = false;
  cfg.timing.timing_eval_flag = false;
  cfg.timing.enable_net_weighting = false;
  cfg.timing.pin2pin_net_weighting = false;
  cfg.discrete.timing_opt_enabled = false;
  cfg.routability.routability_opt_flag = false;
  cfg.l_shape.l_shape_routability_flag = false;
  cfg.routability.adjust_gpugr_area_flag = false;
  cfg.routability.fast_egr_l_shape_flag = false;
  cfg.routability.fast_egr_area_adjust_flag = false;
  cfg.routability.get_congestion_map = false;
  cfg.repair.repair_buffering_enable = false;
  cfg.repair.repair_buffering_midplace_enable = false;
  cfg.discrete.buffering_continuous_relaxed_optimization = false;
  cfg.discrete.joint_segment_virtual_density_enabled = false;
  cfg.gp.post_legalization_adaptive_padding_flag = false;
  return run();
}

void PlacementEngine::write_back(const std::filesystem::path& def_file) const {
  ECC_PLACEOPT_PROFILE_SCOPE("output.def");
  if (!io::exportCleanDef(def_file)) throw std::runtime_error("failed to write " + def_file.string());
}

void PlacementEngine::write_verilog(const std::filesystem::path& verilog_file) const {
  ECC_PLACEOPT_PROFILE_SCOPE("output.verilog");
  if (verilog_file.has_parent_path()) std::filesystem::create_directories(verilog_file.parent_path());
  if (!io::exportCleanVerilog(verilog_file)) {
    throw std::runtime_error("failed to write " + verilog_file.string());
  }
}

}  // namespace ecc_placeopt
