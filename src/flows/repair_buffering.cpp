// SPDX-License-Identifier: MIT
// Native Wave 6 field-coupled midplace / post-GP repair bridge on ieco::EcoSession.
#include <ecc_placeopt/flows/repair_buffering.h>

#include <ecc_placeopt/analysis/local_cone_evaluator.hpp>
#include <ecc_placeopt/analysis/parasitic_estimator.hpp>
#include <ecc_placeopt/analysis/physical_field_port.hpp>
#include <ecc_placeopt/analysis/tech_design_scale.hpp>
#include <ecc_placeopt/analysis/utilization_util.hpp>
#include <ecc_placeopt/flows/place_opt_unified.hpp>
#include <ecc_placeopt/flows/unified_flow_types.hpp>
#include <ecc_placeopt/legalizer.h>
#include <ecc_placeopt/liberty_dont_use.h>
#include <ecc_placeopt/macro_place_db_timing.h>
#include <ecc_placeopt/opt/buffering/gobi.hpp>
#include <ecc_placeopt/opt/candidates/cell_candidates.hpp>
#include <ecc_placeopt/opt/candidates/delay_penalty.hpp>
#include <ecc_placeopt/opt/repair/area_recovery.hpp>
#include <ecc_placeopt/opt/repair/cone_opt.hpp>
#include <ecc_placeopt/opt/repair/repair_design.hpp>
#include <ecc_placeopt/opt/repair/repair_setup.hpp>
#include <ecc_placeopt/opt/repair/repeater_tree_opt.hpp>
#include <ecc_placeopt/opt/resyn/abc_resyn.hpp>
#include <ecc_placeopt/placer.h>

#include "PlaceoptSession.h"
#include "ieco/eco_session.hpp"

#if ECC_PLACEOPT_HAS_CUDA
#include <c10/cuda/CUDACachingAllocator.h>
#endif

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace ecc_placeopt::flows {

using Json = Params::Json;

namespace {

void write_stage_json(const std::filesystem::path& path, const Json& j) {
  if (path.empty()) return;
  std::error_code ec;
  if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(), ec);
  std::ofstream out(path);
  if (out) out << j.dump(2) << '\n';
}

}  // namespace

ieco::OpenStaAttachConfig buildS5b1OpenStaConfig(const PlaceOptConfig& cfg) {
  ieco::OpenStaAttachConfig ocfg;
  for (const auto& lp : cfg.io.design_inputs.lib_paths) {
    ocfg.max_lib_paths.push_back(lp.string());
  }
  ocfg.min_lib_paths = cfg.discrete.s5b1_cone_opt_min_lib_paths;
  ocfg.link_lib_paths = cfg.discrete.s5b1_cone_opt_link_lib_paths;
  ocfg.delay_calc = cfg.discrete.s5b1_cone_opt_delay_calc;
  ocfg.min_sdc_path = cfg.discrete.s5b1_cone_opt_min_sdc_path;
  ocfg.sdc_path = cfg.io.design_inputs.sdc_path;
  ocfg.top_module_name = !cfg.discrete.s5b1_cone_opt_top_module.empty()
                             ? cfg.discrete.s5b1_cone_opt_top_module
                             : cfg.io.base_design_name;
  ocfg.thread_count = std::max(1, cfg.discrete.s5b1_cone_opt_sta_threads);
  ocfg.propagate_all_clocks = false;
  return ocfg;
}

bool attachS5b1Ista(ieco::TimingView& timing, const SizingBufferingConfig& discrete) {
  if (!timing.attachFromCurrentIsta()) return false;
  const auto& libs = discrete.s5b1_cone_opt_min_lib_paths;
  if (!libs.empty() && !timing.hasDualCorner() &&
      (!timing.loadMinCornerLiberty(libs) || !timing.hasDualCorner())) {
    throw std::runtime_error("S5B1 failed to load minimum corner Liberty");
  }
  return true;
}

UnifiedFlowConfig buildDiscreteRcFlowConfig(const SizingBufferingConfig& discrete,
                                             const ieco::DesignView& design,
                                             bool* loaded_sizer_rc) {
  UnifiedFlowConfig cfg;
  for (const auto& pattern : discrete.s5b1_cone_opt_dont_use) {
    auto& patterns = cfg.dont_use_patterns;
    if (std::find(patterns.begin(), patterns.end(), pattern) == patterns.end()) {
      patterns.push_back(pattern);
    }
  }
  const auto& path = discrete.s5b1_cone_opt_sizer_config;
  const bool loaded = !path.empty() && loadSizerRcConfigJson(path, design, cfg);
  if (!path.empty() && !loaded) throw std::runtime_error("cannot read sizer configuration: " + path);

  // Apply explicit overrides last, including zero, then enforce the stage ceiling.
  cfg.use_exact_egr = discrete.s5b1_cone_opt_use_exact_egr;
  cfg.enable_early_exact_egr = cfg.use_exact_egr;
  cfg.rt_config_file = discrete.s5b1_cone_opt_rt_config;
  cfg.opensta_config.thread_count = std::max(1, discrete.s5b1_cone_opt_sta_threads);
  cfg.strict_captbl = discrete.s5b1_cone_opt_strict_captbl;
  cfg.gr_setup_use_lef_rc = discrete.s5b1_cone_opt_gr_setup_use_lef_rc;
  if (!discrete.s5b1_cone_opt_captbl_file.empty())
    cfg.captbl_file = discrete.s5b1_cone_opt_captbl_file;
  if (!discrete.s5b1_cone_opt_early_captbl_file.empty())
    cfg.early_captbl_file = discrete.s5b1_cone_opt_early_captbl_file;
  cfg.early_captbl_resistance_only =
      discrete.s5b1_cone_opt_early_captbl_resistance_only.value_or(cfg.early_captbl_resistance_only);
  cfg.late_temperature_c = discrete.s5b1_cone_opt_late_temperature_c.value_or(cfg.late_temperature_c);
  cfg.early_temperature_c = discrete.s5b1_cone_opt_early_temperature_c.value_or(cfg.early_temperature_c);
  cfg.min_route_layer = discrete.s5b1_cone_opt_min_route_layer.value_or(cfg.min_route_layer);
  cfg.max_route_layer = discrete.s5b1_cone_opt_max_route_layer.value_or(cfg.max_route_layer);
  // ExactEGR reads named RT bounds before numeric indices. Preserve the
  // presence of explicit CLI bounds (including layer zero) in split sessions.
  const auto& layers = design.routingLayers();
  auto bind = [&](const char* key, const std::optional<int32_t>& index) {
    if (index && *index >= 0 && static_cast<size_t>(*index) < layers.size()) {
      cfg.rt_overrides.try_emplace(key, layers[*index].name);
    }
  };
  bind("-bottom_routing_layer", discrete.s5b1_cone_opt_min_route_layer);
  bind("-top_routing_layer", discrete.s5b1_cone_opt_max_route_layer);
  cfg.max_fanout = discrete.s5b1_cone_opt_max_fanout.value_or(cfg.max_fanout);
  cfg.max_utilization = discrete.s5b1_cone_opt_cli_max_utilization.value_or(cfg.max_utilization);
  if (discrete.s5b1_cone_opt_max_utilization > 0.0) {
    cfg.max_utilization = std::min(cfg.max_utilization, discrete.s5b1_cone_opt_max_utilization);
  }
  if (loaded_sizer_rc) *loaded_sizer_rc = loaded;
  return cfg;
}

void apply_size_only_rawdb_updates(python_interface::PlaceDB& rawdb,
                                   const std::vector<SizeOnlyRawdbUpdate>& updates,
                                   bool sync_from_idb) {
  if (updates.empty()) return;
  for (const auto& u : updates) {
    if (u.node_id < 0) continue;
    const size_t idx = static_cast<size_t>(u.node_id);
    if (idx < rawdb.node_master_names.size()) rawdb.node_master_names[idx] = u.master_name;
    if (idx < rawdb.node_size_x.size() && u.width_dbu > 0) rawdb.node_size_x[idx] = u.width_dbu;
    if (idx < rawdb.node_size_y.size() && u.height_dbu > 0) rawdb.node_size_y[idx] = u.height_dbu;
  }
  if (sync_from_idb) {
    ecc_placeopt_native::syncPlacementFromIdb(rawdb);
  }
}

RepairBufferingStageResult run_repair_buffering_stage(
    PlaceOptConfig& cfg,
    MacroPlaceDB& placedb,
    python_interface::PlaceDB& rawdb,
    std::optional<python_interface::PlaceDBTiming>& rawdb_timing,
    const std::string& mode,
    int /*max_passes*/,
    const RepairBufferingOverrides& overrides,
    const std::filesystem::path& artifact_dir,
    const std::string& placement_snapshot_digest,
    std::optional<int64_t> topology_generation,
    bool skip_size_only_rebuild,
    bool defer_rebuild,
    bool sync_from_idb,
    const analysis::PhysicalFieldPort* external_field) {
  RepairBufferingStageResult res;
  res.mode = mode;

#if ECC_PLACEOPT_HAS_CUDA
  // Iron Law #3: release PyTorch GP CUDA allocator cache before discrete CUDA/CPU opt.
  c10::cuda::CUDACachingAllocator::emptyCache();
#endif

  if (!sync_from_idb) {
    res.status = "ok";
    res.json = {{"status", "ok"},
                {"mode", mode},
                {"backend", "ieco_native"},
                {"skipped", "offline_no_live_idb"},
                {"inserted_count", 0},
                {"resized_count", 0}};
    return res;
  }

  // Snapshot original node masters so we can report size-only diffs cleanly.
  std::unordered_map<std::string, int64_t> libcell_name_to_id;
  if (rawdb_timing) {
    for (size_t i = 0; i < rawdb_timing->flat_libcell_names.size(); ++i) {
      libcell_name_to_id[rawdb_timing->flat_libcell_names[i]] = static_cast<int64_t>(i);
    }
  }
  std::unordered_map<std::string, int64_t> node_name_to_id;
  for (size_t i = 0; i < rawdb.node_names.size(); ++i) {
    node_name_to_id[rawdb.node_names[i]] = static_cast<int64_t>(i);
  }

  std::vector<SizeOnlyRawdbUpdate> resized_rawdb_updates;
  std::unordered_map<std::string, ieco::MasterId> initial_masters_by_name;
  uint32_t alive_before = 0;
  uint32_t alive_after = 0;
  bool used_opensta = false;
  const auto stage_t0 = std::chrono::steady_clock::now();

  {
    ieco::EcoSession session;
    if (!session.design().attachFromCurrentIdm()) {
      res.status = "ok";
      res.json = {{"status", "ok"},
                  {"mode", mode},
                  {"backend", "ieco_native"},
                  {"skipped", "ieco_not_attached"}};
      return res;
    }

    const bool is_s5b1_w1 = (mode == "s5b1_cone_opt_w1");
    const bool do_s5b1_cone_opt = (mode == "s5b1_cone_opt" || is_s5b1_w1);
    bool timing_attached = false;
    if (do_s5b1_cone_opt && cfg.discrete.s5b1_cone_opt_use_opensta &&
        ieco::TimingView::isOpenStaAvailable() &&
        !cfg.io.design_inputs.lib_paths.empty() &&
        !cfg.io.design_inputs.sdc_path.empty()) {
      if (session.timing().attachFromOpenSta(buildS5b1OpenStaConfig(cfg))) {
        timing_attached = true;
        used_opensta = true;
      }
    }
    if (!timing_attached) {
      if (do_s5b1_cone_opt && cfg.io.design_inputs.timing_mode != "complete" &&
          !cfg.io.design_inputs.lib_paths.empty() &&
          !cfg.io.design_inputs.sdc_path.empty()) {
        // Fine GP initializes iSTA in model_only mode (no full STA graph); promote to complete
        // STA before attaching iECO so ConeOpt/AreaRecovery evaluate real SDC-constrained slacks.
        PlaceOptConfig complete_cfg = cfg;
        complete_cfg.io.design_inputs.timing_mode = "complete";
        start_place_timing(complete_cfg);
      }
      timing_attached = do_s5b1_cone_opt ? attachS5b1Ista(session.timing(), cfg.discrete)
                                         : session.timing().attachFromCurrentIsta();
    }
    if (!timing_attached) {
      res.status = "ok";
      res.json = {{"status", "ok"},
                  {"mode", mode},
                  {"backend", "ieco_native"},
                  {"skipped", "ieco_not_attached"}};
      return res;
    }

    auto& design = session.design();
    auto& timing = session.timing();
    design.markExternalPadOnlyNetsDontTouch();
    for (int32_t bid_nid : placedb.bidirectional_port_net_ids()) {
      if (bid_nid >= 0 && static_cast<size_t>(bid_nid) < placedb.net_names.size()) {
        const ieco::NetId ieco_nid = design.findNet(placedb.net_names[bid_nid]);
        if (ieco_nid != ieco::kInvalidId && design.isNetAlive(ieco_nid)) {
          design.setDontTouchNet(ieco_nid, true);
        }
      }
    }
    if (!used_opensta && !cfg.io.design_inputs.lib_paths.empty()) {
      const auto lib_flags = scan_liberty_dont_use_cells(cfg.io.design_inputs.lib_paths);
      for (ieco::MasterId mid = 0; mid < design.numMasters(); ++mid) {
        const std::string mname(design.masterName(mid));
        if (lib_flags.dont_use_cells.count(mname) > 0 ||
            lib_flags.dont_touch_cells.count(mname) > 0) {
          design.setDontUseMaster(mid, true);
        }
      }
    }
    bool loaded_sizer_rc = false;
    const auto gr_cfg = buildDiscreteRcFlowConfig(cfg.discrete, design, &loaded_sizer_rc);
    applyDontUsePatterns(design, gr_cfg.dont_use_patterns);
    if (gr_cfg.max_fanout > 0.0f) timing.setDesignMaxFanout(gr_cfg.max_fanout);

    alive_before = design.aliveInstCount();
    initial_masters_by_name.reserve(alive_before);
    for (uint32_t id = 0; id < design.numInstSlots(); ++id) {
      if (design.isInstAlive(id)) {
        initial_masters_by_name.emplace(std::string(design.instName(id)), design.instMaster(id));
      }
    }

    analysis::ParasiticEstimator parasitics(design, timing, nullptr,
                                            buildParasiticEstimatorOptions(gr_cfg));
    EarlyExactEgrScope early_gr(session, parasitics, gr_cfg, /*route_clock_nets=*/false,
                                is_s5b1_w1 ? "s5b1_w1" : "s5b1");
    if (!early_gr.active()) {
      parasitics.estimateAllPlacementRc();
      timing.updateIncremental();
    }
    const auto scale = analysis::TechDesignScale::calibrate(design, timing);

    analysis::PhysicalFieldPort local_field;
    const analysis::PhysicalFieldPort* field = external_field;
    if (!field) {
      local_field.buildFromDesign(design, 32, 32);
      field = &local_field;
    } else if (!field->hasDensityGrid()) {
      // Preserve external congestion grid (e.g., FastEGR) while populating live density/potential.
      local_field = *field;
      local_field.buildFromDesign(design, 32, 32);
      field = &local_field;
    }

    int64_t max_bufs = 0;
    if (overrides.max_buffers.value_or(0) > 0) {
      max_bufs = *overrides.max_buffers;
    } else if (overrides.max_buffer_fraction.value_or(0.0) > 0.0) {
      max_bufs = std::max<int64_t>(
          1, static_cast<int64_t>(std::llround(
                 *overrides.max_buffer_fraction * static_cast<double>(alive_before))));
    } else {
      max_bufs = std::max<int64_t>(16, static_cast<int64_t>(alive_before / 10));
    }
    if (is_s5b1_w1 && cfg.discrete.s5b1_cone_opt_deferred_midplace) {
      max_bufs = std::max<int64_t>(max_bufs, std::max<int64_t>(256, alive_before / 8));
    }
    res.resolved_max_buffers = max_bufs;

    const bool do_design = (mode == "repair_design" || mode == "repair_design_then_timing" ||
                            mode == "midplace_unified" ||
                            (is_s5b1_w1 && cfg.discrete.s5b1_cone_opt_drv_repair));
    const bool do_timing = (mode == "repair_timing" || mode == "repair_design_then_timing" ||
                            mode == "midplace_unified");
    const bool do_resyn = (mode == "midplace_unified" || mode == "repair_design_then_timing");

    opt::CellCandidates candidates;
    candidates.build(design, timing, true);
    const auto dap = opt::DelayPenaltyTable::buildFromIeco(design, timing, scale.slew_typ);
    analysis::LocalConeEvaluator eval(session, parasitics, nullptr);

    // Compute clock-sink-proportional pre-CTS utilization reserve BEFORE S5B1 W1
    // ForwardSlew and RepairDesign so DRV repair cannot consume CTS clock-buffer whitespace
    // on FF/ICG-heavy dense dies (matches place_opt_unified).
    const double s5b1_base_max_u = gr_cfg.max_utilization;
    const double s5b1_chip_max_u = std::min(0.98, s5b1_base_max_u + 0.02);
    double s5b1_cts_reserve_du = 0.0;
    double s5b1_growth_ceiling = s5b1_base_max_u;
    if (do_s5b1_cone_opt || do_design) {
      const auto s5b1_cts_res =
          computePreCtsUtilizationReserve(design, timing, s5b1_chip_max_u);
      s5b1_cts_reserve_du = s5b1_cts_res.cts_reserve_du;
      s5b1_growth_ceiling = std::min(s5b1_base_max_u, s5b1_cts_res.growth_ceiling);
    }

    if (do_s5b1_cone_opt && is_s5b1_w1) {
      opt::ForwardSlewOptions fs_opts;
      fs_opts.check_hold = false;
      fs_opts.hold_margin_s = -1.0f;
      fs_opts.slew_ratio_thresh = std::min(0.85f, 1.0f - cfg.discrete.s5b1_cone_opt_slew_margin);
      fs_opts.cap_ratio_thresh = std::min(0.75f, 1.0f - cfg.discrete.s5b1_cone_opt_cap_margin);
      fs_opts.max_utilization = s5b1_growth_ceiling;
      fs_opts.max_passes = 1;
      fs_opts.max_edits = cfg.discrete.s5b1_cone_opt_deferred_midplace ? 512 : 256;
      const auto fs = opt::runForwardSlewPass(eval, scale, candidates, fs_opts);
      res.design_resized_count +=
          static_cast<int64_t>(fs.driver_upsizes) + static_cast<int64_t>(fs.load_downsizes);
    }

    if (do_design) {
      auto normMargin = [](double v) -> float {
        if (!std::isfinite(v) || v <= 0.0) return 0.0f;
        const double frac = (v > 1.0 && v < 100.0) ? (v / 100.0) : v;
        return static_cast<float>(std::clamp(frac, 0.0, 0.49));
      };
      opt::RepairDesignOptions rd_opts;
      rd_opts.pre_placement = false;
      rd_opts.slew_margin = overrides.slew_margin.has_value()
                                ? normMargin(*overrides.slew_margin)
                                : cfg.discrete.s5b1_cone_opt_slew_margin;
      rd_opts.cap_margin = overrides.cap_margin.has_value()
                               ? normMargin(*overrides.cap_margin)
                               : cfg.discrete.s5b1_cone_opt_cap_margin;
      if (overrides.max_wire_length.has_value() && *overrides.max_wire_length > 0.0) {
        rd_opts.max_wire_length_m = *overrides.max_wire_length;
      }
      if (overrides.max_fanout.has_value() && *overrides.max_fanout > 0) {
        rd_opts.max_fanout_override = static_cast<float>(*overrides.max_fanout);
      } else if (is_s5b1_w1 && cfg.discrete.s5b1_cone_opt_deferred_midplace) {
        rd_opts.max_fanout_override = 32.0f;
      }
      if (gr_cfg.max_fanout > 0.0f &&
          (rd_opts.max_fanout_override <= 0.0f || rd_opts.max_fanout_override > gr_cfg.max_fanout)) {
        rd_opts.max_fanout_override = gr_cfg.max_fanout;
      }
      if (s5b1_base_max_u > 0.0) {
        rd_opts.max_utilization = s5b1_growth_ceiling;
      }
      if (is_s5b1_w1 && cfg.discrete.s5b1_cone_opt_deferred_midplace) {
        rd_opts.max_passes = 2u;
        rd_opts.respect_dont_use = true;
        rd_opts.respect_dont_touch = true;
      }
      rd_opts.max_buffers = static_cast<uint32_t>(std::max<int64_t>(1, max_bufs));
      rd_opts.use_gr_routes = false;
      const auto rd = opt::runRepairDesign(session, parasitics, scale, nullptr, rd_opts);
      res.design_inserted_count = rd.inserted_buffers;
      res.design_resized_count += rd.resized_drivers;
      if (do_s5b1_cone_opt && (rd.inserted_buffers > 0 || rd.resized_drivers > 0)) {
        early_gr.sync(/*max_ovf_iters=*/1);
        if (!external_field || !external_field->hasDensityGrid()) {
          local_field.buildFromDesign(design, 32, 32);
        }
      }
    }

    float s5b1_wns_before_s = 0.0f;
    float s5b1_tns_before_s = 0.0f;
    float s5b1_wns_after_s = 0.0f;
    float s5b1_tns_after_s = 0.0f;
    double s5b1_area_budget_frac = 0.0;
    uint32_t s5b1_w1_vt_swaps = 0;
    opt::ConeOptResult s5b1_co;

    if (do_s5b1_cone_opt) {
      // Full-chip zero-area same-drive VT sweep in W1 (takes over Midplace SensOpt Tier 1
      // on the spread post-cold-GP coordinates before area-budgeted sizing).
      if (is_s5b1_w1 && cfg.discrete.s5b1_cone_opt_full_vt_sweep) {
        for (int vp = 0; vp < 2; ++vp) {
          const auto zp = opt::runZeroDispSameFootprintPolish(
              eval, candidates, /*hold_margin_s=*/-1.0f, /*max_swaps=*/4096u, 0.0f,
              /*vt_only_pin_identical=*/true);
          s5b1_w1_vt_swaps += zp.swapped;
          if (zp.swapped == 0) break;
        }
        if (s5b1_w1_vt_swaps > 0) {
          design.reconnectSupplies();
          early_gr.sync(/*max_ovf_iters=*/1);
        }
      }

      bool have_before_timing = false;
      const double cur_util_pre_ar = analysis::computePlaceableUtilization(design);
      const bool over_cts_ceiling = (cur_util_pre_ar > s5b1_growth_ceiling);
      if (cfg.discrete.s5b1_cone_opt_area_reclaim || over_cts_ceiling) {
        // Pre-CTS clocks are ideal (hold_margin_s = -1.0f): never let ideal-clock hold
        // jitter silently zero out S5B1 OverdriveTrim (`ar=0`)!
        // When util <= s5b1_growth_ceiling, run GP-safe OverdriveTrim only; when util
        // already exceeds the CTS-reserved ceiling, also reclaim bloated off-critical
        // drive widths (with VT protection) so CTS keeps legal headroom.
        opt::AreaRecoveryOptions ar_opts;
        ar_opts.run_overdrive_trim = true;
        ar_opts.run_positive_resize = over_cts_ceiling;
        ar_opts.run_delete_buffer = false;
        ar_opts.zero_displacement_only = false;
        ar_opts.clk_period_s = scale.clk_period;
        ar_opts.d_fo4_s = scale.d_fo4;
        ar_opts.hold_margin_s = -1.0f;
        ar_opts.slack_floor_s =
            (scale.clk_period > 0.0f) ? std::max(200e-12f, 0.10f * scale.clk_period) : 200e-12f;
        if (over_cts_ceiling) {
          ar_opts.protect_vt_below_slack_s =
              (scale.clk_period > 0.0f) ? std::max(300e-12f, 0.15f * scale.clk_period) : 300e-12f;
          ar_opts.max_edits = std::max<uint32_t>(256u, design.aliveInstCount() / 32u);
        } else {
          ar_opts.max_edits = 256u;
        }
        ar_opts.field_port = field;
        const auto ar = opt::runAreaRecovery(eval, candidates, ar_opts);
        res.area_reclaimed_count =
            static_cast<int64_t>(ar.overdrive_resized) +
            static_cast<int64_t>(ar.area_resized) +
            static_cast<int64_t>(ar.deleted_buffers);
        s5b1_wns_before_s = ar.wns_before_s;
        have_before_timing = true;
      }

      // Derive S5B1 window area budget purely from CTS-reserved utilization headroom
      // (`s5b1_growth_ceiling - cur_util`), smoothly decaying all the way to 0.0 (zero
      // hardcoded 0.4% floor) while keeping area-neutral / self-funding ConeOpt active.
      const double cur_util = analysis::computePlaceableUtilization(design);
      s5b1_area_budget_frac = cfg.discrete.s5b1_cone_opt_area_budget_fraction;
      if (s5b1_area_budget_frac > 0.0 && cur_util > 0.0) {
        const double headroom = std::max(0.0, s5b1_growth_ceiling - cur_util);
        const double headroom_share =
            (is_s5b1_w1 && cfg.discrete.s5b1_cone_opt_deferred_midplace) ? 0.65 : 0.50;
        const double allowed_du = std::min(headroom, headroom_share * headroom);
        s5b1_area_budget_frac =
            (cur_util > 0.05) ? std::min(0.25, allowed_du / cur_util) : allowed_du;
      } else {
        s5b1_area_budget_frac = 0.0;
      }

      opt::ConeOptOptions co_opts;
      co_opts.use_slack_loss_cones = cfg.discrete.s5b1_cone_opt_slack_loss_cones;
      co_opts.independent_topology_waves = cfg.discrete.s5b1_cone_opt_independent_topology_waves;
      co_opts.per_group_band = cfg.discrete.s5b1_cone_opt_per_group_band;
      co_opts.flow_ranking = cfg.discrete.s5b1_cone_opt_flow_ranking;
      co_opts.run_zero_disp_prepass = true;
      co_opts.run_wide_band = true;
      co_opts.run_tns_band = true;
      co_opts.run_wns_focus = true;
      co_opts.run_post_legalize_polish = false;
      co_opts.use_gr_routes = false;
      co_opts.allow_vg_rebuffer = true;
      co_opts.allow_clone = true;
      co_opts.allow_gate_move = true;
      co_opts.allow_endpoint_ff = true;
      co_opts.allow_load_downsize = true;
      co_opts.allow_chain_resize = true;
      co_opts.allow_unbuffer = true;
      co_opts.allow_tree_rebuffer =
          is_s5b1_w1 && cfg.discrete.s5b1_cone_opt_allow_tree_rebuffer;
      co_opts.allow_logic_restructure = false;
      co_opts.check_hold = false;
      co_opts.hold_margin_s = -1.0f;
      co_opts.enforce_area_budget = true;
      co_opts.max_area_growth_fraction = s5b1_area_budget_frac;
      co_opts.max_commits_per_phase =
          (s5b1_area_budget_frac > 0.0)
              ? std::max<uint32_t>(cfg.discrete.s5b1_cone_opt_max_commits_per_phase, 512u)
              : cfg.discrete.s5b1_cone_opt_max_commits_per_phase;
      co_opts.max_utilization =
          std::min(s5b1_base_max_u, std::max(cur_util, s5b1_growth_ceiling));
      co_opts.wns_focus_max_utilization = co_opts.max_utilization;
      co_opts.field_port = field;
      s5b1_co = opt::runConeOpt(eval, scale, candidates, dap.valid() ? &dap : nullptr, co_opts);
      if (is_s5b1_w1 && cfg.discrete.s5b1_cone_opt_full_vt_sweep &&
          (s5b1_co.wide_band_commits + s5b1_co.tns_band_commits + s5b1_co.wns_focus_commits) > 0) {
        const auto zp = opt::runZeroDispSameFootprintPolish(
            eval, candidates, /*hold_margin_s=*/-1.0f, /*max_swaps=*/4096u, 0.0f,
            /*vt_only_pin_identical=*/true);
        s5b1_w1_vt_swaps += zp.swapped;
        if (zp.swapped > 0) {
          design.reconnectSupplies();
          early_gr.sync(/*max_ovf_iters=*/1);
        }
      }
      res.timing_accepted_count =
          static_cast<int64_t>(s5b1_w1_vt_swaps) +
          static_cast<int64_t>(s5b1_co.zero_disp_commits) +
          static_cast<int64_t>(s5b1_co.wide_band_commits) +
          static_cast<int64_t>(s5b1_co.tns_band_commits) +
          static_cast<int64_t>(s5b1_co.wns_focus_commits) +
          static_cast<int64_t>(s5b1_co.polish_commits);
      res.moved_count = static_cast<int64_t>(s5b1_co.moved_cells);
      if (!have_before_timing) s5b1_wns_before_s = s5b1_co.wns_before_s;
      s5b1_tns_before_s = s5b1_co.tns_before_s;
      s5b1_wns_after_s = timing.globalMetrics().setup_wns;
      s5b1_tns_after_s = timing.globalMetrics().setup_tns;
    } else {
      if (do_resyn) {
        opt::AbcResynOptions ar_opts;
        ar_opts.field_port = field;
        ar_opts.max_cones = 6;
        const auto ar = opt::runAbcResyn(eval, scale, ar_opts);
        res.abc_cones_committed = ar.cones_committed;

        opt::RepeaterTreeOptOptions rt_opts;
        rt_opts.max_utilization = gr_cfg.max_utilization;
        rt_opts.field_port = field;
        rt_opts.use_gr_routes = false;
        // Preserve existing iDB instance identities during mid-GP repair so fine_eng's
        // live iSTA sparse timing snapshot never references deleted drivers!
        rt_opts.enable_dissolve = false;
        rt_opts.enable_parallel_single = false;
        rt_opts.enable_balanced_inv_tree = false;
        rt_opts.enable_balanced_buf_tree = false;
        rt_opts.enable_super_sink_dp = false;
        const auto rt = opt::runRepeaterTreeOpt(eval, scale, candidates, rt_opts);
        res.hfn_trees_committed = rt.trees_committed;
      }

      if (do_timing) {
        opt::GobiOptions g_opts;
        g_opts.use_gr_routes = false;
        g_opts.max_commits = static_cast<uint32_t>(std::min<int64_t>(max_bufs, 32));
        const auto gr = opt::runGobiBuffering(eval, scale, candidates, g_opts);

        opt::ConeOptOptions co_opts;
        co_opts.use_slack_loss_cones = cfg.discrete.s5b1_cone_opt_slack_loss_cones;
        co_opts.independent_topology_waves = cfg.discrete.s5b1_cone_opt_independent_topology_waves;
        co_opts.per_group_band = cfg.discrete.s5b1_cone_opt_per_group_band;
        co_opts.flow_ranking = cfg.discrete.s5b1_cone_opt_flow_ranking;
        co_opts.use_gr_routes = false;
        co_opts.max_utilization = gr_cfg.max_utilization;
        co_opts.wns_focus_max_utilization = co_opts.max_utilization;
        co_opts.allow_unbuffer = false;
        co_opts.allow_logic_restructure = false;
        co_opts.allow_tree_rebuffer = false;
        co_opts.field_port = field;
        const auto co = opt::runConeOpt(eval, scale, candidates, dap.valid() ? &dap : nullptr, co_opts);
        res.timing_accepted_count = gr.plans_committed + co.zero_disp_commits +
                                    co.wide_band_commits + co.tns_band_commits +
                                    co.wns_focus_commits + co.polish_commits;
        res.moved_count = static_cast<int64_t>(co.moved_cells);
      }
    }

    design.reconnectSupplies();
    alive_after = design.aliveInstCount();
    std::unordered_set<std::string> alive_names_after;
    alive_names_after.reserve(alive_after);
    for (uint32_t id = 0; id < design.numInstSlots(); ++id) {
      if (!design.isInstAlive(id)) continue;
      const std::string iname(design.instName(id));
      alive_names_after.insert(iname);
      const auto it = initial_masters_by_name.find(iname);
      if (it == initial_masters_by_name.end()) {
        ++res.created_count;
      } else {
        const ieco::MasterId new_m = design.instMaster(id);
        if (new_m != it->second) {
          ++res.resized_count;
          const std::string mname(design.masterName(new_m));
          auto nit = node_name_to_id.find(iname);
          if (nit != node_name_to_id.end()) {
            const auto msize = design.masterSize(new_m);
            const bool rot90 = ieco::isRightAngleOrient(design.instOrient(id));
            resized_rawdb_updates.push_back(
                {nit->second, mname, rot90 ? msize.h : msize.w, rot90 ? msize.w : msize.h});
            auto mit = libcell_name_to_id.find(mname);
            if (mit != libcell_name_to_id.end()) {
              res.resized_node_ids.push_back(nit->second);
              res.resized_target_cell_ids.push_back(mit->second);
            }
          }
        }
      }
    }
    for (const auto& [old_name, _] : initial_masters_by_name) {
      if (!alive_names_after.count(old_name)) {
        ++res.deleted_count;
      }
    }
    res.inserted_count = std::max<int64_t>(
        0, static_cast<int64_t>(alive_after) - static_cast<int64_t>(alive_before));

    if (early_gr.active()) {
      res.exact_egr_overflow = session.routing().totalOverflow();
      res.exact_egr_routed_nets = static_cast<int64_t>(design.aliveNetCount());
      // Sample peak per-GCell overflow across the die for hotspot-tail gating.
      const uint32_t gx = session.routing().gridSizeX();
      const uint32_t gy = session.routing().gridSizeY();
      const auto die = design.dieBox();
      double max_gcell_ovf = 0.0;
      if (gx > 0 && gy > 0 && die.xh > die.xl && die.yh > die.yl) {
        const uint32_t sx = std::max<uint32_t>(1u, gx / 64u);
        const uint32_t sy = std::max<uint32_t>(1u, gy / 64u);
        const double dx = static_cast<double>(die.xh - die.xl) / static_cast<double>(gx);
        const double dy = static_cast<double>(die.yh - die.yl) / static_cast<double>(gy);
        for (uint32_t ix = 0; ix < gx; ix += sx) {
          const int32_t cx = die.xl + static_cast<int32_t>((static_cast<double>(ix) + 0.5) * dx);
          for (uint32_t iy = 0; iy < gy; iy += sy) {
            const int32_t cy = die.yl + static_cast<int32_t>((static_cast<double>(iy) + 0.5) * dy);
            const double ov = static_cast<double>(session.routing().congestionOverflowAt({cx, cy}));
            if (ov > max_gcell_ovf) max_gcell_ovf = ov;
          }
        }
      }
      res.exact_egr_max_gcell_overflow = max_gcell_ovf;
    }
    if (do_s5b1_cone_opt) {
      const double wall_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - stage_t0).count();
      const double area_delta_pct =
          (s5b1_co.area_before_um2 > 0.0)
              ? 100.0 * (s5b1_co.area_after_um2 - s5b1_co.area_before_um2) / s5b1_co.area_before_um2
              : 0.0;
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(1)
          << "[S5B1-CONEOPT] mode=" << mode
          << " sta=" << (used_opensta ? "opensta" : "ista")
          << " rc_cal=" << (loaded_sizer_rc ? 1 : 0)
          << " cong_field=" << (field->hasCongestionGrid() ? 1 : 0)
          << " drv_rd=+" << res.design_inserted_count << "/" << res.design_resized_count
          << "(bud=" << max_bufs << ")"
          << " vt=" << s5b1_w1_vt_swaps
          << " wns=" << (s5b1_wns_before_s * 1e12f) << "->" << (s5b1_wns_after_s * 1e12f) << "ps"
          << " tns=" << (s5b1_tns_before_s * 1e9f) << "->" << (s5b1_tns_after_s * 1e9f) << "ns"
          << " ar=" << res.area_reclaimed_count
          << " co=" << res.timing_accepted_count
          << " (buf=" << s5b1_co.inserted_buffers
          << ",clone=" << s5b1_co.cloned_cells
          << ",move=" << s5b1_co.moved_cells
          << ",unbuf=" << s5b1_co.unbuffered_cells
          << ",rto=" << s5b1_co.tree_rebuf_commits
          << ",ld=" << s5b1_co.load_downsizes << ")"
          << " probes(ana=" << s5b1_co.analytical_probes
          << ",tri=" << s5b1_co.trial_probes
          << ",pb=" << s5b1_co.phase_b_proposals
          << ",rb=" << s5b1_co.wave_rollbacks << ")"
          << std::setprecision(2)
          << " area=" << (area_delta_pct >= 0.0 ? "+" : "") << area_delta_pct
          << "%(bud=" << (s5b1_area_budget_frac * 100.0)
          << "%,ceil=" << (s5b1_growth_ceiling * 100.0)
          << "%,cts_res=" << (s5b1_cts_reserve_du * 100.0) << "%)"
          << std::setprecision(1)
          << " diff=+" << res.created_count << "/-" << res.deleted_count
          << "/resize=" << res.resized_count
          << " wall_ms=" << wall_ms << "\n";
      std::clog << oss.str();
    }

    // Iron Law #2 (Exclusive Writer Protocol): flush & detach before rebuilding PlaceDB!
    session.flushAllAndDetach();
  }

  const bool topology_changed =
      (res.created_count > 0 || res.deleted_count > 0 || res.abc_cones_committed > 0);
  const bool any_mutation = (topology_changed || res.resized_count > 0 || res.moved_count > 0);
  const bool size_only = (!topology_changed && res.resized_count > 0 && res.moved_count == 0);
  res.size_only_inplace = size_only && skip_size_only_rebuild;
  if (res.size_only_inplace && placedb.timing) {
    // Verify every resized master transition is representable under the fixed runtime
    // Liberty arc schema; if any master changes conditional-arc schema (e.g. 1983->2201),
    // fall back cleanly to a full PlaceDB/Timing rebuild instead of crashing in-place sync.
    const auto& tm = *placedb.timing;
    const auto* arc_starts = tm.cell_id_2_arc_id_start.data.data();
    const int64_t cell_count = static_cast<int64_t>(tm.cell_id_2_arc_id_start.size()) - 1;
    const auto* flat_arc_info = tm.flat_libarc_info.data.data();
    const int64_t flat_arc_count =
        tm.flat_libarc_info.shape.size() == 2 ? tm.flat_libarc_info.shape[0] : 0;
    const int64_t arc_info_cols =
        tm.flat_libarc_info.shape.size() == 2 ? tm.flat_libarc_info.shape[1] : 0;
    const int32_t* check_types =
        (tm.flat_libarc_check_types.size() == flat_arc_count && flat_arc_count > 0)
            ? tm.flat_libarc_check_types.data.data()
            : nullptr;
    const int64_t check_type_count = check_types ? tm.flat_libarc_check_types.size() : 0;
    if (res.resized_node_ids.size() != static_cast<size_t>(res.resized_count) ||
        cell_count <= 0 || flat_arc_count <= 0 || arc_info_cols < 6) {
      res.size_only_inplace = false;
    } else {
      std::unordered_set<uint64_t> verified_pairs;
      for (size_t i = 0; i < res.resized_node_ids.size(); ++i) {
        const int64_t nid = res.resized_node_ids[i];
        const int64_t dst_cell = res.resized_target_cell_ids[i];
        if (nid < 0 || nid >= tm.inst_cell_id.size() || dst_cell < 0 || dst_cell >= cell_count) {
          res.size_only_inplace = false;
          break;
        }
        const int64_t src_cell = tm.inst_cell_id.data[static_cast<size_t>(nid)];
        if (src_cell == dst_cell) continue;
        const uint64_t key =
            (static_cast<uint64_t>(static_cast<uint32_t>(src_cell)) << 32) |
            static_cast<uint64_t>(static_cast<uint32_t>(dst_cell));
        if (!verified_pairs.insert(key).second) continue;
        try {
          (void)map_liberty_arc_transition_indices<int32_t>(
              src_cell, dst_cell, arc_starts, cell_count, flat_arc_info, arc_info_cols,
              check_types, check_type_count);
        } catch (const std::exception&) {
          res.size_only_inplace = false;
          break;
        }
      }
    }
  }

  if (res.size_only_inplace && !resized_rawdb_updates.empty()) {
    // Keep rawdb masters, physical dimensions, and pin offsets in sync with iDB
    // so downstream master-only incremental refreshes observe the resized cell geometry.
    apply_size_only_rawdb_updates(rawdb, resized_rawdb_updates, /*sync_from_idb=*/true);
  }

  if (any_mutation && (used_opensta || res.deleted_count > 0) &&
      cfg.timing.with_sta && ecc_placeopt_native::placeTimingActive() &&
      !cfg.io.design_inputs.lib_paths.empty()) {
    // Re-sync live iSTA with the edited iDB netlist when edits ran on OpenSTA
    // or deleted existing instances so PlaceDBTiming never sees stale netlist IDs.
    prepare_place_timing(cfg);
  }

  if (!defer_rebuild && !res.size_only_inplace && any_mutation) {
    python_interface::PlaceDBOptions opts;
    opts.with_sta = false;
    opts.include_clock_nets = true;
    rawdb = ecc_placeopt_native::buildPlaceDB(opts);
    if (cfg.timing.with_sta && ecc_placeopt_native::placeTimingActive()) {
      const bool model_only = cfg.io.design_inputs.timing_mode.empty() ||
                              cfg.io.design_inputs.timing_mode == "model_only";
      rawdb_timing = ecc_placeopt_native::buildPlaceDBTiming(rawdb, model_only);
    }
    placedb.rebuild(cfg, rawdb, rawdb_timing ? &*rawdb_timing : nullptr);
    res.rebuilt = true;
  }

  res.json = {
      {"status", res.status},
      {"mode", res.mode},
      {"backend", used_opensta ? "ieco_native_wave6_opensta" : "ieco_native_wave6"},
      {"inserted_count", res.inserted_count},
      {"created_count", res.created_count},
      {"deleted_count", res.deleted_count},
      {"resized_count", res.resized_count},
      {"moved_count", res.moved_count},
      {"area_reclaimed_count", res.area_reclaimed_count},
      {"design_inserted_count", res.design_inserted_count},
      {"design_resized_count", res.design_resized_count},
      {"timing_accepted_count", res.timing_accepted_count},
      {"abc_cones_committed", res.abc_cones_committed},
      {"hfn_trees_committed", res.hfn_trees_committed},
      {"resolved_max_buffers", res.resolved_max_buffers},
      {"size_only_inplace", res.size_only_inplace},
      {"rebuilt", res.rebuilt},
      {"topology_generation", topology_generation.value_or(placedb.topology_generation)},
      {"placement_snapshot_digest", placement_snapshot_digest},
  };
  if (!artifact_dir.empty()) {
    res.artifact_path = artifact_dir / "repair_buffering.json";
    write_stage_json(res.artifact_path, res.json);
  }
  return res;
}

RepairBufferingStageResult reenter_after_repair_buffering(
    NonLinearPlace& placer,
    PlaceOptConfig& cfg,
    MacroPlaceDB& placedb,
    python_interface::PlaceDB& rawdb,
    std::optional<python_interface::PlaceDBTiming>& rawdb_timing,
    std::unique_ptr<PlacementLegalizer>* out_terminal_legalizer,
    bool sync_from_idb) {
  auto stage = run_repair_buffering_stage(
      cfg, placedb, rawdb, rawdb_timing,
      cfg.repair.repair_buffering_mode.empty() ? "repair_design_then_timing"
                                               : cfg.repair.repair_buffering_mode,
      3000, cfg.repair.overrides, {}, {}, placedb.topology_generation,
      /*skip_size_only_rebuild=*/false, /*defer_rebuild=*/false, sync_from_idb);

  if (cfg.gp.legalize_flag || cfg.gp.detailed_place_flag) {
    auto leg = std::make_unique<PlacementLegalizer>(cfg, placedb);
    const auto lr = leg->run(cfg, placedb);
    NonLinearPlace::Result nlp_res;
    nlp_res.rsmt_wl = lr.rsmt_wl;
    nlp_res.hpwl = lr.hpwl;
    nlp_res.status = lr.status;
    stage.legalize_result = nlp_res;
    if (out_terminal_legalizer) {
      *out_terminal_legalizer = std::move(leg);
    } else {
      placer.pos = leg->pos;
      placer.data_collections = std::move(leg->data_collections);
      placer.legality_check_op = std::move(leg->legality_check_op);
    }
  }
  return stage;
}

RepairBufferingStageResult reenter_after_repair_buffering(PlacementEngine& engine,
                                                          bool sync_from_idb) {
  TORCH_CHECK(engine.placer != nullptr, "reenter_after_repair_buffering requires active placer");
  return reenter_after_repair_buffering(
      *engine.placer, engine.cfg, engine.placedb, engine.rawdb, engine.rawdb_timing,
      nullptr, sync_from_idb);
}

PreplaceAreaRecoveryResult recoverPreplaceOverUtilization(
    ieco::EcoSession& session,
    double trigger_util,
    double target_util,
    bool respect_dont_touch,
    const UnifiedFlowConfig& rc_cfg) {
  PreplaceAreaRecoveryResult out;
  if (!session.design().isAttached() || !session.timing().isAttached()) return out;
  auto& design = session.design();
  auto& timing = session.timing();
  const double placeable_um2 = analysis::computePlaceableAreaUm2(design);
  const double util0 = analysis::computePlaceableUtilization(design);
  out.util_before = util0;
  out.util_after = util0;
  if (!std::isfinite(util0) || placeable_um2 <= 0.0 || util0 <= trigger_util) {
    return out;
  }
  out.triggered = true;
  const double eff_target = std::clamp(target_util, 0.50, 0.975);
  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
  const double inv_dbu2 = 1.0 / (dbu * dbu);

  analysis::ParasiticEstimator parasitics(design, timing, nullptr,
                                          buildParasiticEstimatorOptions(rc_cfg));
  parasitics.estimateAllPlacementRc();
  timing.updateIncremental();
  opt::CellCandidates candidates;
  candidates.build(design, timing, /*respect_dont_use=*/true);

  // Pass 1: bounded timing-safe AreaRecovery when slightly above trigger_util
  // (for severe over-utilization > 99%, jump directly to fast batch Pass 2).
  if (util0 <= 0.99) {
    analysis::LocalConeEvaluator eval(session, parasitics, nullptr);
    opt::AreaRecoveryOptions ar_opts;
    ar_opts.run_overdrive_trim = true;
    ar_opts.run_positive_resize = true;
    ar_opts.run_delete_buffer = true;
    ar_opts.zero_displacement_only = false;
    ar_opts.slack_floor_s = 0.0f;
    ar_opts.max_edits = std::max<uint32_t>(512u, design.aliveInstCount() / 16u);
    ar_opts.max_overdrive_candidates = 0;  // auto-scaled with max_edits
    ar_opts.max_downsize_candidates = 0;   // auto-scaled with max_edits
    ar_opts.max_buffer_candidates = 0;     // auto-scaled with max_edits
    const auto ar = opt::runAreaRecovery(eval, candidates, ar_opts);
    out.ar_edits = static_cast<int64_t>(ar.overdrive_resized) +
                   static_cast<int64_t>(ar.area_resized) +
                   static_cast<int64_t>(ar.deleted_buffers);
    if (out.ar_edits > 0) {
      design.reconnectSupplies();
      parasitics.estimateAllPlacementRc();
      timing.updateIncremental();
    }
  }

  double cur_util = analysis::computePlaceableUtilization(design);
  double cur_area_um2 = cur_util * placeable_um2;
  const double target_area_um2 = eff_target * placeable_um2;

  // Pass 2: slack-prioritized stepwise downsizing (highest-slack / least-critical first)
  auto isClockNetworkInst = [&](ieco::InstId id) -> bool {
    for (ieco::PinId p : design.instPins(id)) {
      if (!design.isPinAlive(p)) continue;
      if (timing.isClockPin(p)) return true;
      const ieco::NetId n = design.pinNet(p);
      if (n != ieco::kInvalidId && design.isNetAlive(n) &&
          (design.isClockNet(n) || timing.isClockNet(n))) {
        return true;
      }
    }
    return false;
  };

  for (int round = 0; round < 8 && cur_area_um2 > target_area_um2; ++round) {
    const bool allow_seq = (round >= 5);
    struct DownCand {
      ieco::InstId inst;
      ieco::MasterId target;
      float slack_s;
      double area_save_um2;
    };
    std::vector<DownCand> cands;
    cands.reserve(design.aliveInstCount() / 2);

    for (uint32_t id = 0; id < design.numInstSlots(); ++id) {
      if (!design.isInstAlive(id) || design.isInstFixed(id) || design.isInstProtected(id)) continue;
      if (respect_dont_touch && design.isInstDontTouch(id)) continue;
      const ieco::MasterId cur_m = design.instMaster(id);
      if (!design.isMasterCore(cur_m) || design.isMasterFiller(cur_m) ||
          design.isMasterEndcap(cur_m) || design.isMasterWelltap(cur_m)) {
        continue;
      }
      const bool is_seq = design.isInstSequential(id);
      if (!allow_seq && (is_seq || isClockNetworkInst(id))) continue;
      if (allow_seq && !is_seq && isClockNetworkInst(id)) continue;

      const auto* cur_info = candidates.info(cur_m);
      const auto cur_sz = design.masterSize(cur_m);
      const double cur_a = static_cast<double>(cur_sz.w) * static_cast<double>(cur_sz.h) * inv_dbu2;

      // Pick the largest strictly-smaller equivalent master (1-step gradual downsize),
      // preferring the same VT class first to minimize delay impact.
      ieco::MasterId best_same_vt = ieco::kInvalidId;
      double best_same_vt_area = -1.0;
      ieco::MasterId best_any = ieco::kInvalidId;
      double best_any_area = -1.0;
      for (ieco::MasterId cand_m : candidates.equivMasters(cur_m)) {
        if (cand_m == cur_m) continue;
        const auto sz = design.masterSize(cand_m);
        const double ca = static_cast<double>(sz.w) * static_cast<double>(sz.h) * inv_dbu2;
        if (ca >= cur_a - 1e-6) continue;
        const auto* ci = candidates.info(cand_m);
        if (cur_info && ci && ci->vt_rank == cur_info->vt_rank) {
          if (ca > best_same_vt_area) {
            best_same_vt_area = ca;
            best_same_vt = cand_m;
          }
        }
        if (ca > best_any_area) {
          best_any_area = ca;
          best_any = cand_m;
        }
      }
      const ieco::MasterId target_m = (best_same_vt != ieco::kInvalidId) ? best_same_vt : best_any;
      if (target_m == ieco::kInvalidId) continue;
      const double target_a = (best_same_vt != ieco::kInvalidId) ? best_same_vt_area : best_any_area;
      const double save_um2 = cur_a - target_a;
      if (save_um2 <= 1e-6) continue;

      float worst_sl = std::numeric_limits<float>::infinity();
      for (ieco::PinId p : design.instPins(id)) {
        if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kOutput) continue;
        const float sl = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
        if (std::isfinite(sl) && std::abs(sl) < 1e15f) {
          worst_sl = std::min(worst_sl, sl);
        }
      }
      cands.push_back({id, target_m, worst_sl, save_um2});
    }

    if (cands.empty()) break;
    std::stable_sort(cands.begin(), cands.end(), [](const DownCand& a, const DownCand& b) {
      const bool a_inf = !std::isfinite(a.slack_s);
      const bool b_inf = !std::isfinite(b.slack_s);
      if (a_inf != b_inf) return a_inf;
      if (!a_inf && std::abs(a.slack_s - b.slack_s) > 1e-12f) return a.slack_s > b.slack_s;
      return a.area_save_um2 > b.area_save_um2;
    });

    int64_t round_edits = 0;
    for (const auto& c : cands) {
      if (cur_area_um2 <= target_area_um2) break;
      if (design.replaceMaster(c.inst, c.target)) {
        cur_area_um2 -= c.area_save_um2;
        ++out.forced_downsizes;
        ++round_edits;
      }
    }
    if (round_edits == 0) break;
    design.reconnectSupplies();
    cur_util = analysis::computePlaceableUtilization(design);
    cur_area_um2 = cur_util * placeable_um2;
    if (cur_area_um2 > target_area_um2) {
      timing.updateIncremental();
    }
  }

  out.util_after = analysis::computePlaceableUtilization(design);
  std::clog << "[PREPLACE-AREA] recovered over-utilization: "
            << std::fixed << std::setprecision(2)
            << (out.util_before * 100.0) << "% -> " << (out.util_after * 100.0)
            << "% (target=" << (eff_target * 100.0) << "%, ar_edits=" << out.ar_edits
            << ", downsizes=" << out.forced_downsizes << ")\n";
  return out;
}

}  // namespace ecc_placeopt::flows
