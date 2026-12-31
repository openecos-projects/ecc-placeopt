// SPDX-License-Identifier: MIT
#include "ecc_placeopt/flows/ccopt_unified.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <unordered_map>
#include <vector>

#include "PlaceoptSession.h"
#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/clock/cts_driver.hpp"
#include "ecc_placeopt/clock/useful_skew.hpp"
#include "ecc_placeopt/legalizer/incremental_abacus.hpp"
#include "ecc_placeopt/legalizer/legalize_core.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/candidates/delay_penalty.hpp"
#include "ecc_placeopt/opt/repair/area_recovery.hpp"
#include "ecc_placeopt/opt/repair/cone_opt.hpp"
#include "ecc_placeopt/opt/repair/repair_design.hpp"
#include "ecc_placeopt/opt/repair/repair_hold.hpp"
#include "ecc_placeopt/opt/repair/repair_setup.hpp"
#include "ecc_placeopt/opt/repair/repeater_tree_opt.hpp"
#include "ecc_placeopt/opt/resyn/and_or_path_restructurer.hpp"

namespace ecc_placeopt::flows {
namespace {

bool shouldRunStage(UnifiedStage stage, const UnifiedFlowConfig& cfg) {
  return cfg.resume_from == UnifiedStage::kNone ||
         static_cast<uint8_t>(stage) >= static_cast<uint8_t>(cfg.resume_from);
}

bool shouldStopAfter(UnifiedStage stage, const UnifiedFlowConfig& cfg) {
  return cfg.stop_after != UnifiedStage::kNone && cfg.stop_after == stage;
}

}  // namespace

CcoptUnifiedResult runCcoptUnified(ieco::EcoSession& session,
                                   analysis::ParasiticEstimator& parasitics,
                                   analysis::TechDesignScale& scale,
                                   analysis::PhysicalFieldPort& field_port,
                                   const UnifiedFlowConfig& cfg,
                                   UnifiedFlowTelemetry& telemetry) {
  CcoptUnifiedResult res;
  if (!session.design().isAttached() || !session.timing().isAttached()) {
    return res;
  }

  // Stage 4: Thin iCTS invocation (Exclusive Writer Lifecycle Protocol)
  if (cfg.enable_cts && shouldRunStage(UnifiedStage::kCts, cfg)) {
    const FlowStageProgress stage_progress{cfg, telemetry, "cts"};
    if (!stage_progress.start()) return res;
    const auto t0 = std::chrono::steady_clock::now();
    std::filesystem::path pre_cts_latency_file;
    clock::PreCtsUsefulSkewResult pre_cts_plan;
    if (cfg.enable_pre_cts_useful_skew && !cfg.cts_config_file.empty()) {
      // Solve bidirectional, hold-safe Pre-CTS target clock arrival offsets under 3D ExactEgr RC
      // so iCTS builds a skew-aware clock tree directly instead of post-GR leaf buffer patching.
      EarlyExactEgrScope pre_cts_gr(session, parasitics, cfg, /*route_clock_nets=*/false,
                                    "pre_cts_uskew");
      if (!pre_cts_gr.active()) {
        parasitics.estimateAllPlacementRc(/*include_clocks=*/false);
        session.timing().updateIncremental();
      }
      clock::PreCtsUsefulSkewOptions pre_opts;
      pre_opts.max_early_pull_s = std::max(0.0, cfg.pre_cts_uskew_max_pull_ps) * 1e-12;
      pre_opts.max_late_push_s = std::max(0.0, cfg.pre_cts_uskew_max_push_ps) * 1e-12;
      pre_opts.respect_dont_use = cfg.respect_dont_use;
      pre_opts.hold_margin_s = std::max(cfg.hold_margin_s, 10e-12f);
      pre_opts.ocv_hold_factor = 1.05;
      // On whitespace-rich failing designs with RepairHold enabled, allow bounded buffered
      // hold-debt borrowing alongside density-independent Tier-1 zero-area Liberty hold swaps.
      if (cfg.enable_hold_repair) {
        const double pre_util = analysis::computePlaceableUtilization(session.design());
        const double pre_headroom =
            std::clamp((cfg.max_utilization - 0.035 - pre_util) / 0.06, 0.0, 1.0);
        const auto pre_m = session.timing().globalMetrics();
        const double pre_T =
            std::max(1e-10, static_cast<double>(session.timing().primaryClockPeriod()));
        if (pre_m.setup_wns < -50e-12f && pre_headroom > 0.0) {
          pre_opts.max_repairable_hold_deficit_s =
              std::clamp(0.18 * std::abs(static_cast<double>(pre_m.setup_wns)), 0.0,
                         0.075 * pre_T) *
              pre_headroom;
        }
      }
      pre_cts_plan = clock::planPreCtsUsefulSkew(session, pre_opts);
      if (pre_cts_plan.active && !pre_cts_plan.pin_offsets_ns.empty()) {
        const std::filesystem::path out_dir =
            cfg.cts_work_dir.empty() ? cfg.cts_config_file.parent_path() : cfg.cts_work_dir;
        std::filesystem::create_directories(out_dir);
        const std::filesystem::path lat_path = out_dir / "pre_cts_sink_latencies.json";
        std::ofstream lout(lat_path);
        if (lout) {
          lout << std::fixed << std::setprecision(6) << "{\n";
          bool first = true;
          for (const auto& [pin_name, off_ns] : pre_cts_plan.pin_offsets_ns) {
            if (!first) lout << ",\n";
            first = false;
            lout << "  \"";
            for (char ch : pin_name) {
              if (ch == '\\' || ch == '"') lout << '\\';
              lout << ch;
            }
            lout << "\": " << off_ns;
          }
          lout << "\n}\n";
          lout.close();
          pre_cts_latency_file = lat_path;
        }
      }
    }
    clock::CtsDriverOptions cts_opts;
    cts_opts.config_file = cfg.cts_config_file;
    cts_opts.work_dir = cfg.cts_work_dir;
    cts_opts.sink_latency_file = pre_cts_latency_file;
    cts_opts.min_corner_lib_paths = cfg.min_corner_lib_paths;
    cts_opts.timing_backend = cfg.timing_backend;
    cts_opts.opensta_config = cfg.opensta_config;
    cts_opts.allow_skip_when_no_config = !cfg.require_cts_config;
    cts_opts.respect_dont_use = cfg.respect_dont_use;
    cts_opts.propagate_clocks = cfg.clock_policy != ClockPolicy::kIdeal &&
                                cfg.clock_policy != ClockPolicy::kNone;
    cts_opts.captab_file = cfg.captbl_file;
    cts_opts.rc_temperature_c = cfg.late_temperature_c;
    if (stage_progress.cancelled()) return res;
    const auto cts_res = clock::runCtsWithLifecycle(session, parasitics, cts_opts);
    res.invoked_icts = cts_res.invoked_icts;
    telemetry.invoked_icts = telemetry.invoked_icts || cts_res.invoked_icts;
    if (stage_progress.cancelled()) return res;
    if (!cts_res.ok) {
      stage_progress.finish(cts_res.message.empty() ? "ccopt_unified_failed" : cts_res.message);
      return res;
    }
    if (!cfg.dont_use_patterns.empty()) {
      applyDontUsePatterns(session.design(), cfg.dont_use_patterns);
    }
    if (cfg.max_fanout > 0.0f) {
      session.timing().setDesignMaxFanout(cfg.max_fanout);
    }
    // Legalize post-CTS clock buffer/cell overlaps cleanly (matches 08_legalization_dreamplace).
    if (!legalizer::checkPlacement(session.design()).legal()) {
      legalizer::legalizeRepairPlacement(session.design());
    }
    session.design().reconnectSupplies();
    parasitics.estimateAllPlacementRc(/*include_clocks=*/true);
    session.timing().updateIncremental();
    scale = analysis::TechDesignScale::calibrate(session.design(), session.timing());
    // Repair slew-violating clock-gating cells (incl. unowned/generated-clock ICGs like
    // heavily loaded ICG cells) and their direct CK drivers right after CTS.
    {
      const auto icg_slew = clock::repairClockGateSlews(
          session, parasitics, scale, cfg.max_utilization, cfg.respect_dont_use);
      if (icg_slew.icgs_upsized > 0 || icg_slew.ck_drivers_upsized > 0) {
        if (!legalizer::checkPlacement(session.design()).legal()) {
          legalizer::legalizeRepairPlacement(session.design());
        }
        session.design().reconnectSupplies();
        parasitics.estimateAllPlacementRc(/*include_clocks=*/true);
        session.timing().updateIncremental();
      }
    }

    if (stage_progress.cancelled()) return res;
    // Record post-CTS target-vs-realized arrival telemetry and total clock-tree capacitance
    // on propagated clocks.
    {
      const auto& dview = session.design();
      const auto& tview = session.timing();
      double total_clk_cap_f = 0.0;
      uint32_t clk_nets = 0;
      for (uint32_t nid = 0; nid < dview.numNetSlots(); ++nid) {
        if ((nid % 4096 == 0) && stage_progress.cancelled()) return res;
        if (!dview.isNetAlive(nid)) continue;
        if (!dview.isClockNet(nid) && !tview.isClockNet(nid)) continue;
        ++clk_nets;
        const float c = tview.netTotalCap(nid, ieco::CornerMode::kLate);
        if (std::isfinite(c) && c > 0.0f) total_clk_cap_f += static_cast<double>(c);
      }
      if (pre_cts_plan.active && !pre_cts_plan.pin_offsets_ns.empty()) {
        std::vector<double> nominal_seq_arrs;
        std::vector<double> nominal_icg_arrs;
        std::vector<std::pair<double, double>> target_real_pairs;
        target_real_pairs.reserve(pre_cts_plan.pin_offsets_ns.size());
        for (uint32_t iid = 0; iid < dview.numInstSlots(); ++iid) {
          if ((iid % 4096 == 0) && stage_progress.cancelled()) return res;
          if (!dview.isInstAlive(iid)) continue;
          const ieco::MasterId mid = dview.instMaster(iid);
          const bool is_icg = (mid != ieco::kInvalidId && tview.isMasterClockGating(mid));
          const bool is_seq = dview.isInstSequential(iid);
          if (!is_seq && !is_icg) {
            continue;
          }
          const std::string_view iname = dview.instName(iid);
          for (ieco::PinId pid : dview.instPins(iid)) {
            if (!dview.isPinAlive(pid) || dview.pinDir(pid) != ieco::PinDir::kInput ||
                !tview.isClockPin(pid)) {
              continue;
            }
            // Match active rising clock edge used by pre_cts_plan (falling back to falling edge
            // only on falling-edge-only pins) so dual-edge clock pins never mix +T/2 fall latency.
            const float ar = tview.pinArrival(pid, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
            const float af = tview.pinArrival(pid, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
            double arr_s = std::numeric_limits<double>::quiet_NaN();
            if (std::isfinite(ar)) arr_s = double(ar);
            else if (std::isfinite(af)) arr_s = double(af);
            if (!std::isfinite(arr_s)) continue;
            std::string full_pin(iname);
            full_pin.push_back('/');
            full_pin.append(dview.pinTermName(pid));
            auto it = pre_cts_plan.pin_offsets_ns.find(full_pin);
            if (it != pre_cts_plan.pin_offsets_ns.end()) {
              target_real_pairs.emplace_back(it->second * 1e-9, arr_s);
            } else if (is_seq && !is_icg) {
              nominal_seq_arrs.push_back(arr_s);
            } else {
              nominal_icg_arrs.push_back(arr_s);
            }
          }
        }
        if (!target_real_pairs.empty()) {
          auto& nominal_arrs = !nominal_seq_arrs.empty() ? nominal_seq_arrs : nominal_icg_arrs;
          double ref_arr_s = 0.0;
          if (!nominal_arrs.empty()) {
            auto mid_it = nominal_arrs.begin() + static_cast<std::ptrdiff_t>(nominal_arrs.size() / 2);
            std::nth_element(nominal_arrs.begin(), mid_it, nominal_arrs.end());
            ref_arr_s = *mid_it;
          } else {
            double sum_diff = 0.0;
            for (const auto& [t_s, a_s] : target_real_pairs) sum_diff += (a_s - t_s);
            ref_arr_s = sum_diff / static_cast<double>(target_real_pairs.size());
          }
          double t_min = std::numeric_limits<double>::infinity();
          double t_max = -std::numeric_limits<double>::infinity();
          double r_at_tmin = 0.0, r_at_tmax = 0.0;
          double r_min = std::numeric_limits<double>::infinity();
          double r_max = -std::numeric_limits<double>::infinity();
          double abs_err_sum = 0.0;
          std::vector<double> abs_errs;
          abs_errs.reserve(target_real_pairs.size());
          for (const auto& [t_s, a_s] : target_real_pairs) {
            const double r_s = a_s - ref_arr_s;
            if (t_s < t_min) { t_min = t_s; r_at_tmin = r_s; }
            if (t_s > t_max) { t_max = t_s; r_at_tmax = r_s; }
            r_min = std::min(r_min, r_s);
            r_max = std::max(r_max, r_s);
            const double err = std::abs(r_s - t_s);
            abs_err_sum += err;
            abs_errs.push_back(err);
          }
          std::sort(abs_errs.begin(), abs_errs.end());
          const double mae_ps = (abs_err_sum / static_cast<double>(abs_errs.size())) * 1e12;
          const double p90_ps =
              abs_errs[std::min(abs_errs.size() - 1, (abs_errs.size() * 9) / 10)] * 1e12;
          const double max_ps = abs_errs.back() * 1e12;
          const double target_span_ps = (t_max - t_min) * 1e12;
          const double delivered_span_ps = (r_at_tmax - r_at_tmin) * 1e12;
          const double delivery_ratio =
              (target_span_ps > 1.0) ? (delivered_span_ps / target_span_ps) : 1.0;
          std::clog << "[iECO-CTS-REALIZE] scheduled=" << pre_cts_plan.pin_offsets_ns.size()
                    << " matched=" << target_real_pairs.size()
                    << " target_ps=[" << (t_min * 1e12) << "," << (t_max * 1e12) << "]"
                    << " realized_ps=[" << (r_min * 1e12) << "," << (r_max * 1e12) << "]"
                    << " delivered_span_ps=" << delivered_span_ps
                    << "/" << target_span_ps
                    << " delivery=" << std::fixed << std::setprecision(3) << delivery_ratio
                    << " mae_ps=" << std::setprecision(1) << mae_ps
                    << " p90_err_ps=" << p90_ps
                    << " max_err_ps=" << max_ps
                    << " clk_nets=" << clk_nets
                    << " clk_cap_pf=" << std::setprecision(3) << (total_clk_cap_f * 1e12) << "\n";
        }
      } else {
        std::clog << "[iECO-CTS-REALIZE] scheduled=0 clk_nets=" << clk_nets
                  << " clk_cap_pf=" << std::fixed << std::setprecision(3)
                  << (total_clk_cap_f * 1e12) << "\n";
      }
    }

    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    auto st = captureStageTelemetry(session, "cts", ms);
    if (!cfg.checkpoint_dir.empty()) {
      if (!saveStageCheckpoint(session, cfg.checkpoint_dir, "cts", cfg.min_corner_lib_paths, &st)) {
        stage_progress.finish("failed to write cts checkpoint");
        return res;
      }
    }
    telemetry.stages.push_back(std::move(st));
    if (!stage_progress.finish()) return res;
    if (shouldStopAfter(UnifiedStage::kCts, cfg)) {
      res.stopped_early = true;
      telemetry.stopped_after = "cts";
    }
  }

  // A Post-CTS stop implies optimization only when the caller did not disable it.
  const bool run_post_cts = cfg.enable_post_cts_opt ||
                            (!cfg.explicit_post_cts_opt && shouldStopAfter(UnifiedStage::kPostCts, cfg));
  if (!res.stopped_early && run_post_cts && shouldRunStage(UnifiedStage::kPostCts, cfg)) {
    const FlowStageProgress stage_progress{cfg, telemetry, "post_cts"};
    if (!stage_progress.start()) return res;
    const auto t0 = std::chrono::steady_clock::now();
    if (cfg.post_cts_coneopt_only && !legalizer::checkPlacement(session.design()).legal()) {
      stage_progress.finish("post_cts requires legal input placement");
      std::cerr << "[iECO-POSTCTS-CONEOPT] Input placement must be legal\n";
      return res;
    }
    field_port.buildFromDesign(session.design(), 32, 32);

    // Attach fast 3D ExactEgr for Post-CTS (routing clock nets too when propagated)
    // unless running standalone post_cts_coneopt_only controlled RC/SPEF benchmark mode.
    std::unique_ptr<EarlyExactEgrScope> early_gr;
    if (!cfg.post_cts_coneopt_only) {
      early_gr = std::make_unique<EarlyExactEgrScope>(
          session, parasitics, cfg,
          /*route_clock_nets=*/session.timing().isPropagatedClock(), "post_cts");
    }
    const bool gr_active = early_gr && early_gr->active();

    opt::CellCandidates candidates;
    candidates.build(session.design(), session.timing(), cfg.respect_dont_use);
    const auto dap = opt::DelayPenaltyTable::buildFromIeco(
        session.design(), session.timing(), scale.slew_typ);

    legalizer::IncrementalAbacus abacus;
    abacus.init(session.design());
    analysis::LocalConeEvaluator eval(session, parasitics, &abacus);
    auto curWnsPs = [&]() -> double {
      return static_cast<double>(session.timing().globalMetrics().setup_wns) * 1e12;
    };
    const double wns_init_ps = curWnsPs();
    if (cfg.post_cts_coneopt_only) {
      const auto init = session.timing().globalMetrics();
      std::clog << "[iECO-POSTCTS-CONEOPT-INPUT] propagated="
                << session.timing().isPropagatedClock()
                << " wns_ps=" << wns_init_ps << " tns_ps=" << init.setup_tns * 1e12f
                << " slew=" << init.slew_violations << " cap=" << init.cap_violations
                << " signal_r_ohm_per_m=" << parasitics.effectiveSignalResOhmPerM()
                << " signal_c_f_per_m=" << parasitics.effectiveSignalCapFPerM() << '\n';
    }
    // Pre-RepairHold setup guard: floor global hold at 0.0s (matches ecc-sizer-refactor
    // local_cone_evaluator.cpp:2942) with enforce_local_hold_floor=false so +1..+50ps
    // positive-hold pins NEVER freeze setup while preventing new hold cliffs & tradeoff bloat!
    const float pre_hold_setup_margin_s = 0.0f;

    // 5.1 Post-CTS DRV repair
    if (!cfg.post_cts_coneopt_only) {
      opt::RepairDesignOptions rd_opts;
      rd_opts.pre_placement = false;
      rd_opts.slew_margin = cfg.slew_margin;
      rd_opts.cap_margin = cfg.cap_margin;
      rd_opts.max_utilization = cfg.max_utilization;
      rd_opts.respect_dont_use = cfg.respect_dont_use;
      rd_opts.respect_dont_touch = cfg.respect_dont_touch;
      rd_opts.use_gr_routes = false;
      const auto rd = opt::runRepairDesign(session, parasitics, scale, &abacus, rd_opts);
      res.post_cts_drv_buffers = rd.inserted_buffers;
      if (gr_active) early_gr->sync(/*max_ovf_iters=*/2);
    }
    const double wns_rd_ps = curWnsPs();
    if (stage_progress.cancelled()) return res;

    // 5.1b Pre-ConeOpt redundant buffer-chain dissolve (remove stacked midplace/RD buffers
    //      BEFORE ConeOpt upsizes them!)
    opt::RepeaterTreeOptResult pre_rto_res;
    if (!cfg.post_cts_coneopt_only && session.timing().globalMetrics().setup_wns < 0.0f) {
      opt::RepeaterTreeOptOptions diss_opts;
      diss_opts.max_utilization = cfg.max_utilization;
      diss_opts.hold_margin_s = pre_hold_setup_margin_s;
      diss_opts.use_gr_routes = false;
      diss_opts.enable_dissolve = true;
      diss_opts.enable_parallel_single = false;
      diss_opts.enable_balanced_inv_tree = false;
      diss_opts.enable_balanced_buf_tree = false;
      diss_opts.enable_super_sink_dp = false;
      diss_opts.enable_compact_hfn_tree = false;
      diss_opts.enable_dual_polarity_vg = false;
      diss_opts.enable_critical_branch_bypass = false;
      diss_opts.include_unbuffered_hfn = false;
      diss_opts.max_trees = 128;
      diss_opts.max_commits = 64;
      diss_opts.field_port = &field_port;
      pre_rto_res = opt::runRepeaterTreeOpt(eval, scale, candidates, diss_opts);
    }
    const double wns_rto1_ps = curWnsPs();

    // 5.1c Post-CTS hold-safe wave-batched restructuring (dual-polarity low-stack +
    //      arrival-skewed fanout-cone cloning on propagated-clock critical paths,
    //      followed immediately by Post-CTS ConeOpt co-sizing).
    if (!cfg.post_cts_coneopt_only && session.timing().globalMetrics().setup_wns < 0.0f) {
      const auto post_cts_resyn = opt::runPostCtsWaveResyn(
          eval, scale, candidates, cfg.max_utilization, pre_hold_setup_margin_s, &field_port);
      if (post_cts_resyn.commits > 0 && gr_active) {
        early_gr->sync(/*max_ovf_iters=*/2);
      }
    }

    // 5.2 Post-CTS Setup ConeOpt (utilization-aware area weight & cloning guard so dense
    //     post-CTS designs keep whitespace headroom for Global Route & Post-GR!)
    double post_cts_util = 0.0;
    opt::ConeOptResult co_res;
    {
      post_cts_util = analysis::computePlaceableUtilization(session.design());

      opt::ConeOptOptions co_opts;
      co_opts.use_slack_loss_cones = cfg.coneopt_slack_loss_cones;
      co_opts.independent_topology_waves = cfg.coneopt_independent_topology_waves;
      co_opts.per_group_band = cfg.coneopt_per_group_band;
      co_opts.flow_ranking = cfg.coneopt_flow_ranking;
      co_opts.hold_margin_s = pre_hold_setup_margin_s;
      co_opts.use_gr_routes = false;
      co_opts.max_utilization = cfg.max_utilization;
      co_opts.wns_focus_max_utilization = cfg.max_utilization;
      co_opts.max_commits_per_phase = std::max<uint32_t>(512u, session.design().aliveInstCount() / 10u);
      co_opts.field_port = &field_port;
      const double post_cts_ovf =
          (gr_active && session.routing().isAttached()) ? session.routing().totalOverflow() : 0.0;
      const double alive_nets_cts =
          std::max(1.0, static_cast<double>(session.design().aliveNetCount()));
      const bool post_cts_congested = (post_cts_ovf >= std::max(500.0, 0.02 * alive_nets_cts));
      const double cts_headroom = std::max(0.0, cfg.max_utilization - post_cts_util);
      // Gate Post-CTS structural operators purely by physical utilization headroom and live
      // routing congestion (eliminating the old 0.80 density cliff that froze 16/17 <80% dies!).
      if (post_cts_congested || cts_headroom < 0.015) {
        co_opts.dap_area_weight_ps_per_um2 = 2.0;
        co_opts.allow_clone = false;
        co_opts.allow_vg_rebuffer = false;
        co_opts.allow_gate_move = false;
        co_opts.allow_tree_rebuffer = false;
      } else {
        co_opts.dense_clone_bottlenecks_only = (cts_headroom < 0.045);
        co_opts.allow_gate_move = (cts_headroom >= 0.055);
      }
      if (cfg.post_cts_coneopt_only) {
        co_opts.max_area_growth_fraction = cfg.post_cts_coneopt_max_area_growth;
        if (cfg.post_cts_coneopt_load_isolation) co_opts.allow_load_isolation = true;
        if (cfg.post_cts_coneopt_inverter_pair) co_opts.allow_inverter_pair = true;
        std::clog << "[iECO-POSTCTS-CONEOPT-OPTIONS] util=" << post_cts_util
                  << " max_util=" << cfg.max_utilization
                  << " max_area_growth=" << co_opts.max_area_growth_fraction
                  << " per_group_band=" << co_opts.per_group_band
                  << " flow_ranking=" << co_opts.flow_ranking
                  << " independent_topology=" << co_opts.independent_topology_waves
                  << " vg=" << co_opts.allow_vg_rebuffer
                  << " tree=" << co_opts.allow_tree_rebuffer
                  << " iso=" << co_opts.allow_load_isolation.value_or(co_opts.allow_vg_rebuffer)
                  << " inv2=" << co_opts.allow_inverter_pair.value_or(co_opts.allow_vg_rebuffer)
                  << '\n';
      }
      co_res = opt::runConeOpt(eval, scale, candidates, dap.valid() ? &dap : nullptr, co_opts);
      res.post_cts_setup_commits = co_res.zero_disp_commits + co_res.wide_band_commits +
                                   co_res.tns_band_commits + co_res.wns_focus_commits +
                                   co_res.polish_commits;
      if (gr_active) early_gr->sync(/*max_ovf_iters=*/2);
    }
    const double wns_co_ps = curWnsPs();
    if (stage_progress.cancelled()) return res;

    // 5.2b Post-CTS RepeaterTreeOpt (dissolve redundant chains + optimize HFN trees;
    //      tier density guards smoothly at 84% and 88% so moderately dense dies keep
    //      area-neutral par1/inv2/vg wins instead of hitting a hard cliff at 84.0%!)
    opt::RepeaterTreeOptResult rto_res;
    if (!cfg.post_cts_coneopt_only && session.timing().globalMetrics().setup_wns < 0.0f) {
      opt::RepeaterTreeOptOptions rto_opts;
      rto_opts.max_utilization = cfg.max_utilization;
      rto_opts.hold_margin_s = pre_hold_setup_margin_s;
      rto_opts.use_gr_routes = false;
      rto_opts.max_trees = 128;
      rto_opts.max_commits = 64;
      rto_opts.field_port = &field_port;
      const double post_cts_rto_ovf =
          (gr_active && session.routing().isAttached()) ? session.routing().totalOverflow() : 0.0;
      const double alive_nets_rto =
          std::max(1.0, static_cast<double>(session.design().aliveNetCount()));
      const double rto_util_now = analysis::computePlaceableUtilization(session.design());
      const double rto_headroom = std::max(0.0, cfg.max_utilization - rto_util_now);
      if (rto_headroom < 0.020 || post_cts_rto_ovf >= std::max(500.0, 0.02 * alive_nets_rto)) {
        rto_opts.enable_dissolve = true;
        rto_opts.only_area_neutral_rebuilds = true;
        rto_opts.enable_parallel_single = false;
        rto_opts.enable_balanced_inv_tree = false;
        rto_opts.enable_balanced_buf_tree = false;
        rto_opts.enable_super_sink_dp = false;
        rto_opts.enable_compact_hfn_tree = false;
        rto_opts.enable_dual_polarity_vg = false;
        rto_opts.enable_critical_branch_bypass = true;  // Variant 0 (0-buf tap) stays unlocked!
        rto_opts.include_unbuffered_hfn = false;
      } else if (rto_headroom < 0.050) {
        rto_opts.enable_dissolve = true;
        rto_opts.only_area_neutral_rebuilds = true;
        rto_opts.enable_parallel_single = true;
        rto_opts.enable_balanced_inv_tree = true;
        rto_opts.enable_balanced_buf_tree = false;
        rto_opts.enable_super_sink_dp = false;
        rto_opts.enable_compact_hfn_tree = false;
        rto_opts.enable_dual_polarity_vg = true;
        rto_opts.enable_critical_branch_bypass = true;
        rto_opts.include_unbuffered_hfn = false;
      }
      rto_res = opt::runRepeaterTreeOpt(eval, scale, candidates, rto_opts);
      if (rto_res.trees_committed > 0 && session.timing().globalMetrics().setup_wns < 0.0f) {
        if (gr_active) early_gr->sync(/*max_ovf_iters=*/2);
        opt::RepairSetupOptions polish;
        polish.max_utilization = cfg.max_utilization;
        polish.zero_displacement_only = false;
        polish.allow_pin_swap = true;
        polish.allow_clone = false;
        polish.allow_gate_move = false;
        polish.allow_vg_rebuffer = false;
        polish.use_gr_routes = false;
        polish.check_hold = true;
        polish.hold_margin_s = pre_hold_setup_margin_s;
        polish.slack_margin_s = 0.5f * scale.d_fo4;
        polish.max_passes = 3;
        polish.max_paths_per_pass = 48;
        polish.max_commits = 512;
        polish.field_port = &field_port;
        const auto ps = opt::runRepairSetup(eval, scale, candidates, dap.valid() ? &dap : nullptr, polish);
        co_res.upsized_cells += ps.upsized_cells;
        co_res.pin_swaps += ps.pin_swaps;
        res.post_cts_setup_commits += ps.upsized_cells + ps.pin_swaps;
      }
    }
    const double wns_rto2_ps = curWnsPs();
    if (stage_progress.cancelled()) return res;

    // 5.3b Post-CTS Area Recovery BEFORE Useful-Skew & RepairHold (reclaims off-critical cell
    //      area to free whitespace for Useful-Skew, Hold buffers, and GR without cannibalizing
    //      freshly inserted clock/hold buffers!)
    if (!cfg.post_cts_coneopt_only) {
      const float over_target_s =
          (scale.clk_period > 0.0f)
              ? std::clamp(0.12f * scale.clk_period, 80e-12f, 220e-12f)
              : 150e-12f;
      const bool setup_clean = (session.timing().globalMetrics().setup_wns >= 0.0f);
      opt::AreaRecoveryOptions ar_opts;
      ar_opts.clk_period_s = scale.clk_period;
      ar_opts.slack_floor_s =
          setup_clean ? std::max(ar_opts.slack_floor_s, over_target_s + 50e-12f)
                      : std::max(100e-12f, 2.0f * scale.d_fo4);
      ar_opts.hold_margin_s = 0.0f;
      ar_opts.max_edits = std::max<uint32_t>(1024u, session.design().aliveInstCount() / 16u);
      ar_opts.field_port = &field_port;
      const auto ar = opt::runAreaRecovery(eval, candidates, ar_opts);
      res.area_recovery_edits = ar.overdrive_resized + ar.area_resized + ar.deleted_buffers;
      if (gr_active && res.area_recovery_edits > 0) early_gr->sync(/*max_ovf_iters=*/2);
    }
    const double wns_ar_ps = curWnsPs();
    if (stage_progress.cancelled()) return res;

    // 5.3 Defer physical UsefulSkew to Post-GR Stage 7.4 (after 3D GR wire delays are known):
    //     inserting physical uskew_buf cells before final 3D global routing causes premature skew
    //     distortion on immovable bottlenecks and buffer bloat on
    //     congested dies (e.g. can_top +196 ovf). Post-GR Stage 7.4 runs our full dual-corner
    //     internal-trunk subtree + elastic-chain + launch-acceleration engine under live 3D GR RC.
    res.useful_skew_ffs = 0;

    // 5.4 Post-CTS Multi-Tier Hold3 v2 RepairHold (closes genuine CTS-inherent hard hold
    //     violations ONLY, deferring full hold_margin_s e.g. 50ps and shallow <10ps violations
    //     to Post-GR Stage 7.5 AFTER 3D GR wire delays are known — prevents pre-GR hold bloat
    //     from packing chips to 96.8% and starving Post-GR Setup ConeOpt/VG/Clone of whitespace!)
    if (!cfg.post_cts_coneopt_only && cfg.enable_hold_repair) {
      const double pre_hold_util = abacus.active() ? abacus.averageSubrowUtilization() : post_cts_util;
      opt::RepairHoldOptions rh_opts;
      rh_opts.hold_margin_s =
          (pre_hold_util >= 0.72) ? 0.0f : std::min(cfg.hold_margin_s, 15e-12f);
      rh_opts.setup_margin_s = cfg.setup_margin_s;
      // Reserve pre-GR whitespace, always subject to the user's chip-wide limit.
      const double pre_gr_hold_cap =
          (pre_hold_util >= 0.86) ? std::min<double>(0.955, pre_hold_util + 0.035)
                                  : std::min<double>(0.920, std::max<double>(0.895, pre_hold_util + 0.06));
      rh_opts.max_utilization = std::min(cfg.max_utilization, pre_gr_hold_cap);
      rh_opts.include_wider_hold_buffers = true;
      rh_opts.extra_site_radius_rows = 12;
      rh_opts.respect_dont_use = cfg.respect_dont_use;
      rh_opts.respect_dont_touch = cfg.respect_dont_touch;
      const auto rh = opt::runRepairHold(session, parasitics, scale, &abacus, rh_opts);
      res.hold_buffers_inserted = rh.inserted_buffers;
      // 5.4b Post-Hold 0-disp same-footprint anti-detour / residual DRV polish
      if (rh.inserted_buffers > 0) {
        const float ph_over_s =
            (scale.clk_period > 0.0f) ? std::clamp(0.10f * scale.clk_period, 60e-12f, 180e-12f)
                                      : 100e-12f;
        (void)opt::runZeroDispSameFootprintPolish(eval, candidates, 0.0f, 128, ph_over_s,
                                                  /*vt_only_pin_identical=*/false,
                                                  /*enforce_local_hold_floor=*/true);
      }
    }
    const double wns_hold_ps = curWnsPs();
    if (stage_progress.cancelled()) return res;

    std::clog << "[iECO-POSTCTS] rd_bufs=" << res.post_cts_drv_buffers
              << " cone[up=" << co_res.upsized_cells << " ff=" << co_res.endpoint_ff_swaps
              << " ld=" << co_res.load_downsizes << " ch=" << co_res.chain_resizes
              << " lr=" << co_res.restructures << " ub=" << co_res.unbuffered_cells
              << " ps=" << co_res.pin_swaps << " cl=" << co_res.cloned_cells
              << " mv=" << co_res.moved_cells << " vg=" << co_res.rebuffered_nets
              << "(+" << co_res.inserted_buffers << ")] rto[diss="
              << (pre_rto_res.dissolved_wins + rto_res.dissolved_wins)
              << "(-" << (pre_rto_res.removed_repeaters + rto_res.removed_repeaters) << ")"
              << " par1=" << rto_res.par1_wins << " inv2=" << rto_res.inv2_wins
              << " buf2=" << rto_res.buf2_wins << " ss=" << rto_res.ss_dp_wins
              << " hfn=" << rto_res.compact_hfn_wins << " vg=" << rto_res.dual_pol_vg_wins
              << " byp=" << rto_res.critical_bypass_wins
              << "] uskew_ffs=" << res.useful_skew_ffs
              << " hold_bufs=" << res.hold_buffers_inserted
              << " ar=" << res.area_recovery_edits << std::endl;

    if (!legalizer::checkPlacement(session.design()).legal()) {
      legalizer::legalizeRepairPlacement(session.design());
    }
    session.design().reconnectSupplies();
    if (gr_active) {
      early_gr->sync(/*max_ovf_iters=*/2);
    } else {
      parasitics.estimateAllPlacementRc();
      session.timing().updateIncremental();
    }
    // 5.5 Audit & repair generated-clock / ICG-output cap & slew violations under live 3D GR RC
    //     (data-net DRV checks skip propagated clock nets; catches congested ICG/ECK overloads!).
    if (!cfg.post_cts_coneopt_only) {
      const auto icg_gr = clock::repairClockGateSlews(
          session, parasitics, scale, cfg.max_utilization, cfg.respect_dont_use);
      if (icg_gr.icgs_upsized > 0 || icg_gr.ck_drivers_upsized > 0) {
        if (!legalizer::checkPlacement(session.design()).legal()) {
          legalizer::legalizeRepairPlacement(session.design());
        }
        session.design().reconnectSupplies();
        if (gr_active) {
          early_gr->sync(/*max_ovf_iters=*/2);
        } else {
          parasitics.estimateAllPlacementRc(/*include_clocks=*/true);
          session.timing().updateIncremental();
        }
      }
    }
    if (cfg.post_cts_coneopt_only) {
      std::clog << "[iECO-POSTCTS-CONEOPT] phases="
                << co_res.zero_disp_commits << "/" << co_res.wide_band_commits << "/"
                << co_res.tns_band_commits << "/" << co_res.wns_focus_commits << "/"
                << co_res.polish_commits << " analytical=" << co_res.analytical_probes
                << " trial=" << co_res.trial_probes << " structural=" << co_res.phase_b_proposals
                << " iso_probe_proposal_commit=" << co_res.load_isolation_probes << "/"
                << co_res.load_isolation_proposals << "/" << co_res.load_isolation_commits
                << " inv2_probe_proposal_commit=" << co_res.inverter_pair_probes << "/"
                << co_res.inverter_pair_proposals << "/" << co_res.inverter_pair_commits
                << " final_util=" << analysis::computePlaceableUtilization(session.design())
                << " rollbacks=" << co_res.wave_rollbacks
                << " area_um2=" << co_res.area_before_um2 << "->" << co_res.area_after_um2
                << " tns_ps=" << co_res.tns_before_s * 1e12f << "->" << co_res.tns_after_s * 1e12f
                << " elapsed_ms=" << co_res.elapsed_ms << '\n';
    }
    std::clog << "[iECO-POSTCTS-TRACE] wns(ps): init=" << wns_init_ps
              << " rd=" << wns_rd_ps << " rto1=" << wns_rto1_ps
              << " co=" << wns_co_ps << " rto2=" << wns_rto2_ps
              << " ar=" << wns_ar_ps << " hold=" << wns_hold_ps
              << " end=" << curWnsPs() << std::endl;

    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    auto st = captureStageTelemetry(session, "post_cts", ms);
    if (!cfg.checkpoint_dir.empty()) {
      if (!saveStageCheckpoint(session, cfg.checkpoint_dir, "post_cts", cfg.min_corner_lib_paths, &st)) {
        stage_progress.finish("failed to write post_cts checkpoint");
        return res;
      }
    }
    telemetry.stages.push_back(std::move(st));
    if (!stage_progress.finish()) return res;
  }
  if (!res.stopped_early && shouldRunStage(UnifiedStage::kPostCts, cfg) &&
      shouldStopAfter(UnifiedStage::kPostCts, cfg)) {
    res.stopped_early = true;
    telemetry.stopped_after = telemetry.stages.empty() ? "post_cts" : telemetry.stages.back().stage;
  }

  // Reconcile the captured iCTS topology only after the last legalizer and master swaps.
  if (!cfg.clock_tree_out_dir.empty() && session.design().isAttached()) {
    telemetry.clock_tree_out_dir = cfg.clock_tree_out_dir.string();
    telemetry.clock_tree_exported = false;
    std::string error;
    if (!session.design().flushToIdb()) {
      error = "failed to flush legalized design to iDB";
    } else {
      const auto ct_res = ecc_placeopt_native::saveClockTreeBinary(
          cfg.clock_tree_out_dir, "cts", nullptr, /*reconcile_with_idb=*/true);
      telemetry.clock_tree_exported = ct_res.ok;
      error = ct_res.message;
    }
    if (!telemetry.clock_tree_exported) {
      std::cerr << "[iECO-CTS] " << (res.invoked_icts ? "Error after native iCTS" : "Warning")
                << ": clock tree export failed in " << cfg.clock_tree_out_dir << ": " << error << '\n';
    }
  }

  res.ok = true;
  return res;
}

}  // namespace ecc_placeopt::flows
