// SPDX-License-Identifier: MIT
//
// Canonical Unified Flow (see docs/unified-flow.md for full details & rationale):
//   Phase 0 (Pre-Place) : RemoveBuffers
//   Phase 1 (LensResyn) : [Optional] Coarse GP #1 -> HFN + temporary RD -> capture timing
//                         -> remove temporary RD buffers -> resynthesize with HFN protected
//                         -> RemoveBuffers
//   Phase 2 (Coarse+MP) : Coarse GP (spreads all new 1-2in gates) ->
//                         Midplace (SpatialHFN 2-tier -> RepairDesign -> MidplaceSens)
//   Phase 3 (Fine GP)   : fine_eng.run() from random center w/ StarTdp + FastEGR + S5B1
//                         -> D-metric Legalize -> DP -> Pre-CTS -> CTS -> Post-GR -> DR
#include "ecc_placeopt/flows/place_opt_unified.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <sstream>
#include <unordered_set>
#include <vector>

#include "ieco/eco_transaction.hpp"

#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/legalizer/incremental_abacus.hpp"
#include "ecc_placeopt/legalizer/legalize_core.hpp"
#include "ecc_placeopt/opt/buffering/gobi.hpp"
#include "ecc_placeopt/opt/buffering/spatial_hfn.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/candidates/delay_penalty.hpp"
#include "ecc_placeopt/opt/repair/area_recovery.hpp"
#include "ecc_placeopt/opt/repair/cone_opt.hpp"
#include "ecc_placeopt/opt/repair/remove_buffers.hpp"
#include "ecc_placeopt/opt/repair/repair_design.hpp"
#include "ecc_placeopt/opt/repair/repair_setup.hpp"
#include "ecc_placeopt/opt/repair/repeater_tree_opt.hpp"
#include "ecc_placeopt/opt/resyn/abc_resyn.hpp"
#include "ecc_placeopt/opt/resyn/and_or_path_restructurer.hpp"
#include "ecc_placeopt/opt/resyn/lowstack_cone_resyn.hpp"
#include "ecc_placeopt/opt/resyn/midplace_resyn_verifier.hpp"

namespace ecc_placeopt::flows {
namespace {

// Sample once per physical checkpoint. The caller has already refreshed its
// placement RC. Use the same full DRV coverage as the Phase 2 trial evaluator.
void tracePhase2Sta(ieco::EcoSession& session, const char* stage) {
  auto& timing = session.timing();
  timing.ensureRequiredsReady();
  timing.rebuildAllDrvSets();
  const auto sample = timing.globalMetricsDetailed();
  const auto& m = sample.metrics;
  std::ostringstream line;
  line.precision(10);
  line << "[PHASE2-STA] stage=" << stage
       << " wns_ps=" << sample.raw_setup_wns * 1e12 << " tns_ns=" << m.setup_tns * 1e9
       << " slew=" << m.slew_violations << " cap=" << m.cap_violations
       << " fanout=" << m.fanout_violations
       << " hold_ps=" << sample.raw_hold_wns * 1e12 << " hold_tns_ns=" << m.hold_tns * 1e9
       << " util=" << analysis::computePlaceableUtilization(session.design())
       << " valid=" << (sample.valid && sample.complete_requireds && sample.complete_drv)
       << " endpoints=" << sample.measured_setup_endpoints;
  std::clog << line.str() << '\n';
}

bool shouldRunStage(UnifiedStage stage, const UnifiedFlowConfig& cfg) {
  return cfg.resume_from == UnifiedStage::kNone ||
         static_cast<uint8_t>(stage) >= static_cast<uint8_t>(cfg.resume_from);
}

bool shouldStopAfter(UnifiedStage stage, const UnifiedFlowConfig& cfg) {
  return cfg.stop_after != UnifiedStage::kNone && cfg.stop_after == stage;
}

}  // namespace

PreCtsUtilizationReserve computePreCtsUtilizationReserveFromStats(
    uint32_t seq_sinks, double avg_clk_buf_area_um2, double placeable_area_um2,
    double max_utilization, uint32_t icg_count, double leaf_fanout) {
  PreCtsUtilizationReserve out;
  out.seq_sinks = seq_sinks;
  out.icg_count = icg_count;
  out.leaf_fanout =
      (std::isfinite(leaf_fanout) && leaf_fanout > 0.0) ? std::clamp(leaf_fanout, 24.0, 48.0) : 32.0;
  out.avg_clk_buf_area_um2 =
      (std::isfinite(avg_clk_buf_area_um2) && avg_clk_buf_area_um2 > 0.0)
          ? avg_clk_buf_area_um2
          : 0.0;
  out.placeable_area_um2 =
      (std::isfinite(placeable_area_um2) && placeable_area_um2 > 0.0)
          ? placeable_area_um2
          : 0.0;
  const double eff_max_util =
      (std::isfinite(max_utilization) && max_utilization > 0.0) ? max_utilization : 0.96;
  // Liberty + topology-derived CTS buffer count: flat clock trunks scale with
  // seq_sinks / leaf_fanout (*1.3 for upper trunk/skew), while ICG subtrees add ~1.5 bufs/ICG.
  out.est_cts_buffers =
      (static_cast<double>(seq_sinks) / out.leaf_fanout) * 1.3 + 1.5 * static_cast<double>(icg_count);
  if (seq_sinks > 0 || icg_count > 0) {
    if (out.avg_clk_buf_area_um2 > 0.0 && out.placeable_area_um2 > 0.0) {
      out.raw_reserve_du =
          (out.est_cts_buffers * out.avg_clk_buf_area_um2) / out.placeable_area_um2;
      out.cts_reserve_du = std::clamp(out.raw_reserve_du, 0.005, 0.055);
    } else {
      out.cts_reserve_du = 0.005;
    }
  }
  out.growth_ceiling = std::max(0.0, eff_max_util - out.cts_reserve_du - 0.01);
  return out;
}

PreCtsUtilizationReserve computePreCtsUtilizationReserve(
    const ieco::DesignView& design, const ieco::TimingView& timing,
    double max_utilization) {
  uint32_t seq_sinks = 0;
  uint32_t icg_count = 0;
  double ck_cap_sum = 0.0;
  uint32_t ck_cap_cnt = 0;
  double seq_in_cap_sum = 0.0;
  uint32_t seq_in_cap_cnt = 0;
  const uint32_t nslots = design.numInstSlots();
  for (ieco::InstId iid = 0; iid < nslots; ++iid) {
    if (!design.isInstAlive(iid)) continue;
    const ieco::MasterId mid = design.instMaster(iid);
    if (mid == ieco::kInvalidId) continue;
    if (design.isMasterFiller(mid) || design.isMasterEndcap(mid) || design.isMasterWelltap(mid)) {
      continue;
    }
    const bool is_icg = timing.isMasterClockGating(mid);
    const bool is_seq = timing.isMasterSequential(mid);
    if (is_icg) ++icg_count;
    if (is_seq || is_icg) {
      ++seq_sinks;
      for (ieco::PinId p : design.instPins(iid)) {
        if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
        const double cin = static_cast<double>(timing.pinInputCap(p));
        if (!(std::isfinite(cin) && cin > 0.0)) continue;
        const ieco::NetId nid = design.pinNet(p);
        if (nid != ieco::kInvalidId && design.isNetAlive(nid) &&
            (design.isClockNet(nid) || timing.isClockNet(nid))) {
          ck_cap_sum += cin;
          ++ck_cap_cnt;
        } else {
          seq_in_cap_sum += cin;
          ++seq_in_cap_cnt;
        }
      }
    }
  }

  const double dbu = static_cast<double>(std::max(1, design.dbuPerMicron()));
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  std::vector<double> buf_areas_um2;
  std::vector<double> inv_areas_um2;
  std::vector<double> core_areas_um2;
  std::vector<double> buf_max_caps;
  std::vector<double> inv_max_caps;
  const uint32_t nm = design.numMasters();
  for (ieco::MasterId mid = 0; mid < nm; ++mid) {
    if (!design.isMasterCore(mid) || design.isMasterFiller(mid) ||
        design.isMasterEndcap(mid) || design.isMasterWelltap(mid) ||
        design.isDontUseMaster(mid)) {
      continue;
    }
    const double area_um2 = static_cast<double>(design.masterSize(mid).area()) * inv_dbu2;
    if (!(area_um2 > 0.0)) continue;
    const double mc = static_cast<double>(timing.masterMaxCap(mid));
    if (timing.isMasterBuffer(mid)) {
      buf_areas_um2.push_back(area_um2);
      if (std::isfinite(mc) && mc > 0.0) buf_max_caps.push_back(mc);
    } else if (timing.isMasterInverter(mid)) {
      inv_areas_um2.push_back(area_um2);
      if (std::isfinite(mc) && mc > 0.0) inv_max_caps.push_back(mc);
    } else {
      core_areas_um2.push_back(area_um2);
    }
  }

  auto upperHalfMean = [](std::vector<double>& vals) -> double {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const size_t start = vals.size() / 2u;
    double sum = 0.0;
    for (size_t i = start; i < vals.size(); ++i) sum += vals[i];
    return sum / static_cast<double>(vals.size() - start);
  };
  double avg_clk_buf_area_um2 = upperHalfMean(buf_areas_um2);
  if (!(avg_clk_buf_area_um2 > 0.0)) avg_clk_buf_area_um2 = upperHalfMean(inv_areas_um2);
  if (!(avg_clk_buf_area_um2 > 0.0)) avg_clk_buf_area_um2 = upperHalfMean(core_areas_um2);

  double clk_buf_max_cap = upperHalfMean(buf_max_caps);
  if (!(clk_buf_max_cap > 0.0)) clk_buf_max_cap = upperHalfMean(inv_max_caps);
  const double avg_seq_ck_cap = (ck_cap_cnt > 0)
                                    ? (ck_cap_sum / static_cast<double>(ck_cap_cnt))
                                    : ((seq_in_cap_cnt > 0)
                                           ? (seq_in_cap_sum / static_cast<double>(seq_in_cap_cnt))
                                           : 0.0);
  const double leaf_fanout =
      (clk_buf_max_cap > 0.0 && avg_seq_ck_cap > 0.0)
          ? std::clamp(clk_buf_max_cap / (2.5 * avg_seq_ck_cap), 24.0, 48.0)
          : 32.0;

  const double placeable_um2 = analysis::computePlaceableAreaUm2(design);
  return computePreCtsUtilizationReserveFromStats(
      seq_sinks, avg_clk_buf_area_um2, placeable_um2, max_utilization, icg_count, leaf_fanout);
}

uint32_t computePhase2FrontierConeScope(size_t selected_insts,
                                        double cur_util,
                                        double phase2_max_util,
                                        size_t total_insts) {
  if (selected_insts == 0u) return 0u;
  const double safe_cur = std::isfinite(cur_util) ? cur_util : 0.0;
  const double safe_max = std::isfinite(phase2_max_util) ? phase2_max_util : safe_cur;
  const double headroom = std::max(0.0, safe_max - safe_cur);
  // Continuous utilization-headroom modulation in [0.35, 1.0]: keeps reclaim /
  // area-neutral restructuring active at zero growth headroom while expanding
  // cone coverage smoothly with available CTS-reserved whitespace.
  const double headroom_factor = 0.35 + 0.65 * std::clamp(headroom / 0.12, 0.0, 1.0);
  const double frontier_cones = std::ceil(static_cast<double>(selected_insts) / 64.0);
  const double scaled = std::round(frontier_cones * headroom_factor);
  // Smoothly taper the upper cone cap on >100k-inst designs so Phase 2 stays bounded
  // in wall-clock time without any step cliff or small/medium-design regression.
  const double upper_cap =
      (total_insts > 100000u)
          ? std::clamp(std::round(128.0 * (100000.0 / static_cast<double>(total_insts))),
                       24.0, 128.0)
          : 128.0;
  return static_cast<uint32_t>(std::clamp(scaled, 16.0, upper_cap));
}

PlaceOptUnifiedResult runPlaceOptUnified(ieco::EcoSession& session,
                                         analysis::ParasiticEstimator& parasitics,
                                         analysis::TechDesignScale& scale,
                                         analysis::PhysicalFieldPort& field_port,
                                         const UnifiedFlowConfig& cfg,
                                         UnifiedFlowTelemetry& telemetry) {
  PlaceOptUnifiedResult res;
  if (!session.design().isAttached() || !session.timing().isAttached()) {
    return res;
  }

  if (!shouldRunStage(UnifiedStage::kPreplace, cfg) &&
      !shouldRunStage(UnifiedStage::kCoarsePlace, cfg) &&
      !shouldRunStage(UnifiedStage::kMidplace, cfg) &&
      !shouldRunStage(UnifiedStage::kLegalize, cfg)) {
    res.ok = true;
    return res;
  }

  // Ensure initial placement Steiner parasitics & technology calibration exist
  // without clobbering authoritative SPEF or 3D GR parasitics!
  if (parasitics.source() != analysis::ParasiticsSrc::kSpef &&
      parasitics.source() != analysis::ParasiticsSrc::kGlobalRouting) {
    parasitics.estimateAllPlacementRc();
    session.timing().updateIncremental();
    scale = analysis::TechDesignScale::calibrate(session.design(), session.timing());
  }
  field_port.buildFromDesign(session.design(), 32, 32);

  // Stage 1: Preplace (RemoveBuffers -> RepairDesign pre_placement)
  if (shouldRunStage(UnifiedStage::kPreplace, cfg)) {
    const FlowStageProgress stage_progress{cfg, telemetry, "preplace"};
    if (!stage_progress.start()) return res;
    const auto t0 = std::chrono::steady_clock::now();
    if (cfg.enable_preplace_remove_buffers) {
      opt::RemoveBuffersOptions rb_opts;
      rb_opts.respect_dont_touch = cfg.respect_dont_touch;
      const auto rb = opt::removeRedundantBuffers(session, nullptr, rb_opts);
      res.removed_buffers = rb.removed_count;
    }
    if (cfg.enable_preplace_drv) {
      opt::RepairDesignOptions rd_opts;
      rd_opts.pre_placement = true;
      rd_opts.slew_margin = cfg.slew_margin;
      rd_opts.cap_margin = cfg.cap_margin;
      rd_opts.max_utilization = cfg.max_utilization;
      rd_opts.respect_dont_use = cfg.respect_dont_use;
      rd_opts.respect_dont_touch = cfg.respect_dont_touch;
      rd_opts.use_gr_routes = false;
      const auto rd = opt::runRepairDesign(session, parasitics, scale, nullptr, rd_opts);
      res.preplace_drv_buffers = rd.inserted_buffers;
    }
    session.design().reconnectSupplies();
    parasitics.estimateAllPlacementRc();
    session.timing().updateIncremental();

    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    auto st = captureStageTelemetry(session, "preplace", ms);
    if (!cfg.checkpoint_dir.empty()) {
      saveStageCheckpoint(session, cfg.checkpoint_dir, "preplace", cfg.min_corner_lib_paths, &st);
      parasitics.estimateAllPlacementRc();
      session.timing().updateIncremental();
    }
    telemetry.stages.push_back(std::move(st));
    if (!stage_progress.finish()) return res;
    if (shouldStopAfter(UnifiedStage::kPreplace, cfg)) {
      res.ok = true;
      res.stopped_early = true;
      telemetry.stopped_after = "preplace";
      return res;
    }
  }

  // Stage 2: Midplace (Whole-Cone Pareto ABC Resyn -> Bounded HFN/DRV -> RepeaterTreeOpt -> GOBI)
  // NOTE: Placement is still continuous Coarse GP here (not yet legalized), so we MUST
  // pass abacus = nullptr to LocalConeEvaluator — otherwise IncrementalAbacus::verifyLegal()
  // returns false on Coarse GP overlaps and rejects 100% of HFN/GOBI trials!
  // Fine GP + Legalize run immediately after Stage 2 to re-spread & legalize everything.
  if (shouldRunStage(UnifiedStage::kMidplace, cfg)) {
    const FlowStageProgress stage_progress{cfg, telemetry, "midplace"};
    if (!stage_progress.start()) return res;
    const auto t0 = std::chrono::steady_clock::now();
    // Lightweight HFN-only deferred Midplace runs pure spatial clustering before cold Fine GP
    // and does not consume 3D ExactEgr RC; skip redundant 3D GR attach unless Midplace resyn/RD runs.
    const bool midplace_needs_early_gr =
        !cfg.deferred_midplace_opt || cfg.enable_midplace_resyn_v2 ||
        cfg.enable_midplace_resyn_v2_shadow ||
        (cfg.enable_midplace_abc_resyn && !cfg.enable_midplace_lowstack_resyn);
    UnifiedFlowConfig mid_gr_cfg = cfg;
    if (!midplace_needs_early_gr) mid_gr_cfg.enable_early_exact_egr = false;
    EarlyFastEgrScope early_gr(session, parasitics, mid_gr_cfg, /*route_clock_nets=*/false, "midplace");
    if (cfg.trace_phase2) tracePhase2Sta(session, "post_gp2");

    auto computeRawUtil = [&]() -> double {
      return analysis::computePlaceableUtilization(session.design());
    };

    // 2.1 PR #600 runMidplacePass: Spatial HFN -> RepairDesign -> midplace-sens (VT + bounded
    //     pure setup sizing), run BEFORE resyn-diag and again AFTER resyn if committed!
    //     On dense >=80% commercial dies (e.g. _1210_1 starting at 82%-86% util), scale the
    //     midplace HFN/DRV cap relative to starting util while keeping >=4% headroom below
    //     cfg.max_utilization for Legalize + CTS + Hold, and use compact HFN trees so 100%
    //     of HFN nets are buffered BEFORE resyn-diag and Fine GP / StarTdp!
    const double raw_util_start = computeRawUtil();
    const bool dense_midplace = (raw_util_start >= 0.80);
    const double mid_hfn_util_cap = std::min<double>(
        std::max<double>(0.86, cfg.max_utilization - 0.04),
        std::max<double>(0.86, raw_util_start + 0.055));
    uint32_t mid_rd_bufs = 0;
    auto runMidplacePass = [&](bool initial_pass) {
      // Under deferred_midplace_opt, check whether GP0 SpatialHFN was kept (tight-whitespace
      // or high-shock dies where GP1 co-places HFN trees) vs dissolved (sparse/moderate dies
      // where S5B1 W1 builds fresh SpatialHFN at real timing-driven GP1 coordinates).
      bool has_existing_midhfn = false;
      if (cfg.deferred_midplace_opt) {
        const auto& mdes = session.design();
        for (ieco::InstId i = 0; i < mdes.numInstSlots(); ++i) {
          if (!mdes.isInstAlive(i)) continue;
          if (mdes.instName(i).rfind("midhfn", 0) == 0) {
            has_existing_midhfn = true;
            break;
          }
        }
      }
      if (cfg.enable_midplace_hfn && (!cfg.deferred_midplace_opt || has_existing_midhfn)) {
        const double hfn_util_now = computeRawUtil();
        opt::SpatialHfnOptions hfn_opts;
        hfn_opts.compact_area_mode = dense_midplace;
        hfn_opts.enable_two_tier_area_hfn = cfg.enable_two_tier_hfn;
        hfn_opts.allow_inverter_tree = true;
        hfn_opts.hfn_fanout_threshold = 32;
        hfn_opts.leaf_max_fanout = dense_midplace ? 24u : 16u;
        hfn_opts.trunk_max_fanout = dense_midplace ? 12u : 8u;
        hfn_opts.max_utilization =
            initial_pass ? mid_hfn_util_cap
                         : std::min<double>(cfg.max_utilization - 0.02,
                                            std::max(mid_hfn_util_cap, hfn_util_now + 0.02));
        hfn_opts.respect_dont_use = cfg.respect_dont_use;
        hfn_opts.respect_dont_touch = cfg.respect_dont_touch;
        const auto hfn = opt::runSpatialHfnSynthesis(session, parasitics, hfn_opts);
        if (early_gr.active()) early_gr.sync(/*max_ovf_iters=*/1);
        if (cfg.trace_phase2 && initial_pass) tracePhase2Sta(session, "post_hfn2");
        if (initial_pass) {
          res.hfn_trees_committed += hfn.nets_rebuilt;
        } else {
          res.hfn_trees_committed = hfn.nets_rebuilt;
        }
      }
      if (!cfg.deferred_midplace_opt) {
        // Post-ABC pass (`!initial_pass`) must clear newly exposed slew/cap DRVs before
        // StarTdp instead of hitting the initial-pass `raw_util_start + 0.04` ceiling early.
        const double rd_util_now = computeRawUtil();
        const bool compact_rd = dense_midplace && initial_pass;
        opt::RepairDesignOptions rd_opts;
        rd_opts.pre_placement = true;
        rd_opts.slew_margin = 0.0f;
        rd_opts.cap_margin = 0.0f;
        rd_opts.max_fanout_override = 32.0f;
        rd_opts.max_passes = compact_rd ? 1u : 2u;
        const uint32_t alive_now = session.design().aliveInstCount();
        // Realistic 3D ExactEgr RC exposes more true long-net slew violations than 2D Steiner;
        // lift the hard buffer count ceiling under early ExactEgr (still capped by utilization).
        rd_opts.max_buffers =
            early_gr.active()
                ? std::max<uint32_t>(512u, alive_now / 6u)
                : (compact_rd ? std::max<uint32_t>(256u, alive_now / 16u)
                              : (!initial_pass ? std::max<uint32_t>(256u, alive_now / 8u)
                                               : std::max<uint32_t>(256u, alive_now / 16u)));
        rd_opts.max_utilization =
            dense_midplace
                ? (initial_pass
                       ? std::min<double>(mid_hfn_util_cap, raw_util_start + 0.04)
                       : std::min<double>(std::max(mid_hfn_util_cap, cfg.max_utilization - 0.03),
                                          std::max(raw_util_start + 0.04, rd_util_now + 0.022)))
                : mid_hfn_util_cap;
        rd_opts.respect_dont_use = cfg.respect_dont_use;
        rd_opts.respect_dont_touch = cfg.respect_dont_touch;
        rd_opts.use_gr_routes = false;
        const auto rd = opt::runRepairDesign(session, parasitics, scale, nullptr, rd_opts);
        if (initial_pass) {
          mid_rd_bufs += rd.inserted_buffers;
        } else {
          mid_rd_bufs = rd.inserted_buffers;
        }
        if (rd.inserted_buffers > 0 || rd.resized_drivers > 0) {
          session.design().reconnectSupplies();
          early_gr.sync(/*max_ovf_iters=*/1);
        }
        if (cfg.trace_phase2 && initial_pass) tracePhase2Sta(session, "post_rd2");
      }
    };

    auto runMidplaceSens = [&](bool initial_pass) {
      // PR #600 + Bonn-ROI midplace-sens (matches ecc-sizer-refactor SensitivitySetup
      // two-tier discipline):
      //   Tier 1 FIRST: strictly same-drive zero-area zero-Cin-jump faster-VT sweep
      //                 (vt_only_pin_identical=true, pre-CTS hold checks intentionally disabled).
      //   Tier 2 SECOND: Bonn-ROI area-budgeted drive upsizing + side-load downsize +
      //                  unbuffer + pin-swap with live DelayPenaltyTable & PhysicalFieldPort.
      //   Trailing VT polish: promote any newly resized cells to fastest same-drive VT.
      {
        const double util_start = computeRawUtil();
        double max_area_growth = 0.08;
        if (util_start >= 0.84) {
          max_area_growth = 0.015;
        } else if (util_start >= 0.78) {
          max_area_growth = 0.03;
        } else if (util_start >= 0.70) {
          max_area_growth = 0.05;
        }
        if (!initial_pass) {
          // Post-resyn cone was already Mio-sized and enters Fine GP + DiffSizing next;
          // keep post-resyn midplace-sens compact to avoid pre-GP density bloat.
          max_area_growth = std::min(max_area_growth, 0.02);
        }
        // Let area budget + Bonn-ROI cutoff govern termination naturally (no artificial
        // 120/250 commit cap!); retain only a generous safety ceiling.
        constexpr uint32_t kMaxSensSafetyCap = 4096u;
        field_port.buildFromDesign(session.design(), 32, 32);
        opt::CellCandidates sens_cands;
        sens_cands.build(session.design(), session.timing(), cfg.respect_dont_use);
        const auto sens_dap =
            opt::DelayPenaltyTable::buildFromIeco(session.design(), session.timing());
        analysis::LocalConeEvaluator sens_eval(session, parasitics, nullptr);
        const uint32_t vt_cap = 2048u;

        // Tier 1 FIRST: pure zero-area, zero-C_in-jump same-drive faster-VT swaps.
        uint32_t vt_done = 0;
        for (int vp = 0; vp < 2; ++vp) {
          if (stage_progress.cancelled()) return;
          const auto zp = opt::runZeroDispSameFootprintPolish(
              sens_eval, sens_cands, /*hold_margin_s=*/-1.0f, vt_cap, 0.0f,
              /*vt_only_pin_identical=*/true);
          vt_done += zp.swapped;
          if (zp.swapped == 0) break;
        }

        // Tier 2 SECOND: Bonn-ROI area-budgeted drive upsizing + side-load downsize.
        const auto core_box = session.design().coreBox().valid() ? session.design().coreBox()
                                                                 : session.design().dieBox();
        const double dbu = std::max(1.0, static_cast<double>(session.design().dbuPerMicron()));
        const double core_area_um2 =
            core_box.valid()
                ? (static_cast<double>(core_box.width()) * static_cast<double>(core_box.height())) /
                      (dbu * dbu)
                : 0.0;
        const double total_budget_um2 =
            (core_area_um2 > 0.0) ? (max_area_growth * core_area_um2) : 0.0;
        double used_budget_um2 = 0.0;

        uint32_t sens_done = 0;
        for (int round = 0; round < 3 && sens_done < kMaxSensSafetyCap; ++round) {
          if (stage_progress.cancelled()) return;
          if (computeRawUtil() - util_start >= max_area_growth) break;
          const double rem_budget_um2 = std::max(0.0, total_budget_um2 - used_budget_um2);
          if (total_budget_um2 > 0.0 && rem_budget_um2 <= 1e-6) break;

          opt::RepairSetupOptions s_opts;
          s_opts.zero_displacement_only = false;
          s_opts.allow_pin_swap = true;
          s_opts.allow_clone = false;
          s_opts.allow_gate_move = false;
          s_opts.allow_vg_rebuffer = false;
          s_opts.allow_endpoint_ff = true;
          s_opts.allow_load_downsize = true;
          s_opts.allow_chain_resize = false;
          s_opts.allow_logic_restructure = false;
          s_opts.allow_unbuffer = true;
          // Intentional pre-CTS policy: hold checks disabled before clock tree synthesis.
          s_opts.check_hold = false;
          s_opts.use_gr_routes = false;
          s_opts.dap_area_weight_ps_per_um2 = (util_start >= 0.78) ? 2.5 : 1.0;
          s_opts.enable_bonn_roi = true;
          s_opts.wns_weight = 1.0;
          s_opts.tns_weight = 1.0;
          s_opts.roi_start_mult = (round == 0) ? 0.50 : 0.15;
          s_opts.roi_eps_cost = 0.25;
          s_opts.use_area_budget = (total_budget_um2 > 0.0);
          s_opts.max_area_growth_um2 = rem_budget_um2;
          s_opts.phase_a_area_share = 1.0;
          s_opts.field_port = &field_port;
          s_opts.max_passes = 4;
          s_opts.max_paths_per_pass = 128;
          s_opts.max_commits = std::min<uint32_t>(1024u, kMaxSensSafetyCap - sens_done);
          const auto sr = opt::runRepairSetup(
              sens_eval, scale, sens_cands, sens_dap.valid() ? &sens_dap : nullptr, s_opts);
          const uint32_t r_edits = sr.upsized_cells + sr.endpoint_ff_swaps + sr.load_downsizes +
                                   sr.unbuffered_cells + sr.pin_swaps;
          sens_done += r_edits;
          used_budget_um2 += sr.area_delta_um2;
          if (r_edits == 0 || sr.wns_after_s >= 0.0f) break;
        }
        // Trailing VT sweep for any newly upsized cells that have a faster same-drive VT sibling.
        if (sens_done > 0) {
          const auto zp = opt::runZeroDispSameFootprintPolish(
              sens_eval, sens_cands, /*hold_margin_s=*/-1.0f, vt_cap, 0.0f,
              /*vt_only_pin_identical=*/true);
          vt_done += zp.swapped;
        }
        if (vt_done > 0 || sens_done > 0) {
          session.design().reconnectSupplies();
          early_gr.sync(/*max_ovf_iters=*/1);
        }
        std::clog << "[iECO-MIDSENS] vt=" << vt_done << " edits=" << sens_done
                  << " util=" << (util_start * 100.0) << "%->" << (computeRawUtil() * 100.0)
                  << "% wns=" << (session.timing().globalMetrics().setup_wns * 1e9) << "ns\n";
      }
    };

    // Pre-CTS optimization ordering:
    //   1) Initial HFN + RepairDesign (establishes clean electrical baseline)
    //   2) Module B Deep-Cone Resyn Verifier (commit or shadow, BEFORE MidSens!)
    //   3) MidSens VT + Bonn-ROI sizing (co-sizes newly restructured cones!)
    runMidplacePass(/*initial_pass=*/true);
    if (stage_progress.cancelled()) return res;

    if (cfg.enable_midplace_resyn_v2 || cfg.enable_midplace_resyn_v2_shadow) {
      opt::MidplaceVerifierOptions mv_opts;
      mv_opts.shadow_mode = !cfg.enable_midplace_resyn_v2;
      mv_opts.partition.max_clusters = 2;
      mv_opts.enable_wire_load = cfg.enable_midplace_resyn_v2_wire_load;
      mv_opts.enable_b2b = cfg.enable_midplace_resyn_v2_b2b;
      mv_opts.enable_dual_library = cfg.enable_midplace_resyn_v2_dual_lib;
      if (cfg.enable_midplace_resyn_v2_compact) {
        // Isolate the compact ablation: never fall back to a whole fanin cone.
        auto& part = mv_opts.partition;
        part.critical_only = true;
        part.enable_whole_cone_slot = false;
        part.min_gates = part.target_gates_lo = 400;
        part.target_gates_hi = 1200;
        part.max_gates = 2000;
        part.max_universe_gates = 3000;
        part.max_closure_gates = 80;
      }
      mv_opts.max_materialized_candidates = 2;
      mv_opts.min_route_layer = std::max<int32_t>(0, cfg.min_route_layer);
      mv_opts.max_route_layer = cfg.max_route_layer;
      mv_opts.max_utilization = std::min<double>(cfg.max_utilization, 0.88);
      mv_opts.hold_margin_s = cfg.hold_margin_s;
      mv_opts.slew_margin = cfg.slew_margin;
      mv_opts.cap_margin = cfg.cap_margin;
      mv_opts.respect_dont_use = cfg.respect_dont_use;
      mv_opts.respect_dont_touch = cfg.respect_dont_touch;
      const auto mv_res = opt::runMidplaceResynVerifier(session, parasitics, scale, mv_opts);
      if (mv_res.winner_committed) {
        res.abc_cones_committed += 1;
        session.design().reconnectSupplies();
        early_gr.sync(/*max_ovf_iters=*/1);
      }
    }

    if (!cfg.deferred_midplace_opt) {
      runMidplaceSens(/*initial_pass=*/res.abc_cones_committed == 0);
      if (stage_progress.cancelled()) return res;
      if (cfg.trace_phase2) tracePhase2Sta(session, "post_sens");
    } else {
      std::clog << "[iECO-MIDPLACE] deferred_midplace_opt=1: deferring SpatialHFN + RD/VT/SensOpt "
                   "to S5B1 W1 at Fine GP coordinates (clean logic netlist for cold GP1)\n";
    }

    // 2.2 Legacy Whole-Cone Pareto ABC Resyn (only when explicitly enabled alongside new paths off)
    if (cfg.enable_midplace_abc_resyn && !cfg.enable_midplace_resyn_v2 &&
        !cfg.enable_midplace_lowstack_resyn) {
      opt::AbcResynOptions r_opts;
      r_opts.max_utilization = std::min<double>(cfg.max_utilization, 0.85);
      r_opts.max_util_delta = 0.08;
      r_opts.area_delay_weight = 1.5;
      r_opts.min_delay_gain_pct = 5.0;
      r_opts.fastest_vt_only = true;
      r_opts.verify_cec = true;
      r_opts.hold_margin_s = cfg.hold_margin_s;
      const auto ar = opt::runWholeConeParetoResyn(session, parasitics, scale, r_opts);
      res.abc_cones_committed += ar.cones_committed;
    }

    // 2.3 Post-legacy-resyn buffer cleanup & full midplace pass (PR #600 exact sequence!).
    if (cfg.enable_midplace_abc_resyn && !cfg.enable_midplace_resyn_v2 &&
        !cfg.enable_midplace_lowstack_resyn && res.abc_cones_committed > 0) {
      opt::RemoveBuffersOptions rb_opts;
      rb_opts.respect_dont_touch = cfg.respect_dont_touch;
      rb_opts.remove_abc_inv_pairs = true;
      (void)opt::removeRedundantBuffers(session, nullptr, rb_opts);
      session.design().reconnectSupplies();
      early_gr.sync(/*max_ovf_iters=*/1);
      runMidplacePass(/*initial_pass=*/false);
      if (stage_progress.cancelled()) return res;
      runMidplaceSens(/*initial_pass=*/false);
      if (stage_progress.cancelled()) return res;
    }

    field_port.buildFromDesign(session.design(), 32, 32);

    std::clog << "[iECO-MIDPLACE] rd_bufs=" << mid_rd_bufs
              << " abc_cones=" << res.abc_cones_committed
              << " hfn_trees=" << res.hfn_trees_committed
              << " gobi=" << res.gobi_plans_committed
              << " util=" << (computeRawUtil() * 100.0) << "%" << std::endl;

    session.design().reconnectSupplies();
    early_gr.sync(/*max_ovf_iters=*/1);

    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    auto st = captureStageTelemetry(session, "midplace", ms);
    if (!cfg.checkpoint_dir.empty()) {
      saveStageCheckpoint(session, cfg.checkpoint_dir, "midplace", cfg.min_corner_lib_paths, &st);
      early_gr.sync(/*max_ovf_iters=*/1);
    }
    telemetry.stages.push_back(std::move(st));
    if (!stage_progress.finish()) return res;
    if (shouldStopAfter(UnifiedStage::kMidplace, cfg)) {
      res.ok = true;
      res.stopped_early = true;
      telemetry.stopped_after = "midplace";
      return res;
    }
  }

  // Stage 3: Legalize + Post-Placement ConeOpt + AreaRecovery
  if (shouldRunStage(UnifiedStage::kLegalize, cfg)) {
    const FlowStageProgress stage_progress{cfg, telemetry, "legalize"};
    if (!stage_progress.start()) return res;
    const auto t0 = std::chrono::steady_clock::now();
    // Release any upstream GPU placement cache before discrete post-placement opt.
    if (cfg.release_gpu_cache_fn) cfg.release_gpu_cache_fn();

    const auto leg = legalizer::legalizeRepairPlacement(session.design());
    res.placement_legal = leg.ok;
    if (stage_progress.cancelled()) return res;

    legalizer::IncrementalAbacus abacus;
    if (abacus.init(session.design())) {
      std::vector<ieco::InstId> init_moved;
      abacus.applyPendingToDb(&init_moved);
    }

    EarlyFastEgrScope early_gr(session, parasitics, cfg, /*route_clock_nets=*/false, "legalize");
    if (!early_gr.active()) {
      parasitics.estimateAllPlacementRc();
      session.timing().updateIncremental();
    }
    field_port.buildFromDesign(session.design(), 32, 32);

    opt::CellCandidates candidates;
    candidates.build(session.design(), session.timing(), cfg.respect_dont_use);
    const auto dap = opt::DelayPenaltyTable::buildFromIeco(
        session.design(), session.timing(), scale.slew_typ);

    analysis::LocalConeEvaluator eval(session, parasitics, abacus.active() ? &abacus : nullptr);

    // Clock-sink-proportional pre-CTS utilization reserve: keeps sufficient whitespace
    // for CTS clock-tree buffers + skew padding so FF-heavy dense dies never exceed legal
    // capacity at CTS, while allowing area-neutral / self-funding restructuring above ceiling.
    const auto pre_cts_reserve =
        computePreCtsUtilizationReserve(session.design(), session.timing(), cfg.max_utilization);
    const double pre_cts_growth_ceiling = pre_cts_reserve.growth_ceiling;
    std::clog << "[iECO-PLACE-CTS-RESERVE] seq_sinks=" << pre_cts_reserve.seq_sinks
              << " icgs=" << pre_cts_reserve.icg_count
              << " leaf_fanout=" << pre_cts_reserve.leaf_fanout
              << " est_cts_bufs=" << pre_cts_reserve.est_cts_buffers
              << " avg_buf_um2=" << pre_cts_reserve.avg_clk_buf_area_um2
              << " raw_du=" << (pre_cts_reserve.raw_reserve_du * 100.0) << "%"
              << " reserve_du=" << (pre_cts_reserve.cts_reserve_du * 100.0) << "%"
              << " growth_ceiling=" << (pre_cts_growth_ceiling * 100.0) << "%"
              << " cur_util=" << (analysis::computePlaceableUtilization(session.design()) * 100.0)
              << "%\n";

    // Pre-RepairDesign forward topological slew/load-cap cleanup (zero buffers!)
    // Strictly enforce the CTS-aware utilization ceiling so dense FF/ICG dies preserve
    // CTS clock-buffer whitespace (zero-area VT swaps & load downsizes remain enabled above ceiling).
    {
      opt::ForwardSlewOptions fs_opts;
      fs_opts.check_hold = false;
      fs_opts.hold_margin_s = -1.0f;
      fs_opts.slew_ratio_thresh = std::min(0.85f, 1.0f - cfg.slew_margin);
      fs_opts.cap_ratio_thresh = std::min(0.75f, 1.0f - cfg.cap_margin);
      fs_opts.max_utilization = pre_cts_growth_ceiling;
      (void)opt::runForwardSlewPass(eval, scale, candidates, fs_opts);
    }

    // Post-placement DRV closure (respecting CTS-aware utilization reserve)
    {
      opt::RepairDesignOptions rd_opts;
      rd_opts.pre_placement = false;
      rd_opts.slew_margin = cfg.slew_margin;
      rd_opts.cap_margin = cfg.cap_margin;
      rd_opts.max_utilization = pre_cts_growth_ceiling;
      rd_opts.respect_dont_use = cfg.respect_dont_use;
      rd_opts.respect_dont_touch = cfg.respect_dont_touch;
      rd_opts.use_gr_routes = false;
      opt::runRepairDesign(session, parasitics, scale, &abacus, rd_opts);
      if (early_gr.active()) early_gr.sync(/*max_ovf_iters=*/2);
    }

    // Post-placement zero-demolition CriticalBranchBypass micro-pass (Topology G):
    // rescues any critical sink buried >=2 stages deep by synthesis / Midplace / RepairDesign
    // BEFORE CTS locks in clock skew!
    if (session.timing().globalMetrics().setup_wns < 0.0f) {
      opt::RepeaterTreeOptOptions byp_opts;
      const double byp_util = analysis::computePlaceableUtilization(session.design());
      byp_opts.max_utilization =
          std::min(cfg.max_utilization, std::max(byp_util, pre_cts_growth_ceiling));
      byp_opts.use_gr_routes = false;
      byp_opts.check_hold = false;
      byp_opts.hold_margin_s = -1.0f;
      byp_opts.enable_dissolve = false;
      byp_opts.enable_parallel_single = false;
      byp_opts.enable_balanced_inv_tree = false;
      byp_opts.enable_balanced_buf_tree = false;
      byp_opts.enable_super_sink_dp = false;
      byp_opts.enable_compact_hfn_tree = false;
      byp_opts.enable_dual_polarity_vg = false;
      byp_opts.enable_critical_branch_bypass = true;
      byp_opts.include_unbuffered_hfn = false;
      byp_opts.only_area_neutral_rebuilds = (byp_util >= pre_cts_growth_ceiling);
      byp_opts.max_commits = 64;
      byp_opts.field_port = &field_port;
      const auto byp_res = opt::runRepeaterTreeOpt(eval, scale, candidates, byp_opts);
      if (byp_res.critical_bypass_wins > 0) {
        std::clog << "[iECO-PLACE-BYP] byp=" << byp_res.critical_bypass_wins
                  << " ins=" << byp_res.inserted_repeaters
                  << " wns=" << (session.timing().globalMetrics().setup_wns * 1e12f) << "ps"
                  << std::endl;
      }
    }

    // High-throughput Wave-Batched Low-Stack & XOR3 Decomposer right BEFORE
    // BonnLogic DP + ConeOpt: decomposes 150-350+ critical HIGH_STACK (stack>=3 / inputs>=4)
    // & XOR3/XNOR3 gates in ~4-8s with <1us exact 64-bit TT CEC and 1 Abacus+ExactEgr+OpenSTA
    // per 64-gate net-disjoint wave (with binary-split rollback on regression).
    {
      const float pre_a1_wns_s = session.timing().globalMetrics().setup_wns;
      const double pre_a1_util = analysis::computePlaceableUtilization(session.design());
      const double pre_a1_ovf =
          (early_gr.active() && session.routing().isAttached())
              ? session.routing().totalOverflow()
              : 0.0;
      const double util_ceiling = pre_cts_growth_ceiling;
      if (std::isfinite(pre_a1_wns_s) && pre_a1_wns_s < -10e-12f &&
          pre_a1_ovf < 500.0 && abacus.active()) {
        const double placeable_um2 = analysis::computePlaceableAreaUm2(session.design());
        // Continuous CTS-reserved headroom allocation (no hardcoded 0.90 wall):
        // allocate up to 50% of remaining pre-CTS growth headroom (capped at 6%), decaying
        // smoothly to 0.0 at pre_cts_growth_ceiling so area-neutral / self-funding transforms
        // still run above ceiling without stealing CTS clock-buffer whitespace.
        const double headroom = std::max(0.0, util_ceiling - pre_a1_util);
        const double total_allowed_du = std::min(0.06, 0.50 * headroom);
        const double total_area_budget_um2 = total_allowed_du * placeable_um2;

        opt::BatchedLowStackOptions b_opts;
        b_opts.max_waves = 10u;
        b_opts.max_gates_per_wave = 32u;
        b_opts.max_commits = 512u;
        b_opts.use_area_budget = true;
        b_opts.max_area_growth_um2 = total_area_budget_um2 * 0.65;
        b_opts.max_utilization =
            std::min(cfg.max_utilization, std::max(pre_a1_util, util_ceiling));
        // Pre-CTS clocks are ideal (matching ConeOpt right below): never let 0.1ps ideal-clock
        // hold jitter block pre-CTS low-stack setup decomposition!
        b_opts.check_hold = false;
        b_opts.hold_margin_s = -1.0f;
        b_opts.max_wall_seconds = 0.0;  // deterministic convergence-driven exit (no wall-clock cutoff)
        b_opts.field_port = &field_port;
        const auto b_res = opt::runBatchedLowStackDecomposer(eval, scale, candidates, b_opts);
        std::clog << "[iECO-PLACE-BATCH-LOWSTACK] waves=" << b_res.waves_run
                  << " scan=" << b_res.candidates_scanned
                  << " map=" << b_res.candidates_mapped
                  << " commits=" << b_res.commits
                  << " hs=" << b_res.high_stack_commits
                  << " xor3=" << b_res.xor3_commits
                  << " splits=" << b_res.wave_splits
                  << " rej(cec=" << b_res.rejected_cec
                  << ",upcap=" << b_res.rejected_up_cap
                  << ",leg=" << b_res.rejected_legal
                  << ",drv=" << b_res.rejected_drv
                  << ",hold=" << b_res.rejected_hold
                  << ",tim=" << b_res.rejected_timing << ")"
                  << " wns=" << (b_res.wns_before_s * 1e12f) << "->"
                  << (b_res.wns_after_s * 1e12f) << "ps"
                  << " tns=" << (b_res.tns_before_s * 1e9f) << "->"
                  << (b_res.tns_after_s * 1e9f) << "ns"
                  << " da_um2=" << b_res.net_area_delta_um2
                  << " wall_ms=" << b_res.elapsed_ms << std::endl;
        if (b_res.commits > 0) {
          session.design().reconnectSupplies();
          if (early_gr.active()) early_gr.sync(/*max_ovf_iters=*/1);
        }

        // Surgical post-placement BonnLogic (AND-OR/MUX2 Eq. 6/7 DP) + module_a_electrical
        // multi-gate path restructuring pass BEFORE ConeOpt so ConeOpt immediately sizes
        // newly decomposed low-stack gates up to X8-X16 under live ExactEgr + Abacus + SAT CEC.
        const float post_b_wns_s = session.timing().globalMetrics().setup_wns;
        const double rem_area_um2 = std::max(0.0, total_area_budget_um2 - b_res.net_area_delta_um2);
        const double post_b_util = analysis::computePlaceableUtilization(session.design());
        const double post_b_headroom = std::max(0.0, util_ceiling - post_b_util);
        const double a1_area_cap_um2 =
            std::min(rem_area_um2, std::min(0.015, 0.30 * post_b_headroom) * placeable_um2);
        if (std::isfinite(post_b_wns_s) && post_b_wns_s < -10e-12f) {
          opt::AndOrRestructureOptions a1_opts;
          a1_opts.max_paths = 64u;
          a1_opts.max_commits = 20u;
          a1_opts.max_trials = 104u;
          a1_opts.max_non_wns_commits = 6u;
          a1_opts.max_consecutive_failed_trials = 36u;
          a1_opts.use_area_budget = true;
          a1_opts.max_area_growth_um2 = a1_area_cap_um2;
          // Pre-CTS clocks are ideal (matching BatchedLowStack & ConeOpt): never block pre-CTS
          // setup path restructuring on ideal-clock hold jitter!
          a1_opts.check_hold = false;
          a1_opts.hold_margin_s = -1.0f;
          a1_opts.enable_parity_tree_restructure = true;
          a1_opts.max_wall_seconds = 0.0;  // 100% deterministic (no wall-clock cutoff)
          a1_opts.field_port = &field_port;
          const auto a1_res = opt::runAndOrPathRestructurer(eval, scale, candidates, a1_opts);
          std::clog << "[iECO-PLACE-BONNLOGIC] commits=" << a1_res.commits
                    << " trials=" << a1_res.trials_evaluated
                    << " elec=" << a1_res.electrical_trials
                    << " short=" << a1_res.short_commits
                    << " parity=" << a1_res.parity_commits
                    << " wns=" << (a1_res.wns_before_s * 1e12f) << "->"
                    << (a1_res.wns_after_s * 1e12f) << "ps"
                    << " tns=" << (a1_res.tns_before_s * 1e9f) << "->"
                    << (a1_res.tns_after_s * 1e9f) << "ns"
                    << " da_um2=" << a1_res.net_area_delta_um2
                    << " wall_ms=" << a1_res.elapsed_ms << std::endl;
          if (a1_res.commits > 0 && early_gr.active()) {
            session.design().reconnectSupplies();
            early_gr.sync(/*max_ovf_iters=*/1);
          }
        }
      }
    }

    if (stage_progress.cancelled()) return res;
    if (cfg.enable_post_place_cone_opt) {
      const double pre_co_util = analysis::computePlaceableUtilization(session.design());
      const double co_headroom = std::max(0.0, pre_cts_growth_ceiling - pre_co_util);
      opt::ConeOptOptions co_opts;
      co_opts.use_slack_loss_cones = cfg.coneopt_slack_loss_cones;
      co_opts.independent_topology_waves = cfg.coneopt_independent_topology_waves;
      co_opts.per_group_band = cfg.coneopt_per_group_band;
      co_opts.flow_ranking = cfg.coneopt_flow_ranking;
      // Pre-CTS clocks are ideal: never let ideal-clock hold block pre-CTS setup optimization!
      co_opts.check_hold = false;
      co_opts.hold_margin_s = -1.0f;
      co_opts.use_gr_routes = false;
      co_opts.max_utilization =
          std::min(cfg.max_utilization, std::max(pre_co_util, pre_cts_growth_ceiling));
      co_opts.wns_focus_max_utilization = co_opts.max_utilization;
      co_opts.enforce_area_budget = true;
      co_opts.max_area_growth_fraction =
          (pre_co_util > 0.05) ? std::min(0.25, co_headroom / pre_co_util) : co_headroom;
      co_opts.max_commits_per_phase = std::max<uint32_t>(256u, session.design().aliveInstCount() / 12u);
      co_opts.enable_post_place_resyn_a1 = cfg.enable_post_place_resyn_a1;
      co_opts.enable_post_place_resyn_a2 = cfg.enable_post_place_resyn_a2;
      // Pre-CTS clocks are ideal (matching co_opts.check_hold above): never let ideal-clock
      // hold jitter block pre-CTS post-placement resyn!
      co_opts.post_place_resyn_check_hold = false;
      co_opts.post_place_resyn_hold_margin_s = -1.0f;
      co_opts.field_port = &field_port;
      const auto co = opt::runConeOpt(eval, scale, candidates, dap.valid() ? &dap : nullptr, co_opts);
      res.cone_opt_commits = co.zero_disp_commits + co.wide_band_commits +
                             co.tns_band_commits + co.wns_focus_commits + co.polish_commits;
      if (early_gr.active()) early_gr.sync(/*max_ovf_iters=*/2);

      // Fast Post-ConeOpt 2nd surgical BonnLogic + XOR3/high-stack decomposition pass
      // to mop up X4-capped HIGH_STACK & XOR3 gates exposed AFTER ConeOpt sizing (e.g. cga/chacha),
      // followed by a fast local ConeOpt polish when edits commit.
      const float post_co_wns_s = session.timing().globalMetrics().setup_wns;
      const double post_co_util = analysis::computePlaceableUtilization(session.design());
      const double post_co_ovf =
          (early_gr.active() && session.routing().isAttached())
              ? session.routing().totalOverflow()
              : 0.0;
      const double post_co_cap = pre_cts_growth_ceiling;
      if (std::isfinite(post_co_wns_s) && post_co_wns_s < -15e-12f &&
          post_co_ovf < 200.0 && abacus.active()) {
        opt::AndOrRestructureOptions a2_opts;
        a2_opts.max_paths = 48u;
        a2_opts.max_commits = 10u;
        a2_opts.max_trials = 64u;
        a2_opts.max_non_wns_commits = 4u;
        a2_opts.max_consecutive_failed_trials = 24u;
        a2_opts.use_area_budget = true;
        const double post_co_headroom = std::max(0.0, post_co_cap - post_co_util);
        const double du2 = std::min(0.010, 0.25 * post_co_headroom);
        a2_opts.max_area_growth_um2 = du2 * analysis::computePlaceableAreaUm2(session.design());
        a2_opts.check_hold = false;
        a2_opts.hold_margin_s = -1.0f;
        a2_opts.enable_parity_tree_restructure = true;
        a2_opts.max_wall_seconds = 0.0;  // 100% deterministic (no wall-clock cutoff)
        a2_opts.field_port = &field_port;
        const auto a2_res = opt::runAndOrPathRestructurer(eval, scale, candidates, a2_opts);
        std::clog << "[iECO-PLACE-BONNLOGIC-POSTCO] commits=" << a2_res.commits
                  << " trials=" << a2_res.trials_evaluated
                  << " elec=" << a2_res.electrical_trials
                  << " short=" << a2_res.short_commits
                  << " parity=" << a2_res.parity_commits
                  << " wns=" << (a2_res.wns_before_s * 1e12f) << "->"
                  << (a2_res.wns_after_s * 1e12f) << "ps"
                  << " tns=" << (a2_res.tns_before_s * 1e9f) << "->"
                  << (a2_res.tns_after_s * 1e9f) << "ns"
                  << " da_um2=" << a2_res.net_area_delta_um2
                  << " wall_ms=" << a2_res.elapsed_ms << std::endl;
        if (a2_res.commits > 0) {
          session.design().reconnectSupplies();
          if (early_gr.active()) early_gr.sync(/*max_ovf_iters=*/1);
          const double pre_co2_util = analysis::computePlaceableUtilization(session.design());
          const double co2_headroom = std::max(0.0, pre_cts_growth_ceiling - pre_co2_util);
          opt::ConeOptOptions co2_opts = co_opts;
          co2_opts.max_utilization =
              std::min(cfg.max_utilization, std::max(pre_co2_util, pre_cts_growth_ceiling));
          co2_opts.wns_focus_max_utilization = co2_opts.max_utilization;
          co2_opts.enforce_area_budget = true;
          co2_opts.max_area_growth_fraction =
              (pre_co2_util > 0.05) ? std::min(0.25, co2_headroom / pre_co2_util) : co2_headroom;
          co2_opts.max_commits_per_phase = 128u;
          co2_opts.enable_post_place_resyn_a1 = false;
          co2_opts.enable_post_place_resyn_a2 = false;
          const auto co2 =
              opt::runConeOpt(eval, scale, candidates, dap.valid() ? &dap : nullptr, co2_opts);
          res.cone_opt_commits += co2.zero_disp_commits + co2.wide_band_commits +
                                  co2.tns_band_commits + co2.wns_focus_commits + co2.polish_commits;
          if (early_gr.active()) early_gr.sync(/*max_ovf_iters=*/1);
        }
      }
    }

    const double pre_ar_util = analysis::computePlaceableUtilization(session.design());
    const bool over_cts_ceiling = (pre_ar_util > pre_cts_growth_ceiling);
    if (stage_progress.cancelled()) return res;
    if (cfg.enable_post_place_area_recovery || over_cts_ceiling) {
      opt::AreaRecoveryOptions ar_opts;
      ar_opts.clk_period_s = scale.clk_period;
      ar_opts.d_fo4_s = scale.d_fo4;
      ar_opts.hold_margin_s = -1.0f;
      ar_opts.field_port = &field_port;
      if (over_cts_ceiling) {
        ar_opts.protect_vt_below_slack_s =
            (scale.clk_period > 0.0f) ? std::max(250e-12f, 0.12f * scale.clk_period) : 250e-12f;
        ar_opts.max_edits = std::max<uint32_t>(ar_opts.max_edits,
                                               session.design().aliveInstCount() / 24u);
      }
      const auto ar = opt::runAreaRecovery(eval, candidates, ar_opts);
      res.area_recovery_edits = ar.overdrive_resized + ar.area_resized + ar.deleted_buffers;
    }

    // Post-ConeOpt / Post-AreaRecovery Non-SDC ICG Slew-DRV Shield!
    // Runs AFTER S5B1 & ConeOpt so it NEVER steals Midplace/S5B1 whitespace, wiping out
    // residual non-SDC ICG max_transition cliffs (e.g. heavily loaded ICG nets)
    // right before final legalization. Zero overhead (<1ms) on designs without overloaded ICGs!
    {
      const auto icg_sh = opt::runNonSdcIcgSlewShield(
          session, parasitics, pre_cts_growth_ceiling,
          cfg.respect_dont_use, cfg.respect_dont_touch);
      if (icg_sh.icg_shielded > 0) {
        std::clog << "[iECO-PLACE-ICG-SHIELD] scanned=" << icg_sh.icg_nets_scanned
                  << " shielded=" << icg_sh.icg_shielded
                  << " downsized=" << icg_sh.icg_downsized
                  << " buf=" << icg_sh.shield_master
                  << " slew=" << icg_sh.slew_vios_before << "->" << icg_sh.slew_vios_after
                  << " util=" << (icg_sh.util_before * 100.0) << "%->"
                  << (icg_sh.util_after * 100.0) << "%" << std::endl;
      }
    }

    // Final placement legality guarantee before CTS.
    const auto final_leg = legalizer::legalizeRepairPlacement(session.design());
    res.placement_legal = final_leg.ok;
    session.design().reconnectSupplies();
    early_gr.sync(/*max_ovf_iters=*/2);

    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    auto st = captureStageTelemetry(session, "legalize", ms);
    if (!cfg.checkpoint_dir.empty()) {
      saveStageCheckpoint(session, cfg.checkpoint_dir, "legalize", cfg.min_corner_lib_paths, &st);
      early_gr.sync(/*max_ovf_iters=*/2);
    }
    telemetry.stages.push_back(std::move(st));
    if (!stage_progress.finish()) return res;
    if (shouldStopAfter(UnifiedStage::kLegalize, cfg)) {
      res.ok = res.placement_legal;
      res.stopped_early = true;
      telemetry.stopped_after = "legalize";
      return res;
    }
  }

  res.ok = !shouldRunStage(UnifiedStage::kLegalize, cfg) || res.placement_legal;
  return res;
}

bool runPhysicalLensLowStackResyn(ieco::EcoSession& session, const UnifiedFlowConfig& cfg,
                                  const opt::Phase2Options& phase2) {
  const bool shared_phase2 = phase2.engine != opt::Phase2Engine::kLegacy;
  auto& design = session.design();
  auto& timing = session.timing();
  if (!design.isAttached() || !timing.isAttached()) return false;
  const auto t_p2_total0 = std::chrono::steady_clock::now();
  const auto elapsedSec = [](auto t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };
  double early_gr_s = 0.0;
  double hfn_s = 0.0;
  double rd_s = 0.0;
  double resyn_s = 0.0;
  double cleanup_s = 0.0;
  const size_t initial_insts = design.aliveInstCount();

  if (!cfg.dont_use_patterns.empty()) {
    applyDontUsePatterns(design, cfg.dont_use_patterns);
  }
  if (cfg.max_fanout > 0.0f) {
    timing.setDesignMaxFanout(cfg.max_fanout);
  }

  (void)syncClockNetFlagsFromTiming(design, timing);

  analysis::ParasiticEstimator parasitics(design, timing, nullptr, buildParasiticEstimatorOptions(cfg));
  // Run FastEGR placement RC BEFORE Phase-2 SpatialHFN so HFN & lens evaluation
  // see congestion-aware L/Z-shape RC with zero 3D ExactEgr overhead.
  const auto t_egr0 = std::chrono::steady_clock::now();
  EarlyFastEgrScope early_gr(session, parasitics, cfg, /*route_clock_nets=*/false, "phase2_lens");
  if (!early_gr.active()) {
    parasitics.estimateAllPlacementRc(/*include_clocks=*/false);
    timing.updateIncremental();
  }
  early_gr_s = elapsedSec(t_egr0);
  const auto scale = analysis::TechDesignScale::calibrate(design, timing);

  // Record original combinational instances & signal nets BEFORE opening temp HFN/RD lens tx.
  std::unordered_set<ieco::InstId> orig_comb_insts;
  for (ieco::InstId inst = 0; inst < design.numInstSlots(); ++inst) {
    if (!design.isInstAlive(inst)) continue;
    const ieco::MasterId mid = design.instMaster(inst);
    if (mid == ieco::kInvalidId || !design.isMasterCore(mid)) continue;
    if (timing.isMasterSequential(mid) || timing.isMasterClockGating(mid)) continue;
    orig_comb_insts.insert(inst);
  }
  std::unordered_set<ieco::NetId> orig_nets;
  auto captureSignalNets = [&] {
    for (ieco::NetId nid = 0; nid < design.numNetSlots(); ++nid) {
      if (design.isNetAlive(nid) && !design.isClockNet(nid)) orig_nets.insert(nid);
    }
  };
  if (!shared_phase2) captureSignalNets();

  // Step 1: Build persistent SpatialHFN tree FIRST (flattens 45ns unbuffered fanout cliffs),
  //         then run temporary RepairDesign inside `rd_tx` to capture clean physical post-HFN
  //         Top-30% cone selection, PI arrivals/slews, and PO cap ceilings, and roll back ONLY
  //         the temporary `rd_buf` walls while KEEPING the spatial HFN tree intact!
  const double raw_util = analysis::computePlaceableUtilization(design);
  const bool dense = (raw_util >= 0.80);
  const double cap_util = std::min<double>(
      std::max<double>(0.86, cfg.max_utilization - 0.04),
      std::max<double>(0.86, raw_util + 0.055));

  // DesignView appends instances. Snapshot both limits around SpatialHFN,
  // before temporary RD or either mapping engine can create other buffers.
  const auto first_hfn_slot = design.numInstSlots();
  std::unordered_set<ieco::InstId> first_hfn_buffers;
  const bool pre_dense_keep = (raw_util >= 0.80);
  double util_post_hfn = raw_util;
  double hfn_shock = 0.0;
  bool defer_hfn_to_s5b1 = false;
  const auto t_hfn0 = std::chrono::steady_clock::now();
  {
    opt::SpatialHfnOptions hfn_opts;
    hfn_opts.compact_area_mode = dense;
    hfn_opts.enable_two_tier_area_hfn = cfg.enable_two_tier_hfn;
    // Enable compact inverter HFN trees on all KEEP GP0 runs (paired with shared-load
    // BUF vs INV scoring in spatial_hfn.cpp). When shared_phase2 + deferred_midplace_opt
    // starts below 80% util, probe deferral with a reversible pure-buffer lens first so
    // DEFER runs can still dissolve 100% of temporary GP0 buffers before cold GP1, while
    // KEEP runs (high post-HFN util or shock) immediately
    // roll back the probe and rebuild with allow_inverter_tree = true!
    const bool may_defer = shared_phase2 && cfg.deferred_midplace_opt && !pre_dense_keep;
    hfn_opts.allow_inverter_tree = !may_defer;
    hfn_opts.hfn_fanout_threshold = 32;
    hfn_opts.leaf_max_fanout = dense ? 24u : 16u;
    hfn_opts.trunk_max_fanout = dense ? 12u : 8u;
    hfn_opts.max_utilization = cap_util;
    hfn_opts.respect_dont_use = cfg.respect_dont_use;
    hfn_opts.respect_dont_touch = cfg.respect_dont_touch;

    if (may_defer) {
      const auto pre_hfn_nets = design.numNetSlots();
      bool rebuild_keep_with_inv = false;
      {
        ieco::EcoTransaction hfn_tx(design);
        (void)opt::runSpatialHfnSynthesis(session, parasitics, hfn_opts);
        design.reconnectSupplies();
        util_post_hfn = analysis::computePlaceableUtilization(design);
        hfn_shock = (util_post_hfn - raw_util) / std::max(0.01, 1.0 - util_post_hfn);
        defer_hfn_to_s5b1 = (util_post_hfn < 0.81) && (hfn_shock < 0.35);
        if (defer_hfn_to_s5b1) {
          hfn_tx.commit();
        } else {
          parasitics.eraseNetsFrom(pre_hfn_nets);
          hfn_tx.rollback();
          rebuild_keep_with_inv = true;
        }
      }
      if (rebuild_keep_with_inv) {
        timing.reconcileReclaimedSlots();
        if (early_gr.active()) {
          early_gr.sync(/*max_ovf_iters=*/0);
        } else {
          parasitics.estimateAllPlacementRc(/*include_clocks=*/false);
          timing.updateIncremental();
        }
        hfn_opts.allow_inverter_tree = true;
        (void)opt::runSpatialHfnSynthesis(session, parasitics, hfn_opts);
        design.reconnectSupplies();
        util_post_hfn = analysis::computePlaceableUtilization(design);
        hfn_shock = (util_post_hfn - raw_util) / std::max(0.01, 1.0 - util_post_hfn);
      }
    } else {
      (void)opt::runSpatialHfnSynthesis(session, parasitics, hfn_opts);
      design.reconnectSupplies();
      util_post_hfn = analysis::computePlaceableUtilization(design);
      hfn_shock = (util_post_hfn - raw_util) / std::max(0.01, 1.0 - util_post_hfn);
      defer_hfn_to_s5b1 = false;
    }

    if (shared_phase2) {
      const auto end_hfn_slot = design.numInstSlots();
      for (ieco::InstId i = first_hfn_slot; i < end_hfn_slot; ++i) {
        if (!design.isInstAlive(i)) continue;
        const auto mid = design.instMaster(i);
        if (timing.isMasterBuffer(mid) || timing.isMasterInverter(mid)) {
          first_hfn_buffers.insert(i);
        }
      }
      std::clog << "[PHASE2-HFN-GATE] util=" << (raw_util * 100.0) << "%->"
                << (util_post_hfn * 100.0) << "% shock=" << hfn_shock
                << " bufs=" << first_hfn_buffers.size()
                << " allow_inv=" << (hfn_opts.allow_inverter_tree ? 1 : 0)
                << " defer_to_s5b1=" << (defer_hfn_to_s5b1 ? 1 : 0) << '\n';
    }
  }

  // Incrementally sync newly created HFN nets into ExactEgr so temporary RD, lens sampling,
  // and Phase 2 cone evaluation all see up-to-date 3D layer-assigned RC.
  if (early_gr.active()) {
    early_gr.sync(/*max_ovf_iters=*/2);
  } else {
    parasitics.estimateAllPlacementRc(/*include_clocks=*/false);
    timing.updateIncremental();
  }
  hfn_s = elapsedSec(t_hfn0);

  // Match the original logic selection, but include every newly split HFN
  // branch in the post-RD timing snapshot. Keep a list for selective rollback.
  const auto t_rd0 = std::chrono::steady_clock::now();
  const auto pre_rd_nets = design.numNetSlots();
  std::vector<ieco::MasterId> originals;
  std::vector<std::pair<ieco::InstId, ieco::MasterId>> resized;
  if (shared_phase2) {
    captureSignalNets();
    originals.resize(design.numInstSlots(), ieco::kInvalidId);
    for (ieco::InstId i = 0; i < originals.size(); ++i)
      if (design.isInstAlive(i)) originals[i] = design.instMaster(i);
  }
  opt::LowStackPhysicalLens lens;
  {
    ieco::EcoTransaction rd_tx(design);
    opt::RepairDesignOptions rd_opts;
    rd_opts.pre_placement = true;
    rd_opts.slew_margin = 0.0f;
    rd_opts.cap_margin = 0.0f;
    rd_opts.max_fanout_override = 32.0f;
    rd_opts.max_passes = 2u;
    rd_opts.max_buffers = early_gr.active()
                              ? std::max<uint32_t>(512u, design.aliveInstCount() / 6u)
                              : std::max<uint32_t>(256u, design.aliveInstCount() / 16u);
    rd_opts.max_utilization = cap_util;
    rd_opts.respect_dont_use = cfg.respect_dont_use;
    rd_opts.respect_dont_touch = cfg.respect_dont_touch;
    rd_opts.use_gr_routes = false;
    (void)opt::runRepairDesign(session, parasitics, scale, nullptr, rd_opts);

    design.reconnectSupplies();
    early_gr.sync(/*max_ovf_iters=*/1);
    lens = opt::captureLowStackPhysicalLens(session, orig_comb_insts, orig_nets,
                                            cfg.midplace_lowstack_scope, !shared_phase2,
                                            shared_phase2);
    if (shared_phase2) {
      for (ieco::InstId i = 0; i < originals.size(); ++i) {
        if (originals[i] == ieco::kInvalidId) continue;
        if (!design.isInstAlive(i)) throw std::runtime_error("RD deleted an original instance");
        if (originals[i] != design.instMaster(i)) resized.emplace_back(i, design.instMaster(i));
      }
      parasitics.eraseNetsFrom(pre_rd_nets);
    }
    rd_tx.rollback();
  }
  if (shared_phase2) {
    timing.reconcileReclaimedSlots();
    ieco::EcoTransaction replay(design);
    for (const auto& [i, master] : resized) {
      if (!design.isInstAlive(i) || !design.replaceMaster(i, master))
        throw std::runtime_error("Phase 2 failed to restore RD sizing");
    }
    replay.commit();
  }

  design.reconnectSupplies();
  early_gr.sync(/*max_ovf_iters=*/1);
  rd_s = elapsedSec(t_rd0);

  const auto t_resyn0 = std::chrono::steady_clock::now();
  if (shared_phase2) {
    if (!lens.valid) {
      std::clog << "[PHASE2-PREP] rd_resizes_replayed=" << resized.size()
                << " selected=0 (no eligible combinational selection; skipping Phase 2 resynthesis)\n";
      tracePhase2Sta(session, "post_commit");
    } else {
      opt::Phase2Options eff_phase2 = phase2;
      const auto phase2_cts_res =
          computePreCtsUtilizationReserve(design, timing, cfg.max_utilization);
      const double phase2_max_util =
          std::clamp(phase2_cts_res.growth_ceiling, std::min(0.01, cfg.max_utilization),
                     cfg.max_utilization);
      const double cur_phase2_util = analysis::computePlaceableUtilization(design);
      // Drive Phase-2 cone scope continuously from the active failing-cone frontier,
      // live CTS-reserved pre-CTS utilization headroom, and netlist scale (preserving
      // explicit user overrides such as --phase2-max-cones 5 or shadow diagnostics).
      if (eff_phase2.engine == opt::Phase2Engine::kPhySyn && !eff_phase2.shadow &&
          (eff_phase2.max_cones == 0u || eff_phase2.max_cones == 10u)) {
        eff_phase2.max_cones = computePhase2FrontierConeScope(
            lens.selected_insts.size(), cur_phase2_util, phase2_max_util,
            design.aliveInstCount());
      }
      std::clog << "[PHASE2-PREP] rd_resizes_replayed=" << resized.size()
                << " selected=" << lens.selected_insts.size()
                << " signal_nets_in_snapshot=" << orig_nets.size()
                << " max_cones=" << eff_phase2.max_cones
                << " cur_util=" << (cur_phase2_util * 100.0) << "%"
                << " cts_reserve=" << (phase2_cts_res.cts_reserve_du * 100.0) << "%"
                << " phase2_max_util=" << (phase2_max_util * 100.0) << "%\n";
      opt::runPhase2Resyn(session, parasitics, lens, eff_phase2, phase2_max_util,
                          cfg.respect_dont_use);
      tracePhase2Sta(session, "post_commit");
    }
  } else {
    // Step 2: Run PR #600 Pareto Low-Stack Top-30% Resyn with HFN trees protected and
    //         exact physical post-HFN lens (100% live SAT CEC + Delay-Area-Util Pareto!).
    opt::LowStackConeResynOptions ls_opts;
    ls_opts.scope = cfg.midplace_lowstack_scope;
    ls_opts.respect_dont_use = cfg.respect_dont_use;
    ls_opts.protect_arithmetic_atoms = true;
    ls_opts.protect_hfn_repeaters = true;   // Keep persistent HFN trees intact!
    ls_opts.max_internal_fanout = 16u;      // Never pull >16-fanout HFN nets inside ABC
    ls_opts.pick_min_delay = cfg.midplace_lowstack_min_delay;
    ls_opts.enable_pareto_select = !cfg.midplace_lowstack_min_delay;
    ls_opts.area_delay_weight = 1.5;        // PR #600 default weight (density-ramped above 80% util)
    ls_opts.max_util_delta = 0.06;
    ls_opts.max_gate_expansion_ratio = 1.65;
    ls_opts.physical_lens = lens.valid ? &lens : nullptr;
    const double pre_util = analysis::computePlaceableUtilization(design);
    ls_opts.max_utilization =
        std::min<double>(cfg.max_utilization - 0.06, std::max<double>(0.84, pre_util + 0.06));
    const auto ls_res = opt::runLowStackConeResyn(session, ls_opts);
    if (!ls_res.ok) {
      throw std::runtime_error("physical-lens lowstack resyn failed: " + ls_res.error);
    }
  }
  resyn_s = elapsedSec(t_resyn0);

  // Step 3: Under shared_phase2 + deferred_midplace_opt, honor the continuum whitespace-
  // absorption gate: dissolve 100% of temporary GP0 HFN buffers before cold GP1 when
  // whitespace can cleanly absorb S5B1-W1 HFN; keep GP0 HFN trees intact on tight-whitespace
  // / high-shock dies so GP1 co-places buffers smoothly with their sinks from ov=1.0->0.07.
  const auto t_cleanup0 = std::chrono::steady_clock::now();
  if (shared_phase2 && cfg.deferred_midplace_opt && !defer_hfn_to_s5b1) {
    std::clog << "[PHASE2-CLEANUP] keeping " << first_hfn_buffers.size()
              << " GP0 HFN buffers for GP1 co-placement (util_post=" << (util_post_hfn * 100.0)
              << "%, shock=" << hfn_shock << ")\n";
    early_gr.sync(/*max_ovf_iters=*/1);
    tracePhase2Sta(session, "post_cleanup");
    cleanup_s = elapsedSec(t_cleanup0);
    std::clog << "[PHASE2-TIMING] total_s=" << elapsedSec(t_p2_total0)
              << " early_gr_s=" << early_gr_s << " hfn_s=" << hfn_s
              << " rd_s=" << rd_s << " resyn_s=" << resyn_s
              << " cleanup_s=" << cleanup_s << " insts=" << initial_insts << "\n";
    return true;
  }
  opt::RemoveBuffersOptions rb_opts;
  rb_opts.respect_dont_touch = cfg.respect_dont_touch;
  rb_opts.remove_abc_inv_pairs = true;
  if (shared_phase2) {
    rb_opts.allowed_insts = &first_hfn_buffers;
  }
  const auto cleanup = opt::removeRedundantBuffers(session, nullptr, rb_opts);
  design.reconnectSupplies();
  if (shared_phase2) {
    std::clog << "[PHASE2-CLEANUP] hfn_bufs=" << first_hfn_buffers.size()
              << " removed=" << cleanup.removed_count
              << " protected=" << cleanup.skipped_protected
              << " clock=" << cleanup.skipped_clock << '\n';
    early_gr.sync(/*max_ovf_iters=*/1);
    tracePhase2Sta(session, "post_cleanup");
  }
  cleanup_s = elapsedSec(t_cleanup0);
  std::clog << "[PHASE2-TIMING] total_s=" << elapsedSec(t_p2_total0)
            << " early_gr_s=" << early_gr_s << " hfn_s=" << hfn_s
            << " rd_s=" << rd_s << " resyn_s=" << resyn_s
            << " cleanup_s=" << cleanup_s << " insts=" << initial_insts << "\n";
  return true;
}

}  // namespace ecc_placeopt::flows
