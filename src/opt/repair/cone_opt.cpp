// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/repair/cone_opt.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>

#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/opt/repair/analytical_sizer.hpp"
#include "ecc_placeopt/opt/repair/repair_setup.hpp"
#include "ecc_placeopt/opt/repair/repeater_tree_opt.hpp"
#include "ecc_placeopt/opt/resyn/and_or_path_restructurer.hpp"
#include "ecc_placeopt/opt/resyn/local_window_resyn.hpp"

namespace ecc_placeopt::opt {

ConeOptResult runConeOpt(analysis::LocalConeEvaluator& eval,
                         const analysis::TechDesignScale& scale,
                         const CellCandidates& candidates,
                         const DelayPenaltyTable* dap_table,
                         const ConeOptOptions& opts) {
  const auto t0 = std::chrono::steady_clock::now();
  ConeOptResult res;
  auto remainingWallS = [&]() -> double {
    if (opts.max_wall_s <= 0.0) return 0.0;
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return std::max(0.0, opts.max_wall_s - elapsed);
  };
  auto wallBudgetExceeded = [&]() -> bool {
    return opts.max_wall_s > 0.0 && remainingWallS() <= 0.0;
  };
  eval.timing().updateIncremental();
  const auto before = eval.timing().globalMetrics();
  res.wns_before_s = before.setup_wns;
  res.tns_before_s = before.setup_tns;

  auto computeCoreCellAreaUm2 = [&]() -> double {
    const auto& d = eval.design();
    const double dbu = std::max(1.0, static_cast<double>(d.dbuPerMicron()));
    const double inv = 1.0 / (dbu * dbu);
    double area = 0.0;
    const uint32_t ni = d.numInstSlots();
    for (uint32_t id = 0; id < ni; ++id) {
      if (!d.isInstAlive(id)) continue;
      const ieco::MasterId mid = d.instMaster(id);
      if (!d.isMasterCore(mid) || d.isMasterFiller(mid) ||
          d.isMasterEndcap(mid) || d.isMasterWelltap(mid)) {
        continue;
      }
      const auto sz = d.masterSize(mid);
      area += static_cast<double>(sz.w) * static_cast<double>(sz.h) * inv;
    }
    return area;
  };
  const bool use_area_budget = opts.enforce_area_budget || (opts.max_area_growth_fraction > 0.0);
  res.area_before_um2 = computeCoreCellAreaUm2();
  const double total_area_budget_um2 =
      use_area_budget ? std::max(0.0, opts.max_area_growth_fraction * res.area_before_um2) : 0.0;
  const uint32_t natural_commit_cap =
      std::max<uint32_t>({opts.max_commits_per_phase, 2048u, eval.design().aliveInstCount() / 4u});
  auto remainingAreaBudgetUm2 = [&](double cumulative_share) -> double {
    const double used = computeCoreCellAreaUm2() - res.area_before_um2;
    return std::max(0.0, total_area_budget_um2 * cumulative_share - used);
  };

  const double init_util =
      (eval.abacus() && eval.abacus()->active())
          ? eval.abacus()->averageSubrowUtilization()
          : analysis::computePlaceableUtilization(eval.design());
  const double init_live_ovf =
      eval.routing().isAttached() ? eval.routing().totalOverflow() : 0.0;
  const bool sparse_near_closed =
      (init_util < 0.88 && init_live_ovf < 100.0 && before.setup_wns >= -50e-12f);
  const float eff_over_ratio =
      sparse_near_closed ? std::max(opts.over_target_ratio, 0.18f) : opts.over_target_ratio;
  const float over_target_s =
      (scale.clk_period > 0.0f)
          ? std::clamp(eff_over_ratio * scale.clk_period, 100e-12f,
                       sparse_near_closed ? 300e-12f : 260e-12f)
          : std::max(0.75f * scale.d_fo4, 100e-12f);

  auto accumulate = [&](const RepairSetupResult& sub, uint32_t& phase_commits) {
    res.upsized_cells += sub.upsized_cells;
    res.endpoint_ff_swaps += sub.endpoint_ff_swaps;
    res.load_downsizes += sub.load_downsizes;
    res.chain_resizes += sub.chain_resizes;
    res.restructures += sub.restructures;
    res.unbuffered_cells += sub.unbuffered_cells;
    res.pin_swaps += sub.pin_swaps;
    res.cloned_cells += sub.cloned_cells;
    res.moved_cells += sub.moved_cells;
    res.rebuffered_nets += sub.rebuffered_nets;
    res.branch_splits += sub.branch_splits;
    res.logic_isolations += sub.logic_isolations;
    res.inserted_buffers += sub.inserted_buffers;
    res.analytical_probes += sub.analytical_probes;
    res.trial_probes += sub.trial_probes;
    res.phase_b_proposals += sub.phase_b_proposals;
    res.load_isolation_probes += sub.load_isolation_probes;
    res.load_isolation_proposals += sub.load_isolation_proposals;
    res.load_isolation_commits += sub.load_isolation_commits;
    res.inverter_pair_probes += sub.inverter_pair_probes;
    res.inverter_pair_proposals += sub.inverter_pair_proposals;
    res.inverter_pair_commits += sub.inverter_pair_commits;
    res.wave_rollbacks += sub.wave_rollbacks;
    res.wave_bisections += sub.wave_bisections;
    res.sta_trials += sub.sta_trials;
    res.local_trials += sub.local_trials;
    res.explicit_full_trials += sub.explicit_full_trials;
    res.fallback_full_trials += sub.fallback_full_trials;
    res.blocked_explicit_full_trials += sub.blocked_explicit_full_trials;
    res.full_sync_updates += sub.full_sync_updates;
    res.begin_scope_syncs += sub.begin_scope_syncs;
    res.drv_full_rebuilds += sub.drv_full_rebuilds;
    res.dcalc_level_resizes += sub.dcalc_level_resizes;
    phase_commits += sub.upsized_cells + sub.endpoint_ff_swaps + sub.load_downsizes +
                     sub.restructures + sub.unbuffered_cells + sub.pin_swaps +
                     sub.cloned_cells + sub.moved_cells + sub.rebuffered_nets;
  };

  // Auto-activate coordinated sizing/cloning/chain-DP/pin-swap operators on whitespace-rich,
  // uncongested setup-violating dies AND area-neutral coordinated ops (PinSwap-vs-Upsize,
  // ChainResize DP, LoadDownsize, Bucket-0 FO>=3 Clone) on dense uncongested (90-96.5%) dies!
  const bool sparse_uncong_viol = !opts.dense_clone_bottlenecks_only && (init_util < 0.89) &&
                                  (init_live_ovf < 200.0) && (before.setup_wns < -40e-12f);
  const bool dense_uncong_viol = !sparse_uncong_viol && (init_util >= 0.89 && init_util < 0.965) &&
                                 (init_live_ovf < 50.0) && (before.setup_wns < -20e-12f);
  // Reserve dedicated physical utilization headroom for Phase 3 WnsFocus so
  // Pass-1 WideBand/TnsBand waves never starve the final critical paths on dense
  // (>=88%) designs (port of commit 658d6b6).
  const double pass1_max_util =
      (init_util >= 0.88) ? std::min(opts.max_utilization, 0.962) : opts.max_utilization;
  const double wns_max_util = std::max(opts.max_utilization, opts.wns_focus_max_utilization);

  // Live incremental GR refresh between ConeOpt phases when structural/displacing edits
  // accumulate, so Phase 2/2.5/3 never compound 2D-Steiner illusions or ignore climbing overflow.
  auto maybeRefreshGrMidCone = [&](uint32_t dirty_threshold) {
    if (!eval.routing().isAttached()) return;
    if (!opts.use_gr_routes && !eval.routing().isUsingExactEgr()) return;
    if (eval.routing().dirtyNetCount() < dirty_threshold) return;
    eval.routing().updateDirtyNets(6);
    eval.parasitics().setRoutingView(&eval.routing());
    eval.parasitics().estimateAllGlobalRouteRc();
    if (eval.timing().isPropagatedClock()) eval.timing().setPropagatedClock(true);
    eval.timing().updateIncremental();
  };
  auto configureBase = [&](RepairSetupOptions& r, bool allow_move_this_phase) {
    r.zero_displacement_only = false;
    r.allow_pin_swap = true;
    r.allow_clone = opts.allow_clone;
    r.allow_gate_move = allow_move_this_phase && opts.allow_gate_move;
    r.allow_vg_rebuffer = opts.allow_vg_rebuffer;
    r.allow_branch_split = opts.allow_branch_split;
    r.allow_logic_isolation = opts.allow_logic_isolation;
    r.max_phase_b_vg_probes = opts.max_phase_b_vg_probes;
    r.vg_policy = opts.vg_policy;
    r.allow_load_isolation = opts.allow_load_isolation;
    r.allow_inverter_pair = opts.allow_inverter_pair;
    r.allow_endpoint_ff = opts.allow_endpoint_ff;
    r.allow_load_downsize = opts.allow_load_downsize;
    r.allow_chain_resize = opts.allow_chain_resize;
    r.allow_logic_restructure = opts.allow_logic_restructure;
    r.allow_unbuffer = opts.allow_unbuffer;
    r.check_hold = opts.check_hold;
    r.enforce_local_hold_floor = opts.enforce_local_hold_floor;
    r.hold_margin_s = opts.hold_margin_s;
    r.dap_area_weight_ps_per_um2 = opts.dap_area_weight_ps_per_um2;
    r.use_gr_routes = opts.use_gr_routes;
    r.dense_clone_bottlenecks_only = opts.dense_clone_bottlenecks_only;
    r.max_utilization = pass1_max_util;
    r.enable_bonn_roi = opts.enable_bonn_roi;
    r.independent_topology_waves = opts.independent_topology_waves;
    r.per_group_band = opts.per_group_band;
    r.flow_ranking = opts.flow_ranking;
    r.field_port = opts.field_port;
    r.search = opts.search;
    if (sparse_uncong_viol) {
      r.search.ops = true;
      r.search.polish = true;
      r.unlock_aggressive_ops = true;
      r.max_trial_verify_per_wave = std::max(r.max_trial_verify_per_wave, 64u);
      r.max_phase_b_clone_probes = std::max(r.max_phase_b_clone_probes, 48u);
      r.max_phase_b_pair_probes = std::max(r.max_phase_b_pair_probes, 32u);
      r.max_phase_b_chain_probes = std::max(r.max_phase_b_chain_probes, 32u);
    } else if (dense_uncong_viol) {
      r.search.ops = true;
      r.search.polish = true;
      r.unlock_aggressive_ops = true;
      r.dense_clone_bottlenecks_only = true;
      r.max_trial_verify_per_wave = std::max(r.max_trial_verify_per_wave, 48u);
      r.max_phase_b_clone_probes = std::max(r.max_phase_b_clone_probes, 24u);
      r.max_phase_b_pair_probes = std::max(r.max_phase_b_pair_probes, 24u);
      r.max_phase_b_chain_probes = std::max(r.max_phase_b_chain_probes, 24u);
    }
  };

  auto setConeBudget = [&](RepairSetupOptions& r, float width, float loss) {
    if (!opts.use_slack_loss_cones) return;
    const float standard = std::max(scale.d_fo4, 5e-12f);
    r.cone_band_s = std::max(width, 0.05f * standard);
    r.cone_slack_loss_budget_s = std::max(loss, 0.05f * standard);
    std::clog << "[CONEOPT-CONE] band_ps=" << r.cone_band_s * 1e12f
              << " loss_ps=" << r.cone_slack_loss_budget_s * 1e12f << '\n';
  };

  // Phase 0: Whole-cone zero-displacement, zero-area Liberty-VT promotion FIRST (closes
  // chip-wide LVT starvation in O(1) STA waves at 0 um^2 area cost!), followed by
  // same-footprint VT/sizing + endpoint FF + pin-swap polish.
  if (opts.run_zero_disp_prepass) {
    if (eval.timing().globalMetrics().setup_wns < 0.0f) {
      const auto vtp = runWholeConeVtPromotion(
          eval, scale, candidates, opts.check_hold, opts.hold_margin_s, 0.0f);
      res.zero_disp_commits += vtp.promoted_insts;
      res.upsized_cells += vtp.promoted_insts;
    }
    // Whole-cone VT promotion already handled bulk O(1) VT swaps; bound the sequential
    // per-trial pin-swap / same-footprint polish so 20k-80k designs never stall for 20+ min.
    const uint32_t zp_cap = std::min<uint32_t>(opts.max_commits_per_phase, 192u);
    const auto zp = runZeroDispSameFootprintPolish(
        eval, candidates, opts.check_hold ? opts.hold_margin_s : -1.0f,
        zp_cap, over_target_s, /*vt_only_pin_identical=*/false,
        opts.enforce_local_hold_floor);
    res.zero_disp_commits += zp.swapped + zp.pin_swapped;
    res.upsized_cells += zp.swapped;
    res.pin_swaps += zp.pin_swapped;
  }

  // Phase 0.5: Convergence-Driven Global KKT Lagrangian-Relaxation Gate Sizer:
  //   Distinguish Pre-GR (S5B1, Legalize, Post-CTS — even when EarlyExactEgr is attached!)
  //   from Post-GR via `opts.use_gr_routes` (NEVER `eval.routing().isAttached()`!).
  //   Uses continuous physical-headroom barrier shadow pricing (no 88%/92% cliffs!) and
  //   culprit-pruned wave commits until natural KKT convergence.
  auto runLrStage = [&](bool is_post_struct_polish) {
    if (!opts.enable_lr_sizing) return;
    const auto live_det = eval.timing().globalMetricsDetailed();
    const float live_wns = live_det.metrics.setup_wns;
    const float live_raw_wns =
        std::isfinite(live_det.raw_setup_wns) ? live_det.raw_setup_wns : live_wns;
    const float wns_thresh = is_post_struct_polish ? -std::max(scale.d_fo4, 25e-12f)
                                                   : -std::max(scale.noiseFloor(), 10e-12f);
    // When `live_wns == 0` (clipped positive slack!), unlock unclipped
    // raw-slack `min T` LR whenever `live_raw_wns < over_target_s - margin` (official signoff
    // SDC untouched!) so timing-met designs keep pushing frequency beyond WNS==0!
    const bool raw_pos_lr =
        !is_post_struct_polish && (live_wns >= wns_thresh) && (over_target_s > 0.0f) &&
        (live_raw_wns < over_target_s - std::max(scale.noiseFloor(), 10e-12f));
    if (live_wns >= wns_thresh && !raw_pos_lr) return;
    const float lr_target_s = raw_pos_lr ? over_target_s : 0.0f;
    const double cur_u = (eval.abacus() && eval.abacus()->active())
                             ? eval.abacus()->averageSubrowUtilization()
                             : analysis::computePlaceableUtilization(eval.design());
    const double cur_ovf = eval.routing().isAttached() ? eval.routing().totalOverflow() : 0.0;
    const double ovf_allow =
        std::max(250.0, 0.020 * static_cast<double>(eval.design().aliveNetCount()));
    const bool post_gr_frozen = opts.use_gr_routes;
    const bool raw_pos_hold_freeze = detail::rawPosLrMustBeZeroDisp(
        raw_pos_lr, live_wns, eval.timing().hasDualCorner(), opts.check_hold,
        live_det.metrics.hold_wns);
    const bool allow_width_lr =
        !raw_pos_hold_freeze &&
        (cur_u < pass1_max_util - 0.002) && (cur_ovf < ovf_allow) &&
        (!use_area_budget || remainingAreaBudgetUm2(is_post_struct_polish ? 0.90 : 0.65) > 1.0);
    bool ran_width_lr = false;
    uint32_t width_lr_commits = 0;
    if (allow_width_lr) {
      ran_width_lr = true;
      LagrangianSizingOptions lr_opts;
      lr_opts.zero_displacement_only = false;
      lr_opts.check_hold = opts.check_hold;
      lr_opts.hold_margin_s = opts.hold_margin_s;
      lr_opts.target_slack_s = lr_target_s;
      lr_opts.max_utilization = is_post_struct_polish ? wns_max_util : pass1_max_util;
      lr_opts.use_area_budget = use_area_budget;
      lr_opts.max_area_growth_um2 =
          use_area_budget ? remainingAreaBudgetUm2(is_post_struct_polish ? 0.90 : 0.65) : 0.0;
      lr_opts.max_outer_rounds = raw_pos_lr ? 2u : (is_post_struct_polish ? 2u : (post_gr_frozen ? 4u : 8u));
      lr_opts.max_commits_per_round =
          raw_pos_lr ? 256u : (is_post_struct_polish ? 384u : (post_gr_frozen ? 512u : 1024u));
      lr_opts.max_commits = raw_pos_lr ? 512u : natural_commit_cap;
      lr_opts.use_gr_routes = opts.use_gr_routes;
      lr_opts.field_port = opts.field_port;
      const auto lr = runLagrangianGateSizing(eval, scale, candidates, lr_opts);
      width_lr_commits = lr.committed_swaps;
      res.lr_sized_cells += lr.committed_swaps;
      res.upsized_cells += lr.committed_swaps;
      res.wide_band_commits += lr.committed_swaps;
      if (lr.committed_swaps > 0) {
        maybeRefreshGrMidCone(32);
      }
    }
    // Always fall back to zero-displacement LR whenever width-LR did not run or committed 0
    // (covers both Post-GR AND Post-CTS EarlyExactEgr on dense 90%+ dies!).
    const auto post_det = eval.timing().globalMetricsDetailed();
    const float post_wns = post_det.metrics.setup_wns;
    const float post_raw =
        std::isfinite(post_det.raw_setup_wns) ? post_det.raw_setup_wns : post_wns;
    const bool need_zlr =
        raw_pos_lr ? (post_raw < over_target_s - std::max(scale.noiseFloor(), 10e-12f))
                   : (post_wns < wns_thresh);
    if ((!ran_width_lr || width_lr_commits == 0) && need_zlr) {
      LagrangianSizingOptions z_opts;
      z_opts.zero_displacement_only = true;
      z_opts.check_hold = opts.check_hold || raw_pos_hold_freeze;
      z_opts.hold_margin_s =
          raw_pos_hold_freeze ? std::max(opts.hold_margin_s, 0.0f) : opts.hold_margin_s;
      z_opts.target_slack_s = lr_target_s;
      z_opts.max_utilization = 0.995;
      z_opts.use_area_budget = false;
      z_opts.max_outer_rounds = raw_pos_lr ? 2u : 3u;
      z_opts.max_commits_per_round = raw_pos_lr ? 256u : 512u;
      z_opts.max_commits = raw_pos_lr ? 512u : 1536u;
      z_opts.use_gr_routes = opts.use_gr_routes;
      z_opts.field_port = opts.field_port;
      const auto zlr = runLagrangianGateSizing(eval, scale, candidates, z_opts);
      res.lr_sized_cells += zlr.committed_swaps;
      res.upsized_cells += zlr.committed_swaps;
      res.wide_band_commits += zlr.committed_swaps;
    }
  };
  runLrStage(/*is_post_struct_polish=*/false);

  // Phase 1: Wide-band multi-operator pass (strong DAP area discipline, all critical cones;
  // gate moves are restricted to Phase 3 WNS-focus to prevent wide-band routing churn).
  if (opts.run_wide_band && !wallBudgetExceeded() &&
      eval.timing().globalMetrics().setup_wns < 0.0f) {
    RepairSetupOptions r;
    configureBase(r, /*allow_move_this_phase=*/false);
    r.max_wall_s = remainingWallS();
    r.dap_area_weight_ps_per_um2 = opts.dap_area_weight_ps_per_um2 * 1.15;
    r.side_slack_floor_s = std::max(0.0f, 0.5f * over_target_s);
    r.wns_weight = 1.0;
    r.tns_weight = 1.0;
    r.roi_start_mult = 0.55;
    r.roi_eps_cost = 0.25;
    r.max_passes = 12;
    r.max_paths_per_pass = 128;
    const float wide = std::max(2.5f * scale.d_fo4, std::abs(eval.timing().globalMetrics().setup_wns));
    setConeBudget(r, wide, std::min(0.85f * scale.d_fo4, 0.35f * wide));
    if (use_area_budget) {
      r.use_area_budget = true;
      r.max_area_growth_um2 = remainingAreaBudgetUm2(0.65);
      r.phase_a_area_share = 0.65;
      r.max_commits = natural_commit_cap;
    } else {
      r.max_commits = natural_commit_cap;
    }
    accumulate(runRepairSetup(eval, scale, candidates, dap_table, r), res.wide_band_commits);
    maybeRefreshGrMidCone(64);
  }

  // Phase 2: TNS-band pass targeting remaining negative-slack endpoints.
  if (opts.run_tns_band && !wallBudgetExceeded() &&
      eval.timing().globalMetrics().setup_tns < 0.0f) {
    RepairSetupOptions r;
    configureBase(r, /*allow_move_this_phase=*/false);
    r.max_wall_s = remainingWallS();
    r.side_slack_floor_s = std::max(0.0f, 0.5f * over_target_s);
    r.wns_weight = 0.8;
    r.tns_weight = 1.2;
    r.roi_start_mult = 0.25;
    r.roi_eps_cost = 0.25;
    r.max_passes = 8;
    r.max_paths_per_pass = 128;
    if (opts.tns_topology_polish && opts.use_gr_routes && eval.routing().isAttached()) {
      // The worst path may already have moved to another cone. Include
      // every remaining negative endpoint when scoring shared drivers.
      r.allow_vg_rebuffer = true;
      r.independent_topology_waves = true;
      r.tns_weight = 1.4;
      r.max_phase_b_iso_probes *= 4;
      r.max_phase_b_inv2_probes *= 4;
      const float width = std::max(2.5f * scale.d_fo4, -eval.timing().globalMetrics().setup_wns);
      setConeBudget(r, width, std::min(0.85f * scale.d_fo4, 0.35f * width));
    } else {
      setConeBudget(r, 1.8f * scale.d_fo4, 0.65f * scale.d_fo4);
    }
    if (use_area_budget) {
      r.use_area_budget = true;
      r.max_area_growth_um2 = remainingAreaBudgetUm2(0.85);
      r.phase_a_area_share = 0.60;
      r.max_commits = natural_commit_cap;
    } else {
      r.max_commits = natural_commit_cap;
    }
    accumulate(runRepairSetup(eval, scale, candidates, dap_table, r), res.tns_band_commits);
    maybeRefreshGrMidCone(48);
  }

  // Phase 2.5: Embedded in-ConeOpt RepeaterTreeOpt (matches PR #600 interleaved unbuf/treerebuf
  // inside ConeOpt right before WNS Focus so rebuilt trees get immediately co-sized in Phase 3!).
  // Decoupled from `allow_vg_rebuffer`: even when VG expansion is disabled on dense/congested
  // Post-GR dies, area-neutral dissolve + INV2 rebuilds stay active before Phase 3 co-sizing!
  if (opts.allow_tree_rebuffer && !wallBudgetExceeded() &&
      eval.timing().globalMetrics().setup_wns < 0.0f) {
    RepeaterTreeOptOptions rto_opts;
    rto_opts.check_hold = opts.check_hold;
    rto_opts.max_utilization = pass1_max_util;
    rto_opts.max_local_utilization =
        std::min(0.955f, static_cast<float>(pass1_max_util) - 0.005f);
    if (use_area_budget) rto_opts.max_area_growth_um2 = remainingAreaBudgetUm2(0.75);
    rto_opts.hold_margin_s = opts.hold_margin_s;
    rto_opts.use_gr_routes = opts.use_gr_routes;
    rto_opts.max_trees = std::clamp<uint32_t>(eval.design().aliveNetCount() / 150u, 64u, 128u);
    rto_opts.max_commits = std::clamp<uint32_t>(eval.design().aliveNetCount() / 300u, 24u, 48u);
    rto_opts.field_port = opts.field_port;
    if (!opts.allow_vg_rebuffer) {
      rto_opts.enable_dissolve = true;
      rto_opts.only_area_neutral_rebuilds = true;
      rto_opts.enable_in_place_polarity_swap = true;
      rto_opts.enable_parallel_single = false;
      rto_opts.enable_balanced_inv_tree = true;
      rto_opts.enable_balanced_buf_tree = false;
      rto_opts.enable_super_sink_dp = false;
      rto_opts.enable_compact_hfn_tree = false;
      rto_opts.enable_dual_polarity_vg = false;
      rto_opts.include_unbuffered_hfn = false;
    } else {
      rto_opts.enable_in_place_polarity_swap = true;
      rto_opts.enable_vg_on_existing_trees = true;
      rto_opts.enable_post_rebuild_polish = true;
    }
    RepeaterTreeOptResult rto;
    auto run_tree = [&] { rto = runRepeaterTreeOpt(eval, scale, candidates, rto_opts); };
    if (!opts.guard_tree_pass) run_tree();
    else if (!opts.guard_tree_pass(run_tree)) rto = {};
    res.tree_rebuf_commits += rto.trees_committed;
    res.unbuffered_cells += rto.removed_repeaters;
    res.inserted_buffers += rto.inserted_repeaters;
    res.tns_band_commits += rto.trees_committed;
    if (rto.trees_committed > 0) {
      maybeRefreshGrMidCone(1);
    }
  }

  // Phase 2.75: Module A Post-Placement Surgical Physical Restructuring
  // (Engine A1 BonnLogic AND-OR tree restructuring -> Engine A2 TRETS compact reconvergent
  // convex window resyn), inserted right before Phase 3 WNS Focus so newly restructured gates
  // are immediately co-sized in Phase 3! Runs ONLY pre-GR when explicitly enabled via CLI.
  if ((opts.enable_post_place_resyn_a1 || opts.enable_post_place_resyn_a2) && !opts.use_gr_routes &&
      !wallBudgetExceeded() && eval.abacus() && eval.abacus()->active() &&
      eval.timing().globalMetrics().setup_wns < 0.0f) {
    const double mod_a_area_budget_um2 =
        use_area_budget ? remainingAreaBudgetUm2(0.85) : (0.015 * res.area_before_um2);
    double mod_a_used_um2 = 0.0;
    const bool mod_a_hold =
        (opts.check_hold || opts.post_place_resyn_check_hold) && eval.timing().hasDualCorner();
    const float mod_a_hold_margin =
        opts.check_hold ? opts.hold_margin_s : opts.post_place_resyn_hold_margin_s;
    if (opts.enable_post_place_resyn_a1) {
      AndOrRestructureOptions a1_opts;
      a1_opts.check_hold = mod_a_hold;
      a1_opts.hold_margin_s = mod_a_hold_margin;
      a1_opts.use_area_budget = use_area_budget;
      a1_opts.max_area_growth_um2 = std::max(0.0, mod_a_area_budget_um2 * 0.6);
      a1_opts.field_port = opts.field_port;
      const auto a1 = runAndOrPathRestructurer(eval, scale, candidates, a1_opts);
      mod_a_used_um2 = a1.net_area_delta_um2;
      res.resyn_a1_commits += a1.commits;
      res.restructures += a1.commits;
      res.tns_band_commits += a1.commits;
      std::clog << "[iECO-MODA-A1] paths=" << a1.paths_scanned << " chains=" << a1.chains_extracted
                << " mapped=" << a1.candidates_mapped << " pdrop=" << a1.rejected_plan_drop
                << " trials=" << a1.trials_evaluated << " commits=" << a1.commits
                << " rej(eq/leg/drv/tim)=" << a1.rejected_equiv << "/" << a1.rejected_legal << "/"
                << a1.rejected_drv_hold << "/" << a1.rejected_timing
                << " leg(ab/dp/mv/dn)=" << a1.rejected_leg_abacus << "/" << a1.rejected_leg_disp
                << "/" << a1.rejected_leg_moved << "/" << a1.rejected_leg_dens
                << " short=" << a1.short_commits << "/" << a1.short_trials
                << " electrical(trim/buf/trials)=" << a1.receiver_trims << "/" << a1.output_buffers
                << "/" << a1.electrical_trials
                << " dgates=" << a1.net_gate_delta << " wns=" << (a1.wns_before_s * 1e12f) << "->"
                << (a1.wns_after_s * 1e12f) << "ps tns=" << (a1.tns_before_s * 1e12f) << "->"
                << (a1.tns_after_s * 1e12f) << "ps (" << a1.elapsed_ms << "ms)" << std::endl;
    }
    if (opts.enable_post_place_resyn_a2 && eval.timing().globalMetrics().setup_wns < 0.0f) {
      LocalWindowResynOptions a2_opts;
      a2_opts.check_hold = mod_a_hold;
      a2_opts.hold_margin_s = mod_a_hold_margin;
      const double rem_a2 =
          use_area_budget ? remainingAreaBudgetUm2(0.90)
                          : std::max(0.0, mod_a_area_budget_um2 - mod_a_used_um2);
      // Even a fully exhausted budget must enforce a zero-growth limit.
      a2_opts.use_area_budget = true;
      a2_opts.max_area_growth_um2 = rem_a2;
      a2_opts.field_port = opts.field_port;
      const auto a2 = runLocalWindowResyn(eval, scale, candidates, a2_opts);
      res.resyn_a2_commits += a2.commits;
      res.restructures += a2.commits;
      res.tns_band_commits += a2.commits;
      std::clog << "[iECO-MODA-A2] paths=" << a2.paths_scanned << " pivots=" << a2.pivots_tried
                << " wins=" << a2.windows_extracted
                << " wrej(nc/sm/po/pi/gm)=" << a2.rejected_non_convex << "/" << a2.rejected_win_small
                << "/" << a2.rejected_win_po << "/" << a2.rejected_win_pi << "/"
                << a2.rejected_win_gamma << " mapped=" << a2.candidates_mapped
                << " trials=" << a2.trials_evaluated << " commits=" << a2.commits
                << " rej(eq/leg/drv/tim)=" << a2.rejected_equiv << "/" << a2.rejected_legal << "/"
                << a2.rejected_drv_hold << "/" << a2.rejected_timing
                << " leg(ab/dp/mv/dn)=" << a2.rejected_leg_abacus << "/" << a2.rejected_leg_disp
                << "/" << a2.rejected_leg_moved << "/" << a2.rejected_leg_dens
                << " dgates=" << a2.net_gate_delta << " wns=" << (a2.wns_before_s * 1e12f) << "->"
                << (a2.wns_after_s * 1e12f) << "ps tns=" << (a2.tns_before_s * 1e12f) << "->"
                << (a2.tns_after_s * 1e12f) << "ps (" << a2.elapsed_ms << "ms)" << std::endl;
    }
  }

  // Phase 2.8: Interleaved Post-Structural LR Co-Sizing!
  // Newly cloned, load-isolated, VG-buffered, or tree-rebuilt cones from Phases 1-2.75
  // immediately get coupled multi-stage KKT co-sizing across the full Liberty ladder!
  if (!wallBudgetExceeded() &&
      (res.cloned_cells + res.rebuffered_nets + res.tree_rebuf_commits + res.restructures) > 0u) {
    runLrStage(/*is_post_struct_polish=*/true);
  }

  // Phase 3: WNS-focus (convergence-driven while WNS < 0; when WNS >= 0, NEVER spin
  // area-expanding search passes — limit over-target push strictly to zero-area VT/PinSwap
  // in Phase 4 so closed designs never waste 300s or bloat density/overflow!).
  bool ran_raw_positive_polish = false;
  if (opts.run_wns_focus && !wallBudgetExceeded()) {
    const auto worst_end = eval.timing().findPathEnds(ieco::CornerMode::kLate, 1);
    const float worst_slk =
        (!worst_end.empty() && std::isfinite(worst_end.front().slack_s))
            ? worst_end.front().slack_s
            : eval.timing().globalMetrics().setup_wns;
    if (worst_slk < 0.0f) {
      RepairSetupOptions r;
      configureBase(r, /*allow_move_this_phase=*/true);
      r.max_wall_s = remainingWallS();
      r.max_utilization = wns_max_util;
      r.dap_area_weight_ps_per_um2 = opts.dap_area_weight_ps_per_um2 * 0.65;
      r.slack_margin_s = over_target_s;
      r.side_slack_floor_s = over_target_s;
      r.wns_weight = 1.0;
      r.tns_weight = 0.15;
      r.roi_start_mult = 0.0;
      r.roi_eps_cost = 0.80;
      r.max_passes = 10;
      r.max_paths_per_pass = 64;
      setConeBudget(r, 0.85f * scale.d_fo4, 0.55f * scale.d_fo4);
      if (use_area_budget) {
        r.use_area_budget = true;
        r.max_area_growth_um2 = remainingAreaBudgetUm2(1.0);
        r.phase_a_area_share = 0.55;
        r.max_commits = natural_commit_cap;
      } else {
        r.max_commits = natural_commit_cap;
      }
      accumulate(runRepairSetup(eval, scale, candidates, dap_table, r), res.wns_focus_commits);
    } else if (over_target_s > 0.0f) {
      // Closed-in-GR design (WNS >= 0): NEVER spin multi-pass area-expanding search,
      // but run 1 bounded hold-safe raw-slack reg2reg/reg2icg VT + weak-driver polish
      // so near-winners shed slow X0P5/X1/HVT gates cleanly. Under feasibility-first KKT
      // priority, keep area growth frozen while active negative Hold remains open!
      const auto rp_m = eval.timing().globalMetrics();
      const bool rp_hold_freeze = detail::rawPosLrMustBeZeroDisp(
          /*raw_pos_lr=*/true, rp_m.setup_wns, eval.timing().hasDualCorner(), opts.check_hold,
          rp_m.hold_wns);
      const bool rp_allow_area =
          !rp_hold_freeze && (!use_area_budget || remainingAreaBudgetUm2(1.0) > 1.0);
      const auto rp = runRawSlackPositivePolish(
          eval, scale, candidates, opts.check_hold || rp_hold_freeze,
          rp_hold_freeze ? std::max(opts.hold_margin_s, 0.0f) : opts.hold_margin_s,
          over_target_s, wns_max_util, opts.use_gr_routes, opts.field_port, rp_allow_area);
      ran_raw_positive_polish = true;
      res.zero_disp_commits += rp.vt_promoted;
      res.upsized_cells += rp.vt_promoted + rp.weak_upsized;
      res.wns_focus_commits += rp.vt_promoted + rp.weak_upsized;
    }
  }

  // Phase 4: Post-legalize zero-displacement cushion polish (skip redundant sequential sweep
  // if RawSlackPositivePolish already promoted the positive-slack raw cones in O(1) wave!).
  if (opts.run_post_legalize_polish && !ran_raw_positive_polish && !wallBudgetExceeded()) {
    const auto worst_end = eval.timing().findPathEnds(ieco::CornerMode::kLate, 1);
    const float worst_slk =
        (!worst_end.empty() && std::isfinite(worst_end.front().slack_s))
            ? worst_end.front().slack_s
            : eval.timing().globalMetrics().setup_wns;
    if (worst_slk < over_target_s) {
      const uint32_t p4_cap = std::min<uint32_t>(opts.max_commits_per_phase / 2u, 128u);
      const auto zp = runZeroDispSameFootprintPolish(
          eval, candidates, opts.check_hold ? opts.hold_margin_s : -1.0f,
          p4_cap, over_target_s, /*vt_only_pin_identical=*/false,
          opts.enforce_local_hold_floor);
      res.polish_commits = zp.swapped + zp.pin_swapped;
      res.upsized_cells += zp.swapped;
      res.pin_swaps += zp.pin_swapped;
    }
  }

  const auto after = eval.timing().globalMetrics();
  res.wns_after_s = after.setup_wns;
  res.tns_after_s = after.setup_tns;
  res.area_after_um2 = computeCoreCellAreaUm2();
  res.elapsed_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                       .count();
  return res;
}

}  // namespace ecc_placeopt::opt
