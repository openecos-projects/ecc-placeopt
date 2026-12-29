// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/resyn/abc_resyn.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <unordered_set>

#include "ecc_placeopt/db/abc_bridge/abc_liberty_builder.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_extractor.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_splicer.hpp"
#include "ecc_placeopt/opt/buffering/spatial_hfn.hpp"
#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/candidates/vt_groups.hpp"
#include "ecc_placeopt/opt/repair/repair_design.hpp"
#include "ecc_placeopt/opt/repair/repair_setup.hpp"
#include "ecc_placeopt/opt/repair/repeater_tree_opt.hpp"

namespace ecc_placeopt::opt {
namespace {

double computeDesignUtilization(const ieco::DesignView& design) {
  return analysis::computePlaceableUtilization(design);
}

bool isDiagnosticComplexMaster(const ieco::DesignView& design,
                               const ieco::TimingView& timing,
                               ieco::MasterId mid) {
  if (!design.isMasterCore(mid) || timing.isMasterSequential(mid) ||
      timing.isMasterClockGating(mid)) {
    return false;
  }
  const auto terms = design.masterTermNames(mid);
  int sig_in = 0;
  int out_cnt = 0;
  std::vector<ieco::LogicTermToken> rpn;
  for (const auto& t : terms) {
    if (t == "VDD" || t == "VSS" || t == "VPWR" || t == "VGND" || t == "VNB" || t == "VPB") {
      continue;
    }
    auto fn = timing.masterOutputFunction(mid, t);
    if (!fn.empty()) {
      ++out_cnt;
      rpn = std::move(fn);
    } else {
      ++sig_in;
    }
  }
  if (out_cnt != 1 || rpn.empty()) return false;
  if (sig_in >= 5) return true;
  auto isPosUnate = [&]() {
    bool has_port = false;
    for (const auto& tok : rpn) {
      if (tok.op == ieco::LogicTermToken::Op::kNot || tok.op == ieco::LogicTermToken::Op::kXor) {
        return false;
      }
      if (tok.op == ieco::LogicTermToken::Op::kPort) has_port = true;
    }
    return has_port;
  };
  // Exact PR #600 isHighStackComplexCell + isDiagnosticComplexCell rule:
  //   - >=5 inputs: always complex
  //   - 4 inputs: complex if CMOS series stack >= 3 (NAND4/NOR4/AOI211/OAI211/AOI31/OAI31)
  //               or non-inverting 2-stage (AND4/OR4/AO22/OA22); keeps fast 2-stack AOI22/OAI22
  //   - 3 inputs: complex ONLY if non-inverting 2-stage (AND3/OR3/AO21/OA21);
  //               keeps fast 1-stage inverting NAND3/NOR3/AOI21/OAI21 non-complex!
  //   - <=2 inputs: never complex.
  if (sig_in == 4) {
    return timing.cmosSeriesStackDepth(mid) >= 3 || isPosUnate();
  }
  if (sig_in == 3) {
    return isPosUnate();
  }
  return false;
}

/// Fast spatial HFN buffering + bounded RepairDesign + zero-disp VT sweep used inside
/// a fallback EcoTransaction only when runWholeConeParetoResyn is called standalone on
/// an unbuffered pre-HFN netlist.
void runMidplaceDiagnosticHfnCleanup(ieco::EcoSession& session,
                                     analysis::ParasiticEstimator& parasitics,
                                     const analysis::TechDesignScale& scale,
                                     double util_cap) {
  auto& design = session.design();
  auto& timing = session.timing();

  SpatialHfnOptions hfn_opts;
  hfn_opts.max_utilization = util_cap;
  hfn_opts.respect_dont_use = true;
  hfn_opts.respect_dont_touch = true;
  (void)runSpatialHfnSynthesis(session, parasitics, hfn_opts);

  const auto gm = timing.globalMetrics();
  if (gm.slew_violations > 0 || gm.cap_violations > 0 || gm.fanout_violations > 0) {
    RepairDesignOptions rd_opts;
    rd_opts.pre_placement = true;
    rd_opts.slew_margin = 0.0f;
    rd_opts.cap_margin = 0.0f;
    rd_opts.max_fanout_override = 32.0f;
    rd_opts.max_passes = 2;
    rd_opts.max_buffers = std::max<uint32_t>(256u, design.aliveInstCount() / 8u);
    rd_opts.max_utilization = util_cap;
    rd_opts.respect_dont_use = true;
    rd_opts.respect_dont_touch = true;
    rd_opts.use_gr_routes = false;
    (void)runRepairDesign(session, parasitics, scale, nullptr, rd_opts);
    design.reconnectSupplies();
    parasitics.estimateAllPlacementRc();
    timing.updateIncremental();
  }
}

}  // namespace

ResynDiagnostics diagnoseAbcResyn(const ieco::DesignView& design,
                                  const ieco::TimingView& timing,
                                  const AbcResynOptions& opts) {
  ResynDiagnostics diag;
  const auto gm = timing.globalMetrics();
  diag.wns_s = gm.setup_wns;
  diag.tns_s = gm.setup_tns;
  diag.util = computeDesignUtilization(design);

  // Derive VT groups from Liberty leakage so we can measure exact LVT saturation (PR #600 parity).
  std::vector<std::pair<std::string, double>> vt_obs;
  const uint32_t nm = design.numMasters();
  for (ieco::MasterId mid = 0; mid < nm; ++mid) {
    if (!design.isMasterCore(mid) || design.isDontUseMaster(mid)) continue;
    const std::string libname = timing.masterLibraryName(mid);
    const double leak = timing.cellLeakagePowerW(mid);
    if (!libname.empty() && std::isfinite(leak) && leak > 0.0) {
      vt_obs.emplace_back(libname, leak);
    }
  }
  const VtGroups vt_groups = deriveVtGroups(vt_obs, 4);
  const int fastest_vt = std::max(0, vt_groups.count - 1);

  const auto ends = timing.findPathEnds(ieco::CornerMode::kLate, opts.max_paths);
  diag.analyzed_paths = static_cast<uint32_t>(ends.size());

  uint64_t total_stages = 0;
  uint64_t total_gates = 0;
  uint64_t complex_gates = 0;
  uint64_t lvt_gates = 0;
  double total_cell_delay = 0.0;
  double complex_cell_delay = 0.0;
  double total_wire_delay = 0.0;
  uint32_t viol_paths = 0;

  auto pinArr = [&](ieco::PinId p) -> double {
    const float ar = timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const float af = timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    double v = -1e30;
    if (std::isfinite(ar)) v = std::max(v, static_cast<double>(ar));
    if (std::isfinite(af)) v = std::max(v, static_cast<double>(af));
    return v;
  };

  for (const auto& pe : ends) {
    if (pe.slack_s < 0.0f) ++diag.violating_endpoints;
    // Measure stage/delay metrics on violating paths when violations exist (PR #600 parity).
    if (gm.setup_wns < 0.0f && pe.slack_s >= 0.0f) continue;
    ++viol_paths;

    std::unordered_set<ieco::InstId> path_insts;
    ieco::PinId prev_p = ieco::kInvalidId;
    double prev_arr = -1e30;
    for (ieco::PinId p : pe.path_pins) {
      if (!design.isPinAlive(p)) continue;
      const double cur_arr = pinArr(p);
      const ieco::InstId inst = design.pinInst(p);

      if (prev_p != ieco::kInvalidId && cur_arr > -1e20 && prev_arr > -1e20) {
        const double incr = std::max(0.0, cur_arr - prev_arr);
        const ieco::InstId prev_inst = design.pinInst(prev_p);
        if (inst != ieco::kInvalidId && inst == prev_inst &&
            design.pinDir(p) == ieco::PinDir::kOutput && !design.isInstSequential(inst)) {
          total_cell_delay += incr;
          const ieco::MasterId mid = design.instMaster(inst);
          if (isDiagnosticComplexMaster(design, timing, mid)) {
            complex_cell_delay += incr;
          }
        } else if (design.pinNet(p) != ieco::kInvalidId &&
                   design.pinNet(p) == design.pinNet(prev_p)) {
          total_wire_delay += incr;
        }
      }

      if (inst != ieco::kInvalidId && design.isInstAlive(inst) && !design.isInstSequential(inst)) {
        const ieco::MasterId mid = design.instMaster(inst);
        const std::string_view iname = design.instName(inst);
        const bool is_hfn_or_drv_repeater =
            timing.isMasterBuffer(mid) ||
            (timing.isMasterInverter(mid) &&
             (iname.rfind("midhfn", 0) == 0 || iname.rfind("rd_buf", 0) == 0 ||
              iname.rfind("hfn_", 0) == 0));
        if (!is_hfn_or_drv_repeater && path_insts.insert(inst).second) {
          ++total_gates;
          if (isDiagnosticComplexMaster(design, timing, mid)) ++complex_gates;
          if (vt_groups.count <= 1 || vt_groups.vtOf(timing.masterLibraryName(mid)) == fastest_vt) {
            ++lvt_gates;
          }
        }
      }
      prev_p = p;
      prev_arr = cur_arr;
    }
    total_stages += path_insts.size();
  }
  if (viol_paths > 0) {
    diag.avg_stages = static_cast<double>(total_stages) / static_cast<double>(viol_paths);
  }
  if (total_gates > 0) {
    diag.complex_gate_ratio =
        static_cast<double>(complex_gates) / static_cast<double>(total_gates);
    diag.lvt_ratio = static_cast<double>(lvt_gates) / static_cast<double>(total_gates);
  }
  diag.complex_delay_ratio =
      (total_cell_delay > 0.0) ? (complex_cell_delay / total_cell_delay) : diag.complex_gate_ratio;
  const double tot_d = total_cell_delay + total_wire_delay;
  diag.wire_delay_ratio = (tot_d > 0.0) ? (total_wire_delay / tot_d) : 0.0;

  if (!opts.enabled) {
    diag.triggered = false;
    diag.reason = "disabled";
  } else if (diag.util > opts.max_utilization) {
    diag.triggered = false;
    diag.reason = "utilization_exceeds_ceiling";
  } else if (diag.violating_endpoints == 0 && diag.complex_gate_ratio < 0.15) {
    diag.triggered = false;
    diag.reason = "no_setup_violation_or_high_stack";
  } else {
    diag.triggered = true;
    diag.reason = "critical_logic_depth_or_high_stack";
  }
  return diag;
}

AbcResynResult runAbcResyn(analysis::LocalConeEvaluator& eval,
                           const analysis::TechDesignScale& scale,
                           const AbcResynOptions& opts) {
  const auto t0 = std::chrono::steady_clock::now();
  AbcResynResult res;
  auto& design = eval.design();
  auto& timing = eval.timing();
  (void)scale;

  res.diagnostics = diagnoseAbcResyn(design, timing, opts);
  const auto before_m = timing.globalMetrics();
  res.wns_before_s = before_m.setup_wns;
  if (!opts.enabled || !res.diagnostics.triggered) {
    res.wns_after_s = before_m.setup_wns;
    return res;
  }

  // Build in-memory ABC genlib using DesignView physical LEF area (PR #600 fix).
  abc_bridge::AbcLibraryOptions lib_opts;
  lib_opts.max_stack_depth = opts.max_stack_depth;
  lib_opts.exclude_delay_cells = true;
  lib_opts.respect_dont_use = true;
  const auto genlib = abc_bridge::buildGenlibFromIeco(design, timing, lib_opts);
  if (genlib.gate_count == 0) {
    res.wns_after_s = before_m.setup_wns;
    return res;
  }

  const auto ends = timing.findPathEnds(ieco::CornerMode::kLate, opts.max_paths);
  std::unordered_set<ieco::InstId> consumed_insts;

  for (const auto& pe : ends) {
    if (res.cones_attempted >= opts.max_cones) break;
    if (pe.slack_s >= 0.0f && res.diagnostics.violating_endpoints > 0) continue;

    // Pick the last combinational logic gate on the critical path as seed (skipping
    // HFN/DRV repeater buffers right at the FF D pin so cone extraction never stalls).
    ieco::InstId seed = ieco::kInvalidId;
    for (auto it = pe.path_pins.rbegin(); it != pe.path_pins.rend(); ++it) {
      if (!design.isPinAlive(*it)) continue;
      const ieco::InstId inst = design.pinInst(*it);
      if (inst == ieco::kInvalidId || !design.isInstAlive(inst) || design.isInstProtected(inst) ||
          design.isInstSequential(inst) || consumed_insts.count(inst) ||
          abc_bridge::isProtectedHfnRepeater(design, timing, inst)) {
        continue;
      }
      seed = inst;
      break;
    }
    if (seed == ieco::kInvalidId) continue;

    abc_bridge::ConeExtractOptions ext_opts;
    ext_opts.max_fanin_hops = opts.max_fanin_hops;
    ext_opts.max_cone_insts = opts.max_cone_insts;
    ext_opts.max_pi_count = opts.max_pi_count;
    ext_opts.require_convex_boundary = true;
    const auto cone = abc_bridge::collectCombinationalCone(design, timing, {&seed, 1}, ext_opts);
    if (!cone.valid() || cone.cone_insts.size() < 2) continue;

    // Check PhysicalFieldPort utilization at cone centroid before area growth.
    const float local_util =
        opts.field_port ? opts.field_port->utilizationAt(cone.centroid_dbu) : 0.0f;
    const double area_ratio_cap =
        (local_util > 0.85f) ? std::min(opts.max_area_ratio, 1.05) : opts.max_area_ratio;

    ++res.cones_attempted;
    abc_bridge::ConeResynOptions r_opts;
    r_opts.target_delay_ps = opts.target_delay_ps;
    r_opts.verify_cec = opts.verify_cec;
    r_opts.max_area_ratio = area_ratio_cap;
    r_opts.name_prefix = "abc_rsyn_" + std::to_string(res.cones_attempted);

    const auto r = abc_bridge::resynthesizeCone(design, timing, genlib, cone, r_opts);
    if (!r.success || (opts.verify_cec && !r.cec_passed)) continue;
    ++res.cec_passed;

    abc::Abc_Ntk_t* golden_aig = nullptr;
    struct GoldenGuard {
      abc::Abc_Ntk_t*& ntk;
      ~GoldenGuard() {
        if (ntk) {
          std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
          abc_bridge::deleteAbcNtkLocked(ntk);
          ntk = nullptr;
        }
      }
    } golden_guard{golden_aig};
    if (opts.verify_cec) {
      std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
      abc_bridge::ensureAbcStarted();
      golden_aig = abc_bridge::extractConeToAbcAigLocked(design, timing, cone);
      if (!golden_aig) continue;
    }

    // Collect watched pins & touched nets around the cone.
    std::vector<ieco::PinId> watched;
    std::vector<ieco::NetId> orig_nets;
    orig_nets.reserve(cone.pi_nets.size() + cone.po_nets.size() + cone.internal_nets.size());
    for (ieco::NetId n : cone.pi_nets) orig_nets.push_back(n);
    for (ieco::NetId n : cone.po_nets) {
      orig_nets.push_back(n);
      for (ieco::PinId p : design.netPins(n)) watched.push_back(p);
    }
    for (ieco::NetId n : cone.internal_nets) orig_nets.push_back(n);

    const auto base = eval.measureCone(watched, orig_nets);

    analysis::LocalConeEvaluator::TrialScope trial(eval, cone.cone_insts, orig_nets);
    const auto edit = abc_bridge::spliceConeIntoDesign(design, cone, r.mapped_cone);
    if (!edit.ok || edit.created_insts.empty()) continue;

    // Post-splice convexity + live formal CEC guard before accepting the trial.
    {
      std::vector<ieco::InstId> live_created;
      std::unordered_set<ieco::InstId> live_set;
      live_created.reserve(edit.created_insts.size());
      live_set.reserve(edit.created_insts.size() * 2 + 4);
      for (ieco::InstId ci : edit.created_insts) {
        if (design.isInstAlive(ci)) {
          live_created.push_back(ci);
          live_set.insert(ci);
        }
      }
      if (abc_bridge::hasExternalCombinationalReentry(design, timing, live_set, cone.pi_nets,
                                                      cone.po_nets)) {
        continue;
      }
      if (opts.verify_cec) {
        std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
        if (!abc_bridge::verifyLiveSubcircuitEquivalenceLocked(
                design, timing, cone.pi_nets, cone.po_nets, live_created, golden_aig, nullptr)) {
          continue;
        }
      }
    }

    std::vector<ieco::NetId> eval_nets = cone.pi_nets;
    for (ieco::NetId n : cone.po_nets) eval_nets.push_back(n);
    for (ieco::NetId cn : edit.created_nets) {
      trial.trackCreatedNet(cn);
      eval_nets.push_back(cn);
    }
    if (eval.abacus()) {
      for (ieco::InstId old_i : edit.removed_insts) eval.abacus()->removeCell(old_i);
      for (ieco::InstId new_i : edit.created_insts) {
        const auto loc = design.instLocation(new_i);
        eval.abacus()->insertCell(new_i, loc.x, loc.y);
      }
      if (!trial.flushAbacusMoves()) continue;
    }

    const auto after = trial.evaluateTrial(watched, eval_nets);
    const bool hold_ok =
        !opts.check_hold ||
        after.global_hold_wns >= std::min(base.global_hold_wns, opts.hold_margin_s) - 1e-12f;
    const bool timing_ok =
        (after.cone_worst_slack > base.cone_worst_slack + opts.min_gain_s) ||
        (after.global_wns > base.global_wns + opts.min_gain_s) ||
        (r.mapped_area_um2 < r.orig_area_um2 * 0.95 &&
         after.cone_worst_slack >= base.cone_worst_slack - 1e-12f);
    if (hold_ok && timing_ok && after.totalLocalDrv() <= base.totalLocalDrv() &&
        after.global_wns >= base.global_wns - 1e-12f) {
      trial.commit();
      ++res.cones_committed;
      res.gates_before += r.orig_gate_count;
      res.gates_after += r.mapped_gate_count;
      res.area_before_um2 += r.orig_area_um2;
      res.area_after_um2 += r.mapped_area_um2;
      for (ieco::InstId ci : cone.cone_insts) consumed_insts.insert(ci);
    }
  }

  if (res.cones_committed > 0) {
    timing.updateIncremental();
  }
  res.wns_after_s = timing.globalMetrics().setup_wns;
  res.elapsed_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                       .count();
  return res;
}

AbcResynResult runWholeConeParetoResyn(ieco::EcoSession& session,
                                       analysis::ParasiticEstimator& parasitics,
                                       const analysis::TechDesignScale& scale,
                                       const AbcResynOptions& opts) {
  const auto t0 = std::chrono::steady_clock::now();
  AbcResynResult res;
  auto& design = session.design();
  auto& timing = session.timing();

  const double raw_util_before = computeDesignUtilization(design);
  const auto raw_before_m = timing.globalMetrics();
  res.wns_before_s = raw_before_m.setup_wns;
  res.wns_after_s = raw_before_m.setup_wns;

  // Allow high-density chips (85%..99%) to enter resyn-diag & Pareto synthesis so
  // area-neutral / area-shrinking candidates (util_after <= util_before + 0.005)
  // can still be evaluated and committed under cone_splicer's post-map util guard.
  if (!opts.enabled || raw_util_before > 0.995) {
    res.diagnostics.util = raw_util_before;
    res.diagnostics.wns_s = raw_before_m.setup_wns;
    res.diagnostics.triggered = false;
    res.diagnostics.reason = !opts.enabled ? "disabled" : "utilization_exceeds_ceiling";
    std::clog << "[iECO-RESYN-DIAG] wns=" << (raw_before_m.setup_wns * 1e9)
              << "ns util=" << (raw_util_before * 100.0) << "% -> SKIP (" << res.diagnostics.reason
              << ")\n";
    res.elapsed_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    return res;
  }

  // Step 1: Diagnose on the post-HFN/DRV/LVT-clean netlist (PR #600 parity).
  // If called standalone on a dirty pre-HFN netlist (e.g. unit test), run a transactional
  // HFN/DRV cleanup first so unbuffered HFNs never mask the true logic cone.
  const uint32_t orig_inst_slots = design.numInstSlots();
  const uint32_t orig_net_slots = design.numNetSlots();
  const double diag_util_cap =
      std::min<double>(0.93, std::max(opts.max_utilization, raw_util_before + 0.08));
  float clean_wns_before = raw_before_m.setup_wns;
  std::vector<ieco::InstId> seeds;
  std::vector<ieco::InstId> critical_seeds;
  std::unordered_map<ieco::InstId, float> diag_inst_slack;
  std::unordered_map<ieco::NetId, std::pair<float, float>> diag_net_arrival;
  std::unordered_map<ieco::NetId, std::pair<float, float>> diag_net_req_slack;
  bool should_resyn = false;
  {
    ieco::EcoTransaction diag_tx(design);
    bool did_cleanup = false;
    const bool needs_fallback_cleanup =
        (raw_before_m.fanout_violations > 0) ||
        (raw_before_m.slew_violations > 64) ||
        (raw_before_m.cap_violations > 64);
    if (needs_fallback_cleanup) {
      runMidplaceDiagnosticHfnCleanup(session, parasitics, scale, diag_util_cap);
      did_cleanup = true;
    }

    const auto clean_m = timing.globalMetrics();
    clean_wns_before = clean_m.setup_wns;
    res.wns_before_s = clean_wns_before;

    AbcResynOptions diag_opts = opts;
    diag_opts.max_utilization = 1.0;  // check against raw_util_before below
    res.diagnostics = diagnoseAbcResyn(design, timing, diag_opts);
    res.diagnostics.util = raw_util_before;

    const double depth_clk_ratio =
        (scale.clk_period > 0.0f && scale.d_fo4 > 0.0f)
            ? (res.diagnostics.avg_stages * static_cast<double>(scale.d_fo4)) /
                  static_cast<double>(scale.clk_period)
            : 0.0;
    res.diagnostics.depth_clock_ratio = depth_clk_ratio;

    // Exact PR #600 resyn-diag trigger formula (prevents false-triggering on shallow
    // HFN/MUX4-dominated shallow designs while cleanly triggering on
    // deep/complex arithmetic and combinational cones!).
    const bool nontrivial_viol =
        (res.diagnostics.violating_endpoints > 0) &&
        ((scale.d_fo4 > 0.0f && -res.diagnostics.wns_s >= 2.5f * scale.d_fo4) ||
         (scale.clk_period > 0.0f && -res.diagnostics.wns_s >= 0.05f * scale.clk_period) ||
         (scale.d_fo4 <= 0.0f && scale.clk_period <= 0.0f && res.diagnostics.wns_s < -80e-12f));
    const bool sizing_saturated =
        nontrivial_viol &&
        res.diagnostics.lvt_ratio >= opts.diag_min_lvt_ratio &&
        res.diagnostics.wire_delay_ratio <= opts.diag_max_wire_ratio;
    const bool topology_bound =
        (res.diagnostics.complex_delay_ratio >= opts.diag_min_complex_delay_ratio) ||
        (depth_clk_ratio >= opts.diag_min_depth_clock_ratio);
    should_resyn = res.diagnostics.triggered && sizing_saturated && topology_bound;

    std::clog << "[iECO-RESYN-DIAG] wns=" << (res.diagnostics.wns_s * 1e9)
              << "ns viol_ep=" << res.diagnostics.violating_endpoints
              << " avg_stages=" << res.diagnostics.avg_stages
              << " LVT=" << (res.diagnostics.lvt_ratio * 100.0) << "%"
              << " wire=" << (res.diagnostics.wire_delay_ratio * 100.0) << "%"
              << " complex_delay=" << (res.diagnostics.complex_delay_ratio * 100.0) << "%"
              << " depth/clk=" << (depth_clk_ratio * 100.0) << "%"
              << " util=" << (raw_util_before * 100.0) << "% -> "
              << (should_resyn ? "TRIGGER" : "SKIP") << "\n";

    if (should_resyn) {
      // Collect all original combinational drivers feeding negative-slack endpoints, plus
      // a focused worst-slack seed subset & instance slack snapshot for localized critical
      // sub-cone extraction on dense/large blocks (e.g. cdbus 14k whole cone -> <=3k sub-cone!).
      const auto ends = timing.findPathEnds(ieco::CornerMode::kLate, 2048);
      const float crit_seed_cutoff_s = std::min(-20e-12f, 0.35f * clean_wns_before);
      std::unordered_set<ieco::InstId> seed_set;
      std::unordered_set<ieco::InstId> crit_seed_set;
      for (const auto& pe : ends) {
        if (pe.slack_s >= 0.0f) continue;
        for (auto it = pe.path_pins.rbegin(); it != pe.path_pins.rend(); ++it) {
          if (!design.isPinAlive(*it)) continue;
          const ieco::InstId inst = design.pinInst(*it);
          if (inst == ieco::kInvalidId || inst >= orig_inst_slots || !design.isInstAlive(inst) ||
              design.isInstProtected(inst) || design.isInstSequential(inst) ||
              abc_bridge::isProtectedHfnRepeater(design, timing, inst)) {
            continue;
          }
          // Also step past single-fanout endpoint DRV repeaters (`rd_buf*`/`vg_buf*`) so
          // the cone seed is always a real logic gate feeding the endpoint.
          const ieco::MasterId mid = design.instMaster(inst);
          const std::string_view iname = design.instName(inst);
          if ((timing.isMasterBuffer(mid) || timing.isMasterInverter(mid)) &&
              (iname.rfind("rd_buf", 0) == 0 || iname.rfind("vg_buf", 0) == 0)) {
            continue;
          }
          if (seed_set.insert(inst).second) seeds.push_back(inst);
          if (pe.slack_s <= crit_seed_cutoff_s && critical_seeds.size() < 128u &&
              crit_seed_set.insert(inst).second) {
            critical_seeds.push_back(inst);
          }
          break;
        }
      }
      if (critical_seeds.size() < 8u) {
        for (ieco::InstId sid : seeds) {
          if (critical_seeds.size() >= 32u) break;
          if (crit_seed_set.insert(sid).second) critical_seeds.push_back(sid);
        }
      }
      // Snapshot clean post-HFN/post-DRV combinational slacks & net arrival/required times
      // before diag_tx rolls back, so arrival-aware ABC sees clean physical boundary timing!
      diag_inst_slack.reserve(orig_inst_slots / 4u + 64u);
      for (uint32_t iid = 0; iid < orig_inst_slots; ++iid) {
        if (!design.isInstAlive(iid) || design.isInstSequential(iid)) continue;
        float best_sl = std::numeric_limits<float>::infinity();
        for (ieco::PinId p : design.instPins(iid)) {
          if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kOutput) {
            const float s = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
            if (std::isfinite(s) && s < best_sl) best_sl = s;
          }
        }
        if (std::isfinite(best_sl)) diag_inst_slack.emplace(iid, best_sl);
      }
      diag_net_arrival.reserve(orig_net_slots / 2u + 64u);
      diag_net_req_slack.reserve(orig_net_slots / 2u + 64u);
      auto isValidS = [](float v) { return std::isfinite(v) && std::abs(v) < 1e-3f; };
      for (uint32_t nid = 0; nid < orig_net_slots; ++nid) {
        if (!design.isNetAlive(nid) || design.isClockNet(nid)) continue;
        const ieco::PinId drv = design.netDriverPin(nid);
        if (drv == ieco::kInvalidId || !design.isPinAlive(drv)) continue;
        const float ar = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        const float af = timing.pinArrival(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
        const float rr = timing.pinRequired(drv, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        const float rf = timing.pinRequired(drv, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
        const float sl = timing.pinWorstSlack(drv, ieco::CornerMode::kLate);
        if (isValidS(ar) || isValidS(af)) {
          diag_net_arrival.emplace(nid, std::make_pair(isValidS(ar) ? ar : af,
                                                       isValidS(af) ? af : ar));
        }
        if (isValidS(sl) && (isValidS(rr) || isValidS(rf))) {
          const float req = (isValidS(rr) && isValidS(rf)) ? std::min(rr, rf)
                                                           : (isValidS(rr) ? rr : rf);
          diag_net_req_slack.emplace(nid, std::make_pair(req, sl));
        }
      }
    }

    diag_tx.rollback();
    if (did_cleanup) {
      design.reconnectSupplies();
      parasitics.estimateAllPlacementRc();
      timing.updateIncremental();
    }
  }

  if (!should_resyn || seeds.empty()) {
    res.wns_after_s = timing.globalMetrics().setup_wns;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    return res;
  }

  // Step 2: Build fast-VT, low-stack (PR #600 rule), LEF-physical-area genlib + native 2D NLDM
  // ABC SC_Lib pair (extract_scl across all VTs for baseline delay; map_scl for fast-VT mapping,
  // `buffer -c`, and `upsize`) & extract full critical cone.
  abc_bridge::AbcLibraryOptions lib_opts;
  lib_opts.max_stack_depth = opts.max_stack_depth;
  lib_opts.forbid_complex_gates = true;
  lib_opts.exclude_delay_cells = true;
  lib_opts.respect_dont_use = true;
  lib_opts.fastest_vt_only = opts.fastest_vt_only;
  const auto genlib = abc_bridge::buildGenlibFromIeco(design, timing, lib_opts);
  if (genlib.gate_count == 0) {
    res.elapsed_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    return res;
  }

  abc_bridge::AbcLibraryOptions extract_scl_opts;
  extract_scl_opts.max_stack_depth = 0;
  extract_scl_opts.forbid_complex_gates = false;
  extract_scl_opts.exclude_delay_cells = false;
  extract_scl_opts.respect_dont_use = false;
  extract_scl_opts.fastest_vt_only = false;
  const auto extract_scl = abc_bridge::buildSclLibFromIeco(design, timing, extract_scl_opts);
  const auto map_scl = abc_bridge::buildSclLibFromIeco(design, timing, lib_opts);

  const double core_area_um2 = analysis::computePlaceableAreaUm2(design);
  const double existing_area_um2 = analysis::computeMovableStdCellAreaUm2(design);
  const uint32_t alive_insts = design.aliveInstCount();

  // Three-tier cone extraction & Pareto synthesis:
  //   Tier 1 (Whole-Cone Unified): crosses mid-cone HFN INV/BUF trees for full FF-to-FF
  //     restructuring while enforcing BOTH area (with HFN rebuild reserve) AND whole-chip
  //     gate-growth caps so dense 7-track chips never explode GR overflow (e.g. arm9/ibex_top).
  //   Tier 2 (Whole-Cone INV-Protected): alternate whole-cone cut preserving existing HFN
  //     INV trees when Tier 1 fails or only achieves modest relaxed-target gain (e.g. aes_dec).
  //   Tier 3 (Slack-Filtered Localized Critical Sub-Cone): surgical critical-path resynthesis
  //     for dense (>=82%) chips or whenever whole-cone growth exceeds chip gate/area budgets.
  const float arr_spread_cap_ps =
      (scale.clk_period > 0.0f && std::isfinite(scale.clk_period))
          ? std::clamp(1.5f * scale.clk_period * 1e12f, 1500.0f, 8000.0f)
          : 2000.0f;

  auto extractWholeCone = [&](bool exclude_hfn_inv) -> abc_bridge::ExtractedCone {
    abc_bridge::ConeExtractOptions ext_opts;
    ext_opts.max_fanin_hops = 128;
    ext_opts.max_cone_insts = 48000;
    ext_opts.max_pi_count = 65536;
    ext_opts.allow_multi_output_cone = true;
    ext_opts.require_convex_boundary = true;
    ext_opts.exclude_hfn_inv_trees = exclude_hfn_inv;
    ext_opts.exclude_hfn_buf_trees = false;
    ext_opts.net_arrival_override = diag_net_arrival.empty() ? nullptr : &diag_net_arrival;
    ext_opts.net_req_slack_override = diag_net_req_slack.empty() ? nullptr : &diag_net_req_slack;
    ext_opts.max_arrival_spread_ps = arr_spread_cap_ps;
    return abc_bridge::collectCombinationalCone(design, timing, seeds, ext_opts);
  };

  auto extractLocalizedCone = [&]() -> abc_bridge::ExtractedCone {
    const auto& use_seeds = critical_seeds.empty() ? seeds : critical_seeds;
    const uint32_t cap_insts = std::clamp<uint32_t>(alive_insts / 8u, 1000u, 2500u);
    abc_bridge::ConeExtractOptions loc_opts;
    loc_opts.max_fanin_hops = 64;
    loc_opts.max_cone_insts = cap_insts;
    loc_opts.max_pi_count = 16384;
    loc_opts.allow_multi_output_cone = true;
    loc_opts.require_convex_boundary = true;
    // Allow localized critical extraction to walk across critical-path HFN repeaters
    // (only backward along negative-slack fanin, bounded by `cap_insts`) so mid-path
    // `midhfn_opt_*` INV pairs do not slice a critical path into short high-offset stubs.
    loc_opts.exclude_hfn_inv_trees = false;
    loc_opts.exclude_hfn_buf_trees = false;
    loc_opts.filter_fanin_by_slack = true;
    loc_opts.fanin_max_slack_s = std::min(-10e-12f, 0.25f * clean_wns_before);
    loc_opts.inst_slack_override = diag_inst_slack.empty() ? nullptr : &diag_inst_slack;
    loc_opts.net_arrival_override = diag_net_arrival.empty() ? nullptr : &diag_net_arrival;
    loc_opts.net_req_slack_override = diag_net_req_slack.empty() ? nullptr : &diag_net_req_slack;
    loc_opts.max_arrival_spread_ps = arr_spread_cap_ps;
    auto c = abc_bridge::collectCombinationalCone(design, timing, use_seeds, loc_opts);
    if (!c.valid() || c.cone_insts.size() < 32u) {
      loc_opts.fanin_max_slack_s = 0.0f;
      c = abc_bridge::collectCombinationalCone(design, timing, use_seeds, loc_opts);
    }
    return c;
  };

  auto computeSwallowedRepeaterAreaUm2 = [&](const abc_bridge::ExtractedCone& target_cone) -> double {
    const double dbu = static_cast<double>(std::max(1, design.dbuPerMicron()));
    const double inv_dbu2 = 1.0 / (dbu * dbu);
    double sum_um2 = 0.0;
    for (ieco::InstId iid : target_cone.cone_insts) {
      if (!design.isInstAlive(iid)) continue;
      const ieco::MasterId mid = design.instMaster(iid);
      const bool is_rep_master = timing.isMasterBuffer(mid) || timing.isMasterInverter(mid);
      if (!is_rep_master) continue;
      const std::string_view nm = design.instName(iid);
      const bool is_hfn_or_drv_rep =
          abc_bridge::isProtectedHfnRepeater(design, timing, iid) ||
          nm.rfind("midhfn", 0) == 0 || nm.rfind("hfn_", 0) == 0 ||
          nm.rfind("rd_buf", 0) == 0 || nm.rfind("vg_buf", 0) == 0 ||
          nm.rfind("inv2_buf", 0) == 0 || nm.rfind("iso_buf", 0) == 0;
      if (is_hfn_or_drv_rep) {
        sum_um2 += static_cast<double>(design.masterSize(mid).area()) * inv_dbu2;
      }
    }
    return sum_um2;
  };

  auto makeParetoOpts = [&](const abc_bridge::ExtractedCone& target_cone,
                            bool localized_mode) -> abc_bridge::ConeParetoOptions {
    abc_bridge::ConeParetoOptions p_opts;
    p_opts.verify_cec = opts.verify_cec;
    p_opts.area_delay_weight = opts.area_delay_weight;
    p_opts.min_delay_gain_pct = opts.min_delay_gain_pct;
    p_opts.existing_cell_area_um2 = existing_area_um2;
    p_opts.core_area_um2 = core_area_um2;
    p_opts.name_prefix = localized_mode ? "abc_crit" : "abc_pareto";
    p_opts.extract_scl = &extract_scl;
    p_opts.map_scl = &map_scl;
    p_opts.chip_alive_insts = alive_insts;
    // Reserve 85% of swallowed HFN/DRV repeater area for immediate post-resyn midplace
    // rebuild so splice-time Pareto utilization closely tracks true post-rebuild density.
    const double swallowed_rep_area_um2 = computeSwallowedRepeaterAreaUm2(target_cone);
    p_opts.rebuild_area_reserve_um2 = 0.85 * swallowed_rep_area_um2;
    if (localized_mode) {
      p_opts.max_utilization =
          std::max(opts.max_utilization, std::min<double>(0.915, raw_util_before + 0.015));
      p_opts.high_gain_util_ceiling = std::min<double>(0.915, raw_util_before + 0.020);
      p_opts.max_util_delta = std::min<double>(opts.max_util_delta, 0.035);
      p_opts.max_gate_expansion_ratio = 2.40;
      p_opts.max_chip_gate_growth_ratio = 0.12;
      p_opts.area_shrink_chip_gate_growth_ratio = 0.16;
    } else {
      p_opts.max_utilization = opts.max_utilization;
      p_opts.high_gain_util_ceiling = 0.88;
      p_opts.max_util_delta = std::min<double>(opts.max_util_delta, 0.06);
      // Dual whole-cone guard: cap cone expansion at 1.60x AND whole-chip net added gates
      // at +15% (+22% only when net physical utilization shrinks >= 1%, e.g. aes_dec).
      p_opts.max_gate_expansion_ratio = 1.60;
      p_opts.max_chip_gate_growth_ratio = 0.15;
      p_opts.area_shrink_chip_gate_growth_ratio = 0.22;
    }
    return p_opts;
  };

  auto runParetoOnCone = [&](const abc_bridge::ExtractedCone& target_cone, const char* mode_label,
                             bool localized_mode,
                             abc_bridge::ConeParetoOptions& out_opts) -> abc_bridge::ConeResynResult {
    out_opts = makeParetoOpts(target_cone, localized_mode);
    const double reserve_util_pct =
        (core_area_um2 > 0.0) ? (100.0 * out_opts.rebuild_area_reserve_um2 / core_area_um2) : 0.0;
    std::clog << "[iECO-RESYN] extracted " << mode_label
              << " cone seeds=" << (localized_mode ? critical_seeds.size() : seeds.size())
              << " insts=" << target_cone.cone_insts.size()
              << " PIs=" << target_cone.pi_nets.size() << " POs=" << target_cone.po_nets.size()
              << " hfn_rsv=" << reserve_util_pct << "%"
              << " genlib_gates=" << genlib.gate_count << " scl_extract=" << extract_scl.cell_count
              << " scl_map=" << map_scl.cell_count << "\n";
    ++res.cones_attempted;
    return abc_bridge::resynthesizeConePareto(design, timing, genlib, target_cone, out_opts);
  };

  abc_bridge::ExtractedCone whole_cone = extractWholeCone(/*exclude_hfn_inv=*/false);

  const bool prefer_localized = (raw_util_before >= 0.82);
  abc_bridge::ExtractedCone active_cone;
  abc_bridge::ConeResynResult r;
  abc_bridge::ConeParetoOptions active_pareto_opts;

  auto isCandidateAccepted = [&](const abc_bridge::ConeResynResult& cand) {
    return cand.success && (!opts.verify_cec || cand.cec_passed);
  };

  if (!prefer_localized && whole_cone.valid() && whole_cone.cone_insts.size() >= 4u) {
    abc_bridge::ConeParetoOptions p_uni;
    auto r_uni = runParetoOnCone(whole_cone, "whole-unified", /*localized_mode=*/false, p_uni);
    const bool uni_ok = isCandidateAccepted(r_uni);
    const bool try_inv_prot =
        !uni_ok ||
        (r_uni.effective_gain_pct < 12.0 && r_uni.pareto_pick != "min-delay" &&
         r_uni.pareto_pick != "bal-6%");

    active_cone = std::move(whole_cone);
    r = std::move(r_uni);
    active_pareto_opts = p_uni;

    if (try_inv_prot) {
      auto inv_prot_cone = extractWholeCone(/*exclude_hfn_inv=*/true);
      if (inv_prot_cone.valid() && inv_prot_cone.cone_insts.size() >= 4u &&
          inv_prot_cone.cone_insts.size() != active_cone.cone_insts.size()) {
        abc_bridge::ConeParetoOptions p_inv;
        auto r_inv =
            runParetoOnCone(inv_prot_cone, "whole-inv-protected", /*localized_mode=*/false, p_inv);
        if (isCandidateAccepted(r_inv) &&
            (!uni_ok || r_inv.pareto_score > r.pareto_score + 0.5)) {
          active_cone = std::move(inv_prot_cone);
          r = std::move(r_inv);
          active_pareto_opts = p_inv;
        }
      }
    }

    if (!isCandidateAccepted(r) && active_cone.cone_insts.size() > 1500u) {
      std::clog << "[iECO-RESYN] whole-cone rejected (" << r.message
                << "); falling back to slack-filtered localized critical cone\n";
      auto loc_cone = extractLocalizedCone();
      if (loc_cone.valid() && loc_cone.cone_insts.size() >= 4u &&
          loc_cone.cone_insts.size() < active_cone.cone_insts.size()) {
        abc_bridge::ConeParetoOptions p_loc;
        auto r_loc =
            runParetoOnCone(loc_cone, "localized-critical", /*localized_mode=*/true, p_loc);
        active_cone = std::move(loc_cone);
        r = std::move(r_loc);
        active_pareto_opts = p_loc;
      }
    }
  } else {
    auto loc_cone = extractLocalizedCone();
    if (loc_cone.valid() && loc_cone.cone_insts.size() >= 4u) {
      active_cone = std::move(loc_cone);
      r = runParetoOnCone(active_cone, "localized-critical", /*localized_mode=*/true,
                          active_pareto_opts);
    } else if (whole_cone.valid() && whole_cone.cone_insts.size() >= 4u) {
      active_cone = std::move(whole_cone);
      r = runParetoOnCone(active_cone, "whole-unified", /*localized_mode=*/false,
                          active_pareto_opts);
    } else {
      std::clog << "[iECO-RESYN] extracted cone too small (" << whole_cone.cone_insts.size()
                << " insts)\n";
      res.elapsed_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
      return res;
    }
  }

  if (!isCandidateAccepted(r)) {
    std::clog << "[iECO-RESYN] skipped: " << r.message << "\n";
    res.elapsed_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    return res;
  }
  if (r.cec_passed) ++res.cec_passed;

  // Step 3: Transactional splice (PR #600 parity).
  // Every Pareto winner has already passed: (a) SCL/Mio delay reduction >= min_delay_gain_pct on
  // the fastest-VT, low-stack LEF-physical-area library, (b) strict utilization, HFN-rebuild
  // reserve & whole-chip gate-growth caps, and (c) formal SAT-based CEC (Abc_NtkDarCec).
  {
    abc::Abc_Ntk_t* golden_aig = nullptr;
    struct GoldenGuard {
      abc::Abc_Ntk_t*& ntk;
      ~GoldenGuard() {
        if (ntk) {
          std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
          abc_bridge::deleteAbcNtkLocked(ntk);
          ntk = nullptr;
        }
      }
    } golden_guard{golden_aig};
    if (opts.verify_cec) {
      std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
      abc_bridge::ensureAbcStarted();
      golden_aig = abc_bridge::extractConeToAbcAigLocked(design, timing, active_cone);
      if (!golden_aig) {
        std::clog << "[iECO-RESYN] golden AIG extraction failed before splice; aborting\n";
        res.elapsed_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
        return res;
      }
    }

    ieco::EcoTransaction resyn_tx(design);
    const auto edit = abc_bridge::spliceConeIntoDesign(design, active_cone, r.mapped_cone);
    if (!edit.ok || edit.created_insts.empty()) {
      std::clog << "[iECO-RESYN] splice failed: " << edit.message << "\n";
      resyn_tx.rollback();
      res.elapsed_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
      return res;
    }

    // Safely strip ONLY purely internal low-fanout identity buffers inside `resyn_tx`:
    // NEVER touch boundary PI/PO nets, IO port nets, clock/dont_touch/inout nets, or
    // `buffer -c` fanout trees (out_sinks >= 4 or exceeding driver max_fanout/max_cap).
    const std::unordered_set<ieco::NetId> pi_net_set(active_cone.pi_nets.begin(),
                                                     active_cone.pi_nets.end());
    const std::unordered_set<ieco::NetId> po_net_set(active_cone.po_nets.begin(),
                                                     active_cone.po_nets.end());
    auto netHasIoPort = [&](ieco::NetId nid) {
      for (ieco::PinId np : design.netPins(nid)) {
        if (design.isPinAlive(np) && design.pinIsIoPort(np)) return true;
      }
      return false;
    };

    uint32_t bufs_attempted = 0;
    uint32_t bufs_removed = 0;
    uint32_t bufs_failed = 0;
    uint32_t po_bufs_retained = 0;
    for (ieco::InstId ci : edit.created_insts) {
      if (!design.isInstAlive(ci) || design.isInstFixed(ci) || design.isInstDontTouch(ci) ||
          design.isInstProtected(ci)) {
        continue;
      }
      if (!timing.isMasterBuffer(design.instMaster(ci))) continue;
      if (design.instName(ci).find("_po_buf") != std::string_view::npos) {
        ++po_bufs_retained;
        continue;
      }
      ieco::PinId in_pin = ieco::kInvalidId;
      ieco::PinId out_pin = ieco::kInvalidId;
      uint32_t in_cnt = 0u;
      uint32_t out_cnt = 0u;
      bool bad_pin = false;
      for (ieco::PinId p : design.instPins(ci)) {
        if (!design.isPinAlive(p)) continue;
        const auto dir = design.pinDir(p);
        if (dir == ieco::PinDir::kInput) {
          in_pin = p;
          ++in_cnt;
        } else if (dir == ieco::PinDir::kOutput) {
          out_pin = p;
          ++out_cnt;
        } else {
          bad_pin = true;
          break;
        }
      }
      if (bad_pin || in_cnt != 1u || out_cnt != 1u || in_pin == ieco::kInvalidId ||
          out_pin == ieco::kInvalidId) {
        continue;
      }
      const ieco::NetId in_net = design.pinNet(in_pin);
      const ieco::NetId out_net = design.pinNet(out_pin);
      if (in_net == ieco::kInvalidId || out_net == ieco::kInvalidId || in_net == out_net) {
        continue;
      }
      const bool is_iface_in = (pi_net_set.count(in_net) > 0u || po_net_set.count(in_net) > 0u);
      const bool is_iface_out = (po_net_set.count(out_net) > 0u || pi_net_set.count(out_net) > 0u);
      if (is_iface_in || is_iface_out) {
        ++po_bufs_retained;
        continue;
      }
      if (abc_bridge::isProtectedOrClockOrTristateNet(design, timing, in_net) ||
          abc_bridge::isProtectedOrClockOrTristateNet(design, timing, out_net) ||
          netHasIoPort(in_net) || netHasIoPort(out_net)) {
        ++po_bufs_retained;
        continue;
      }
      if (abc_bridge::countNetDrivers(design, in_net) != 1u ||
          abc_bridge::countNetDrivers(design, out_net) != 1u) {
        continue;
      }
      size_t out_sinks = 0u;
      for (ieco::PinId np : design.netPins(out_net)) {
        if (np != out_pin && design.isPinAlive(np)) ++out_sinks;
      }
      if (!abc_bridge::stripInternalBuffer(is_iface_in, is_iface_out, out_sinks)) {
        continue;
      }
      // Electrical fanout/cap guard on upstream driver before folding the buffer.
      const ieco::PinId in_drv = design.netDriverPin(in_net);
      if (in_drv != ieco::kInvalidId && design.isPinAlive(in_drv)) {
        size_t in_sinks = 0u;
        for (ieco::PinId np : design.netPins(in_net)) {
          if (np != in_drv && np != in_pin && design.isPinAlive(np)) ++in_sinks;
        }
        const float max_fo = timing.pinMaxFanoutLimit(in_drv);
        if (std::isfinite(max_fo) && max_fo > 0.0f &&
            static_cast<float>(in_sinks + out_sinks) > max_fo) {
          continue;
        }
        const float max_cap = timing.pinMaxCapLimit(in_drv);
        if (std::isfinite(max_cap) && max_cap > 0.0f) {
          const float c_in = timing.netTotalCap(in_net, ieco::CornerMode::kLate);
          const float c_out = timing.netTotalCap(out_net, ieco::CornerMode::kLate);
          if (std::isfinite(c_in) && std::isfinite(c_out) && (c_in + c_out) > max_cap) {
            continue;
          }
        }
      }
      ++bufs_attempted;
      if (design.removeBuffer(ci)) {
        ++bufs_removed;
      } else {
        ++bufs_failed;
      }
    }

    std::vector<ieco::InstId> surviving_insts;
    std::unordered_set<ieco::InstId> surviving_set;
    surviving_insts.reserve(edit.created_insts.size());
    surviving_set.reserve(edit.created_insts.size() * 2 + 4);
    for (ieco::InstId ci : edit.created_insts) {
      if (design.isInstAlive(ci)) {
        surviving_insts.push_back(ci);
        surviving_set.insert(ci);
      }
    }
    const uint32_t surviving_created = static_cast<uint32_t>(surviving_insts.size());

    // Post-splice convexity + live formal CEC verification (after splice AND buffer stripping).
    if (abc_bridge::hasExternalCombinationalReentry(design, timing, surviving_set,
                                                    active_cone.pi_nets, active_cone.po_nets)) {
      std::clog << "[iECO-RESYN] ROLLBACK post-splice non-convex external reentry detected\n";
      resyn_tx.rollback();
      res.elapsed_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
      return res;
    }
    if (opts.verify_cec) {
      std::string cec_err;
      bool post_cec_ok = false;
      {
        std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
        post_cec_ok = abc_bridge::verifyLiveSubcircuitEquivalenceLocked(
            design, timing, active_cone.pi_nets, active_cone.po_nets, surviving_insts, golden_aig,
            &cec_err);
      }
      if (!post_cec_ok) {
        std::clog << "[iECO-RESYN] ROLLBACK post-splice live CEC mismatch: " << cec_err << "\n";
        resyn_tx.rollback();
        res.elapsed_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
        return res;
      }
    }

    // Verify TRUE post-splice physical utilization, HFN reserve, and surviving gate-growth
    // BEFORE committing resyn_tx so any unexpected overshoot rolls back cleanly!
    const double util_after_splice = computeDesignUtilization(design);
    const double reserve_util =
        (core_area_um2 > 0.0) ? (active_pareto_opts.rebuild_area_reserve_um2 / core_area_um2) : 0.0;
    const double eff_util_with_reserve = util_after_splice + reserve_util;
    const double util_delta_actual = eff_util_with_reserve - raw_util_before;
    const double delay_gain_pct =
        (r.orig_delay_ps > 0.0) ? (100.0 * (r.orig_delay_ps - r.mapped_delay_ps) / r.orig_delay_ps)
                                : 0.0;
    const double eff_gain_for_cap = std::max(delay_gain_pct, r.effective_gain_pct);
    const double high_gain_cap =
        (eff_gain_for_cap >= 25.0)
            ? std::min(active_pareto_opts.high_gain_util_ceiling, raw_util_before + 0.015)
            : (raw_util_before + 0.005);
    const double eff_util_cap = std::max(active_pareto_opts.max_utilization, high_gain_cap);

    const int64_t surviving_added =
        static_cast<int64_t>(surviving_created) - static_cast<int64_t>(r.orig_gate_count);
    const double active_chip_ratio =
        (util_delta_actual <= -0.01 && active_pareto_opts.area_shrink_chip_gate_growth_ratio > 0.0)
            ? active_pareto_opts.area_shrink_chip_gate_growth_ratio
            : active_pareto_opts.max_chip_gate_growth_ratio;
    const bool chip_growth_overshoot =
        (active_pareto_opts.chip_alive_insts > 0 && active_chip_ratio > 0.0) &&
        (surviving_added >
         static_cast<int64_t>(std::llround(active_pareto_opts.chip_alive_insts * active_chip_ratio)) +
             32);

    if (eff_util_with_reserve > eff_util_cap + 0.0025 ||
        util_delta_actual > active_pareto_opts.max_util_delta + 0.0025 || chip_growth_overshoot) {
      std::clog << "[iECO-RESYN] ROLLBACK post-splice overshoot: util="
                << (raw_util_before * 100.0) << "%->" << (util_after_splice * 100.0)
                << "% (+rsv=" << (eff_util_with_reserve * 100.0) << "%, dutil="
                << (util_delta_actual * 100.0) << "%, cap=" << (eff_util_cap * 100.0) << "%/+"
                << (active_pareto_opts.max_util_delta * 100.0) << "%) surviving_added="
                << surviving_added << " bufs=" << bufs_removed << "/" << bufs_attempted
                << " (failed=" << bufs_failed << ")\n";
      resyn_tx.rollback();
      res.elapsed_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
      return res;
    }

    resyn_tx.commit();
    design.reconnectSupplies();
    parasitics.estimateAllPlacementRc();
    timing.updateIncremental();

    ++res.cones_committed;
    res.gates_before = r.orig_gate_count;
    res.gates_after = surviving_created;
    res.area_before_um2 = r.orig_area_um2;
    res.area_after_um2 = r.mapped_area_um2;
    res.wns_after_s = timing.globalMetrics().setup_wns;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();

    std::clog << "[iECO-RESYN] COMMITTED pick=" << r.pareto_pick
              << " insts=" << r.orig_gate_count << "->" << surviving_created
              << " (mapped=" << r.mapped_gate_count << ",bufs_stripped=" << bufs_removed << "/"
              << bufs_attempted << ",buf_fail=" << bufs_failed << ",po_bufs=" << po_bufs_retained
              << ") util=" << (raw_util_before * 100.0) << "%->" << (util_after_splice * 100.0)
              << "% (+rsv=" << (eff_util_with_reserve * 100.0) << "%) "
              << (r.used_scl ? "scl_delay=" : "mio_delay=") << r.orig_delay_ps << "->"
              << r.mapped_delay_ps << "ps (" << -delay_gain_pct << "%, eff=" << r.effective_gain_pct
              << "%) cec=" << (opts.verify_cec ? (r.cec_passed ? "pass" : "fail") : "skipped")
              << " wall=" << (res.elapsed_ms * 1e-3) << "s\n";
  }
  return res;
}

}  // namespace ecc_placeopt::opt
