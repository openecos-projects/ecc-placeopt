// SPDX-License-Identifier: Apache-2.0
#include "ecc_placeopt/opt/resyn/midplace_resyn_verifier.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "FastEgr.hpp"
#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/db/abc_bridge/abc_liberty_builder.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_extractor.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_splicer.hpp"
#include "ecc_placeopt/opt/buffering/spatial_hfn.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/repair/remove_buffers.hpp"
#include "ecc_placeopt/opt/repair/repair_design.hpp"
#include "ecc_placeopt/opt/repair/repair_setup.hpp"
#include "ieco/design_view.hpp"
#include "ieco/eco_transaction.hpp"
#include "ieco/timing_view.hpp"

namespace ecc_placeopt::opt {
namespace {

using Clock = std::chrono::steady_clock;

// TimingView returns the larger late rise/fall pin sum plus Steiner wire.
// Use the same aggregation to avoid charging receiver capacitance twice.
std::vector<float> measureWireLoad(const ieco::DesignView& d, const ieco::TimingView& t) {
  constexpr size_t limit = 32;
  constexpr auto late = ieco::CornerMode::kLate;
  std::array<std::vector<float>, limit + 1> buckets;
  for (ieco::NetId n = 0; n < d.numNetSlots(); ++n) {
    if (!d.isNetAlive(n) || d.isClockNet(n) || t.isClockNet(n)) continue;
    const auto driver = d.netDriverPin(n);
    if (!d.isPinAlive(driver) || d.pinIsIoPort(driver)) continue;
    const auto pins = d.netPins(n);
    if (pins.size() < 2 || pins.size() > limit + 1) continue;
    double rise = 0, fall = 0;
    bool valid = true;
    for (auto pin : pins) {
      if (pin == driver) continue;
      if (!d.isPinAlive(pin) || d.pinIsIoPort(pin) || d.pinDir(pin) != ieco::PinDir::kInput) {
        valid = false;
        break;
      }
      rise += std::max(0.0f, t.pinInputCap(pin, late, ieco::RiseFall::kRise));
      fall += std::max(0.0f, t.pinInputCap(pin, late, ieco::RiseFall::kFall));
    }
    if (!valid) continue;
    const double wire = (t.netTotalCap(n, late) - std::max(rise, fall)) * 1e15;
    if (std::isfinite(wire) && wire > 0.001) buckets[pins.size() - 1].push_back(wire);
  }
  std::vector<float> caps(1, 0.0f);
  float prev = 0;
  for (size_t fo = 1; fo <= limit; ++fo) {
    auto& data = buckets[fo];
    if (data.empty() || (fo != 1 && data.size() < 8)) continue;
    const auto mid = data.begin() + data.size() / 2;
    std::nth_element(data.begin(), mid, data.end());
    caps.resize(fo + 1, 0.0f);  // ABC interpolates missing bins.
    caps[fo] = prev = std::max(prev, *mid);
  }
  if (caps.size() < 2 || caps[1] <= 0) return {};
  std::clog << "[iECO-MODB-WLM] FO1=" << caps[1] << "fF n1=" << buckets[1].size()
            << " FO" << caps.size() - 1 << "=" << caps.back() << "fF" << std::endl;
  return caps;
}

struct MacroObstacleBoxer {
  ieco::BoxDbu core;
  std::vector<ieco::BoxDbu> obstacles;

  void build(const ieco::DesignView& design) {
    core = design.coreBox();
    if (!core.valid()) core = design.dieBox();
    obstacles.clear();
    const int32_t row_h =
        std::max<int32_t>(1, design.rows().empty() ? 1000 : design.rows().front().site_h);
    const uint32_t ni = design.numInstSlots();
    for (ieco::InstId id = 0; id < ni; ++id) {
      if (!design.isInstAlive(id)) continue;
      const auto mid = design.instMaster(id);
      const auto sz = design.masterSize(mid);
      // Treat ONLY hard macro blocks (or multi-row fixed blocks > 2*row_h) and explicit
      // placementBlockages as macro obstacles — NEVER single-row fixed tap/welltie/endcap cells
      // that Coarse GP does not legalize around until Stage 3!
      const bool is_macro =
          design.isMasterBlock(mid) ||
          (design.instStatus(id) == ieco::PlacementStatus::kFixed && sz.h > row_h * 2);
      if (is_macro) {
        auto b = design.instBBox(id);
        const auto h = design.instHalo(id);
        b.xl -= h.left;
        b.yl -= h.bottom;
        b.xh += h.right;
        b.yh += h.top;
        if (b.valid()) obstacles.push_back(b);
      }
    }
    for (const auto& blk : design.placementBlockages()) {
      if (blk.valid()) obstacles.push_back(blk);
    }
  }

  bool overlapsAny(ieco::BoxDbu box) const {
    for (const auto& ob : obstacles) {
      if (box.xh > ob.xl && box.xl < ob.xh && box.yh > ob.yl && box.yl < ob.yh) return true;
    }
    return false;
  }

  ieco::PointDbu project(ieco::PointDbu p, int32_t w, int32_t h) const {
    auto clampCore = [&](ieco::PointDbu q) {
      if (!core.valid()) return q;
      const int32_t max_x = std::max(core.xl, core.xh - std::max<int32_t>(0, w));
      const int32_t max_y = std::max(core.yl, core.yh - std::max<int32_t>(0, h));
      q.x = std::clamp(q.x, core.xl, max_x);
      q.y = std::clamp(q.y, core.yl, max_y);
      return q;
    };
    p = clampCore(p);
    for (int pass = 0; pass < 4; ++pass) {
      bool moved = false;
      for (const auto& ob : obstacles) {
        const ieco::BoxDbu b{p.x, p.y, p.x + std::max<int32_t>(1, w),
                             p.y + std::max<int32_t>(1, h)};
        if (b.xh > ob.xl && b.xl < ob.xh && b.yh > ob.yl && b.yl < ob.yh) {
          const std::array<ieco::PointDbu, 4> cands = {{
              clampCore({ob.xl - w, p.y}),
              clampCore({ob.xh, p.y}),
              clampCore({p.x, ob.yl - h}),
              clampCore({p.x, ob.yh}),
          }};
          int64_t best_d = std::numeric_limits<int64_t>::max();
          ieco::PointDbu best_p = p;
          for (const auto& c : cands) {
            const int64_t d = std::abs(int64_t(c.x) - p.x) + std::abs(int64_t(c.y) - p.y);
            if (d < best_d) {
              best_d = d;
              best_p = c;
            }
          }
          if (best_p != p) {
            p = best_p;
            moved = true;
          }
        }
      }
      if (!moved) break;
    }
    return clampCore(p);
  }
};

// Strip ONLY redundant low-fanout (<= 3 sinks) temporary internal buffers inside `created_insts`,
// explicitly preserving interface PO/PI adapter buffers AND fanout-splitting `buffer -c` trees
// driving >= 4 sinks (which SpatialHfn >= 32 would otherwise leave unbuffered!).
void stripRemovableInternalBuffers(ieco::DesignView& design, const ieco::TimingView& timing,
                                   const std::vector<ieco::NetId>& pi_nets,
                                   const std::vector<ieco::NetId>& po_nets,
                                   std::vector<ieco::InstId>& created_insts) {
  std::unordered_set<ieco::NetId> iface(pi_nets.begin(), pi_nets.end());
  iface.insert(po_nets.begin(), po_nets.end());
  for (ieco::InstId iid : created_insts) {
    if (!design.isInstAlive(iid)) continue;
    const ieco::MasterId mid = design.instMaster(iid);
    if (!timing.isMasterBuffer(mid)) continue;
    ieco::NetId in_n = ieco::kInvalidId, out_n = ieco::kInvalidId;
    for (ieco::PinId p : design.instPins(iid)) {
      if (!design.isPinAlive(p)) continue;
      if (design.pinDir(p) == ieco::PinDir::kInput) in_n = design.pinNet(p);
      else if (design.pinDir(p) == ieco::PinDir::kOutput) out_n = design.pinNet(p);
    }
    if (in_n == ieco::kInvalidId || out_n == ieco::kInvalidId) continue;
    const auto pins = design.netPins(out_n).size();
    if (!pins || !abc_bridge::stripInternalBuffer(iface.contains(in_n), iface.contains(out_n),
                                                  pins - 1)) continue;
    (void)design.removeBuffer(iid);
  }
  created_insts.erase(
      std::remove_if(created_insts.begin(), created_insts.end(),
                     [&](ieco::InstId iid) { return !design.isInstAlive(iid); }),
      created_insts.end());
}

// Single shared symmetric physical repair callable used identically by C_0, every C_j,
// AND committed Winner Replay (fixes P0.4 replay divergence!).
// Ordering matches Stage 3 (`place_opt_unified.cpp:429-451`):
//   1) SpatialHfnSynthesis (HFN >= 32)
//   2) Tier-1 VT promotion (eliminates LVT-vs-RVT bias between C_0 and C_j)
//   3) ForwardSlewPass (zero-buffer wire-aware driver sizing on real Steiner RC)
//   4) RepairDesign LAST (guarantees 0 residual slew/cap/fanout DRVs!)
void applySymmetricMidplaceRepair(ieco::EcoSession& session,
                                  analysis::ParasiticEstimator& parasitics,
                                  const analysis::TechDesignScale& scale,
                                  const CellCandidates& cell_cands,
                                  const MidplaceVerifierOptions& opts) {
  auto& design = session.design();
  auto& timing = session.timing();
  if (!opts.run_symmetric_hfn_rd) return;

  SpatialHfnOptions hfn_opts;
  hfn_opts.max_utilization = opts.max_utilization;
  hfn_opts.respect_dont_use = opts.respect_dont_use;
  hfn_opts.respect_dont_touch = opts.respect_dont_touch;
  (void)runSpatialHfnSynthesis(session, parasitics, hfn_opts);

  parasitics.estimateAllPlacementRc();
  timing.updateIncremental();
  analysis::LocalConeEvaluator sym_eval(session, parasitics, nullptr);
  (void)runZeroDispSameFootprintPolish(sym_eval, cell_cands, /*hold_margin_s=*/-1.0f,
                                       /*max_swaps=*/1024u, /*slack_cutoff_s=*/0.0f,
                                       /*vt_only_pin_identical=*/true);
  ForwardSlewOptions fs_opts;
  fs_opts.zero_displacement_only = false;
  fs_opts.check_hold = false;
  fs_opts.hold_margin_s = -1.0f;
  fs_opts.slew_ratio_thresh = std::min(0.80f, 1.0f - opts.slew_margin);
  fs_opts.cap_ratio_thresh = std::min(0.70f, 1.0f - opts.cap_margin);
  fs_opts.crit_slew_mult = 1.45f;
  fs_opts.crit_cap_ratio = 0.60f;
  fs_opts.max_utilization = opts.max_utilization;
  fs_opts.max_passes = 1;
  fs_opts.wave_batch_size = 64;
  fs_opts.max_edits = 384;
  (void)runForwardSlewPass(sym_eval, scale, cell_cands, fs_opts);

  parasitics.estimateAllPlacementRc();
  timing.updateIncremental();
  const auto gm0 = timing.globalMetrics();
  if (gm0.slew_violations > 0 || gm0.cap_violations > 0 || gm0.fanout_violations > 0) {
    RepairDesignOptions rd_opts;
    rd_opts.pre_placement = true;
    rd_opts.slew_margin = opts.slew_margin;
    rd_opts.cap_margin = opts.cap_margin;
    rd_opts.max_fanout_override = 32.0f;
    rd_opts.max_passes = 2;
    rd_opts.max_buffers = std::max<uint32_t>(256u, design.aliveInstCount() / 8u);
    rd_opts.max_utilization = opts.max_utilization;
    rd_opts.respect_dont_use = opts.respect_dont_use;
    rd_opts.respect_dont_touch = opts.respect_dont_touch;
    rd_opts.use_gr_routes = false;
    (void)runRepairDesign(session, parasitics, scale, nullptr, rd_opts);
  }
}

// Run symmetric bounded HFN + RepairDesign + wire-aware sizing + dual-corner RC +
// authoritative OpenSTA + FastEGR on the CURRENT DesignView state (identically for C_0, C_j, Replay!).
void evaluateSymmetricArmState(ieco::EcoSession& session, analysis::ParasiticEstimator& parasitics,
                               const analysis::TechDesignScale& scale,
                               const CellCandidates& cell_cands,
                               DesignViewFastEgrEvaluator& egr_eval,
                               const MacroObstacleBoxer& boxer,
                               const std::vector<ieco::PinId>& fixed_eps,
                               const std::vector<ieco::InstId>& new_insts,
                               const ieco::MeasuredEndpointPins& baseline_pins,
                               const MidplaceVerifierOptions& opts,
                               MidplaceCandidateVerdict& out_verdict) {
  auto& design = session.design();
  auto& timing = session.timing();

  const auto repair_start_slot = design.numInstSlots();
  applySymmetricMidplaceRepair(session, parasitics, scale, cell_cands, opts);

  // Separate newly-placed cone macro overlaps (must be 0!) from pre-existing coarse-GP overlaps!
  uint32_t new_ovl = 0;
  for (ieco::InstId id : new_insts) {
    if (!design.isInstAlive(id)) continue;
    if (boxer.overlapsAny(design.instBBox(id))) ++new_ovl;
  }
  out_verdict.new_inst_macro_overlaps = new_ovl;

  uint32_t macro_ovl = 0;
  const uint32_t ni = design.numInstSlots();
  for (ieco::InstId id = 0; id < ni; ++id) {
    if (!design.isInstAlive(id)) continue;
    if (design.instStatus(id) == ieco::PlacementStatus::kFixed) continue;
    const auto mid = design.instMaster(id);
    if (!design.isMasterCore(mid) || design.isMasterBlock(mid)) continue;
    if (boxer.overlapsAny(design.instBBox(id))) ++macro_ovl;
  }
  out_verdict.macro_overlaps = macro_ovl;

  // Authoritative full-chip dual-corner RC + OpenSTA + full DRV rebuild
  parasitics.estimateAllPlacementRc();
  timing.updateIncremental();
  timing.ensureRequiredsReady();
  timing.rebuildAllDrvSets();
  const auto det = timing.globalMetricsDetailed();

  out_verdict.setup_wns_s = det.metrics.setup_wns;
  out_verdict.setup_tns_s = det.metrics.setup_tns;
  out_verdict.hold_wns_s = det.metrics.hold_wns;
  out_verdict.hold_tns_s = det.metrics.hold_tns;
  out_verdict.slew_vios = det.metrics.slew_violations;
  out_verdict.cap_vios = det.metrics.cap_violations;
  out_verdict.fanout_vios = det.metrics.fanout_violations;
  out_verdict.alive_insts = design.aliveInstCount();
  out_verdict.util = analysis::computePlaceableUtilization(design);
  out_verdict.measured_setup_endpoints = det.measured_setup_endpoints;
  out_verdict.measured_hold_endpoints = det.measured_hold_endpoints;

  // Capture worst late setup path breakdown (stages / cell_ps / wire_ps) for exact diagnostics
  {
    const auto wp = timing.findSetupDataPaths(1, /*include_non_violating=*/true);
    if (!wp.empty()) {
      // Distinguish endpoint migration from actual logic or repeater growth.
      const auto& path = wp.front();
      const std::unordered_set<ieco::InstId> mapped(new_insts.begin(), new_insts.end());
      uint32_t stg = 0, buf = 0, inv = 0, abc_buf = 0, repair_buf = 0, mapped_logic = 0;
      double pin_load_ff = 0, wire_load_ff = 0;
      double peak_ps = 0;
      ieco::InstId peak = ieco::kInvalidId;
      double cell_ps = 0.0, wire_ps = 0.0;
      for (const auto& arc : wp.front().arcs) {
        if (arc.is_wire) {
          wire_ps += arc.derated_delay_s * 1e12;
        } else {
          if (!arc.is_clock_to_q) {
            ++stg;
            const auto id = design.pinInst(arc.to);
            const auto master = design.instMaster(id);
            if (timing.isMasterBuffer(master)) {
              ++buf;
              abc_buf += mapped.contains(id);
              repair_buf += (id >= repair_start_slot);
            } else if (timing.isMasterInverter(master)) {
              ++inv;
            } else {
              mapped_logic += mapped.contains(id);
            }
            const auto net = design.pinNet(arc.to);
            double rise = 0, fall = 0;
            for (auto pin : design.netPins(net)) {
              if (pin == arc.to || !design.isPinAlive(pin)) continue;
              rise += std::max(0.f, timing.pinInputCap(pin, ieco::CornerMode::kLate,
                                                      ieco::RiseFall::kRise));
              fall += std::max(0.f, timing.pinInputCap(pin, ieco::CornerMode::kLate,
                                                      ieco::RiseFall::kFall));
            }
            const double cap = std::max(rise, fall);
            pin_load_ff += 1e15 * cap;
            wire_load_ff += 1e15 * std::max(0., timing.netTotalCap(net) - cap);
            if (arc.derated_delay_s * 1e12 > peak_ps) {
              peak_ps = arc.derated_delay_s * 1e12;
              peak = id;
            }
          }
          cell_ps += arc.derated_delay_s * 1e12;
        }
      }
      auto pin_name = [&](ieco::PinId pin) {
        if (!design.isPinAlive(pin)) return std::string("unknown");
        if (design.pinIsIoPort(pin)) return std::string(design.pinName(pin));
        return std::string(design.instName(design.pinInst(pin))) + "/" +
               std::string(design.pinTermName(pin));
      };
      std::clog << "[iECO-MODB-PATH] arm=" << out_verdict.label
                << " launch=" << pin_name(path.launch_data_pin)
                << " capture=" << pin_name(path.capture_data_pin)
                << " logic=" << stg - buf - inv << " mapped_logic=" << mapped_logic
                << " inv=" << inv << " buf=" << buf << " abc_buf=" << abc_buf
                << " repair_buf=" << repair_buf << " sum_pin_ff=" << pin_load_ff
                << " sum_wire_ff=" << wire_load_ff << " peak_ps=" << peak_ps;
      if (peak != ieco::kInvalidId) {
        std::clog << " peak=" << design.instName(peak) << "/" << design.masterName(design.instMaster(peak));
      }
      std::clog << std::endl;
      out_verdict.worst_path_stages = stg;
      out_verdict.worst_path_cell_ps = cell_ps;
      out_verdict.worst_path_wire_ps = wire_ps;
    }
  }

  // Measure per-endpoint fixed cohort slacks (P2 per-endpoint protection!)
  float worst_fixed = std::numeric_limits<float>::infinity();
  out_verdict.fixed_ep_slacks_s.clear();
  out_verdict.fixed_ep_slacks_s.reserve(fixed_eps.size());
  for (ieco::PinId ep : fixed_eps) {
    float sl = std::numeric_limits<float>::quiet_NaN();
    if (design.isPinAlive(ep)) {
      const float raw_sl = timing.pinWorstSlack(ep, ieco::CornerMode::kLate);
      if (std::isfinite(raw_sl) && raw_sl > -1e9f && raw_sl < 1e9f) {
        sl = raw_sl;
        worst_fixed = std::min(worst_fixed, sl);
      }
    }
    out_verdict.fixed_ep_slacks_s.push_back(sl);
  }
  out_verdict.fixed_ep_worst_slack_s = std::isfinite(worst_fixed) ? worst_fixed : det.metrics.setup_wns;

  // Verifier-owned CPU-only FastEGR independent H/V congestion + total pins/HPWL
  if (egr_eval.initialized()) {
    out_verdict.egr = egr_eval.evaluate(design);
  }

  // Record explicit per-predicate L1 integrity diagnostics (P0.5 / P0.6!)
  std::string fail;
  auto addFail = [&](const char* tag) {
    if (!fail.empty()) fail += ",";
    fail += tag;
  };
  if (!det.valid) addFail("det_valid");
  const auto pins = timing.measuredEndpointPins();
  if (pins.setup.empty() || pins.setup.size() != det.measured_setup_endpoints ||
      pins.setup != baseline_pins.setup) addFail("ep_setup");
  if (timing.hasDualCorner() &&
      (pins.hold.empty() || pins.hold.size() != det.measured_hold_endpoints ||
       pins.hold != baseline_pins.hold)) addFail("ep_hold");
  if (!det.complete_requireds) addFail("req");
  if (!det.complete_drv) addFail("drv_inc");
  if (out_verdict.new_inst_macro_overlaps > 0u) addFail("new_ovl");
  if (!out_verdict.egr.valid) addFail("egr_invalid");

  out_verdict.l1_fail_detail = std::move(fail);
  out_verdict.level1_integrity = out_verdict.l1_fail_detail.empty();
}

// Compute 5-level executable lexicographic verdict (Contract S6) comparing candidate C_j against C_0.
void scoreCandidateAgainstIdentity(const MidplaceCandidateVerdict& c0,
                                   const MidplaceVerifierOptions& opts, bool has_dual_corner,
                                   MidplaceCandidateVerdict& cj) {
  auto addL1 = [&](const char* tag) {
    if (!cj.l1_fail_detail.empty()) cj.l1_fail_detail += ",";
    cj.l1_fail_detail += tag;
  };
  if (!cj.cec_pre_ok) addL1("cec_pre");
  if (!cj.cec_post_ok) addL1("cec_post");
  if (!cj.restore_verified) addL1("restore");
  if (cj.new_inst_macro_overlaps > 0u) addL1("new_ovl");
  if (cj.macro_overlaps > c0.macro_overlaps) addL1("tot_ovl");
  if (!c0.egr.valid || !cj.egr.valid) addL1("egr_invalid");

  cj.level1_integrity = cj.l1_fail_detail.empty();
  if (!cj.level1_integrity) {
    cj.reject_reason = "L1_integrity(" + cj.l1_fail_detail + ")";
    return;
  }

  // Level 2: Zero residual new DRVs when C_0 has 0 DRVs; bounded +5% when C_0 > 0;
  // instance/pin growth caps; independent H & V FastEGR gates (fail-closed if invalid!).
  const uint32_t slew_cap = (c0.slew_vios == 0u) ? 0u : (c0.slew_vios + c0.slew_vios / 20u);
  const uint32_t cap_cap = (c0.cap_vios == 0u) ? 0u : (c0.cap_vios + c0.cap_vios / 20u);
  const uint32_t fo_cap = (c0.fanout_vios == 0u) ? 0u : (c0.fanout_vios + c0.fanout_vios / 20u);
  const bool drv_ok = (cj.slew_vios <= slew_cap) && (cj.cap_vios <= cap_cap) &&
                      (cj.fanout_vios <= fo_cap);

  const double inst_growth =
      (c0.alive_insts > 0)
          ? (static_cast<double>(cj.alive_insts) - static_cast<double>(c0.alive_insts)) /
                static_cast<double>(c0.alive_insts)
          : 0.0;
  const double pin_growth =
      (c0.egr.total_signal_pins > 0)
          ? (static_cast<double>(cj.egr.total_signal_pins) -
             static_cast<double>(c0.egr.total_signal_pins)) /
                static_cast<double>(c0.egr.total_signal_pins)
          : 0.0;
  const bool growth_ok = (inst_growth <= opts.max_alive_inst_growth_ratio) &&
                         (pin_growth <= opts.max_signal_pin_growth_ratio) &&
                         (cj.util <= opts.max_utilization + 0.005);

  bool egr_ok = c0.egr.valid && cj.egr.valid;
  if (egr_ok) {
    const bool h_top_ok = (cj.egr.h_top1pct <= std::max(0.95f, c0.egr.h_top1pct + 0.03f));
    const bool v_top_ok = (cj.egr.v_top1pct <= std::max(0.95f, c0.egr.v_top1pct + 0.03f));
    const double h_ov_lim =
        (c0.egr.h_total_overflow <= 1e-3) ? 8.0 : (c0.egr.h_total_overflow * 1.15 + 8.0);
    const double v_ov_lim =
        (c0.egr.v_total_overflow <= 1e-3) ? 8.0 : (c0.egr.v_total_overflow * 1.15 + 8.0);
    const bool h_ov_ok = (cj.egr.h_total_overflow <= h_ov_lim);
    const bool v_ov_ok = (cj.egr.v_total_overflow <= v_ov_lim);
    egr_ok = h_top_ok && v_top_ok && h_ov_ok && v_ov_ok;
  }

  cj.level2_feasible = drv_ok && growth_ok && egr_ok;
  if (!cj.level2_feasible) {
    if (!drv_ok) cj.reject_reason = "L2_drv";
    else if (!growth_ok) cj.reject_reason = "L2_growth_util";
    else cj.reject_reason = "L2_fastegr_hv";
    return;
  }

  // Level 3: Dynamic worst endpoint + per-endpoint cohort protection + dual-corner hold WNS & TNS
  const bool dyn_ok = (cj.setup_wns_s >= c0.setup_wns_s - 5e-12f);
  bool fixed_ok = (cj.fixed_ep_worst_slack_s >= c0.fixed_ep_worst_slack_s - 5e-12f);
  if (fixed_ok && c0.fixed_ep_slacks_s.size() == cj.fixed_ep_slacks_s.size()) {
    const float ep_reg_cap = static_cast<float>(
        std::max(35e-12, 0.04 * std::abs(static_cast<double>(c0.setup_wns_s))));
    for (size_t i = 0; i < c0.fixed_ep_slacks_s.size(); ++i) {
      const float s0 = c0.fixed_ep_slacks_s[i];
      const float sj = cj.fixed_ep_slacks_s[i];
      if (!std::isfinite(s0)) continue;
      if (!std::isfinite(sj)) {
        fixed_ok = false;
        break;
      }
      if (sj < 0.0f && sj < s0 - ep_reg_cap) {
        fixed_ok = false;
        break;
      }
    }
  }
  const bool hold_ok =
      !has_dual_corner ||
      ((cj.hold_wns_s >= std::min(c0.hold_wns_s, opts.hold_margin_s) - 5e-12f) &&
       (cj.hold_tns_s >= c0.hold_tns_s - std::max(50e-12f, 0.05f * std::abs(c0.hold_tns_s))));
  cj.level3_non_regress = dyn_ok && fixed_ok && hold_ok;
  if (!cj.level3_non_regress) {
    if (!dyn_ok) cj.reject_reason = "L3_wns_regress";
    else if (!fixed_ok) cj.reject_reason = "L3_fixed_ep_regress";
    else cj.reject_reason = "L3_hold_regress";
    return;
  }

  // Level 4: Calibrated cumulative win over Identity Arm C_0 (with TNS floor on WNS wins!)
  const double dw = static_cast<double>(cj.setup_wns_s) - static_cast<double>(c0.setup_wns_s);
  const double dt = static_cast<double>(cj.setup_tns_s) - static_cast<double>(c0.setup_tns_s);
  const double wns_thresh = std::max(10e-12, 0.015 * std::abs(static_cast<double>(c0.setup_wns_s)));
  const double tns_thresh = std::max(50e-12, 0.04 * std::abs(static_cast<double>(c0.setup_tns_s)));
  const double tns_floor_on_wns_win =
      -std::max(100e-12, 0.02 * std::abs(static_cast<double>(c0.setup_tns_s)));
  const bool wns_win = (dw >= wns_thresh) && (dt >= tns_floor_on_wns_win);
  const bool tns_win = (dt >= tns_thresh) && (dw >= -5e-12);
  const double util_rel = (c0.util > 1e-6) ? ((cj.util - c0.util) / c0.util) : 0.0;
  const bool area_win = (dw >= -5e-12) && (dt >= -10e-12) && (util_rel <= -0.015) &&
                        (cj.egr.total_signal_pins <= c0.egr.total_signal_pins);
  cj.level4_win = wns_win || tns_win || area_win;
  if (!cj.level4_win) {
    cj.reject_reason = "L4_no_substantial_win";
  } else {
    cj.reject_reason = "ACCEPTED";
  }
}

// Level 5 deterministic tie-breaker between two Level-4 winning candidates (returns true if `a` beats `b`)
bool candidateBeats(const MidplaceCandidateVerdict& a, const MidplaceCandidateVerdict& b) {
  // Primary: better WNS (by > 5 ps), then TNS (by > 25 ps), then lower H/V congestion, pins, util
  if (std::abs(a.setup_wns_s - b.setup_wns_s) > 5e-12f) {
    return a.setup_wns_s > b.setup_wns_s;
  }
  if (std::abs(a.setup_tns_s - b.setup_tns_s) > 25e-12f) {
    return a.setup_tns_s > b.setup_tns_s;
  }
  const double ov_a = a.egr.h_total_overflow + a.egr.v_total_overflow;
  const double ov_b = b.egr.h_total_overflow + b.egr.v_total_overflow;
  if (std::abs(ov_a - ov_b) > 0.5) return ov_a < ov_b;
  const float top_a = std::max(a.egr.h_top1pct, a.egr.v_top1pct);
  const float top_b = std::max(b.egr.h_top1pct, b.egr.v_top1pct);
  if (std::abs(top_a - top_b) > 0.005f) return top_a < top_b;
  if (a.egr.total_signal_pins != b.egr.total_signal_pins) {
    return a.egr.total_signal_pins < b.egr.total_signal_pins;
  }
  return a.util < b.util;
}

}  // namespace

// =============================================================================
// DesignViewFastEgrEvaluator Implementation
// =============================================================================

DesignViewFastEgrEvaluator::DesignViewFastEgrEvaluator() = default;
DesignViewFastEgrEvaluator::~DesignViewFastEgrEvaluator() = default;

bool DesignViewFastEgrEvaluator::init(const ieco::DesignView& design, int32_t min_route_layer,
                                      int32_t max_route_layer, int32_t num_threads) {
  session_.reset();
  if (!design.isAttached()) return false;
  const auto die = design.dieBox().valid() ? design.dieBox() : design.coreBox();
  if (!die.valid()) return false;
  dbu_per_um_ = std::max(1, design.dbuPerMicron());

  const auto rlayers = design.routingLayers();
  std::vector<irt::FastEgrStaticLayerSpec> layers;
  auto appendLayer = [&](const ieco::RoutingLayerInfo& rl) {
    irt::FastEgrStaticLayerSpec sp;
    sp.horizontal = rl.is_horizontal;
    const double pitch = static_cast<double>(
        rl.is_horizontal ? std::max(rl.pitch_y_dbu, rl.pitch_x_dbu)
                         : std::max(rl.pitch_x_dbu, rl.pitch_y_dbu));
    sp.pitch = (pitch > 0.0) ? pitch : (0.20 * static_cast<double>(dbu_per_um_));
    sp.min_width = (rl.width_dbu > 0) ? static_cast<double>(rl.width_dbu) : (0.5 * sp.pitch);
    sp.spacing = std::max(1.0, sp.pitch - sp.min_width);
    layers.push_back(sp);
  };
  for (const auto& rl : rlayers) {
    if (rl.layer_index >= min_route_layer &&
        (max_route_layer < 0 || rl.layer_index <= max_route_layer)) {
      appendLayer(rl);
    }
  }
  // Expanding to unrelated layers or inventing a second routing direction
  // would invalidate the overflow gate. Reject even in shadow mode.
  if (layers.size() < 2) return false;
  bool has_h = false, has_v = false;
  for (const auto& l : layers) {
    if (l.horizontal) has_h = true;
    else has_v = true;
  }
  if (!has_h || !has_v) return false;
  std::clog << "[iECO-MODB-EGR] min=" << min_route_layer << " max=" << max_route_layer
            << " layers=" << layers.size() << std::endl;

  // Export fixed macro/block obstacles directly from DesignView
  std::vector<irt::FastEgrStaticObsRect> obstacles;
  const uint32_t ni = design.numInstSlots();
  for (ieco::InstId id = 0; id < ni; ++id) {
    if (!design.isInstAlive(id)) continue;
    const auto mid = design.instMaster(id);
    if (!design.isMasterBlock(mid)) continue;
    const auto b = design.instBBox(id);
    if (!b.valid()) continue;
    for (int32_t li = 0; li < static_cast<int32_t>(layers.size()); ++li) {
      irt::FastEgrStaticObsRect obs;
      obs.layer = li;
      obs.xl = static_cast<double>(b.xl);
      obs.yl = static_cast<double>(b.yl);
      obs.xh = static_cast<double>(b.xh);
      obs.yh = static_cast<double>(b.yh);
      obs.is_hard_macro = true;
      obstacles.push_back(obs);
    }
  }

  double ref_pitch = layers.front().pitch;
  for (const auto& l : layers) ref_pitch = std::min(ref_pitch, l.pitch);
  const double gcell_w = std::max(1.0, 15.0 * ref_pitch);
  nx_ = std::clamp<int32_t>(static_cast<int32_t>(std::llround(die.width() / gcell_w)), 4, 128);
  ny_ = std::clamp<int32_t>(static_cast<int32_t>(std::llround(die.height() / gcell_w)), 4, 128);

  irt::FastEgrInitConfig icfg;
  icfg.grid_spec.uniform_mode = true;
  icfg.grid_spec.xl = static_cast<double>(die.xl);
  icfg.grid_spec.yl = static_cast<double>(die.yl);
  icfg.grid_spec.xh = static_cast<double>(die.xh);
  icfg.grid_spec.yh = static_cast<double>(die.yh);
  icfg.grid_spec.nx = nx_;
  icfg.grid_spec.ny = ny_;
  icfg.grid_spec.track_gcell_pitch_num = 15;
  icfg.num_threads = std::max(1, num_threads);
  icfg.build_netlist_from_idb = false;
  icfg.exact_track_clearance = false;

  try {
    session_ = irt::FastEgrSession::initSynthetic(icfg, layers, obstacles);
  } catch (...) {
    session_.reset();
    return false;
  }
  return session_ != nullptr;
}

FastEgrCongestionMetrics DesignViewFastEgrEvaluator::evaluate(const ieco::DesignView& design) {
  FastEgrCongestionMetrics out;
  if (!session_ || !design.isAttached()) return out;
  const auto t0 = Clock::now();

  std::vector<float> pin_x;
  std::vector<float> pin_y;
  std::vector<uint8_t> pin_movable;
  std::vector<int32_t> flat_net2pin;
  std::vector<int32_t> flat_net2pin_start;
  flat_net2pin_start.push_back(0);

  const double inv_dbu = 1.0 / static_cast<double>(std::max(1, dbu_per_um_));
  const uint32_t nn = design.numNetSlots();
  pin_x.reserve(nn * 3);
  pin_y.reserve(nn * 3);
  pin_movable.reserve(nn * 3);
  flat_net2pin.reserve(nn * 3);
  flat_net2pin_start.reserve(nn + 1);

  for (ieco::NetId nid = 0; nid < nn; ++nid) {
    if (!design.isNetAlive(nid) || design.isClockNet(nid)) continue;
    const auto pins = design.netPins(nid);
    if (pins.size() < 2) continue;

    int32_t xmin = std::numeric_limits<int32_t>::max();
    int32_t xmax = std::numeric_limits<int32_t>::min();
    int32_t ymin = std::numeric_limits<int32_t>::max();
    int32_t ymax = std::numeric_limits<int32_t>::min();
    int32_t valid_cnt = 0;
    const int32_t base_pin = static_cast<int32_t>(pin_x.size());

    for (ieco::PinId p : pins) {
      if (!design.isPinAlive(p)) continue;
      const auto loc = design.pinLocation(p);
      xmin = std::min(xmin, loc.x);
      xmax = std::max(xmax, loc.x);
      ymin = std::min(ymin, loc.y);
      ymax = std::max(ymax, loc.y);
      const int32_t pid = static_cast<int32_t>(pin_x.size());
      pin_x.push_back(static_cast<float>(loc.x));
      pin_y.push_back(static_cast<float>(loc.y));
      uint8_t mov = 0;
      if (!design.pinIsIoPort(p)) {
        const ieco::InstId iid = design.pinInst(p);
        if (iid != ieco::kInvalidId && design.isInstAlive(iid) &&
            design.instStatus(iid) != ieco::PlacementStatus::kFixed &&
            !design.isMasterBlock(design.instMaster(iid))) {
          mov = 1;
        }
      }
      pin_movable.push_back(mov);
      flat_net2pin.push_back(pid);
      ++valid_cnt;
    }

    if (valid_cnt < 2) {
      pin_x.resize(base_pin);
      pin_y.resize(base_pin);
      pin_movable.resize(base_pin);
      flat_net2pin.resize(base_pin);
      continue;
    }

    ++out.total_signal_nets;
    out.total_signal_pins += static_cast<uint64_t>(valid_cnt);
    out.total_hpwl_um +=
        (static_cast<double>(xmax - xmin) + static_cast<double>(ymax - ymin)) * inv_dbu;
    flat_net2pin_start.push_back(static_cast<int32_t>(flat_net2pin.size()));
  }

  if (out.total_signal_nets == 0) {
    out.valid = true;
    out.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return out;
  }

  irt::FastEgrExternalPinNetlistInput ext;
  ext.pin_x = pin_x.data();
  ext.pin_y = pin_y.data();
  ext.num_pins = static_cast<int32_t>(pin_x.size());
  ext.flat_net2pin = flat_net2pin.data();
  ext.num_net2pin = static_cast<int32_t>(flat_net2pin.size());
  ext.flat_net2pin_start = flat_net2pin_start.data();
  ext.num_nets = static_cast<int32_t>(flat_net2pin_start.size()) - 1;
  ext.pin_movable = pin_movable.data();

  irt::FastEgrRefreshConfig rcfg;
  rcfg.num_iters = 3;
  rcfg.reset_history = true;
  rcfg.update_history = false;
  rcfg.return_topology = false;
  rcfg.return_soft_l_prob = false;
  rcfg.return_hard_l_dir = false;

  try {
    const auto r = session_->refresh(nullptr, nullptr, 0, nullptr, rcfg, &ext);
    out.h_top1pct = r.h_util_top1pct;
    out.v_top1pct = r.v_util_top1pct;
    out.h_max = r.h_util_max;
    out.v_max = r.v_util_max;
    for (float v : r.overflow_h) {
      if (v > 0.0f) {
        out.h_total_overflow += static_cast<double>(v);
        ++out.h_hotspot_bins;
      }
    }
    for (float v : r.overflow_v) {
      if (v > 0.0f) {
        out.v_total_overflow += static_cast<double>(v);
        ++out.v_hotspot_bins;
      }
    }
    out.valid = true;
  } catch (...) {
    out.valid = false;
  }
  out.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return out;
}

// =============================================================================
// Virtual-Center Star Bi-Directional PCG Placement
// =============================================================================

VirtualCenterPcgResult placeSplicedConeVirtualCenterPcg(
    ieco::DesignView& design, const std::vector<ieco::InstId>& spliced_insts,
    ieco::PointDbu centroid_dbu, int32_t max_iters, double tol,
    const std::vector<ieco::PointDbu>& old_cone_locs,
    const std::vector<double>& released_areas) {
  const bool b2b = !released_areas.empty() && released_areas.size() == old_cone_locs.size();
  VirtualCenterPcgResult res;
  std::vector<ieco::InstId> alive;
  alive.reserve(spliced_insts.size());
  for (ieco::InstId id : spliced_insts) {
    if (id != ieco::kInvalidId && design.isInstAlive(id)) alive.push_back(id);
  }
  const size_t N = alive.size();
  if (N == 0) {
    res.converged = true;
    return res;
  }

  MacroObstacleBoxer boxer;
  boxer.build(design);

  std::unordered_map<ieco::InstId, size_t> free_idx;
  free_idx.reserve(N * 2 + 16);
  for (size_t i = 0; i < N; ++i) free_idx[alive[i]] = i;

  // Collect every signal net touching >= 1 free instance
  struct StarNet {
    double weight = 1.0;
    double inv_deg = 0.0;
    std::vector<std::tuple<size_t, double, double>> free_pins;  // (free_i, off_x, off_y)
    std::vector<ieco::PointDbu> fixed_pins;
    double fixed_sum_x = 0.0;
    double fixed_sum_y = 0.0;
    double off_sum_x = 0.0;
    double off_sum_y = 0.0;
  };
  std::unordered_set<ieco::NetId> touched_nets;
  for (ieco::InstId id : alive) {
    for (ieco::PinId p : design.instPins(id)) {
      if (design.isPinAlive(p)) {
        const ieco::NetId nid = design.pinNet(p);
        if (nid != ieco::kInvalidId && design.isNetAlive(nid) && !design.isClockNet(nid)) {
          touched_nets.insert(nid);
        }
      }
    }
  }

  std::vector<StarNet> nets;
  nets.reserve(touched_nets.size());
  for (ieco::NetId nid : touched_nets) {
    const auto pins = design.netPins(nid);
    StarNet sn;
    size_t deg = 0;
    for (ieco::PinId p : pins) {
      if (!design.isPinAlive(p)) continue;
      ++deg;
      const ieco::InstId pi = design.pinIsIoPort(p) ? ieco::kInvalidId : design.pinInst(p);
      auto it = (pi != ieco::kInvalidId) ? free_idx.find(pi) : free_idx.end();
      if (it != free_idx.end()) {
        const auto off = design.pinOffset(p);
        sn.free_pins.emplace_back(it->second, static_cast<double>(off.x),
                                  static_cast<double>(off.y));
        sn.off_sum_x += static_cast<double>(off.x);
        sn.off_sum_y += static_cast<double>(off.y);
      } else {
        const auto loc = design.pinLocation(p);
        if (b2b) sn.fixed_pins.push_back(loc);
        sn.fixed_sum_x += static_cast<double>(loc.x);
        sn.fixed_sum_y += static_cast<double>(loc.y);
      }
    }
    if (deg >= 2 && !sn.free_pins.empty()) {
      sn.inv_deg = 1.0 / static_cast<double>(deg);
      // Slight higher weight on low-fanout boundary nets to pull cones accurately toward anchors
      sn.weight = (deg <= 8) ? 1.0 : (8.0 / static_cast<double>(deg));
      nets.push_back(std::move(sn));
    }
  }

  // Strictly positive anchor regularization lambda_i > 0 guarantees SPD matrix A
  constexpr double kAnchorLambda = 0.04;
  std::vector<double> xref(N, static_cast<double>(centroid_dbu.x));
  std::vector<double> yref(N, static_cast<double>(centroid_dbu.y));
  for (size_t i = 0; i < N; ++i) {
    const auto loc = design.instLocation(alive[i]);
    if (loc.x != 0 || loc.y != 0) {
      xref[i] = 0.5 * (static_cast<double>(loc.x) + static_cast<double>(centroid_dbu.x));
      yref[i] = 0.5 * (static_cast<double>(loc.y) + static_cast<double>(centroid_dbu.y));
    }
  }

  // Assemble exact RHS (bx, by) and exact Jacobi diagonal M = diag(A)
  std::vector<double> bx(N, 0.0), by(N, 0.0), diag(N, kAnchorLambda);
  for (size_t i = 0; i < N; ++i) {
    bx[i] = kAnchorLambda * xref[i];
    by[i] = kAnchorLambda * yref[i];
  }
  for (const auto& sn : nets) {
    const double coeff = sn.weight * sn.inv_deg;
    const double cx = (sn.fixed_sum_x + sn.off_sum_x) * sn.inv_deg;
    const double cy = (sn.fixed_sum_y + sn.off_sum_y) * sn.inv_deg;
    // Count multiplicity of each free inst on this net for exact diagonal entry
    std::unordered_map<size_t, int> mult;
    for (const auto& [fi, ox, oy] : sn.free_pins) {
      ++mult[fi];
      bx[fi] += coeff * (cx - ox);
      by[fi] += coeff * (cy - oy);
    }
    for (const auto& [fi, cnt] : mult) {
      diag[fi] += coeff * static_cast<double>(cnt) * (1.0 - static_cast<double>(cnt) * sn.inv_deg);
    }
  }
  std::vector<double> inv_diag(N, 1.0);
  for (size_t i = 0; i < N; ++i) inv_diag[i] = 1.0 / std::max(1e-9, diag[i]);

  auto matVec = [&](const std::vector<double>& v, std::vector<double>& out) {
    for (size_t i = 0; i < N; ++i) out[i] = kAnchorLambda * v[i];
    for (const auto& sn : nets) {
      double u = 0.0;
      for (const auto& [fi, ox, oy] : sn.free_pins) u += v[fi];
      u *= sn.inv_deg;
      const double coeff = sn.weight * sn.inv_deg;
      for (const auto& [fi, ox, oy] : sn.free_pins) {
        out[fi] += coeff * (v[fi] - u);
      }
    }
  };

  auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
  };
  auto norm2 = [&](const std::vector<double>& a) { return std::sqrt(std::max(0.0, dot(a, a))); };

  // Jacobi Preconditioned Conjugate Gradient with TRUE relative linear residual check!
  auto solveAxis = [&](const auto& multiply, const std::vector<double>& inverse,
                       const std::vector<double>& b, std::vector<double>& x,
                       double& out_rel_res, uint32_t& out_iters) -> bool {
    const double bnorm = std::max(norm2(b), 1e-9);
    std::vector<double> Ax(N), r(N), z(N), p(N), Ap(N);
    multiply(x, Ax);
    for (size_t i = 0; i < N; ++i) {
      r[i] = b[i] - Ax[i];
      z[i] = inverse[i] * r[i];
      p[i] = z[i];
    }
    out_rel_res = norm2(r) / bnorm;
    out_iters = 0;
    if (out_rel_res < tol) return true;
    double rz_old = dot(r, z);

    for (int32_t it = 1; it <= max_iters; ++it) {
      out_iters = static_cast<uint32_t>(it);
      multiply(p, Ap);
      const double pAp = dot(p, Ap);
      if (pAp <= 1e-18) break;
      const double alpha = rz_old / pAp;
      for (size_t i = 0; i < N; ++i) {
        x[i] += alpha * p[i];
        r[i] -= alpha * Ap[i];
      }
      out_rel_res = norm2(r) / bnorm;
      if (out_rel_res < tol) {
        // Recompute exact true residual ||b - Ax||_2 / ||b||_2 to rule out drift
        multiply(x, Ax);
        for (size_t i = 0; i < N; ++i) r[i] = b[i] - Ax[i];
        out_rel_res = norm2(r) / bnorm;
        if (out_rel_res < tol) return true;
      }
      for (size_t i = 0; i < N; ++i) z[i] = inverse[i] * r[i];
      const double rz_new = dot(r, z);
      const double beta = rz_new / std::max(1e-30, rz_old);
      for (size_t i = 0; i < N; ++i) p[i] = z[i] + beta * p[i];
      rz_old = rz_new;
    }
    return out_rel_res < tol;
  };

  std::vector<double> x = xref, y = yref;
  uint32_t ix = 0, iy = 0;
  const bool cx = solveAxis(matVec, inv_diag, bx, x, res.rel_residual_x, ix);
  const bool cy = solveAxis(matVec, inv_diag, by, y, res.rel_residual_y, iy);
  res.iterations = std::max(ix, iy);
  res.converged = cx && cy;

  if (!res.converged) {
    // Deterministic obstacle-projected barycenter fallback (never adopt a diverged iterate!)
    res.used_fallback = true;
    x = xref;
    y = yref;
    for (int it = 0; it < 12; ++it) {
      std::vector<double> nx(N, 0.0), ny(N, 0.0), nw(N, kAnchorLambda);
      for (size_t i = 0; i < N; ++i) {
        nx[i] = kAnchorLambda * xref[i];
        ny[i] = kAnchorLambda * yref[i];
      }
      for (const auto& sn : nets) {
        double cx_n = sn.fixed_sum_x + sn.off_sum_x;
        double cy_n = sn.fixed_sum_y + sn.off_sum_y;
        for (const auto& [fi, ox, oy] : sn.free_pins) {
          cx_n += x[fi];
          cy_n += y[fi];
        }
        cx_n *= sn.inv_deg;
        cy_n *= sn.inv_deg;
        const double coeff = sn.weight * sn.inv_deg;
        for (const auto& [fi, ox, oy] : sn.free_pins) {
          nx[fi] += coeff * (cx_n - ox);
          ny[fi] += coeff * (cy_n - oy);
          nw[fi] += coeff;
        }
      }
      for (size_t i = 0; i < N; ++i) {
        x[i] = nx[i] / std::max(1e-9, nw[i]);
        y[i] = ny[i] / std::max(1e-9, nw[i]);
      }
    }
  }

  // SimPL-style 2-iteration recursive 2D quantile spreading onto the deleted cone's exact
  // pre-splice Coarse-GP coordinates `old_cone_locs` + anchored PCG wirelength smoothing!
  // Eliminates quadratic star-model central clumping (which caused 1400-4300 FastEGR overflow
  // spikes and +1000-2200 ps fake wire delay in unspread PCG!) while preserving 100% of PCG's
  // 2D topological ordering and Coarse GP's 0-overflow footprint around macros/channels.
  const int32_t site_w = std::max<int32_t>(1, design.rows().empty() ? 200 : design.rows().front().site_w);
  const int32_t row_h = std::max<int32_t>(1, design.rows().empty() ? 1000 : design.rows().front().site_h);

  if (!old_cone_locs.empty() && N >= 8) {
    // Extract net-only RHS and diagonal once for fast anchored PCG smoothing solves
    std::vector<double> net_bx(N, 0.0), net_by(N, 0.0), net_diag(N, 0.0);
    for (size_t i = 0; i < N; ++i) {
      net_bx[i] = bx[i] - kAnchorLambda * xref[i];
      net_by[i] = by[i] - kAnchorLambda * yref[i];
      net_diag[i] = std::max(0.0, diag[i] - kAnchorLambda);
    }

    auto solveAnchoredPcg = [&](double anchor_lam, const std::vector<double>& ax,
                                const std::vector<double>& ay, std::vector<double>& sx,
                                std::vector<double>& sy, int32_t sm_iters) {
      std::vector<double> sbx(N), sby(N), sinv(N);
      for (size_t i = 0; i < N; ++i) {
        sbx[i] = net_bx[i] + anchor_lam * ax[i];
        sby[i] = net_by[i] + anchor_lam * ay[i];
        sinv[i] = 1.0 / std::max(1e-9, net_diag[i] + anchor_lam);
      }
      auto mv = [&](const std::vector<double>& v, std::vector<double>& out) {
        for (size_t i = 0; i < N; ++i) out[i] = anchor_lam * v[i];
        for (const auto& sn : nets) {
          double u = 0.0;
          for (const auto& [fi, ox, oy] : sn.free_pins) u += v[fi];
          u *= sn.inv_deg;
          const double coeff = sn.weight * sn.inv_deg;
          for (const auto& [fi, ox, oy] : sn.free_pins) {
            out[fi] += coeff * (v[fi] - u);
          }
        }
      };
      auto runAxis = [&](const std::vector<double>& rhs, std::vector<double>& sol) {
        const double bnorm = std::max(norm2(rhs), 1e-9);
        std::vector<double> Av(N), r(N), z(N), p(N), Ap(N);
        mv(sol, Av);
        for (size_t i = 0; i < N; ++i) {
          r[i] = rhs[i] - Av[i];
          z[i] = sinv[i] * r[i];
          p[i] = z[i];
        }
        if (norm2(r) / bnorm < tol) return;
        double rz = dot(r, z);
        for (int32_t it = 0; it < sm_iters; ++it) {
          mv(p, Ap);
          const double pAp = dot(p, Ap);
          if (pAp <= 1e-18) break;
          const double alpha = rz / pAp;
          for (size_t i = 0; i < N; ++i) {
            sol[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
          }
          if (norm2(r) / bnorm < tol) break;
          for (size_t i = 0; i < N; ++i) z[i] = sinv[i] * r[i];
          const double rz_new = dot(r, z);
          const double beta = rz_new / std::max(1e-30, rz);
          for (size_t i = 0; i < N; ++i) p[i] = z[i] + beta * p[i];
          rz = rz_new;
        }
      };
      runAxis(sbx, sx);
      runAxis(sby, sy);
    };

    const size_t M = old_cone_locs.size();
    std::vector<size_t> new_ord(N), old_ord(M);
    std::vector<double> spread_x(N, 0.0), spread_y(N, 0.0);

    std::vector<double> demand(N);
    if (b2b) {
      for (size_t i = 0; i < N; ++i)
        demand[i] = std::max(1., double(design.masterSize(design.instMaster(alive[i])).area()));
    }
    auto runRecursiveSpread = [&](const std::vector<double>& cur_x,
                                  const std::vector<double>& cur_y) {
      for (size_t i = 0; i < N; ++i) new_ord[i] = i;
      for (size_t j = 0; j < M; ++j) old_ord[j] = j;

      struct Frame {
        size_t nb, ne, ob, oe;
        int depth;
      };
      std::vector<Frame> stk;
      stk.reserve(64);
      stk.push_back({0, N, 0, M, 0});
      while (!stk.empty()) {
        const Frame f = stk.back();
        stk.pop_back();
        const size_t nn = f.ne - f.nb;
        const size_t no = f.oe - f.ob;
        if (nn == 0) continue;
        if (nn == 1 || no <= 1) {
          double mx = 0.0, my = 0.0;
          for (size_t k = f.ob; k < f.oe; ++k) {
            mx += static_cast<double>(old_cone_locs[old_ord[k]].x);
            my += static_cast<double>(old_cone_locs[old_ord[k]].y);
          }
          mx /= static_cast<double>(std::max<size_t>(1, no));
          my /= static_cast<double>(std::max<size_t>(1, no));
          for (size_t k = f.nb; k < f.ne; ++k) {
            spread_x[new_ord[k]] = mx;
            spread_y[new_ord[k]] = my;
          }
          continue;
        }
        int32_t xmin = old_cone_locs[old_ord[f.ob]].x, xmax = xmin;
        int32_t ymin = old_cone_locs[old_ord[f.ob]].y, ymax = ymin;
        for (size_t k = f.ob + 1; k < f.oe; ++k) {
          const auto pt = old_cone_locs[old_ord[k]];
          xmin = std::min(xmin, pt.x);
          xmax = std::max(xmax, pt.x);
          ymin = std::min(ymin, pt.y);
          ymax = std::max(ymax, pt.y);
        }
        const int64_t span_x = int64_t(xmax) - int64_t(xmin);
        const int64_t span_y = int64_t(ymax) - int64_t(ymin);
        const bool split_x = (span_x > span_y) || (span_x == span_y && (f.depth % 2 == 0));

        const size_t mid_o = f.ob + no / 2;
        const size_t prop_n = (nn * (mid_o - f.ob) + no / 2) / no;
        size_t mid_n = f.nb + std::clamp<size_t>(prop_n, 1, nn - 1);

        if (split_x) {
          std::nth_element(old_ord.begin() + static_cast<ptrdiff_t>(f.ob),
                           old_ord.begin() + static_cast<ptrdiff_t>(mid_o),
                           old_ord.begin() + static_cast<ptrdiff_t>(f.oe),
                           [&](size_t a, size_t b) {
                             if (old_cone_locs[a].x != old_cone_locs[b].x) {
                               return old_cone_locs[a].x < old_cone_locs[b].x;
                             }
                             return a < b;
                           });
          std::nth_element(new_ord.begin() + static_cast<ptrdiff_t>(f.nb),
                           new_ord.begin() + static_cast<ptrdiff_t>(mid_n),
                           new_ord.begin() + static_cast<ptrdiff_t>(f.ne),
                           [&](size_t a, size_t b) {
                             if (cur_x[a] != cur_x[b]) return cur_x[a] < cur_x[b];
                             return a < b;
                           });
        } else {
          std::nth_element(old_ord.begin() + static_cast<ptrdiff_t>(f.ob),
                           old_ord.begin() + static_cast<ptrdiff_t>(mid_o),
                           old_ord.begin() + static_cast<ptrdiff_t>(f.oe),
                           [&](size_t a, size_t b) {
                             if (old_cone_locs[a].y != old_cone_locs[b].y) {
                               return old_cone_locs[a].y < old_cone_locs[b].y;
                             }
                             return a < b;
                           });
          std::nth_element(new_ord.begin() + static_cast<ptrdiff_t>(f.nb),
                           new_ord.begin() + static_cast<ptrdiff_t>(mid_n),
                           new_ord.begin() + static_cast<ptrdiff_t>(f.ne),
                           [&](size_t a, size_t b) {
                             if (cur_y[a] != cur_y[b]) return cur_y[a] < cur_y[b];
                             return a < b;
                           });
        }
        if (b2b) {
          // Match the fraction of freed LEF area in each half, not gate count.
          double total = 0, left = 0, area = 0;
          for (size_t k = f.ob; k < f.oe; ++k) {
            const double a = std::max(1., released_areas[old_ord[k]]);
            total += a;
            if (k < mid_o) left += a;
          }
          for (size_t k = f.nb; k < f.ne; ++k) area += demand[new_ord[k]];
          const auto& axis = split_x ? cur_x : cur_y;
          std::sort(new_ord.begin() + f.nb, new_ord.begin() + f.ne, [&](size_t a, size_t b) {
            return axis[a] == axis[b] ? a < b : axis[a] < axis[b];
          });
          const double target = area * left / total;
          double assigned = 0;
          mid_n = f.nb;
          while (mid_n + 1 < f.ne) {
            const double next = demand[new_ord[mid_n]];
            if (mid_n > f.nb && assigned + 0.5 * next > target) break;
            assigned += next;
            ++mid_n;
          }
        }
        stk.push_back({mid_n, f.ne, mid_o, f.oe, f.depth + 1});
        stk.push_back({f.nb, mid_n, f.ob, mid_o, f.depth + 1});
      }
    };

    if (!b2b) {
      for (double anchor : {0.35, 0.60}) {
        runRecursiveSpread(x, y);
        x = spread_x;
        y = spread_y;
        solveAnchoredPcg(anchor, spread_x, spread_y, x, y, 40);
      }
    } else {
      // Per-axis B2B reweighting. A fixed pin uses index N and has no unknown.
      // Recompute extrema and the Jacobi diagonal from the last iterate.
      struct Pin { size_t id; double offset; double coord; };
      struct Edge { size_t i, j; double weight; };
      auto relax = [&](bool horizontal, double lambda, const std::vector<double>& anchor,
                       std::vector<double>& pos) {
        std::vector<Edge> edges;
        std::vector<double> rhs(N), diagonal(N), inverse(N);
        std::vector<Pin> pins;
        for (const auto& net : nets) {
          pins.clear();
          for (const auto& [id, ox, oy] : net.free_pins) {
            const double offset = horizontal ? ox : oy;
            pins.push_back({id, offset, pos[id] + offset});
          }
          for (const auto& p : net.fixed_pins) {
            const double loc = horizontal ? p.x : p.y;
            pins.push_back({N, loc, loc});
          }
          const auto [lo, hi] = std::minmax_element(pins.begin(), pins.end(),
              [](const Pin& a, const Pin& b) { return a.coord < b.coord; });
          auto connect = [&](const Pin& a, const Pin& b) {
            if (a.id == b.id) return;
            const double distance = std::max(double(row_h), std::abs(a.coord - b.coord));
            const double w = row_h / (distance * double(pins.size() - 1));
            if (a.id < N) {
              diagonal[a.id] += w;
              rhs[a.id] += w * (b.offset - a.offset);
            }
            if (b.id < N) {
              diagonal[b.id] += w;
              rhs[b.id] += w * (a.offset - b.offset);
            }
            if (a.id < N && b.id < N) edges.push_back({a.id, b.id, w});
          };
          connect(*lo, *hi);
          for (auto it = pins.begin(); it != pins.end(); ++it) {
            if (it == lo || it == hi) continue;
            connect(*lo, *it);
            connect(*it, *hi);
          }
        }
        for (size_t i = 0; i < N; ++i) {
          const double w = lambda * std::max(1e-3, diagonal[i]);
          diagonal[i] += w;
          rhs[i] += w * anchor[i];
          inverse[i] = 1.0 / diagonal[i];
        }
        auto multiply = [&](const std::vector<double>& v, std::vector<double>& out) {
          for (size_t i = 0; i < N; ++i) out[i] = diagonal[i] * v[i];
          for (const auto& e : edges) {
            out[e.i] -= e.weight * v[e.j];
            out[e.j] -= e.weight * v[e.i];
          }
        };
        auto trial = pos;
        double residual = 0;
        uint32_t iters = 0;
        if (solveAxis(multiply, inverse, rhs, trial, residual, iters)) {
          pos.swap(trial);
        } else {
          res.used_fallback = true;
          pos = anchor;
        }
        res.iterations += iters;
        return residual;
      };
      for (double lambda : {0.05, 0.10, 0.20, 0.40, 0.60, 0.80}) {
        runRecursiveSpread(x, y);
        res.rel_residual_x = relax(true, lambda, spread_x, x);
        res.rel_residual_y = relax(false, lambda, spread_y, y);
      }
      res.converged = res.rel_residual_x < tol && res.rel_residual_y < tol;
    }
  } else if (N >= 16 && boxer.core.valid()) {
    double min_x = x[0], max_x = x[0], min_y = y[0], max_y = y[0];
    for (size_t i = 1; i < N; ++i) {
      min_x = std::min(min_x, x[i]);
      max_x = std::max(max_x, x[i]);
      min_y = std::min(min_y, y[i]);
      max_y = std::max(max_y, y[i]);
    }
    const double pad_x = std::max(8.0 * row_h, 0.25 * (max_x - min_x));
    const double pad_y = std::max(8.0 * row_h, 0.25 * (max_y - min_y));
    const double bx0 = std::max(static_cast<double>(boxer.core.xl), min_x - pad_x);
    const double bx1 = std::min(static_cast<double>(boxer.core.xh), max_x + pad_x);
    const double by0 = std::max(static_cast<double>(boxer.core.yl), min_y - pad_y);
    const double by1 = std::min(static_cast<double>(boxer.core.yh), max_y + pad_y);
    const double bw_tot = std::max(1.0, bx1 - bx0);
    const double bh_tot = std::max(1.0, by1 - by0);
    const int gx = std::clamp<int>(static_cast<int>(std::sqrt(static_cast<double>(N) / 6.0)), 4, 24);
    const int gy = gx;
    const double bin_w = bw_tot / gx;
    const double bin_h = bh_tot / gy;
    const double bin_area = std::max(1.0, bin_w * bin_h);

    std::vector<double> base_area(static_cast<size_t>(gx * gy), 0.0);
    const uint32_t total_slots = design.numInstSlots();
    for (ieco::InstId id = 0; id < total_slots; ++id) {
      if (!design.isInstAlive(id) || free_idx.count(id)) continue;
      const auto mid = design.instMaster(id);
      if (!design.isMasterCore(mid) || design.isMasterBlock(mid)) continue;
      const auto loc = design.instLocation(id);
      if (loc.x < bx0 || loc.x > bx1 || loc.y < by0 || loc.y > by1) continue;
      const int ix = std::clamp<int>(static_cast<int>((loc.x - bx0) / bin_w), 0, gx - 1);
      const int iy = std::clamp<int>(static_cast<int>((loc.y - by0) / bin_h), 0, gy - 1);
      base_area[static_cast<size_t>(iy * gx + ix)] += static_cast<double>(design.masterSize(mid).area());
    }
    std::vector<double> cell_area(N, 0.0);
    for (size_t i = 0; i < N; ++i) {
      cell_area[i] = static_cast<double>(design.masterSize(design.instMaster(alive[i])).area());
    }
    const std::vector<double> pcg_x = x;
    const std::vector<double> pcg_y = y;

    for (int pass = 0; pass < 6; ++pass) {
      std::vector<double> dens = base_area;
      for (size_t i = 0; i < N; ++i) {
        const int ix = std::clamp<int>(static_cast<int>((x[i] - bx0) / bin_w), 0, gx - 1);
        const int iy = std::clamp<int>(static_cast<int>((y[i] - by0) / bin_h), 0, gy - 1);
        dens[static_cast<size_t>(iy * gx + ix)] += cell_area[i];
      }
      bool any_over = false;
      for (size_t i = 0; i < N; ++i) {
        const int ix = std::clamp<int>(static_cast<int>((x[i] - bx0) / bin_w), 0, gx - 1);
        const int iy = std::clamp<int>(static_cast<int>((y[i] - by0) / bin_h), 0, gy - 1);
        const double cur_u = dens[static_cast<size_t>(iy * gx + ix)] / bin_area;
        if (cur_u <= 0.82) continue;
        any_over = true;
        int best_nx = ix, best_ny = iy;
        double best_score = cur_u;
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            const int nx_i = ix + dx, ny_i = iy + dy;
            if (nx_i < 0 || nx_i >= gx || ny_i < 0 || ny_i >= gy) continue;
            const double nu = dens[static_cast<size_t>(ny_i * gx + nx_i)] / bin_area;
            const double cx_b = bx0 + (nx_i + 0.5) * bin_w;
            const double cy_b = by0 + (ny_i + 0.5) * bin_h;
            const double pull =
                0.02 * (std::abs(cx_b - pcg_x[i]) / bin_w + std::abs(cy_b - pcg_y[i]) / bin_h);
            if (nu + pull < best_score) {
              best_score = nu + pull;
              best_nx = nx_i;
              best_ny = ny_i;
            }
          }
        }
        if (best_nx != ix || best_ny != iy) {
          const double tx = bx0 + (best_nx + 0.5) * bin_w;
          const double ty = by0 + (best_ny + 0.5) * bin_h;
          x[i] = 0.55 * x[i] + 0.45 * tx;
          y[i] = 0.55 * y[i] + 0.45 * ty;
          dens[static_cast<size_t>(iy * gx + ix)] -= cell_area[i];
          dens[static_cast<size_t>(best_ny * gx + best_nx)] += cell_area[i];
        }
      }
      if (!any_over) break;
    }
  }

  std::unordered_map<int64_t, uint32_t> bucket_occ;
  bucket_occ.reserve(N * 2 + 16);

  for (size_t i = 0; i < N; ++i) {
    const ieco::InstId id = alive[i];
    const auto sz = design.masterSize(design.instMaster(id));
    ieco::PointDbu loc{static_cast<int32_t>(std::llround(x[i])),
                       static_cast<int32_t>(std::llround(y[i]))};
    loc = boxer.project(loc, sz.w, std::max(sz.h, row_h));

    const int64_t key =
        (static_cast<int64_t>(loc.x / site_w) << 32) ^ static_cast<uint32_t>(loc.y / row_h);
    const uint32_t occ = bucket_occ[key]++;
    if (occ > 0) {
      // Deterministic spiral offset to spread coincident pins without overlapping macros
      const int32_t ring = static_cast<int32_t>((occ + 3) / 4);
      const int32_t dir = static_cast<int32_t>((occ - 1) % 4);
      const int32_t dx = (dir == 0 ? 1 : (dir == 1 ? -1 : 0)) * ring * std::max(sz.w, site_w);
      const int32_t dy = (dir == 2 ? 1 : (dir == 3 ? -1 : 0)) * ring * row_h;
      loc = boxer.project({loc.x + dx, loc.y + dy}, sz.w, std::max(sz.h, row_h));
      ++res.coincident_spread_moves;
    }

    design.moveInst(id, loc, design.instOrient(id), ieco::PlacementStatus::kPlaced);
    if (boxer.overlapsAny(design.instBBox(id))) ++res.macro_overlaps_remaining;
  }
  return res;
}

// =============================================================================
// Public Symmetric Pre-MidSens Identity-Arm Verifier (Step B2)
// =============================================================================

MidplaceVerifierResult runMidplaceResynVerifier(ieco::EcoSession& session,
                                                analysis::ParasiticEstimator& parasitics,
                                                const analysis::TechDesignScale& scale,
                                                const MidplaceVerifierOptions& opts) {
  MidplaceVerifierResult res;
  res.shadow_mode = opts.shadow_mode;
  const auto t0 = Clock::now();

  auto& design = session.design();
  auto& timing = session.timing();
  if (!design.isAttached() || !timing.isAttached()) return res;
  res.ran = true;

  // Freeze checkpoint B invariants & fixed 64-endpoint cohort E_fixed
  parasitics.estimateAllPlacementRc();
  timing.updateIncremental();
  timing.ensureRequiredsReady();
  timing.rebuildAllDrvSets();
  const auto pre_det = timing.globalMetricsDetailed();
  const uint64_t orig_hash = design.computeStructureHash();
  const uint32_t orig_inst_slots = design.numInstSlots();
  const uint32_t orig_net_slots = design.numNetSlots();
  const uint64_t orig_idb_epoch = design.idbWriteEpoch();

  std::vector<ieco::PinId> fixed_eps;
  {
    const auto ends = timing.findPathEnds(ieco::CornerMode::kLate, opts.fixed_endpoint_count);
    std::unordered_set<ieco::PinId> seen;
    for (const auto& pe : ends) {
      if (pe.endpoint_pin != ieco::kInvalidId && design.isPinAlive(pe.endpoint_pin) &&
          seen.insert(pe.endpoint_pin).second) {
        fixed_eps.push_back(pe.endpoint_pin);
      }
    }
  }

  // Step B1: Macro Anchored Min-Cut Partitioning (+ optional whole-cone slot)
  res.partition_summary = partitionCriticalConesForMidplace(design, timing, opts.partition);
  if (res.partition_summary.partitions.empty()) {
    res.checkpoint_restore_exact = true;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    std::clog << "[iECO-MODB-SHADOW] eps=" << res.partition_summary.epsilon_ps
              << "ps eps_nodes=" << res.partition_summary.eps_graph_nodes
              << " attempted=" << res.partition_summary.clusters_attempted
              << " partitions=0 rej(gamma/bnds/noncvx/inf)=" << res.partition_summary.rejected_gamma
              << "/" << res.partition_summary.rejected_bounds << "/"
              << res.partition_summary.rejected_non_convex << "/"
              << res.partition_summary.rejected_infeasible_cut << " (" << res.elapsed_ms << "ms)"
              << std::endl;
    return res;
  }

  // Initialize Verifier-owned CPU-only FastEGR evaluator, macro obstacle projector & sizing table
  DesignViewFastEgrEvaluator egr_eval;
  const auto baseline_pins = timing.measuredEndpointPins();
  const bool valid_endpoints = pre_det.valid && pre_det.complete_requireds && pre_det.complete_drv &&
      !baseline_pins.setup.empty() && baseline_pins.setup.size() == pre_det.measured_setup_endpoints &&
      (!timing.hasDualCorner() || (!baseline_pins.hold.empty() &&
                                    baseline_pins.hold.size() == pre_det.measured_hold_endpoints));
  if (!valid_endpoints ||
      !egr_eval.init(design, opts.min_route_layer, opts.max_route_layer, opts.fast_egr_threads)) {
    res.identity_c0.l1_fail_detail = valid_endpoints ? "egr_init" : "endpoint_membership";
    res.checkpoint_restore_exact = design.computeStructureHash() == orig_hash &&
        design.idbWriteEpoch() == orig_idb_epoch;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    std::clog << "[iECO-MODB-ABORT] " << res.identity_c0.l1_fail_detail << std::endl;
    return res;
  }
  MacroObstacleBoxer boxer;
  boxer.build(design);
  CellCandidates cell_cands;
  cell_cands.build(design, timing, opts.respect_dont_use);

  // Build in-memory ABC genlib + native 2D NLDM BuiltSclLib (fastest LVT for mapping + full lib
  // for original cone baseline delay!) so Module B restores the full PR #600 `resyn2 + 2x SOP +
  // dch -f + SC_Lib (buffer -c; upsize)` balanced Pareto sweep behind the new physical verifier!
  abc_bridge::AbcLibraryOptions lib_opts;
  lib_opts.max_stack_depth = 3;
  lib_opts.forbid_complex_gates = true;
  lib_opts.exclude_delay_cells = true;
  lib_opts.respect_dont_use = opts.respect_dont_use;
  lib_opts.fastest_vt_only = true;
  if (opts.enable_wire_load) {
    lib_opts.wire_cap_ff = measureWireLoad(design, timing);
    if (lib_opts.wire_cap_ff.empty()) {
      res.identity_c0.l1_fail_detail = "wire_load_unavailable";
      res.checkpoint_restore_exact = design.computeStructureHash() == orig_hash;
      std::clog << "[iECO-MODB-ABORT] wire_load_unavailable" << std::endl;
      return res;
    }
  }
  const auto genlib = abc_bridge::buildGenlibFromIeco(design, timing, lib_opts);
  if (genlib.gate_count < 3) {
    res.checkpoint_restore_exact = true;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
  }
  const auto map_scl = abc_bridge::buildSclLibFromIeco(design, timing, lib_opts);
  abc_bridge::BuiltGenlib compact_genlib;
  abc_bridge::BuiltSclLib compact_scl;
  if (opts.enable_dual_library) {
    auto compact_opts = lib_opts;
    compact_opts.forbid_complex_gates = false;
    compact_opts.max_stack_depth = 0;
    compact_opts.max_inputs = 5;
    compact_genlib = abc_bridge::buildGenlibFromIeco(design, timing, compact_opts);
    compact_scl = abc_bridge::buildSclLibFromIeco(design, timing, compact_opts);
    std::clog << "[iECO-MODB-LIB] fast=" << map_scl.cell_count
              << " compact=" << compact_scl.cell_count << std::endl;
  }
  abc_bridge::AbcLibraryOptions extract_opts;
  extract_opts.max_stack_depth = 0;
  extract_opts.forbid_complex_gates = false;
  extract_opts.exclude_delay_cells = false;
  extract_opts.respect_dont_use = false;
  extract_opts.fastest_vt_only = false;
  extract_opts.wire_cap_ff = lib_opts.wire_cap_ff;
  const auto extract_scl = abc_bridge::buildSclLibFromIeco(design, timing, extract_opts);

  const double d_fo4 = std::max(5e-12, static_cast<double>(scale.d_fo4));
  const double and_gate_ps = std::clamp(0.75 * d_fo4 * 1e12, 4.0, 120.0);
  const auto core_box = design.coreBox().valid() ? design.coreBox() : design.dieBox();
  const double dbu_um = static_cast<double>(std::max(1, design.dbuPerMicron()));
  const double core_area_um2 =
      core_box.valid()
          ? (static_cast<double>(core_box.width()) * static_cast<double>(core_box.height())) /
                (dbu_um * dbu_um)
          : 0.0;
  const double existing_cell_area_um2 =
      analysis::computePlaceableUtilization(design) * core_area_um2;

  // Keep winning replay artifact if we will commit outside shadow mode
  struct ReplayPlan {
    size_t partition_idx = 0;
    ieco::MappedCone mapped_cone;
    std::string label;
  };
  std::vector<ReplayPlan> replay_plans;
  bool c0_valid_ok = false;

  // ALL speculative evaluations MUST run under ScopedSpeculativeNoPublish (Contract S2 / P0-B)!
  {
    ieco::DesignView::ScopedSpeculativeNoPublish spec_guard(design);

    // 1) Matched Identity Arm C_0 (identical HFN/RD/RC/STA/FastEGR domain on unmodified B)
    res.identity_c0.label = "identity-C0";
    res.identity_c0.partition_kind = "identity";
    {
      ieco::EcoTransaction tx_c0(design);
      evaluateSymmetricArmState(session, parasitics, scale, cell_cands, egr_eval, boxer, fixed_eps,
                                {}, baseline_pins, opts, res.identity_c0);
      parasitics.eraseNetsFrom(orig_net_slots);
      tx_c0.rollback();
    }
    timing.reconcileReclaimedSlots();
    parasitics.estimateAllPlacementRc();
    timing.updateIncremental();
    res.identity_c0.restore_verified =
        (design.computeStructureHash() == orig_hash && design.numInstSlots() == orig_inst_slots &&
         design.numNetSlots() == orig_net_slots && design.idbWriteEpoch() == orig_idb_epoch);
    c0_valid_ok = res.identity_c0.level1_integrity && res.identity_c0.restore_verified;

    // P0.5: Abort search immediately if Identity Arm C_0 failed integrity or restore!
    if (!c0_valid_ok) {
      std::clog << "[iECO-MODB-ABORT] invalid Identity Arm C0: l1="
                << (res.identity_c0.level1_integrity ? 1 : 0) << "("
                << res.identity_c0.l1_fail_detail << ") restore="
                << (res.identity_c0.restore_verified ? 1 : 0) << std::endl;
    }

    // 2) Evaluate Diverse Deep Pareto Candidate Arms C_j across emitted partitions
    uint32_t seq = 0;
    abc_bridge::DeepParetoGenOptions pgen_opts;
    pgen_opts.and_gate_delay_ps = and_gate_ps;
    pgen_opts.scl_relax_ratios = {0.06, 0.12, 0.22, 0.35};
    pgen_opts.include_min_delay = true;
    pgen_opts.include_area_only = true;
    pgen_opts.max_utilization = opts.max_utilization;
    pgen_opts.existing_cell_area_um2 = existing_cell_area_um2;
    pgen_opts.core_area_um2 = core_area_um2;
    pgen_opts.strip_internal_buffers = true;
    pgen_opts.max_post_map_gates = 0;
    pgen_opts.max_gate_expansion_ratio = 1.65;

    for (size_t pidx = 0; c0_valid_ok && pidx < res.partition_summary.partitions.size(); ++pidx) {
      const auto& part = res.partition_summary.partitions[pidx];
      const std::string pfx = "modb_c" + std::to_string(pidx) + "_" + std::to_string(++seq);
      abc::Abc_Ntk_t* golden_aig = nullptr;
      auto abc_cands = abc_bridge::generateAbcDeepParetoCandidates(
          design, timing, genlib, map_scl ? &map_scl : nullptr,
          extract_scl ? &extract_scl : nullptr, part.cone, pgen_opts, pfx, &golden_aig);
      // Same PI/PO manifest and pre-splice truth for both libraries. Keep a
      // single golden network and give each library one physical trial first.
      if (opts.enable_dual_library && compact_scl && compact_genlib.gate_count >= 3) {
        auto compact_opts = pgen_opts;
        compact_opts.recover_area = true;
        auto compact = abc_bridge::generateAbcDeepParetoCandidates(
            design, timing, compact_genlib, &compact_scl, extract_scl ? &extract_scl : nullptr,
            part.cone, compact_opts, pfx + "_compact", golden_aig ? nullptr : &golden_aig);
        for (auto& c : abc_cands) c.label = "fast/" + c.label;
        for (auto& c : compact) c.label = "compact/" + c.label;
        if (!compact.empty()) {
          auto pos = abc_cands.begin();
          if (!abc_cands.empty()) ++pos;
          abc_cands.insert(pos, std::move(compact.front()));
          for (size_t i = 1; i < compact.size(); ++i) abc_cands.push_back(std::move(compact[i]));
        }
      }
      struct GoldenGuard {
        abc::Abc_Ntk_t*& ptr;
        ~GoldenGuard() {
          if (ptr) {
            std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
            abc_bridge::deleteAbcNtkLocked(ptr);
          }
        }
      } gguard{golden_aig};

      if (abc_cands.empty() || !golden_aig) continue;

      // Capture exact pre-splice Coarse-GP coordinates of deleted cone BEFORE replaceCone
      // so SimPL recursive 2D quantile spreading matches Coarse GP's 0-overflow footprint!
      std::vector<ieco::PointDbu> old_cone_locs;
      std::vector<double> released_areas;
      old_cone_locs.reserve(part.cone.cone_insts.size());
      for (ieco::InstId oid : part.cone.cone_insts) {
        if (!design.isInstAlive(oid)) continue;
        old_cone_locs.push_back(design.instLocation(oid));
        if (opts.enable_b2b) released_areas.push_back(design.masterSize(design.instMaster(oid)).area());
      }

      const size_t k_mat =
          std::min<size_t>(abc_cands.size(), std::max<uint32_t>(1u, opts.max_materialized_candidates));
      for (size_t ci = 0; ci < k_mat; ++ci) {
        const auto& ac = abc_cands[ci];
        MidplaceCandidateVerdict v;
        v.label = ac.label;
        v.partition_kind = part.kind;
        v.cluster_index = part.cluster_index;
        v.orig_gates = part.num_gates;
        v.mapped_gates = (ac.retained_gate_count > 0) ? ac.retained_gate_count : ac.mapped_gate_count;
        v.num_pi = part.num_pi;
        v.num_po = part.num_po;
        v.gamma = part.gamma;
        v.est_scl_gain_pct = ac.est_delay_gain_pct;
        v.cec_pre_ok = true;  // verified by disposable-duplicate CEC inside generateAbcDeepParetoCandidates

        {
          ieco::EcoTransaction tx(design);
          const auto edit = design.replaceCone(part.cone.cone_insts, ac.mapped_cone);
          if (edit.ok) {
            std::vector<ieco::InstId> live_created = edit.created_insts;
            stripRemovableInternalBuffers(design, timing, part.cone.pi_nets, part.cone.po_nets,
                                          live_created);
            if (ac.retained_gate_count && ac.retained_gate_count != live_created.size()) {
              std::clog << "[iECO-MODB-RETENTION] predicted=" << ac.retained_gate_count
                        << " live=" << live_created.size() << std::endl;
            }
            v.mapped_gates = static_cast<uint32_t>(live_created.size());
            // Strict Step 4: Post-Splice LIVE DesignView CEC BEFORE placement/HFN!
            {
              std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
              v.cec_post_ok = abc_bridge::verifyLiveSubcircuitEquivalenceLocked(
                  design, timing, part.cone.pi_nets, part.cone.po_nets, live_created, golden_aig,
                  nullptr);
            }
            if (v.cec_post_ok) {
              // Step 5-6: Virtual-center star PCG + SimPL 2D spreading onto old_cone_locs + macro-safe projection
              const auto pcg = placeSplicedConeVirtualCenterPcg(
                  design, live_created, part.cone.centroid_dbu, /*max_iters=*/80, /*tol=*/1e-3,
                  old_cone_locs, released_areas);
              v.pcg_converged = pcg.converged;
              v.pcg_used_fallback = pcg.used_fallback;
              // Step 7-10: Identical symmetric HFN/RD + wire-aware sizing + dual-corner RC + OpenSTA + FastEGR
              evaluateSymmetricArmState(session, parasitics, scale, cell_cands, egr_eval, boxer,
                                        fixed_eps, live_created, baseline_pins,
                                        opts, v);
            }
          }
          parasitics.eraseNetsFrom(orig_net_slots);
          tx.rollback();
        }
        timing.reconcileReclaimedSlots();
        parasitics.estimateAllPlacementRc();
        timing.updateIncremental();

        v.restore_verified =
            (design.computeStructureHash() == orig_hash && design.numInstSlots() == orig_inst_slots &&
             design.numNetSlots() == orig_net_slots && design.idbWriteEpoch() == orig_idb_epoch);
        scoreCandidateAgainstIdentity(res.identity_c0, opts, timing.hasDualCorner(), v);

        const int cand_idx = static_cast<int>(res.candidates.size());
        res.candidates.push_back(v);
        replay_plans.push_back({pidx, ac.mapped_cone, ac.label});

        if (v.level4_win) {
          if (res.winner_index < 0 ||
              candidateBeats(v, res.candidates[static_cast<size_t>(res.winner_index)])) {
            res.winner_index = cand_idx;
          }
        }
      }
    }
  }  // End ScopedSpeculativeNoPublish

  // Verify exact post-speculation checkpoint restoration (< 1 ps & exact hash + zero iDB leak!)
  parasitics.estimateAllPlacementRc();
  timing.updateIncremental();
  const auto post_restore = timing.globalMetricsDetailed();
  res.baseline_restore_wns_err_ps =
      std::abs(static_cast<double>(post_restore.metrics.setup_wns) -
               static_cast<double>(pre_det.metrics.setup_wns)) *
      1e12;
  const auto restored_pins = timing.measuredEndpointPins();
  res.checkpoint_restore_exact =
      (restored_pins.setup == baseline_pins.setup &&
       (!timing.hasDualCorner() || restored_pins.hold == baseline_pins.hold) &&
       design.computeStructureHash() == orig_hash && design.numInstSlots() == orig_inst_slots &&
       design.numNetSlots() == orig_net_slots && design.idbWriteEpoch() == orig_idb_epoch &&
       res.baseline_restore_wns_err_ps < 1.0);

  // Structured Shadow / Qualification Telemetry Log (includes L1 bitmask & overlap breakdown!)
  std::clog << "[iECO-MODB-SHADOW] mode=" << (opts.shadow_mode ? "shadow" : "commit")
            << " eps=" << std::fixed << std::setprecision(1) << res.partition_summary.epsilon_ps
            << "ps parts=" << res.partition_summary.partitions.size()
            << " b2b=" << opts.enable_b2b << " cands=" << res.candidates.size()
            << " restore_ok=" << (res.checkpoint_restore_exact ? 1 : 0)
            << " restore_err=" << std::setprecision(3) << res.baseline_restore_wns_err_ps << "ps"
            << " | C0: l1=" << (res.identity_c0.level1_integrity ? 1 : 0)
            << "(ovl=" << res.identity_c0.macro_overlaps
            << ",eps=" << res.identity_c0.measured_setup_endpoints << "/"
            << res.identity_c0.measured_hold_endpoints << ")"
            << " wns=" << std::setprecision(1) << (res.identity_c0.setup_wns_s * 1e12f)
            << "ps tns=" << (res.identity_c0.setup_tns_s * 1e12f) << "ps drv="
            << res.identity_c0.slew_vios << "/" << res.identity_c0.cap_vios << "/"
            << res.identity_c0.fanout_vios << " egr_top1(H/V)=" << std::setprecision(3)
            << res.identity_c0.egr.h_top1pct << "/" << res.identity_c0.egr.v_top1pct
            << " ovfl(H/V)=" << std::setprecision(1) << res.identity_c0.egr.h_total_overflow << "/"
            << res.identity_c0.egr.v_total_overflow << " hpwl=" << std::setprecision(0)
            << res.identity_c0.egr.total_hpwl_um << "um path=" << res.identity_c0.worst_path_stages
            << "st(" << res.identity_c0.worst_path_cell_ps << "+"
            << res.identity_c0.worst_path_wire_ps << "ps) pins=" << res.identity_c0.egr.total_signal_pins
            << " util=" << std::setprecision(1) << (res.identity_c0.util * 100.0) << "%" << std::endl;

  for (size_t i = 0; i < res.candidates.size(); ++i) {
    const auto& c = res.candidates[i];
    std::clog << "  [MODB-CAND " << i << "] " << c.partition_kind << "/" << c.label
              << " N=" << c.orig_gates << "->" << c.mapped_gates << " PI/PO=" << c.num_pi << "/"
              << c.num_po << " gamma=" << std::setprecision(3) << c.gamma
              << " scl_g=" << std::setprecision(1) << c.est_scl_gain_pct << "%"
              << " cec=" << (c.cec_pre_ok ? 1 : 0) << "/" << (c.cec_post_ok ? 1 : 0)
              << " pcg=" << (c.pcg_converged ? 1 : 0) << (c.pcg_used_fallback ? "(fb)" : "")
              << " ovl=" << c.new_inst_macro_overlaps << "/" << c.macro_overlaps
              << " wns=" << (c.setup_wns_s * 1e12f) << "ps tns=" << (c.setup_tns_s * 1e12f)
              << "ps path=" << c.worst_path_stages << "st(" << std::setprecision(0)
              << c.worst_path_cell_ps << "+" << c.worst_path_wire_ps << "ps) drv=" << c.slew_vios
              << "/" << c.cap_vios << "/" << c.fanout_vios
              << " egr_top1(H/V)=" << std::setprecision(3) << c.egr.h_top1pct << "/"
              << c.egr.v_top1pct << " ovfl(H/V)=" << std::setprecision(1)
              << c.egr.h_total_overflow << "/" << c.egr.v_total_overflow
              << " hpwl=" << std::setprecision(0) << c.egr.total_hpwl_um
              << "um pins=" << c.egr.total_signal_pins << " util=" << std::setprecision(1)
              << (c.util * 100.0) << "% verdict=" << c.reject_reason
              << (static_cast<int>(i) == res.winner_index ? " [WINNER]" : "") << std::endl;
  }

  // Deterministic Single-Commit Winner Replay (P0.4 exact parity with scored arm!):
  // Runs IDENTICAL splice -> strip -> live CEC -> PCG+spread -> symmetric HFN+RD -> RC+STA+FastEGR
  // and verifies L1..L4 + <2ps WNS parity against the scored winner BEFORE committing!
  if (!opts.shadow_mode && c0_valid_ok && res.winner_index >= 0 && res.checkpoint_restore_exact) {
    const auto& wp = replay_plans[static_cast<size_t>(res.winner_index)];
    const auto& scored_w = res.candidates[static_cast<size_t>(res.winner_index)];
    const auto& part = res.partition_summary.partitions[wp.partition_idx];

    abc::Abc_Ntk_t* golden_replay = nullptr;
    {
      std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
      abc_bridge::ensureAbcStarted();
      golden_replay = abc_bridge::extractConeToAbcAigLocked(design, timing, part.cone);
    }
    struct ReplayGuard {
      abc::Abc_Ntk_t*& ptr;
      ~ReplayGuard() {
        if (ptr) {
          std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
          abc_bridge::deleteAbcNtkLocked(ptr);
        }
      }
    } rguard{golden_replay};

    if (golden_replay) {
      std::vector<ieco::PointDbu> replay_old_locs;
      std::vector<double> released_areas;
      replay_old_locs.reserve(part.cone.cone_insts.size());
      for (ieco::InstId oid : part.cone.cone_insts) {
        if (!design.isInstAlive(oid)) continue;
        replay_old_locs.push_back(design.instLocation(oid));
        if (opts.enable_b2b) released_areas.push_back(design.masterSize(design.instMaster(oid)).area());
      }
      ieco::EcoTransaction commit_tx(design);
      const auto edit = design.replaceCone(part.cone.cone_insts, wp.mapped_cone);
      bool ok = edit.ok;
      std::vector<ieco::InstId> live_created = edit.created_insts;
      MidplaceCandidateVerdict rv;
      rv.label = wp.label;
      rv.cec_pre_ok = true;
      rv.restore_verified = true;  // live commit (not rolled back)
      if (ok) {
        stripRemovableInternalBuffers(design, timing, part.cone.pi_nets, part.cone.po_nets,
                                      live_created);
        std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
        rv.cec_post_ok = abc_bridge::verifyLiveSubcircuitEquivalenceLocked(
            design, timing, part.cone.pi_nets, part.cone.po_nets, live_created, golden_replay,
            nullptr);
        ok = rv.cec_post_ok;
      }
      if (ok) {
        const auto pcg = placeSplicedConeVirtualCenterPcg(
            design, live_created, part.cone.centroid_dbu, /*max_iters=*/80, /*tol=*/1e-3,
            replay_old_locs, released_areas);
        rv.pcg_converged = pcg.converged;
        rv.pcg_used_fallback = pcg.used_fallback;
        evaluateSymmetricArmState(session, parasitics, scale, cell_cands, egr_eval, boxer,
                                  fixed_eps, live_created, baseline_pins, opts, rv);
        scoreCandidateAgainstIdentity(res.identity_c0, opts, timing.hasDualCorner(), rv);
        const double replay_wns_diff_ps =
            std::abs(static_cast<double>(rv.setup_wns_s) -
                     static_cast<double>(scored_w.setup_wns_s)) *
            1e12;
        if (rv.level4_win && replay_wns_diff_ps < 2.0) {
          commit_tx.commit();
          res.winner_committed = true;
          res.replay_verified = true;
          std::clog << "[iECO-MODB-COMMIT] winner=" << wp.label << " replay_diff="
                    << std::setprecision(3) << replay_wns_diff_ps << "ps wns="
                    << std::setprecision(1) << (res.identity_c0.setup_wns_s * 1e12f) << "->"
                    << (rv.setup_wns_s * 1e12f) << "ps tns="
                    << (res.identity_c0.setup_tns_s * 1e12f) << "->" << (rv.setup_tns_s * 1e12f)
                    << "ps" << std::endl;
        } else {
          std::clog << "[iECO-MODB-REPLAY-REJECT] winner=" << wp.label << " verdict="
                    << rv.reject_reason << " replay_diff=" << std::setprecision(3)
                    << replay_wns_diff_ps << "ps" << std::endl;
        }
      }
      if (!res.winner_committed) {
        parasitics.eraseNetsFrom(orig_net_slots);
        commit_tx.rollback();
        timing.reconcileReclaimedSlots();
        parasitics.estimateAllPlacementRc();
        timing.updateIncremental();
      }
    }
  }

  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

}  // namespace ecc_placeopt::opt
