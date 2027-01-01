// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/repair/repair_hold.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/repair/analytical_sizer.hpp"
#include "ecc_placeopt/opt/repair/clock_protection.hpp"
#include "ieco/eco_transaction.hpp"

namespace ecc_placeopt::opt {

namespace detail {

float holdCushionRawSetupFloor(float base_floor_s, float raw_setup_wns_s,
                               bool is_cushion_only, float extra_margin_s, float setup_allowance_s) {
  if (!is_cushion_only || !std::isfinite(raw_setup_wns_s) || raw_setup_wns_s <= 0.0f) {
    return base_floor_s;
  }
  const float guarded_wns = setup_allowance_s >= 0.0f
                                ? std::max(0.0f, raw_setup_wns_s - setup_allowance_s)
                                : std::min(raw_setup_wns_s, 15.0e-12f);
  return std::max(base_floor_s, guarded_wns + std::max(0.0f, extra_margin_s));
}

}  // namespace detail

namespace {

// A representative net driver is insufficient for deciding whether a split is safe.
bool isSafeHoldBufferNet(const ieco::DesignView& dv, const ieco::TimingView& tv,
                         ieco::NetId nid, ieco::PinId* out_drv = nullptr) {
  if (nid == ieco::kInvalidId || !dv.isNetAlive(nid) || dv.isClockNet(nid) ||
      tv.isClockNet(nid)) {
    return false;
  }
  ieco::PinId drv = ieco::kInvalidId;
  for (ieco::PinId p : dv.netPins(nid)) {
    if (!dv.isPinAlive(p)) continue;
    const auto dir = dv.pinDir(p);
    if (dir == ieco::PinDir::kInout || tv.isPinThreeState(p)) return false;
    const bool is_drv = dv.pinIsIoPort(p) ? dir == ieco::PinDir::kInput
                                         : dir == ieco::PinDir::kOutput;
    if (!is_drv) continue;
    if (drv != ieco::kInvalidId) return false;
    drv = p;
  }
  if (drv == ieco::kInvalidId) return false;
  if (out_drv) *out_drv = drv;
  return true;
}

bool isSafeHoldBufferSink(const ieco::DesignView& dv, const ieco::TimingView& tv,
                          ieco::NetId nid, ieco::PinId pin) {
  if (pin == ieco::kInvalidId || !dv.isPinAlive(pin) || dv.pinNet(pin) != nid) return false;
  const auto dir = dv.pinDir(pin);
  if (dir == ieco::PinDir::kInout || tv.isPinThreeState(pin) || tv.isClockPin(pin)) return false;
  return dv.pinIsIoPort(pin) ? dir == ieco::PinDir::kOutput : dir == ieco::PinDir::kInput;
}

struct BufferChar {
  ieco::MasterId mid = ieco::kInvalidId;
  std::string in_term;
  std::string out_term;
  float early_delay_s = 0.0f;
  float late_delay_s = 0.0f;
  float loaded_late_delay_s = 0.0f;  // late delay at 6 * C_in load
  float in_cap_f = 0.0f;
  float max_cap_f = std::numeric_limits<float>::infinity();
  float drive_res_ohm = 0.0f;
  double leakage_w = 0.0;
  double area_dbu2 = 0.0;
  int32_t width_dbu = 0;
  bool is_delay_cell = false;
};

bool characterizeBuffer(const ieco::DesignView& design, const ieco::TimingView& timing,
                        ieco::MasterId mid, const analysis::TechDesignScale& scale,
                        BufferChar& out) {
  out = BufferChar{};
  out.mid = mid;
  const auto sz = design.masterSize(mid);
  out.width_dbu = sz.w;
  out.area_dbu2 = static_cast<double>(sz.area());
  if (out.width_dbu <= 0 || out.area_dbu2 <= 0.0) return false;

  const auto terms = design.masterTermNames(mid);
  for (const auto& t : terms) {
    if (!timing.masterOutputFunction(mid, t).empty()) {
      out.out_term = t;
      break;
    }
  }
  if (out.out_term.empty()) return false;

  const float typ_load = std::max(scale.c_buf_typ * 2.0f, 4e-15f);
  const float in_slew = std::max(scale.slew_typ, 15e-12f);
  for (const auto& t : terms) {
    if (t == out.out_term) continue;
    const auto p = timing.predictCellArc(mid, t, out.out_term, typ_load, in_slew,
                                         ieco::CornerMode::kEarly, ieco::RiseFall::kRise);
    if (p.valid) {
      out.in_term = t;
      break;
    }
  }
  if (out.in_term.empty()) return false;

  const float cin_r =
      timing.masterPinCap(mid, out.in_term, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
  const float cin_f =
      timing.masterPinCap(mid, out.in_term, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
  float cin = 0.0f;
  if (std::isfinite(cin_r) && cin_r > 0.0f) cin = std::max(cin, cin_r);
  if (std::isfinite(cin_f) && cin_f > 0.0f) cin = std::max(cin, cin_f);
  out.in_cap_f = (cin > 0.0f) ? cin : std::max(scale.c_buf_typ, 2e-15f);

  const float mc = timing.masterMaxCap(mid);
  if (std::isfinite(mc) && mc > 0.0f) out.max_cap_f = mc;

  const float r_drv = timing.masterDriveResistance(mid, ieco::CornerMode::kLate);
  if (std::isfinite(r_drv) && r_drv > 0.0f) out.drive_res_ohm = r_drv;

  const double lk = timing.cellLeakagePowerW(mid);
  if (std::isfinite(lk) && lk > 0.0) out.leakage_w = lk;
  out.is_delay_cell = analysis::isDelayCellName(design.masterName(mid));

  // Early delay (minimum of rise/fall at typical load)
  const auto er = timing.predictCellArc(mid, out.in_term, out.out_term, typ_load, in_slew,
                                        ieco::CornerMode::kEarly, ieco::RiseFall::kRise);
  const auto ef = timing.predictCellArc(mid, out.in_term, out.out_term, typ_load, in_slew,
                                        ieco::CornerMode::kEarly, ieco::RiseFall::kFall);
  float ed = std::numeric_limits<float>::infinity();
  if (er.valid && std::isfinite(er.delay_s) && er.delay_s > 0.0f) ed = std::min(ed, er.delay_s);
  if (ef.valid && std::isfinite(ef.delay_s) && ef.delay_s > 0.0f) ed = std::min(ed, ef.delay_s);
  if (!std::isfinite(ed) || ed <= 0.0f) return false;
  out.early_delay_s = ed;

  // Late delay at typical load (maximum of rise/fall)
  const auto lr = timing.predictCellArc(mid, out.in_term, out.out_term, typ_load, in_slew,
                                        ieco::CornerMode::kLate, ieco::RiseFall::kRise);
  const auto lf = timing.predictCellArc(mid, out.in_term, out.out_term, typ_load, in_slew,
                                        ieco::CornerMode::kLate, ieco::RiseFall::kFall);
  float ld = 0.0f;
  if (lr.valid && std::isfinite(lr.delay_s) && lr.delay_s > 0.0f) ld = std::max(ld, lr.delay_s);
  if (lf.valid && std::isfinite(lf.delay_s) && lf.delay_s > 0.0f) ld = std::max(ld, lf.delay_s);
  out.late_delay_s = (ld > 0.0f) ? ld : ed;

  // Loaded late delay at 6 * typical buffer C_in so stronger-drive same-width cells
  // (e.g. BUFX1P4) strictly beat ultra-weak minimum-drive cells (e.g. BUFX0P5)!
  const float loaded_c = std::max(6.0f * std::max(scale.c_buf_typ, 2e-15f), 6.0f * out.in_cap_f);
  const auto llr = timing.predictCellArc(mid, out.in_term, out.out_term, loaded_c, in_slew,
                                         ieco::CornerMode::kLate, ieco::RiseFall::kRise);
  const auto llf = timing.predictCellArc(mid, out.in_term, out.out_term, loaded_c, in_slew,
                                         ieco::CornerMode::kLate, ieco::RiseFall::kFall);
  float lld = 0.0f;
  if (llr.valid && std::isfinite(llr.delay_s) && llr.delay_s > 0.0f) lld = std::max(lld, llr.delay_s);
  if (llf.valid && std::isfinite(llf.delay_s) && llf.delay_s > 0.0f) lld = std::max(lld, llf.delay_s);
  if (lld <= 0.0f) {
    lld = out.late_delay_s + out.drive_res_ohm * loaded_c;
  }
  out.loaded_late_delay_s = lld;
  return true;
}

float evalBufferDelayForLoad(const ieco::TimingView& timing, const BufferChar& bc, float load_c_f,
                             float in_slew_s, ieco::CornerMode corner) {
  const float eff_load = std::max(load_c_f, 1e-15f);
  const float eff_slew = std::max(in_slew_s, 10e-12f);
  const auto pr = timing.predictCellArc(bc.mid, bc.in_term, bc.out_term, eff_load, eff_slew, corner,
                                        ieco::RiseFall::kRise);
  const auto pf = timing.predictCellArc(bc.mid, bc.in_term, bc.out_term, eff_load, eff_slew, corner,
                                        ieco::RiseFall::kFall);
  if (corner == ieco::CornerMode::kEarly) {
    float d = std::numeric_limits<float>::infinity();
    if (pr.valid && std::isfinite(pr.delay_s) && pr.delay_s > 0.0f) d = std::min(d, pr.delay_s);
    if (pf.valid && std::isfinite(pf.delay_s) && pf.delay_s > 0.0f) d = std::min(d, pf.delay_s);
    return std::isfinite(d) ? d : bc.early_delay_s;
  }
  float d = 0.0f;
  if (pr.valid && std::isfinite(pr.delay_s) && pr.delay_s > 0.0f) d = std::max(d, pr.delay_s);
  if (pf.valid && std::isfinite(pf.delay_s) && pf.delay_s > 0.0f) d = std::max(d, pf.delay_s);
  return (d > 0.0f) ? d : bc.late_delay_s;
}

double computeCoreUtilization(const ieco::DesignView& design) {
  return analysis::computePlaceableUtilization(design);
}

int64_t computeNetHpwlDbu(const ieco::DesignView& dv, ieco::NetId nid) {
  if (!dv.isNetAlive(nid)) return 0;
  const auto pins = dv.netPins(nid);
  if (pins.size() < 2) return 0;
  int32_t min_x = std::numeric_limits<int32_t>::max();
  int32_t max_x = std::numeric_limits<int32_t>::min();
  int32_t min_y = std::numeric_limits<int32_t>::max();
  int32_t max_y = std::numeric_limits<int32_t>::min();
  for (ieco::PinId p : pins) {
    if (!dv.isPinAlive(p)) continue;
    const auto loc = dv.pinLocation(p);
    min_x = std::min(min_x, loc.x);
    max_x = std::max(max_x, loc.x);
    min_y = std::min(min_y, loc.y);
    max_y = std::max(max_y, loc.y);
  }
  if (min_x > max_x) return 0;
  return (static_cast<int64_t>(max_x) - static_cast<int64_t>(min_x)) +
         (static_cast<int64_t>(max_y) - static_cast<int64_t>(min_y));
}

bool rebindSinglePinInRcTree(ieco::NetRcTree& tree, ieco::PinId old_pin, ieco::PinId new_pin) {
  bool found = false;
  for (ieco::PinId& np : tree.node_pins) {
    if (np == old_pin) {
      np = new_pin;
      found = true;
    }
  }
  return found;
}

bool isClockCombHoldSkip(const ieco::DesignView& dv, const ieco::TimingView& tv,
                         ieco::InstId inst) {
  const std::string_view iname = dv.instName(inst);
  if (iname.rfind("cts_flow_", 0) == 0 || iname.rfind("uskew_", 0) == 0) return true;
  return detail::isProtectedClockComb(dv, tv, inst);
}

float computeEndpointClockSkewBoost(
    const ieco::DesignView& dv, const ieco::TimingView& tv, ieco::PinId ep,
    std::unordered_map<ieco::InstId, std::pair<float, float>>& clk_arr_cache,
    float max_boost_s) {
  if (!tv.isPropagatedClock() || max_boost_s <= 0.0f || !dv.isPinAlive(ep) ||
      dv.pinIsIoPort(ep)) {
    return 0.0f;
  }
  const ieco::InstId cap_inst = dv.pinInst(ep);
  if (cap_inst == ieco::kInvalidId || !dv.isInstAlive(cap_inst) ||
      !dv.isInstSequential(cap_inst)) {
    return 0.0f;
  }
  auto getSeqClockArrivals = [&](ieco::InstId inst) -> std::pair<float, float> {
    auto it = clk_arr_cache.find(inst);
    if (it != clk_arr_cache.end()) return it->second;
    float e_arr = std::numeric_limits<float>::infinity();
    float l_arr = -std::numeric_limits<float>::infinity();
    for (ieco::PinId p : dv.instPins(inst)) {
      if (!dv.isPinAlive(p) || !tv.isClockPin(p)) continue;
      const float er = tv.pinArrival(p, ieco::CornerMode::kEarly, ieco::RiseFall::kRise);
      const float ef = tv.pinArrival(p, ieco::CornerMode::kEarly, ieco::RiseFall::kFall);
      if (std::isfinite(er)) e_arr = std::min(e_arr, er);
      if (std::isfinite(ef)) e_arr = std::min(e_arr, ef);
      if (tv.hasDualCorner()) {
        const float lr = tv.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        const float lf = tv.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
        if (std::isfinite(lr)) l_arr = std::max(l_arr, lr);
        if (std::isfinite(lf)) l_arr = std::max(l_arr, lf);
      }
    }
    if (!std::isfinite(e_arr)) e_arr = std::numeric_limits<float>::quiet_NaN();
    if (!std::isfinite(l_arr)) l_arr = std::numeric_limits<float>::quiet_NaN();
    const std::pair<float, float> val{e_arr, l_arr};
    clk_arr_cache.emplace(inst, val);
    return val;
  };
  const auto [cap_e, cap_l] = getSeqClockArrivals(cap_inst);
  if (!std::isfinite(cap_e)) return 0.0f;
  const uint32_t ep_dom = tv.pinClockDomainId(ep, ieco::CornerMode::kEarly);

  ieco::PinId cur = ep;
  ieco::InstId launch_inst = ieco::kInvalidId;
  for (int hop = 0; hop < 4; ++hop) {
    const ieco::NetId n = dv.pinNet(cur);
    if (n == ieco::kInvalidId || !dv.isNetAlive(n) || dv.isClockNet(n) || tv.isClockNet(n)) {
      break;
    }
    const ieco::PinId drv = dv.netDriverPin(n);
    if (drv == ieco::kInvalidId || !dv.isPinAlive(drv) || dv.pinIsIoPort(drv)) break;
    const ieco::InstId di = dv.pinInst(drv);
    if (di == ieco::kInvalidId || !dv.isInstAlive(di)) break;
    if (dv.isInstSequential(di)) {
      launch_inst = di;
      break;
    }
    ieco::PinId best_in = ieco::kInvalidId;
    float best_in_slk = std::numeric_limits<float>::infinity();
    for (ieco::PinId ip : dv.instPins(di)) {
      if (!dv.isPinAlive(ip) || dv.pinDir(ip) != ieco::PinDir::kInput || tv.isClockPin(ip)) {
        continue;
      }
      const float slk = tv.pinWorstSlack(ip, ieco::CornerMode::kEarly);
      if (std::isfinite(slk) && slk < best_in_slk) {
        best_in_slk = slk;
        best_in = ip;
      }
    }
    if (best_in == ieco::kInvalidId) break;
    cur = best_in;
  }
  if (launch_inst == ieco::kInvalidId || launch_inst == cap_inst) return 0.0f;
  if (ep_dom != 0u) {
    for (ieco::PinId lp : dv.instPins(launch_inst)) {
      if (dv.isPinAlive(lp) && tv.isClockPin(lp)) {
        const uint32_t ldom = tv.pinClockDomainId(lp, ieco::CornerMode::kEarly);
        if (ldom != 0u && ldom != ep_dom) return 0.0f;
        break;
      }
    }
  }
  const auto [lau_e, lau_l] = getSeqClockArrivals(launch_inst);
  return detail::computeClockSkewHoldBoostS(lau_e, cap_e, lau_l, cap_l, max_boost_s);
}

}  // namespace

// Unified Zero-Area / Area-Shrinking Hold Closure:
// Exhausts strictly non-widening slower-VT (LVT->RVT->HVT) AND area-shrinking drive downsizes
// (e.g. X4/X3/X2 -> X1/X0P5) across BOTH combinational gates AND sequential launch FFs on
// hold-violating paths BEFORE inserting any delay buffers! Zero overlap risk, negative/zero area
// impact, and directly fixes direct shift-register hops (e.g. DFFQ_X3_LVT -> DFFQ_X0P5_HVT).
// When `opts.enable_zone23_tradeoff` is enabled on residual negative hold (`< -1ps`), also allows
// strictly same-width slower-VT swaps on non-WNS-critical negative-setup paths (0.0ps WNS loss,
// bounded TNS spend) so overclocked PR paths close hold with ZERO buffers!
ZeroAreaHoldResult runZeroAreaHoldClosure(ieco::EcoSession& session,
                                          analysis::ParasiticEstimator& parasitics,
                                          const analysis::TechDesignScale& scale,
                                          legalizer::IncrementalAbacus* abacus,
                                          const RepairHoldOptions& opts) {
  ZeroAreaHoldResult res;
  auto& dv = session.design();
  auto& tv = parasitics.timing();
  if (!dv.isAttached() || !tv.isAttached()) return res;
  if (&tv != &session.timing()) return res;  // Separate test-mode STA context: skip LocalConeEvaluator.

  tv.updateIncremental();
  const auto m0_det = tv.globalMetricsDetailed();
  const auto& m0 = m0_det.metrics;
  res.hold_wns_before_s = m0.hold_wns;
  res.hold_wns_after_s = m0.hold_wns;
  const float target_h = std::max(0.0f, opts.hold_margin_s);
  const float raw_h0 =
      std::isfinite(m0_det.raw_hold_wns) ? m0_det.raw_hold_wns : m0.hold_wns;

  auto& routing = session.routing();
  struct RouteCheckpoint {
    ieco::RoutingView& routing;
    ieco::RouteSnapshot routes;
    std::vector<ieco::NetId> dirty;
    std::vector<analysis::SavedNetRc> original_rcs;
    std::vector<ieco::NetId> uncached_nets;
    std::unordered_set<ieco::NetId> saved;

    explicit RouteCheckpoint(ieco::RoutingView& rv, uint32_t slots) : routing(rv), dirty(rv.dirtyNets()) {
      // ExactEgr journals changes lazily. Other routers can reroute any overflow net.
      std::vector<ieco::NetId> nets;
      if (!rv.isUsingExactEgr()) {
        // Restoring an empty route clears timing parasitics, including placement/SPEF RC.
        for (ieco::NetId net = 0; net < slots; ++net) {
          if (rv.netRouteTree(net).valid() || std::binary_search(dirty.begin(), dirty.end(), net)) {
            nets.push_back(net);
          }
        }
      }
      routes = rv.snapshotRoutes(nets);
    }
    ~RouteCheckpoint() { routing.releaseSnapshot(routes); }
  };
  using Trial = analysis::LocalConeEvaluator::TrialScope;
  auto saveRc = [&](RouteCheckpoint& snap, ieco::NetId net, const Trial* trial = nullptr) {
    // First observation wins across the chunk, including cache misses. Reconstructing
    // RC now could use speculative pin coordinates or a collateral reroute.
    if (!snap.saved.insert(net).second) return;
    if (trial && trial->hasOriginalNetRc(net)) {
      snap.original_rcs.push_back(trial->originalNetRc(net));
    } else if (parasitics.hasCachedNetRc(net)) {
      snap.original_rcs.push_back(parasitics.snapshotNetRc(net));
    } else {
      snap.uncached_nets.push_back(net);
    }
  };
  auto checkpointRoutes = [&](const Trial* trial = nullptr) {
    parasitics.setRoutingView(&routing);
    auto snap = std::make_unique<RouteCheckpoint>(routing, dv.numNetSlots());
    for (auto net : snap->dirty) saveRc(*snap, net, trial);
    return snap;
  };
  auto commitTrial = [&](Trial& trial, std::unique_ptr<RouteCheckpoint>& snap) -> bool {
    bool dirtied = false;
    if (routing.isAttached()) {
      const auto dirty = trial.collectRoutingDirtyNets();
      if (!dirty.empty()) {
        dirtied = true;
        if (!snap) snap = checkpointRoutes(&trial);
        for (auto net : dirty) saveRc(*snap, net, &trial);
      }
    }
    trial.commit();
    return dirtied;
  };
  auto verifyAndSyncDirtyRoutes = [&](RouteCheckpoint& snap, bool guard_passed, auto rollback_edits) {
    const float pre_setup_wns = tv.globalMetricsDetailed().metrics.setup_wns;
    const float pre_raw_r2r = detail::computeRawReg2RegSetupWns(dv, tv);
    const bool guard_r2r = detail::hasReg2RegSetupGuard(pre_raw_r2r, pre_setup_wns);
    const auto dirty_now = routing.dirtyNets();
    for (auto net : dirty_now) saveRc(snap, net);

    std::vector<ieco::NetId> gr_touched;
    routing.updateDirtyNets(2, &gr_touched);
    std::vector<ieco::NetId> refresh_nets = dirty_now;
    for (auto net : gr_touched) {
      if (std::binary_search(dirty_now.begin(), dirty_now.end(), net)) continue;
      refresh_nets.push_back(net);
      saveRc(snap, net);
    }
    parasitics.refreshGlobalRouteNetsRc(refresh_nets);
    tv.updateIncremental();
    const float post_setup_wns = tv.globalMetricsDetailed().metrics.setup_wns;
    const float wns_tol = std::max(scale.noiseFloor(), 2e-12f);
    const bool setup_regressed = std::isfinite(pre_setup_wns) && std::isfinite(post_setup_wns) &&
                                 post_setup_wns < std::min(pre_setup_wns, 0.0f) - wns_tol;
    const bool r2r_regressed =
        guard_r2r && detail::computeRawReg2RegSetupWns(dv, tv) < std::min(pre_raw_r2r, 0.0f) - wns_tol;
    if (guard_passed && !setup_regressed && !r2r_regressed) return true;

    rollback_edits();
    if (!routing.restoreRoutes(snap.routes)) {
      throw std::runtime_error("Post-ZA GR checkpoint unavailable");
    }
    for (auto net : snap.dirty) routing.markDirtyNet(net);
    for (const auto& saved : snap.original_rcs) parasitics.restoreNetRc(saved);
    for (auto net : snap.uncached_nets) {
      if (routing.netRouteTree(net).valid()) {
        parasitics.refreshGlobalRouteNetsRc(std::array{net});
      } else {
        parasitics.eraseNetRc(net);
      }
    }
    tv.updateIncremental();
    std::clog << "[iECO-ZA-HOLD] Rolled back post-ZA GR reroute setup_wns_ps="
              << pre_setup_wns * 1e12f << "->" << post_setup_wns * 1e12f
              << " r2r_regressed=" << r2r_regressed << '\n';
    return false;
  };

  auto syncPendingRoutes = [&] {
    if (!routing.isAttached() || routing.dirtyNetCount() == 0) return;
    const auto snap = checkpointRoutes();
    verifyAndSyncDirtyRoutes(*snap, true, [] {});
  };
  if (raw_h0 >= target_h) {
    syncPendingRoutes();
    res.hold_wns_after_s = tv.globalMetrics().hold_wns;
    return res;
  }

  CellCandidates candidates;
  candidates.build(dv, tv, opts.respect_dont_use);

  const float eff_fo4 = std::max(scale.d_fo4, 25e-12f);
  const float global_wns_tol = std::max(scale.noiseFloor(), 1e-12f);
  const float pre_setup_floor = std::max(opts.setup_margin_s, 0.0f) + 8e-12f;
  const float post_setup_floor = std::max(opts.setup_margin_s, 0.0f) + 2e-12f;
  const float init_setup_wns = m0.setup_wns;
  const float init_setup_tns = m0.setup_tns;
  const uint32_t init_drv_cnt = m0.slew_violations + m0.cap_violations;
  const float init_raw_setup_wns =
      std::isfinite(m0_det.raw_setup_wns) ? m0_det.raw_setup_wns : m0.setup_wns;
  const float init_raw_r2r_wns = detail::computeRawReg2RegSetupWns(dv, tv);
  const bool has_pos_init_r2r = std::isfinite(init_raw_r2r_wns) && (init_raw_r2r_wns > 0.0f);
  const bool has_r2r_setup_guard = detail::hasReg2RegSetupGuard(init_raw_r2r_wns, init_setup_wns);
  const double za_cur_util = abacus && abacus->active() ? abacus->averageSubrowUtilization()
                                                        : analysis::computePlaceableUtilization(dv);
  const float za_safety_floor =
      detail::computeMandatoryHoldSafetyFloor(opts.hold_margin_s, za_cur_util);
  const float za_setup_allow =
      detail::holdSafetyFloorSetupAllowance(init_raw_setup_wns, opts.setup_margin_s, true);
  const float za_r2r_allow =
      detail::holdSafetyFloorSetupAllowance(init_raw_r2r_wns, opts.setup_margin_s, true);
  const detail::HoldCushionSetupFloor mandatory_floor{
      init_raw_setup_wns - za_setup_allow, init_raw_r2r_wns - za_r2r_allow};
  // If the chip started above the floor, keep the original zero-spend
  // limit across chunks as well as the live limit on each optional swap.
  const auto optional_floor = raw_h0 >= za_safety_floor
                                  ? detail::HoldCushionSetupFloor{init_raw_setup_wns, init_raw_r2r_wns}
                                  : mandatory_floor;
  // Negative hold repair retains its original positive setup reserve.
  const float za_r2r_guard =
      raw_h0 < 0.0f && has_pos_init_r2r
          ? detail::holdCushionProtectedSetupFloor(opts.setup_margin_s, init_raw_r2r_wns)
          : mandatory_floor.r2r;
  const float r2r_guard_tol = std::max(global_wns_tol, 1.5e-12f);
  const float za_tradeoff_tns_budget =
      std::max(800e-12f, 0.15f * (std::isfinite(init_setup_tns) ? std::abs(init_setup_tns) : 0.0f));
  const uint32_t max_swaps = std::max<uint32_t>(16u, opts.max_zero_area_swaps);
  const uint32_t kMaxProbes = std::clamp<uint32_t>(dv.aliveInstCount() / 3u, 3072u, 12288u);

  analysis::LocalConeEvaluator za_eval(session, parasitics, abacus);
  uint32_t probes = 0;
  using detail::SwapTier;
  auto swapTier = [&](float ep_hold_now) {
    if (detail::isHoldViolating(ep_hold_now)) return SwapTier::kViolation;
    const auto md = tv.globalMetricsDetailed();
    const float cur_raw_h = std::isfinite(md.raw_hold_wns) ? md.raw_hold_wns : md.metrics.hold_wns;
    return detail::holdSwapTier(ep_hold_now, cur_raw_h, za_safety_floor);
  };
  auto rawSetup = [](const auto& md) {
    return std::isfinite(md.raw_setup_wns) ? md.raw_setup_wns : md.metrics.setup_wns;
  };
  auto liveSetupFloor = [&](const detail::HoldCushionSetupFloor& floor) {
    const float pre_trial_raw_setup = rawSetup(tv.globalMetricsDetailed());
    const float pre_trial_raw_r2r = detail::computeRawReg2RegSetupWns(dv, tv);
    return floor.withLiveBaseline(pre_trial_raw_setup, pre_trial_raw_r2r);
  };
  struct ZaChunkEdit {
    ieco::PinId endpoint = ieco::kInvalidId;
    ieco::InstId inst = ieco::kInvalidId;
    ieco::MasterId target_master = ieco::kInvalidId;
    bool is_seq = false;
    bool is_tradeoff = false;
    bool dirties_gr = false;
    std::vector<ieco::InstId> seeds;
    std::vector<ieco::PinId> watched;
    std::vector<ieco::NetId> local_nets;
  };
  auto checkGlobalGuard = [&](SwapTier tier, const detail::HoldCushionSetupFloor& floor,
                              float global_noise, bool has_tradeoff, float ref_tns) {
    tv.updateIncremental();
    const auto md = tv.globalMetricsDetailed();
    const uint32_t chk_drv = md.metrics.slew_violations + md.metrics.cap_violations;
    const bool chk_wns_bad =
        !opts.allow_setup_violations &&
        (md.metrics.setup_wns < std::min(init_setup_wns, opts.setup_margin_s) - global_wns_tol);
    const float tns_tol = std::max(global_wns_tol, 2e-12f);
    const bool chk_tns_bad =
        !opts.allow_setup_violations &&
        (has_tradeoff
             ? (std::isfinite(init_setup_tns) &&
                (!std::isfinite(md.metrics.setup_tns) ||
                 md.metrics.setup_tns < init_setup_tns - za_tradeoff_tns_budget))
             : (std::isfinite(ref_tns) &&
                (!std::isfinite(md.metrics.setup_tns) ||
                 md.metrics.setup_tns < ref_tns - tns_tol)));
    const bool chk_drv_bad = (chk_drv > init_drv_cnt);
    const float cur_r2r = detail::computeRawReg2RegSetupWns(dv, tv);
    const bool chk_r2r_wns_bad =
        !opts.allow_setup_violations && has_r2r_setup_guard &&
        (!std::isfinite(cur_r2r) || cur_r2r < za_r2r_guard - r2r_guard_tol);
    const bool chk_cushion_raw_bad =
        tier != SwapTier::kViolation &&
        (!md.valid || !md.complete_requireds || !md.complete_drv ||
         !floor.preserved(md.raw_setup_wns, cur_r2r, global_noise));
    return !(chk_wns_bad || chk_tns_bad || chk_drv_bad || chk_r2r_wns_bad || chk_cushion_raw_bad);
  };

  // Both the chunk and a single replay need an outer transaction. TrialScope::commit()
  // publishes dirty nets and closes its own ECO and Abacus frames before GR can run.
  auto finishEdits = [&](ieco::EcoTransaction& tx, std::unique_ptr<RouteCheckpoint>& snap,
                         bool guard_passed) {
    auto rollback = [&] {
      if (abacus && abacus->active()) abacus->rollbackTx();
      if (!routing.isAttached()) {
        tx.rollback();
        return;
      }
      const auto insts = tx.replacedInsts();
      const auto nets = tx.affectedNets();
      // Undo events would re-dirty even zero-displacement swaps on ExactEgr.
      ieco::ScopedCallbackPause pause(session.eventBus());
      tx.rollback();
      for (auto inst : insts) tv.markDirtyInst(inst);
      for (auto net : nets) tv.markDirtyNet(net);
    };
    if (snap) {
      guard_passed = verifyAndSyncDirtyRoutes(*snap, guard_passed, rollback);
      snap.reset();
    } else if (!guard_passed) {
      rollback();
    }
    if (guard_passed) {
      if (abacus && abacus->active()) abacus->commitTx();
      tx.commit();
    }
    return guard_passed;
  };

  bool chunk_aborted_any = false;
  bool exhausted_clean_pass = false;
  bool allow_gr_dirty_swaps = true;
  bool full_eval_budget_hit = false;
  uint32_t consecutive_rejected_full_evals = 0u;
  uint32_t chunk_limit = 32u;
  uint32_t clean_chunk_commits = 0u;
  auto fullEvalBudgetExhausted = [&]() -> bool {
    if (full_eval_budget_hit) return true;
    if ((opts.max_zero_area_full_evals > 0u && res.full_evals >= opts.max_zero_area_full_evals) ||
        (opts.max_zero_area_rejected_full_evals > 0u &&
         res.rejected_full_evals >= opts.max_zero_area_rejected_full_evals) ||
        (opts.max_zero_area_consecutive_rejected_full_evals > 0u &&
         consecutive_rejected_full_evals >=
             opts.max_zero_area_consecutive_rejected_full_evals)) {
      full_eval_budget_hit = true;
      return true;
    }
    return false;
  };
  for (int pass = 0; pass < 3 && res.swaps < max_swaps && probes < kMaxProbes &&
                     !full_eval_budget_hit;
       ++pass) {
    uint32_t pass_swaps = 0;
    uint32_t chunk_swaps = 0;
    uint32_t chunk_ff = 0;
    uint32_t chunk_trade = 0;
    uint32_t consecutive_empty_chunks = 0;
    bool chunk_aborted = false;
    SwapTier chunk_tier = SwapTier::kViolation;
    auto chunk_floor = mandatory_floor;
    float chunk_pre_tns = init_setup_tns;
    std::vector<ZaChunkEdit> chunk_edits;
    chunk_edits.reserve(32u);
    std::unordered_set<ieco::NetId> chunk_moved_nets;
    std::unique_ptr<RouteCheckpoint> chunk_route_snap;
    std::unique_ptr<ieco::EcoTransaction> chunk_tx = std::make_unique<ieco::EcoTransaction>(dv);
    if (abacus && abacus->active()) abacus->beginTx();
    auto flushChunkGuard = [&]() -> bool {
      if (chunk_swaps == 0) return true;
      const bool guard_passed = checkGlobalGuard(chunk_tier, chunk_floor, 1.5e-12f,
                                                 chunk_trade > 0u, chunk_pre_tns);
      const bool had_route_snap = (chunk_route_snap != nullptr);
      if (finishEdits(*chunk_tx, chunk_route_snap, guard_passed)) {
        chunk_swaps = chunk_ff = chunk_trade = 0u;
        chunk_edits.clear();
        chunk_moved_nets.clear();
        consecutive_empty_chunks = 0u;
        ++clean_chunk_commits;
        if (clean_chunk_commits >= 2u && chunk_limit < 32u) {
          chunk_limit = std::min<uint32_t>(32u, chunk_limit * 2u);
          clean_chunk_commits = 0u;
        }
        chunk_tx = std::make_unique<ieco::EcoTransaction>(dv);
        if (abacus && abacus->active()) abacus->beginTx();
        return true;
      }
      // The pre-chunk baseline is restored before replaying sub-ranges via deterministic bisect.
      chunk_tx.reset();
      clean_chunk_commits = 0u;
      const bool gr_caused_rollback = guard_passed && had_route_snap;
      ++res.chunk_rollbacks;
      if (gr_caused_rollback) {
        ++res.gr_chunk_rollbacks;
        if (opts.max_zero_area_gr_chunk_rollbacks > 0u &&
            res.gr_chunk_rollbacks >= opts.max_zero_area_gr_chunk_rollbacks) {
          allow_gr_dirty_swaps = false;
        }
      }
      chunk_limit = std::max<uint32_t>(8u, chunk_limit / 2u);

      res.swaps -= chunk_swaps;
      res.ff_swaps -= chunk_ff;
      res.tradeoff_swaps -= chunk_trade;
      pass_swaps -= chunk_swaps;
      chunk_swaps = chunk_ff = chunk_trade = 0u;
      if (!chunk_moved_nets.empty()) {
        for (ieco::NetId nid : chunk_moved_nets) {
          if (nid == ieco::kInvalidId || !dv.isNetAlive(nid) || dv.isClockNet(nid)) continue;
          parasitics.estimateNetPlacementRc(nid, /*apply_spef_scale=*/true);
          tv.markDirtyNet(nid);
        }
        chunk_moved_nets.clear();
      }
      tv.updateIncremental();

      auto tryRangeOn = [&](const std::vector<ZaChunkEdit>& list, size_t lo, size_t hi,
                            uint32_t& committed_out) -> detail::HoldBisectAttemptResult {
        committed_out = 0u;
        const auto md_before = tv.globalMetricsDetailed();
        const float raw_h_before = std::isfinite(md_before.raw_hold_wns)
                                       ? md_before.raw_hold_wns
                                       : md_before.metrics.hold_wns;
        const float setup_before = rawSetup(md_before);
        const float r2r_before = detail::computeRawReg2RegSetupWns(dv, tv);

        std::vector<size_t> active_idx;
        std::vector<float> active_ep_before;
        active_idx.reserve(hi - lo);
        active_ep_before.reserve(hi - lo);
        std::unordered_set<ieco::InstId> seen_insts;
        bool any_optional = false;
        bool any_mandatory = false;
        bool any_violation = false;
        bool batch_has_tradeoff = false;
        for (size_t idx = lo; idx < hi; ++idx) {
          const auto& e = list[idx];
          if (!dv.isInstAlive(e.inst) || dv.instMaster(e.inst) == e.target_master) continue;
          if (!seen_insts.insert(e.inst).second) continue;
          const float ep_h = tv.endpointWorstSlack(e.endpoint, ieco::CornerMode::kEarly);
          if (!std::isfinite(ep_h) || ep_h >= target_h) continue;
          const auto ep_tier = detail::holdSwapTier(ep_h, raw_h_before, za_safety_floor);
          if (chunk_tier == SwapTier::kOptional && ep_tier != SwapTier::kOptional) continue;
          if (ep_tier == SwapTier::kOptional) {
            any_optional = true;
          } else if (ep_tier == SwapTier::kMandatory) {
            any_mandatory = true;
          } else {
            any_violation = true;
          }
          if (e.is_tradeoff) batch_has_tradeoff = true;
          active_idx.push_back(idx);
          active_ep_before.push_back(ep_h);
        }
        if (active_idx.empty()) return detail::HoldBisectAttemptResult::kCommitted;

        // Enforce the strictest live endpoint tier across the batch; if a mixed batch spends
        // setup slack beyond live_opt_floor, bisect cleanly splits mandatory from optional edits.
        SwapTier batch_tier = chunk_tier;
        if (any_optional) {
          batch_tier = SwapTier::kOptional;
        } else if (any_mandatory) {
          batch_tier = SwapTier::kMandatory;
        } else if (any_violation) {
          batch_tier = SwapTier::kViolation;
        }
        const auto live_opt_floor = optional_floor.withLiveBaseline(setup_before, r2r_before);
        const auto batch_floor =
            (batch_tier == SwapTier::kOptional) ? live_opt_floor : mandatory_floor;

        std::vector<ieco::InstId> batch_seeds;
        std::vector<ieco::PinId> batch_watched;
        std::vector<ieco::NetId> batch_local_nets;
        std::unordered_set<ieco::InstId> seed_set;
        std::unordered_set<ieco::PinId> watch_set;
        std::unordered_set<ieco::NetId> net_set;
        for (size_t idx : active_idx) {
          const auto& e = list[idx];
          for (ieco::InstId s : e.seeds) {
            if (dv.isInstAlive(s) && seed_set.insert(s).second) batch_seeds.push_back(s);
          }
          for (ieco::PinId w : e.watched) {
            if (dv.isPinAlive(w) && watch_set.insert(w).second) batch_watched.push_back(w);
          }
          for (ieco::NetId n : e.local_nets) {
            if (dv.isNetAlive(n) && net_set.insert(n).second) batch_local_nets.push_back(n);
          }
        }

        ieco::EcoTransaction sub_tx(dv);
        if (abacus && abacus->active()) abacus->beginTx();
        Trial sub_trial(za_eval, batch_seeds, batch_local_nets);
        auto rejectSta = [&]() -> detail::HoldBisectAttemptResult {
          sub_trial.rollback();
          if (abacus && abacus->active()) abacus->rollbackTx();
          sub_tx.rollback();
          tv.updateIncremental();
          return detail::HoldBisectAttemptResult::kFailedSta;
        };

        for (size_t idx : active_idx) {
          const auto& e = list[idx];
          const auto old_sz = dv.masterSize(dv.instMaster(e.inst));
          if (!dv.replaceMaster(e.inst, e.target_master)) return rejectSta();
          const auto new_sz = dv.masterSize(e.target_master);
          if (abacus && abacus->active() && new_sz.w != old_sz.w) {
            abacus->resizeCell(e.inst, new_sz.w);
            if (!sub_trial.flushAbacusMoves()) return rejectSta();
          }
        }

        const auto sub_eval = sub_trial.evaluateFullIncremental(batch_watched, batch_local_nets);
        if (!sub_eval.validFullHoldTrial()) return rejectSta();

        const uint32_t chk_drv = sub_eval.global_slew_vios + sub_eval.global_cap_vios;
        const bool chk_wns_bad =
            !opts.allow_setup_violations &&
            (sub_eval.global_wns < std::min(init_setup_wns, opts.setup_margin_s) - global_wns_tol);
        const float tns_tol = std::max(global_wns_tol, 2e-12f);
        const bool chk_tns_bad =
            !opts.allow_setup_violations &&
            (batch_has_tradeoff
                 ? (std::isfinite(init_setup_tns) &&
                    (!std::isfinite(sub_eval.global_tns) ||
                     sub_eval.global_tns < init_setup_tns - za_tradeoff_tns_budget))
                 : (std::isfinite(md_before.metrics.setup_tns) &&
                    (!std::isfinite(sub_eval.global_tns) ||
                     sub_eval.global_tns < md_before.metrics.setup_tns - tns_tol)));
        const bool chk_drv_bad = (chk_drv > init_drv_cnt);
        const float cur_r2r = detail::computeRawReg2RegSetupWns(dv, tv);
        const bool chk_r2r_wns_bad =
            !opts.allow_setup_violations && has_r2r_setup_guard &&
            (!std::isfinite(cur_r2r) || cur_r2r < za_r2r_guard - r2r_guard_tol);
        const bool chk_cushion_raw_bad =
            batch_tier != SwapTier::kViolation &&
            !batch_floor.preserved(sub_eval.raw_setup_wns, cur_r2r, 1.0e-12f);
        if (chk_wns_bad || chk_tns_bad || chk_drv_bad || chk_r2r_wns_bad || chk_cushion_raw_bad) {
          return rejectSta();
        }

        // Split multi-edit mandatory batches if global hold or any endpoint crosses
        // za_safety_floor with extra setup spend beyond live_opt_floor.
        if (active_idx.size() > 1u && batch_tier == SwapTier::kMandatory &&
            !live_opt_floor.preserved(sub_eval.raw_setup_wns, cur_r2r, 1.0e-12f)) {
          bool crossed_floor =
              (raw_h_before < za_safety_floor && std::isfinite(sub_eval.raw_hold_wns) &&
               sub_eval.raw_hold_wns >= za_safety_floor);
          if (!crossed_floor) {
            for (size_t k = 0; k < active_idx.size(); ++k) {
              const float after_ep =
                  tv.endpointWorstSlack(list[active_idx[k]].endpoint, ieco::CornerMode::kEarly);
              if (std::isfinite(after_ep) && after_ep >= za_safety_floor) {
                crossed_floor = true;
                break;
              }
            }
          }
          if (crossed_floor) return rejectSta();
        }

        if (!std::isfinite(sub_eval.raw_hold_wns) ||
            sub_eval.raw_hold_wns < raw_h_before - 1e-12f ||
            sub_eval.global_hold_wns < std::min(raw_h_before, 0.0f) - 1e-12f) {
          return rejectSta();
        }
        if (active_idx.size() == 1u) {
          const float after_ep =
              tv.endpointWorstSlack(list[active_idx[0]].endpoint, ieco::CornerMode::kEarly);
          const detail::HoldReplayBaseline live{active_ep_before[0], raw_h_before, setup_before,
                                                r2r_before};
          if (!detail::holdReplayEditAccepted(live, after_ep, sub_eval.raw_hold_wns)) {
            return rejectSta();
          }
        } else {
          bool any_ep_gain = (sub_eval.raw_hold_wns > raw_h_before + 1e-12f);
          if (!any_ep_gain) {
            for (size_t k = 0; k < active_idx.size(); ++k) {
              const float after_ep =
                  tv.endpointWorstSlack(list[active_idx[k]].endpoint, ieco::CornerMode::kEarly);
              if (std::isfinite(after_ep) && after_ep > active_ep_before[k] + 1e-12f) {
                any_ep_gain = true;
                break;
              }
            }
          }
          if (!any_ep_gain) return rejectSta();
        }

        std::unique_ptr<RouteCheckpoint> sub_snap;
        commitTrial(sub_trial, sub_snap);
        const bool had_sub_snap = (sub_snap != nullptr);
        if (!finishEdits(sub_tx, sub_snap, true)) {
          return had_sub_snap ? detail::HoldBisectAttemptResult::kFailedGr
                              : detail::HoldBisectAttemptResult::kFailedSta;
        }
        for (size_t idx : active_idx) {
          const auto& e = list[idx];
          ++res.swaps;
          if (e.is_seq) ++res.ff_swaps;
          if (e.is_tradeoff) ++res.tradeoff_swaps;
          ++pass_swaps;
        }
        committed_out = static_cast<uint32_t>(active_idx.size());
        return detail::HoldBisectAttemptResult::kCommitted;
      };

      uint32_t replayed = 0u;
      if (chunk_edits.size() > 1u) {
        detail::HoldBisectReplayBudget replay_budget{/*max_failed_attempts=*/8u,
                                                     /*max_failed_gr_attempts=*/4u};
        std::vector<ZaChunkEdit> clean_edits;
        std::vector<ZaChunkEdit> dirty_edits;
        if (gr_caused_rollback) {
          clean_edits.reserve(chunk_edits.size());
          dirty_edits.reserve(chunk_edits.size());
          for (const auto& e : chunk_edits) {
            if (e.dirties_gr) {
              dirty_edits.push_back(e);
            } else {
              clean_edits.push_back(e);
            }
          }
        }
        if (gr_caused_rollback && !clean_edits.empty() && !dirty_edits.empty()) {
          auto tryClean = [&](size_t lo, size_t hi, uint32_t& committed_out) {
            return tryRangeOn(clean_edits, lo, hi, committed_out);
          };
          auto tryDirty = [&](size_t lo, size_t hi, uint32_t& committed_out) {
            return tryRangeOn(dirty_edits, lo, hi, committed_out);
          };
          replayed += detail::bisectReplayHoldRange(0u, clean_edits.size(),
                                                    /*skip_full_range=*/false, replay_budget,
                                                    tryClean);
          if (!replay_budget.exhausted()) {
            replayed += detail::bisectReplayHoldRange(0u, dirty_edits.size(),
                                                      /*skip_full_range=*/false, replay_budget,
                                                      tryDirty);
          }
        } else {
          auto tryAll = [&](size_t lo, size_t hi, uint32_t& committed_out) {
            return tryRangeOn(chunk_edits, lo, hi, committed_out);
          };
          replayed = detail::bisectReplayHoldRange(0u, chunk_edits.size(),
                                                   /*skip_full_range=*/true, replay_budget,
                                                   tryAll);
        }
      }
      res.culprits_skipped += static_cast<uint32_t>(chunk_edits.size()) - replayed;
      chunk_edits.clear();
      if (replayed == 0u) {
        ++consecutive_empty_chunks;
      } else {
        consecutive_empty_chunks = 0u;
      }
      if (consecutive_empty_chunks >= 2u ||
          (opts.max_zero_area_chunk_rollbacks > 0u &&
           res.chunk_rollbacks >= opts.max_zero_area_chunk_rollbacks)) {
        chunk_aborted = true;
        chunk_aborted_any = true;
        return false;
      }
      chunk_tx = std::make_unique<ieco::EcoTransaction>(dv);
      if (abacus && abacus->active()) abacus->beginTx();
      return true;
    };
    std::unordered_set<ieco::InstId> tried;
    const auto early_ends = tv.findPathEnds(ieco::CornerMode::kEarly, 1024);
    for (const auto& pe : early_ends) {
      if (chunk_aborted || full_eval_budget_hit || pe.slack_s >= target_h ||
          res.swaps >= max_swaps || probes >= kMaxProbes) {
        break;
      }
      const ieco::InstId cap_inst =
          (!dv.pinIsIoPort(pe.endpoint_pin) && dv.isPinAlive(pe.endpoint_pin))
              ? dv.pinInst(pe.endpoint_pin)
              : ieco::kInvalidId;

      for (ieco::PinId p : pe.path_pins) {
        if (chunk_aborted || full_eval_budget_hit || res.swaps >= max_swaps ||
            probes >= kMaxProbes) {
          break;
        }
        if (p == pe.endpoint_pin || !dv.isPinAlive(p) || dv.pinIsIoPort(p)) continue;
        const ieco::InstId inst = dv.pinInst(p);
        if (inst == ieco::kInvalidId || !dv.isInstAlive(inst) || dv.isInstProtected(inst) ||
            dv.isInstFixed(inst) || (opts.respect_dont_touch && dv.isInstDontTouch(inst)) ||
            isClockCombHoldSkip(dv, tv, inst)) {
          continue;
        }
        // Only touch the capture FF if it is ALSO the launch FF (self-loop), never pure capture.
        const bool is_seq = dv.isInstSequential(inst);
        if (is_seq && inst == cap_inst && p != pe.path_pins.front() &&
            dv.pinDir(p) != ieco::PinDir::kOutput) {
          continue;
        }
        float ep_hold_now = tv.endpointWorstSlack(pe.endpoint_pin, ieco::CornerMode::kEarly);
        if (!std::isfinite(ep_hold_now) || ep_hold_now >= target_h) break;
        if (!tried.insert(inst).second) continue;
        auto tier = swapTier(ep_hold_now);
        // Keep the optional chunk baseline independent of any mandatory spend.
        if (chunk_swaps && tier != chunk_tier) {
          if (!flushChunkGuard()) break;
          ep_hold_now = tv.endpointWorstSlack(pe.endpoint_pin, ieco::CornerMode::kEarly);
          if (!std::isfinite(ep_hold_now) || ep_hold_now >= target_h) break;
          tier = swapTier(ep_hold_now);
        }

        const ieco::MasterId cur_m = dv.instMaster(inst);
        if (!dv.isMasterCore(cur_m)) continue;
        const auto* cur_ci = candidates.info(cur_m);
        if (!cur_ci || cur_ci->is_delay_cell) continue;
        const auto cs = dv.masterSize(cur_m);

        std::vector<ieco::InstId> seeds{inst};
        std::vector<ieco::PinId> watched;
        std::vector<ieco::NetId> local_nets;
        std::vector<ieco::PinId> seq_in_pins;
        std::string seq_ck_term;
        float seq_cur_ck_cap = 0.0f;
        float base_in_d_slack = std::numeric_limits<float>::infinity();
        float max_out_cap = 0.0f;
        for (ieco::PinId ip : dv.instPins(inst)) {
          if (!dv.isPinAlive(ip)) continue;
          if (tv.isClockPin(ip)) {
            if (is_seq && seq_ck_term.empty()) {
              seq_ck_term = std::string(dv.pinTermName(ip));
              const float cr = tv.pinInputCap(ip, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
              const float cf = tv.pinInputCap(ip, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
              seq_cur_ck_cap =
                  std::max(std::isfinite(cr) ? cr : 0.0f, std::isfinite(cf) ? cf : 0.0f);
            }
            continue;
          }
          const ieco::NetId n = dv.pinNet(ip);
          if (n == ieco::kInvalidId || !dv.isNetAlive(n) || dv.isClockNet(n) || tv.isClockNet(n)) {
            continue;
          }
          const bool is_out = (dv.pinDir(ip) == ieco::PinDir::kOutput);
          if (!is_out && dv.netPins(n).size() > 128) continue;
          local_nets.push_back(n);
          if (is_out) {
            const float nc = tv.netTotalCap(n, ieco::CornerMode::kLate);
            if (std::isfinite(nc) && nc > max_out_cap) max_out_cap = nc;
            watched.push_back(ip);
            for (ieco::PinId np : dv.netPins(n)) {
              if (np != ip && dv.isPinAlive(np)) watched.push_back(np);
            }
          } else if (is_seq) {
            // CRITICAL for sequential launch FFs: also watch the FF's own D/E/SE input pins
            // and include their drivers in `seeds` so swapping LVT->HVT NEVER increases t_setup(D)
            // on a critical capture endpoint of the previous pipeline stage!
            watched.push_back(ip);
            seq_in_pins.push_back(ip);
            const float dsl = tv.pinWorstSlack(ip, ieco::CornerMode::kLate);
            if (std::isfinite(dsl)) base_in_d_slack = std::min(base_in_d_slack, dsl);
            const ieco::PinId dp = dv.netDriverPin(n);
            if (dp != ieco::kInvalidId && dv.isPinAlive(dp) && !dv.pinIsIoPort(dp)) {
              const ieco::InstId di = dv.pinInst(dp);
              if (di != ieco::kInvalidId && di != inst && dv.isInstAlive(di) &&
                  std::find(seeds.begin(), seeds.end(), di) == seeds.end()) {
                seeds.push_back(di);
              }
            }
          }
        }
        if (watched.empty()) continue;

        const bool ep_neg_hold = tier == SwapTier::kViolation;
        const bool cushion_only_ep = !ep_neg_hold;
        const bool ep_below_safety_floor = tier == SwapTier::kMandatory;
        const float ep_setup_allow = ep_below_safety_floor ? za_setup_allow : 0.0f;
        const float ep_r2r_allow = ep_below_safety_floor ? za_r2r_allow : 0.0f;
        const auto base = za_eval.measureAuthoritativeBaseline(watched, local_nets);
        // Only require per-candidate full OpenSTA when global or reg2reg setup WNS is
        // positive/near-zero (clamped by fast local projection). When both global and
        // reg2reg setup WNS are strictly negative, local projection + zaReg2RegLocalSetupFloor
        // + chunk-level checkGlobalGuard() guard setup without per-candidate full-STA storms.
        const bool require_full =
            !std::isfinite(base.raw_setup_wns) || (base.raw_setup_wns >= -global_wns_tol) ||
            (std::isfinite(init_raw_r2r_wns) && (init_raw_r2r_wns >= -global_wns_tol));
        if (!std::isfinite(base.cone_worst_slack)) continue;
        const float eff_pre_setup_floor = detail::holdCushionPinSetupFloor(
            pre_setup_floor, base.cone_worst_slack, init_raw_setup_wns, init_raw_r2r_wns,
            cushion_only_ep, 15e-12f, ep_setup_allow, ep_r2r_allow);
        const float eff_post_base_floor = detail::holdCushionPinSetupFloor(
            post_setup_floor, base.cone_worst_slack, init_raw_setup_wns, init_raw_r2r_wns,
            cushion_only_ep, 2e-12f, ep_setup_allow, ep_r2r_allow);
        const bool safe_setup_headroom = (base.cone_worst_slack >= eff_pre_setup_floor);
        // Zero-area slower-VT tradeoff on non-WNS negative-setup paths (0.0ps WNS loss,
        // 0 buffers, strictly same-width slower-VT only!) when repairing residual negative hold:
        const bool allow_za_tradeoff =
            !safe_setup_headroom && opts.enable_zone23_tradeoff && ep_neg_hold &&
            std::isfinite(base.global_wns) &&
            (base.cone_worst_slack > base.global_wns + 0.75f * eff_fo4) &&
            std::isfinite(base.global_tns) &&
            (base.global_tns > init_setup_tns - za_tradeoff_tns_budget);
        if (!safe_setup_headroom && !allow_za_tradeoff) continue;

        // Two-Sided Sequential FF Firewall: forbid LVT->RVT->HVT
        // demotion on any FF whose incoming capture D-pin late slack is setup-critical!
        // Anchor tradeoff floor against `init_raw_r2r_wns` when `reg2icg` masks global WNS.
        const float eff_tradeoff_wns_anchor =
            has_r2r_setup_guard ? std::max(std::min(base.global_wns, init_setup_wns), init_raw_r2r_wns)
                                : std::min(base.global_wns, init_setup_wns);
        const float seq_in_d_floor =
            safe_setup_headroom ? std::max(eff_pre_setup_floor, 0.5f * eff_fo4)
                                : (eff_tradeoff_wns_anchor + 2.0f * eff_fo4);
        if (is_seq &&
            !detail::captureFfTwoSidedSafe(/*is_capture_promotion=*/false, base_in_d_slack,
                                           std::numeric_limits<float>::infinity(),
                                           seq_in_d_floor, -1e9f)) {
          continue;
        }
        std::vector<float> base_watched_late;
        if (!opts.allow_setup_violations && has_r2r_setup_guard) {
          base_watched_late.reserve(watched.size());
          for (ieco::PinId wp : watched) {
            base_watched_late.push_back(tv.pinWorstSlack(wp, ieco::CornerMode::kLate));
          }
        }

        const bool gr_attached_za = session.routing().isAttached();
        const double za_util =
            (abacus && abacus->active()) ? abacus->averageSubrowUtilization()
                                         : computeCoreUtilization(dv);
        const bool allow_width_shrink =
            allow_gr_dirty_swaps && safe_setup_headroom &&
            (!gr_attached_za ||
             (za_util < 0.94 &&
              base.cone_worst_slack >= std::max(opts.setup_margin_s + 15e-12f, 20e-12f)));

        // Collect strictly non-widening candidates: same-drive slower-VT first (0 width/pin-cap
        // change, 0 neighbor displacement, 0 GR reroute!), then smaller-width weaker-drive
        // same/slower-VT masters only when safe from dense-die 3D GR neighbor-repack churn.
        std::vector<ieco::MasterId> cands;
        auto pushCand = [&](ieco::MasterId cm) {
          if (cm == ieco::kInvalidId || cm == cur_m) return;
          if (opts.respect_dont_use && dv.isDontUseMaster(cm)) return;
          const auto* ci = candidates.info(cm);
          if (!ci || ci->is_delay_cell) return;
          const auto ns = dv.masterSize(cm);
          if (ns.w > cs.w || ns.h != cs.h) return;  // Strictly non-widening (0 overlap risk!)
          if (!allow_width_shrink && ns.w != cs.w) return;
          const bool slower_vt = (ci->vt_rank < cur_ci->vt_rank);
          const bool weaker_drv = (ci->drive_res_ohm > cur_ci->drive_res_ohm * 1.05f);
          if (!slower_vt && (!weaker_drv || !allow_width_shrink)) return;
          if (std::find(cands.begin(), cands.end(), cm) == cands.end()) cands.push_back(cm);
        };
        for (ieco::MasterId cm : candidates.sameDriveVtCandidates(cur_m)) pushCand(cm);
        if (allow_width_shrink) {
          for (ieco::MasterId cm : candidates.downsizeCandidates(cur_m, false, 8)) pushCand(cm);
        }
        if (cands.empty()) continue;

        // Order: same-width slower-VT first (0 displacement), then smaller-width sorted by
        // descending drive_res / lower vt_rank (moderate steps first, then weakest HVT).
        std::sort(cands.begin(), cands.end(), [&](ieco::MasterId a, ieco::MasterId b) {
          const auto* ia = candidates.info(a);
          const auto* ib = candidates.info(b);
          const bool sa = (dv.masterSize(a).w == cs.w);
          const bool sb = (dv.masterSize(b).w == cs.w);
          if (sa != sb) return sa > sb;
          if (ia->vt_rank != ib->vt_rank) return ia->vt_rank < ib->vt_rank;
          return ia->drive_res_ohm > ib->drive_res_ohm;
        });
        if (cands.size() > 6u) cands.resize(6u);

        const auto trial_floor = tier == SwapTier::kOptional ? liveSetupFloor(optional_floor)
                                                            : mandatory_floor;
        // Also track `inst`'s own output-pin early slack to break reconvergent-fanin deadlocks
        // on multi-input mux/AOI/OAI gates where >=2 tied short branches feed `pe.endpoint_pin`!
        float base_inst_hold = std::numeric_limits<float>::infinity();
        std::vector<ieco::PinId> inst_out_pins;
        for (ieco::PinId ip : dv.instPins(inst)) {
          if (dv.isPinAlive(ip) && dv.pinDir(ip) == ieco::PinDir::kOutput && !tv.isClockPin(ip)) {
            inst_out_pins.push_back(ip);
            const float ih = tv.pinWorstSlack(ip, ieco::CornerMode::kEarly);
            if (std::isfinite(ih)) base_inst_hold = std::min(base_inst_hold, ih);
          }
        }

        // Ranking and the separate commit transaction must pass the same checks.
        float after_ep_hold = ep_hold_now;
        float after_inst_hold = base_inst_hold;
        auto passesScreen = [&](const analysis::LocalConeMetrics& after, bool width_changed) {
          if (after.totalLocalDrv() > base.totalLocalDrv()) return false;
          if (after.worst_slew_ratio > std::max(base.worst_slew_ratio + 0.01f, 0.82f) ||
              after.worst_cap_ratio > std::max(base.worst_cap_ratio + 0.01f, 0.82f)) {
            return false;
          }
          if (!std::isfinite(after.cone_worst_slack)) return false;
          if (safe_setup_headroom) {
            const float eff_post_floor =
                (width_changed && gr_attached_za) ? std::max(eff_post_base_floor, 15e-12f)
                                                 : eff_post_base_floor;
            if (after.cone_worst_slack < eff_post_floor) return false;
            if (!opts.allow_setup_violations &&
                after.global_wns < std::min(base.global_wns, opts.setup_margin_s) - global_wns_tol) {
              return false;
            }
            if (after.global_tns < base.global_tns - 1e-12f) return false;
          } else {
            // Tradeoff zero-area VT swap: ZERO Setup WNS loss, well clear of WNS floor,
            // and bounded cumulative TNS spend!
            if (after.cone_worst_slack <= std::min(base.global_wns, init_setup_wns) + 0.35f * eff_fo4) {
              return false;
            }
            if (after.global_wns < std::min(base.global_wns, init_setup_wns) - global_wns_tol) {
              return false;
            }
            if (after.global_tns < init_setup_tns - za_tradeoff_tns_budget) return false;
          }
          if (is_seq && !seq_in_pins.empty()) {
            float after_in_d = std::numeric_limits<float>::infinity();
            for (ieco::PinId sip : seq_in_pins) {
              const float dsl = tv.pinWorstSlack(sip, ieco::CornerMode::kLate);
              if (std::isfinite(dsl)) after_in_d = std::min(after_in_d, dsl);
            }
            const float post_d_floor =
                safe_setup_headroom ? eff_post_base_floor
                                    : (eff_tradeoff_wns_anchor + 1.0f * eff_fo4);
            if (std::isfinite(after_in_d) && after_in_d < post_d_floor) return false;
          }
          // Protect `reg2reg` Fmax against slower-VT FF/gate downgrades even when a `reg2icg` or
          // I/O path masks global setup WNS (checks every local output/fanout and FF input pin in
          // O(deg), letting clean data-pin hold buffering handle tight `reg2reg` paths instead).
          if (!opts.allow_setup_violations && has_r2r_setup_guard) {
            for (size_t wi = 0; wi < watched.size(); ++wi) {
              const float pin_floor = detail::zaReg2RegLocalSetupFloor(
                  base_watched_late[wi], init_raw_r2r_wns, init_setup_wns, r2r_guard_tol,
                  opts.setup_margin_s);
              if (!std::isfinite(pin_floor)) continue;
              const float after_pin_late = tv.pinWorstSlack(watched[wi], ieco::CornerMode::kLate);
              if (!std::isfinite(after_pin_late) || after_pin_late < pin_floor) return false;
            }
          }
          if (after.global_hold_wns < base.global_hold_wns - 1e-12f) return false;

          after_ep_hold = tv.endpointWorstSlack(pe.endpoint_pin, ieco::CornerMode::kEarly);
          after_inst_hold = std::numeric_limits<float>::infinity();
          for (ieco::PinId op : inst_out_pins) {
            const float ih = tv.pinWorstSlack(op, ieco::CornerMode::kEarly);
            if (std::isfinite(ih)) after_inst_hold = std::min(after_inst_hold, ih);
          }
          const bool inst_branch_gained =
              std::isfinite(base_inst_hold) && (base_inst_hold < target_h) &&
              std::isfinite(after_inst_hold) && (after_inst_hold > base_inst_hold + 2e-12f);
          return (after.global_hold_wns > base.global_hold_wns + 1e-12f) ||
                 (std::isfinite(after_ep_hold) && after_ep_hold > ep_hold_now + 2e-12f) ||
                 inst_branch_gained;
        };
        auto evaluateSwap = [&](analysis::LocalConeEvaluator::TrialScope& trial, bool width_changed,
                                analysis::LocalConeMetrics& after) {
          if (!allow_gr_dirty_swaps && routing.isAttached() && trial.wouldDirtyRouting()) {
            return false;
          }
          after = trial.evaluateTrial(watched, local_nets);
          if (!passesScreen(after, width_changed)) return false;
          if (!require_full) return true;
          if (fullEvalBudgetExhausted()) return false;

          // Local projection has no unclamped global or path-group setup WNS.
          ++res.full_evals;
          after = trial.evaluateFullIncremental(watched, local_nets);
          const float after_r2r = detail::computeRawReg2RegSetupWns(dv, tv);
          const bool full_ok =
              after.validFullHoldTrial() && passesScreen(after, width_changed) &&
              !(!opts.allow_setup_violations && has_r2r_setup_guard &&
                (!std::isfinite(after_r2r) || after_r2r < za_r2r_guard - r2r_guard_tol)) &&
              (!cushion_only_ep || trial_floor.preserved(after.raw_setup_wns, after_r2r));
          if (!full_ok) {
            ++res.rejected_full_evals;
            ++consecutive_rejected_full_evals;
            (void)fullEvalBudgetExhausted();
            return false;
          }
          consecutive_rejected_full_evals = 0u;
          return true;
        };

        ieco::MasterId best_m = ieco::kInvalidId;
        float best_ep_hold = ep_hold_now;
        float best_inst_hold = base_inst_hold;
        bool best_closes = false;
        float best_setup = -std::numeric_limits<float>::infinity();

        for (ieco::MasterId cand_m : cands) {
          if (probes >= kMaxProbes || (require_full && full_eval_budget_hit)) break;
          const auto ns_preview = dv.masterSize(cand_m);
          if (best_closes && best_m != ieco::kInvalidId &&
              dv.masterSize(best_m).w == cs.w && ns_preview.w != cs.w) {
            break;  // A same-width zero-disp VT swap already closed this endpoint.
          }
          const auto* ci = candidates.info(cand_m);
          if (ci && std::isfinite(ci->max_cap_f) && ci->max_cap_f > 0.0f &&
              max_out_cap > 0.78f * ci->max_cap_f) {
            continue;
          }
          if (is_seq && !seq_ck_term.empty() && seq_cur_ck_cap > 0.0f) {
            const float ncr =
                tv.masterPinCap(cand_m, seq_ck_term, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
            const float ncf =
                tv.masterPinCap(cand_m, seq_ck_term, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
            const float cand_ck =
                std::max(std::isfinite(ncr) ? ncr : 0.0f, std::isfinite(ncf) ? ncf : 0.0f);
            if (cand_ck > seq_cur_ck_cap * 1.15f + 0.5e-15f) continue;
          }
          ++probes;
          analysis::LocalConeEvaluator::TrialScope trial(za_eval, seeds, local_nets);
          if (!dv.replaceMaster(inst, cand_m)) continue;
          const auto ns = dv.masterSize(cand_m);
          if (abacus && abacus->active() && ns.w != cs.w) {
            abacus->resizeCell(inst, ns.w);
            if (!trial.flushAbacusMoves()) continue;
          }
          analysis::LocalConeMetrics after;
          if (!evaluateSwap(trial, ns.w != cs.w, after)) continue;
          const bool closes = std::isfinite(after_ep_hold) && after_ep_hold >= target_h;
          const bool better =
              (best_m == ieco::kInvalidId) ||
              (closes && !best_closes) ||
              (closes && best_closes && after.cone_worst_slack > best_setup) ||
              (!closes && !best_closes &&
               ((after_ep_hold > best_ep_hold + 0.5e-12f) ||
                (std::abs(after_ep_hold - best_ep_hold) <= 0.5e-12f &&
                 std::isfinite(after_inst_hold) && std::isfinite(best_inst_hold) &&
                 after_inst_hold > best_inst_hold + 0.5e-12f)));
          if (better) {
            best_m = cand_m;
            best_ep_hold = after_ep_hold;
            best_inst_hold = after_inst_hold;
            best_closes = closes;
            best_setup = after.cone_worst_slack;
          }
        }

        if (best_m != ieco::kInvalidId) {
          analysis::LocalConeEvaluator::TrialScope commit_trial(za_eval, seeds, local_nets);
          if (dv.replaceMaster(inst, best_m)) {
            const auto ns = dv.masterSize(best_m);
            bool ok = true;
            if (abacus && abacus->active() && ns.w != cs.w) {
              abacus->resizeCell(inst, ns.w);
              ok = commit_trial.flushAbacusMoves();
            }
            if (ok) {
              if (!allow_gr_dirty_swaps && routing.isAttached() &&
                  commit_trial.wouldDirtyRouting()) {
                continue;
              }
              // `best_m` was just verified by `evaluateSwap` against this exact pre-edit state.
              // Without routing attached, preserve authoritative placement-RC refresh for
              // geometry/pin-changing commits (`<= 2` site moves that local `evaluateTrial` skips).
              // Otherwise run fast local evaluation without duplicating full OpenSTA per commit.
              const bool needs_commit_rc_sync =
                  require_full && !routing.isAttached() &&
                  (ns.w != cs.w || commit_trial.wouldDirtyRouting());
              if (needs_commit_rc_sync) {
                const auto full_committed =
                    commit_trial.evaluateFullIncremental(watched, local_nets);
                if (!full_committed.validFullHoldTrial() ||
                    !passesScreen(full_committed, ns.w != cs.w)) {
                  continue;
                }
              } else {
                const auto committed = commit_trial.evaluateTrial(watched, local_nets);
                if (!passesScreen(committed, ns.w != cs.w)) continue;
              }
              const bool dirtied_gr = commitTrial(commit_trial, chunk_route_snap);
              if (chunk_swaps == 0) {
                chunk_tier = tier;
                chunk_floor = trial_floor;
                chunk_pre_tns = base.global_tns;
              }
              ++res.swaps;
              ++chunk_swaps;
              if (is_seq) {
                ++res.ff_swaps;
                ++chunk_ff;
              }
              if (allow_za_tradeoff) {
                ++res.tradeoff_swaps;
                ++chunk_trade;
              }
              ++pass_swaps;
              if (!routing.isAttached() && ns.w != cs.w) {
                for (ieco::NetId ln : local_nets) chunk_moved_nets.insert(ln);
              }
              chunk_edits.push_back({pe.endpoint_pin, inst, best_m, is_seq, allow_za_tradeoff,
                                     dirtied_gr, seeds, watched, local_nets});
              // A failed full-chip checkpoint bisects edits against the live baseline.
              if (chunk_swaps >= chunk_limit) {
                if (!flushChunkGuard()) break;
              }
              if (best_closes) break;  // This hold path is closed — move to next endpoint!
            }
          }
        }
      }
    }
    if (!chunk_aborted) {
      if (chunk_swaps > 0) {
        (void)flushChunkGuard();
      }
      if (chunk_tx) {
        if (abacus && abacus->active()) abacus->rollbackTx();
        chunk_tx->rollback();
        chunk_tx.reset();
      }
    }
    if (pass_swaps == 0 || chunk_aborted || full_eval_budget_hit) {
      if (pass_swaps == 0 && !chunk_aborted && !full_eval_budget_hit &&
          res.swaps < max_swaps && probes < kMaxProbes) {
        exhausted_clean_pass = true;
      }
      break;
    }
    tv.updateIncremental();
    const auto md = tv.globalMetricsDetailed();
    const float rh = std::isfinite(md.raw_hold_wns) ? md.raw_hold_wns : md.metrics.hold_wns;
    if (rh >= target_h) break;
  }

  if (res.swaps > 0) {
    dv.reconnectSupplies();
    tv.updateIncremental();
  }
  // Only work pending on entry can remain after guarded chunk and replay commits.
  syncPendingRoutes();
  const auto md_end = tv.globalMetricsDetailed();
  const float rh_end =
      std::isfinite(md_end.raw_hold_wns) ? md_end.raw_hold_wns : md_end.metrics.hold_wns;
  res.hold_wns_after_s = md_end.metrics.hold_wns;
  res.aborted = chunk_aborted_any || full_eval_budget_hit;
  res.converged =
      (rh_end >= target_h) ||
      (exhausted_clean_pass && res.swaps < max_swaps && probes < kMaxProbes && !res.aborted);
  if (res.aborted || !allow_gr_dirty_swaps) {
    std::clog << "[iECO-ZA-HOLD] guard_summary swaps=" << res.swaps
              << " full_evals=" << res.full_evals
              << " rejected_full=" << res.rejected_full_evals
              << " chunk_rb=" << res.chunk_rollbacks
              << " gr_rb=" << res.gr_chunk_rollbacks
              << " gr_dirty_allowed=" << (allow_gr_dirty_swaps ? 1 : 0)
              << " aborted=" << (res.aborted ? 1 : 0) << '\n';
  }
  return res;
}

ieco::MasterId selectNarrowStrongHoldBuffer(const ieco::DesignView& design,
                                            const ieco::TimingView& timing,
                                            const analysis::TechDesignScale& scale,
                                            bool respect_dont_use) {
  std::vector<BufferChar> cands;
  int32_t min_w = std::numeric_limits<int32_t>::max();
  const uint32_t nm = design.numMasters();
  for (ieco::MasterId mid = 0; mid < nm; ++mid) {
    if (!design.isMasterCore(mid) || !timing.isMasterBuffer(mid)) continue;
    if (respect_dont_use && design.isDontUseMaster(mid)) continue;
    BufferChar bc;
    if (!characterizeBuffer(design, timing, mid, scale, bc)) continue;
    if (bc.is_delay_cell) continue;
    min_w = std::min(min_w, bc.width_dbu);
    cands.push_back(std::move(bc));
  }
  if (cands.empty()) {
    // Fallback: allow delay cells if library only has delay buffers
    for (ieco::MasterId mid = 0; mid < nm; ++mid) {
      if (!design.isMasterCore(mid) || !timing.isMasterBuffer(mid)) continue;
      if (respect_dont_use && design.isDontUseMaster(mid)) continue;
      BufferChar bc;
      if (!characterizeBuffer(design, timing, mid, scale, bc)) continue;
      min_w = std::min(min_w, bc.width_dbu);
      cands.push_back(std::move(bc));
    }
  }
  if (cands.empty()) return ieco::kInvalidId;

  // Among buffers within 1.05x of the narrowest physical width, pick the one
  // with the LOWEST loaded late delay (strongest drive / least setup damage),
  // tie-breaking by higher max_cap, then lower C_in, then deterministic name.
  const BufferChar* best = nullptr;
  for (const auto& bc : cands) {
    if (static_cast<double>(bc.width_dbu) > static_cast<double>(min_w) * 1.05) continue;
    const bool better =
        !best ||
        (bc.loaded_late_delay_s < best->loaded_late_delay_s * (1.0f - 1e-4f)) ||
        (std::abs(bc.loaded_late_delay_s - best->loaded_late_delay_s) <=
             best->loaded_late_delay_s * 1e-4f &&
         (bc.max_cap_f > best->max_cap_f * 1.01f ||
          (std::abs(bc.max_cap_f - best->max_cap_f) <= best->max_cap_f * 0.01f &&
           (bc.in_cap_f < best->in_cap_f ||
            (bc.in_cap_f == best->in_cap_f &&
             design.masterName(bc.mid) < design.masterName(best->mid))))));
    if (better) best = &bc;
  }
  return best ? best->mid : cands.front().mid;
}

std::vector<ieco::MasterId> buildMultiTierHoldBuffers(const ieco::DesignView& design,
                                                      const ieco::TimingView& timing,
                                                      const analysis::TechDesignScale& scale,
                                                      bool respect_dont_use, bool include_wider) {
  struct CandEntry {
    BufferChar bc;
    float metric = 0.0f;  // early_delay / area
  };
  std::vector<CandEntry> raw_pool;
  int32_t min_non_dly_w = std::numeric_limits<int32_t>::max();
  const uint32_t nm = design.numMasters();
  for (ieco::MasterId mid = 0; mid < nm; ++mid) {
    if (!design.isMasterCore(mid) || !timing.isMasterBuffer(mid)) continue;
    if (respect_dont_use && design.isDontUseMaster(mid)) continue;
    BufferChar bc;
    if (!characterizeBuffer(design, timing, mid, scale, bc)) continue;
    if (!bc.is_delay_cell) min_non_dly_w = std::min(min_non_dly_w, bc.width_dbu);
    raw_pool.push_back(
        {bc, static_cast<float>(static_cast<double>(bc.early_delay_s) / bc.area_dbu2)});
  }
  if (raw_pool.empty()) return {};

  // Exclude oversized high-drive standard buffers (e.g. BUFX6..BUFX20 with 2.25x-5x area)
  // from hold tiers so RepairHold never dumps oversized high-drive cells as hold buffers!
  // Only compact standard buffers (<= 1.35x narrowest width) and dedicated DLY* cells qualify.
  std::vector<CandEntry> pool;
  pool.reserve(raw_pool.size());
  const int32_t max_non_dly_w =
      (min_non_dly_w < std::numeric_limits<int32_t>::max())
          ? static_cast<int32_t>(std::llround(static_cast<double>(min_non_dly_w) * 1.35))
          : std::numeric_limits<int32_t>::max();
  for (const auto& e : raw_pool) {
    if (e.bc.is_delay_cell || e.bc.width_dbu <= max_non_dly_w) {
      pool.push_back(e);
    }
  }
  if (pool.empty()) pool = std::move(raw_pool);

  // Primary hold buffer: highest early_delay / area efficiency; within 5% of top
  // efficiency and identical width, prefer stronger drive (lower loaded_late_delay_s / higher max_cap).
  float best_metric = 0.0f;
  for (const auto& e : pool) best_metric = std::max(best_metric, e.metric);
  size_t primary_idx = 0;
  bool have_primary = false;
  for (size_t i = 0; i < pool.size(); ++i) {
    if (pool[i].metric < best_metric * 0.95f) continue;
    if (!have_primary) {
      primary_idx = i;
      have_primary = true;
      continue;
    }
    const auto& cur = pool[i];
    const auto& best = pool[primary_idx];
    const bool same_width =
        std::abs(cur.bc.width_dbu - best.bc.width_dbu) <= std::max(1, best.bc.width_dbu / 20);
    if (same_width) {
      if (cur.bc.loaded_late_delay_s < best.bc.loaded_late_delay_s * 0.98f ||
          (cur.bc.loaded_late_delay_s <= best.bc.loaded_late_delay_s * 1.02f &&
           cur.metric > best.metric)) {
        primary_idx = i;
      }
    } else if (cur.metric > best.metric * 1.02f ||
               (cur.metric >= best.metric * 0.98f && cur.bc.area_dbu2 < best.bc.area_dbu2)) {
      primary_idx = i;
    }
  }
  const CandEntry primary = pool[primary_idx];

  std::vector<ieco::MasterId> tiers;
  tiers.push_back(primary.bc.mid);

  // Keep distinct >=15% smaller delay tiers; within each tier, prefer narrowest
  // footprint and STRONGEST drive (lowest loaded_late_delay_s / highest max_cap)
  // so weak 0.5x buffers never displace stronger same-width buffers!
  std::sort(pool.begin(), pool.end(), [](const CandEntry& a, const CandEntry& b) {
    if (a.bc.early_delay_s != b.bc.early_delay_s) return a.bc.early_delay_s > b.bc.early_delay_s;
    return a.bc.area_dbu2 < b.bc.area_dbu2;
  });

  float last_delay = primary.bc.early_delay_s;
  size_t idx = 0;
  while (idx < pool.size()) {
    if (pool[idx].bc.mid == primary.bc.mid || pool[idx].bc.early_delay_s >= last_delay * 0.85f) {
      ++idx;
      continue;
    }
    const float tier_top = pool[idx].bc.early_delay_s;
    size_t end_j = idx + 1;
    while (end_j < pool.size() && pool[end_j].bc.early_delay_s >= tier_top * 0.85f) {
      ++end_j;
    }
    int32_t tier_min_w = std::numeric_limits<int32_t>::max();
    for (size_t k = idx; k < end_j; ++k) {
      tier_min_w = std::min(tier_min_w, pool[k].bc.width_dbu);
    }
    size_t best_j = idx;
    bool picked_narrow = false;
    for (size_t k = idx; k < end_j; ++k) {
      const bool k_narrow =
          static_cast<double>(pool[k].bc.width_dbu) <= static_cast<double>(tier_min_w) * 1.05;
      if (k_narrow && !picked_narrow) {
        best_j = k;
        picked_narrow = true;
        continue;
      }
      if (picked_narrow && !k_narrow) continue;
      if (pool[k].bc.loaded_late_delay_s < pool[best_j].bc.loaded_late_delay_s * 0.98f ||
          (pool[k].bc.loaded_late_delay_s <= pool[best_j].bc.loaded_late_delay_s * 1.02f &&
           pool[k].bc.max_cap_f > pool[best_j].bc.max_cap_f * 1.02f)) {
        best_j = k;
      }
    }
    tiers.push_back(pool[best_j].bc.mid);
    last_delay = pool[best_j].bc.early_delay_s;
    idx = end_j;
  }

  // A low-load path may require a larger intrinsic delay than any
  // narrow tier provides. Limit extra cells to twice the narrow width.
  if (include_wider && min_non_dly_w != std::numeric_limits<int32_t>::max()) {
    for (const auto& c : raw_pool) {
      if (c.bc.width_dbu <= 2LL * min_non_dly_w &&
          std::find(tiers.begin(), tiers.end(), c.bc.mid) == tiers.end()) {
        tiers.push_back(c.bc.mid);
      }
    }
  }

  // Ensure the narrow strong-drive standard buffer is available as the finest tier!
  const ieco::MasterId narrow_buf =
      selectNarrowStrongHoldBuffer(design, timing, scale, respect_dont_use);
  if (narrow_buf != ieco::kInvalidId &&
      std::find(tiers.begin(), tiers.end(), narrow_buf) == tiers.end()) {
    tiers.push_back(narrow_buf);
  }

  return tiers;
}

RepairHoldResult runRepairHold(ieco::EcoSession& session,
                               analysis::ParasiticEstimator& parasitics,
                               const analysis::TechDesignScale& scale,
                               legalizer::IncrementalAbacus* abacus,
                               const RepairHoldOptions& opts) {
  RepairHoldResult res;
  auto& dv = session.design();
  // The estimator can target a second timing view of the same design.
  // All trial checks must use the view that receives the RC updates.
  auto& tv = parasitics.timing();
  if (!dv.isAttached() || !tv.isAttached()) return res;

  tv.updateIncremental();
  // Every hold phase spends the same setup budget, including zero-area swaps.
  const auto m0_det_pre = tv.globalMetricsDetailed();
  const float initial_setup_wns = m0_det_pre.metrics.setup_wns;
  const float initial_setup_tns = m0_det_pre.metrics.setup_tns;
  const float initial_raw_setup_wns =
      std::isfinite(m0_det_pre.raw_setup_wns) ? m0_det_pre.raw_setup_wns : initial_setup_wns;
  const float initial_raw_r2r_wns = detail::computeRawReg2RegSetupWns(dv, tv);
  auto post_za_m = m0_det_pre.metrics;
  res.hold_wns_before_s = post_za_m.hold_wns;
  res.hold_tns_before_s = post_za_m.hold_tns;
  res.setup_wns_before_s = initial_setup_wns;

  // Phase 0: Exhaust zero-area / area-shrinking slower-VT & drive downsizing
  // across BOTH combinational gates and sequential launch FFs BEFORE inserting any hold buffers!
  if (opts.zero_area_first) {
    const auto za = runZeroAreaHoldClosure(session, parasitics, scale, abacus, opts);
    res.zero_area_swaps = za.swaps;
    res.zero_area_ff_swaps = za.ff_swaps;
    if (res.zero_area_swaps > 0) {
      const auto m0_det_after_za = tv.globalMetricsDetailed();
      post_za_m = m0_det_after_za.metrics;
      const float raw_h_za = std::isfinite(m0_det_after_za.raw_hold_wns)
                                 ? m0_det_after_za.raw_hold_wns
                                 : post_za_m.hold_wns;
      if (raw_h_za >= opts.hold_margin_s) {
        res.hold_wns_after_s = post_za_m.hold_wns;
        res.hold_tns_after_s = post_za_m.hold_tns;
        res.setup_wns_after_s = post_za_m.setup_wns;
        std::clog << "[iECO-HOLD] bufs=0 za=" << res.zero_area_swaps
                  << "(ff=" << res.zero_area_ff_swaps << ")"
                  << " hold_wns=" << (res.hold_wns_before_s * 1e12f) << "->"
                  << (res.hold_wns_after_s * 1e12f) << "ps(raw=" << (raw_h_za * 1e12f) << "ps)"
                  << " setup_wns=" << (res.setup_wns_before_s * 1e12f) << "->"
                  << (res.setup_wns_after_s * 1e12f) << "ps\n";
        return res;
      }
    }
  }

  res.hold_tiers = buildMultiTierHoldBuffers(dv, tv, scale, opts.respect_dont_use,
                                             opts.include_wider_hold_buffers);
  res.narrow_strong_buf = selectNarrowStrongHoldBuffer(dv, tv, scale, opts.respect_dont_use);
  if (res.hold_tiers.empty()) {
    res.hold_wns_after_s = post_za_m.hold_wns;
    res.hold_tns_after_s = post_za_m.hold_tns;
    res.setup_wns_after_s = post_za_m.setup_wns;
    return res;
  }

  // Pre-characterize every tier master & narrow strong tradeoff buffer once!
  std::unordered_map<ieco::MasterId, BufferChar> buf_chars;
  for (ieco::MasterId mid : res.hold_tiers) {
    BufferChar bc;
    if (characterizeBuffer(dv, tv, mid, scale, bc)) {
      buf_chars.emplace(mid, std::move(bc));
    }
  }
  if (res.narrow_strong_buf != ieco::kInvalidId && !buf_chars.count(res.narrow_strong_buf)) {
    BufferChar bc;
    if (characterizeBuffer(dv, tv, res.narrow_strong_buf, scale, bc)) {
      buf_chars.emplace(res.narrow_strong_buf, std::move(bc));
    }
  }
  const ieco::MasterId trade_buf =
      (res.narrow_strong_buf != ieco::kInvalidId) ? res.narrow_strong_buf : res.hold_tiers.back();
  const BufferChar* trade_bc = buf_chars.count(trade_buf) ? &buf_chars.at(trade_buf) : nullptr;
  const float min_tier_late_d = trade_bc ? trade_bc->late_delay_s : 25e-12f;

  const bool has_pos_initial_r2r =
      std::isfinite(initial_raw_r2r_wns) && (initial_raw_r2r_wns > 0.0f);
  const bool has_r2r_setup_guard =
      detail::hasReg2RegSetupGuard(initial_raw_r2r_wns, initial_setup_wns);
  // A discrete buffer can cost more than the VT budget even on a setup-rich
  // path. Keep the physical reserve there, but never spend masked reg2reg
  // headroom for a cushion when global setup is already negative.
  const float physical_r2r_allow =
      initial_raw_setup_wns < 0.0f && has_r2r_setup_guard ? 0.0f : -1.0f;
  const auto tns_guards = detail::computeHoldBatchTnsGuards(initial_setup_tns);
  const float global_wns_tol = std::max(scale.noiseFloor(), 1e-12f);
  const float r2r_guard_tol = std::max(global_wns_tol, 1.5e-12f);
  const float clk_period_s =
      (scale.clk_period > 0.0f) ? scale.clk_period : std::max(0.0f, tv.primaryClockPeriod());
  const float max_tradeoff_wns_drop =
      (clk_period_s > 0.0f) ? std::min(opts.max_tradeoff_wns_drop_s, 0.02f * clk_period_s)
                            : opts.max_tradeoff_wns_drop_s;
  const float hold_wns_cliff_s = std::min(opts.hold_margin_s - 8.5e-12f, -5.0e-12f);

  const uint32_t max_bufs = std::max<uint32_t>(
      16u, static_cast<uint32_t>(std::ceil(dv.aliveInstCount() * opts.max_buffer_percent)));
  const int32_t dbu = std::max(1, dv.dbuPerMicron());
  const int32_t row_h = std::max(1, dv.rowHeightDbu());
  const int32_t max_cluster_hpwl = 25 * dbu;
  const int64_t max_neighbor_disp_dbu =
      static_cast<int64_t>(std::llround(static_cast<double>(opts.max_disp_rows) * row_h));
  const int64_t max_buf_disp_dbu = std::max(
      static_cast<int64_t>(std::llround(static_cast<double>(opts.max_disp_rows + 4.0f) * row_h)),
      static_cast<int64_t>(opts.extra_site_radius_rows) * row_h);

  std::unordered_map<ieco::PinId, uint32_t> ep_buf_count;
  constexpr uint32_t kMaxBufsPerEndpoint = 8u;

  auto currentUtil = [&]() -> double {
    if (abacus && abacus->active()) return abacus->averageSubrowUtilization();
    return computeCoreUtilization(dv);
  };

  detail::HoldPassState wave{opts.max_buffers_per_pass};

  // Sibling pin setup safety check when inserting a buffer with input cap `buf_cin`
  // in place of `moved_loads` (total cap `moved_cap`) on `net`.
  auto siblingSafeForBuf = [&](ieco::NetId net, const std::unordered_set<ieco::PinId>& skip_loads,
                               const BufferChar* bc, float moved_cap_f,
                               float cur_setup_wns) -> bool {
    if (!bc || net == ieco::kInvalidId || !dv.isNetAlive(net)) return true;
    const float delta_c = bc->in_cap_f - moved_cap_f;
    if (delta_c <= 0.0f) return true;
    const ieco::PinId drv = dv.netDriverPin(net);
    float r_drv = 500.0f;
    if (drv != ieco::kInvalidId && dv.isPinAlive(drv) && !dv.pinIsIoPort(drv)) {
      const ieco::InstId di = dv.pinInst(drv);
      if (di != ieco::kInvalidId && dv.isInstAlive(di)) {
        const float r = tv.masterDriveResistance(dv.instMaster(di), ieco::CornerMode::kLate);
        if (std::isfinite(r) && r > 0.0f) r_drv = r;
      }
    }
    const float d_sib = r_drv * delta_c;
    if (d_sib <= 0.5e-12f && wave.post_gr_setup_guard_s <= 0.0f) return true;
    for (ieco::PinId sp : dv.netPins(net)) {
      if (sp == drv || !dv.isPinAlive(sp) || skip_loads.count(sp)) continue;
      const float ss = tv.pinWorstSlack(sp, ieco::CornerMode::kLate);
      if (!std::isfinite(ss)) continue;
      if (has_r2r_setup_guard) {
        const float r2r_pin_floor = detail::zaReg2RegLocalSetupFloor(
            ss, initial_raw_r2r_wns, cur_setup_wns, r2r_guard_tol, opts.setup_margin_s);
        if (std::isfinite(r2r_pin_floor) && (ss - d_sib < r2r_pin_floor)) {
          return false;
        }
      }
      if (!detail::isHoldSiblingSetupSafe(ss, d_sib, cur_setup_wns, opts.setup_margin_s,
                                          wave.post_gr_setup_guard_s)) {
        return false;
      }
    }
    return true;
  };

  struct HoldPlan {
    ieco::NetId net = ieco::kInvalidId;
    std::vector<ieco::PinId> loads;
    std::vector<ieco::PinId> orig_eps;
    bool is_upstream = false;
    bool is_shared_cut = false;
    bool is_tradeoff = false;
    bool fixes_wns_cliff = false;
    double score = 0.0;
    size_t start_tier_idx = 0;
    float target_hold_s = 0.0f;

    float loadHoldSlack(const ieco::TimingView& tv, ieco::PinId load) const {
      // Upstream cuts target downstream checks, even when a trunk load is itself a latch.
      return is_upstream ? tv.pinWorstSlack(load, ieco::CornerMode::kEarly)
                         : tv.endpointWorstSlack(load, ieco::CornerMode::kEarly);
    }
  };

  // Emergency surgical hold budget on ultra-dense (>= 96.8%) dies with genuine negative hold
  // (e.g. ultra-dense blocks at ~98% dens): allows up to 64 narrow buffers within 99.2% util so
  // real negative hold violations never get silently skipped at Post-CTS or Post-GR!
  const double start_util = currentUtil();
  const auto eff_budget = detail::computeEffectiveHoldBudget(
      dv.aliveInstCount(), start_util, post_za_m.hold_wns, opts.max_utilization, max_bufs);
  const bool emergency_dense_hold = eff_budget.emergency_dense;
  const double eff_max_utilization = eff_budget.eff_max_utilization;
  const uint32_t eff_max_bufs = eff_budget.eff_max_bufs;

  bool tradeoff_budget_exhausted = false;
  constexpr uint32_t kMaxTradeoffPerPass = 64u;

  for (uint32_t attempt = 0u; wave.canAttempt(attempt, opts.max_passes); ++attempt) {
    const uint32_t pass_idx = wave.committed_passes;
    const bool gr_attached = session.routing().isAttached();
    double remaining_dbu2 = analysis::remainingMovableAreaDbu2(dv, eff_max_utilization);
    bool pass_inserted = false;
    const auto pass_pre_det = tv.globalMetricsDetailed();
    const auto& pass_pre_m = pass_pre_det.metrics;
    const float pass_pre_raw_hold =
        std::isfinite(pass_pre_det.raw_hold_wns) ? pass_pre_det.raw_hold_wns : pass_pre_m.hold_wns;
    if (gr_attached && !detail::isHoldViolating(pass_pre_raw_hold)) {
      const float init_cushion_guard_s =
          detail::initialHoldCushionGuard(initial_raw_setup_wns, opts.setup_margin_s);
      wave.post_gr_setup_guard_s = std::max(wave.post_gr_setup_guard_s, init_cushion_guard_s);
    }
    const uint32_t pass_pre_net_slots = dv.numNetSlots();
    const uint32_t pass_buf_start = res.inserted_buffers;
    const uint32_t pass_shared_start = res.shared_insertions;
    const uint32_t pass_upstream_start = res.upstream_isolated;
    const uint32_t pass_tradeoff_start = res.tradeoff_insertions;
    const auto pass_pre_ep_buf_count = ep_buf_count;
    const uint32_t pass_buf_limit = wave.retry_buf_cap > 0u
                                        ? std::min(eff_max_bufs, pass_buf_start + wave.retry_buf_cap)
                                        : eff_max_bufs;
    std::unordered_set<ieco::PinId> quarantined_pins;
    std::unordered_set<ieco::NetId> quarantined_shared_nets;
    std::unordered_set<ieco::NetId> pass_dirty_gr_nets;
    std::vector<ieco::InstId> pass_inserted_bufs;
    std::unordered_map<ieco::InstId, std::pair<float, float>> pass_clk_arr_cache;
    std::unordered_map<ieco::PinId, float> pass_ep_skew_boost;
    constexpr float kMaxClockSkewHoldBoostS = 35.0e-12f;
    // Snapshot per-endpoint early hold slacks at pass start so post-pass cushion plateau
    // compares cushion TNS & deficient endpoint count over the exact same active set.
    std::unordered_map<ieco::PinId, float> pass_pre_ep_hold;
    const float pass_cushion_base_target = detail::computeEffectiveHoldTarget(
        /*has_active_neg_hold=*/false, emergency_dense_hold, currentUtil(), opts.hold_margin_s);
    const bool enable_pass_skew_boost =
        tv.isPropagatedClock() && !emergency_dense_hold && (opts.hold_margin_s > 0.0f);
    {
      const auto init_eps = tv.allEndpointPins();
      pass_pre_ep_hold.reserve(init_eps.size());
      for (ieco::PinId pid : init_eps) {
        if (!dv.isPinAlive(pid)) continue;
        const float hslk = tv.endpointWorstSlack(pid, ieco::CornerMode::kEarly);
        if (!std::isfinite(hslk)) continue;
        pass_pre_ep_hold.emplace(pid, hslk);
        if (enable_pass_skew_boost &&
            hslk < pass_cushion_base_target + kMaxClockSkewHoldBoostS) {
          const float b = computeEndpointClockSkewBoost(
              dv, tv, pid, pass_clk_arr_cache, kMaxClockSkewHoldBoostS);
          if (b > 0.5e-12f) pass_ep_skew_boost.emplace(pid, b);
        }
      }
    }
    auto epSkewBoost = [&](ieco::PinId pid, bool neg_hold_mode, double util_now) -> float {
      if (neg_hold_mode || !enable_pass_skew_boost ||
          util_now >= opts.positive_margin_max_utilization) {
        return 0.0f;
      }
      auto it = pass_ep_skew_boost.find(pid);
      if (it == pass_ep_skew_boost.end()) return 0.0f;
      const float cap = (util_now >= 0.90) ? 15.0e-12f : kMaxClockSkewHoldBoostS;
      return std::min(it->second, cap);
    };
    uint32_t pass_rb_zone1 = 0;
    uint32_t pass_rb_upstream = 0;
    uint32_t pass_rb_tradeoff = 0;
    constexpr uint32_t kZone1PassRbCap = 450u;
    constexpr uint32_t kUpstreamPassRbCap = 200u;
    constexpr uint32_t kTradeoffPassRbCap = 300u;

    ieco::EcoTransaction pass_tx(dv);
    if (abacus && abacus->active()) abacus->beginTx();

    for (uint32_t iter = 0; iter < opts.max_iters_per_pass; ++iter) {
      if (res.inserted_buffers >= eff_max_bufs || res.inserted_buffers >= pass_buf_limit) break;
      const double cur_util = currentUtil();
      if (cur_util >= eff_max_utilization) break;

      const auto gm_det = tv.globalMetricsDetailed();
      const auto& gm = gm_det.metrics;
      const float cur_setup_wns = gm.setup_wns;
      const float cur_hold_wns = gm.hold_wns;
      const float cur_raw_hold_wns =
          std::isfinite(gm_det.raw_hold_wns) ? gm_det.raw_hold_wns : gm.hold_wns;
      const float cur_hold_tns = gm.hold_tns;
      const float cur_raw_r2r_wns =
          has_r2r_setup_guard ? detail::computeRawReg2RegSetupWns(dv, tv) : cur_setup_wns;

      // Single-pass endpoint collection over tv.allEndpointPins() (R03: replaces two full
      // numPinSlots() scans per iteration!). Strictly close active negative hold FIRST before
      // spending scarce sites on positive-margin cushion.
      const auto all_eps = tv.allEndpointPins();
      std::vector<std::pair<float, ieco::PinId>> active_ep_slacks;
      active_ep_slacks.reserve(all_eps.size());
      bool has_active_neg_hold = false;
      const bool check_neg_hold = detail::isHoldViolating(cur_raw_hold_wns);
      for (ieco::PinId pid : all_eps) {
        if (!dv.isPinAlive(pid)) continue;
        if (ep_buf_count[pid] >= kMaxBufsPerEndpoint || quarantined_pins.count(pid)) continue;
        const float hslk = tv.endpointWorstSlack(pid, ieco::CornerMode::kEarly);
        if (!std::isfinite(hslk)) continue;
        if (check_neg_hold && detail::isHoldViolating(hslk)) {
          has_active_neg_hold = true;
        }
        active_ep_slacks.emplace_back(hslk, pid);
      }
      if (!has_active_neg_hold && cur_util >= opts.positive_margin_max_utilization) {
        break;
      }
      const float eff_hold_target = detail::computeEffectiveHoldTarget(
          has_active_neg_hold, emergency_dense_hold, cur_util, opts.hold_margin_s);
      // Filter hold-violating / cushion-deficient endpoints sorted worst-deficit-first
      // (incorporating per-endpoint cross-corner clock-skew uncertainty margin boost).
      std::vector<std::pair<float, ieco::PinId>> viol_ends;
      std::unordered_map<ieco::PinId, float> ep_target_map;
      viol_ends.reserve(active_ep_slacks.size());
      for (const auto& [hslk, pid] : active_ep_slacks) {
        const float ep_tgt = eff_hold_target + epSkewBoost(pid, has_active_neg_hold, cur_util);
        if (hslk < ep_tgt) {
          viol_ends.emplace_back(hslk - ep_tgt, pid);
          ep_target_map.emplace(pid, ep_tgt);
        }
      }
      if (viol_ends.empty()) break;

      std::sort(viol_ends.begin(), viol_ends.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
      });
      // A skew boost on an optional endpoint must not displace a mandatory
      // endpoint from the placement budget. Keep the full target for sizing.
      const float safety_floor = detail::computeMandatoryHoldSafetyFloor(eff_hold_target, cur_util);
      if (safety_floor > 0.0f && cur_raw_hold_wns < safety_floor) {
        std::stable_partition(viol_ends.begin(), viol_ends.end(), [&](const auto& ep) {
          return ep.first + ep_target_map.at(ep.second) < safety_floor;
        });
      }

      const float base_tight_setup_thresh =
          std::max(opts.setup_margin_s, 0.0f) + 1.15f * min_tier_late_d + 15e-12f +
          wave.post_gr_setup_guard_s;
      const float tight_extra_margin =
          1.15f * min_tier_late_d + 15e-12f + wave.post_gr_setup_guard_s;
      auto tightSetupThreshForPin = [&](float pin_setup_s) -> float {
        return detail::holdCushionPinSetupFloor(base_tight_setup_thresh, pin_setup_s,
                                                initial_raw_setup_wns, initial_raw_r2r_wns,
                                                !has_active_neg_hold, tight_extra_margin,
                                                physical_r2r_allow);
      };

      // Recursive 1..3-hop Upstream Short-Branch Isolation through single-output
      // combinational merge gates (fanout <= 4) with sibling-cap verification.
      std::function<bool(ieco::PinId, float, uint32_t, uint32_t,
                         std::unordered_set<ieco::InstId>&, std::vector<ieco::PinId>&)>
          tryFindSafeUpstreamCut = [&](ieco::PinId cur_load, float ep_setup, uint32_t depth,
                                       uint32_t max_cut,
                                       std::unordered_set<ieco::InstId>& visited_g,
                                       std::vector<ieco::PinId>& out_cut) -> bool {
        if (depth > opts.max_upstream_hops || out_cut.size() >= max_cut) return false;
        const ieco::NetId net = dv.pinNet(cur_load);
        ieco::PinId drv = ieco::kInvalidId;
        if (!isSafeHoldBufferNet(dv, tv, net, &drv) || dv.pinIsIoPort(drv) ||
            !isSafeHoldBufferSink(dv, tv, net, cur_load)) {
          return false;
        }
        if (opts.respect_dont_touch && dv.isDontTouchNet(net)) return false;

        const auto npins = dv.netPins(net);
        const size_t load_cnt = npins.size() > 0 ? (npins.size() - 1) : 0;
        if (load_cnt == 0 || load_cnt > 4u) return false;

        const ieco::InstId di = dv.pinInst(drv);
        if (di == ieco::kInvalidId || !dv.isInstAlive(di) || dv.isInstProtected(di) ||
            dv.isInstSequential(di) || !visited_g.insert(di).second) {
          return false;
        }
        const ieco::MasterId mid = dv.instMaster(di);
        if (!dv.isMasterCore(mid) || tv.isMasterClockGating(mid)) return false;

        uint32_t out_cnt = 0;
        std::vector<ieco::PinId> viol_inputs;
        for (ieco::PinId ip : dv.instPins(di)) {
          if (!dv.isPinAlive(ip)) continue;
          if (dv.pinDir(ip) == ieco::PinDir::kOutput) {
            ++out_cnt;
            continue;
          }
          if (dv.pinDir(ip) != ieco::PinDir::kInput || tv.isClockPin(ip)) continue;
          const float ih = tv.pinWorstSlack(ip, ieco::CornerMode::kEarly);
          if (detail::isHoldUpstreamEdgeViolating(ih, eff_hold_target)) {
            viol_inputs.push_back(ip);
          }
        }
        if (out_cnt != 1u || viol_inputs.empty() || viol_inputs.size() > max_cut) return false;

        for (ieco::PinId in_p : viol_inputs) {
          const ieco::NetId in_net = dv.pinNet(in_p);
          if (!isSafeHoldBufferNet(dv, tv, in_net) ||
              !isSafeHoldBufferSink(dv, tv, in_net, in_p) ||
              (opts.respect_dont_touch && dv.isDontTouchNet(in_net))) {
            return false;
          }
          const float in_late = tv.pinWorstSlack(in_p, ieco::CornerMode::kLate);
          const float in_cap = std::max(0.0f, tv.pinInputCap(in_p));
          std::unordered_set<ieco::PinId> sk{in_p};
          const bool has_headroom =
              !quarantined_pins.count(in_p) && std::isfinite(in_late) &&
              in_late >= std::max(tightSetupThreshForPin(in_late), ep_setup + 60e-12f) &&
              siblingSafeForBuf(in_net, sk, trade_bc, in_cap, cur_setup_wns);
          if (has_headroom) {
            out_cut.push_back(in_p);
            if (out_cut.size() > max_cut) return false;
            continue;
          }
          if (depth < opts.max_upstream_hops) {
            if (!tryFindSafeUpstreamCut(in_p, ep_setup, depth + 1u, max_cut, visited_g, out_cut)) {
              return false;
            }
          } else {
            return false;
          }
        }
        return !out_cut.empty() && out_cut.size() <= max_cut;
      };

      // Classify endpoints into:
      //   1) Zone-1 (setup-safe endpoint D, grouped by net for spatial clustering)
      //   2) Upstream short-branch isolated cuts (0.000 ps Setup damage)
      //   3) Zone-2/3 scoring-guided narrow-buffer tradeoff candidates
      std::unordered_map<ieco::NetId, std::vector<ieco::PinId>> zone1_by_net;
      std::vector<ieco::NetId> zone1_net_order;
      std::vector<std::pair<ieco::PinId, ieco::PinId>> upstream_pins;  // (target_pin, orig_ep)
      std::vector<HoldPlan> tradeoff_plans;
      std::unordered_set<ieco::PinId> seen_targets;

      const uint32_t up_max_cut = (cur_util >= 0.90) ? 1u : 3u;
      const float trade_setup_anchor =
          (has_r2r_setup_guard && std::isfinite(cur_raw_r2r_wns)) ? cur_raw_r2r_wns : cur_setup_wns;
      const double wns_scale =
          std::max(50e-12, std::abs(static_cast<double>(trade_setup_anchor)));
      const double tns_scale = std::max(100e-12, 2.0 * wns_scale);
      constexpr double kHoldTnsTolS = 1.0e-9;
      constexpr double kHoldWnsTolS = 10.0e-12;
      const bool tns_over = (-static_cast<double>(cur_hold_tns) >
                             static_cast<double>(opts.zone23_tns_stop_s));

      for (const auto& [deficit_neg, ep] : viol_ends) {
        const float ep_tgt =
            ep_target_map.count(ep) ? ep_target_map.at(ep) : eff_hold_target;
        const float hslk = deficit_neg + ep_tgt;
        const ieco::NetId ep_net = dv.pinNet(ep);
        if (!isSafeHoldBufferNet(dv, tv, ep_net) || !isSafeHoldBufferSink(dv, tv, ep_net, ep)) {
          continue;
        }
        if (opts.respect_dont_touch && dv.isDontTouchNet(ep_net)) continue;
        if (!dv.pinIsIoPort(ep)) {
          const ieco::InstId ep_inst = dv.pinInst(ep);
          // Buffering a data net feeding a fixed macro/IO pad does not move or resize the
          // macro/pad itself — only skip endpoints explicitly marked dont_touch.
          if (ep_inst != ieco::kInvalidId && dv.isInstAlive(ep_inst) &&
              opts.respect_dont_touch && dv.isInstDontTouch(ep_inst)) {
            continue;
          }
        }
        if (!seen_targets.insert(ep).second) continue;

        const float ep_setup = tv.pinWorstSlack(ep, ieco::CornerMode::kLate);
        const bool is_zone1 =
            !std::isfinite(ep_setup) || (ep_setup >= tightSetupThreshForPin(ep_setup));
        if (is_zone1) {
          auto& vec = zone1_by_net[ep_net];
          if (vec.empty()) zone1_net_order.push_back(ep_net);
          vec.push_back(ep);
          continue;
        }

        // Endpoint D is setup-tight: try 1..3-hop Upstream Short-Branch Isolation FIRST!
        // On dense dies (90..96% util), still allow 2-pin cuts for severe hold (< -15ps) so
        // 2-input NOR2/AOI22 readback muxes (e.g. axi_ad7616) can be cleanly isolated!
        if (opts.enable_upstream_isolation) {
          const uint32_t ep_up_max_cut =
              (cur_util >= 0.96) ? 1u
                                 : ((cur_util >= 0.90) ? ((hslk < -15e-12f) ? 2u : 1u) : up_max_cut);
          std::unordered_set<ieco::InstId> visited_g;
          std::vector<ieco::PinId> cut;
          if (tryFindSafeUpstreamCut(ep, ep_setup, 1u, ep_up_max_cut, visited_g, cut)) {
            for (ieco::PinId up_pin : cut) {
              if (!quarantined_pins.count(up_pin) && seen_targets.insert(up_pin).second) {
                upstream_pins.emplace_back(up_pin, ep);
              }
            }
            continue;
          }
        }

        // Fallback: if setup slack still allows finest tier without violating setup_margin_s
        // (preserving positive reserve in cushion-only mode), keep in Zone-1 with finest tier.
        const float fallback_setup_thresh = detail::holdCushionPinSetupFloor(
            opts.setup_margin_s + min_tier_late_d * 0.85f + wave.post_gr_setup_guard_s, ep_setup,
            initial_raw_setup_wns, initial_raw_r2r_wns, !has_active_neg_hold,
            min_tier_late_d + 5e-12f + wave.post_gr_setup_guard_s, physical_r2r_allow);
        if (ep_setup >= fallback_setup_thresh) {
          auto& vec = zone1_by_net[ep_net];
          if (vec.empty()) zone1_net_order.push_back(ep_net);
          vec.push_back(ep);
          continue;
        }

        // Strict Zone-2/3 discipline: NEVER insert setup-trading tradeoff buffers for
        // met hold-slack pins (HoldState::kMet)! Tradeoff buffers are strictly reserved
        // for genuine HoldState::kViolating endpoints (S_h < 0).
        if (!opts.enable_zone23_tradeoff || !trade_bc || !detail::isHoldViolating(hslk)) continue;

        const float pcap = std::max(0.0f, tv.pinInputCap(ep));
        const float in_slew =
            std::max(tv.pinSlew(ep, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                     tv.pinSlew(ep, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
        const float d_h_min =
            evalBufferDelayForLoad(tv, *trade_bc, pcap, in_slew, ieco::CornerMode::kEarly);
        const float d_s_max =
            1.12f * evalBufferDelayForLoad(tv, *trade_bc, pcap, in_slew, ieco::CornerMode::kLate) +
            4.0e-12f;

        double hold_gain = 0.0;
        bool fixes_wns = false;
        const double fixed_h =
            std::min(static_cast<double>(-hslk), static_cast<double>(d_h_min));
        if (tns_over && fixed_h > 0.0) {
          hold_gain += fixed_h / kHoldTnsTolS;
        }
        if (hslk < hold_wns_cliff_s) {
          const double wns_fix = std::min(static_cast<double>(hold_wns_cliff_s - hslk),
                                          static_cast<double>(d_h_min));
          if (wns_fix > 0.0) {
            hold_gain += wns_fix / kHoldWnsTolS;
            fixes_wns = true;
          }
        }

        double setup_cost = 0.0;
        bool touches_wns_floor = false;
        if (std::isfinite(ep_setup)) {
          const double s_new = static_cast<double>(ep_setup) - static_cast<double>(d_s_max);
          const double neg_old = std::max(0.0, -static_cast<double>(ep_setup));
          const double neg_new = std::max(0.0, -s_new);
          setup_cost += (neg_new - neg_old) / tns_scale;
          double eff_wns_anchor = static_cast<double>(cur_setup_wns);
          double wns_floor = eff_wns_anchor + 10.0e-12;
          if (has_r2r_setup_guard) {
            const float r2r_pin_floor = detail::zaReg2RegLocalSetupFloor(
                ep_setup, initial_raw_r2r_wns, cur_setup_wns, r2r_guard_tol, opts.setup_margin_s);
            if (std::isfinite(r2r_pin_floor)) {
              eff_wns_anchor = std::max(eff_wns_anchor, static_cast<double>(r2r_pin_floor));
              wns_floor = std::max(wns_floor, static_cast<double>(r2r_pin_floor) + 10.0e-12);
            }
          }
          if (s_new < wns_floor) {
            touches_wns_floor = true;
            const double wns_drop = std::max(0.0, eff_wns_anchor - s_new);
            setup_cost += 2.5 * std::max(wns_drop, 10.0e-12) / wns_scale;
          }
        }
        if (hold_gain <= setup_cost * 1.25) continue;
        // Strict Zone-3 Setup-WNS firewall: never risk worsening global Setup WNS
        // unless genuinely past the Hold WNS cliff with > 3x ROI!
        if (touches_wns_floor && !(fixes_wns && hold_gain > setup_cost * 3.0)) continue;

        std::unordered_set<ieco::PinId> sk{ep};
        if (!siblingSafeForBuf(ep_net, sk, trade_bc, pcap, cur_setup_wns)) continue;

        HoldPlan tp;
        tp.net = ep_net;
        tp.loads = {ep};
        tp.orig_eps = {ep};
        tp.is_tradeoff = true;
        tp.fixes_wns_cliff = fixes_wns;
        tp.score = hold_gain - setup_cost;
        tp.start_tier_idx = res.hold_tiers.size() - 1;
        tradeoff_plans.push_back(std::move(tp));
      }

      // Build ordered execution plan list:
      //   0) Min-Area Shared Upstream Fanout-Cone Cut (greedy set cover):
      //      Walk 1..2 combinational hops upstream from Zone-1 violating endpoints to find
      //      common driver nets whose ENTIRE fanout cone has ample setup headroom (`>= tight_setup_thresh`)
      //      and covers k >= 2 hold-violating endpoints with ONE shared buffer instead of k leaf buffers!
      std::vector<HoldPlan> plans;
      std::unordered_set<ieco::PinId> covered_by_shared_cut;
      if (opts.enable_shared_upstream_cut &&
          !(wave.post_gr_setup_retries >= 2u && !has_active_neg_hold) &&
          zone1_net_order.size() >= 2u) {
        std::unordered_map<ieco::NetId, std::vector<ieco::PinId>> cand_net_eps;
        std::unordered_map<ieco::NetId, std::vector<ieco::PinId>> cand_net_sinks;
        std::unordered_map<ieco::NetId, uint8_t> net_checked_ok;

        auto checkNetWholeConeSafe = [&](ieco::NetId nid) -> bool {
          auto it = net_checked_ok.find(nid);
          if (it != net_checked_ok.end()) return it->second != 0;
          bool ok = false;
          ieco::PinId drv = ieco::kInvalidId;
          if (!quarantined_shared_nets.count(nid) && isSafeHoldBufferNet(dv, tv, nid, &drv) &&
              !(opts.respect_dont_touch && dv.isDontTouchNet(nid))) {
            if (!dv.pinIsIoPort(drv)) {
              const ieco::InstId di = dv.pinInst(drv);
              const bool drv_ok = (di != ieco::kInvalidId && dv.isInstAlive(di) &&
                                   !dv.isInstProtected(di) &&
                                   !tv.isMasterClockGating(dv.instMaster(di)));
              const auto npins = dv.netPins(nid);
              if (drv_ok && npins.size() >= 3u && npins.size() <= 33u) {
                ok = true;
                std::vector<ieco::PinId> sinks;
                sinks.reserve(npins.size() - 1u);
                float drv_late = tv.pinWorstSlack(drv, ieco::CornerMode::kLate);
                if (std::isfinite(drv_late) &&
                    drv_late < tightSetupThreshForPin(drv_late) + 15e-12f) {
                  ok = false;
                }
                float min_sink_hold = std::numeric_limits<float>::infinity();
                for (ieco::PinId p : npins) {
                  if (!ok) break;
                  if (p == drv || !dv.isPinAlive(p)) continue;
                  if (dv.pinIsIoPort(p) || dv.pinDir(p) != ieco::PinDir::kInput ||
                      tv.isPinThreeState(p) || tv.isClockPin(p) || quarantined_pins.count(p)) {
                    ok = false;
                    break;
                  }
                  const float sl = tv.pinWorstSlack(p, ieco::CornerMode::kLate);
                  if (std::isfinite(sl) && sl < tightSetupThreshForPin(sl)) {
                    ok = false;
                    break;
                  }
                  const float sh = tv.pinWorstSlack(p, ieco::CornerMode::kEarly);
                  if (std::isfinite(sh)) min_sink_hold = std::min(min_sink_hold, sh);
                  sinks.push_back(p);
                }
                if (ok && sinks.size() >= 2u &&
                    detail::isHoldUpstreamEdgeViolating(min_sink_hold, eff_hold_target)) {
                  cand_net_sinks.emplace(nid, std::move(sinks));
                } else {
                  ok = false;
                }
              }
            }
          }
          net_checked_ok[nid] = ok ? 1 : 0;
          return ok;
        };

        for (ieco::NetId zn : zone1_net_order) {
          for (ieco::PinId ep : zone1_by_net[zn]) {
            if (quarantined_pins.count(ep)) continue;
            // BFS 1..2 combinational hops upstream along hold-violating fanin edges.
            std::vector<std::pair<ieco::PinId, uint32_t>> q;
            q.emplace_back(ep, 0u);
            std::unordered_set<ieco::NetId> seen_n;
            for (size_t qi = 0; qi < q.size(); ++qi) {
              const auto [pin, depth] = q[qi];
              const ieco::NetId net = dv.pinNet(pin);
              if (net == ieco::kInvalidId || !seen_n.insert(net).second) continue;
              if (depth >= 1u && checkNetWholeConeSafe(net)) {
                auto& v = cand_net_eps[net];
                if (std::find(v.begin(), v.end(), ep) == v.end()) v.push_back(ep);
              }
              if (depth >= 2u) continue;
              const ieco::PinId drv = dv.netDriverPin(net);
              if (drv == ieco::kInvalidId || !dv.isPinAlive(drv) || dv.pinIsIoPort(drv)) continue;
              const ieco::InstId di = dv.pinInst(drv);
              if (di == ieco::kInvalidId || !dv.isInstAlive(di) || dv.isInstSequential(di) ||
                  dv.isInstProtected(di)) {
                continue;
              }
              for (ieco::PinId ip : dv.instPins(di)) {
                if (!dv.isPinAlive(ip) || dv.pinDir(ip) != ieco::PinDir::kInput ||
                    tv.isClockPin(ip)) {
                  continue;
                }
                const float ih = tv.pinWorstSlack(ip, ieco::CornerMode::kEarly);
                if (detail::isHoldUpstreamEdgeViolating(ih, eff_hold_target)) {
                  q.emplace_back(ip, depth + 1u);
                }
              }
            }
          }
        }

        // Greedy set-cover: pick shared upstream nets covering >= 2 uncovered endpoints!
        std::vector<std::pair<size_t, ieco::NetId>> ranked_shared;
        ranked_shared.reserve(cand_net_eps.size());
        for (const auto& [nid, eps] : cand_net_eps) {
          if (eps.size() >= 2u) ranked_shared.emplace_back(eps.size(), nid);
        }
        std::sort(ranked_shared.begin(), ranked_shared.end(),
                  [&](const auto& a, const auto& b) {
                    if (a.first != b.first) return a.first > b.first;
                    const size_t sa = cand_net_sinks[a.second].size();
                    const size_t sb = cand_net_sinks[b.second].size();
                    if (sa != sb) return sa < sb;
                    return a.second < b.second;
                  });
        for (const auto& [_, nid] : ranked_shared) {
          const auto& eps = cand_net_eps[nid];
          std::vector<ieco::PinId> uncov;
          for (ieco::PinId ep : eps) {
            if (covered_by_shared_cut.count(ep) == 0) uncov.push_back(ep);
          }
          if (uncov.size() < 2u) continue;
          const auto& sinks = cand_net_sinks[nid];
          // Check spatial bounding box & cap feasibility before committing a whole-net buffer.
          int32_t min_x = std::numeric_limits<int32_t>::max();
          int32_t max_x = std::numeric_limits<int32_t>::min();
          int32_t min_y = std::numeric_limits<int32_t>::max();
          int32_t max_y = std::numeric_limits<int32_t>::min();
          float tot_cap = 0.0f;
          for (ieco::PinId sp : sinks) {
            const auto l = dv.pinLocation(sp);
            min_x = std::min(min_x, l.x); max_x = std::max(max_x, l.x);
            min_y = std::min(min_y, l.y); max_y = std::max(max_y, l.y);
            tot_cap += std::max(0.0f, tv.pinInputCap(sp));
          }
          const int32_t hpwl = (max_x - min_x) + (max_y - min_y);
          const float max_shared_cap =
              trade_bc ? (0.75f * trade_bc->max_cap_f) : std::numeric_limits<float>::infinity();
          if (hpwl > max_cluster_hpwl * 2 || tot_cap > max_shared_cap) continue;
          HoldPlan hp;
          hp.net = nid;
          hp.loads = sinks;
          hp.orig_eps = uncov;
          hp.is_upstream = true;
          hp.is_shared_cut = true;
          hp.target_hold_s = eff_hold_target;
          for (ieco::PinId ep : uncov) {
            auto it = ep_target_map.find(ep);
            if (it != ep_target_map.end()) hp.target_hold_s = std::max(hp.target_hold_s, it->second);
          }
          plans.push_back(std::move(hp));
          for (ieco::PinId ep : uncov) covered_by_shared_cut.insert(ep);
        }
      }

      //   1) Zone-1 spatially clustered endpoint plans FIRST (multi-load area savings!)
      for (ieco::NetId nid : zone1_net_order) {
        auto& raw_loads = zone1_by_net[nid];
        std::vector<ieco::PinId> loads;
        loads.reserve(raw_loads.size());
        for (ieco::PinId lp : raw_loads) {
          if (covered_by_shared_cut.count(lp) == 0) loads.push_back(lp);
        }
        if (loads.empty()) continue;
        if (opts.shared_fanin_buffering && loads.size() > 1) {
          std::sort(loads.begin(), loads.end(), [&](ieco::PinId a, ieco::PinId b) {
            const auto la = dv.pinLocation(a);
            const auto lb = dv.pinLocation(b);
            if (la.x != lb.x) return la.x < lb.x;
            if (la.y != lb.y) return la.y < lb.y;
            return a < b;
          });
          std::vector<bool> used(loads.size(), false);
          const float cluster_max_cap =
              trade_bc ? (0.75f * trade_bc->max_cap_f) : std::numeric_limits<float>::infinity();
          for (size_t i = 0; i < loads.size(); ++i) {
            if (used[i]) continue;
            used[i] = true;
            const auto li = dv.pinLocation(loads[i]);
            int32_t min_x = li.x, max_x = li.x, min_y = li.y, max_y = li.y;
            float c_cap = std::max(0.0f, tv.pinInputCap(loads[i]));
            std::vector<ieco::PinId> cluster{loads[i]};
            for (size_t j = i + 1; j < loads.size() && cluster.size() < 8u; ++j) {
              if (used[j]) continue;
              const auto lj = dv.pinLocation(loads[j]);
              const int32_t n_min_x = std::min(min_x, lj.x);
              const int32_t n_max_x = std::max(max_x, lj.x);
              const int32_t n_min_y = std::min(min_y, lj.y);
              const int32_t n_max_y = std::max(max_y, lj.y);
              const int32_t n_hpwl = (n_max_x - n_min_x) + (n_max_y - n_min_y);
              const float n_cap = c_cap + std::max(0.0f, tv.pinInputCap(loads[j]));
              if (n_hpwl > max_cluster_hpwl || n_cap > cluster_max_cap) continue;
              used[j] = true;
              min_x = n_min_x;
              max_x = n_max_x;
              min_y = n_min_y;
              max_y = n_max_y;
              c_cap = n_cap;
              cluster.push_back(loads[j]);
            }
            HoldPlan hp;
            hp.net = nid;
            hp.loads = cluster;
            hp.orig_eps = cluster;
            hp.target_hold_s = eff_hold_target;
            for (ieco::PinId ep : cluster) {
              auto it = ep_target_map.find(ep);
              if (it != ep_target_map.end()) hp.target_hold_s = std::max(hp.target_hold_s, it->second);
            }
            plans.push_back(std::move(hp));
          }
        } else {
          for (ieco::PinId lp : loads) {
            HoldPlan hp;
            hp.net = nid;
            hp.loads = {lp};
            hp.orig_eps = {lp};
            auto it = ep_target_map.find(lp);
            hp.target_hold_s = (it != ep_target_map.end()) ? it->second : eff_hold_target;
            plans.push_back(std::move(hp));
          }
        }
      }

      //   2) Upstream short-branch isolated cuts SECOND
      for (const auto& [up_pin, orig_ep] : upstream_pins) {
        const ieco::NetId unet = dv.pinNet(up_pin);
        if (unet == ieco::kInvalidId || !dv.isNetAlive(unet)) continue;
        HoldPlan hp;
        hp.net = unet;
        hp.loads = {up_pin};
        hp.orig_eps = {orig_ep};
        hp.is_upstream = true;
        auto it = ep_target_map.find(orig_ep);
        hp.target_hold_s = (it != ep_target_map.end()) ? it->second : eff_hold_target;
        plans.push_back(std::move(hp));
      }

      //   3) Zone-2/3 narrow-buffer tradeoff plans THIRD (only when genuine negative hold
      //      violations exceed the WNS cliff or TNS threshold, Zone-1/Upstream converged,
      //      cumulative post-GR setup budget is still intact, and per-pass cap is not hit!)
      const uint32_t pass_tradeoff_used = res.tradeoff_insertions - pass_tradeoff_start;
      const bool r2r_tradeoff_ok =
          !has_r2r_setup_guard ||
          !detail::physHoldReg2RegViolated(initial_raw_r2r_wns, initial_setup_wns, cur_raw_r2r_wns,
                                           opts.setup_margin_s, /*is_tradeoff=*/true,
                                           /*is_cushion_only=*/false, max_tradeoff_wns_drop,
                                           r2r_guard_tol);
      const bool setup_headroom_for_tradeoff =
          !tradeoff_budget_exhausted &&
          (opts.allow_setup_violations ||
           (r2r_tradeoff_ok &&
            cur_setup_wns >
                std::min(initial_setup_wns, opts.setup_margin_s) - max_tradeoff_wns_drop + 1e-12f &&
            (!std::isfinite(gm.setup_tns) || !std::isfinite(initial_setup_tns) ||
             gm.setup_tns > initial_setup_tns - tns_guards.tradeoff_cum_budget_s)));
      const bool heavy_tns_over = (-cur_hold_tns > 1.0e-9f);
      const bool allow_tradeoff =
          setup_headroom_for_tradeoff && (pass_tradeoff_used < kMaxTradeoffPerPass) &&
          !tradeoff_plans.empty() &&
          (cur_hold_wns < hold_wns_cliff_s ||
           -static_cast<double>(cur_hold_tns) > static_cast<double>(opts.zone23_tns_stop_s)) &&
          (plans.empty() || (plans.size() < 64u && heavy_tns_over));
      if (allow_tradeoff) {
        std::sort(tradeoff_plans.begin(), tradeoff_plans.end(),
                  [](const HoldPlan& a, const HoldPlan& b) {
                    if (a.fixes_wns_cliff != b.fixes_wns_cliff) {
                      return a.fixes_wns_cliff > b.fixes_wns_cliff;
                    }
                    if (a.score != b.score) return a.score > b.score;
                    return a.loads.front() < b.loads.front();
                  });
        double rem_tns_need =
            std::max(0.0, -static_cast<double>(cur_hold_tns) -
                              static_cast<double>(opts.zone23_tns_stop_s));
        uint32_t added_tradeoff = 0;
        const uint32_t rem_tradeoff_cap = kMaxTradeoffPerPass - pass_tradeoff_used;
        for (auto& tp : tradeoff_plans) {
          if (added_tradeoff >= rem_tradeoff_cap) break;
          if (!tp.fixes_wns_cliff && rem_tns_need <= 0.0) continue;
          const float hslk = tp.loadHoldSlack(tv, tp.loads.front());
          if (!detail::isHoldViolating(hslk)) continue;
          const double est_fix =
              trade_bc ? std::min(static_cast<double>(-hslk),
                                  static_cast<double>(trade_bc->early_delay_s))
                       : 0.0;
          plans.push_back(std::move(tp));
          ++added_tradeoff;
          rem_tns_need = std::max(0.0, rem_tns_need - 0.75 * std::max(0.0, est_fix));
        }
      }

      if (plans.empty()) break;

      // Helper: pick setup-feasible tiers for a plan sorted from smallest-sufficient
      // (avoiding oversized delay buffers that cause 800+ unnecessary setup rollbacks!)
      auto selectTiersForPlan = [&](const HoldPlan& plan,
                                    const std::vector<ieco::PinId>& live_loads,
                                    float load_setup_before, float load_hold_before,
                                    float load_slew_before, float total_load_cap,
                                    float cur_g_setup) -> std::vector<ieco::MasterId> {
        if (plan.is_tradeoff) {
          return {trade_buf};
        }
        std::unordered_set<ieco::PinId> load_set(live_loads.begin(), live_loads.end());
        // While fixing an already-mandatory negative-hold endpoint, size the single inserted
        // buffer directly for the requested positive hold margin (when setup-safe & non-dense)
        // so we close with margin in ONE buffer instead of landing at +1ps and needing a 2nd!
        const float plan_target_h = std::max(eff_hold_target, plan.target_hold_s);
        const float tier_target_h =
            (!plan.is_tradeoff && !emergency_dense_hold &&
             cur_util < opts.positive_margin_max_utilization)
                ? std::max(plan_target_h,
                           detail::computeEffectiveHoldTarget(false, emergency_dense_hold, cur_util,
                                                              opts.hold_margin_s))
                : plan_target_h;
        const float need_h = std::max(0.0f, tier_target_h - load_hold_before);
        const bool is_plan_cushion_only =
            !plan.is_tradeoff && !detail::isHoldViolating(load_hold_before);
        const float plan_setup_floor = detail::holdCushionPinSetupFloor(
            opts.setup_margin_s + wave.post_gr_setup_guard_s, load_setup_before,
            initial_raw_setup_wns, initial_raw_r2r_wns, is_plan_cushion_only,
            4.0e-12f + wave.post_gr_setup_guard_s, physical_r2r_allow);
        const float avail_s = std::isfinite(load_setup_before)
                                  ? (load_setup_before - plan_setup_floor)
                                  : std::numeric_limits<float>::infinity();

        struct TierCand {
          ieco::MasterId mid = ieco::kInvalidId;
          float d_early = 0.0f;
          float d_late = 0.0f;
          double area_dbu2 = 0.0;
        };
        // A late-corner sink slew can substantially overestimate the
        // delay in a fast hold view. Use the active early transition for
        // the hold estimate and keep the late estimate for setup safety.
        float min_slew = std::numeric_limits<float>::infinity();
        float min_cap = 0.0f;
        for (ieco::PinId load : live_loads) {
          const auto rf = tv.pinWorstPathTiming(load, ieco::CornerMode::kEarly).transition;
          const float slew = tv.pinSlew(load, ieco::CornerMode::kEarly, rf);
          if (std::isfinite(slew) && slew > 0.0f) min_slew = std::min(min_slew, slew);
          const float cap = tv.pinInputCap(load, ieco::CornerMode::kEarly, rf);
          if (std::isfinite(cap) && cap > 0.0f) min_cap += cap;
        }
        if (!std::isfinite(min_slew)) min_slew = load_slew_before;
        if (min_cap <= 0.0f) min_cap = total_load_cap;
        // A shared buffer may inherit the whole wire tree, but not the pin
        // capacitance of siblings left on the parent net.
        float late_load_cap = total_load_cap;
        if (live_loads.size() > 1u) {
          const float net_cap = tv.netTotalCap(plan.net, ieco::CornerMode::kLate);
          if (std::isfinite(net_cap) && net_cap > 0.0f) {
            const auto drv = dv.netDriverPin(plan.net);
            float unmoved_pin_cap = 0.0f;
            for (const auto pin : dv.netPins(plan.net)) {
              if (pin == drv || !dv.isPinAlive(pin) || load_set.count(pin)) continue;
              const float rise = tv.pinInputCap(pin, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
              const float fall = tv.pinInputCap(pin, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
              unmoved_pin_cap += std::max(std::isfinite(rise) ? rise : 0.0f,
                                          std::isfinite(fall) ? fall : 0.0f);
            }
            late_load_cap = std::max(total_load_cap, std::max(0.0f, net_cap - unmoved_pin_cap));
          }
        }
        std::vector<TierCand> sufficient;
        std::vector<TierCand> partial;
        for (size_t t = plan.start_tier_idx; t < res.hold_tiers.size(); ++t) {
          const ieco::MasterId mid = res.hold_tiers[t];
          const BufferChar* bc = buf_chars.count(mid) ? &buf_chars.at(mid) : nullptr;
          if (!bc) continue;
          // On multi-load shared clusters, skip weak buffers whose max_cap cannot comfortably
          // drive the clustered pin load (prevents hundreds of slew_rollbacks on axi_ad96/ms_qspi!).
          if (live_loads.size() > 1u && std::isfinite(bc->max_cap_f) && bc->max_cap_f > 0.0f &&
              total_load_cap * 1.15f > bc->max_cap_f) {
            continue;
          }
          if (!siblingSafeForBuf(plan.net, load_set, bc, total_load_cap, cur_g_setup)) continue;
          const float d_early =
              evalBufferDelayForLoad(tv, *bc, min_cap, min_slew, ieco::CornerMode::kEarly);
          const float d_late =
              evalBufferDelayForLoad(tv, *bc, late_load_cap, load_slew_before, ieco::CornerMode::kLate);
          if (!opts.allow_setup_violations && std::isfinite(avail_s) &&
              (1.12f * d_late + 4.0e-12f > avail_s)) {
            continue;
          }
          if (d_early >= need_h) {
            sufficient.push_back({mid, d_early, d_late, bc->area_dbu2});
          } else {
            partial.push_back({mid, d_early, d_late, bc->area_dbu2});
          }
        }
        // Sufficient tiers: prefer narrowest footprint first (saves 50%+ hold area on small
        // violations!), then smallest late delay, then largest early delay.
        std::sort(sufficient.begin(), sufficient.end(), [](const TierCand& a, const TierCand& b) {
          if (a.area_dbu2 != b.area_dbu2) return a.area_dbu2 < b.area_dbu2;
          if (a.d_late != b.d_late) return a.d_late < b.d_late;
          return a.d_early > b.d_early;
        });
        // If the full target is out of reach, prefer a tier that clears the
        // safety floor in one insertion, then maximize early delay per area.
        const float safety_need = is_plan_cushion_only ? safety_floor - load_hold_before : 0.0f;
        std::sort(partial.begin(), partial.end(), [safety_need](const TierCand& a, const TierCand& b) {
          if ((a.d_early >= safety_need) != (b.d_early >= safety_need)) {
            return a.d_early >= safety_need;
          }
          const double ea = static_cast<double>(a.d_early) / std::max(1.0, a.area_dbu2);
          const double eb = static_cast<double>(b.d_early) / std::max(1.0, b.area_dbu2);
          if (ea != eb) return ea > eb;
          if (a.d_early != b.d_early) return a.d_early > b.d_early;
          return a.mid < b.mid;
        });

        std::vector<ieco::MasterId> out;
        auto pushUniq = [&](ieco::MasterId m) {
          if (m != ieco::kInvalidId && std::find(out.begin(), out.end(), m) == out.end()) {
            out.push_back(m);
          }
        };
        for (const auto& tc : sufficient) pushUniq(tc.mid);
        for (const auto& tc : partial) pushUniq(tc.mid);
        if (trade_bc &&
            siblingSafeForBuf(plan.net, load_set, trade_bc, total_load_cap, cur_g_setup)) {
          const float td_late = evalBufferDelayForLoad(tv, *trade_bc, late_load_cap,
                                                       load_slew_before, ieco::CornerMode::kLate);
          if (opts.allow_setup_violations || !std::isfinite(avail_s) ||
              (is_plan_cushion_only ? td_late + 4.0e-12f <= avail_s : 0.75f * td_late <= avail_s)) {
            pushUniq(trade_buf);
          }
        }
        return out;
      };

      struct PreparedPlan {
        const HoldPlan* plan = nullptr;
        std::vector<ieco::PinId> live_loads;
        struct LoadBaseline {
          float setup;
          float slew;
        };
        std::vector<LoadBaseline> per_load_before;
        ieco::PointDbu desired_loc{};
        std::vector<ieco::MasterId> tiers;
        size_t tier_idx = 0;
        uint32_t tier_retries = 0;
        float load_hold_before = std::numeric_limits<float>::infinity();
      };

      bool iter_progress = false;
      bool shared_cut_rejected = false;
      auto quarantinePlan = [&](const HoldPlan& plan, const std::vector<ieco::PinId>& loads) {
        if (plan.is_shared_cut) {
          quarantined_shared_nets.insert(plan.net);
          for (ieco::PinId lp : loads) quarantined_pins.insert(lp);
          shared_cut_rejected = true;
          return;
        }
        for (ieco::PinId ep : plan.orig_eps) quarantined_pins.insert(ep);
        for (ieco::PinId lp : loads) quarantined_pins.insert(lp);
      };

      // Recursive batched executor with binary-split rollback on timing/slew failure.
      // Amortizes structural OpenSTA updateIncremental() over up to 64 net-disjoint buffers
      // per round (64x faster than per-buffer TrialScope!) while preserving exact per-pin
      // Setup WNS Firewall, Slew Guard, and Hold-Gain verification.
      std::function<void(std::vector<PreparedPlan>&)> executeHoldBatch =
          [&](std::vector<PreparedPlan>& batch) {
            if (batch.empty() || res.inserted_buffers >= eff_max_bufs ||
                res.inserted_buffers >= pass_buf_limit) {
              return;
            }
            if (currentUtil() >= eff_max_utilization) return;

            const bool is_tradeoff_batch = batch.front().plan->is_tradeoff;
            const bool is_upstream_batch = batch.front().plan->is_upstream;
            auto phaseRbCount = [&]() -> uint32_t& {
              if (is_tradeoff_batch) return pass_rb_tradeoff;
              if (is_upstream_batch) return pass_rb_upstream;
              return pass_rb_zone1;
            };
            const uint32_t phase_rb_cap = is_tradeoff_batch
                                              ? kTradeoffPassRbCap
                                              : (is_upstream_batch ? kUpstreamPassRbCap
                                                                   : kZone1PassRbCap);
            // Enforce phase retry cap at EVERY recursive entry (R03: prevents rollback blowup).
            if (phaseRbCount() >= phase_rb_cap) return;

            const auto m_before = tv.globalMetrics();
            const float global_setup_before = m_before.setup_wns;
            const float global_hold_before = m_before.hold_wns;
            bool batch_fixes_wns_cliff = false;
            for (const auto& pp : batch) {
              if (pp.plan->fixes_wns_cliff) batch_fixes_wns_cliff = true;
            }

            // Re-validate live loads & pre-buffer baselines right before this batch.
            // Allow multiple disjoint-load Zone-1 sibling clusters on the same high-fanout net
            // in one atomic batch while keeping upstream/tradeoff plans net-unique.
            std::vector<PreparedPlan> active;
            active.reserve(batch.size());
            std::unordered_set<ieco::NetId> batch_nets;
            std::unordered_set<ieco::PinId> batch_loads;
            for (auto& pp : batch) {
              if (!dv.isNetAlive(pp.plan->net)) continue;
              const bool allow_same_net = !pp.plan->is_tradeoff && !pp.plan->is_upstream;
              if (!allow_same_net && !batch_nets.insert(pp.plan->net).second) continue;
              std::vector<ieco::PinId> live;
              live.reserve(pp.plan->loads.size());
              bool load_conflict = false;
              for (ieco::PinId lp : pp.plan->loads) {
                if (dv.isPinAlive(lp) && dv.pinNet(lp) == pp.plan->net) {
                  if (batch_loads.count(lp) > 0) {
                    load_conflict = true;
                    break;
                  }
                  live.push_back(lp);
                }
              }
              if (load_conflict || live.empty()) continue;
              float lh_before = std::numeric_limits<float>::infinity();
              pp.per_load_before.clear();
              pp.per_load_before.reserve(live.size());
              for (ieco::PinId lp : live) {
                const float lsi = tv.pinWorstSlack(lp, ieco::CornerMode::kLate);
                lh_before = std::min(lh_before, pp.plan->loadHoldSlack(tv, lp));
                const float slw =
                    std::max(tv.pinSlew(lp, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                             tv.pinSlew(lp, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
                pp.per_load_before.push_back({lsi, slw});
              }
              const float live_plan_target = std::max(eff_hold_target, pp.plan->target_hold_s);
              if (std::isfinite(lh_before) &&
                  (pp.plan->is_tradeoff ? !detail::isHoldViolating(lh_before)
                                        : (lh_before >= live_plan_target))) {
                continue;  // Already closed by earlier batch!
              }
              if (pp.tier_idx < pp.tiers.size()) {
                for (ieco::PinId lp : live) batch_loads.insert(lp);
                pp.live_loads = std::move(live);
                pp.load_hold_before = lh_before;
                active.push_back(std::move(pp));
              }
            }
            if (active.empty()) return;

            struct InsertedRec {
              PreparedPlan pp;
              ieco::BufferInsertionResult ins;
            };
            std::vector<InsertedRec> inserted;
            inserted.reserve(active.size());
            std::vector<PreparedPlan> disp_fallback;
            std::unordered_map<ieco::NetId, analysis::SavedNetRc> orig_rc_snaps;
            std::unordered_map<ieco::NetId, int64_t> orig_hpwls;
            std::unordered_map<ieco::PinId, ieco::PointDbu> orig_pin_locs;
            std::unordered_set<ieco::NetId> affected_hold_nets;
            std::unordered_set<ieco::NetId> moved_neighbor_nets;
            std::unordered_set<ieco::NetId> batch_dirty_gr_nets;
            std::vector<ieco::NetId> created_nets;
            const int64_t small_disp_thresh =
                static_cast<int64_t>(std::max(1, dv.siteWidthDbu())) * 2;
            const bool prop_clk = tv.isPropagatedClock();

            auto snapshotNetOnce = [&](ieco::NetId nid) {
              if (nid == ieco::kInvalidId || !dv.isNetAlive(nid)) return;
              if (!prop_clk && dv.isClockNet(nid)) return;
              if (orig_rc_snaps.find(nid) != orig_rc_snaps.end()) return;
              orig_rc_snaps.emplace(nid, parasitics.snapshotNetRc(nid));
              orig_hpwls.emplace(nid, computeNetHpwlDbu(dv, nid));
              for (ieco::PinId p : dv.netPins(nid)) {
                if (dv.isPinAlive(p)) orig_pin_locs.try_emplace(p, dv.pinLocation(p));
              }
            };
            auto snapshotIncidentNets = [&](ieco::InstId iid) {
              if (!dv.isInstAlive(iid)) return;
              for (ieco::PinId p : dv.instPins(iid)) {
                if (!dv.isPinAlive(p)) continue;
                const ieco::NetId nid = dv.pinNet(p);
                if (nid == ieco::kInvalidId || !dv.isNetAlive(nid)) continue;
                const bool is_clk = dv.isClockNet(nid);
                if (is_clk && !prop_clk) continue;
                if (!is_clk && dv.pinDir(p) != ieco::PinDir::kOutput &&
                    dv.netPins(nid).size() > 128) {
                  continue;
                }
                snapshotNetOnce(nid);
              }
            };

            bool batch_committed = false;
            bool batch_had_slew_reg = false;
            bool batch_only_hold_no_gain = false;
            bool batch_only_hold_reg = false;
            double pending_dbu2 = 0.0;
            {
              ieco::EcoTransaction batch_tx(dv);
              if (abacus && abacus->active()) abacus->beginTx();

              for (auto& pp : active) {
                if (res.inserted_buffers + inserted.size() >=
                    std::min(eff_max_bufs, pass_buf_limit)) {
                  break;
                }
                if (currentUtil() >= eff_max_utilization) break;

                // Keep already placed items and try a smaller validated tier
                // before skipping a plan. Only committed batches spend area.
                const size_t first_tier = pp.tier_idx;
                while (pp.tier_idx < pp.tiers.size() &&
                       !analysis::fitsAreaChange(remaining_dbu2 - pending_dbu2,
                           dv.masterSize(pp.tiers[pp.tier_idx]).area())) {
                  ++pp.tier_idx;
                }
                if (pp.tier_idx == pp.tiers.size()) continue;
                if (pp.tier_idx != first_tier) ++res.tier_fallbacks;
                const ieco::MasterId buf_mid = pp.tiers[pp.tier_idx];
                snapshotNetOnce(pp.plan->net);
                const auto pre_net_rc = orig_rc_snaps.at(pp.plan->net);
                const size_t pre_net_pin_cnt = dv.netPins(pp.plan->net).size();
                const ieco::PointDbu orig_single_load_loc =
                    (pp.live_loads.size() == 1 && dv.isPinAlive(pp.live_loads.front()))
                        ? dv.pinLocation(pp.live_loads.front())
                        : pp.desired_loc;

                // Per-item nested transaction for placement + bounded Abacus displacement check
                // so a single crowded site NEVER forces rollback of the other 63 buffers!
                ieco::EcoTransaction item_tx(dv);
                item_tx.preserveNetPinOrder(pp.plan->net);
                if (abacus && abacus->active()) abacus->beginTx();

                ieco::PointDbu place_loc = pp.desired_loc;
                bool site_ok = true;
                const bool is_neg_hold_plan = detail::isHoldViolating(pp.load_hold_before);
                const bool is_mandatory_safety_plan =
                    !is_neg_hold_plan && safety_floor > 0.0f && pp.load_hold_before < safety_floor &&
                    cur_util < opts.positive_margin_max_utilization;
                const double eff_cushion_dens_cap = is_mandatory_safety_plan ? 0.96 : 0.92;
                const bool has_fixed_load = std::any_of(
                    pp.live_loads.begin(), pp.live_loads.end(), [&](ieco::PinId lp) {
                      if (!dv.isPinAlive(lp)) return false;
                      if (dv.pinIsIoPort(lp)) return true;
                      const ieco::InstId li = dv.pinInst(lp);
                      return li != ieco::kInvalidId && dv.isInstAlive(li) &&
                             (dv.isInstFixed(li) || dv.isInstProtected(li));
                    });
                int64_t eff_buf_disp_dbu = detail::computeEffectiveHoldBufDispDbu(
                    is_neg_hold_plan, has_fixed_load, cur_util, max_buf_disp_dbu, row_h,
                    /*halo_anchor_dist_dbu=*/0, is_mandatory_safety_plan);
                ieco::PointDbu cushion_anchor_loc = pp.desired_loc;
                const bool retry_clamp_nb = !is_neg_hold_plan && wave.post_gr_setup_retries >= 2u;
                const int64_t eff_neighbor_disp_dbu =
                    is_neg_hold_plan
                        ? ((cur_util >= 0.92)
                               ? std::max<int64_t>(max_neighbor_disp_dbu, static_cast<int64_t>(24) * row_h)
                               : max_neighbor_disp_dbu)
                        : std::min<int64_t>(
                              max_neighbor_disp_dbu,
                              (is_mandatory_safety_plan && !retry_clamp_nb ? 4LL : 2LL) * row_h);
                if (abacus && abacus->active()) {
                  const int32_t bw = dv.masterSize(buf_mid).w;
                  auto site_dist = [&](ieco::PointDbu loc) -> int64_t {
                    return std::abs(int64_t(loc.x) - pp.desired_loc.x) +
                           std::abs(int64_t(loc.y) - pp.desired_loc.y);
                  };
                  if (!is_neg_hold_plan) {
                    // Positive-margin hold buffering is gated
                    // by local free physical site availability & zero local GR congestion.
                    // For recessed fixed macro / IO-pad loads whose pins sit inside a blockage
                    // halo (> 4 rows from the nearest legal stdcell row), bias the search seed
                    // toward the net driver (zero extra Manhattan HPWL!) and try lower-density
                    // pockets first so wide macro buses spread across open rows instead of piling
                    // up in the 1-row pin-access channel right at the macro edge!
                    ieco::PointDbu search_pt = pp.desired_loc;
                    if (has_fixed_load) {
                      const ieco::PinId drv_p = dv.netDriverPin(pp.plan->net);
                      if (drv_p != ieco::kInvalidId && dv.isPinAlive(drv_p)) {
                        const auto dl = dv.pinLocation(drv_p);
                        const int64_t dx = static_cast<int64_t>(dl.x) - pp.desired_loc.x;
                        const int64_t dy = static_cast<int64_t>(dl.y) - pp.desired_loc.y;
                        const int64_t manh = std::abs(dx) + std::abs(dy);
                        if (manh > static_cast<int64_t>(4) * row_h) {
                          const double frac =
                              std::min(0.5, static_cast<double>(static_cast<int64_t>(36) * row_h) /
                                                static_cast<double>(manh));
                          search_pt = {
                              static_cast<int32_t>(pp.desired_loc.x +
                                                   static_cast<int64_t>(std::llround(dx * frac))),
                              static_cast<int32_t>(pp.desired_loc.y +
                                                   static_cast<int64_t>(std::llround(dy * frac)))};
                        }
                      }
                    }
                    legalizer::IncrementalAbacus::PlacementFeasibility feas;
                    feas.place_buf_ok = false;
                    if (!has_fixed_load) {
                      feas = abacus->queryBufferSite(search_pt.x, search_pt.y, bw,
                                                     std::max(row_h * 4, bw * 4), 0.92);
                      if (is_mandatory_safety_plan && !feas.place_buf_ok) {
                        feas = abacus->queryBufferSite(search_pt.x, search_pt.y, bw,
                                                       std::max(row_h * 8, bw * 6), 0.95);
                      }
                      if (is_mandatory_safety_plan && !feas.place_buf_ok) {
                        feas = abacus->queryBufferSite(search_pt.x, search_pt.y, bw,
                                                       std::max(row_h * 16, bw * 10), 0.96);
                      }
                    } else {
                      static constexpr double kFixedDensTiers[3] = {0.60, 0.80, 0.92};
                      const int32_t rad_tiers[4] = {
                          std::max(row_h * 4, bw * 4), std::max(row_h * 16, bw * 12),
                          std::max(row_h * 48, bw * 24), std::max(row_h * 96, bw * 40)};
                      for (double dens_lim : kFixedDensTiers) {
                        for (int32_t rad : rad_tiers) {
                          feas = abacus->queryBufferSite(search_pt.x, search_pt.y, bw, rad, dens_lim);
                          if (feas.place_buf_ok) break;
                        }
                        if (feas.place_buf_ok) break;
                      }
                      if (!feas.place_buf_ok &&
                          (search_pt.x != pp.desired_loc.x || search_pt.y != pp.desired_loc.y)) {
                        for (int32_t rad : rad_tiers) {
                          feas = abacus->queryBufferSite(pp.desired_loc.x, pp.desired_loc.y, bw,
                                                         rad, 0.92);
                          if (feas.place_buf_ok) break;
                        }
                      }
                    }
                    place_loc = {feas.snapped_x, feas.snapped_y};
                    const int64_t raw_dist = site_dist(place_loc);
                    if (has_fixed_load && feas.place_buf_ok) {
                      cushion_anchor_loc = place_loc;
                      eff_buf_disp_dbu = detail::computeEffectiveHoldBufDispDbu(
                          /*is_neg_hold_plan=*/false, /*has_fixed_load=*/true, cur_util,
                          max_buf_disp_dbu, row_h, raw_dist, is_mandatory_safety_plan);
                    }
                    const int64_t anchor_dist =
                        std::abs(int64_t(place_loc.x) - cushion_anchor_loc.x) +
                        std::abs(int64_t(place_loc.y) - cushion_anchor_loc.y);
                    const float loc_ovf =
                        gr_attached ? std::max(0.0f, session.routing().congestionOverflowAt(place_loc))
                                    : 0.0f;
                    site_ok = (raw_dist <= eff_buf_disp_dbu) &&
                              detail::holdCushionLocalSiteAllowed(
                                  /*is_neg_hold_plan=*/false, feas.place_buf_ok, feas.local_density,
                                  loc_ovf, anchor_dist, /*max_neighbor_disp_dbu=*/0, row_h,
                                  eff_cushion_dens_cap, is_mandatory_safety_plan);
                  } else {
                    const double tier3_dens = (cur_util >= 0.90) ? 0.975 : 0.95;
                    auto feas = abacus->queryBufferSite(pp.desired_loc.x, pp.desired_loc.y, bw,
                                                        std::max(row_h * 4, bw * 4), 0.90);
                    if (!feas.place_buf_ok) {
                      feas = abacus->queryBufferSite(pp.desired_loc.x, pp.desired_loc.y, bw,
                                                     std::max(row_h * 8, bw * 6), 0.94);
                    }
                    if (!feas.place_buf_ok) {
                      feas = abacus->queryBufferSite(pp.desired_loc.x, pp.desired_loc.y, bw,
                                                     std::max(row_h * 12, bw * 8), tier3_dens);
                    }
                    if (!feas.place_buf_ok) {
                      feas = abacus->queryBufferSite(pp.desired_loc.x, pp.desired_loc.y, bw,
                                                     std::max(row_h * 24, bw * 12), 0.96);
                    }
                    if (!feas.place_buf_ok) {
                      feas = abacus->queryBufferSite(pp.desired_loc.x, pp.desired_loc.y, bw,
                                                     std::max(row_h * 36, bw * 16), 0.985);
                    }
                    if (!feas.place_buf_ok) {
                      feas = abacus->queryBufferSite(pp.desired_loc.x, pp.desired_loc.y, bw,
                                                     std::max(row_h * 44, bw * 20), 0.995);
                    }
                    if (!feas.place_buf_ok && has_fixed_load) {
                      feas = abacus->queryBufferSite(pp.desired_loc.x, pp.desired_loc.y, bw,
                                                     std::max(row_h * 96, bw * 40), 0.995);
                    }
                    auto site_fits = [&](ieco::PointDbu loc) {
                      return site_dist(loc) <= eff_buf_disp_dbu &&
                             (!gr_attached || session.routing().congestionOverflowAt(loc) <= 2.0f);
                    };
                    place_loc = {feas.snapped_x, feas.snapped_y};
                    site_ok = feas.place_buf_ok && site_fits(place_loc);
                    if (!site_ok) {
                      const double ring_max_dens = 0.985;
                      const int32_t step = std::max(row_h * 3, bw * 3);
                      const int32_t snap_r = std::max(row_h * 2, bw * 2);
                      bool found_min = false;
                      float best_ovf = std::numeric_limits<float>::infinity();
                      int64_t best_d = std::numeric_limits<int64_t>::max();
                      ieco::PointDbu best_pt{};
                      if (feas.place_buf_ok && site_dist(place_loc) <= eff_buf_disp_dbu) {
                        found_min = true;
                        best_ovf = gr_attached ? std::max(0.0f, session.routing().congestionOverflowAt(place_loc)) : 0.0f;
                        best_d = site_dist(place_loc);
                        best_pt = place_loc;
                      }
                      for (int ring = 1; ring <= 3 && !site_ok; ++ring) {
                        static constexpr int kDx[8] = {1, -1, 0, 0, 1, -1, 1, -1};
                        static constexpr int kDy[8] = {0, 0, 1, -1, 1, 1, -1, -1};
                        for (int d = 0; d < 8; ++d) {
                          const int32_t px = pp.desired_loc.x + kDx[d] * ring * step;
                          const int32_t py = pp.desired_loc.y + kDy[d] * ring * step;
                          if (std::abs(int64_t(px) - pp.desired_loc.x) +
                                  std::abs(int64_t(py) - pp.desired_loc.y) >
                              eff_buf_disp_dbu + snap_r) {
                            continue;
                          }
                          if (gr_attached && session.routing().congestionOverflowAt({px, py}) >
                                                 std::max(2.0f, best_ovf)) {
                            continue;
                          }
                          const auto f2 = abacus->queryBufferSite(px, py, bw, snap_r, ring_max_dens);
                          if (!f2.place_buf_ok) continue;
                          const ieco::PointDbu cand{f2.snapped_x, f2.snapped_y};
                          const int64_t dist = site_dist(cand);
                          if (dist > eff_buf_disp_dbu) continue;
                          if (site_fits(cand)) {
                            place_loc = cand;
                            site_ok = true;
                            break;
                          }
                          if (gr_attached) {
                            const float ovf = std::max(0.0f, session.routing().congestionOverflowAt(cand));
                            if (!found_min || ovf + 1e-3f < best_ovf ||
                                (std::abs(ovf - best_ovf) <= 1e-3f && dist < best_d)) {
                              found_min = true;
                              best_ovf = ovf;
                              best_d = dist;
                              best_pt = cand;
                            }
                          }
                        }
                      }
                      if (!site_ok && found_min) {
                        place_loc = best_pt;
                        site_ok = true;
                      }
                    }
                    // Final direct Abacus insertion fallback for genuine negative hold on dense
                    // floorplans where 5-row localDensityAt() > 0.995 even though a legal local
                    // shift exists within max_neighbor_disp_dbu!
                    if (!site_ok &&
                        (!gr_attached || session.routing().congestionOverflowAt(pp.desired_loc) <= 2.0f)) {
                      place_loc = pp.desired_loc;
                      site_ok = true;
                    }
                  }
                } else if (!is_neg_hold_plan && gr_attached &&
                           session.routing().congestionOverflowAt(place_loc) > 0.0f) {
                  site_ok = false;
                }
                if (!site_ok) {
                  ++res.disp_rollbacks;
                  if (abacus && abacus->active()) abacus->rollbackTx();
                  item_tx.rollback();
                  const int32_t cur_bw = dv.masterSize(buf_mid).w;
                  size_t next_idx = pp.tiers.size();
                  for (size_t ti = pp.tier_idx + 1; ti < pp.tiers.size(); ++ti) {
                    if (dv.masterSize(pp.tiers[ti]).w < cur_bw) {
                      next_idx = ti;
                      break;
                    }
                  }
                  if (next_idx < pp.tiers.size()) {
                    ++res.tier_fallbacks;
                    pp.tier_idx = next_idx;
                    disp_fallback.push_back(std::move(pp));
                  } else {
                    quarantinePlan(*pp.plan, pp.live_loads);
                  }
                  continue;
                }

                ieco::BufferInsertionOptions bopts;
                bopts.location = place_loc;
                bopts.buffer_name_prefix =
                    pp.plan->is_upstream ? "hold_up_buf"
                                         : (pp.plan->is_tradeoff ? "hold_tr_buf" : "hold_buf");
                bopts.net_name_prefix = "hold_net";
                // Earlier edits in this batch may have changed the net or moved a load.
                if (!isSafeHoldBufferNet(dv, tv, pp.plan->net) ||
                    !std::all_of(pp.live_loads.begin(), pp.live_loads.end(), [&](ieco::PinId lp) {
                      return isSafeHoldBufferSink(dv, tv, pp.plan->net, lp);
                    })) {
                  if (abacus && abacus->active()) abacus->rollbackTx();
                  item_tx.rollback();
                  continue;
                }
                const auto ins = dv.insertBuffer(pp.plan->net, pp.live_loads, buf_mid, bopts);
                if (!ins.ok()) {
                  if (abacus && abacus->active()) abacus->rollbackTx();
                  item_tx.rollback();
                  continue;
                }

                bool disp_ok = true;
                std::vector<ieco::InstId> displaced_neighbors;
                if (abacus && abacus->active()) {
                  if (!abacus->insertCell(ins.buffer, place_loc.x, place_loc.y)) {
                    disp_ok = false;
                  } else {
                    const auto pend = abacus->pendingInsts();
                    std::vector<std::pair<ieco::InstId, ieco::PointDbu>> pre_locs;
                    pre_locs.reserve(pend.size());
                    for (ieco::InstId pid : pend) {
                      if (pid != ins.buffer && dv.isInstAlive(pid)) {
                        pre_locs.emplace_back(pid, dv.instLocation(pid));
                        snapshotIncidentNets(pid);
                      }
                    }
                    abacus->applyPendingToDb();
                    if (!abacus->verifyTouchedSubrows()) {
                      disp_ok = false;
                    } else {
                      int64_t max_move_dbu = 0;
                      for (const auto& [pid, old_loc] : pre_locs) {
                        const auto nl = dv.instLocation(pid);
                        const int64_t d =
                            std::abs(static_cast<int64_t>(nl.x) - static_cast<int64_t>(old_loc.x)) +
                            std::abs(static_cast<int64_t>(nl.y) - static_cast<int64_t>(old_loc.y));
                        max_move_dbu = std::max(max_move_dbu, d);
                        if (d > small_disp_thresh) displaced_neighbors.push_back(pid);
                      }
                      const auto buf_loc = dv.instLocation(ins.buffer);
                      const int64_t buf_disp =
                          std::abs(static_cast<int64_t>(buf_loc.x) -
                                   static_cast<int64_t>(pp.desired_loc.x)) +
                          std::abs(static_cast<int64_t>(buf_loc.y) -
                                   static_cast<int64_t>(pp.desired_loc.y));
                      const int64_t anchor_disp =
                          std::abs(static_cast<int64_t>(buf_loc.x) -
                                   static_cast<int64_t>(cushion_anchor_loc.x)) +
                          std::abs(static_cast<int64_t>(buf_loc.y) -
                                   static_cast<int64_t>(cushion_anchor_loc.y));
                      if (max_move_dbu > eff_neighbor_disp_dbu || buf_disp > eff_buf_disp_dbu) {
                        disp_ok = false;
                      } else if (!is_neg_hold_plan && buf_loc != place_loc) {
                        // Abacus may have shifted the buffer away from its approved site.
                        const int width = std::max(dv.siteWidthDbu(), dv.masterSize(buf_mid).w);
                        const double density = abacus->localDensityAt(
                            buf_loc.x, buf_loc.y, std::max(3 * row_h, 4 * width), 2);
                        const float overflow =
                            gr_attached ? session.routing().congestionOverflowAt(buf_loc) : 0.0f;
                        disp_ok = detail::holdCushionLocalSiteAllowed(
                            false, true, density, overflow, anchor_disp, max_move_dbu, row_h,
                            eff_cushion_dens_cap, is_mandatory_safety_plan);
                      }
                    }
                  }
                }

                if (!disp_ok) {
                  ++res.disp_rollbacks;
                  if (abacus && abacus->active()) abacus->rollbackTx();
                  item_tx.rollback();
                  // Skip to the first STRICTLY NARROWER tier (retrying equal/wider tiers at the
                  // exact same crowded site wastes Abacus rollbacks without improving legality!).
                  const int32_t cur_bw = dv.masterSize(buf_mid).w;
                  size_t next_idx = pp.tiers.size();
                  for (size_t ti = pp.tier_idx + 1; ti < pp.tiers.size(); ++ti) {
                    if (dv.masterSize(pp.tiers[ti]).w < cur_bw) {
                      next_idx = ti;
                      break;
                    }
                  }
                  if (next_idx < pp.tiers.size()) {
                    ++res.tier_fallbacks;
                    pp.tier_idx = next_idx;
                    disp_fallback.push_back(std::move(pp));
                  } else {
                    quarantinePlan(*pp.plan, pp.live_loads);
                  }
                  continue;
                }

                if (abacus && abacus->active()) abacus->commitTx();
                item_tx.commit();
                pending_dbu2 += dv.masterSize(buf_mid).area();
                if (ins.output_net != ieco::kInvalidId) created_nets.push_back(ins.output_net);
                for (ieco::InstId mi : displaced_neighbors) {
                  if (!dv.isInstAlive(mi)) continue;
                  for (ieco::PinId p : dv.instPins(mi)) {
                    if (!dv.isPinAlive(p)) continue;
                    const ieco::NetId nid = dv.pinNet(p);
                    if (nid == ieco::kInvalidId || !dv.isNetAlive(nid)) continue;
                    const bool is_clk = dv.isClockNet(nid);
                    if (is_clk && !prop_clk) continue;
                    if (is_clk || dv.pinDir(p) == ieco::PinDir::kOutput ||
                        dv.netPins(nid).size() <= 128) {
                      moved_neighbor_nets.insert(nid);
                    }
                  }
                }
                // Update hold-buffer nets: in Post-GR, preserve the exact 3D GR RC tree on
                // multi-fanout parent nets by rebinding load -> hold_buf/A so sibling loads
                // NEVER suffer a fake 3D->2D early wire-delay cliff!
                bool preserved_parent_gr = false;
                if (gr_attached && pp.live_loads.size() == 1 && pre_net_pin_cnt > 2 &&
                    pre_net_rc.had_rc && ins.input_pin != ieco::kInvalidId &&
                    affected_hold_nets.count(pp.plan->net) == 0) {
                  analysis::SavedNetRc adj = pre_net_rc;
                  const bool ok_late =
                      rebindSinglePinInRcTree(adj.tree, pp.live_loads.front(), ins.input_pin);
                  if (adj.has_early_rc) {
                    rebindSinglePinInRcTree(adj.early_tree, pp.live_loads.front(), ins.input_pin);
                  }
                  if (ok_late) {
                    const auto in_loc = dv.pinLocation(ins.input_pin);
                    const int64_t pin_disp =
                        std::abs(static_cast<int64_t>(in_loc.x) -
                                 static_cast<int64_t>(orig_single_load_loc.x)) +
                        std::abs(static_cast<int64_t>(in_loc.y) -
                                 static_cast<int64_t>(orig_single_load_loc.y));
                    if (pin_disp > small_disp_thresh) {
                      const int64_t orig_hpwl = orig_hpwls[pp.plan->net];
                      const int64_t cur_hpwl = computeNetHpwlDbu(dv, pp.plan->net);
                      const std::pair<ieco::PinId, int64_t> moved_pair{ins.input_pin, pin_disp};
                      preserved_parent_gr = parasitics.applyIncrementalDisplacementRc(
                          pp.plan->net, adj, orig_hpwl, cur_hpwl, {&moved_pair, 1});
                    } else {
                      parasitics.restoreNetRc(adj);
                      preserved_parent_gr = true;
                    }
                  }
                }
                for (ieco::NetId anet : ins.affected_nets) {
                  affected_hold_nets.insert(anet);
                  if (gr_attached) batch_dirty_gr_nets.insert(anet);
                  if (preserved_parent_gr && anet == pp.plan->net) {
                    tv.markDirtyNet(anet);
                    continue;
                  }
                  parasitics.estimateNetPlacementRc(anet, /*apply_spef_scale=*/true);
                  tv.markDirtyNet(anet);
                }
                inserted.push_back({std::move(pp), ins});
              }

              // Refresh RC on ALL Abacus-displaced neighbor nets (including moved FF clock
              // nets when clocks are propagated!) BEFORE the batch Setup WNS Firewall runs!
              // Note: `tv.markDirtyNet(nid)` propagates the moved clock-net RC incrementally
              // in OpenSTA without calling full-chip `setPropagatedClock(true)` on every batch!
              if (!inserted.empty() && !moved_neighbor_nets.empty()) {
                std::vector<std::pair<ieco::PinId, int64_t>> moved_pin_disps;
                for (ieco::NetId nid : moved_neighbor_nets) {
                  if (affected_hold_nets.count(nid) > 0 || !dv.isNetAlive(nid)) continue;
                  const bool is_clk = dv.isClockNet(nid) || tv.isClockNet(nid);
                  if (is_clk && !prop_clk) continue;
                  moved_pin_disps.clear();
                  int64_t max_pin_disp = 0;
                  for (ieco::PinId p : dv.netPins(nid)) {
                    if (!dv.isPinAlive(p)) continue;
                    auto oit = orig_pin_locs.find(p);
                    if (oit == orig_pin_locs.end()) continue;
                    const auto cl = dv.pinLocation(p);
                    const int64_t d =
                        std::abs(static_cast<int64_t>(cl.x) - static_cast<int64_t>(oit->second.x)) +
                        std::abs(static_cast<int64_t>(cl.y) - static_cast<int64_t>(oit->second.y));
                    if (d > 0) {
                      moved_pin_disps.emplace_back(p, d);
                      max_pin_disp = std::max(max_pin_disp, d);
                    }
                  }
                  if (max_pin_disp > small_disp_thresh) {
                    if (gr_attached) {
                      auto snap_it = orig_rc_snaps.find(nid);
                      auto hpwl_it = orig_hpwls.find(nid);
                      const int64_t orig_hpwl =
                          (hpwl_it != orig_hpwls.end()) ? hpwl_it->second : 0;
                      const int64_t cur_hpwl = computeNetHpwlDbu(dv, nid);
                      if (snap_it == orig_rc_snaps.end() ||
                          !parasitics.applyIncrementalDisplacementRc(
                              nid, snap_it->second, orig_hpwl, cur_hpwl, moved_pin_disps)) {
                        parasitics.estimateNetPlacementRc(nid, /*apply_spef_scale=*/true);
                      }
                      batch_dirty_gr_nets.insert(nid);
                    } else {
                      parasitics.estimateNetPlacementRc(nid, /*apply_spef_scale=*/true);
                    }
                    tv.markDirtyNet(nid);
                  }
                }
              }

              if (inserted.empty()) {
                if (abacus && abacus->active()) abacus->rollbackTx();
                batch_tx.rollback();
              } else {
                // ONE authoritative incremental STA propagation for the entire batch!
                tv.updateIncremental();
                const auto m_after_det = tv.globalMetricsDetailed();
                const auto& m_after = m_after_det.metrics;
                const float global_setup_after = m_after.setup_wns;
                const float global_hold_after = m_after.hold_wns;

                // 1. Batch-level Cumulative Setup WNS & TNS Firewall
                bool global_setup_violated = false;
                if (!opts.allow_setup_violations) {
                  const float batch_r2r_after =
                      has_r2r_setup_guard ? detail::computeRawReg2RegSetupWns(dv, tv)
                                          : std::numeric_limits<float>::infinity();
                  if (is_tradeoff_batch) {
                    const bool actually_improved_hold_wns =
                        batch_fixes_wns_cliff && (global_hold_after > global_hold_before + 1e-12f);
                    const float allowed_wns_drop =
                        actually_improved_hold_wns ? max_tradeoff_wns_drop : global_wns_tol;
                    const float cumulative_wns_floor =
                        std::min(initial_setup_wns, opts.setup_margin_s) - allowed_wns_drop;
                    const float local_wns_floor =
                        std::min(global_setup_before, opts.setup_margin_s) - allowed_wns_drop;
                    const bool tns_budget_hit =
                        std::isfinite(m_after.setup_tns) && std::isfinite(initial_setup_tns) &&
                        (m_after.setup_tns < initial_setup_tns - tns_guards.tradeoff_cum_budget_s);
                    const bool r2r_batch_viol = detail::physHoldReg2RegViolated(
                        initial_raw_r2r_wns, initial_setup_wns, batch_r2r_after,
                        opts.setup_margin_s, /*is_tradeoff=*/true, /*is_cushion_only=*/false,
                        allowed_wns_drop, r2r_guard_tol);
                    global_setup_violated = (global_setup_after < cumulative_wns_floor) ||
                                            (global_setup_after < local_wns_floor) ||
                                            tns_budget_hit || r2r_batch_viol;
                  } else {
                    const float cumulative_wns_floor =
                        std::min(initial_setup_wns, opts.setup_margin_s) - global_wns_tol;
                    const bool batch_tns_reg =
                        std::isfinite(m_after.setup_tns) && std::isfinite(m_before.setup_tns) &&
                        (m_after.setup_tns < m_before.setup_tns - tns_guards.safe_batch_tol_s);
                    const bool cum_tns_reg =
                        std::isfinite(m_after.setup_tns) && std::isfinite(initial_setup_tns) &&
                        (m_after.setup_tns < initial_setup_tns - tns_guards.safe_cum_budget_s);
                    // Protect both global and reg2reg setup across the entire buffer wave.
                    const bool is_cushion_batch = (global_hold_before >= 0.0f);
                    const float cushion_setup_tol =
                        detail::computePostGrPassR2rTol(initial_raw_setup_wns, 1.5e-12f);
                    const float cushion_r2r_tol =
                        is_cushion_batch
                            ? detail::computePostGrPassR2rTol(initial_raw_r2r_wns, r2r_guard_tol)
                            : r2r_guard_tol;
                    const float cushion_raw_floor = detail::holdCushionProtectedSetupFloor(
                        opts.setup_margin_s + wave.post_gr_setup_guard_s, initial_raw_setup_wns);
                    const bool cushion_raw_reg =
                        is_cushion_batch && (initial_raw_setup_wns > 0.0f) &&
                        std::isfinite(m_after_det.raw_setup_wns) &&
                        (m_after_det.raw_setup_wns < cushion_raw_floor - cushion_setup_tol);
                    const bool r2r_batch_viol = detail::physHoldReg2RegViolated(
                        initial_raw_r2r_wns, initial_setup_wns, batch_r2r_after,
                        opts.setup_margin_s, /*is_tradeoff=*/false, is_cushion_batch,
                        global_wns_tol, cushion_r2r_tol, physical_r2r_allow);
                    global_setup_violated =
                        ((global_setup_after < global_setup_before - global_wns_tol) &&
                         (global_setup_after < opts.setup_margin_s)) ||
                        (global_setup_after < cumulative_wns_floor) ||
                        batch_tns_reg || cum_tns_reg || cushion_raw_reg || r2r_batch_viol;
                  }
                }

                // 1b. Global Hold WNS Non-Regression Floor: a hold-repair batch MUST NEVER
                // worsen global hold WNS (e.g. via Abacus neighbor displacement or wire shift!),
                // except for transient load-reduction speedup on active unbuffered siblings of a
                // high-fanout net we just partially buffered while strictly improving hold TNS.
                bool global_hold_regressed =
                    std::isfinite(global_hold_before) && std::isfinite(global_hold_after) &&
                    (global_hold_after < global_hold_before - 1.5e-12f);

                // 2. Per-item Slew Guard, Hold-Gain Guard, and Per-Load Setup Non-Regression Guard
                bool any_slew_regressed = false;
                bool any_per_load_setup_failed = false;
                bool any_hold_no_gain = false;
                for (const auto& rec : inserted) {
                  const auto out = rec.ins.output_pin;
                  const float out_limit = tv.pinMaxSlewLimit(out);
                  const float out_slew =
                      std::max(tv.pinSlew(out, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                               tv.pinSlew(out, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
                  const bool rated_output = std::isfinite(out_limit) && out_limit > 0.0f;
                  bool item_slew_bad = !std::isfinite(out_slew) ||
                                       (rated_output && out_slew > out_limit);
                  bool per_load_setup_bad = false;
                  float load_hold_after = std::numeric_limits<float>::infinity();
                  for (size_t li = 0; li < rec.pp.live_loads.size(); ++li) {
                    const ieco::PinId lp = rec.pp.live_loads[li];
                    const float slw_after =
                        std::max(tv.pinSlew(lp, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                                 tv.pinSlew(lp, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
                    const float slw_limit = tv.pinMaxSlewLimit(lp);
                    const auto& before = rec.pp.per_load_before[li];
                    const bool rated_load = std::isfinite(slw_limit) && slw_limit > 0.0f;
                    // Liberty output defaults do not constrain input pins. Use
                    // the buffer rating only to scale the relative-growth guard
                    // for an unrated sink. A tiny initial slew can otherwise
                    // veto a legal buffer even on a lightly loaded net.
                    const float reference = rated_load ? slw_limit : out_limit;
                    const bool grew = before.slew > 0.0f && slw_after > 1.20f * before.slew;
                    if (!std::isfinite(slw_after) || (rated_load && slw_after > slw_limit) ||
                        (grew && ((!rated_load && !rated_output) ||
                                  slw_after > 0.5f * reference))) {
                      item_slew_bad = true;
                    }
                    const float ls_after_i = tv.pinWorstSlack(lp, ieco::CornerMode::kLate);
                    const float ls_before_i = before.setup;
                    if (std::isfinite(ls_before_i) && !std::isfinite(ls_after_i)) {
                      per_load_setup_bad = true;
                    } else if (!opts.allow_setup_violations && !rec.pp.plan->is_tradeoff &&
                               std::isfinite(ls_after_i) && std::isfinite(ls_before_i)) {
                      if (ls_after_i < opts.setup_margin_s + wave.post_gr_setup_guard_s &&
                          ls_after_i < ls_before_i - global_wns_tol) {
                        per_load_setup_bad = true;
                      } else if (has_r2r_setup_guard && !has_pos_initial_r2r &&
                                 ls_before_i >= initial_raw_r2r_wns - r2r_guard_tol &&
                                 ls_after_i < initial_raw_r2r_wns - r2r_guard_tol &&
                                 ls_after_i < ls_before_i - r2r_guard_tol) {
                        per_load_setup_bad = true;
                      }
                    }
                    load_hold_after =
                        std::min(load_hold_after, rec.pp.plan->loadHoldSlack(tv, lp));
                  }
                  if (item_slew_bad) {
                    any_slew_regressed = true;
                    break;
                  }
                  const bool hold_improved =
                      std::isfinite(load_hold_after) && std::isfinite(rec.pp.load_hold_before) &&
                      (load_hold_after > rec.pp.load_hold_before + 1e-12f);
                  if (per_load_setup_bad) {
                    any_per_load_setup_failed = true;
                    break;
                  }
                  if (!hold_improved) {
                    any_hold_no_gain = true;
                    break;
                  }
                }

                const bool hold_tns_improved =
                    std::isfinite(m_after.hold_tns) && std::isfinite(m_before.hold_tns) &&
                    (m_after.hold_tns > m_before.hold_tns + 1e-12f);
                const bool cushion_sibling_dip =
                    (global_hold_before >= -1e-12f) && std::isfinite(global_hold_after) &&
                    (global_hold_after > -25e-12f);
                if (global_hold_regressed && !global_setup_violated && !any_slew_regressed &&
                    !any_per_load_setup_failed && !any_hold_no_gain &&
                    (hold_tns_improved || cushion_sibling_dip)) {
                  // Allow transient driver load-reduction speedup ONLY when every endpoint whose
                  // hold slack dropped below `global_hold_before - 1.5ps` is an active
                  // (non-quarantined, still-bufferable) sibling fed directly (or via 1 comb hop)
                  // by one of `affected_hold_nets` — never on unrelated/clock-displaced nets!
                  bool only_active_siblings = true;
                  bool saw_worsened_sibling = false;
                  for (ieco::PinId ep : all_eps) {
                    if (!dv.isPinAlive(ep)) continue;
                    const float h_ep = tv.endpointWorstSlack(ep, ieco::CornerMode::kEarly);
                    if (!std::isfinite(h_ep) || h_ep >= global_hold_before - 1.5e-12f) continue;
                    bool on_affected_sibling = false;
                    if (!quarantined_pins.count(ep) && ep_buf_count[ep] < kMaxBufsPerEndpoint) {
                      const ieco::NetId ep_n = dv.pinNet(ep);
                      if (ep_n != ieco::kInvalidId && affected_hold_nets.count(ep_n) > 0) {
                        on_affected_sibling = true;
                      } else if (ep_n != ieco::kInvalidId && dv.isNetAlive(ep_n)) {
                        const ieco::PinId drv_p = dv.netDriverPin(ep_n);
                        if (drv_p != ieco::kInvalidId && dv.isPinAlive(drv_p) &&
                            !dv.pinIsIoPort(drv_p)) {
                          const ieco::InstId di = dv.pinInst(drv_p);
                          if (di != ieco::kInvalidId && dv.isInstAlive(di) &&
                              !dv.isInstSequential(di)) {
                            for (ieco::PinId ip : dv.instPins(di)) {
                              if (!dv.isPinAlive(ip) || dv.pinDir(ip) != ieco::PinDir::kInput ||
                                  tv.isClockPin(ip)) {
                                continue;
                              }
                              const ieco::NetId in_n = dv.pinNet(ip);
                              if (in_n != ieco::kInvalidId && affected_hold_nets.count(in_n) > 0) {
                                on_affected_sibling = true;
                                break;
                              }
                            }
                          }
                        }
                      }
                    }
                    if (!on_affected_sibling) {
                      only_active_siblings = false;
                      break;
                    }
                    saw_worsened_sibling = true;
                  }
                  if (only_active_siblings && saw_worsened_sibling) {
                    global_hold_regressed = false;
                  }
                }

                batch_had_slew_reg = any_slew_regressed;
                batch_only_hold_no_gain =
                    any_hold_no_gain && !any_slew_regressed && !any_per_load_setup_failed &&
                    !global_setup_violated && !global_hold_regressed;
                batch_only_hold_reg =
                    global_hold_regressed && !global_setup_violated && !any_slew_regressed &&
                    !any_per_load_setup_failed && !any_hold_no_gain;
                if (!global_setup_violated && !global_hold_regressed && !any_slew_regressed &&
                    !any_per_load_setup_failed && !any_hold_no_gain) {
                  // Entire batch passed! Commit all N buffers in O(1)!
                  if (abacus && abacus->active()) abacus->commitTx();
                  batch_tx.commit();
                  remaining_dbu2 -= pending_dbu2;
                  batch_committed = true;
                  if (gr_attached) {
                    for (ieco::NetId dnid : batch_dirty_gr_nets) {
                      if (dv.isNetAlive(dnid)) {
                        session.routing().markDirtyNet(dnid);
                        pass_dirty_gr_nets.insert(dnid);
                      }
                    }
                  }
                  for (const auto& rec : inserted) {
                    if (rec.ins.buffer != ieco::kInvalidId) {
                      pass_inserted_bufs.push_back(rec.ins.buffer);
                    }
                    for (ieco::PinId ep : rec.pp.plan->orig_eps) {
                      ++ep_buf_count[ep];
                    }
                    ++res.inserted_buffers;
                    if (rec.pp.live_loads.size() > 1) ++res.shared_insertions;
                    if (rec.pp.plan->is_upstream) ++res.upstream_isolated;
                    if (rec.pp.plan->is_tradeoff) ++res.tradeoff_insertions;
                  }
                  iter_progress = true;
                  pass_inserted = true;
                } else {
                  // Batch failed: erase estimator RC + TimingView RC for reclaimed synthetic
                  // nets BEFORE rolling back batch_tx so stale RC never survives rollback!
                  for (ieco::NetId cn : created_nets) {
                    parasitics.eraseNetRc(cn);
                    tv.clearNetParasitics(cn);
                  }
                  if (abacus && abacus->active()) abacus->rollbackTx();
                  batch_tx.rollback();
                  for (const auto& [rnid, snap] : orig_rc_snaps) {
                    if (dv.isNetAlive(rnid)) {
                      parasitics.restoreNetRc(snap);
                      tv.markDirtyNet(rnid);
                    }
                  }
                  tv.updateIncremental();
                }
              }
            }

            if (!batch_committed && !inserted.empty()) {
              if (inserted.size() > 1) {
                // Per-pass, per-phase rollback throttle: stop splitting this pass once the
                // cap is hit WITHOUT permanently poisoning all 64 innocent pins in `quarantined_pins`!
                if (phaseRbCount() >= phase_rb_cap) {
                  return;
                }
                // Binary split isolates failing buffer(s) in O(k log B) STA calls while committing
                // all passing buffers in batches! Keep sibling plans sharing a parent net together
                // when `inserted` spans multiple distinct nets so high-fanout nets stay atomic.
                size_t mid = inserted.size() / 2;
                if (inserted[mid - 1].pp.plan->net == inserted[mid].pp.plan->net) {
                  const ieco::NetId split_net = inserted[mid].pp.plan->net;
                  size_t left_b = mid;
                  while (left_b > 0 && inserted[left_b - 1].pp.plan->net == split_net) --left_b;
                  size_t right_b = mid;
                  while (right_b < inserted.size() && inserted[right_b].pp.plan->net == split_net) {
                    ++right_b;
                  }
                  if (left_b > 0 &&
                      (right_b == inserted.size() || (mid - left_b) <= (right_b - mid))) {
                    mid = left_b;
                  } else if (right_b < inserted.size()) {
                    mid = right_b;
                  }
                }
                std::vector<PreparedPlan> left;
                std::vector<PreparedPlan> right;
                left.reserve(mid);
                right.reserve(inserted.size() - mid);
                for (size_t i = 0; i < mid; ++i) left.push_back(std::move(inserted[i].pp));
                for (size_t i = mid; i < inserted.size(); ++i) {
                  right.push_back(std::move(inserted[i].pp));
                }
                executeHoldBatch(left);
                if (phaseRbCount() < phase_rb_cap) executeHoldBatch(right);
              } else {
                // Single-buffer failure: separate slew, hold-no-gain, hold-regression, and true
                // setup rollbacks so sibling hold regressions never trigger smaller-in_cap tiers!
                if (batch_had_slew_reg) ++res.slew_rollbacks;
                else if (batch_only_hold_no_gain) ++res.hold_no_gain_rollbacks;
                else if (batch_only_hold_reg) ++res.hold_reg_rollbacks;
                else ++res.setup_rollbacks;
                ++phaseRbCount();

                auto pp = std::move(inserted.front().pp);
                const bool is_neg_hold_plan = detail::isHoldViolating(pp.load_hold_before);
                const bool retry_budget_ok = is_neg_hold_plan || (pp.tier_retries < 4u);
                size_t next_tier = pp.tier_idx + 1;
                if (retry_budget_ok && next_tier < pp.tiers.size() && !batch_had_slew_reg &&
                    !batch_only_hold_no_gain && !batch_only_hold_reg) {
                  // On a setup rollback, skip subsequent tiers that are strictly dominated in
                  // width, input capacitance, intrinsic late delay, and drive resistance so we
                  // immediately reach smaller/safer partial or narrow-buffer fallback tiers!
                  const auto cur_it = buf_chars.find(pp.tiers[pp.tier_idx]);
                  if (cur_it != buf_chars.end()) {
                    const BufferChar& cur_bc = cur_it->second;
                    while (next_tier < pp.tiers.size()) {
                      const auto nxt_it = buf_chars.find(pp.tiers[next_tier]);
                      if (nxt_it == buf_chars.end()) break;
                      const BufferChar& nxt_bc = nxt_it->second;
                      const bool strictly_heavier =
                          (nxt_bc.width_dbu >= cur_bc.width_dbu) &&
                          (nxt_bc.in_cap_f >= cur_bc.in_cap_f * 0.98f) &&
                          (nxt_bc.late_delay_s >= cur_bc.late_delay_s * 0.98f) &&
                          (nxt_bc.drive_res_ohm >= cur_bc.drive_res_ohm * 0.95f);
                      if (!strictly_heavier) break;
                      ++next_tier;
                    }
                  }
                }
                if (retry_budget_ok && next_tier < pp.tiers.size() && !batch_only_hold_reg &&
                    phaseRbCount() < phase_rb_cap) {
                  ++res.tier_fallbacks;
                  pp.tier_idx = next_tier;
                  ++pp.tier_retries;
                  std::vector<PreparedPlan> retry;
                  retry.push_back(std::move(pp));
                  executeHoldBatch(retry);
                } else {
                  quarantinePlan(*pp.plan, pp.live_loads);
                }
              }
            }
            if (!disp_fallback.empty() && phaseRbCount() < phase_rb_cap) {
              executeHoldBatch(disp_fallback);
            }
          };

      // Partition plans into net-disjoint batches (separating Zone-1, Upstream, and Tradeoff)
      size_t cursor = 0;
      while (cursor < plans.size()) {
        if (res.inserted_buffers >= eff_max_bufs || res.inserted_buffers >= pass_buf_limit) break;
        if (currentUtil() >= eff_max_utilization) break;

        const bool batch_tradeoff = plans[cursor].is_tradeoff;
        const bool batch_upstream = plans[cursor].is_upstream;
        const uint32_t cur_phase_rb =
            batch_tradeoff ? pass_rb_tradeoff
                           : (batch_upstream ? pass_rb_upstream : pass_rb_zone1);
        const uint32_t cur_phase_cap =
            batch_tradeoff ? kTradeoffPassRbCap
                           : (batch_upstream ? kUpstreamPassRbCap : kZone1PassRbCap);
        if (cur_phase_rb >= cur_phase_cap) {
          ++cursor;
          continue;
        }
        const size_t max_batch = batch_tradeoff ? 16u : 64u;
        const float cur_g_setup = tv.globalMetrics().setup_wns;

        std::vector<PreparedPlan> batch;
        batch.reserve(max_batch);
        std::unordered_set<ieco::NetId> used_nets;
        std::unordered_set<ieco::PinId> used_loads;

        while (cursor < plans.size() &&
               plans[cursor].is_tradeoff == batch_tradeoff &&
               plans[cursor].is_upstream == batch_upstream) {
          const auto& plan = plans[cursor];
          const bool same_zone1_net =
              !batch_tradeoff && !batch_upstream && !batch.empty() &&
              (batch.back().plan->net == plan.net);
          if (!same_zone1_net) {
            if (batch.size() >= max_batch) break;
            if (!used_nets.insert(plan.net).second) {
              break;  // Non-consecutive repeat of same net: start next batch after committing!
            }
            // Keep all consecutive Zone-1 sibling clusters of a high-fanout net together in one
            // atomic batch so partial-net load reduction never splits siblings across batches.
            if (!batch_tradeoff && !batch_upstream && !batch.empty()) {
              size_t same_net_run = 1;
              while (cursor + same_net_run < plans.size() &&
                     !plans[cursor + same_net_run].is_tradeoff &&
                     !plans[cursor + same_net_run].is_upstream &&
                     plans[cursor + same_net_run].net == plan.net) {
                ++same_net_run;
              }
              if (same_net_run > 1 && batch.size() + same_net_run > max_batch) {
                used_nets.erase(plan.net);
                break;
              }
            }
          } else {
            // Verify disjoint loads before coalescing consecutive sibling clusters on `plan.net`.
            bool load_conflict = false;
            for (ieco::PinId lp : plan.loads) {
              if (used_loads.count(lp) > 0) {
                load_conflict = true;
                break;
              }
            }
            if (load_conflict) break;
          }
          ++cursor;

          if (!dv.isNetAlive(plan.net)) continue;
          std::vector<ieco::PinId> live_loads;
          live_loads.reserve(plan.loads.size());
          for (ieco::PinId lp : plan.loads) {
            if (dv.isPinAlive(lp) && dv.pinNet(lp) == plan.net) {
              live_loads.push_back(lp);
            }
          }
          if (live_loads.empty()) continue;

          float load_setup_before = std::numeric_limits<float>::infinity();
          float load_hold_before = std::numeric_limits<float>::infinity();
          float load_slew_before = 0.0f;
          float total_load_cap = 0.0f;
          int64_t sx = 0, sy = 0;
          for (ieco::PinId lp : live_loads) {
            load_setup_before =
                std::min(load_setup_before, tv.pinWorstSlack(lp, ieco::CornerMode::kLate));
            load_hold_before = std::min(load_hold_before, plan.loadHoldSlack(tv, lp));
            const float slw =
                std::max(tv.pinSlew(lp, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                         tv.pinSlew(lp, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
            if (std::isfinite(slw)) load_slew_before = std::max(load_slew_before, slw);
            const float pc = tv.pinInputCap(lp);
            if (std::isfinite(pc) && pc > 0.0f) total_load_cap += pc;
            const auto pl = dv.pinLocation(lp);
            sx += pl.x;
            sy += pl.y;
          }
          const float plan_tgt = std::max(eff_hold_target, plan.target_hold_s);
          if (std::isfinite(load_hold_before) &&
              (plan.is_tradeoff ? (load_hold_before >= -1.0e-12f)
                                : (load_hold_before >= plan_tgt))) {
            continue;
          }

          auto tiers = selectTiersForPlan(plan, live_loads, load_setup_before, load_hold_before,
                                          load_slew_before, total_load_cap, cur_g_setup);
          if (tiers.empty()) {
            // No setup-safe tier exists for this plan: quarantine so fallback/tradeoff can unlock!
            quarantinePlan(plan, live_loads);
            continue;
          }

          PreparedPlan pp;
          pp.plan = &plan;
          for (ieco::PinId lp : live_loads) used_loads.insert(lp);
          pp.live_loads = std::move(live_loads);
          pp.desired_loc = {
              static_cast<int32_t>(sx / static_cast<int64_t>(pp.live_loads.size())),
              static_cast<int32_t>(sy / static_cast<int64_t>(pp.live_loads.size()))};
          pp.tiers = std::move(tiers);
          pp.tier_idx = 0;
          pp.load_hold_before = load_hold_before;
          batch.push_back(std::move(pp));
        }

        if (!batch.empty()) {
          executeHoldBatch(batch);
        }
      }

      if (!iter_progress && !shared_cut_rejected) break;
      tv.updateIncremental();
    }

    dv.reconnectSupplies();
    ieco::RouteSnapshot pass_route_snap;
    std::vector<ieco::NetId> pass_snap_nets;
    if (gr_attached) {
      // The router can see additional incident nets from moves or resizing.
      // Snapshot and refresh the entire pending set, including clock branches.
      parasitics.setRoutingView(&session.routing());
      for (const auto net : session.routing().dirtyNets()) pass_dirty_gr_nets.insert(net);
      pass_snap_nets.reserve(pass_dirty_gr_nets.size());
      for (ieco::NetId dnid : pass_dirty_gr_nets) {
        if (dnid < pass_pre_net_slots && dv.isNetAlive(dnid)) {
          pass_snap_nets.push_back(dnid);
        }
      }
      if (pass_inserted && !pass_snap_nets.empty()) {
        pass_route_snap = session.routing().snapshotRoutes(pass_snap_nets);
      }
      // On non-ExactEgr backends (no collateral route journaling), keep speculative
      // pass routing at max_overflow_iters=0 so un-snapshotted neighbor nets cannot
      // be mutated and leaked across a failed hold-pass rollback.
      const uint32_t pass_ovf_iters =
          (pass_inserted && !session.routing().isUsingExactEgr()) ? 0u : 10u;
      std::vector<ieco::NetId> gr_touched;
      session.routing().updateDirtyNets(pass_ovf_iters, &gr_touched);
      // Keep ParasiticEstimator::cached_net_rc_ and TimingView 100% synced across ALL
      // dirty AND collateral overflow-rerouted 3D GR nets!
      std::vector<ieco::NetId> refresh_nets(pass_dirty_gr_nets.begin(), pass_dirty_gr_nets.end());
      refresh_nets.insert(refresh_nets.end(), gr_touched.begin(), gr_touched.end());
      parasitics.refreshGlobalRouteNetsRc(refresh_nets);
    } else {
      parasitics.estimateAllPlacementRc();
    }
    tv.updateIncremental();

    // Post-GR hold-buffer DRV self-healing: if 3D GR wire detour around macros pushed any
    // newly inserted weak hold buffer / delay cell over its max_slew or max_cap limit,
    // upgrade that buffer in-place to a stronger buffer tier (`trade_buf` or higher max_cap
    // hold buffer) inside the same pass transaction so incidental DRVs never roll back the wave!
    if (pass_inserted && !pass_inserted_bufs.empty()) {
      const auto m_drv_chk = tv.globalMetrics();
      const uint32_t pre_pass_drv = pass_pre_m.slew_violations + pass_pre_m.cap_violations;
      const uint32_t cur_pass_drv = m_drv_chk.slew_violations + m_drv_chk.cap_violations;
      if (cur_pass_drv > pre_pass_drv) {
        std::vector<ieco::MasterId> strong_bufs;
        for (const auto& [mid, bc] : buf_chars) {
          if (!bc.is_delay_cell && bc.drive_res_ohm > 0.0f && std::isfinite(bc.max_cap_f)) {
            strong_bufs.push_back(mid);
          }
        }
        if (trade_buf != ieco::kInvalidId &&
            std::find(strong_bufs.begin(), strong_bufs.end(), trade_buf) == strong_bufs.end()) {
          strong_bufs.push_back(trade_buf);
        }
        std::sort(strong_bufs.begin(), strong_bufs.end(), [&](ieco::MasterId a, ieco::MasterId b) {
          const auto& ba = buf_chars.at(a);
          const auto& bb = buf_chars.at(b);
          if (ba.width_dbu != bb.width_dbu) return ba.width_dbu < bb.width_dbu;
          return ba.drive_res_ohm < bb.drive_res_ohm;
        });
        std::unordered_set<ieco::NetId> upgraded_nets;
        for (ieco::InstId bi : pass_inserted_bufs) {
          if (!dv.isInstAlive(bi)) continue;
          ieco::PinId out_p = ieco::kInvalidId;
          ieco::NetId out_n = ieco::kInvalidId;
          for (ieco::PinId p : dv.instPins(bi)) {
            if (dv.isPinAlive(p) && dv.pinDir(p) == ieco::PinDir::kOutput) {
              out_p = p;
              out_n = dv.pinNet(p);
              break;
            }
          }
          if (out_p == ieco::kInvalidId || out_n == ieco::kInvalidId || !dv.isNetAlive(out_n)) {
            continue;
          }
          const float out_lim = tv.pinMaxSlewLimit(out_p);
          const float out_slew =
              std::max(tv.pinSlew(out_p, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                       tv.pinSlew(out_p, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
          const float cap_lim = tv.pinMaxCapLimit(out_p);
          const float net_cap = tv.netTotalCap(out_n, ieco::CornerMode::kLate);
          bool drv_bad = (std::isfinite(out_lim) && out_lim > 0.0f && std::isfinite(out_slew) &&
                          out_slew > 0.94f * out_lim) ||
                         (std::isfinite(cap_lim) && cap_lim > 0.0f && std::isfinite(net_cap) &&
                          net_cap > 0.94f * cap_lim);
          if (!drv_bad) {
            for (ieco::PinId np : dv.netPins(out_n)) {
              if (np == out_p || !dv.isPinAlive(np)) continue;
              const float sl = tv.pinMaxSlewLimit(np);
              const float sw =
                  std::max(tv.pinSlew(np, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                           tv.pinSlew(np, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
              if (std::isfinite(sl) && sl > 0.0f && std::isfinite(sw) && sw > 0.94f * sl) {
                drv_bad = true;
                break;
              }
            }
          }
          if (!drv_bad) continue;
          const ieco::MasterId cur_m = dv.instMaster(bi);
          const auto* cur_bc = buf_chars.count(cur_m) ? &buf_chars.at(cur_m) : nullptr;
          const auto cur_sz = dv.masterSize(cur_m);
          ieco::MasterId pick = ieco::kInvalidId;
          for (ieco::MasterId sm : strong_bufs) {
            if (sm == cur_m) continue;
            const auto& sbc = buf_chars.at(sm);
            if (cur_bc && !cur_bc->is_delay_cell && sbc.drive_res_ohm >= cur_bc->drive_res_ohm * 0.92f) {
              continue;
            }
            if (std::isfinite(net_cap) && std::isfinite(sbc.max_cap_f) && sbc.max_cap_f > 0.0f &&
                net_cap > 0.85f * sbc.max_cap_f) {
              continue;
            }
            pick = sm;
            break;
          }
          if (pick == ieco::kInvalidId && trade_buf != ieco::kInvalidId && trade_buf != cur_m) {
            pick = trade_buf;
          }
          if (pick == ieco::kInvalidId) continue;
          ieco::EcoTransaction utx(dv);
          if (abacus && abacus->active()) abacus->beginTx();
          bool uok = dv.replaceMaster(bi, pick);
          if (uok && abacus && abacus->active()) {
            const auto nsz = dv.masterSize(pick);
            if (nsz.w != cur_sz.w) {
              abacus->resizeCell(bi, nsz.w);
              abacus->applyPendingToDb();
              uok = abacus->verifyTouchedSubrows();
            }
          }
          if (uok) {
            if (abacus && abacus->active()) abacus->commitTx();
            utx.commit();
            for (ieco::PinId p : dv.instPins(bi)) {
              const ieco::NetId nid = dv.pinNet(p);
              if (nid != ieco::kInvalidId && dv.isNetAlive(nid)) {
                upgraded_nets.insert(nid);
                pass_dirty_gr_nets.insert(nid);
              }
            }
          } else {
            if (abacus && abacus->active()) abacus->rollbackTx();
            utx.rollback();
          }
        }
        if (!upgraded_nets.empty()) {
          dv.reconnectSupplies();
          if (gr_attached) {
            for (ieco::NetId nid : upgraded_nets) {
              if (dv.isNetAlive(nid)) session.routing().markDirtyNet(nid);
            }
            std::vector<ieco::NetId> gr_touched;
            session.routing().updateDirtyNets(0, &gr_touched);
            std::vector<ieco::NetId> refresh_nets(upgraded_nets.begin(), upgraded_nets.end());
            refresh_nets.insert(refresh_nets.end(), gr_touched.begin(), gr_touched.end());
            parasitics.refreshGlobalRouteNetsRc(refresh_nets);
          } else {
            for (ieco::NetId nid : upgraded_nets) {
              if (dv.isNetAlive(nid)) {
                parasitics.estimateNetPlacementRc(nid, /*apply_spef_scale=*/true);
                tv.markDirtyNet(nid);
              }
            }
          }
          tv.updateIncremental();
        }
      }
    }

    const auto m_cur = tv.globalMetrics();
    // Post-GR pass-level rollback guard: only subtract `max_tradeoff_wns_drop` when Zone-2/3
    // tradeoff buffers were actually enabled and inserted in this pass. For Zone-1 / cushion
    // passes, align `pass_setup_floor` tightly to `min(initial_setup_wns, opts.setup_margin_s)`
    // so a single post-GR detour never leaks past the inner guard to trigger a full outer rollback.
    const bool pass_used_tradeoff =
        opts.enable_zone23_tradeoff && (res.tradeoff_insertions > pass_tradeoff_start);
    const float pass_allowed_wns_drop = pass_used_tradeoff ? max_tradeoff_wns_drop : 0.0f;
    const float pass_setup_floor =
        std::min(initial_setup_wns, opts.setup_margin_s) - pass_allowed_wns_drop - global_wns_tol;
    const float pass_r2r_after =
        (pass_inserted && has_r2r_setup_guard) ? detail::computeRawReg2RegSetupWns(dv, tv)
                                               : std::numeric_limits<float>::infinity();
    const float pass_r2r_tol =
        detail::computePostGrPassR2rTol(initial_raw_r2r_wns, r2r_guard_tol);
    const bool pass_r2r_oob =
        pass_inserted && !opts.allow_setup_violations &&
        detail::physHoldReg2RegViolated(
            initial_raw_r2r_wns, initial_setup_wns, pass_r2r_after, opts.setup_margin_s,
            /*is_tradeoff=*/pass_used_tradeoff,
            /*is_cushion_only=*/(pass_pre_raw_hold >= 0.0f),
            pass_allowed_wns_drop + global_wns_tol, pass_r2r_tol, physical_r2r_allow);
    const bool pass_setup_oob =
        pass_inserted && !opts.allow_setup_violations &&
        ((m_cur.setup_wns < pass_setup_floor) || pass_r2r_oob);
    const bool pass_hold_reg =
        pass_inserted && std::isfinite(pass_pre_m.hold_wns) && std::isfinite(m_cur.hold_wns) &&
        (m_cur.hold_wns < pass_pre_m.hold_wns - 2.0e-12f);
    if (pass_setup_oob || pass_hold_reg) {
      std::clog << "[iECO-HOLD] ROLLBACK pass " << (pass_idx + 1u)
                << " after GR refresh: setup_wns=" << (pass_pre_m.setup_wns * 1e12f) << "->"
                << (m_cur.setup_wns * 1e12f) << "ps hold_wns=" << (pass_pre_m.hold_wns * 1e12f)
                << "->" << (m_cur.hold_wns * 1e12f) << "ps\n";
      const uint32_t rolled_bufs = res.inserted_buffers - pass_buf_start;
      const float setup_overshoot_s =
          (m_cur.setup_wns < pass_setup_floor) ? (pass_setup_floor - m_cur.setup_wns) : 0.0f;
      const uint32_t post_net_slots = dv.numNetSlots();
      parasitics.eraseNetsFrom(pass_pre_net_slots);
      for (ieco::NetId nid = pass_pre_net_slots; nid < post_net_slots; ++nid) {
        tv.clearNetParasitics(nid);
      }
      if (abacus && abacus->active()) abacus->rollbackTx();
      pass_tx.rollback();
      if (gr_attached) {
        std::vector<ieco::NetId> gr_restored;
        if (!pass_snap_nets.empty()) {
          if (!session.routing().restoreRoutes(pass_route_snap, &gr_restored)) {
            throw std::runtime_error("missing GR snapshot during hold rollback");
          }
          session.routing().releaseSnapshot(pass_route_snap);
        }
        for (ieco::NetId nid = pass_pre_net_slots; nid < post_net_slots; ++nid) {
          session.routing().markDirtyNet(nid);
        }
        std::vector<ieco::NetId> gr_cleanup;
        session.routing().updateDirtyNets(0, &gr_cleanup);
        std::vector<ieco::NetId> refresh_nets = pass_snap_nets;
        refresh_nets.insert(refresh_nets.end(), gr_restored.begin(), gr_restored.end());
        refresh_nets.insert(refresh_nets.end(), gr_cleanup.begin(), gr_cleanup.end());
        parasitics.refreshGlobalRouteNetsRc(refresh_nets);
      } else {
        parasitics.estimateAllPlacementRc();
      }
      tv.updateIncremental();
      res.inserted_buffers = pass_buf_start;
      res.shared_insertions = pass_shared_start;
      res.upstream_isolated = pass_upstream_start;
      res.tradeoff_insertions = pass_tradeoff_start;
      ep_buf_count = pass_pre_ep_buf_count;
      // Closed-loop post-GR detour feedback: when a large pass rolls back solely on post-GR
      // setup detour overshoot, raise the internal setup headroom guard and retry instead of
      // discarding 100% of safe hold buffers!
      if (pass_setup_oob && !pass_hold_reg && rolled_bufs > 8u &&
          wave.canRetrySetup(attempt, opts.max_passes)) {
        wave = wave.afterSetupRollback(setup_overshoot_s, rolled_bufs, opts.max_buffers_per_pass);
        std::clog << "[iECO-HOLD] retry pass " << (pass_idx + 1u)
                  << " setup_guard=" << (wave.post_gr_setup_guard_s * 1e12f)
                  << "ps retry_buf_cap=" << wave.retry_buf_cap << "\n";
        continue;
      }
      break;
    }
    if (gr_attached && pass_inserted && !pass_snap_nets.empty()) {
      session.routing().releaseSnapshot(pass_route_snap);
    }
    if (abacus && abacus->active()) abacus->commitTx();
    pass_tx.commit();
    wave = wave.afterCommit(opts.max_buffers_per_pass);

    // After 3D GR refresh, re-check cumulative setup floor: if the real 3D wire detour has
    // already consumed the tradeoff WNS or TNS allowance, freeze tradeoff buffering on remaining passes!
    if (!opts.allow_setup_violations &&
        (m_cur.setup_wns <=
             std::min(initial_setup_wns, opts.setup_margin_s) - max_tradeoff_wns_drop + 1e-12f ||
         (std::isfinite(m_cur.setup_tns) && std::isfinite(initial_setup_tns) &&
          m_cur.setup_tns <= initial_setup_tns - tns_guards.tradeoff_cum_budget_s))) {
      tradeoff_budget_exhausted = true;
    }
    const auto m_cur_det = tv.globalMetricsDetailed();
    const float cur_raw_hold =
        std::isfinite(m_cur_det.raw_hold_wns) ? m_cur_det.raw_hold_wns : m_cur.hold_wns;
    const uint32_t pass_bufs = res.inserted_buffers - pass_buf_start;
    const bool tns_stalled =
        !std::isfinite(pass_pre_m.hold_tns) || pass_pre_m.hold_tns >= -1e-12f ||
        (m_cur.hold_tns - pass_pre_m.hold_tns) < 0.01f * std::abs(pass_pre_m.hold_tns);
    // Measure cushion TNS & deficient endpoint count across active non-quarantined endpoints
    // so a single quarantined pin or tied-slack bus never aborts productive multi-pass cushion!
    const double post_pass_util = currentUtil();
    const float pass_stop_target = detail::computeEffectiveHoldTarget(
        false, emergency_dense_hold, post_pass_util, opts.hold_margin_s);
    detail::HoldCushionProgress pre_cushion_prog;
    detail::HoldCushionProgress post_cushion_prog;
    if (pass_stop_target > 0.0f) {
      const auto post_eps = tv.allEndpointPins();
      for (ieco::PinId pid : post_eps) {
        if (!dv.isPinAlive(pid) || quarantined_pins.count(pid) ||
            ep_buf_count[pid] >= kMaxBufsPerEndpoint) {
          continue;
        }
        const float ep_tgt =
            pass_stop_target + epSkewBoost(pid, /*neg_hold_mode=*/false, post_pass_util);
        const float post_h = tv.endpointWorstSlack(pid, ieco::CornerMode::kEarly);
        if (std::isfinite(post_h) && post_h < ep_tgt) {
          post_cushion_prog.cushion_tns_s += static_cast<double>(ep_tgt - post_h);
          ++post_cushion_prog.deficient_eps;
        }
        auto pit = pass_pre_ep_hold.find(pid);
        if (pit != pass_pre_ep_hold.end() && std::isfinite(pit->second) && pit->second < ep_tgt) {
          pre_cushion_prog.cushion_tns_s += static_cast<double>(ep_tgt - pit->second);
          ++pre_cushion_prog.deficient_eps;
        }
      }
    }
    // Only trigger plateau stop on genuine zero-progress spinning (never abort early just
    // because a single quarantined pin or tied-slack bus froze global min while active
    // endpoints are still making >=1% TNS progress!).
    const bool neg_hold_plateau =
        (pass_pre_m.hold_wns < -1e-12f) && (pass_bufs >= 250u) &&
        std::isfinite(m_cur.hold_wns) && (m_cur.hold_wns < pass_pre_m.hold_wns + 0.5e-12f) &&
        tns_stalled &&
        (cur_raw_hold >= -1e-12f || quarantined_pins.empty() || pass_bufs >= 350u);
    const bool cushion_hold_plateau = detail::isHoldCushionPlateau(
        pass_idx, pass_pre_m.hold_wns, pass_bufs, pre_cushion_prog, post_cushion_prog);
    const bool pass_plateau = neg_hold_plateau || cushion_hold_plateau;
    if (pass_plateau) {
      std::clog << "[iECO-HOLD] plateau stop after pass " << (pass_idx + 1u)
                << " (bufs=" << pass_bufs
                << " hold_wns=" << (pass_pre_m.hold_wns * 1e12f) << "->"
                << (m_cur.hold_wns * 1e12f) << "ps"
                << " cushion_eps=" << pre_cushion_prog.deficient_eps << "->"
                << post_cushion_prog.deficient_eps << ")\n";
      break;
    }

    const bool all_targets_met =
        (pass_stop_target > 0.0f) ? (post_cushion_prog.deficient_eps == 0u && cur_raw_hold >= 0.0f)
                                  : (cur_raw_hold >= pass_stop_target);
    if (!pass_inserted || all_targets_met) break;
  }

  const auto m_end_det = tv.globalMetricsDetailed();
  const auto& m_end = m_end_det.metrics;
  const float raw_hold_end =
      std::isfinite(m_end_det.raw_hold_wns) ? m_end_det.raw_hold_wns : m_end.hold_wns;
  res.hold_wns_after_s = m_end.hold_wns;
  res.hold_tns_after_s = m_end.hold_tns;
  res.setup_wns_after_s = m_end.setup_wns;
  if (res.inserted_buffers > 0 || res.zero_area_swaps > 0 || res.upstream_isolated > 0 ||
      res.tradeoff_insertions > 0) {
    std::clog << "[iECO-HOLD] bufs=" << res.inserted_buffers
              << " za=" << res.zero_area_swaps << "(ff=" << res.zero_area_ff_swaps << ")"
              << " shared=" << res.shared_insertions
              << " upstream=" << res.upstream_isolated
              << " tradeoff=" << res.tradeoff_insertions
              << " rb(setup=" << res.setup_rollbacks
              << ",slew=" << res.slew_rollbacks
              << ",disp=" << res.disp_rollbacks;
    if (res.hold_reg_rollbacks > 0) {
      std::clog << ",hold_reg=" << res.hold_reg_rollbacks;
    }
    std::clog << ")"
              << " hold_wns=" << (res.hold_wns_before_s * 1e12f) << "->"
              << (res.hold_wns_after_s * 1e12f) << "ps(raw=" << (raw_hold_end * 1e12f) << "ps)"
              << " setup_wns=" << (res.setup_wns_before_s * 1e12f) << "->"
              << (res.setup_wns_after_s * 1e12f) << "ps\n";
  }
  return res;
}

}  // namespace ecc_placeopt::opt
