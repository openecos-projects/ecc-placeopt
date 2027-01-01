// SPDX-License-Identifier: MIT
#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <unordered_set>

namespace ecc_placeopt::analysis {

LocalConeEvaluator::LocalConeEvaluator(ieco::EcoSession& session, ParasiticEstimator& parasitics,
                                       legalizer::IncrementalAbacus* abacus)
    : session_(session), parasitics_(parasitics), abacus_(abacus) {}

void LocalConeEvaluator::refreshLocalNets(std::span<const ieco::NetId> nets,
                                          bool update_timing) const {
  auto& dv = session_.design();
  auto& tv = timing();
  const bool use_trial_gr =
      session_.routing().isAttached() && session_.routing().isUsingExactEgr();
  for (ieco::NetId nid : nets) {
    if (!dv.isNetAlive(nid) || dv.isClockNet(nid)) continue;
    const ieco::PinId drv = dv.netDriverPin(nid);
    if (drv != ieco::kInvalidId && tv.isAttached() && tv.isClockPin(drv)) continue;
    if (use_trial_gr) {
      parasitics_.estimateNetTrialGlobalRouteRc(nid);
    } else {
      parasitics_.estimateNetPlacementRc(nid, /*apply_spef_scale=*/true);
    }
    tv.markDirtyNet(nid);
  }
  if (update_timing && tv.isAttached()) {
    tv.updateIncremental();
  }
}

LocalConeMetrics LocalConeEvaluator::measureCone(
    std::span<const ieco::PinId> watched_pins, std::span<const ieco::NetId> local_nets,
    const ieco::TimingMetrics* trial_metrics,
    const ieco::TrialTimingResult* detailed_result) const {
  LocalConeMetrics out;
  auto& dv = session_.design();
  auto& tv = timing();
  if (!tv.isAttached()) return out;

  const ieco::TimingMetrics gm = detailed_result ? detailed_result->metrics
                                                 : (trial_metrics ? *trial_metrics : tv.globalMetrics());
  out.global_wns = gm.setup_wns;
  out.global_tns = gm.setup_tns;
  out.global_hold_wns = gm.hold_wns;
  out.global_hold_tns = gm.hold_tns;
  out.global_slew_vios = gm.slew_violations;
  out.global_cap_vios = gm.cap_violations;
  out.global_fanout_vios = gm.fanout_violations;
  if (detailed_result) {
    out.raw_setup_wns = detailed_result->raw_setup_wns;
    out.raw_hold_wns = detailed_result->raw_hold_wns;
    out.validity.setup_valid = detailed_result->valid && std::isfinite(gm.setup_wns);
    out.validity.hold_valid = detailed_result->valid && std::isfinite(gm.hold_wns) &&
                              (detailed_result->measured_hold_endpoints > 0 ||
                               detailed_result->measured_setup_endpoints == 0);
    out.validity.full_incremental =
        detailed_result->actual_accuracy == ieco::TrialAccuracy::kFullIncremental;
    out.validity.requireds_complete = detailed_result->complete_requireds;
    out.validity.drv_complete = detailed_result->complete_drv;
    out.validity.measured_setup_endpoints = detailed_result->measured_setup_endpoints;
    out.validity.measured_hold_endpoints = detailed_result->measured_hold_endpoints;
  } else {
    out.raw_setup_wns = gm.setup_wns;
    out.raw_hold_wns = gm.hold_wns;
    out.validity.setup_valid = std::isfinite(gm.setup_wns);
    out.validity.hold_valid = std::isfinite(gm.hold_wns);
  }

  out.validity.expected_watched_pins = static_cast<uint32_t>(watched_pins.size());
  for (ieco::PinId p : watched_pins) {
    if (!dv.isPinAlive(p)) continue;
    const float slk = tv.pinWorstSlack(p, ieco::CornerMode::kLate);
    if (std::isfinite(slk)) {
      ++out.validity.measured_watched_pins;
      out.cone_worst_slack = std::min(out.cone_worst_slack, slk);
      if (slk < 0.0f) out.cone_tns += slk;
    }
    const float hslk = tv.pinWorstSlack(p, ieco::CornerMode::kEarly);
    if (std::isfinite(hslk)) {
      out.cone_worst_hold_slack = std::min(out.cone_worst_hold_slack, hslk);
    }
  }

  std::unordered_set<ieco::NetId> seen_nets;
  for (ieco::NetId nid : local_nets) {
    if (!dv.isNetAlive(nid) || !seen_nets.insert(nid).second) continue;
    const ieco::PinId drv = dv.netDriverPin(nid);
    const auto pins = dv.netPins(nid);
    uint32_t fanout = 0;

    for (ieco::PinId p : pins) {
      if (!dv.isPinAlive(p)) continue;
      if (p != drv) ++fanout;
      const float max_slew = tv.pinMaxSlewLimit(p);
      if (std::isfinite(max_slew) && max_slew > 0.0f) {
        const float slw = std::max(tv.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                                   tv.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
        if (std::isfinite(slw)) {
          const float ratio = slw / max_slew;
          out.worst_slew_ratio = std::max(out.worst_slew_ratio, ratio);
          if (slw > max_slew) ++out.local_slew_vios;
        }
      }
    }

    if (drv != ieco::kInvalidId && dv.isPinAlive(drv)) {
      const float max_cap = tv.pinMaxCapLimit(drv);
      if (std::isfinite(max_cap) && max_cap > 0.0f) {
        const float cap = tv.netTotalCap(nid, ieco::CornerMode::kLate);
        if (std::isfinite(cap)) {
          const float ratio = cap / max_cap;
          out.worst_cap_ratio = std::max(out.worst_cap_ratio, ratio);
          if (cap > max_cap) ++out.local_cap_vios;
        }
      }
      const float max_fo = tv.pinMaxFanoutLimit(drv);
      if (std::isfinite(max_fo) && max_fo > 0.0f) {
        const float ratio = static_cast<float>(fanout) / max_fo;
        out.worst_fanout_ratio = std::max(out.worst_fanout_ratio, ratio);
        if (static_cast<float>(fanout) > max_fo) ++out.local_fanout_vios;
      }
    }
  }

  return out;
}

LocalConeMetrics LocalConeEvaluator::measureAuthoritativeBaseline(
    std::span<const ieco::PinId> watched_pins, std::span<const ieco::NetId> local_nets) const {
  if (!timing().isAttached()) return {};
  const auto detailed = timing().globalMetricsDetailed();
  return measureCone(watched_pins, local_nets, &detailed.metrics, &detailed);
}

// ============================================================================
// LocalConeEvaluator::TrialScope
// ============================================================================

LocalConeEvaluator::TrialScope::TrialScope(LocalConeEvaluator& eval,
                                           std::span<const ieco::InstId> seed_insts,
                                           std::span<const ieco::NetId> initial_orig_nets,
                                           bool pause_event_observers)
    : eval_(eval),
      eco_tx_(eval.design()),
      orig_inst_slots_(eval.design().numInstSlots()),
      orig_net_slots_(eval.design().numNetSlots()) {
  if (pause_event_observers) {
    pause_guard_ = std::make_unique<ieco::ScopedCallbackPause>(eval_.session().eventBus());
  }
  if (eval_.abacus() && eval_.abacus()->active()) {
    eval_.abacus()->beginTx();
    abacus_tx_active_ = true;
  }
  if (eval_.timing().isAttached()) {
    timing_scope_ = std::make_unique<ieco::TimingView::TrialScope>(eval_.timing(), seed_insts);
  }
  trackOriginalNets(initial_orig_nets);
  seed_insts_.assign(seed_insts.begin(), seed_insts.end());
  auto& dv = eval_.design();
  for (ieco::InstId iid : seed_insts) {
    if (!dv.isInstAlive(iid)) continue;
    trackIncidentOriginalNets(iid);
    // Include clock and high-fanout pins even when we skip their full RC snapshots.
    orig_inst_loc_.emplace(iid, dv.instLocation(iid));
    size_t count = 0;
    for (auto pin : dv.instPins(iid)) {
      if (!dv.isPinAlive(pin)) continue;
      if (!orig_pin_loc_.contains(pin)) orig_pin_loc_.emplace(pin, dv.pinLocation(pin));
      orig_seed_pin_shapes_.emplace(pin, dv.pinShapes(pin));
      ++count;
    }
    orig_seed_pin_count_.emplace(iid, count);
  }
  // Later evaluation may first see a neighbor net after a nested edit has moved it.
  initial_tracked_nets_.reserve(saved_orig_rc_.size());
  for (const auto& [net, _] : saved_orig_rc_) initial_tracked_nets_.insert(net);
}

LocalConeEvaluator::TrialScope::~TrialScope() {
  if (!committed_ && !rolled_back_) {
    rollback();
  }
}

namespace {

uint64_t computeNetPinSig(const ieco::DesignView& dv, ieco::NetId nid) {
  if (!dv.isNetAlive(nid)) return 0;
  uint64_t h_sum = 0;
  uint64_t h_xor = 0;
  for (ieco::PinId p : dv.netPins(nid)) {
    if (!dv.isPinAlive(p)) continue;
    uint64_t z = static_cast<uint64_t>(p) + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    h_sum += z;
    h_xor ^= z;
  }
  return h_sum ^ (h_xor * 0x9e3779b97f4a7c15ULL);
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

}  // namespace

void LocalConeEvaluator::TrialScope::trackOriginalNet(ieco::NetId net) {
  if (net == ieco::kInvalidId || created_nets_.count(net) > 0) return;
  auto& dv = eval_.design();
  if (dv.isClockNet(net)) return;
  const ieco::PinId drv = dv.netDriverPin(net);
  if (drv != ieco::kInvalidId && eval_.timing().isAttached() && eval_.timing().isClockPin(drv)) {
    return;
  }
  if (saved_orig_rc_.find(net) == saved_orig_rc_.end()) {
    saved_orig_rc_.emplace(net, eval_.parasitics().snapshotNetRc(net));
    const auto pins = dv.isNetAlive(net) ? dv.netPins(net) : std::vector<ieco::PinId>{};
    orig_net_pin_count_.emplace(net, pins.size());
    orig_net_pin_sig_.emplace(net, computeNetPinSig(dv, net));
    orig_net_driver_.emplace(net, dv.isNetAlive(net) ? dv.netDriverPin(net) : ieco::kInvalidId);
    orig_net_hpwl_.emplace(net, computeNetHpwlDbu(dv, net));
    for (ieco::PinId p : pins) {
      if (dv.isPinAlive(p)) {
        orig_pin_loc_.try_emplace(p, dv.pinLocation(p));
      }
    }
  }
}

void LocalConeEvaluator::TrialScope::trackOriginalNets(std::span<const ieco::NetId> nets) {
  for (ieco::NetId n : nets) trackOriginalNet(n);
}

void LocalConeEvaluator::TrialScope::trackIncidentOriginalNets(ieco::InstId inst,
                                                               bool include_high_fanout_inputs) {
  auto& dv = eval_.design();
  if (!dv.isInstAlive(inst)) return;
  for (ieco::PinId p : dv.instPins(inst)) {
    const ieco::NetId nid = dv.pinNet(p);
    if (nid == ieco::kInvalidId || !dv.isNetAlive(nid)) continue;
    if (!include_high_fanout_inputs && dv.pinDir(p) != ieco::PinDir::kOutput &&
        dv.netPins(nid).size() > 128) {
      continue;
    }
    trackOriginalNet(nid);
  }
}

void LocalConeEvaluator::TrialScope::markEquivalentPinSwapNet(ieco::NetId net) {
  if (net == ieco::kInvalidId) return;
  trackOriginalNet(net);
  if (saved_orig_rc_.find(net) != saved_orig_rc_.end()) {
    equiv_pin_swap_nets_.insert(net);
  }
}

void LocalConeEvaluator::TrialScope::trackCreatedNet(ieco::NetId net) {
  if (net == ieco::kInvalidId) return;
  // A net cannot simultaneously be snapshotted as original and classified as created.
  assert(saved_orig_rc_.find(net) == saved_orig_rc_.end() &&
         "trackCreatedNet called on an already-tracked original net");
  if (saved_orig_rc_.find(net) == saved_orig_rc_.end()) {
    created_nets_.insert(net);
  }
}

void LocalConeEvaluator::TrialScope::refreshLocalNets(std::span<const ieco::NetId> nets) {
  auto& dv = eval_.design();
  for (ieco::NetId nid : nets) {
    if (nid == ieco::kInvalidId || !dv.isNetAlive(nid) || dv.isClockNet(nid)) continue;
    if (nid < orig_net_slots_) {
      trackOriginalNet(nid);
      mutated_rc_nets_.insert(nid);
    } else {
      trackCreatedNet(nid);
    }
  }
  eval_.refreshLocalNets(nets, /*update_timing=*/false);
}

LocalConeEvaluator::TrialScope::NetMutation LocalConeEvaluator::TrialScope::classifyNetMutation(
    ieco::NetId nid, std::vector<std::pair<ieco::PinId, int64_t>>* out_moved_pins,
    int64_t* out_max_pin_disp) const {
  if (out_moved_pins) out_moved_pins->clear();
  if (out_max_pin_disp) *out_max_pin_disp = 0;

  auto& dv = eval_.design();
  if (created_nets_.count(nid) > 0 || !dv.isNetAlive(nid)) {
    return NetMutation::kStructural;
  }
  const auto cit = orig_net_pin_count_.find(nid);
  const auto sit = orig_net_pin_sig_.find(nid);
  const auto dit = orig_net_driver_.find(nid);
  if (cit == orig_net_pin_count_.end() || sit == orig_net_pin_sig_.end() ||
      dit == orig_net_driver_.end()) {
    return NetMutation::kStructural;
  }

  const auto cur_pins = dv.netPins(nid);
  const bool cnt_changed = (cur_pins.size() != cit->second);
  const bool drv_changed = (dv.netDriverPin(nid) != dit->second);
  if (cnt_changed || drv_changed) {
    return NetMutation::kStructural;
  }
  const bool sig_changed = (computeNetPinSig(dv, nid) != sit->second);
  if (sig_changed) {
    // Only explicitly registered `swapEquivalentPins()` nets may reuse cached 3D GR routes;
    // any other same-count pin-membership change (e.g. 2-pin buffer insert or 2-pin unbuffer
    // moving an existing sink pin onto the surviving net) is strictly structural!
    return (equiv_pin_swap_nets_.count(nid) > 0) ? NetMutation::kEquivalentPinSwap
                                                 : NetMutation::kStructural;
  }

  const int64_t small_disp_thresh = static_cast<int64_t>(std::max(1, dv.siteWidthDbu())) * 2;
  int64_t max_pin_disp = 0;
  for (ieco::PinId p : cur_pins) {
    if (!dv.isPinAlive(p)) continue;
    const auto oit = orig_pin_loc_.find(p);
    if (oit == orig_pin_loc_.end()) {
      // Defensive: pin identity missing from pre-trial snapshot implies structural change.
      return NetMutation::kStructural;
    }
    const auto cloc = dv.pinLocation(p);
    const int64_t d =
        std::abs(static_cast<int64_t>(cloc.x) - static_cast<int64_t>(oit->second.x)) +
        std::abs(static_cast<int64_t>(cloc.y) - static_cast<int64_t>(oit->second.y));
    if (d > 0) {
      if (out_moved_pins) out_moved_pins->emplace_back(p, d);
      max_pin_disp = std::max(max_pin_disp, d);
    }
  }
  if (out_max_pin_disp) *out_max_pin_disp = max_pin_disp;
  if (max_pin_disp > small_disp_thresh) {
    return NetMutation::kGeometryOnly;
  }
  return NetMutation::kUnchanged;
}

bool LocalConeEvaluator::TrialScope::flushAbacusMoves(std::vector<ieco::InstId>* moved_insts,
                                                      int64_t custom_max_disp_dbu) {
  if (!eval_.abacus() || !eval_.abacus()->active()) return true;
  auto& dv = eval_.design();
  // Capture exact pre-move coordinates & ALL incident original net RC/HPWL (including >128-pin
  // inputs!) of Abacus-pending cells BEFORE applyPendingToDb() mutates DesignView!
  const auto pending = eval_.abacus()->pendingInsts();
  for (ieco::InstId iid : pending) {
    if (dv.isInstAlive(iid)) {
      if (iid < orig_inst_slots_) {
        orig_inst_loc_.try_emplace(iid, dv.instLocation(iid));
      }
      trackAllIncidentOriginalNets(iid);
    }
  }
  std::vector<ieco::InstId> local_moved;
  eval_.abacus()->applyPendingToDb(&local_moved);
  for (ieco::InstId iid : local_moved) {
    trackAllIncidentOriginalNets(iid);
    if (dv.isInstAlive(iid) && iid < orig_inst_slots_) {
      auto pit = orig_inst_loc_.find(iid);
      if (pit != orig_inst_loc_.end()) {
        const auto nloc = dv.instLocation(iid);
        const int64_t disp =
            std::abs(static_cast<int64_t>(nloc.x) - static_cast<int64_t>(pit->second.x)) +
            std::abs(static_cast<int64_t>(nloc.y) - static_cast<int64_t>(pit->second.y));
        if (disp > 0) {
          unique_moved_old_insts_.insert(iid);
        }
      }
    }
  }
  // Recompute exact cumulative displacement across all unique moved existing cells from baseline.
  max_abacus_disp_dbu_ = 0;
  total_abacus_disp_dbu_ = 0;
  moved_abacus_insts_ = 0;
  for (ieco::InstId iid : unique_moved_old_insts_) {
    if (!dv.isInstAlive(iid)) continue;
    auto pit = orig_inst_loc_.find(iid);
    if (pit == orig_inst_loc_.end()) continue;
    const auto nloc = dv.instLocation(iid);
    const int64_t disp =
        std::abs(static_cast<int64_t>(nloc.x) - static_cast<int64_t>(pit->second.x)) +
        std::abs(static_cast<int64_t>(nloc.y) - static_cast<int64_t>(pit->second.y));
    if (disp > 0) {
      max_abacus_disp_dbu_ = std::max(max_abacus_disp_dbu_, disp);
      total_abacus_disp_dbu_ += disp;
      ++moved_abacus_insts_;
    }
  }
  if (moved_insts) {
    moved_insts->insert(moved_insts->end(), local_moved.begin(), local_moved.end());
  }
  if (!eval_.abacus()->verifyTouchedSubrows()) return false;
  const int64_t row_h = std::max<int64_t>(1, dv.rowHeightDbu());
  const int64_t max_disp_limit =
      (custom_max_disp_dbu > 0)
          ? custom_max_disp_dbu
          : (eval_.routing().isAttached() ? (row_h * 10) : (row_h * 16));
  return max_abacus_disp_dbu_ <= max_disp_limit;
}

LocalConeMetrics LocalConeEvaluator::TrialScope::evaluateTrial(
    std::span<const ieco::PinId> watched_pins, std::span<const ieco::NetId> extra_local_nets) {
  std::vector<ieco::NetId> local_nets;
  local_nets.reserve(saved_orig_rc_.size() + created_nets_.size() + extra_local_nets.size());
  std::unordered_set<ieco::NetId> uniq;
  for (const auto& [nid, _] : saved_orig_rc_) {
    if (uniq.insert(nid).second) local_nets.push_back(nid);
  }
  for (ieco::NetId nid : created_nets_) {
    if (uniq.insert(nid).second) local_nets.push_back(nid);
  }
  for (ieco::NetId nid : extra_local_nets) {
    trackOriginalNet(nid);
    if (uniq.insert(nid).second) local_nets.push_back(nid);
  }

  auto& dv = eval_.design();
  auto& tv = eval_.timing();
  auto& rv = eval_.routing();

  // Classify each tracked net:
  //   - structurally mutated (newly created or pin-count changed: buffer insert/remove/clone)
  //   - pin-swapped (pin count unchanged, pin set changed: rebind 3D GR RouteTree3D or Steiner)
  //   - topology-unchanged (resize / VT-swap / FF-swap / AreaRecovery / Abacus neighbor nudge)
  //
  // CRITICAL Post-GR parity fix: when 3D GR is attached (`rv.isAttached()`), `base` uses exact
  // 3D GR parasitics (MET2..MET5 + vias) and `commit()` preserves 3D GR parasitics on all
  // topology-unchanged nets until end-of-phase `updateDirtyNets()`. Previously, ANY width-changing
  // resize via Abacus overwrote ALL incident + neighbor 3D GR
  // nets with 2D MET2 Steiner RC inside `evaluateTrial()`, creating a 2D-vs-3D RC mismatch that
  // rejected 80-90% of valid Post-GR ConeOpt upsizes, AreaRecovery downsizes, and RTO/VG trials!
  if (rv.isAttached()) {
    const int64_t small_disp_thresh = static_cast<int64_t>(std::max(1, dv.siteWidthDbu())) * 2;
    std::vector<ieco::NetId> placement_refresh;
    std::vector<std::pair<ieco::PinId, int64_t>> moved_pin_disps;
    for (ieco::NetId nid : local_nets) {
      if (!dv.isNetAlive(nid) || dv.isClockNet(nid)) continue;
      int64_t max_pin_disp = 0;
      const NetMutation mut = classifyNetMutation(nid, &moved_pin_disps, &max_pin_disp);
      if (mut == NetMutation::kStructural) {
        placement_refresh.push_back(nid);
      } else if (mut == NetMutation::kEquivalentPinSwap) {
        if (rv.netRouteTree(nid).valid() && eval_.parasitics().estimateNetGlobalRouteRc(nid)) {
          mutated_rc_nets_.insert(nid);
          if (tv.isAttached()) tv.markDirtyNet(nid);
        } else {
          placement_refresh.push_back(nid);
        }
      } else if (mut == NetMutation::kGeometryOnly) {
        const size_t cur_cnt = dv.netPins(nid).size();
        const auto snap_it = saved_orig_rc_.find(nid);
        const auto hpwl_it = orig_net_hpwl_.find(nid);
        const int64_t orig_hpwl = (hpwl_it != orig_net_hpwl_.end()) ? hpwl_it->second : 0;
        const int64_t cur_hpwl = computeNetHpwlDbu(dv, nid);
        // Skip wiping & re-reducing PiElmore on huge (>64-pin) nets ONLY when both
        // the pin move is a small Abacus nudge (<=8 sites) AND total net HPWL changed <= 5%.
        if (cur_cnt > 64 && max_pin_disp <= small_disp_thresh * 4 &&
            std::abs(cur_hpwl - orig_hpwl) * 20 <= std::max<int64_t>(orig_hpwl, 1)) {
          if (tv.isAttached()) tv.markDirtyNet(nid);
        } else if (rv.isUsingExactEgr() && cur_cnt <= 64) {
          // ExactEgr read-only 3D trial route sees true branch shortening on gate moves
          // (whereas heuristic stub-addition penalizes in-bbox moves even when they help!).
          geom_displaced_nets_.insert(nid);
          placement_refresh.push_back(nid);
        } else if (snap_it != saved_orig_rc_.end() &&
                   eval_.parasitics().applyIncrementalDisplacementRc(
                       nid, snap_it->second, orig_hpwl, cur_hpwl, moved_pin_disps)) {
          geom_displaced_nets_.insert(nid);
          mutated_rc_nets_.insert(nid);
          if (tv.isAttached()) tv.markDirtyNet(nid);
        } else {
          placement_refresh.push_back(nid);
        }
      } else {
        // Unmoved or <=2-site in-place resize: preserve exact 3D GR RC tree bit-for-bit!
        if (tv.isAttached()) tv.markDirtyNet(nid);
      }
    }
    if (!placement_refresh.empty()) {
      for (ieco::NetId rn : placement_refresh) mutated_rc_nets_.insert(rn);
      eval_.refreshLocalNets(placement_refresh, /*update_timing=*/false);
    }
  } else {
    // Placement-RC path (pre-GR Stage 3 / Post-CTS Stage 5): mirror the exact unified
    // mutation classification from Post-GR so 1..2-site Abacus nudges and unmoved neighbor
    // nets preserve their exact Steiner RC & OpenSTA PiElmore cache.
    std::vector<ieco::NetId> placement_refresh;
    for (ieco::NetId nid : local_nets) {
      if (!dv.isNetAlive(nid) || dv.isClockNet(nid)) continue;
      const NetMutation mut = classifyNetMutation(nid);
      if (mut == NetMutation::kStructural || mut == NetMutation::kEquivalentPinSwap) {
        placement_refresh.push_back(nid);
      } else if (mut == NetMutation::kGeometryOnly) {
        const size_t cur_cnt = dv.netPins(nid).size();
        const auto hpwl_it = orig_net_hpwl_.find(nid);
        const int64_t orig_hpwl = (hpwl_it != orig_net_hpwl_.end()) ? hpwl_it->second : 0;
        const int64_t cur_hpwl = computeNetHpwlDbu(dv, nid);
        if (cur_cnt > 64 &&
            std::abs(cur_hpwl - orig_hpwl) * 20 <= std::max<int64_t>(orig_hpwl, 1)) {
          if (tv.isAttached()) tv.markDirtyNet(nid);
        } else {
          geom_displaced_nets_.insert(nid);
          placement_refresh.push_back(nid);
        }
      } else if (tv.isAttached()) {
        tv.markDirtyNet(nid);
      }
    }
    if (!placement_refresh.empty()) {
      for (ieco::NetId rn : placement_refresh) mutated_rc_nets_.insert(rn);
      eval_.refreshLocalNets(placement_refresh, /*update_timing=*/false);
    }
  }

  ieco::TimingMetrics tm;
  const ieco::TimingMetrics* tm_ptr = nullptr;
  if (timing_scope_) {
    ++eval_.trial_evaluations_;
    const auto start = std::chrono::steady_clock::now();
    tm = timing_scope_->evaluateTrial();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - start).count();
    if (elapsed_ms >= eval_.slow_trial_threshold_ms_) ++eval_.slow_trial_evaluations_;
    tm_ptr = &tm;
  }
  return eval_.measureCone(watched_pins, local_nets, tm_ptr);
}

LocalConeMetrics LocalConeEvaluator::TrialScope::evaluateFullIncremental(
    std::span<const ieco::PinId> watched_pins, std::span<const ieco::NetId> extra_local_nets) {
  std::vector<ieco::NetId> local_nets;
  local_nets.reserve(saved_orig_rc_.size() + created_nets_.size() + extra_local_nets.size());
  std::unordered_set<ieco::NetId> uniq;
  for (const auto& [nid, _] : saved_orig_rc_) {
    if (uniq.insert(nid).second) local_nets.push_back(nid);
  }
  for (ieco::NetId nid : created_nets_) {
    if (uniq.insert(nid).second) local_nets.push_back(nid);
  }
  for (ieco::NetId nid : extra_local_nets) {
    // Do NOT late-snapshot into saved_orig_rc_ here — extra_local_nets is measurement scope only.
    if (uniq.insert(nid).second) local_nets.push_back(nid);
  }

  auto& dv = eval_.design();
  auto& tv = eval_.timing();

  // Authoritative structural RC refresh: refresh ONLY tracked original/created nets
  // (never untracked measurement-only `extra_local_nets`, which have no rollback snapshot!).
  std::unordered_set<ieco::NetId> created_set(created_nets_.begin(), created_nets_.end());
  std::vector<ieco::NetId> placement_refresh;
  for (ieco::NetId nid : local_nets) {
    if (!dv.isNetAlive(nid) || dv.isClockNet(nid)) continue;
    const bool is_tracked = (saved_orig_rc_.count(nid) > 0) || (created_set.count(nid) > 0);
    if (!is_tracked) continue;
    int64_t max_pin_disp = 0;
    const NetMutation mut = classifyNetMutation(nid, nullptr, &max_pin_disp);
    const bool any_geom_move = (max_pin_disp > 0);
    if (mut == NetMutation::kStructural || mut == NetMutation::kEquivalentPinSwap ||
        mut == NetMutation::kGeometryOnly || any_geom_move) {
      if (any_geom_move && mut == NetMutation::kUnchanged) {
        geom_displaced_nets_.insert(nid);
      }
      placement_refresh.push_back(nid);
    } else if (tv.isAttached()) {
      tv.markDirtyNet(nid);
    }
  }
  if (!placement_refresh.empty()) {
    for (ieco::NetId rn : placement_refresh) mutated_rc_nets_.insert(rn);
    eval_.refreshLocalNets(placement_refresh, /*update_timing=*/false);
  }

  ieco::TrialTimingResult detailed;
  const ieco::TrialTimingResult* det_ptr = nullptr;
  if (timing_scope_) {
    ++eval_.trial_evaluations_;
    const auto start = std::chrono::steady_clock::now();
    detailed = timing_scope_->evaluateTrialDetailed(ieco::TrialAccuracy::kFullIncremental);
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - start).count();
    if (elapsed_ms >= eval_.slow_trial_threshold_ms_) ++eval_.slow_trial_evaluations_;
    det_ptr = &detailed;
  }
  return eval_.measureCone(watched_pins, local_nets,
                           det_ptr ? &det_ptr->metrics : nullptr, det_ptr);
}

LocalConeMetrics LocalConeEvaluator::TrialScope::evaluateSteinerBaseline(
    std::span<const ieco::PinId> watched_pins, std::span<const ieco::NetId> local_nets) {
  std::vector<ieco::NetId> to_refresh;
  to_refresh.reserve(local_nets.size());
  auto& dv = eval_.design();
  for (ieco::NetId nid : local_nets) {
    if (nid == ieco::kInvalidId || !dv.isNetAlive(nid) || dv.isClockNet(nid)) continue;
    trackOriginalNet(nid);
    mutated_rc_nets_.insert(nid);
    to_refresh.push_back(nid);
  }
  if (!to_refresh.empty()) {
    eval_.refreshLocalNets(to_refresh, /*update_timing=*/false);
  }
  ieco::TimingMetrics tm;
  const ieco::TimingMetrics* tm_ptr = nullptr;
  if (timing_scope_) {
    ++eval_.trial_evaluations_;
    const auto start = std::chrono::steady_clock::now();
    tm = timing_scope_->evaluateTrial();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - start).count();
    if (elapsed_ms >= eval_.slow_trial_threshold_ms_) ++eval_.slow_trial_evaluations_;
    tm_ptr = &tm;
  }
  return eval_.measureCone(watched_pins, local_nets, tm_ptr);
}

LocalConeMetrics LocalConeEvaluator::measureSteinerBaseline(
    std::span<const ieco::InstId> seed_insts, std::span<const ieco::PinId> watched_pins,
    std::span<const ieco::NetId> local_nets) {
  // With ExactEgr attached, both baseline and structural trials use the exact same 3D
  // ExactEgr RC model (via trialRouteNet), so no 2D Steiner downgrade is needed.
  if (!routing().isAttached() || routing().isUsingExactEgr() || local_nets.empty()) {
    return measureCone(watched_pins, local_nets);
  }
  TrialScope sb_trial(*this, seed_insts, local_nets);
  return sb_trial.evaluateSteinerBaseline(watched_pins, local_nets);
}

SavedNetRc LocalConeEvaluator::TrialScope::originalNetRc(ieco::NetId net) const {
  assert(hasOriginalNetRc(net));
  return saved_orig_rc_.at(net);
}

std::vector<ieco::NetId> LocalConeEvaluator::TrialScope::collectRoutingDirtyNets() const {
  const auto& dv = eval_.design();
  auto isNetTrackedAndUnchanged = [&](ieco::NetId net) {
    // The trial RC approximation tolerates two sites. Routing needs even a 1 DBU move.
    int64_t max_pin_disp = 0;
    return initial_tracked_nets_.contains(net) &&
           classifyNetMutation(net, nullptr, &max_pin_disp) == NetMutation::kUnchanged &&
           max_pin_disp == 0 && !geom_displaced_nets_.contains(net);
  };
  auto seedPinShapesUnchanged = [&](ieco::PinId pin) {
    const auto it = orig_seed_pin_shapes_.find(pin);
    return it != orig_seed_pin_shapes_.end() && it->second == dv.pinShapes(pin);
  };
  auto isSeedPhysicallyUnchanged = [&](ieco::InstId inst) {
    if (!orig_seed_pin_count_.contains(inst) || !dv.isInstAlive(inst) ||
        dv.instLocation(inst) != orig_inst_loc_.at(inst)) return false;
    size_t alive = 0;
    for (auto pin : dv.instPins(inst)) {
      if (!dv.isPinAlive(pin)) continue;
      ++alive;
      const auto it = orig_pin_loc_.find(pin);
      if (it == orig_pin_loc_.end() || it->second != dv.pinLocation(pin) ||
          !seedPinShapesUnchanged(pin)) return false;
    }
    return alive == orig_seed_pin_count_.at(inst);
  };

  // A same-pin seed replacement cannot cancel a nested neighbor move or reconnect.
  std::vector<ieco::NetId> dirty;
  auto consider = [&](ieco::NetId net) {
    if (!dv.isNetAlive(net) || created_nets_.contains(net) || !isNetTrackedAndUnchanged(net)) {
      dirty.push_back(net);
    }
  };
  for (auto net : eco_tx_.nonReplaceAffectedNets()) consider(net);
  for (auto inst : eco_tx_.replacedInsts()) {
    if (isSeedPhysicallyUnchanged(inst)) continue;
    if (!dv.isInstAlive(inst)) {
      for (auto net : eco_tx_.affectedNets()) consider(net);
      break;
    }
    for (auto pin : dv.instPins(inst)) {
      if (!dv.isPinAlive(pin)) continue;
      const auto net = dv.pinNet(pin);
      if (!dv.isNetAlive(net)) continue;
      // The RC mutation classifier only checks pin centers, not routing access shapes.
      if (!seedPinShapesUnchanged(pin)) {
        dirty.push_back(net);
      } else {
        consider(net);
      }
    }
  }
  std::sort(dirty.begin(), dirty.end());
  dirty.erase(std::unique(dirty.begin(), dirty.end()), dirty.end());
  return dirty;
}

void LocalConeEvaluator::TrialScope::commit() {
  if (committed_ || rolled_back_) return;
  committed_ = true;

  // Capture committed incremental-displacement RC trees BEFORE timing_scope_.reset()
  // restores pre-trial NetTimingCache snapshots, so Post-GR TimingView preserves exact
  // displaced wire RC between commits until RoutingView::updateDirtyNets() reroutes!
  std::vector<SavedNetRc> committed_disp_rcs;
  if (!geom_displaced_nets_.empty()) {
    committed_disp_rcs.reserve(geom_displaced_nets_.size());
    for (ieco::NetId nid : geom_displaced_nets_) {
      if (eval_.design().isNetAlive(nid)) {
        committed_disp_rcs.push_back(eval_.parasitics().snapshotNetRc(nid));
      }
    }
  }

  // Release timing trial sandbox first (restores pre-trial frozen state before full incremental
  // propagation marks all committed nets dirty).
  timing_scope_.reset();
  if (abacus_tx_active_) {
    eval_.abacus()->commitTx();
    abacus_tx_active_ = false;
  }
  auto& dv = eval_.design();
  auto& rv = eval_.routing();
  if (pause_guard_ && rv.isAttached()) {
    for (auto net : collectRoutingDirtyNets()) rv.markDirtyNet(net);
  }
  eco_tx_.commit();
  pause_guard_.reset();

  for (const auto& snap : committed_disp_rcs) {
    eval_.parasitics().restoreNetRc(snap);
  }

  // Notify TimingView & RoutingView of all committed nets and ensure newly created
  // or moved placement nets have fresh post-edit RC trees (preserving GR RC trees
  // on untouched original nets until RoutingView::updateDirtyNets() reroutes them).
  auto& tv = eval_.timing();
  std::vector<ieco::NetId> placement_refresh_nets;
  std::vector<std::pair<ieco::PinId, int64_t>> commit_moved_pins;
  for (const auto& [nid, orig_snap] : saved_orig_rc_) {
    if (!dv.isNetAlive(nid)) {
      // Dead net destroyed inside trial (e.g. removeBuffer victim net): notify RoutingView
      // & TimingView so its old 3D GRTree demand is ripped up instead of leaking on the grid!
      if (rv.isAttached()) rv.markDirtyNet(nid);
      if (tv.isAttached()) tv.markDirtyNet(nid);
      continue;
    }
    if (!dv.isClockNet(nid)) {
      int64_t max_pin_disp = 0;
      const NetMutation mut = classifyNetMutation(nid, &commit_moved_pins, &max_pin_disp);
      if (rv.isAttached()) {
        const bool geom_displaced =
            (geom_displaced_nets_.count(nid) > 0) || (mut == NetMutation::kGeometryOnly);
        if (mut == NetMutation::kStructural || mut == NetMutation::kEquivalentPinSwap ||
            geom_displaced) {
          rv.markDirtyNet(nid);
        }
        if (mut == NetMutation::kEquivalentPinSwap) {
          // Confirmed equivalent pin swap: re-bind existing 3D GR RouteTree3D to the swapped
          // PinIds while keeping ParasiticEstimator::cached_net_rc_ 100% synced!
          if (!rv.netRouteTree(nid).valid() || !eval_.parasitics().estimateNetGlobalRouteRc(nid)) {
            placement_refresh_nets.push_back(nid);
          }
        } else if (mut == NetMutation::kStructural) {
          // Structural change (including same-count 2-pin buffer insert / 2-pin unbuffer /
          // clone / RTO bypass): always refresh with placement Steiner RC, matching evaluateTrial()!
          placement_refresh_nets.push_back(nid);
        } else if (mut == NetMutation::kGeometryOnly && geom_displaced_nets_.count(nid) == 0) {
          // Handle direct commit() without prior evaluateTrial().
          if (rv.isUsingExactEgr() && dv.netPins(nid).size() <= 64) {
            placement_refresh_nets.push_back(nid);
          } else {
            const auto hpwl_it = orig_net_hpwl_.find(nid);
            const int64_t orig_hpwl = (hpwl_it != orig_net_hpwl_.end()) ? hpwl_it->second : 0;
            const int64_t cur_hpwl = computeNetHpwlDbu(dv, nid);
            if (!eval_.parasitics().applyIncrementalDisplacementRc(
                    nid, orig_snap, orig_hpwl, cur_hpwl, commit_moved_pins)) {
              placement_refresh_nets.push_back(nid);
            }
          }
        }
        if (tv.isAttached()) tv.markDirtyNet(nid);
      } else if (mut == NetMutation::kUnchanged && geom_displaced_nets_.count(nid) == 0 &&
                 mutated_rc_nets_.count(nid) == 0) {
        // Zero-displacement or <=2-site in-place resize (SPEF or placement): wire geometry
        // did NOT change materially — preserve existing RC tree and only mark timing dirty!
        if (tv.isAttached()) tv.markDirtyNet(nid);
      } else {
        placement_refresh_nets.push_back(nid);
      }
    }
  }
  for (ieco::NetId nid : created_nets_) {
    if (dv.isNetAlive(nid) && !dv.isClockNet(nid)) {
      placement_refresh_nets.push_back(nid);
      if (rv.isAttached()) rv.markDirtyNet(nid);
    }
  }
  if (!placement_refresh_nets.empty()) {
    eval_.refreshLocalNets(placement_refresh_nets, /*update_timing=*/false);
  }
  if (tv.isAttached()) {
    for (ieco::InstId si : seed_insts_) {
      if (dv.isInstAlive(si)) tv.markDirtyInst(si);
    }
    tv.updateIncremental();
  }
}

void LocalConeEvaluator::TrialScope::rollback() {
  if (committed_ || rolled_back_) return;
  rolled_back_ = true;

  // Capture any tracked original nets that were deleted or structurally mutated during this
  // trial BEFORE EcoTransaction rolls them back (P0-C fix: dead original internal nets skipped
  // by placement-RC refresh still lost their OpenSTA parasitics on deleteNet and MUST be restored!).
  auto& dv = eval_.design();
  std::vector<ieco::NetId> restore_orig_nets;
  restore_orig_nets.reserve(saved_orig_rc_.size());
  for (const auto& [nid, _] : saved_orig_rc_) {
    int64_t max_disp = 0;
    const NetMutation mut = dv.isNetAlive(nid) ? classifyNetMutation(nid, nullptr, &max_disp)
                                               : NetMutation::kStructural;
    if (mutated_rc_nets_.count(nid) > 0 || !dv.isNetAlive(nid) ||
        mut != NetMutation::kUnchanged || max_disp > 0) {
      restore_orig_nets.push_back(nid);
    }
  }

  // 1. Delete parasitics & estimator caches of newly created nets before EcoTransaction
  //    tombstones/reclaims their trailing net IDs!
  for (ieco::NetId nid : created_nets_) {
    eval_.parasitics().eraseNetRc(nid);
  }
  // 2. Roll back IncrementalAbacus cluster state
  if (abacus_tx_active_) {
    eval_.abacus()->rollbackTx();
    abacus_tx_active_ = false;
  }
  // 3. Roll back DesignView netlist & placement edits (O(1) LIFO)
  eco_tx_.rollback();
  // 4. Restore exact original GR/SPEF/Steiner RC trees (and SPEF scales) on all mutated,
  //    deleted, or structurally altered original nets!
  for (ieco::NetId nid : restore_orig_nets) {
    auto it = saved_orig_rc_.find(nid);
    if (it != saved_orig_rc_.end()) {
      eval_.parasitics().restoreNetRc(it->second);
    }
  }
  // 5. Roll back TimingView FrozenConeBoundary sandbox (leaves dirty_nets empty!)
  timing_scope_.reset();
  // 6. Resume EventBus observers cleanly (zero spurious dirty-net events leaked!)
  pause_guard_.reset();
}

}  // namespace ecc_placeopt::analysis
