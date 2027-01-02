// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/repair/repair_setup.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <iostream>
#include <queue>
#include <unordered_map>
#include <unordered_set>

#include "ecc_placeopt/analysis/critical_cone_graph.hpp"
#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/opt/repair/analytical_sizer.hpp"
#include "ecc_placeopt/opt/repair/repair_hold.hpp"
#include "ecc_placeopt/opt/repair/setup_ops.hpp"
#include "ecc_placeopt/opt/repair/wave_drv_guard.hpp"
#include "ieco/eco_transaction.hpp"

namespace ecc_placeopt::opt {
namespace {

enum class BatchEditKind : uint8_t { kUpsize, kEndpointFF, kPinSwap, kLoadDownsize };

struct PendingGateEdit {
  BatchEditKind kind = BatchEditKind::kUpsize;
  ieco::InstId inst = ieco::kInvalidId;
  ieco::MasterId target_master = ieco::kInvalidId;
  ieco::PinId pin_a = ieco::kInvalidId;
  ieco::PinId pin_b = ieco::kInvalidId;
  detail::PinPermutation pin_perm;
};

struct BatchCommitCounts {
  uint32_t upsized = 0;
  uint32_t endpoint_ffs = 0;
  uint32_t pin_swapped = 0;
  uint32_t load_downsized = 0;
  uint32_t rollbacks = 0;
  uint32_t bisections = 0;
  uint32_t total() const { return upsized + endpoint_ffs + pin_swapped + load_downsized; }
};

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

struct WaveLockState {
  std::unordered_set<ieco::InstId> insts;
  std::unordered_set<ieco::NetId> out_nets;
  std::unordered_set<ieco::NetId> all_in_nets;
  std::unordered_set<ieco::NetId> locked_in_nets;
  std::unordered_map<ieco::NetId, float> pending_net_cap_delta;

  void clear() {
    insts.clear();
    out_nets.clear();
    all_in_nets.clear();
    locked_in_nets.clear();
    pending_net_cap_delta.clear();
  }
};

bool passesWaveCapLedger(const ieco::DesignView& design, const ieco::TimingView& timing,
                         const std::vector<std::pair<ieco::NetId, float>>& cap_deltas,
                         const WaveLockState& wave) {
  for (const auto& [nid, dcap] : cap_deltas) {
    if (dcap <= 0.0f || nid == ieco::kInvalidId || !design.isNetAlive(nid)) continue;
    const ieco::PinId drv = design.netDriverPin(nid);
    if (drv == ieco::kInvalidId || !design.isPinAlive(drv)) continue;
    const float max_cap = timing.pinMaxCapLimit(drv);
    if (!std::isfinite(max_cap) || max_cap <= 0.0f) continue;
    const float cur_cap = timing.netTotalCap(nid, ieco::CornerMode::kLate);
    float pending = 0.0f;
    if (auto it = wave.pending_net_cap_delta.find(nid); it != wave.pending_net_cap_delta.end()) {
      pending = it->second;
    }
    if (std::isfinite(cur_cap) && cur_cap <= max_cap && (cur_cap + pending + dcap) > max_cap) {
      return false;
    }
  }
  return true;
}

void recordWaveCapLedger(const std::vector<std::pair<ieco::NetId, float>>& cap_deltas,
                         WaveLockState& wave) {
  for (const auto& [nid, dcap] : cap_deltas) {
    if (nid != ieco::kInvalidId && std::isfinite(dcap)) {
      wave.pending_net_cap_delta[nid] += dcap;
    }
  }
}

bool isProtectedClockComb(const ieco::DesignView& design, const ieco::TimingView& timing,
                          ieco::InstId inst) {
  if (design.isInstSequential(inst)) return false;
  const std::string_view iname = design.instName(inst);
  if (iname.rfind("cts_flow_", 0) == 0 || iname.rfind("uskew_", 0) == 0) return true;
  if (timing.isMasterClockGating(design.instMaster(inst))) return false;
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p)) continue;
    if (timing.isClockPin(p)) return true;
    const ieco::NetId n = design.pinNet(p);
    if (n != ieco::kInvalidId && design.isNetAlive(n) &&
        (design.isClockNet(n) || timing.isClockNet(n))) {
      return true;
    }
  }
  return false;
}

bool isInstNetDisjointFromWave(const ieco::DesignView& design, const ieco::TimingView& timing,
                               ieco::InstId inst, bool lock_all_inputs, bool lock_small_inputs,
                               const WaveLockState& wave, bool lock_clock_net = false) {
  if (wave.insts.count(inst) > 0) return false;
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p)) continue;
    const ieco::NetId n = design.pinNet(p);
    if (n == ieco::kInvalidId || !design.isNetAlive(n)) continue;
    const bool is_clk = design.isClockNet(n) || timing.isClockNet(n);
    if (is_clk) {
      if (lock_clock_net && wave.locked_in_nets.count(n) > 0) return false;
      continue;
    }
    const bool is_out = (design.pinDir(p) == ieco::PinDir::kOutput);
    if (is_out) {
      if (wave.out_nets.count(n) > 0 || wave.all_in_nets.count(n) > 0) return false;
    } else {
      if (wave.out_nets.count(n) > 0) return false;
      if (lock_all_inputs) {
        if (wave.locked_in_nets.count(n) > 0) return false;
      } else if (lock_small_inputs && design.netPins(n).size() <= 64) {
        if (wave.locked_in_nets.count(n) > 0) return false;
      }
    }
  }
  return true;
}

void lockInstInWave(const ieco::DesignView& design, const ieco::TimingView& timing,
                    ieco::InstId inst, bool lock_all_inputs, bool lock_small_inputs,
                    WaveLockState& wave, bool lock_clock_net = false) {
  wave.insts.insert(inst);
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p)) continue;
    const ieco::NetId n = design.pinNet(p);
    if (n == ieco::kInvalidId || !design.isNetAlive(n)) continue;
    const bool is_clk = design.isClockNet(n) || timing.isClockNet(n);
    if (is_clk) {
      if (lock_clock_net) wave.locked_in_nets.insert(n);
      continue;
    }
    const bool is_out = (design.pinDir(p) == ieco::PinDir::kOutput);
    if (is_out) {
      wave.out_nets.insert(n);
    } else {
      wave.all_in_nets.insert(n);
      if (lock_all_inputs || (lock_small_inputs && design.netPins(n).size() <= 64)) {
        wave.locked_in_nets.insert(n);
      }
    }
  }
}

BatchCommitCounts applyBatchedSingleGateWaveImpl(
    analysis::LocalConeEvaluator& eval, std::span<const PendingGateEdit> edits,
    bool zero_displacement_only, bool check_hold, float hold_margin_s, float wns_tol_s,
    double max_utilization, float wave_floor_wns_s, float wave_floor_hold_s,
    uint32_t& split_budget, uint32_t pinpoint_retries,
    std::unordered_set<ieco::InstId>* committed_insts_out) {
  BatchCommitCounts counts;
  if (edits.empty()) return counts;

  auto& design = eval.design();
  auto& timing = eval.timing();
  auto& rv = eval.routing();
  auto* abacus = (!zero_displacement_only && eval.abacus() && eval.abacus()->active())
                     ? eval.abacus()
                     : nullptr;

  const auto before_det = timing.globalMetricsDetailed();
  const auto& before_m = before_det.metrics;
  const float before_raw_hold =
      std::isfinite(before_det.raw_hold_wns) ? before_det.raw_hold_wns : before_m.hold_wns;
  // Anchor WNS & hold floors to BOTH pre-subbatch AND immutable top-level wave baselines
  // so recursive bisection can NEVER ratchet WNS down across 8 sub-chunks!
  const float eff_wns_floor = std::max(before_m.setup_wns, wave_floor_wns_s) -
                              std::min(std::max(wns_tol_s, 0.5e-12f), 0.5e-12f);
  const float before_hold_eff =
      (hold_margin_s > 0.0f && timing.hasDualCorner())
          ? detail::computeAchievedHoldFloor(before_raw_hold, hold_margin_s)
          : std::min(before_m.hold_wns, hold_margin_s);
  const float hold_floor = std::max(wave_floor_hold_s, before_hold_eff) - 1.5e-12f;
  const int64_t row_h = std::max<int64_t>(1, design.rowHeightDbu());
  const int64_t max_disp_dbu = row_h * 6;
  const int64_t max_neighbor_disp_dbu = row_h * (rv.isAttached() ? 10 : 16);
  const int64_t small_disp_thresh = static_cast<int64_t>(std::max(1, design.siteWidthDbu())) * 2;

  std::unordered_map<ieco::NetId, analysis::SavedNetRc> orig_rcs;
  std::unordered_map<ieco::NetId, int64_t> orig_hpwls;
  std::unordered_map<ieco::PinId, ieco::PointDbu> orig_pin_locs;
  auto snapshotNetOnce = [&](ieco::NetId nid) {
    if (nid == ieco::kInvalidId || !design.isNetAlive(nid) || design.isClockNet(nid) ||
        timing.isClockNet(nid)) {
      return;
    }
    if (orig_rcs.find(nid) != orig_rcs.end()) return;
    orig_rcs.emplace(nid, eval.parasitics().snapshotNetRc(nid));
    orig_hpwls.emplace(nid, computeNetHpwlDbu(design, nid));
    for (ieco::PinId p : design.netPins(nid)) {
      if (design.isPinAlive(p)) orig_pin_locs.try_emplace(p, design.pinLocation(p));
    }
  };
  auto snapshotIncidentNets = [&](ieco::InstId iid) {
    if (!design.isInstAlive(iid)) return;
    for (ieco::PinId p : design.instPins(iid)) {
      if (!design.isPinAlive(p)) continue;
      const ieco::NetId nid = design.pinNet(p);
      if (nid == ieco::kInvalidId || !design.isNetAlive(nid) || design.isClockNet(nid) ||
          timing.isClockNet(nid)) {
        continue;
      }
      if (design.pinDir(p) != ieco::PinDir::kOutput && design.netPins(nid).size() > 128) continue;
      snapshotNetOnce(nid);
    }
  };

  std::unordered_set<ieco::NetId> swapped_nets;
  std::unordered_set<ieco::NetId> candidate_moved_nets;
  std::unordered_set<ieco::NetId> gr_dirty_nets;
  std::unordered_set<ieco::InstId> wave_displaced_neighbors;
  std::vector<PendingGateEdit> applied;
  applied.reserve(edits.size());
  WaveDrvTracker drv_tracker;
  // Snapshot 100% pure pre-mutation baselines (max_cap, max_slew, netTotalCap, slew)
  // BEFORE any `replaceMaster` / `swapEquivalentPins` mutates Liberty limits or pin caps!
  for (const auto& e : edits) {
    if (!design.isInstAlive(e.inst) || design.isInstProtected(e.inst)) continue;
    drv_tracker.captureInstConeBaseline(design, timing, e.inst, /*include_one_hop_ripple=*/true);
  }

  ieco::EcoTransaction wave_tx(design);
  if (abacus) abacus->beginTx();

  // Initialize on the first size change. Each retry observes the committed
  // preceding sub-batches, and failed item transactions spend no area.
  std::optional<double> remaining_dbu2;
  for (const auto& e : edits) {
    if (!design.isInstAlive(e.inst) || design.isInstProtected(e.inst)) continue;
    const size_t edit_idx = applied.size();
    if (e.kind == BatchEditKind::kPinSwap) {
      detail::PinPermutation perm = e.pin_perm;
      if (perm.empty() && e.pin_a != ieco::kInvalidId && e.pin_b != ieco::kInvalidId) {
        perm.setSingle(e.pin_a, e.pin_b);
      }
      if (perm.empty()) continue;
      for (uint8_t pi = 0; pi < perm.pair_count; ++pi) {
        const ieco::PinId pa = perm.pairs[pi].first;
        const ieco::PinId pb = perm.pairs[pi].second;
        if (pa != ieco::kInvalidId && design.isPinAlive(pa)) snapshotNetOnce(design.pinNet(pa));
        if (pb != ieco::kInvalidId && design.isPinAlive(pb)) snapshotNetOnce(design.pinNet(pb));
      }
      std::vector<ieco::NetId> perm_swapped;
      if (detail::applyPinPermutationAtomic(design, e.inst, perm, &perm_swapped)) {
        for (ieco::NetId sn : perm_swapped) swapped_nets.insert(sn);
        drv_tracker.bindInstConeToEdit(design, timing, e.inst, edit_idx,
                                       /*include_one_hop_ripple=*/true);
        applied.push_back(e);
      }
      continue;
    }

    const ieco::MasterId cur_m = design.instMaster(e.inst);
    if (e.target_master == ieco::kInvalidId || e.target_master == cur_m) continue;
    const auto cs = design.masterSize(cur_m);
    const auto ns = design.masterSize(e.target_master);
    if (zero_displacement_only) {
      if (ns.w > cs.w || ns.h != cs.h) continue;
    } else if (abacus && ns.w > cs.w && abacus->averageSubrowUtilization() >= max_utilization) {
      continue;
    }
    const double area_delta = static_cast<double>(ns.area()) - cs.area();
    if (area_delta != 0.0) {
      if (!remaining_dbu2)
        remaining_dbu2 = analysis::remainingMovableAreaDbu2(design, max_utilization);
      if (!analysis::fitsAreaChange(*remaining_dbu2, area_delta)) continue;
    }

    if (abacus && ns.w != cs.w) {
      const auto orig_loc = design.instLocation(e.inst);
      ieco::EcoTransaction item_tx(design);
      abacus->beginTx();
      bool item_ok = design.replaceMaster(e.inst, e.target_master);
      std::vector<ieco::InstId> moved;
      if (item_ok) {
        abacus->resizeCell(e.inst, ns.w);
        const auto pending = abacus->pendingInsts();
        std::unordered_map<ieco::InstId, ieco::PointDbu> pre_locs;
        pre_locs.reserve(pending.size() * 2 + 4);
        for (ieco::InstId pid : pending) {
          if (design.isInstAlive(pid)) {
            pre_locs.emplace(pid, design.instLocation(pid));
            snapshotIncidentNets(pid);
          }
        }
        abacus->applyPendingToDb(&moved);
        int64_t max_nb_disp = 0;
        for (ieco::InstId mi : moved) {
          snapshotIncidentNets(mi);
          auto it = pre_locs.find(mi);
          if (it != pre_locs.end() && design.isInstAlive(mi)) {
            const auto nl = design.instLocation(mi);
            const int64_t d =
                std::abs(static_cast<int64_t>(nl.x) - static_cast<int64_t>(it->second.x)) +
                std::abs(static_cast<int64_t>(nl.y) - static_cast<int64_t>(it->second.y));
            max_nb_disp = std::max(max_nb_disp, d);
          }
        }
        const auto nl = design.instLocation(e.inst);
        const int64_t self_disp =
            std::abs(static_cast<int64_t>(nl.x) - static_cast<int64_t>(orig_loc.x)) +
            std::abs(static_cast<int64_t>(nl.y) - static_cast<int64_t>(orig_loc.y));
        if (!abacus->verifyTouchedSubrows() || self_disp > max_disp_dbu ||
            max_nb_disp > max_neighbor_disp_dbu) {
          item_ok = false;
        }
      }
      if (item_ok) {
        item_tx.commit();
        abacus->commitTx();
        drv_tracker.bindInstConeToEdit(design, timing, e.inst, edit_idx,
                                       /*include_one_hop_ripple=*/true);
        for (ieco::InstId mi : moved) {
          if (!design.isInstAlive(mi)) continue;
          if (mi != e.inst) {
            wave_displaced_neighbors.insert(mi);
            drv_tracker.bindInstConeToEdit(design, timing, mi, edit_idx,
                                           /*include_one_hop_ripple=*/false);
          }
          for (ieco::PinId p : design.instPins(mi)) {
            const ieco::NetId nid = design.pinNet(p);
            if (nid != ieco::kInvalidId && design.isNetAlive(nid) && !design.isClockNet(nid) &&
                !timing.isClockNet(nid)) {
              if (design.pinDir(p) == ieco::PinDir::kOutput || design.netPins(nid).size() <= 128) {
                candidate_moved_nets.insert(nid);
              }
            }
          }
        }
        applied.push_back(e);
      } else {
        item_tx.rollback();
        abacus->rollbackTx();
      }
    } else {
      if (design.replaceMaster(e.inst, e.target_master)) {
        drv_tracker.bindInstConeToEdit(design, timing, e.inst, edit_idx,
                                       /*include_one_hop_ripple=*/true);
        applied.push_back(e);
      }
    }
    if (remaining_dbu2 && applied.size() > edit_idx) *remaining_dbu2 -= area_delta;
  }

  if (applied.empty()) {
    wave_tx.rollback();
    if (abacus) abacus->rollbackTx();
    return counts;
  }

  // Update parasitics ONLY on pin-swapped nets and genuinely displaced nets (> 2 sites).
  std::vector<ieco::PinId> tmp_moved;
  std::vector<std::pair<ieco::PinId, int64_t>> moved_pin_disps;
  for (ieco::NetId nid : swapped_nets) {
    if (!design.isNetAlive(nid) || design.isClockNet(nid) || timing.isClockNet(nid)) continue;
    if (rv.isAttached()) {
      if (!rv.netRouteTree(nid).valid() || !eval.parasitics().estimateNetGlobalRouteRc(nid)) {
        eval.parasitics().estimateNetPlacementRc(nid, /*apply_spef_scale=*/true);
      }
      gr_dirty_nets.insert(nid);
    } else {
      eval.parasitics().estimateNetPlacementRc(nid, /*apply_spef_scale=*/true);
    }
    timing.markDirtyNet(nid);
  }
  for (ieco::NetId nid : candidate_moved_nets) {
    if (swapped_nets.count(nid) > 0 || !design.isNetAlive(nid) || design.isClockNet(nid) ||
        timing.isClockNet(nid)) {
      continue;
    }
    moved_pin_disps.clear();
    int64_t max_pin_disp = 0;
    for (ieco::PinId p : design.netPins(nid)) {
      if (!design.isPinAlive(p)) continue;
      auto oit = orig_pin_locs.find(p);
      if (oit == orig_pin_locs.end()) continue;
      const auto cl = design.pinLocation(p);
      const int64_t d =
          std::abs(static_cast<int64_t>(cl.x) - static_cast<int64_t>(oit->second.x)) +
          std::abs(static_cast<int64_t>(cl.y) - static_cast<int64_t>(oit->second.y));
      if (d > 0) {
        moved_pin_disps.emplace_back(p, d);
        max_pin_disp = std::max(max_pin_disp, d);
      }
    }
    if (max_pin_disp > small_disp_thresh) {
      if (rv.isAttached()) {
        auto snap_it = orig_rcs.find(nid);
        auto hpwl_it = orig_hpwls.find(nid);
        const int64_t orig_hpwl = (hpwl_it != orig_hpwls.end()) ? hpwl_it->second : 0;
        const int64_t cur_hpwl = computeNetHpwlDbu(design, nid);
        if (snap_it == orig_rcs.end() ||
            !eval.parasitics().applyIncrementalDisplacementRc(nid, snap_it->second, orig_hpwl,
                                                              cur_hpwl, moved_pin_disps)) {
          eval.parasitics().estimateNetPlacementRc(nid, /*apply_spef_scale=*/true);
        }
        gr_dirty_nets.insert(nid);
      } else {
        eval.parasitics().estimateNetPlacementRc(nid, /*apply_spef_scale=*/true);
      }
      timing.markDirtyNet(nid);
    }
  }

  // Single OpenSTA incremental update for the entire wave!
  // Note: each individual candidate already enforced `local_hold_floor` on its own cone
  // inside `tryUpsizeInst`/`probeVtOnlySwap`; do NOT gate the batch on global `hold_tns`
  // with a 5ps tolerance, which otherwise rejects valid setup upsize waves whenever pre-hold
  // stages (Post-CTS / pre-7.5 Post-GR) have hundreds of pre-existing hold violations!
  timing.updateIncremental();
  const auto after_det = timing.globalMetricsDetailed();
  const auto& after_m = after_det.metrics;
  const float after_raw_hold =
      std::isfinite(after_det.raw_hold_wns) ? after_det.raw_hold_wns : after_m.hold_wns;
  const bool wns_ok = after_m.setup_wns >= eff_wns_floor;
  const bool hold_ok =
      !check_hold ||
      ((after_m.hold_wns >= std::min(hold_floor, 0.0f)) &&
       (hold_floor <= 0.0f || !timing.hasDualCorner() || after_raw_hold >= hold_floor));
  const bool over_target_clean = (before_m.setup_wns >= 0.0f && after_m.setup_wns >= 0.0f);
  const bool made_progress =
      over_target_clean ||
      after_m.setup_wns > before_m.setup_wns + 0.1e-12f ||
      after_m.setup_tns > before_m.setup_tns + 0.5e-12f ||
      after_m.slew_violations < before_m.slew_violations ||
      after_m.cap_violations < before_m.cap_violations ||
      (after_m.setup_wns >= before_m.setup_wns - 0.1e-12f &&
       after_m.setup_tns >= before_m.setup_tns - 1e-12f);
  // Exact per-net local DRV verification on every net touched by this wave (direct incident
  // nets, 1-hop sibling/downstream slew-ripple nets, and Abacus-displaced neighbor nets):
  // zero arbitrary noise constants and 100% immune to unrelated chip-wide/CTS DRV jitter!
  const auto drv_analysis = drv_tracker.analyzeCulprits(design, timing);
  const bool drv_ok = drv_analysis.culprits.empty();

  if (wns_ok && made_progress && hold_ok && drv_ok) {
    wave_tx.commit();
    if (abacus) abacus->commitTx();
    if (rv.isAttached()) {
      for (ieco::NetId nid : gr_dirty_nets) {
        if (design.isNetAlive(nid)) rv.markDirtyNet(nid);
      }
    }
    for (const auto& e : applied) {
      if (committed_insts_out) committed_insts_out->insert(e.inst);
      if (e.kind == BatchEditKind::kUpsize) ++counts.upsized;
      else if (e.kind == BatchEditKind::kEndpointFF) ++counts.endpoint_ffs;
      else if (e.kind == BatchEditKind::kPinSwap) ++counts.pin_swapped;
      else if (e.kind == BatchEditKind::kLoadDownsize) ++counts.load_downsized;
    }
    if (committed_insts_out) {
      committed_insts_out->insert(wave_displaced_neighbors.begin(), wave_displaced_neighbors.end());
    }
    return counts;
  }

  // Roll back wave & restore exact RC snapshots cleanly.
  ++counts.rollbacks;
  wave_tx.rollback();
  if (abacus) abacus->rollbackTx();
  for (const auto& [nid, snap] : orig_rcs) {
    if (design.isNetAlive(nid)) {
      eval.parasitics().restoreNetRc(snap);
      timing.markDirtyNet(nid);
    }
  }
  timing.updateIncremental();

  // Case A: Local DRV pinpointing! Drop ONLY the exact offending edit(s) identified by
  // WaveDrvTracker in O(|touched_nets|) and retry the clean remainder in ONE STA call
  // without wasting binary-split budget.
  if (!drv_analysis.culprits.empty() && drv_analysis.culprits.size() < applied.size() &&
      pinpoint_retries > 0u) {
    std::vector<PendingGateEdit> filtered;
    filtered.reserve(applied.size() - drv_analysis.culprits.size());
    for (size_t i = 0; i < applied.size(); ++i) {
      if (drv_analysis.culprits.count(i) == 0) filtered.push_back(applied[i]);
    }
    auto sub = applyBatchedSingleGateWaveImpl(
        eval, filtered, zero_displacement_only, check_hold, hold_margin_s, wns_tol_s,
        max_utilization, wave_floor_wns_s, wave_floor_hold_s, split_budget,
        pinpoint_retries - 1u, committed_insts_out);
    sub.rollbacks += counts.rollbacks;
    return sub;
  }

  // If every single edit in `applied` independently violated a net it solely owns, no
  // subset can pass DRV — terminate immediately with zero wasted splits.
  if (!drv_ok && drv_analysis.sole_culprits.size() >= applied.size()) return counts;

  // Prune any proven sole culprits before spending binary-split budget on shared culprits
  // or WNS/Hold conflicts.
  std::vector<PendingGateEdit> splittable;
  std::span<const PendingGateEdit> split_src = applied;
  if (!drv_ok && !drv_analysis.sole_culprits.empty() &&
      drv_analysis.sole_culprits.size() < applied.size()) {
    splittable.reserve(applied.size() - drv_analysis.sole_culprits.size());
    for (size_t i = 0; i < applied.size(); ++i) {
      if (drv_analysis.sole_culprits.count(i) == 0) splittable.push_back(applied[i]);
    }
    split_src = splittable;
  }

  // Case B: Global WNS / Hold cross-path conflict (or shared-net DRV contention) —
  // balanced budget-bounded binary split so a single conflicting gate isolates cleanly while
  // systemic all-bad waves terminate in strictly bounded O(1) STA calls and neither half
  // can starve the other!
  if (split_src.size() <= 1 || split_budget == 0u) return counts;
  auto [left_budget, right_budget] = detail::splitBalancedBudget(split_budget);
  ++counts.bisections;
  const size_t mid = split_src.size() / 2;
  const auto left = applyBatchedSingleGateWaveImpl(
      eval, split_src.subspan(0, mid), zero_displacement_only, check_hold, hold_margin_s,
      wns_tol_s, max_utilization, wave_floor_wns_s, wave_floor_hold_s, left_budget, 1u,
      committed_insts_out);
  right_budget += left_budget;
  const auto right = applyBatchedSingleGateWaveImpl(
      eval, split_src.subspan(mid), zero_displacement_only, check_hold, hold_margin_s, wns_tol_s,
      max_utilization, wave_floor_wns_s, wave_floor_hold_s, right_budget, 1u, committed_insts_out);
  split_budget = right_budget;
  counts.upsized = left.upsized + right.upsized;
  counts.endpoint_ffs = left.endpoint_ffs + right.endpoint_ffs;
  counts.pin_swapped = left.pin_swapped + right.pin_swapped;
  counts.load_downsized = left.load_downsized + right.load_downsized;
  counts.rollbacks += left.rollbacks + right.rollbacks;
  counts.bisections += left.bisections + right.bisections;
  return counts;
}

BatchCommitCounts applyBatchedSingleGateWave(
    analysis::LocalConeEvaluator& eval, std::span<const PendingGateEdit> edits,
    bool zero_displacement_only, bool check_hold, float hold_margin_s, float wns_tol_s,
    double max_utilization, std::unordered_set<ieco::InstId>* committed_insts_out) {
  if (edits.empty()) return {};
  const auto top_det = eval.timing().globalMetricsDetailed();
  const auto& top_m = top_det.metrics;
  const float top_raw_hold =
      std::isfinite(top_det.raw_hold_wns) ? top_det.raw_hold_wns : top_m.hold_wns;
  const float top_hold_floor =
      (hold_margin_s > 0.0f && eval.timing().hasDualCorner())
          ? detail::computeAchievedHoldFloor(top_raw_hold, hold_margin_s)
          : std::min(top_m.hold_wns, hold_margin_s);
  uint32_t split_budget = 4u;
  return applyBatchedSingleGateWaveImpl(
      eval, edits, zero_displacement_only, check_hold, hold_margin_s, wns_tol_s, max_utilization,
      top_m.setup_wns, top_hold_floor, split_budget, /*pinpoint_retries=*/2u, committed_insts_out);
}

bool isBufferProbeWorthy(const ieco::DesignView& design, const ieco::TimingView& timing,
                         const analysis::TechDesignScale& scale, ieco::PinId out_pin,
                         ieco::NetId out_net) {
  const auto npins = design.netPins(out_net);
  if (npins.size() < 2u) return false;
  const size_t fo = npins.size() - 1u;
  const float slw = std::max(
      timing.pinSlew(out_pin, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
      timing.pinSlew(out_pin, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
  if (std::isfinite(slw) && scale.slew_typ > 0.0f && slw >= 1.45f * scale.slew_typ) {
    return true;
  }
  const float mslw = timing.pinMaxSlewLimit(out_pin);
  if (std::isfinite(slw) && std::isfinite(mslw) && mslw > 0.0f &&
      (slw / mslw) >= 0.35f) {
    return true;
  }
  const float cap = timing.netTotalCap(out_net, ieco::CornerMode::kLate);
  const float mcap = timing.pinMaxCapLimit(out_pin);
  if (std::isfinite(cap) && std::isfinite(mcap) && mcap > 0.0f &&
      (cap / mcap) >= 0.25f) {
    return true;
  }
  if (std::isfinite(cap) && scale.c_buf_typ > 0.0f && cap >= 2.0f * scale.c_buf_typ) {
    return true;
  }
  if (fo >= 2u && std::isfinite(cap) && scale.c_buf_typ > 0.0f &&
      cap >= (scale.c_buf_typ + scale.c_typ)) {
    return true;
  }
  return false;
}

std::vector<detail::VgDriver> buildVgDriverQueue(
    const ieco::DesignView& design, const ieco::TimingView& timing,
    const analysis::TechDesignScale& scale, const analysis::CriticalConeGraph& cone,
    uint32_t& light_skips) {
  std::vector<detail::VgDriver> queue;
  queue.reserve(cone.insts().size());
  // Match the existing ConeOpt B0 scale. Use each pin's slack and flow
  // within the active cone, including non-worst outputs on the same cell.
  const float width = std::max({scale.noiseFloor(), 2.0f * scale.d_fo4, 1e-15f});
  for (const auto& ci : cone.insts()) {
    if (ci.slack_bucket > 1 || !design.isInstAlive(ci.inst) ||
        design.isInstProtected(ci.inst) || isProtectedClockComb(design, timing, ci.inst))
      continue;
    for (uint32_t idx : ci.out_pin_indices) {
      const auto& nd = cone.nodes()[idx];
      const auto pin = nd.pin;
      if (!std::isfinite(nd.slack_s) || nd.slack_s >= cone.targetSlack() ||
          !design.isPinAlive(pin) || timing.isClockPin(pin)) continue;
      const auto net = design.pinNet(pin);
      if (net == ieco::kInvalidId || !design.isNetAlive(net) ||
          design.netDriverPin(net) != pin || design.isClockNet(net) ||
          design.isDontTouchNet(net) || timing.isClockNet(net)) continue;
      const auto& edges = cone.fwdEdges()[idx];
      const bool internal = std::any_of(edges.begin(), edges.end(), [&](uint32_t eid) {
        const auto& arc = cone.edges()[eid];
        const auto& to = cone.nodes()[arc.to_idx];
        return !arc.is_wire && to.is_output_pin && to.inst == ci.inst;
      });
      if (!internal && !isBufferProbeWorthy(design, timing, scale, pin, net)) continue;
      if (!internal && !detail::vgLoadEligible(design, timing, net, pin, scale.d_fo4)) {
        ++light_skips;
        continue;
      }
      const float slew = std::max(
          timing.pinSlew(pin, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
          timing.pinSlew(pin, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
      const float cap = timing.netTotalCap(net, ieco::CornerMode::kLate);
      const double priority = detail::vgDriverPriority(
          slew, cap, scale, nd.fanin_flow + nd.fanout_flow, internal);
      const double gap = std::max(0.0, static_cast<double>(nd.slack_s) - cone.activeWns());
      queue.push_back({net, idx, nd.slack_s, std::floor(gap / width), priority, internal});
    }
  }
  std::sort(queue.begin(), queue.end());
  return queue;
}

}  // namespace

RepairSetupResult runRepairSetup(analysis::LocalConeEvaluator& eval,
                                 const analysis::TechDesignScale& scale,
                                 const CellCandidates& candidates,
                                 const DelayPenaltyTable* dap_table,
                                 const RepairSetupOptions& opts) {
  RepairSetupResult res;
  auto& design = eval.design();
  auto& timing = eval.timing();
  timing.updateIncremental();
  const auto before = timing.globalMetrics();
  res.wns_before_s = before.setup_wns;
  res.tns_before_s = before.setup_tns;
  res.hold_wns_before_s = before.hold_wns;
  const auto eval_stats_init = eval.trialStats();
  const auto backend_stats_init = timing.trialEvalStats();

  SetupOpOptions op_opts;
  op_opts.zero_displacement_only = opts.zero_displacement_only;
  op_opts.check_hold = opts.check_hold;
  op_opts.enforce_local_hold_floor = opts.enforce_local_hold_floor;
  op_opts.hold_margin_s = opts.hold_margin_s;
  op_opts.dap_area_weight_ps_per_um2 = opts.dap_area_weight_ps_per_um2;
  op_opts.use_gr_routes = opts.use_gr_routes;
  op_opts.dense_clone_bottlenecks_only = opts.dense_clone_bottlenecks_only;
  op_opts.max_utilization = opts.max_utilization;
  op_opts.field_port = opts.field_port;
  op_opts.allow_branch_split = opts.allow_branch_split;
  VgSearchStats vg_stats;
  op_opts.search = opts.search;
  op_opts.vg_joint = opts.vg_policy == VgProbePolicy::kJoint;
  op_opts.vg_output_arcs = opts.vg_policy == VgProbePolicy::kPerNet || op_opts.vg_joint;
  if (op_opts.vg_joint) op_opts.vg_stats = &vg_stats;
  op_opts.allow_logic_isolation = opts.allow_logic_isolation;
  op_opts.unlock_aggressive_ops = opts.unlock_aggressive_ops;
  const bool agg_ops = opts.search.ops || opts.unlock_aggressive_ops;

  SetupOpOptions probe_opts = op_opts;
  probe_opts.dry_run = true;

  const float eff_side_floor = std::max(opts.side_slack_floor_s, opts.slack_margin_s);
  constexpr size_t kWaveBatch = 32;

  auto instAreaDeltaUm2 = [&](ieco::InstId inst, ieco::MasterId next_mid) -> double {
    if (next_mid == ieco::kInvalidId || !design.isInstAlive(inst)) return 0.0;
    const auto cur_sz = design.masterSize(design.instMaster(inst));
    const auto nxt_sz = design.masterSize(next_mid);
    const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
    return (static_cast<double>(nxt_sz.w) * static_cast<double>(nxt_sz.h) -
            static_cast<double>(cur_sz.w) * static_cast<double>(cur_sz.h)) /
           (dbu * dbu);
  };

  const bool use_area_budget = opts.use_area_budget;
  const double total_area_cap_um2 = std::max(0.0, opts.max_area_growth_um2);
  const double phase_a_share = std::clamp(opts.phase_a_area_share, 0.0, 1.0);
  const double phase_a_area_cap_um2 = total_area_cap_um2 * phase_a_share;
  detail::IncrementalMovableAreaTracker area_tracker;
  area_tracker.init(design);
  const double placeable_area_um2 = analysis::computePlaceableAreaUm2(design);
  const double max_movable_area_um2 = opts.max_utilization * placeable_area_um2;
  auto areaGrowthUm2 = [&]() -> double { return area_tracker.growthUm2(); };
  auto areaExhausted = [&](double cap_um2) -> bool {
    return use_area_budget && (areaGrowthUm2() >= cap_um2 - 1e-9);
  };

  if (opts.enable_bonn_roi) {
    const bool allow_iso = opts.allow_load_isolation.value_or(opts.allow_vg_rebuffer);
    const bool allow_inv2 = opts.allow_inverter_pair.value_or(opts.allow_vg_rebuffer);
    const bool independent_buffers = opts.independent_topology_waves &&
                                     !opts.zero_displacement_only &&
                                     (allow_iso || allow_inv2 || opts.allow_vg_rebuffer);
    detail::TopologyProbeBudget iso_budget(opts.max_phase_b_iso_probes, independent_buffers);
    detail::TopologyProbeBudget inv2_budget(opts.max_phase_b_inv2_probes, independent_buffers);
    detail::TopologyProbeBudget vg_budget(opts.max_phase_b_vg_probes, independent_buffers);
    SetupProgress fresh;
    auto& progress = opts.progress ? *opts.progress : fresh;
    const auto exchangeHistory = [&] {
      if (!opts.progress) return;
      iso_budget.exchangeHistory(progress.iso);
      inv2_budget.exchangeHistory(progress.inv2);
      vg_budget.exchangeHistory(progress.vg);
    };
    exchangeHistory();
    const auto search_start = std::chrono::steady_clock::now();
    uint32_t buffer_waves = 0, buffer_rebuilds = 0;
    uint32_t vg_probes = 0, vg_proposals = 0, vg_commits = 0;
    uint32_t vg_light = 0, vg_secondary = 0, vg_internal = 0, vg_secondary_commits = 0;
    uint32_t vg_unload_commits = 0;
    const bool has_abacus =
        (!opts.zero_displacement_only && eval.abacus() && eval.abacus()->active());
    const auto [roi_start, roi_floor] =
        scale.syntheticRoiBounds(1.0, 0.06 + (has_abacus ? 0.08 : 0.0));
    const double cur_setup_util = has_abacus ? eval.abacus()->averageSubrowUtilization()
                                             : analysis::computePlaceableUtilization(design);
    const double cur_setup_ovf =
        eval.routing().isAttached() ? eval.routing().totalOverflow() : 0.0;
    const double headroom_util = std::max(0.004, opts.max_utilization - cur_setup_util);
    const double ovf_norm = cur_setup_ovf / std::max(50.0, 0.005 * static_cast<double>(design.aliveNetCount()));
    const bool sparse_viol_price = !opts.zero_displacement_only &&
                                   (before.setup_wns < -std::max(scale.d_fo4, 25e-12f)) &&
                                   (headroom_util > 0.03) && (ovf_norm < 3.0);
    const double eff_roi_floor =
        (agg_ops && sparse_viol_price) ? (0.10 * roi_floor) : (sparse_viol_price ? 0.25 * roi_floor : roi_floor);
    double theta_anneal = (opts.roi_start_mult <= 1e-6)
                              ? 0.0
                              : std::max(eff_roi_floor, opts.roi_start_mult * roi_start);
    if (theta_anneal > 0.0 && sparse_viol_price) {
      // Continuous physical-headroom scaling (zero hardcoded 72%/85%/88% cliffs):
      // ample whitespace -> gentle starting ROI; tight headroom -> conservative ROI.
      const double headroom_scale = std::clamp(0.025 / headroom_util, 0.08, 1.0);
      theta_anneal = std::max(eff_roi_floor, theta_anneal * headroom_scale);
    }
    OpGainCalibrator calibrator;
    size_t adaptive_wave_batch = kWaveBatch;
    std::unordered_set<ieco::InstId> failed_hard;
    std::unordered_set<ieco::InstId> failed_by_theta;
    detail::RejectedTrialCache rejected_cache;
    probe_opts.rejected_trial_cache = &rejected_cache;
    uint32_t total_commits = progress.commits;
    uint32_t relaxations_used = 0;
    uint32_t consecutive_zero_commits = 0;
    uint32_t consecutive_no_qor_gain = 0;
    detail::MonotonicDiminishingTracker dim_tracker;

    auto currentShadowPrice = [&](double pending_area_um2, double cap_um2) -> double {
      if (theta_anneal <= 0.0) return 0.0;
      double u = 0.0;
      if (use_area_budget && cap_um2 > 1e-9) {
        u = std::clamp((areaGrowthUm2() + pending_area_um2) / cap_um2, 0.0, 1.0);
      } else {
        // Price by real physical utilization proximity to max_utilization (NEVER by
        // commit_count / max_commits, which artificially inflated theta 2.2x on empty dies!).
        const double live_u = has_abacus ? eval.abacus()->averageSubrowUtilization()
                                         : analysis::computePlaceableUtilization(design);
        const double rem_h = std::max(0.004, opts.max_utilization - live_u);
        u = std::clamp(1.0 - rem_h / std::max(0.05, opts.max_utilization - 0.70), 0.0, 1.0);
      }
      return theta_anneal * std::exp(std::log(2.2) * u);
    };

    auto invalidateFailedAroundInsts = [&](const std::unordered_set<ieco::InstId>& committed) {
      if (committed.empty()) return;
      rejected_cache.invalidateNeighborhood(design, committed);
      if (failed_hard.empty() && failed_by_theta.empty()) return;
      std::unordered_set<ieco::NetId> dirty_nets;
      for (ieco::InstId ci : committed) {
        if (!design.isInstAlive(ci)) continue;
        for (ieco::PinId p : design.instPins(ci)) {
          const ieco::NetId n = design.pinNet(p);
          if (n != ieco::kInvalidId && design.isNetAlive(n) && !design.isClockNet(n)) {
            dirty_nets.insert(n);
          }
        }
      }
      for (ieco::NetId nid : dirty_nets) {
        for (ieco::PinId p : design.netPins(nid)) {
          if (!design.isPinAlive(p) || design.pinIsIoPort(p)) continue;
          const ieco::InstId ni = design.pinInst(p);
          failed_hard.erase(ni);
          failed_by_theta.erase(ni);
        }
      }
    };

    auto coneDriverOverload = [&](const analysis::ConeInstInfo& info) -> double {
      double ov = 0.0;
      if (info.worst_out_pin != ieco::kInvalidId && design.isPinAlive(info.worst_out_pin)) {
        const float slw = std::max(
            timing.pinSlew(info.worst_out_pin, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
            timing.pinSlew(info.worst_out_pin, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
        if (std::isfinite(slw) && scale.slew_typ > 0.0f && slw > 1.45f * scale.slew_typ) {
          ov += static_cast<double>(slw / scale.slew_typ) - 1.45;
        }
        const ieco::NetId on = design.pinNet(info.worst_out_pin);
        if (on != ieco::kInvalidId && design.isNetAlive(on)) {
          const float cap = timing.netTotalCap(on, ieco::CornerMode::kLate);
          if (std::isfinite(cap) && scale.c_buf_typ > 0.0f && cap > 2.0f * scale.c_buf_typ) {
            ov += 0.35 * (static_cast<double>(cap / scale.c_buf_typ) - 2.0);
          }
        }
      }
      return std::min(5.0, ov);
    };

    struct PhaseAProposal {
      BatchEditKind kind = BatchEditKind::kUpsize;
      ieco::InstId inst = ieco::kInvalidId;
      ieco::MasterId target_master = ieco::kInvalidId;
      ieco::PinId pin_a = ieco::kInvalidId;
      ieco::PinId pin_b = ieco::kInvalidId;
      detail::PinPermutation pin_perm;
      bool is_tier0 = false;
      double roi = 0.0;
      double area_delta_um2 = 0.0;
      double out_gain_s = 0.0;
      float orig_slack_s = 0.0f;
      std::vector<std::pair<ieco::NetId, float>> upstream_cap_deltas;
    };

    float best_pass_wns = -std::numeric_limits<float>::infinity();
    float best_pass_tns = -std::numeric_limits<float>::infinity();
    for (uint32_t pass = 0; pass < opts.max_passes && total_commits < opts.max_commits; ++pass) {
      if (pass > 0u && opts.max_wall_s > 0.0) {
        const double elapsed_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - search_start).count();
        if (elapsed_s >= opts.max_wall_s) {
          std::clog << "[SETUP-PASS] wall-clock budget exceeded (" << elapsed_s << "s >= "
                    << opts.max_wall_s << "s) before pass " << (pass + 1u) << "; stopping.\n";
          break;
        }
      }
      const auto pass_before = timing.globalMetrics();
      if (pass == 0) {
        best_pass_wns = pass_before.setup_wns;
        best_pass_tns = pass_before.setup_tns;
        dim_tracker.init(pass_before.setup_wns, pass_before.setup_tns);
      }
      float pass_before_raw_wns = pass_before.setup_wns;
      if (pass_before.setup_wns >= 0.0f && opts.slack_margin_s > 0.0f) {
        const auto we0 = timing.findPathEnds(ieco::CornerMode::kLate, 1);
        if (!we0.empty() && std::isfinite(we0.front().slack_s)) {
          pass_before_raw_wns = we0.front().slack_s;
        }
      }
      const uint32_t previous_probes = vg_probes, previous_vg_commits = vg_commits;
      const auto trial_stats_start = eval.trialStats();
      const auto backend_stats_start = timing.trialEvalStats();
      uint64_t sync_p0a_pass = 0;
      uint64_t sync_p0b_ld_pass = 0;
      uint64_t sync_p0b_lr_pass = 0;
      uint64_t sync_pa_pass = 0;
      uint64_t sync_pb_buf_pass = 0;
      uint64_t sync_pb_oth_pass = 0;
      uint64_t sync_cone_pass = 0;
      auto syncCountNow = [&]() -> uint64_t {
        return timing.trialEvalStats().full_sync_updates;
      };
      struct OpCount {
        uint32_t probes = 0, offered = 0, blocked = 0, tried = 0, kept = 0;
        uint32_t budget = 0, price = 0, slack = 0;
      };
      std::array<OpCount, 7> counts{};
      const auto recordProbe = [&](StructuralProposalKind kind) {
        ++counts[static_cast<size_t>(kind)].probes;
      };
      analysis::CriticalConeOptions c_opts;
      c_opts.target_slack_s = opts.slack_margin_s;
      c_opts.band_width_s = opts.cone_band_s;
      c_opts.max_backward_slack_loss_s = opts.cone_slack_loss_budget_s;
      c_opts.per_group_band = opts.per_group_band;
      c_opts.wns_weight = opts.wns_weight;
      c_opts.tns_weight = opts.tns_weight;
      c_opts.fallback_max_paths = std::max(opts.max_paths_per_pass, 128u);
      const uint64_t sync_before_cone0 = syncCountNow();
      auto cone = analysis::CriticalConeGraph::build(design, timing, scale, c_opts);
      sync_cone_pass += syncCountNow() - sync_before_cone0;
      if (cone.empty()) break;
      const uint32_t cone_n = static_cast<uint32_t>(cone.insts().size());
      auto scaleProbeLimit = [&](uint32_t base_limit, uint32_t divisor, uint32_t max_lim) -> uint32_t {
        if (base_limit == 0u) return 0u;
        return std::max(base_limit, std::min(cone_n / std::max<uint32_t>(1u, divisor), max_lim));
      };
      uint32_t raw_vg_limit = scaleProbeLimit(opts.max_phase_b_vg_probes, 64u, 48u);
      const uint32_t raw_iso_limit = scaleProbeLimit(opts.max_phase_b_iso_probes, 64u, 40u);
      const uint32_t raw_inv2_limit = scaleProbeLimit(opts.max_phase_b_inv2_probes, 96u, 28u);
      if (pass > 0u && vg_probes > 0u && vg_commits * 5u < vg_probes) {
        raw_vg_limit = std::max<uint32_t>(8u, raw_vg_limit / 2u);
      }
      const auto limit = opts.search.adaptive ? progress.quota(raw_vg_limit) : raw_vg_limit;
      vg_budget.setLimit(limit);
      iso_budget.setLimit(raw_iso_limit);
      inv2_budget.setLimit(raw_inv2_limit);
      if (pass == 0 && std::isfinite(c_opts.max_backward_slack_loss_s)) {
        uint32_t r2r = 0, icg = 0, output = 0;
        for (const auto& ep : cone.activeEndpoints()) {
          switch (cone.pinEndpointGroup(ep.first)) {
            case analysis::EndpointGroup::kReg2Reg: ++r2r; break;
            case analysis::EndpointGroup::kReg2Icg: ++icg; break;
            case analysis::EndpointGroup::kReg2Out: ++output; break;
          }
        }
        std::clog << "[CONEOPT-SEEDS] per_group=" << opts.per_group_band
                  << " flow_rank=" << opts.flow_ranking << " pins=" << cone.numPins()
                  << " r2r=" << r2r << " icg=" << icg << " out=" << output
                  << " mass=" << cone.totalEpMass() << " truncated=" << cone.truncated() << '\n';
      }

      uint32_t pass_commits = 0;
      uint32_t pass_waves = 0;
      uint32_t pass_rollbacks = 0;

      // =====================================================================
      // Phase 0: Tier-0 Negative/Zero-Area Front-Loading (Unbuffer, Area-Safe
      // LogicRestructure, Side-LoadDownsize) BEFORE area-expanding Phase A!
      // =====================================================================
      {
        uint32_t p0_commits = 0;
        std::vector<const analysis::ConeInstInfo*> p0_order;
        p0_order.reserve(cone.insts().size());
        for (const auto& ci : cone.insts()) p0_order.push_back(&ci);
        std::sort(p0_order.begin(), p0_order.end(),
                  [](const analysis::ConeInstInfo* a, const analysis::ConeInstInfo* b) {
                    if (a->slack_bucket != b->slack_bucket) return a->slack_bucket < b->slack_bucket;
                    if (a->weight != b->weight) return a->weight > b->weight;
                    if (a->orig_slack_s != b->orig_slack_s) return a->orig_slack_s < b->orig_slack_s;
                    return a->inst < b->inst;
                  });

        std::unordered_set<ieco::InstId> p0_touched;
        std::unordered_set<ieco::NetId> p0_ld_nets;
        const uint32_t p0_check_cap =
            std::max<uint32_t>(256u, static_cast<uint32_t>(p0_order.size() / 4u));
        uint32_t unbuf_checks = 0, unbuf_misses = 0;
        uint32_t rest_checks = 0, rest_misses = 0;
        uint32_t ld_checks = 0, ld_misses = 0;

        // Sub-step 0a: Batched defer-on-clash Phase 0 unbuffer waves.
        // Probes disjoint buffers in read-only TrialScope (keeping rollback_baseline_valid_
        // intact) and packs up to 32 disjoint unbuffers per wave into a single incremental
        // timing update + pinpoint/binary-split fallback, separating write nets (in/out)
        // from read-only upstream driver inputs so non-resized drivers pack in the same wave.
        if (opts.allow_unbuffer) {
          constexpr size_t kUnbufBatchMax = 32u;
          constexpr uint32_t kMaxUnbufWaves = 3u;
          std::vector<const analysis::ConeInstInfo*> unbuf_queue;
          for (const auto* ci : p0_order) {
            const ieco::InstId inst = ci->inst;
            if (!design.isInstAlive(inst) || design.isInstProtected(inst) ||
                isProtectedClockComb(design, timing, inst)) {
              continue;
            }
            if (timing.isMasterBuffer(design.instMaster(inst))) {
              unbuf_queue.push_back(ci);
            }
          }

          std::vector<PendingUnbufferEdit> pending_unbuf;
          std::vector<std::vector<ieco::InstId>> pending_unbuf_neighbors;
          std::vector<ieco::InstId> pending_unbuf_area_insts;
          std::unordered_set<ieco::InstId> pending_unbuf_locked_insts;
          std::unordered_set<ieco::NetId> pending_unbuf_write_nets;
          std::unordered_set<ieco::NetId> pending_unbuf_read_nets;
          WaveLockState unbuf_cap_wave;

          auto flushPendingUnbuf = [&]() {
            if (pending_unbuf.empty()) return;
            const uint64_t s0 = syncCountNow();
            const auto ub_ag = area_tracker.beginEdit(design, pending_unbuf_area_insts);
            std::vector<bool> flags;
            const uint32_t c_cnt =
                applyUnbufferBatch(pending_unbuf, eval, op_opts, &candidates, &flags);
            area_tracker.commitEdit(design, ub_ag);
            sync_p0a_pass += syncCountNow() - s0;
            if (c_cnt > 0u) {
              res.unbuffered_cells += c_cnt;
              p0_commits += c_cnt;
              pass_commits += c_cnt;
              total_commits += c_cnt;
              for (size_t ui = 0; ui < pending_unbuf.size(); ++ui) {
                if (!flags[ui]) continue;
                p0_touched.insert(pending_unbuf[ui].buf_inst);
                for (ieco::InstId nb : pending_unbuf_neighbors[ui]) p0_touched.insert(nb);
              }
            }
            pending_unbuf.clear();
            pending_unbuf_neighbors.clear();
            pending_unbuf_area_insts.clear();
            pending_unbuf_locked_insts.clear();
            pending_unbuf_write_nets.clear();
            pending_unbuf_read_nets.clear();
            unbuf_cap_wave.clear();
          };

          std::vector<const analysis::ConeInstInfo*> next_unbuf_queue;
          for (uint32_t ub_wave = 0;
               ub_wave < kMaxUnbufWaves && !unbuf_queue.empty() &&
               total_commits < opts.max_commits && unbuf_checks < p0_check_cap &&
               unbuf_misses < 64u;
               ++ub_wave) {
            next_unbuf_queue.clear();
            bool wave_made_progress = false;
            for (size_t qi = 0; qi < unbuf_queue.size(); ++qi) {
              if (total_commits + static_cast<uint32_t>(pending_unbuf.size()) >= opts.max_commits ||
                  pending_unbuf.size() >= kUnbufBatchMax) {
                next_unbuf_queue.insert(next_unbuf_queue.end(),
                                        unbuf_queue.begin() + static_cast<ptrdiff_t>(qi),
                                        unbuf_queue.end());
                break;
              }
              if (unbuf_checks >= p0_check_cap || unbuf_misses >= 64u) break;
              const auto* ci = unbuf_queue[qi];
              const ieco::InstId inst = ci->inst;
              if (!design.isInstAlive(inst) || design.isInstProtected(inst) ||
                  isProtectedClockComb(design, timing, inst) || p0_touched.count(inst) > 0 ||
                  !timing.isMasterBuffer(design.instMaster(inst))) {
                continue;
              }

              // Capture buffer write nets (in_net, out_net), upstream driver, and read-only
              // upstream input nets separately so pure buffer removals don't clash on shared
              // upstream read-only inputs.
              std::vector<ieco::InstId> ub_area_insts{inst};
              std::vector<ieco::InstId> ub_neighbors;
              std::vector<ieco::NetId> ub_write_nets;
              std::vector<ieco::NetId> ub_up_in_nets;
              ieco::InstId up_drv_inst = ieco::kInvalidId;
              for (ieco::PinId p : design.instPins(inst)) {
                if (!design.isPinAlive(p)) continue;
                const ieco::NetId n = design.pinNet(p);
                if (n == ieco::kInvalidId || !design.isNetAlive(n) || design.isClockNet(n)) continue;
                ub_write_nets.push_back(n);
                if (design.pinDir(p) == ieco::PinDir::kInput) {
                  const ieco::PinId dp = design.netDriverPin(n);
                  if (dp != ieco::kInvalidId && !design.pinIsIoPort(dp)) {
                    const ieco::InstId di = design.pinInst(dp);
                    if (di != ieco::kInvalidId && di != inst && design.isInstAlive(di)) {
                      up_drv_inst = di;
                      ub_area_insts.push_back(di);
                      ub_neighbors.push_back(di);
                      for (ieco::PinId up : design.instPins(di)) {
                        if (!design.isPinAlive(up) || design.pinDir(up) != ieco::PinDir::kInput) {
                          continue;
                        }
                        const ieco::NetId un = design.pinNet(up);
                        if (un != ieco::kInvalidId && design.isNetAlive(un) &&
                            !design.isClockNet(un) && !timing.isClockNet(un) &&
                            design.netPins(un).size() <= 64u) {
                          ub_up_in_nets.push_back(un);
                        }
                      }
                    }
                  }
                } else if (design.pinDir(p) == ieco::PinDir::kOutput) {
                  for (ieco::PinId sp : design.netPins(n)) {
                    if (sp == p || !design.isPinAlive(sp) || design.pinIsIoPort(sp)) continue;
                    const ieco::InstId si = design.pinInst(sp);
                    if (si != ieco::kInvalidId && si != inst && design.isInstAlive(si)) {
                      ub_neighbors.push_back(si);
                    }
                  }
                }
              }

              bool clash = (pending_unbuf_locked_insts.count(inst) > 0);
              if (!clash && up_drv_inst != ieco::kInvalidId &&
                  pending_unbuf_locked_insts.count(up_drv_inst) > 0) {
                clash = true;
              }
              if (!clash) {
                for (ieco::NetId wn : ub_write_nets) {
                  if (pending_unbuf_write_nets.count(wn) > 0 ||
                      pending_unbuf_read_nets.count(wn) > 0) {
                    clash = true;
                    break;
                  }
                }
              }
              if (clash) {
                next_unbuf_queue.push_back(ci);
                continue;
              }

              ++unbuf_checks;
              wave_made_progress = true;
              SetupOpOptions ub_probe_opts = op_opts;
              ub_probe_opts.dry_run = true;
              auto ub = tryUnbufferInst(inst, eval, ub_probe_opts, &candidates);
              if (ub.removed_cells > 0u) {
                // If upstream driver is co-resized, check its input nets against write nets & cap ledger.
                std::vector<std::pair<ieco::NetId, float>> up_cap_deltas;
                if (ub.co_resized_inst != ieco::kInvalidId && ub.chosen_master != ieco::kInvalidId) {
                  bool up_clash = false;
                  for (ieco::NetId rn : ub_up_in_nets) {
                    if (pending_unbuf_write_nets.count(rn) > 0) {
                      up_clash = true;
                      break;
                    }
                  }
                  if (!up_clash) {
                    up_cap_deltas = computeInstUpstreamCapDeltas(
                        design, timing, ub.co_resized_inst, ub.chosen_master);
                    if (!passesWaveCapLedger(design, timing, up_cap_deltas, unbuf_cap_wave)) {
                      up_clash = true;
                    }
                  }
                  if (up_clash) {
                    next_unbuf_queue.push_back(ci);
                    continue;
                  }
                }
                unbuf_misses = 0;
                pending_unbuf.push_back({inst, ub.co_resized_inst, ub.chosen_master});
                pending_unbuf_neighbors.push_back(std::move(ub_neighbors));
                for (ieco::InstId ai : ub_area_insts) pending_unbuf_area_insts.push_back(ai);
                pending_unbuf_locked_insts.insert(inst);
                if (up_drv_inst != ieco::kInvalidId) pending_unbuf_locked_insts.insert(up_drv_inst);
                for (ieco::NetId wn : ub_write_nets) pending_unbuf_write_nets.insert(wn);
                if (ub.co_resized_inst != ieco::kInvalidId && ub.chosen_master != ieco::kInvalidId) {
                  for (ieco::NetId rn : ub_up_in_nets) pending_unbuf_read_nets.insert(rn);
                  recordWaveCapLedger(up_cap_deltas, unbuf_cap_wave);
                }
              } else {
                ++unbuf_misses;
              }
            }
            if (!pending_unbuf.empty()) {
              flushPendingUnbuf();
            } else if (!wave_made_progress) {
              break;
            }
            unbuf_queue.swap(next_unbuf_queue);
          }
        }

        // Sub-step 0b: Area-Safe Batched Side-LoadDownsize and Batched LogicRestructure.
        // Dry-run probe under local projection and commit in net-disjoint waves (1 authoritative
        // STA sync per batch instead of 1 per cell!).
        std::vector<PendingGateEdit> pending_ld;
        WaveLockState ld_wave;
        pending_ld.reserve(kWaveBatch);
        auto flushPendingLoadDownsize = [&]() {
          if (pending_ld.empty()) return;
          const uint64_t s0 = syncCountNow();
          std::vector<ieco::InstId> ld_area_insts;
          ld_area_insts.reserve(pending_ld.size());
          for (const auto& pe : pending_ld) ld_area_insts.push_back(pe.inst);
          const auto ld_ag = area_tracker.beginEdit(design, ld_area_insts);
          std::unordered_set<ieco::InstId> ld_committed;
          const auto ldc = applyBatchedSingleGateWave(
              eval, pending_ld, opts.zero_displacement_only, opts.check_hold, opts.hold_margin_s,
              op_opts.wns_tolerance_s, opts.max_utilization, &ld_committed);
          area_tracker.commitEdit(design, ld_ag);
          sync_p0b_ld_pass += syncCountNow() - s0;
          res.load_downsizes += ldc.load_downsized;
          res.wave_rollbacks += ldc.rollbacks;
          res.wave_bisections += ldc.bisections;
          p0_commits += ldc.load_downsized;
          pass_commits += ldc.load_downsized;
          total_commits += ldc.load_downsized;
          for (ieco::InstId ci : ld_committed) p0_touched.insert(ci);
          pending_ld.clear();
          ld_wave.clear();
        };

        {
          analysis::LocalConeEvaluator::ScopedForbidExplicitFullTrials forbid_p0_full(eval);
          for (const auto* ci : p0_order) {
            if (total_commits + static_cast<uint32_t>(pending_ld.size()) >= opts.max_commits) break;
            const ieco::InstId inst = ci->inst;
            if (!design.isInstAlive(inst) || design.isInstProtected(inst) ||
                isProtectedClockComb(design, timing, inst) || p0_touched.count(inst) > 0) {
              continue;
            }

            if (opts.allow_load_downsize && ld_checks < p0_check_cap && ld_misses < 64u &&
                ci->worst_out_pin != ieco::kInvalidId && design.isPinAlive(ci->worst_out_pin)) {
              const ieco::NetId out_n = design.pinNet(ci->worst_out_pin);
              if (out_n != ieco::kInvalidId && design.isNetAlive(out_n) &&
                  p0_ld_nets.insert(out_n).second) {
                ++ld_checks;
                const auto ld_wins = probeLoadDownsizeOnNet(
                    out_n, eff_side_floor, eval, scale, candidates, probe_opts);
                if (!ld_wins.empty()) {
                  ld_misses = 0;
                  for (const auto& [sib_inst, cand_m] : ld_wins) {
                    if (total_commits + static_cast<uint32_t>(pending_ld.size()) >= opts.max_commits) {
                      break;
                    }
                    if (!design.isInstAlive(sib_inst) || p0_touched.count(sib_inst) > 0) continue;
                    if (!isInstNetDisjointFromWave(design, timing, sib_inst,
                                                   /*lock_all_inputs=*/false,
                                                   /*lock_small_inputs=*/false, ld_wave,
                                                   /*lock_clock_net=*/false)) {
                      continue;
                    }
                    pending_ld.push_back({BatchEditKind::kLoadDownsize, sib_inst, cand_m});
                    lockInstInWave(design, timing, sib_inst, /*lock_all_inputs=*/false,
                                   /*lock_small_inputs=*/false, ld_wave,
                                   /*lock_clock_net=*/false);
                    if (pending_ld.size() >= kWaveBatch) {
                      flushPendingLoadDownsize();
                    }
                  }
                } else {
                  ++ld_misses;
                }
              }
            }
          }
          flushPendingLoadDownsize();

          // Batched Phase 0b LogicRestructure: probe in read-only TrialScope and pack up to
          // kWaveBatch disjoint restructures per wave (at most 2 waves/pass).
          if (opts.allow_logic_restructure) {
            constexpr uint32_t kMaxLrWaves = 2u;
            std::vector<PendingLogicRestructure> pending_lr;
            std::vector<ieco::InstId> pending_lr_area_insts;
            std::unordered_set<ieco::InstId> lr_locked_insts;
            std::unordered_set<ieco::NetId> lr_write_nets;
            std::unordered_set<ieco::NetId> lr_read_nets;
            pending_lr.reserve(kWaveBatch);

            auto flushPendingLr = [&]() {
              if (pending_lr.empty()) return;
              const uint64_t s0 = syncCountNow();
              const auto lr_ag = area_tracker.beginEdit(design, pending_lr_area_insts);
              std::vector<bool> flags;
              const uint32_t c_cnt =
                  applyLogicRestructureBatch(pending_lr, eval, op_opts, candidates, &flags);
              area_tracker.commitEdit(design, lr_ag);
              sync_p0b_lr_pass += syncCountNow() - s0;
              if (c_cnt > 0u) {
                res.restructures += c_cnt;
                p0_commits += c_cnt;
                pass_commits += c_cnt;
                total_commits += c_cnt;
                for (size_t li = 0; li < pending_lr.size(); ++li) {
                  if (!flags[li]) continue;
                  p0_touched.insert(pending_lr[li].prev_inst);
                  p0_touched.insert(pending_lr[li].inst);
                }
              }
              pending_lr.clear();
              pending_lr_area_insts.clear();
              lr_locked_insts.clear();
              lr_write_nets.clear();
              lr_read_nets.clear();
            };

            std::vector<const analysis::ConeInstInfo*> lr_queue;
            lr_queue.reserve(p0_order.size());
            for (const auto* ci : p0_order) {
              const ieco::InstId inst = ci->inst;
              if (!design.isInstAlive(inst) || design.isInstProtected(inst) ||
                  design.isInstSequential(inst) || isProtectedClockComb(design, timing, inst) ||
                  p0_touched.count(inst) > 0) {
                continue;
              }
              lr_queue.push_back(ci);
            }
            std::vector<const analysis::ConeInstInfo*> next_lr_queue;

            for (uint32_t lr_wave = 0;
                 lr_wave < kMaxLrWaves && !lr_queue.empty() && total_commits < opts.max_commits &&
                 rest_checks < p0_check_cap && rest_misses < 64u;
                 ++lr_wave) {
              next_lr_queue.clear();
              bool wave_made_progress = false;
              for (size_t qi = 0; qi < lr_queue.size(); ++qi) {
                if (total_commits + static_cast<uint32_t>(pending_lr.size()) >= opts.max_commits ||
                    pending_lr.size() >= kWaveBatch) {
                  next_lr_queue.insert(next_lr_queue.end(),
                                       lr_queue.begin() + static_cast<ptrdiff_t>(qi),
                                       lr_queue.end());
                  break;
                }
                if (rest_checks >= p0_check_cap || rest_misses >= 64u) break;
                const auto* ci = lr_queue[qi];
                const ieco::InstId inst = ci->inst;
                if (!design.isInstAlive(inst) || design.isInstProtected(inst) ||
                    design.isInstSequential(inst) || isProtectedClockComb(design, timing, inst) ||
                    p0_touched.count(inst) > 0) {
                  continue;
                }
                // Find critical direct single-fanout predecessor driving an input pin of `inst`.
                ieco::InstId prev_i = ieco::kInvalidId;
                float best_in_slk = std::numeric_limits<float>::infinity();
                for (ieco::PinId p : design.instPins(inst)) {
                  if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput ||
                      timing.isClockPin(p)) {
                    continue;
                  }
                  const ieco::NetId n = design.pinNet(p);
                  if (n == ieco::kInvalidId || !design.isNetAlive(n) ||
                      design.netPins(n).size() != 2) {
                    continue;
                  }
                  const ieco::PinId dp = design.netDriverPin(n);
                  if (dp == ieco::kInvalidId || design.pinIsIoPort(dp)) continue;
                  const ieco::InstId di = design.pinInst(dp);
                  if (di == ieco::kInvalidId || di == inst || !design.isInstAlive(di) ||
                      design.isInstSequential(di) || p0_touched.count(di) > 0) {
                    continue;
                  }
                  const float sl = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
                  if (std::isfinite(sl) && sl < best_in_slk) {
                    best_in_slk = sl;
                    prev_i = di;
                  }
                }
                if (prev_i == ieco::kInvalidId) continue;

                if (lr_locked_insts.count(prev_i) > 0 || lr_locked_insts.count(inst) > 0) {
                  next_lr_queue.push_back(ci);
                  continue;
                }

                ++rest_checks;
                wave_made_progress = true;
                auto lr_prop = probeLogicRestructure(prev_i, inst, eval, candidates, probe_opts);
                if (lr_prop.has_value()) {
                  bool net_clash = false;
                  for (ieco::NetId wn : lr_prop->write_nets) {
                    if (lr_write_nets.count(wn) > 0 || lr_read_nets.count(wn) > 0) {
                      net_clash = true;
                      break;
                    }
                  }
                  if (!net_clash) {
                    for (ieco::NetId rn : lr_prop->read_nets) {
                      if (lr_write_nets.count(rn) > 0) {
                        net_clash = true;
                        break;
                      }
                    }
                  }
                  if (net_clash) {
                    next_lr_queue.push_back(ci);
                    continue;
                  }
                  rest_misses = 0;
                  lr_locked_insts.insert(prev_i);
                  lr_locked_insts.insert(inst);
                  pending_lr_area_insts.push_back(prev_i);
                  pending_lr_area_insts.push_back(inst);
                  for (ieco::NetId wn : lr_prop->write_nets) lr_write_nets.insert(wn);
                  for (ieco::NetId rn : lr_prop->read_nets) lr_read_nets.insert(rn);
                  pending_lr.push_back(std::move(*lr_prop));
                } else {
                  ++rest_misses;
                }
              }
              if (!pending_lr.empty()) {
                flushPendingLr();
              } else if (!wave_made_progress) {
                break;
              }
              lr_queue.swap(next_lr_queue);
            }
          }
        }
        if (p0_commits > 0) {
          invalidateFailedAroundInsts(p0_touched);
          const uint64_t s0 = syncCountNow();
          timing.updateIncremental();
          cone = analysis::CriticalConeGraph::build(design, timing, scale, c_opts);
          sync_cone_pass += syncCountNow() - s0;
          if (cone.empty()) break;
        }
      }

      BonnRoiCostModel cost_model = BonnRoiCostModel::fromScale(
          scale, cone, has_abacus, opts.wns_weight, opts.tns_weight, opts.roi_eps_cost);
      if (opts.search.sched) cost_model.reward_negative_cost = true;
      auto vgraph = cone.makeVirtualSlackGraph();
      std::unordered_set<ieco::InstId> phase_a_committed;

      // =====================================================================
      // Phase A: Analytical 2-Stage NLDM Pre-Probe -> Top-K TrialScope Verify
      // -> Global ROI + VirtualSlackGraph + Cap-Ledger Wave Commit
      // Adaptive multi-wave (1..3 waves/pass): stays fast (1 wave) on tight/converging
      // designs, automatically deepens to 2-3 waves when wave yield is clean & high!
      // =====================================================================
      // Keep one slot for buffering on a negative-slack design. Leave the last
      // pass and singleton budgets unrestricted so unused slots return to sizing.
      const bool reserve_buffer = independent_buffers && pass + 1u < opts.max_passes &&
                                  total_commits + 1u < opts.max_commits &&
                                  timing.globalMetrics().setup_wns < 0.0f &&
                                  !areaExhausted(total_area_cap_um2);
      const uint32_t sizing_limit = opts.max_commits - static_cast<uint32_t>(reserve_buffer);
      for (int wave_idx = 0; wave_idx < 3 && total_commits < sizing_limit; ++wave_idx) {
        if (wave_idx > 0) {
          const uint64_t s_c = syncCountNow();
          cone = analysis::CriticalConeGraph::build(design, timing, scale, c_opts);
          sync_cone_pass += syncCountNow() - s_c;
          if (cone.empty()) break;
          vgraph = cone.makeVirtualSlackGraph();
        }
        const double wave_theta = currentShadowPrice(0.0, phase_a_area_cap_um2);
        std::vector<PhaseAProposal> proposals;

        // A1. EndpointFF shortlist (top-24 violating capture FFs sorted worst-slack first;
        // skip ICGs BEFORE incrementing ff_probed so un-sizable reg2icg endpoints never
        // consume the EndpointFF budget, and score each FF against its own path-group WNS!).
        if (opts.allow_endpoint_ff && wave_idx == 0) {
          std::unordered_set<ieco::InstId> seen_ff;
          uint32_t ff_probed = 0;
          for (const auto& [ep_pin, ep_slk] : cone.activeEndpoints()) {
            if (ff_probed >= 24) break;
            if (!design.isPinAlive(ep_pin) || design.pinIsIoPort(ep_pin)) continue;
            const ieco::InstId ep_ff = design.pinInst(ep_pin);
            if (ep_ff == ieco::kInvalidId || !design.isInstAlive(ep_ff) ||
                design.isInstProtected(ep_ff) || !design.isInstSequential(ep_ff) ||
                timing.isMasterClockGating(design.instMaster(ep_ff)) ||
                !seen_ff.insert(ep_ff).second || failed_hard.count(ep_ff) > 0) {
              continue;
            }
            ++ff_probed;
            ++res.trial_probes;
            SetupOpOptions ff_opts = probe_opts;
            ff_opts.bonn_cost_model = &cost_model;
            ff_opts.gain_calibrator = &calibrator;
            const uint32_t ep_idx = cone.pinIndex(ep_pin);
            const double ep_tns =
                (cone.hasNegViolations() && ep_idx != analysis::CriticalConeGraph::kInvalidIdx)
                    ? (cone.nodes()[ep_idx].ep_mass / std::max(1.0, cone.totalEpMass()))
                    : 0.0;
            const uint32_t ep_dom =
                (ep_idx != analysis::CriticalConeGraph::kInvalidIdx)
                    ? cone.nodes()[ep_idx].clock_domain
                    : 0u;
            const float ref_wns =
                cone.domainGroupWns(ep_dom, analysis::EndpointGroup::kReg2Reg);
            const double span =
                std::max(0.0, static_cast<double>(opts.slack_margin_s - ref_wns));
            const double tau = std::max(0.5 * static_cast<double>(scale.d_fo4), 0.15 * span);
            const double wns_p =
                std::exp(-std::min(50.0, std::max(0.0, static_cast<double>(ep_slk - ref_wns)) / tau));
            ff_opts.cone_weight =
                0.50 + opts.wns_weight * wns_p +
                (cone.hasNegViolations() ? opts.tns_weight * (std::sqrt(ep_tns) + ep_tns) : 0.0);
            ff_opts.roi_shadow_price_s = wave_theta;
            ff_opts.target_slack_s = opts.slack_margin_s;
            ff_opts.active_orig_slack_s = ep_slk;

            const auto ef = tryEndpointFFMove(ep_ff, ep_pin, eval, candidates, dap_table, ff_opts);
            if (ef.chosen_master != ieco::kInvalidId) {
              PhaseAProposal p;
              p.kind = BatchEditKind::kEndpointFF;
              p.inst = ep_ff;
              p.target_master = ef.chosen_master;
              p.is_tier0 = ef.is_tier0;
              p.roi = ef.roi;
              p.area_delta_um2 = ef.area_delta_um2;
              p.out_gain_s = ef.cone_slack_gain_s;
              p.orig_slack_s = ep_slk;
              p.upstream_cap_deltas =
                  computeInstUpstreamCapDeltas(design, timing, ep_ff, ef.chosen_master);
              proposals.push_back(std::move(p));
            } else {
              failed_by_theta.insert(ep_ff);
            }
          }
        }

        // A2. Fast read-only 2-stage NLDM analytical pre-prober across up to 1,024 cone drivers!
        std::unordered_set<ieco::InstId> skip_set = failed_hard;
        skip_set.insert(failed_by_theta.begin(), failed_by_theta.end());
        AnalyticalPreProbeOptions a_opts;
        a_opts.zero_displacement_only = opts.zero_displacement_only;
        a_opts.flow_ranking = opts.flow_ranking;
        a_opts.exclude_buffers = false;    // Surviving buffers passed Phase 0 unbuffer!
        a_opts.exclude_inverters = false;  // Surviving inverters passed Phase 0 restructure!
        a_opts.max_drivers = opts.max_analytical_drivers;
        a_opts.roi_cutoff_s = wave_theta;
        a_opts.target_slack_s = opts.slack_margin_s;
        a_opts.field_port = opts.field_port;
        a_opts.skip_insts = &skip_set;
        a_opts.calibrator = &calibrator;
        const auto ana = runAnalyticalPreProbe(design, timing, cone, scale, candidates, cost_model,
                                               a_opts);
        res.analytical_probes += ana.drivers_evaluated;

        // Build bounded verification shortlist: top analytical winners + WNS-tail PinSwap/fallback slots.
        // When a non-reg2reg group (e.g. CTS reg2icg skew or IO reg2out) is strictly worse than
        // violating reg2reg paths, reserve at least 67% of verify_list slots for reg2reg-feeding
        // gates so unfixable reg2icg tails can never starve reg2reg convergence!
        std::vector<ieco::InstId> verify_list;
        std::unordered_set<ieco::InstId> verify_seen;
        const size_t max_v = std::max<size_t>(16u, opts.max_trial_verify_per_wave);
        verify_list.reserve(max_v);
        const bool protect_r2r =
            cone.hasNegReg2Reg() && (cone.activeWns() < cone.reg2regWns() - 5e-12f);
        if (protect_r2r) {
          const size_t max_non_r2r = std::max<size_t>(4u, max_v / 3u);
          size_t non_r2r_taken = 0;
          std::vector<ieco::InstId> deferred_non_r2r;
          for (const auto& ac : ana.candidates) {
            if (verify_list.size() >= max_v) break;
            const auto* ci = cone.instInfo(ac.inst);
            const bool is_r2r = (!ci || ci->feedsReg2Reg());
            if (!is_r2r && non_r2r_taken >= max_non_r2r) {
              deferred_non_r2r.push_back(ac.inst);
              continue;
            }
            if (verify_seen.insert(ac.inst).second) {
              verify_list.push_back(ac.inst);
              if (!is_r2r) ++non_r2r_taken;
            }
          }
          for (ieco::InstId inst : deferred_non_r2r) {
            if (verify_list.size() >= max_v) break;
            if (verify_seen.insert(inst).second) verify_list.push_back(inst);
          }
        } else {
          for (const auto& ac : ana.candidates) {
            if (verify_list.size() >= max_v) break;
            if (verify_seen.insert(ac.inst).second) verify_list.push_back(ac.inst);
          }
        }
        // Fallback & WNS-tail PinSwap protection: if analytical returned few candidates or
        // skipped max-drive WNS gates that can still PinSwap, backfill from Bucket 0/cone.
        if (verify_list.size() < max_v) {
          std::vector<const analysis::ConeInstInfo*> backfill;
          backfill.reserve(cone.insts().size());
          for (const auto& ci : cone.insts()) {
            if (skip_set.count(ci.inst) == 0 && verify_seen.count(ci.inst) == 0 &&
                design.isInstAlive(ci.inst) && !design.isInstProtected(ci.inst) &&
                !isProtectedClockComb(design, timing, ci.inst)) {
              backfill.push_back(&ci);
            }
          }
          std::sort(backfill.begin(), backfill.end(),
                    [protect_r2r, &opts](const analysis::ConeInstInfo* a, const analysis::ConeInstInfo* b) {
                      if (a->slack_bucket != b->slack_bucket) return a->slack_bucket < b->slack_bucket;
                      if (protect_r2r && a->feedsReg2Reg() != b->feedsReg2Reg()) {
                        return a->feedsReg2Reg() > b->feedsReg2Reg();
                      }
                      if (opts.flow_ranking && a->queueWeight() != b->queueWeight())
                        return a->queueWeight() > b->queueWeight();
                      if (a->weight != b->weight) return a->weight > b->weight;
                      if (a->orig_slack_s != b->orig_slack_s) return a->orig_slack_s < b->orig_slack_s;
                      return a->inst < b->inst;
                    });
          const size_t cap_backfill = ana.candidates.empty() ? max_v : std::min(max_v, verify_list.size() + 12u);
          for (const auto* ci : backfill) {
            if (verify_list.size() >= cap_backfill) break;
            if (verify_seen.insert(ci->inst).second) verify_list.push_back(ci->inst);
          }
        }

        // A3. Exact TrialScope dry-run verification ONLY on shortlisted Top-K winners.
        {
          analysis::LocalConeEvaluator::ScopedForbidExplicitFullTrials forbid_phase_a_full(eval);
          for (ieco::InstId inst : verify_list) {
          if (!design.isInstAlive(inst) || design.isInstProtected(inst)) continue;
          const auto* cinfo = cone.instInfo(inst);
          const double wg = cinfo ? cinfo->weight : 1.0;
          const float orig_s = cinfo ? cinfo->orig_slack_s : pass_before.setup_wns;

          SetupOpOptions inst_opts = probe_opts;
          inst_opts.bonn_cost_model = &cost_model;
          inst_opts.gain_calibrator = &calibrator;
          inst_opts.cone_weight = wg;
          inst_opts.roi_shadow_price_s = wave_theta;
          inst_opts.target_slack_s = opts.slack_margin_s;
          inst_opts.active_orig_slack_s = orig_s;

          ++res.trial_probes;
          bool proposed_any = false;
          const auto up = tryUpsizeInst(inst, eval, candidates, dap_table, inst_opts);
          if (up.chosen_master != ieco::kInvalidId) {
            PhaseAProposal p;
            p.kind = BatchEditKind::kUpsize;
            p.inst = inst;
            p.target_master = up.chosen_master;
            p.is_tier0 = up.is_tier0;
            p.roi = up.roi;
            p.area_delta_um2 = up.area_delta_um2;
            p.out_gain_s = up.cone_slack_gain_s;
            p.orig_slack_s = orig_s;
            p.upstream_cap_deltas =
                computeInstUpstreamCapDeltas(design, timing, inst, up.chosen_master);
            proposals.push_back(std::move(p));
            proposed_any = true;
          }
          // In aggressive/coordinated mode, let zero-area PinSwap compete alongside Upsize
          // on the same combinational driver instead of short-circuiting after Upsize!
          if (!design.isInstSequential(inst) && opts.allow_pin_swap &&
              (!proposed_any || agg_ops)) {
            const auto ps = trySwapEquivalentPins(inst, eval, inst_opts, &candidates);
            if (!ps.pin_perm.empty() ||
                (ps.swap_pin_a != ieco::kInvalidId && ps.swap_pin_b != ieco::kInvalidId)) {
              PhaseAProposal p;
              p.kind = BatchEditKind::kPinSwap;
              p.inst = inst;
              p.pin_a = ps.swap_pin_a;
              p.pin_b = ps.swap_pin_b;
              p.pin_perm = ps.pin_perm;
              if (p.pin_perm.empty()) p.pin_perm.setSingle(ps.swap_pin_a, ps.swap_pin_b);
              p.is_tier0 = true;
              p.roi = ps.roi;
              p.area_delta_um2 = 0.0;
              p.out_gain_s = ps.cone_slack_gain_s;
              p.orig_slack_s = orig_s;
              proposals.push_back(std::move(p));
              proposed_any = true;
            }
          }
          if (proposed_any) continue;
          if (wave_theta > eff_roi_floor * 1.05) {
            failed_by_theta.insert(inst);
          } else {
            failed_hard.insert(inst);
          }
          }
        }

        if (proposals.empty()) break;

        // A4. Pure unified global ROI sort + VirtualSlackGraph over-fix guard + Net-Disjoint + Cap-Ledger pack.
        std::sort(proposals.begin(), proposals.end(),
                  [&](const PhaseAProposal& a, const PhaseAProposal& b) {
                    if (opts.flow_ranking) {
                      const double ra = cone.flowRank(a.inst, a.roi);
                      const double rb = cone.flowRank(b.inst, b.roi);
                      if (ra != rb) return ra > rb;
                    } else if (a.roi != b.roi) {
                      return a.roi > b.roi;
                    }
                    if (a.orig_slack_s != b.orig_slack_s) return a.orig_slack_s < b.orig_slack_s;
                    if (a.inst != b.inst) return a.inst < b.inst;
                    return static_cast<uint8_t>(a.kind) < static_cast<uint8_t>(b.kind);
                  });

        WaveLockState wave;
        std::vector<PendingGateEdit> pending;
        pending.reserve(adaptive_wave_batch);
        double pending_area_um2 = 0.0;
        double sum_pred_gain_s = 0.0;

        for (const auto& p : proposals) {
          if (pending.size() >= adaptive_wave_batch ||
              total_commits + pending.size() >= sizing_limit) {
            break;
          }
          if (!design.isInstAlive(p.inst) || design.isInstProtected(p.inst)) continue;

          // VirtualSlackGraph check: skip if disjoint earlier edits in this wave already closed path!
          const float v_slk = vgraph.instEstimatedSlack(p.inst, p.orig_slack_s);
          if (v_slk >= opts.slack_margin_s - op_opts.min_gain_s) continue;

          // Live Bonn shadow price re-check as wave consumes area budget.
          const double live_theta = currentShadowPrice(pending_area_um2, phase_a_area_cap_um2);
          if (!p.is_tier0 && p.roi < live_theta) continue;
          if (use_area_budget && p.area_delta_um2 > 1e-9 &&
              areaGrowthUm2() + pending_area_um2 + p.area_delta_um2 > phase_a_area_cap_um2) {
            continue;
          }

          const bool lock_all_in = (p.kind == BatchEditKind::kPinSwap);
          const bool lock_clk = (p.kind == BatchEditKind::kEndpointFF);
          if (!isInstNetDisjointFromWave(design, timing, p.inst, lock_all_in,
                                         /*lock_small_inputs=*/true, wave, lock_clk)) {
            continue;
          }
          if (!passesWaveCapLedger(design, timing, p.upstream_cap_deltas, wave)) {
            continue;
          }

          pending.push_back({p.kind, p.inst, p.target_master, p.pin_a, p.pin_b, p.pin_perm});
          pending_area_um2 += p.area_delta_um2;
          sum_pred_gain_s += std::max(0.0, p.out_gain_s);
          lockInstInWave(design, timing, p.inst, lock_all_in, /*lock_small_inputs=*/true, wave,
                         lock_clk);
          recordWaveCapLedger(p.upstream_cap_deltas, wave);
          if (p.out_gain_s > 0.0) {
            vgraph.applyInstDelayDelta(p.inst, -static_cast<float>(p.out_gain_s));
          }
        }

        if (pending.empty()) break;

        const auto before_wave_m = timing.globalMetrics();
        std::vector<ieco::InstId> wave_insts;
        wave_insts.reserve(pending.size());
        for (const auto& pe : pending) wave_insts.push_back(pe.inst);
        const uint64_t s_pa = syncCountNow();
        const auto wave_ag = area_tracker.beginEdit(design, wave_insts);
        std::unordered_set<ieco::InstId> wave_committed;
        const auto c = applyBatchedSingleGateWave(
            eval, pending, opts.zero_displacement_only, opts.check_hold, opts.hold_margin_s,
            op_opts.wns_tolerance_s, opts.max_utilization, &wave_committed);
        area_tracker.commitEdit(design, wave_ag);
        sync_pa_pass += syncCountNow() - s_pa;
        ++pass_waves;
        res.upsized_cells += c.upsized;
        res.endpoint_ff_swaps += c.endpoint_ffs;
        res.pin_swaps += c.pin_swapped;
        res.wave_rollbacks += c.rollbacks;
        res.wave_bisections += c.bisections;
        pass_rollbacks += (c.rollbacks > 0 ? 1u : 0u);
        pass_commits += c.total();
        total_commits += c.total();
        phase_a_committed.insert(wave_committed.begin(), wave_committed.end());
        // Cool down any edit that was packed into a rolled-back wave without committing
        // so consecutive passes do not repeatedly collide on the same pair.
        if (c.rollbacks > 0) {
          for (const auto& pe : pending) {
            if (wave_committed.count(pe.inst) == 0) failed_by_theta.insert(pe.inst);
          }
        }
        invalidateFailedAroundInsts(wave_committed);

        if (c.total() > 0 && sum_pred_gain_s > 1e-13) {
          const auto after_wave_m = timing.globalMetrics();
          const double meas_wns = std::max(0.0, static_cast<double>(after_wave_m.setup_wns -
                                                                    before_wave_m.setup_wns));
          const double meas_tns = std::max(0.0, static_cast<double>(after_wave_m.setup_tns -
                                                                    before_wave_m.setup_tns));
          const double avg_pred = sum_pred_gain_s / static_cast<double>(pending.size());
          const double avg_meas = std::max(meas_wns, meas_tns / std::max(1.0, static_cast<double>(c.total())));
          if (avg_meas > 1e-13) calibrator.observe(SetupOpClass::kUpsize, avg_pred, avg_meas);
        } else if (c.total() == 0) {
          break;
        }
        // Adaptive multi-wave continuation gate: only launch another wave inside the same
        // pass when this wave had zero rollbacks, strong disjoint yield (>= 8 commits),
        // >25% Phase-A area headroom left, and WNS still below target!
        const bool keep_waving =
            (c.rollbacks == 0 && c.total() >= 8u &&
             (!use_area_budget || areaGrowthUm2() < 0.75 * phase_a_area_cap_um2) &&
             timing.globalMetrics().setup_wns < opts.slack_margin_s);
        if (!keep_waving) break;
      }

      // =====================================================================
      // Phase B: By default, all structural proposals share a single wave.
      // Optionally run the buffer operators first and refresh the cone after
      // any commits, so other operators see the actual post-buffer timing.
      // =====================================================================
      const bool need_phase_b =
          (!opts.zero_displacement_only &&
           (opts.allow_vg_rebuffer || allow_iso || allow_inv2 || opts.allow_clone || opts.allow_gate_move ||
            opts.allow_chain_resize));
      auto runStructuralWave = [&](bool probe_buffers, bool probe_others, bool rebuild) {
        if (total_commits >= opts.max_commits ||
            !(timing.globalMetrics().setup_wns < opts.slack_margin_s)) return;
        if (rebuild) {
          const uint64_t s_c = syncCountNow();
          cone = analysis::CriticalConeGraph::build(design, timing, scale, c_opts);
          sync_cone_pass += syncCountNow() - s_c;
        }
        if (!cone.empty()) {
          const BonnRoiCostModel b_cost_model = BonnRoiCostModel::fromScale(
              scale, cone, has_abacus, opts.wns_weight, opts.tns_weight, opts.roi_eps_cost);
          auto b_vgraph = cone.makeVirtualSlackGraph();
          const bool positive_push = (cone.activeWns() >= 0.0f);
          const double b_theta = currentShadowPrice(0.0, total_area_cap_um2);
          const bool post_gr_move = eval.routing().isAttached();

          // Two specialized Phase B orderings:
          //  1. `topo_overload_list` (ecc-sizer TopoBreakthrough parity): sorted by
          //     overload times log-scaled priority (conserved flow or legacy weight) +
          //     `isBufferProbeWorthy` pre-filter so F_in=0 overloaded DFFs (e.g. DFFQX2/DFFRQX2
          //     at 40-55 fF) are always probed first by LoadIsolation / InverterPair / VG!
          //  2. `bot_list`: sorted by `weight * (1 + ov) * hourglass_boost` for Clone/Pair/Chain/Move.
          struct BotItem {
            const analysis::ConeInstInfo* info = nullptr;
            double topo_prio = 0.0;
            double wire_delay_score = 0.0;
          };
          std::vector<BotItem> topo_overload_list;
          std::vector<BotItem> bot_list;
          if (probe_buffers) topo_overload_list.reserve(cone.insts().size());
          if (probe_others) bot_list.reserve(cone.insts().size());
          for (const auto& ci : cone.insts()) {
            const double ov = coneDriverOverload(ci);
            if (probe_buffers) {
              const double q = opts.flow_ranking ? ci.queueWeight() : ci.weight;
              const double qlog = 1.0 + std::log2(std::max(1.0, q));
              topo_overload_list.push_back({&ci, (1.0 + ov) * qlog, 0.0});
            }
            if (probe_others) {
              bot_list.push_back({&ci, ci.weight * (1.0 + ov) * ci.hourglass_boost, 0.0});
            }
          }
          auto cmpBot = [](const BotItem& a, const BotItem& b) {
            if (a.info->slack_bucket != b.info->slack_bucket) {
              return a.info->slack_bucket < b.info->slack_bucket;
            }
            if (a.topo_prio != b.topo_prio) return a.topo_prio > b.topo_prio;
            if (a.info->orig_slack_s != b.info->orig_slack_s) {
              return a.info->orig_slack_s < b.info->orig_slack_s;
            }
            return a.info->inst < b.info->inst;
          };
          std::sort(topo_overload_list.begin(), topo_overload_list.end(), cmpBot);
          // Give loaded launch nets AND electrically heavy-wire critical outputs
          // (ranked by sheddable wire-RC delay R_drv * C_wire, unifying DFF*/Q and
          // FO=1..8 10-35 fF logic outputs) first access to Phase-B isolation/VG quotas!
          const float launch_band_s = std::max(1.5f * scale.d_fo4, 20e-12f);
          const float heavy_stage_s = 2.5f * std::max(scale.d_fo4, 15e-12f);
          const float heavy_cap_f = 3.0f * std::max(scale.c_buf_typ, 1e-15f);
          auto netWireDelayScore = [&](const analysis::ConeInstInfo& ci) -> double {
            if (ci.worst_out_pin == ieco::kInvalidId || !design.isPinAlive(ci.worst_out_pin)) {
              return 0.0;
            }
            const ieco::NetId on = design.pinNet(ci.worst_out_pin);
            if (on == ieco::kInvalidId || !design.isNetAlive(on)) return 0.0;
            const float ncap = timing.netTotalCap(on, ieco::CornerMode::kLate);
            float pin_sum = 0.0f;
            for (ieco::PinId np : design.netPins(on)) {
              if (np == ci.worst_out_pin || !design.isPinAlive(np)) continue;
              const float pc = timing.pinInputCap(np);
              if (std::isfinite(pc) && pc > 0.0f) pin_sum += pc;
            }
            const bool is_seq = design.isInstSequential(ci.inst);
            const auto* cinfo = candidates.info(design.instMaster(ci.inst));
            const float r_drv = (cinfo && cinfo->drive_res_ohm > 0.0f) ? cinfo->drive_res_ohm : 0.0f;
            return detail::computeSheddableWireDelayScore(ncap, pin_sum, r_drv, is_seq);
          };
          const auto isHeavyCriticalTail = [&](const analysis::ConeInstInfo& ci) -> bool {
            if (ci.slack_bucket > 1u || !std::isfinite(ci.orig_slack_s)) return false;
            const bool is_seq = design.isInstSequential(ci.inst);
            if (is_seq && ci.orig_slack_s <= cone.activeWns() + launch_band_s) {
              return true;
            }
            if (ci.worst_out_pin == ieco::kInvalidId || !design.isPinAlive(ci.worst_out_pin)) {
              return false;
            }
            const ieco::NetId on = design.pinNet(ci.worst_out_pin);
            if (on == ieco::kInvalidId || !design.isNetAlive(on)) return false;
            const float ncap = timing.netTotalCap(on, ieco::CornerMode::kLate);
            const float max_cap = timing.pinMaxCapLimit(ci.worst_out_pin);
            if (std::isfinite(ncap) && std::isfinite(max_cap) && max_cap > 0.0f &&
                ncap > 0.80f * max_cap) {
              return true;
            }
            float pin_sum = 0.0f;
            for (ieco::PinId np : design.netPins(on)) {
              if (np == ci.worst_out_pin || !design.isPinAlive(np)) continue;
              const float pc = timing.pinInputCap(np);
              if (std::isfinite(pc) && pc > 0.0f) pin_sum += pc;
            }
            const auto* cinfo = candidates.info(design.instMaster(ci.inst));
            const float r_drv = (cinfo && cinfo->drive_res_ohm > 0.0f) ? cinfo->drive_res_ohm : 0.0f;
            if (detail::isHeavyWireIsolationCandidate(
                    ncap, pin_sum, r_drv, scale.d_fo4, scale.c_buf_typ, is_seq)) {
              return true;
            }
            if (!std::isfinite(ncap) || ncap <= heavy_cap_f) return false;
            auto pinLateArr = [&](ieco::PinId p) -> float {
              const float ar = timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
              const float af = timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
              if (std::isfinite(ar) && std::isfinite(af)) return std::max(ar, af);
              if (std::isfinite(ar)) return ar;
              return af;
            };
            float max_sink_arr = -std::numeric_limits<float>::infinity();
            for (ieco::PinId p : design.netPins(on)) {
              if (p == ci.worst_out_pin || !design.isPinAlive(p)) continue;
              const float a = pinLateArr(p);
              if (std::isfinite(a) && a > max_sink_arr) max_sink_arr = a;
            }
            if (!std::isfinite(max_sink_arr)) return false;
            float ref_arr = -std::numeric_limits<float>::infinity();
            for (ieco::PinId ip : design.instPins(ci.inst)) {
              if (!design.isPinAlive(ip) || design.pinDir(ip) != ieco::PinDir::kInput) continue;
              const bool is_clk = timing.isClockPin(ip);
              if (is_seq && !is_clk) continue;
              if (!is_seq && is_clk) continue;
              const float ia = pinLateArr(ip);
              if (std::isfinite(ia) && ia > ref_arr) ref_arr = ia;
            }
            return std::isfinite(ref_arr) && (max_sink_arr - ref_arr > heavy_stage_s);
          };
          if (allow_inv2 || allow_iso || opts.allow_vg_rebuffer) {
            auto heavy_end = std::stable_partition(
                topo_overload_list.begin(), topo_overload_list.end(),
                [&](const BotItem& item) { return isHeavyCriticalTail(*item.info); });
            // Precompute sheddable wire-RC delay ONCE outside sort (R01: O(K*F) vs O(K log K * F))
            // and use exact total-order tie-breaking!
            for (auto it = topo_overload_list.begin(); it != heavy_end; ++it) {
              it->wire_delay_score = netWireDelayScore(*it->info);
            }
            std::stable_sort(topo_overload_list.begin(), heavy_end,
                             [](const BotItem& a, const BotItem& b) {
                               if (a.info->slack_bucket != b.info->slack_bucket) {
                                 return a.info->slack_bucket < b.info->slack_bucket;
                               }
                               if (a.wire_delay_score != b.wire_delay_score) {
                                 return a.wire_delay_score > b.wire_delay_score;
                               }
                               if (a.info->orig_slack_s != b.info->orig_slack_s) {
                                 return a.info->orig_slack_s < b.info->orig_slack_s;
                               }
                               return a.info->inst < b.info->inst;
                             });
          }

          std::sort(bot_list.begin(), bot_list.end(), cmpBot);
          // Only the WNS bucket can receive compound resize probes. Preserve
          // its existing priority on ties and leave mixed operator waves alone.
          if (opts.prioritize_shared_resizes && !opts.allow_clone && !opts.allow_gate_move) {
            const auto end = std::find_if(bot_list.begin(), bot_list.end(),
                [](const BotItem& item) { return item.info->slack_bucket != 0u; });
            std::stable_sort(bot_list.begin(), end, [](const BotItem& a, const BotItem& b) {
              return a.info->fanout_flow > b.info->fanout_flow;
            });
          }

          std::vector<StructuralProposal> b_proposals, vg_backups;
          uint32_t clone_p = 0, move_p = 0;
          uint32_t clone_non_r2r = 0, move_non_r2r = 0;
          const bool b_protect_r2r =
              cone.hasNegReg2Reg() && (cone.activeWns() < cone.reg2regWns() - 5e-12f);
          const auto* resize_lib = opts.prioritize_shared_resizes ? &candidates : nullptr;
          const bool deep_viol = (cone.activeWns() < -2.0f * std::max(scale.d_fo4, 25e-12f));
          const uint32_t b_cone_n = static_cast<uint32_t>(cone.insts().size());
          const uint32_t eff_pair_cap =
              (agg_ops || deep_viol)
                  ? std::max(opts.max_phase_b_pair_probes,
                             std::clamp<uint32_t>(b_cone_n / 48u, 28u, 44u))
                  : opts.max_phase_b_pair_probes;
          const uint32_t eff_chain_cap =
              (agg_ops || deep_viol)
                  ? std::max(opts.max_phase_b_chain_probes,
                             std::clamp<uint32_t>(b_cone_n / 48u, 28u, 44u))
                  : opts.max_phase_b_chain_probes;
          const uint32_t eff_clone_cap =
              (agg_ops || deep_viol)
                  ? std::max(opts.max_phase_b_clone_probes,
                             std::clamp<uint32_t>(b_cone_n / 32u, 40u, 64u))
                  : opts.max_phase_b_clone_probes;
          detail::ResizeProbeBudget pair_budget(eff_pair_cap, b_protect_r2r, resize_lib);
          detail::ResizeProbeBudget chain_budget(eff_chain_cap, b_protect_r2r, resize_lib);
          auto nonR2rCap = [](uint32_t cap) -> uint32_t {
            return std::max<uint32_t>(1u, (cap * 35u) / 100u);
          };

          const bool per_net = op_opts.vg_output_arcs;
          auto probeVg = [&](ieco::NetId net, const SetupOpOptions& options) {
            ++vg_probes;
            recordProbe(StructuralProposalKind::kVgRebuffer);
            ++res.trial_probes;
            std::optional<StructuralProposal> backup;
            if (auto prop = probeRebufferNetVg(net, eval, scale, candidates, options,
                                               opts.search.backup ? &backup : nullptr)) {
              ++vg_proposals;
              b_proposals.push_back(std::move(*prop));
              if (backup) {
                ++vg_stats.backups;
                vg_backups.push_back(std::move(*backup));
              }
            }
          };
          // B0/B1: Independent overload-ordered TopoBreakthrough pass for LoadIsolation,
          // InverterPair, and Dual-Polarity VG Rebuffering (includes F_in=0 DFF drivers!).
          uint32_t iso_misses = 0, inv2_misses = 0, vg_misses = 0;
          constexpr uint32_t kMaxConsecBufferMisses = 16u;
          auto probeBufferNets = [&](bool backfill) {
            for (const auto& bi : topo_overload_list) {
              const bool iso_active = allow_iso && !iso_budget.full() && iso_misses < kMaxConsecBufferMisses;
              const bool inv2_active = allow_inv2 && !inv2_budget.full() && inv2_misses < kMaxConsecBufferMisses;
              const bool vg_active = !per_net && opts.allow_vg_rebuffer && !vg_budget.full() &&
                                     vg_misses < kMaxConsecBufferMisses;
              if (!iso_active && !inv2_active && !vg_active) {
                break;
              }
              const auto& ci = *bi.info;
              if (ci.slack_bucket > 1u) continue;
              const ieco::InstId inst = ci.inst;
              if (!design.isInstAlive(inst) || design.isInstProtected(inst) ||
                  isProtectedClockComb(design, timing, inst)) {
                continue;
              }
              if (ci.worst_out_pin == ieco::kInvalidId || !design.isPinAlive(ci.worst_out_pin)) {
                continue;
              }
              const ieco::NetId out_n = design.pinNet(ci.worst_out_pin);
              if (out_n == ieco::kInvalidId || !design.isNetAlive(out_n) ||
                  design.isClockNet(out_n) || design.isDontTouchNet(out_n) ||
                  timing.isClockNet(out_n)) {
                continue;
              }
              if (!isBufferProbeWorthy(design, timing, scale, ci.worst_out_pin, out_n)) continue;
              size_t alive_sinks = 0;
              for (ieco::PinId np : design.netPins(out_n)) {
                if (np != ci.worst_out_pin && design.isPinAlive(np)) ++alive_sinks;
              }
              if (alive_sinks == 0u || opts.zero_displacement_only) continue;

              const bool is_r2r_inst = ci.feedsReg2Reg();
              SetupOpOptions b_opts = op_opts;
              b_opts.bonn_cost_model = &b_cost_model;
              b_opts.gain_calibrator = &calibrator;
              b_opts.cone_weight = ci.weight;
              b_opts.roi_shadow_price_s = b_theta;
              b_opts.target_slack_s = opts.slack_margin_s;
              b_opts.active_orig_slack_s = ci.orig_slack_s;

              // B1a. LoadIsolation probe (non-critical branch isolation near driver, PLUS
              // FO=1 heavy-wire Launch-FF Q / logic unloading when net cap >= 3*C_buf!).
              const float out_cap_iso = timing.netTotalCap(out_n, ieco::CornerMode::kLate);
              const bool heavy_single_sink_iso =
                  (alive_sinks == 1u) && (design.isInstSequential(inst) || op_opts.allow_logic_isolation) &&
                  std::isfinite(out_cap_iso) && out_cap_iso >= 3.0f * std::max(scale.c_buf_typ, 1e-15f);
              if (iso_active && ((alive_sinks >= 2u && alive_sinks <= 128u) || heavy_single_sink_iso) &&
                  iso_budget.claim(out_n, is_r2r_inst, backfill)) {
                ++res.load_isolation_probes;
                recordProbe(StructuralProposalKind::kLoadIsolation);
                ++res.trial_probes;
                auto iso_opts = b_opts;
                // Inner candidate screening stays strictly local-projection; authoritative
                // timing sync runs once per committed batch in flushPhaseBBatch().
                iso_opts.full_incremental_buffer_trial = false;
                if (auto prop = probeLoadIsolation(out_n, eval, scale, candidates, iso_opts)) {
                  iso_misses = 0;
                  ++res.load_isolation_proposals;
                  b_proposals.push_back(std::move(*prop));
                } else if (isHeavyCriticalTail(ci)) {
                  ++iso_misses;
                }
              }

              // B1b. Tapered InverterPair probe (long/heavy-cap nets!)
              if (inv2_active && inv2_budget.claim(out_n, is_r2r_inst, backfill)) {
                ++res.inverter_pair_probes;
                recordProbe(StructuralProposalKind::kInverterPair);
                ++res.trial_probes;
                auto inv_opts = b_opts;
                inv_opts.use_centroid_inverter_pair_sites = opts.allow_inverter_pair == true;
                inv_opts.full_incremental_buffer_trial = false;
                if (auto prop = probeInverterPair(out_n, eval, scale, candidates, inv_opts)) {
                  inv2_misses = 0;
                  ++res.inverter_pair_proposals;
                  b_proposals.push_back(std::move(*prop));
                } else {
                  ++inv2_misses;
                }
              }

              // B1c. Dual-Polarity VG Rebuffer probe
              if (vg_active) {
                if (opts.vg_policy == VgProbePolicy::kPrefilter &&
                    !detail::vgLoadEligible(design, timing, out_n, ci.worst_out_pin, scale.d_fo4)) {
                  if (!backfill) ++vg_light;
                  continue;
                }
                if (vg_budget.claim(out_n, is_r2r_inst, backfill)) {
                  const size_t before_props = b_proposals.size();
                  probeVg(out_n, b_opts);
                  if (b_proposals.size() > before_props) vg_misses = 0;
                  else ++vg_misses;
                }
              }
            }
          };
          // Only VG uses the per-output queue. Isolation and inverter pairs
          // keep their original instance order, quotas and retry histories.
          auto probeVgDrivers = [&]() {
            const auto queue = buildVgDriverQueue(design, timing, scale, cone, vg_light);
            auto visit = [&](bool backfill) {
              for (const auto& driver : queue) {
                if (vg_budget.full()) break;
                const auto& nd = cone.nodes()[driver.node];
                const bool r2r = (nd.ep_group_mask & analysis::kEpGroupMaskReg2Reg) != 0;
                if (!vg_budget.claim(driver.net, r2r, backfill)) continue;
                const auto& ci = *cone.instInfo(nd.inst);
                vg_secondary += nd.pin != ci.worst_out_pin;
                vg_internal += driver.internal_arc;
                auto b_opts = op_opts;
                b_opts.bonn_cost_model = &b_cost_model;
                b_opts.gain_calibrator = &calibrator;
                b_opts.cone_weight = ci.weight;
                b_opts.roi_shadow_price_s = b_theta;
                b_opts.target_slack_s = opts.slack_margin_s;
                b_opts.active_orig_slack_s = driver.slack_s;
                probeVg(driver.net, b_opts);
              }
            };
            visit(false);
            if (vg_budget.needsBackfill()) visit(true);
          };
          const bool allow_pos_push_struct =
              !positive_push ||
              (cone.activeWns() < 80e-12f && cur_setup_util < 0.85 && cur_setup_ovf < 50.0);
          if (probe_buffers && allow_pos_push_struct && !areaExhausted(total_area_cap_um2)) {
            analysis::LocalConeEvaluator::ScopedForbidExplicitFullTrials forbid_pb_buf_full(eval);
            ++buffer_waves;
            iso_budget.beginWave(b_protect_r2r);
            inv2_budget.beginWave(b_protect_r2r);
            vg_budget.beginWave(b_protect_r2r);
            probeBufferNets(false);
            if (iso_budget.needsBackfill() || inv2_budget.needsBackfill() ||
                vg_budget.needsBackfill()) {
              probeBufferNets(true);
            }
            if (per_net && opts.allow_vg_rebuffer && !vg_budget.full()) probeVgDrivers();
          }

          auto findCritPredInst = [&](ieco::InstId target) -> ieco::InstId {
            ieco::InstId best_pred = ieco::kInvalidId;
            float best_s = std::numeric_limits<float>::infinity();
            for (ieco::PinId p : design.instPins(target)) {
              if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput ||
                  timing.isClockPin(p)) {
                continue;
              }
              const ieco::NetId n = design.pinNet(p);
              if (n == ieco::kInvalidId || !design.isNetAlive(n) || design.isClockNet(n)) continue;
              const ieco::PinId dp = design.netDriverPin(n);
              if (dp == ieco::kInvalidId || design.pinIsIoPort(dp)) continue;
              const ieco::InstId di = design.pinInst(dp);
              if (di == ieco::kInvalidId || di == target || !design.isInstAlive(di) ||
                  design.isInstProtected(di) || design.isInstSequential(di)) {
                continue;
              }
              const float sl = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
              if (std::isfinite(sl) && sl < best_s) {
                best_s = sl;
                best_pred = di;
              }
            }
            return best_pred;
          };

          // Pre-check CloneGate structural eligibility BEFORE burning clone_p / trial_probes
          // budget (previously 16 FO=1..3 nets exhausted clone_p with 0 real clone trials!).
          auto isClonePreEligible = [&](ieco::InstId target) -> bool {
            if (opts.zero_displacement_only) return false;
            ieco::PinId out_p = ieco::kInvalidId;
            ieco::NetId out_n = ieco::kInvalidId;
            uint32_t out_cnt = 0;
            for (ieco::PinId p : design.instPins(target)) {
              if (!design.isPinAlive(p)) continue;
              if (design.pinDir(p) == ieco::PinDir::kOutput) {
                ++out_cnt;
                if (out_p == ieco::kInvalidId) {
                  out_p = p;
                  out_n = design.pinNet(p);
                }
              } else {
                const ieco::NetId in_n = design.pinNet(p);
                if (in_n != ieco::kInvalidId &&
                    (!design.isNetAlive(in_n) || design.isClockNet(in_n) ||
                     design.isDontTouchNet(in_n) || timing.isClockNet(in_n))) {
                  return false;
                }
              }
            }
            if (out_cnt != 1u || out_n == ieco::kInvalidId || !design.isNetAlive(out_n) ||
                design.isClockNet(out_n) || design.isDontTouchNet(out_n) ||
                timing.isClockNet(out_n)) {
              return false;
            }
            size_t sinks = 0;
            for (ieco::PinId np : design.netPins(out_n)) {
              if (np != out_p && design.isPinAlive(np)) ++sinks;
            }
            const size_t min_clone_sinks =
                opts.dense_clone_bottlenecks_only ? 3u : (agg_ops ? 2u : 4u);
            return sinks >= min_clone_sinks;
          };

          {
            analysis::LocalConeEvaluator::ScopedForbidExplicitFullTrials forbid_pb_other_full(eval);
            for (const auto& bi : bot_list) {
            const auto& ci = *bi.info;
            const ieco::InstId inst = ci.inst;
            if (!design.isInstAlive(inst) || design.isInstProtected(inst) ||
                isProtectedClockComb(design, timing, inst)) {
              continue;
            }
            if (design.isInstSequential(inst)) continue;

            const bool in_b0 = (ci.slack_bucket == 0u);
            const bool in_b1 = (ci.slack_bucket <= 1u);

            SetupOpOptions b_opts = op_opts;
            b_opts.bonn_cost_model = &b_cost_model;
            b_opts.gain_calibrator = &calibrator;
            b_opts.cone_weight = ci.weight;
            b_opts.roi_shadow_price_s = b_theta;
            b_opts.target_slack_s = opts.slack_margin_s;
            b_opts.active_orig_slack_s = ci.orig_slack_s;

            const bool is_r2r_inst = ci.feedsReg2Reg();
            const bool skip_if_phase_a = !agg_ops;

            // B2. CloneGate probe (on dense dies, restrict strictly to Bucket-0 WNS bottlenecks)
            const bool clone_bucket_ok = opts.dense_clone_bottlenecks_only ? in_b0 : in_b1;
            if (allow_pos_push_struct && opts.allow_clone && !areaExhausted(total_area_cap_um2) &&
                clone_bucket_ok && clone_p < eff_clone_cap &&
                (!b_protect_r2r || is_r2r_inst ||
                 clone_non_r2r < nonR2rCap(eff_clone_cap)) &&
                (!skip_if_phase_a || phase_a_committed.count(inst) == 0) &&
                isClonePreEligible(inst)) {
              ++clone_p;
              recordProbe(StructuralProposalKind::kCloneGate);
              if (!is_r2r_inst) ++clone_non_r2r;
              ++res.trial_probes;
              if (auto prop = probeCloneInst(inst, eval, b_opts, &candidates)) {
                b_proposals.push_back(std::move(*prop));
              }
            }

            // B3. Compound 2-gate PairResize probe (Bucket 0, or Bucket 0/1 under agg_ops)
            const ieco::InstId prev_i =
                (!areaExhausted(total_area_cap_um2) && (in_b0 || (agg_ops && in_b1)))
                    ? findCritPredInst(inst)
                    : ieco::kInvalidId;
            if (prev_i != ieco::kInvalidId && pair_budget.available(is_r2r_inst) &&
                (!skip_if_phase_a ||
                 (phase_a_committed.count(inst) == 0 && phase_a_committed.count(prev_i) == 0)) &&
                pair_budget.claim(is_r2r_inst, {design.instMaster(prev_i), design.instMaster(inst)})) {
              ++res.trial_probes;
              recordProbe(StructuralProposalKind::kPairResize);
              if (auto prop = probeUpsizePair(prev_i, inst, eval, candidates, dap_table, b_opts)) {
                b_proposals.push_back(std::move(*prop));
              }
            }

            // B4. Independent Compound 3..6-gate ChainResize DP probe (decoupled from PairResize
            //     budget/eligibility so saturated pair slots never starve multi-stage chain DP!).
            if (allow_pos_push_struct && opts.allow_chain_resize && prev_i != ieco::kInvalidId &&
                chain_budget.available(is_r2r_inst) &&
                (!skip_if_phase_a ||
                 (phase_a_committed.count(inst) == 0 && phase_a_committed.count(prev_i) == 0))) {
              const ieco::InstId pp_i = findCritPredInst(prev_i);
              if (pp_i != ieco::kInvalidId && pp_i != inst && pp_i != prev_i &&
                  (!skip_if_phase_a || phase_a_committed.count(pp_i) == 0)) {
                const bool chain_claimed =
                    agg_ops
                        ? chain_budget.claim(is_r2r_inst, {design.instMaster(inst)})
                        : chain_budget.claim(is_r2r_inst, {design.instMaster(pp_i),
                                                           design.instMaster(prev_i),
                                                           design.instMaster(inst)});
                if (chain_claimed) {
                  ++res.trial_probes;
                  std::vector<ieco::InstId> chain{pp_i, prev_i, inst};
                  if (agg_ops) {
                    // Walk up to 6 critical combinational stages for forward-slew DP!
                    ieco::InstId cur_head = pp_i;
                    while (chain.size() < 6u) {
                      const ieco::InstId anc = findCritPredInst(cur_head);
                      if (anc == ieco::kInvalidId ||
                          std::find(chain.begin(), chain.end(), anc) != chain.end()) {
                        break;
                      }
                      chain.insert(chain.begin(), anc);
                      cur_head = anc;
                    }
                  }
                  recordProbe(StructuralProposalKind::kChainResize);
                  if (auto prop = probeChainResize(chain, eval, candidates, dap_table, b_opts)) {
                    b_proposals.push_back(std::move(*prop));
                  }
                }
              }
            }

            // B5. GateMove probe (zero area growth!)
            const uint32_t max_mv_p =
                post_gr_move ? std::min(opts.max_phase_b_move_probes, 24u)
                             : std::max(opts.max_phase_b_move_probes, 32u);
            if (allow_pos_push_struct && opts.allow_gate_move && in_b1 && move_p < max_mv_p &&
                (!b_protect_r2r || is_r2r_inst || move_non_r2r < nonR2rCap(max_mv_p))) {
              ++move_p;
              recordProbe(StructuralProposalKind::kGateMove);
              if (!is_r2r_inst) ++move_non_r2r;
              ++res.trial_probes;
              if (auto prop = probeMoveInstTowardCriticalCenter(inst, eval, b_opts)) {
                b_proposals.push_back(std::move(*prop));
              }
            }
            }
          }

          if (resize_lib && probe_others) {
            std::clog << "[SETUP-RESIZE] pass=" << pass
                      << " pair_probes=" << pair_budget.used() << " pair_empty=" << pair_budget.skipped()
                      << " chain_probes=" << chain_budget.used() << " chain_empty=" << chain_budget.skipped()
                      << '\n';
          }
          const auto rankedRoi = [&](const StructuralProposal& p) {
            if (opts.search.pin_flow && p.vg_driver_pin != ieco::kInvalidId) {
              const auto idx = cone.pinIndex(p.vg_driver_pin);
              if (idx < cone.nodes().size()) {
                const auto& pin = cone.nodes()[idx];
                return p.roi * std::sqrt(std::max(1.0, 1.0 + pin.fanin_flow + pin.fanout_flow));
              }
            }
            return cone.flowRank(p.primary_inst, p.roi);
          };
          const auto rank = [&](const StructuralProposal& a, const StructuralProposal& b) {
            if (a.drv_win != b.drv_win) return a.drv_win > b.drv_win;
            if (opts.flow_ranking) {
              const double ra = rankedRoi(a), rb = rankedRoi(b);
              if (ra != rb) return ra > rb;
            } else if (a.roi != b.roi) {
              return a.roi > b.roi;
            }
            if (a.out_gain_s != b.out_gain_s) return a.out_gain_s > b.out_gain_s;
            if (a.primary_inst != b.primary_inst) return a.primary_inst < b.primary_inst;
            return static_cast<uint8_t>(a.kind) < static_cast<uint8_t>(b.kind);
          };
          std::sort(b_proposals.begin(), b_proposals.end(), rank);
          // Preserve the primary queue. A backup can only use unclaimed
          // resources after all primary proposals have had a chance.
          std::sort(vg_backups.begin(), vg_backups.end(), rank);
          for (auto& b : vg_backups) b_proposals.push_back(std::move(b));
          res.phase_b_proposals += static_cast<uint32_t>(b_proposals.size());
          for (const auto& p : b_proposals) ++counts[static_cast<size_t>(p.kind)].offered;

          std::unordered_set<ieco::InstId> b_locked_insts;
          std::unordered_set<ieco::NetId> b_locked_nets;
          uint32_t move_commits_pass = 0;
          const uint32_t max_mv_com = post_gr_move ? 24u : 48u;

          // Batched non-overlapping Phase B commit: packs up to 32 hazard-free ROI-ordered
          // structural proposals into a single EcoTransaction + single timing.updateIncremental().
          // Separates write nets (mutated topology/output nets) from read-only input nets +
          // WaveCapLedger so parallel slices sharing common inputs AND pure bufferings on
          // non-repeater cones pack into the same wave instead of fragmenting into size-1 waves.
          constexpr size_t kPhaseBBatchMax = 32u;
          constexpr uint32_t kMaxPhaseBWaves = 3u;
          std::vector<BatchedProposalItem> b_batch_items;
          std::vector<ieco::InstId> b_batch_area_insts;
          std::unordered_set<ieco::InstId> b_batch_insts;
          std::unordered_set<ieco::NetId> b_batch_write_nets;
          std::unordered_set<ieco::NetId> b_batch_read_nets;
          WaveLockState b_batch_cap_wave;
          double b_batch_area_um2 = 0.0;
          uint32_t b_batch_moves = 0u;
          b_batch_items.reserve(kPhaseBBatchMax);

          struct ProposalFootprint {
            std::vector<ieco::InstId> write_insts;
            std::vector<ieco::NetId> write_nets;
            std::vector<ieco::NetId> read_nets;
            std::vector<std::pair<ieco::NetId, float>> cap_deltas;
          };

          auto collectProposalFootprint = [&](const StructuralProposal& p,
                                              ProposalFootprint& fp) {
            fp.write_insts.clear();
            fp.write_nets.clear();
            fp.read_nets.clear();
            fp.cap_deltas.clear();
            std::unordered_set<ieco::InstId> seen_i;
            std::unordered_set<ieco::NetId> seen_w;
            std::unordered_set<ieco::NetId> seen_r;
            auto pushI = [&](ieco::InstId iid) {
              if (iid != ieco::kInvalidId && design.isInstAlive(iid) && seen_i.insert(iid).second) {
                fp.write_insts.push_back(iid);
              }
            };
            auto pushW = [&](ieco::NetId nid) {
              if (nid != ieco::kInvalidId && design.isNetAlive(nid) && !design.isClockNet(nid) &&
                  !timing.isClockNet(nid) && seen_w.insert(nid).second) {
                fp.write_nets.push_back(nid);
              }
            };
            auto pushR = [&](ieco::NetId nid) {
              if (nid != ieco::kInvalidId && design.isNetAlive(nid) && !design.isClockNet(nid) &&
                  !timing.isClockNet(nid) && seen_w.count(nid) == 0 &&
                  design.netPins(nid).size() <= 64u && seen_r.insert(nid).second) {
                fp.read_nets.push_back(nid);
              }
            };

            pushI(p.primary_inst);
            for (ieco::InstId ti : p.touched_insts) pushI(ti);

            const bool is_buf_op = (p.kind == StructuralProposalKind::kVgRebuffer ||
                                    p.kind == StructuralProposalKind::kLoadIsolation ||
                                    p.kind == StructuralProposalKind::kInverterPair);
            if (is_buf_op) {
              pushW(p.primary_net);
              const bool drv_resized = (p.vg_driver_master != ieco::kInvalidId);
              if (drv_resized && p.primary_inst != ieco::kInvalidId &&
                  design.isInstAlive(p.primary_inst)) {
                for (ieco::PinId pin : design.instPins(p.primary_inst)) {
                  if (!design.isPinAlive(pin)) continue;
                  const ieco::NetId nid = design.pinNet(pin);
                  if (design.pinDir(pin) == ieco::PinDir::kOutput) pushW(nid);
                  else pushR(nid);
                }
                fp.cap_deltas = p.upstream_cap_deltas;
              } else if (p.primary_inst != ieco::kInvalidId && design.isInstAlive(p.primary_inst)) {
                // Pure net buffering does not resize/move the driver; only guard the input net
                // if the driver is itself a buffer/inverter so two consecutive waves don't stack
                // repeaters across it simultaneously.
                const ieco::MasterId dmid = design.instMaster(p.primary_inst);
                if (timing.isMasterBuffer(dmid) || timing.isMasterInverter(dmid)) {
                  for (ieco::PinId pin : design.instPins(p.primary_inst)) {
                    if (design.isPinAlive(pin) && design.pinDir(pin) == ieco::PinDir::kInput) {
                      pushR(design.pinNet(pin));
                    }
                  }
                }
              }
            } else if (p.kind == StructuralProposalKind::kGateMove) {
              pushW(p.primary_net);
              for (ieco::InstId iid : fp.write_insts) {
                for (ieco::PinId pin : design.instPins(iid)) {
                  if (!design.isPinAlive(pin)) continue;
                  const ieco::NetId nid = design.pinNet(pin);
                  if (design.pinDir(pin) == ieco::PinDir::kOutput ||
                      (nid != ieco::kInvalidId && design.isNetAlive(nid) &&
                       design.netPins(nid).size() <= 64u)) {
                    pushW(nid);
                  }
                }
              }
            } else if (p.kind == StructuralProposalKind::kCloneGate) {
              pushW(p.primary_net);
              for (ieco::InstId iid : fp.write_insts) {
                for (ieco::PinId pin : design.instPins(iid)) {
                  if (!design.isPinAlive(pin)) continue;
                  const ieco::NetId nid = design.pinNet(pin);
                  if (design.pinDir(pin) == ieco::PinDir::kOutput) {
                    pushW(nid);
                  } else {
                    pushR(nid);
                    if (nid != ieco::kInvalidId && design.isNetAlive(nid) &&
                        !design.isClockNet(nid) && !timing.isClockNet(nid) &&
                        !timing.isClockPin(pin)) {
                      const float cin = std::max(
                          timing.pinInputCap(pin, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                          timing.pinInputCap(pin, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
                      if (std::isfinite(cin) && cin > 0.0f) fp.cap_deltas.emplace_back(nid, cin);
                    }
                  }
                }
              }
            } else {
              // PairResize / ChainResize: outputs (+ pin-swap nets) are write nets; inputs are
              // read nets checked against the wave cap ledger so parallel bit-slices pack cleanly.
              pushW(p.primary_net);
              if (p.pair_pin_swap_a != ieco::kInvalidId && design.isPinAlive(p.pair_pin_swap_a)) {
                pushW(design.pinNet(p.pair_pin_swap_a));
              }
              if (p.pair_pin_swap_b != ieco::kInvalidId && design.isPinAlive(p.pair_pin_swap_b)) {
                pushW(design.pinNet(p.pair_pin_swap_b));
              }
              for (ieco::InstId iid : fp.write_insts) {
                for (ieco::PinId pin : design.instPins(iid)) {
                  if (!design.isPinAlive(pin)) continue;
                  if (design.pinDir(pin) == ieco::PinDir::kOutput) {
                    pushW(design.pinNet(pin));
                  }
                }
              }
              for (ieco::InstId iid : fp.write_insts) {
                for (ieco::PinId pin : design.instPins(iid)) {
                  if (!design.isPinAlive(pin)) continue;
                  if (design.pinDir(pin) == ieco::PinDir::kInput) {
                    pushR(design.pinNet(pin));
                  }
                }
              }
              fp.cap_deltas = p.upstream_cap_deltas;
            }
          };

          auto flushPhaseBBatch = [&]() {
            if (b_batch_items.empty()) return;
            const uint64_t s0 = syncCountNow();
            const auto b_ag = area_tracker.beginEdit(design, b_batch_area_insts);
            const auto bres = applyStructuralProposalsBatched(
                b_batch_items, eval, scale, opts.check_hold, opts.hold_margin_s,
                op_opts.wns_tolerance_s, opts.max_utilization);
            area_tracker.commitEdit(design, b_ag);
            const uint64_t ds = syncCountNow() - s0;
            if (probe_buffers && !probe_others) sync_pb_buf_pass += ds;
            else sync_pb_oth_pass += ds;
            res.wave_rollbacks += bres.batch_rollbacks;
            res.wave_bisections += bres.batch_splits;
            for (size_t bi = 0; bi < b_batch_items.size(); ++bi) {
              const auto& prop = *b_batch_items[bi].prop;
              const auto& out = bres.outcomes[bi];
              if (!out.committed) continue;
              auto& count = counts[static_cast<size_t>(prop.kind)];
              ++count.kept;

              if (prop.out_gain_s > 1e-13f && out.cone_slack_gain_s > 1e-13f) {
                calibrator.observe(prop.op_class, static_cast<double>(prop.out_gain_s),
                                   static_cast<double>(out.cone_slack_gain_s));
              }
              for (ieco::InstId ti : prop.touched_insts) b_locked_insts.insert(ti);
              for (ieco::NetId tn : prop.touched_nets) b_locked_nets.insert(tn);
              if (prop.primary_inst != ieco::kInvalidId && out.cone_slack_gain_s > 0.0f) {
                const auto pin = cone.pinIndex(prop.vg_driver_pin);
                if (opts.search.pin_flow && pin < cone.nodes().size() &&
                    prop.vg_driver_master == ieco::kInvalidId) {
                  b_vgraph.applyPinDelayDelta(pin, -out.cone_slack_gain_s);
                } else {
                  b_vgraph.applyInstDelayDelta(prop.primary_inst, -out.cone_slack_gain_s);
                }
              }
              switch (prop.kind) {
                case StructuralProposalKind::kPairResize:
                  res.upsized_cells += 2;
                  break;
                case StructuralProposalKind::kChainResize:
                  ++res.chain_resizes;
                  res.upsized_cells += 3;
                  break;
                case StructuralProposalKind::kCloneGate:
                  ++res.cloned_cells;
                  break;
                case StructuralProposalKind::kGateMove:
                  ++res.moved_cells;
                  ++move_commits_pass;
                  break;
                case StructuralProposalKind::kLoadIsolation:
                  if (prop.logic_isolation) ++res.logic_isolations;
                  ++res.load_isolation_commits;
                  ++res.rebuffered_nets;
                  res.inserted_buffers += out.inserted_buffers;
                  break;
                case StructuralProposalKind::kInverterPair:
                  ++res.inverter_pair_commits;
                  ++res.rebuffered_nets;
                  res.inserted_buffers += out.inserted_buffers;
                  break;
                case StructuralProposalKind::kVgRebuffer:
                  ++vg_commits;
                  vg_stats.parallel_commits += prop.branch_split && prop.vg_plan.nodes.size() == 2;
                  vg_stats.driver_commits += prop.vg_driver_alternative;
                  vg_stats.branch_resize_commits += prop.branch_split && prop.vg_driver_alternative;
                  vg_stats.backup_commits += prop.vg_backup;
                  vg_unload_commits += prop.vg_unload_output;
                  vg_stats.single_commits += prop.vg_single_alternative;
                  vg_stats.steiner_commits += prop.vg_steiner_alternative;
                  if (prop.vg_driver_master != ieco::kInvalidId) {
                    ++vg_stats.resize_commits;
                    if (prop.vg_driver_alternative &&
                        design.masterSize(prop.vg_driver_master).w <
                            design.masterSize(prop.vg_original_master).w)
                      ++res.load_downsizes;
                    else
                      ++res.upsized_cells;
                  }
                  if (per_net) {
                    const auto* ci = cone.instInfo(prop.primary_inst);
                    if (ci && design.netDriverPin(prop.primary_net) != ci->worst_out_pin)
                      ++vg_secondary_commits;
                  }
                  if (prop.branch_split) ++res.branch_splits;
                  ++res.rebuffered_nets;
                  res.inserted_buffers += out.inserted_buffers;
                  break;
              }
              ++pass_commits;
              ++total_commits;
            }
            b_batch_items.clear();
            b_batch_area_insts.clear();
            b_batch_insts.clear();
            b_batch_write_nets.clear();
            b_batch_read_nets.clear();
            b_batch_cap_wave.clear();
            b_batch_area_um2 = 0.0;
            b_batch_moves = 0u;
          };

          // Defer-on-clash wave packing: scan ROI-ordered proposals, packing up to
          // kPhaseBBatchMax hazard-free proposals per wave while deferring clashing proposals
          // across at most kMaxPhaseBWaves waves per pass.
          ProposalFootprint fp;
          std::vector<size_t> remaining;
          remaining.reserve(b_proposals.size());
          for (size_t pi = 0; pi < b_proposals.size(); ++pi) remaining.push_back(pi);
          std::vector<size_t> next_remaining;
          next_remaining.reserve(b_proposals.size());

          for (uint32_t b_wave = 0;
               b_wave < kMaxPhaseBWaves && !remaining.empty() && total_commits < opts.max_commits;
               ++b_wave) {
            next_remaining.clear();
            for (size_t ri = 0; ri < remaining.size(); ++ri) {
              if (total_commits + static_cast<uint32_t>(b_batch_items.size()) >= opts.max_commits ||
                  b_batch_items.size() >= kPhaseBBatchMax) {
                next_remaining.insert(next_remaining.end(),
                                      remaining.begin() + static_cast<ptrdiff_t>(ri),
                                      remaining.end());
                break;
              }
              const size_t pi = remaining[ri];
              const auto& prop = b_proposals[pi];
              auto& count = counts[static_cast<size_t>(prop.kind)];
              if (prop.kind == StructuralProposalKind::kGateMove &&
                  move_commits_pass + b_batch_moves >= max_mv_com) {
                ++count.budget;
                continue;
              }
              if (use_area_budget && prop.area_delta_um2 > 1e-9 &&
                  areaGrowthUm2() + b_batch_area_um2 + prop.area_delta_um2 > total_area_cap_um2) {
                ++count.budget;
                continue;
              }
              // Protect the whole placeable area even when a local insertion still fits (O(1) cached).
              const bool independently_enabled =
                  (prop.kind == StructuralProposalKind::kLoadIsolation && opts.allow_load_isolation == true) ||
                  (prop.kind == StructuralProposalKind::kInverterPair && opts.allow_inverter_pair == true);
              (void)independently_enabled;
              if (prop.area_delta_um2 > 0.0 &&
                  area_tracker.area_um2 + b_batch_area_um2 + prop.area_delta_um2 > max_movable_area_um2) {
                ++count.budget;
                continue;
              }
              const double live_theta = currentShadowPrice(b_batch_area_um2, total_area_cap_um2);
              if (!prop.is_tier0 && !prop.drv_win && prop.roi < live_theta) {
                ++count.price;
                continue;
              }

              // VirtualSlackGraph check against earlier Phase B commits in the same pass.
              if (!prop.drv_win && prop.primary_inst != ieco::kInvalidId) {
                const auto* ci = cone.instInfo(prop.primary_inst);
                const float orig_s = ci ? ci->orig_slack_s : cone.activeWns();
                const float estimated = opts.search.pin_flow && prop.vg_driver_pin != ieco::kInvalidId
                    ? b_vgraph.pinEstimatedSlack(prop.vg_driver_pin, orig_s)
                    : b_vgraph.instEstimatedSlack(prop.primary_inst, orig_s);
                if (estimated >= opts.slack_margin_s - op_opts.min_gain_s) {
                  ++count.slack;
                  continue;
                }
              }

              // Conflict check against already-committed Phase B edits in this pass.
              bool conflict = false;
              for (ieco::InstId ti : prop.touched_insts) {
                if (b_locked_insts.count(ti) > 0) {
                  conflict = true;
                  break;
                }
              }
              if (!conflict) {
                for (ieco::NetId tn : prop.touched_nets) {
                  if (b_locked_nets.count(tn) > 0) {
                    conflict = true;
                    break;
                  }
                }
              }
              if (conflict) {
                ++count.blocked;
                continue;
              }

              // Check read/write electrical hazard disjointness & cap ledger against current batch.
              collectProposalFootprint(prop, fp);
              bool batch_clash = false;
              for (ieco::InstId fi : fp.write_insts) {
                if (b_batch_insts.count(fi) > 0) {
                  batch_clash = true;
                  break;
                }
              }
              if (!batch_clash) {
                for (ieco::NetId wn : fp.write_nets) {
                  if (b_batch_write_nets.count(wn) > 0 || b_batch_read_nets.count(wn) > 0) {
                    batch_clash = true;
                    break;
                  }
                }
              }
              if (!batch_clash) {
                for (ieco::NetId rn : fp.read_nets) {
                  if (b_batch_write_nets.count(rn) > 0) {
                    batch_clash = true;
                    break;
                  }
                }
              }
              if (!batch_clash && !fp.cap_deltas.empty() &&
                  !passesWaveCapLedger(design, timing, fp.cap_deltas, b_batch_cap_wave)) {
                batch_clash = true;
              }
              if (batch_clash) {
                next_remaining.push_back(pi);
                continue;
              }

              ++count.tried;
              auto apply_opts = op_opts;
              apply_opts.full_incremental_buffer_trial = false;
              b_batch_items.push_back({&prop, apply_opts});
              for (ieco::InstId fi : fp.write_insts) {
                b_batch_insts.insert(fi);
                b_batch_area_insts.push_back(fi);
              }
              for (ieco::NetId wn : fp.write_nets) b_batch_write_nets.insert(wn);
              for (ieco::NetId rn : fp.read_nets) b_batch_read_nets.insert(rn);
              if (!fp.cap_deltas.empty()) recordWaveCapLedger(fp.cap_deltas, b_batch_cap_wave);
              if (prop.area_delta_um2 > 0.0) b_batch_area_um2 += prop.area_delta_um2;
              if (prop.kind == StructuralProposalKind::kGateMove) ++b_batch_moves;
            }
            if (b_batch_items.empty()) break;
            if (b_wave >= 2u && b_batch_items.size() < 2u) {
              // Avoid spending a full STA sync on a single stale 3rd-wave deferred proposal;
              // the next pass will re-probe on fresh timing.
              for (const auto& it : b_batch_items) {
                if (it.prop) --counts[static_cast<size_t>(it.prop->kind)].tried;
              }
              b_batch_items.clear();
              break;
            }
            flushPhaseBBatch();
            remaining.swap(next_remaining);
          }
          if (!b_locked_insts.empty()) invalidateFailedAroundInsts(b_locked_insts);
        }
      };
      bool run_phase_b = need_phase_b;
      if (run_phase_b && opts.max_wall_s > 0.0) {
        const double elapsed_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - search_start).count();
        if (elapsed_s >= opts.max_wall_s) {
          run_phase_b = false;
        }
      }
      if (run_phase_b) {
        const bool need_pb_rebuild = !phase_a_committed.empty();
        if (independent_buffers) {
          const uint32_t before_buffer = total_commits;
          runStructuralWave(true, false, need_pb_rebuild);
          const bool changed = total_commits != before_buffer;
          if (changed) {
            const uint64_t s_c = syncCountNow();
            timing.updateIncremental();
            sync_cone_pass += syncCountNow() - s_c;
            ++buffer_rebuilds;
          }
          runStructuralWave(false, true, changed);
        } else {
          runStructuralWave(true, true, need_pb_rebuild);
        }
      }

      {
        const uint64_t s_c = syncCountNow();
        timing.updateIncremental();
        sync_cone_pass += syncCountNow() - s_c;
      }
      res.sync_p0a += sync_p0a_pass;
      res.sync_p0b_ld += sync_p0b_ld_pass;
      res.sync_p0b_lr += sync_p0b_lr_pass;
      res.sync_pa += sync_pa_pass;
      res.sync_pb_buf += sync_pb_buf_pass;
      res.sync_pb_oth += sync_pb_oth_pass;
      res.sync_cone += sync_cone_pass;
      const auto pass_after = timing.globalMetrics();

      // Adaptive batch width when rollback rate exceeds 50%.
      if (pass_waves > 0 && pass_rollbacks * 2 > pass_waves && adaptive_wave_batch > 8) {
        adaptive_wave_batch = std::max<size_t>(8u, adaptive_wave_batch / 2u);
      }

      // Realized TNS-progress ROI annealing (ecc-sizer-refactor + Bonn hybrid).
      const double tns_denom =
          std::max(std::abs(static_cast<double>(pass_before.setup_tns)),
                   std::max(static_cast<double>(scale.d_fo4), 10e-12));
      const double rho_tns =
          static_cast<double>(pass_after.setup_tns - pass_before.setup_tns) / tns_denom;
      ++progress.passes;
      progress.commits = total_commits;
      if (opts.search.adaptive)
        progress.observe(rho_tns, vg_probes - previous_probes, vg_commits - previous_vg_commits);
      if (opts.search.enabled()) {
        const auto ts_end = eval.trialStats();
        const auto bs_end = timing.trialEvalStats();
        std::clog << "[SETUP-PASS] pass=" << progress.passes << " commits=" << pass_commits
                  << " sta_trials=" << (ts_end.total_trials - trial_stats_start.total_trials)
                  << " local=" << (ts_end.local_trials - trial_stats_start.local_trials)
                  << " full=" << (ts_end.explicit_full_trials - trial_stats_start.explicit_full_trials)
                  << " fb_full=" << (ts_end.fallback_full_trials - trial_stats_start.fallback_full_trials)
                  << " blk_full=" << (ts_end.blocked_explicit_full_trials - trial_stats_start.blocked_explicit_full_trials)
                  << " syncs=" << (bs_end.full_sync_updates - backend_stats_start.full_sync_updates)
                  << " sync_ph(0a/ld/lr/A/Bb/Bo/c)=" << sync_p0a_pass << "/" << sync_p0b_ld_pass
                  << "/" << sync_p0b_lr_pass << "/" << sync_pa_pass << "/" << sync_pb_buf_pass
                  << "/" << sync_pb_oth_pass << "/" << sync_cone_pass
                  << " scope_syncs=" << (bs_end.begin_scope_syncs - backend_stats_start.begin_scope_syncs)
                  << " drv_rb=" << (bs_end.drv_full_rebuilds - backend_stats_start.drv_full_rebuilds)
                  << " dcalc_lv=" << (bs_end.dcalc_level_resizes - backend_stats_start.dcalc_level_resizes);
        if (ts_end.fallback_full_trials > trial_stats_start.fallback_full_trials) {
          std::clog << " fb_why(base=" << (bs_end.fb_baseline - backend_stats_start.fb_baseline)
                    << ",clk=" << (bs_end.fb_clock - backend_stats_start.fb_clock)
                    << ",chk=" << (bs_end.fb_check_edge - backend_stats_start.fb_check_edge)
                    << ",seq=" << (bs_end.fb_seq_macro - backend_stats_start.fb_seq_macro)
                    << ",cyc=" << (bs_end.fb_cycle_exc - backend_stats_start.fb_cycle_exc)
                    << ",bias=" << (bs_end.fb_bias - backend_stats_start.fb_bias)
                    << ",exit=" << (bs_end.fb_new_exit - backend_stats_start.fb_new_exit)
                    << ",shold=" << (bs_end.fb_seq_hold - backend_stats_start.fb_seq_hold) << ")";
        }
        std::clog << " vg_limit=" << limit << " vg_probes=" << vg_probes - previous_probes
                  << " vg_commits=" << vg_commits - previous_vg_commits
                  << " setup_tns_ps=" << pass_after.setup_tns * 1e12
                  << " setup_wns_ps=" << pass_after.setup_wns * 1e12
                  << " hold_tns_ps=" << pass_after.hold_tns * 1e12
                  << " hold_wns_ps=" << pass_after.hold_wns * 1e12
                  << " elapsed_ms=" << std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - search_start).count()
                  << " plateau=" << progress.plateau << '\n';
        if (opts.search.profile) {
          constexpr const char* names[] = {"pair", "chain", "clone", "move", "vg", "iso", "inv2"};
          for (size_t op = 0; op < counts.size(); ++op) {
            const auto& n = counts[op];
            std::clog << "[SETUP-OP] pass=" << progress.passes << " op=" << names[op]
                      << " proposals=" << n.offered << " conflicts=" << n.blocked
                      << " replays=" << n.tried << " commits=" << n.kept
                      << " probes=" << n.probes << " price=" << n.price << " slack=" << n.slack
                      << " capacity=" << n.budget << " unvisited="
                      << n.offered - n.blocked - n.tried - n.price - n.slack - n.budget << '\n';
          }
        }
      }
      if (progress.plateau || areaExhausted(total_area_cap_um2)) break;
      // Stop immediately once setup is cleanly closed if no positive over-target was requested.
      if (opts.slack_margin_s <= 0.0f && pass_after.setup_wns >= 0.0f &&
          pass_after.setup_tns >= 0.0f) {
        break;
      }
      // For positive-slack over-target calls (`wns == 0 && tns == 0`), track actual worst-path
      // slack improvement instead of `rho_tns` (which is identically 0!) so closed designs
      // never spin 6 passes burning 300s of runtime and swelling congestion!
      if (pass_before.setup_wns >= 0.0f && pass_after.setup_wns >= 0.0f) {
        float pass_after_raw_wns = pass_after.setup_wns;
        const auto we1 = timing.findPathEnds(ieco::CornerMode::kLate, 1);
        if (!we1.empty() && std::isfinite(we1.front().slack_s)) {
          pass_after_raw_wns = we1.front().slack_s;
        }
        if (pass_commits == 0 || pass_after_raw_wns >= opts.slack_margin_s ||
            (pass_after_raw_wns - pass_before_raw_wns) < std::max(scale.noiseFloor(), 1e-12f)) {
          break;
        }
      }
      // Monotonic best-so-far diminishing-return convergence check (prevents oscillating passes
      // like -94.6ns -> -106.9ns -> -93.0ns from resetting the plateau counter indefinitely!).
      const float pass_wns_gain = pass_after.setup_wns - pass_before.setup_wns;
      const float eff_fo4_pass = std::max(scale.d_fo4, 20e-12f);
      const float qor_eps = std::max({scale.noiseFloor(), 0.05f * eff_fo4_pass, 0.5e-12f});
      const double best_tns_denom =
          std::max(std::abs(static_cast<double>(best_pass_tns)),
                   static_cast<double>(eff_fo4_pass));
      const double best_rho_tns =
          static_cast<double>(pass_after.setup_tns - best_pass_tns) / best_tns_denom;
      const float best_wns_gain = pass_after.setup_wns - best_pass_wns;
      const auto pass_ts_end = eval.trialStats();
      const uint64_t pass_fb_full =
          pass_ts_end.fallback_full_trials - trial_stats_start.fallback_full_trials;
      const uint64_t pass_total_trials =
          pass_ts_end.total_trials - trial_stats_start.total_trials;
      if (detail::shouldStopOnFallbackFullExplosion(
              pass_fb_full, pass_total_trials, best_wns_gain, best_rho_tns, eff_fo4_pass)) {
        std::clog << "[SETUP-PASS] early plateau stop: fb_full storm (fb_full=" << pass_fb_full
                  << "/" << pass_total_trials << " wns_gain_ps=" << (best_wns_gain * 1e12f)
                  << " rho_tns=" << best_rho_tns << ")\n";
        progress.plateau = true;
        break;
      }
      const bool had_meaningful_qor_gain =
          (best_wns_gain >= qor_eps) || (best_rho_tns >= 0.004);
      if (pass_after.setup_wns > best_pass_wns) best_pass_wns = pass_after.setup_wns;
      if (pass_after.setup_tns > best_pass_tns) best_pass_tns = pass_after.setup_tns;
      if (pass_commits == 0) {
        ++consecutive_zero_commits;
      } else {
        consecutive_zero_commits = 0;
      }
      if (!had_meaningful_qor_gain) {
        ++consecutive_no_qor_gain;
      } else {
        consecutive_no_qor_gain = 0;
      }
      // Strictly monotonic best-so-far diminishing-return check: never reset by pass-to-pass
      // TNS noise bounce! Exits immediately after 2 consecutive passes failing to beat
      // best-so-far WNS by >= 0.1 ps OR best-so-far TNS by >= 0.2%.
      dim_tracker.observe(pass_after.setup_wns, pass_after.setup_tns, eff_fo4_pass);

      // Immediate convergence exit on stalled passes (eliminates <0.1ps WNS & <0.2% TNS tails):
      //   - On a 1st zero-commit pass with theta > floor, jump theta directly to eff_roi_floor
      //     for at most ONE retry; on a 2nd zero-commit pass, exit immediately!
      //   - On 2 consecutive passes delivering < 0.1 ps WNS AND < 0.2% TNS gain over best-so-far,
      //     exit immediately!
      //   - On 2 consecutive passes with < 0.05*FO4 WNS gain AND < 0.4% TNS gain over best-so-far,
      //     mark plateau and exit immediately!
      if (pass_commits == 0) {
        if (consecutive_zero_commits == 1u && theta_anneal > eff_roi_floor * 1.05) {
          theta_anneal = eff_roi_floor;
          failed_by_theta.clear();
          ++relaxations_used;
          continue;
        }
        progress.plateau = true;
        break;
      }
      if (dim_tracker.consecutive_diminishing >= 2u) {
        progress.plateau = true;
        break;
      }
      constexpr uint32_t max_no_qor_passes = 2u;
      if (consecutive_no_qor_gain >= max_no_qor_passes) {
        if (theta_anneal > eff_roi_floor * 1.05 && relaxations_used == 0u) {
          theta_anneal = eff_roi_floor;
          failed_by_theta.clear();
          ++relaxations_used;
          consecutive_no_qor_gain = max_no_qor_passes - 1u;  // Allow 1 relaxed probe pass, then stop!
          continue;
        }
        progress.plateau = true;
        break;
      }
      if (pass_wns_gain < qor_eps && rho_tns < 0.02) {
        const uint32_t max_relax = (opts.search.sched || agg_ops) ? 3u : 2u;
        const bool unused_budget =
            (pass_after.setup_wns < -std::max(scale.d_fo4, 25e-12f)) &&
            ((use_area_budget && areaGrowthUm2() < 0.70 * total_area_cap_um2) ||
             (!use_area_budget && sparse_viol_price));
        const double decay = unused_budget ? 0.35 : 0.50;
        if (theta_anneal > eff_roi_floor * 1.05 && relaxations_used < max_relax) {
          theta_anneal = std::max(eff_roi_floor, decay * theta_anneal);
          failed_by_theta.clear();
          ++relaxations_used;
        }
      }
    }

    if (opts.search.enabled()) {
      std::clog << "[VG-SEARCH] parallel_trials=" << vg_stats.parallel_trials
                << " parallel_commits=" << vg_stats.parallel_commits
                << " driver_alternatives=" << vg_stats.driver_alternatives
                << " driver_commits=" << vg_stats.driver_commits
                << " branch_resize_trials=" << vg_stats.branch_resize_trials
                << " branch_resize_commits=" << vg_stats.branch_resize_commits
                << " backups=" << vg_stats.backups
                << " backup_commits=" << vg_stats.backup_commits
                << " reordered_duplicates=" << vg_stats.reordered_duplicates << '\n';
    }
    if (buffer_waves && opts.vg_policy != VgProbePolicy::kLegacy) {
      const char* policy = op_opts.vg_joint ? "joint" :
                           op_opts.vg_output_arcs ? "per-net" : "prefilter";
      if (op_opts.vg_joint) {
        std::clog << "[CONEOPT-VG-JOINT] plans=" << vg_stats.plans
                  << " arc_scored=" << vg_stats.arc_scored
                  << " single_trials=" << vg_stats.single_trials
                  << " resize_trials=" << vg_stats.resize_trials
                  << " steiner_trials=" << vg_stats.steiner_trials
                  << " single_commits=" << vg_stats.single_commits
                  << " resize_commits=" << vg_stats.resize_commits
                  << " steiner_commits=" << vg_stats.steiner_commits << '\n';
      }
      std::clog << "[CONEOPT-VG] policy=" << policy
                << " waves=" << buffer_waves << " limit=" << opts.max_phase_b_vg_probes
                << " light_skips=" << vg_light << " probes=" << vg_probes
                << " secondary=" << vg_secondary << " internal=" << vg_internal
                << " proposals=" << vg_proposals << " commits=" << vg_commits
                << " secondary_commits=" << vg_secondary_commits
                << " unload_commits=" << vg_unload_commits << '\n';
    }
    if (independent_buffers) {
      std::clog << "[CONEOPT-TOPO] waves=" << buffer_waves
                << " changed=" << buffer_rebuilds
                << " iso_unique/probes=" << iso_budget.uniqueNets() << "/" << res.load_isolation_probes
                << " inv2_unique/probes=" << inv2_budget.uniqueNets() << "/" << res.inverter_pair_probes
                << " vg_unique=" << vg_budget.uniqueNets() << '\n';
    }
    exchangeHistory();
    timing.updateIncremental();
    const auto after = timing.globalMetrics();
    res.wns_after_s = after.setup_wns;
    res.tns_after_s = after.setup_tns;
    res.hold_wns_after_s = after.hold_wns;
    const auto eval_stats_final = eval.trialStats();
    const auto backend_stats_final = timing.trialEvalStats();
    res.sta_trials = eval_stats_final.total_trials - eval_stats_init.total_trials;
    res.local_trials = eval_stats_final.local_trials - eval_stats_init.local_trials;
    res.explicit_full_trials =
        eval_stats_final.explicit_full_trials - eval_stats_init.explicit_full_trials;
    res.fallback_full_trials =
        eval_stats_final.fallback_full_trials - eval_stats_init.fallback_full_trials;
    res.blocked_explicit_full_trials = eval_stats_final.blocked_explicit_full_trials -
                                       eval_stats_init.blocked_explicit_full_trials;
    res.full_sync_updates =
        backend_stats_final.full_sync_updates - backend_stats_init.full_sync_updates;
    res.begin_scope_syncs =
        backend_stats_final.begin_scope_syncs - backend_stats_init.begin_scope_syncs;
    res.drv_full_rebuilds =
        backend_stats_final.drv_full_rebuilds - backend_stats_init.drv_full_rebuilds;
    res.dcalc_level_resizes =
        backend_stats_final.dcalc_level_resizes - backend_stats_init.dcalc_level_resizes;
    if (use_area_budget) {
      res.area_delta_um2 = area_tracker.growthUm2();
    }
    return res;
  }

  uint32_t total_commits = 0;
  for (uint32_t pass = 0; pass < opts.max_passes && total_commits < opts.max_commits; ++pass) {
    const auto ends = timing.findPathEnds(ieco::CornerMode::kLate, opts.max_paths_per_pass);
    if (ends.empty() || ends.front().slack_s >= opts.slack_margin_s) break;

    uint32_t pass_commits = 0;
    std::unordered_set<ieco::InstId> phase_a_committed;

    // Phase A: Multi-subwave net-disjoint single-gate probing (EndpointFF / Upsize / PinSwap).
    // Defer net-conflicting adjacent gates along each critical path to the next sub-wave
    // instead of dropping them, so EVERY gate on critical paths (g0, g2, g4... then g1, g3, g5...)
    // gets probed & sized with updated neighbor slews while still batching up to 32 commits per
    // single OpenSTA updateIncremental()!
    {
      std::unordered_set<ieco::InstId> seen_ep_ffs;
      std::unordered_set<ieco::InstId> seen_path_insts;
      std::vector<std::pair<ieco::InstId, ieco::PinId>> ep_ff_queue;
      std::vector<ieco::InstId> path_inst_queue;
      for (const auto& pe : ends) {
        if (pe.slack_s >= opts.slack_margin_s) continue;
        if (opts.allow_endpoint_ff && pe.endpoint_pin != ieco::kInvalidId &&
            design.isPinAlive(pe.endpoint_pin) && !design.pinIsIoPort(pe.endpoint_pin)) {
          const ieco::InstId ep_ff = design.pinInst(pe.endpoint_pin);
          if (ep_ff != ieco::kInvalidId && design.isInstAlive(ep_ff) &&
              !design.isInstProtected(ep_ff) && design.isInstSequential(ep_ff) &&
              seen_ep_ffs.insert(ep_ff).second) {
            ep_ff_queue.emplace_back(ep_ff, pe.endpoint_pin);
          }
        }
        for (ieco::PinId p : pe.path_pins) {
          if (!design.isPinAlive(p)) continue;
          const ieco::InstId inst = design.pinInst(p);
          if (inst == ieco::kInvalidId || !design.isInstAlive(inst) ||
              design.isInstProtected(inst) || isProtectedClockComb(design, timing, inst) ||
              !seen_path_insts.insert(inst).second) {
            continue;
          }
          // Preserve priority of dissolving redundant buffers / fusing gate+INV in Phase B
          // (which always runs right below on every pass!).
          const ieco::MasterId mid = design.instMaster(inst);
          if (opts.allow_unbuffer && timing.isMasterBuffer(mid)) continue;
          if (opts.allow_logic_restructure && timing.isMasterInverter(mid)) continue;
          path_inst_queue.push_back(inst);
        }
      }

      WaveLockState wave;
      std::vector<PendingGateEdit> pending;
      pending.reserve(kWaveBatch);
      double pending_area_delta_um2 = 0.0;

      auto flushWave = [&]() {
        if (pending.empty()) return;
        std::vector<ieco::InstId> wave_insts;
        wave_insts.reserve(pending.size());
        for (const auto& e : pending) wave_insts.push_back(e.inst);
        const auto wave_ag = area_tracker.beginEdit(design, wave_insts);
        const auto c = applyBatchedSingleGateWave(
            eval, pending, opts.zero_displacement_only, opts.check_hold, opts.hold_margin_s,
            op_opts.wns_tolerance_s, opts.max_utilization, &phase_a_committed);
        area_tracker.commitEdit(design, wave_ag);
        res.upsized_cells += c.upsized;
        res.endpoint_ff_swaps += c.endpoint_ffs;
        res.pin_swaps += c.pin_swapped;
        pass_commits += c.total();
        total_commits += c.total();
        pending.clear();
        wave.clear();
        pending_area_delta_um2 = 0.0;
      };

      for (const auto& [ep_ff, ep_pin] : ep_ff_queue) {
        if (total_commits + pending.size() >= opts.max_commits) break;
        if (!design.isInstAlive(ep_ff) || design.isInstProtected(ep_ff)) continue;
        // Lock the FF's clock leaf net in `wave` so FFs sharing the same clock buffer aren't
        // simultaneously widened in one batch (which hides cumulative CK-cap skew impact!).
        if (!isInstNetDisjointFromWave(design, timing, ep_ff, /*lock_all_inputs=*/false,
                                       /*lock_small_inputs=*/true, wave, /*lock_clock_net=*/true)) {
          flushWave();
          if (total_commits >= opts.max_commits) break;
        }
        const auto ef =
            tryEndpointFFMove(ep_ff, ep_pin, eval, candidates, dap_table, probe_opts);
        if (ef.chosen_master != ieco::kInvalidId) {
          const double delta_um2 = use_area_budget ? instAreaDeltaUm2(ep_ff, ef.chosen_master) : 0.0;
          if (use_area_budget && delta_um2 > 1e-9 &&
              areaGrowthUm2() + pending_area_delta_um2 + delta_um2 > phase_a_area_cap_um2) {
            continue;
          }
          pending.push_back({BatchEditKind::kEndpointFF, ep_ff, ef.chosen_master,
                             ieco::kInvalidId, ieco::kInvalidId});
          pending_area_delta_um2 += delta_um2;
          lockInstInWave(design, timing, ep_ff, false, true, wave, /*lock_clock_net=*/true);
          if (pending.size() >= kWaveBatch) flushWave();
        }
      }
      flushWave();

      std::vector<ieco::InstId> remaining = std::move(path_inst_queue);
      std::vector<ieco::InstId> deferred;
      for (int subwave = 0;
           subwave < 12 && !remaining.empty() && total_commits < opts.max_commits; ++subwave) {
        deferred.clear();
        for (ieco::InstId inst : remaining) {
          if (total_commits + pending.size() >= opts.max_commits) break;
          if (!design.isInstAlive(inst) || design.isInstProtected(inst)) continue;
          if (!isInstNetDisjointFromWave(design, timing, inst, /*lock_all_inputs=*/false,
                                         /*lock_small_inputs=*/true, wave)) {
            deferred.push_back(inst);
            continue;
          }
          const auto up = tryUpsizeInst(inst, eval, candidates, dap_table, probe_opts);
          if (up.chosen_master != ieco::kInvalidId) {
            const double delta_um2 = use_area_budget ? instAreaDeltaUm2(inst, up.chosen_master) : 0.0;
            if (!use_area_budget || delta_um2 <= 1e-9 ||
                areaGrowthUm2() + pending_area_delta_um2 + delta_um2 <= phase_a_area_cap_um2) {
              pending.push_back({BatchEditKind::kUpsize, inst, up.chosen_master, ieco::kInvalidId,
                                 ieco::kInvalidId});
              pending_area_delta_um2 += delta_um2;
              lockInstInWave(design, timing, inst, false, true, wave);
              if (pending.size() >= kWaveBatch) flushWave();
              continue;
            }
          }
          if (!design.isInstSequential(inst) && opts.allow_pin_swap &&
              isInstNetDisjointFromWave(design, timing, inst, /*lock_all_inputs=*/true,
                                        /*lock_small_inputs=*/true, wave)) {
            const auto ps = trySwapEquivalentPins(inst, eval, probe_opts, &candidates);
            if (!ps.pin_perm.empty() ||
                (ps.swap_pin_a != ieco::kInvalidId && ps.swap_pin_b != ieco::kInvalidId)) {
              detail::PinPermutation perm = ps.pin_perm;
              if (perm.empty()) perm.setSingle(ps.swap_pin_a, ps.swap_pin_b);
              pending.push_back({BatchEditKind::kPinSwap, inst, ieco::kInvalidId, ps.swap_pin_a,
                                 ps.swap_pin_b, perm});
              lockInstInWave(design, timing, inst, true, true, wave);
              if (pending.size() >= kWaveBatch) flushWave();
            }
          }
        }
        flushWave();
        if (deferred.size() == remaining.size()) break;
        remaining.swap(deferred);
      }
    }

    // Phase B: Structural & compound operators (unbuffer, logic restructure, buffer/inverter
    // upsize, WNS-band pair/chain resize, clone, gate move, load downsize, VG rebuffer).
    // Always run Phase B on every pass (never starve buffers/inverters deferred from Phase A
    // or critical gate moves!), while keeping expensive 9-trial tryUpsizePair strictly
    // WNS-band gated.
    const bool need_phase_b =
        (opts.allow_unbuffer || opts.allow_logic_restructure || !opts.zero_displacement_only ||
         opts.allow_load_downsize || opts.allow_vg_rebuffer);
    if (need_phase_b && total_commits < opts.max_commits &&
        timing.globalMetrics().setup_wns < opts.slack_margin_s) {
      std::unordered_set<ieco::InstId> visited_insts = phase_a_committed;
      std::unordered_set<ieco::NetId> visited_nets;
      std::unordered_set<ieco::NetId> visited_ld_nets;
      const float worst_end_slack = ends.front().slack_s;
      uint32_t pair_attempts = 0;
      uint32_t move_attempts = 0;
      uint32_t move_commits_pass = 0;
      uint32_t clone_attempts = 0;
      uint32_t vg_attempts = 0;

      for (const auto& pe : ends) {
        if (pe.slack_s >= opts.slack_margin_s || total_commits >= opts.max_commits) continue;
        const bool positive_push = (pe.slack_s >= 0.0f);
        const bool in_pair_band = (pe.slack_s <= worst_end_slack + 40e-12f);
        const bool in_topo_band = (pe.slack_s <= worst_end_slack + 100e-12f);
        const bool in_move_band = (pe.slack_s <= worst_end_slack + 150e-12f);

        ieco::InstId prev_prev_inst = ieco::kInvalidId;
        ieco::InstId prev_inst = ieco::kInvalidId;
        for (ieco::PinId p : pe.path_pins) {
          if (total_commits >= opts.max_commits) break;
          if (!design.isPinAlive(p)) continue;
          const ieco::InstId inst = design.pinInst(p);
          auto advancePrev = [&](ieco::InstId cur_i) {
            if (cur_i != ieco::kInvalidId && cur_i != prev_inst) {
              prev_prev_inst = prev_inst;
              prev_inst = cur_i;
            }
          };

          if (inst != ieco::kInvalidId && visited_insts.insert(inst).second &&
              design.isInstAlive(inst) && !design.isInstProtected(inst) &&
              !isProtectedClockComb(design, timing, inst)) {
            const ieco::MasterId mid = design.instMaster(inst);
            // 1a. Fast in-cone buffer dissolve (unbuf) BEFORE upsizing redundant buffers!
            if (opts.allow_unbuffer && timing.isMasterBuffer(mid)) {
              const auto ub_ag = area_tracker.beginEdit(design, {&inst, 1});
              auto ub = tryUnbufferInst(inst, eval, op_opts);
              if (ub.committed) {
                area_tracker.commitEdit(design, ub_ag);
                ++res.unbuffered_cells;
                ++pass_commits;
                ++total_commits;
                continue;
              }
              if (!areaExhausted(total_area_cap_um2)) {
                const auto up_b_ag = area_tracker.beginEdit(design, {&inst, 1});
                auto up_b = tryUpsizeInst(inst, eval, candidates, dap_table, op_opts);
                if (up_b.committed) {
                  area_tracker.commitEdit(design, up_b_ag);
                  ++res.upsized_cells;
                  ++pass_commits;
                  ++total_commits;
                  advancePrev(inst);
                  continue;
                }
              }
            }
            // 1a2. Try GateInvFusion / InvPairBypass BEFORE upsizing a redundant inverter!
            if (opts.allow_logic_restructure && timing.isMasterInverter(mid)) {
              if (prev_inst != ieco::kInvalidId && prev_inst != inst &&
                  design.isInstAlive(prev_inst)) {
                const ieco::InstId lr_pair[2] = {prev_inst, inst};
                const auto lr_ag = area_tracker.beginEdit(design, lr_pair);
                auto lr = tryLogicRestructure(prev_inst, inst, eval, candidates, op_opts);
                if (lr.committed) {
                  area_tracker.commitEdit(design, lr_ag);
                  ++res.restructures;
                  ++pass_commits;
                  ++total_commits;
                  if (design.isInstAlive(inst)) advancePrev(inst);
                  continue;
                }
              }
              if (!areaExhausted(total_area_cap_um2)) {
                const auto up_i_ag = area_tracker.beginEdit(design, {&inst, 1});
                auto up_i = tryUpsizeInst(inst, eval, candidates, dap_table, op_opts);
                if (up_i.committed) {
                  area_tracker.commitEdit(design, up_i_ag);
                  ++res.upsized_cells;
                  ++pass_commits;
                  ++total_commits;
                  advancePrev(inst);
                  continue;
                }
              }
            }
            // 1c. Formally-equivalent local LogicRestructure
            if (opts.allow_logic_restructure && prev_inst != ieco::kInvalidId &&
                prev_inst != inst && design.isInstAlive(prev_inst)) {
              const ieco::InstId lr_pair[2] = {prev_inst, inst};
              const auto lr_ag = area_tracker.beginEdit(design, lr_pair);
              auto lr = tryLogicRestructure(prev_inst, inst, eval, candidates, op_opts);
              if (lr.committed) {
                area_tracker.commitEdit(design, lr_ag);
                ++res.restructures;
                ++pass_commits;
                ++total_commits;
                if (design.isInstAlive(inst)) advancePrev(inst);
                continue;
              }
            }
            // 1d. Compound 2-gate driver+sink upsize (WNS-band targeted to avoid 9x
            //     Abacus+PiElmore trials on hundreds of non-WNS pairs!)
            if (!opts.zero_displacement_only && !areaExhausted(total_area_cap_um2) &&
                in_pair_band && pair_attempts < 32 &&
                prev_inst != ieco::kInvalidId && prev_inst != inst &&
                design.isInstAlive(prev_inst)) {
              ++pair_attempts;
              const ieco::InstId pr_pair[2] = {prev_inst, inst};
              const auto pr_ag = area_tracker.beginEdit(design, pr_pair);
              auto pr = tryUpsizePair(prev_inst, inst, eval, candidates, dap_table, op_opts);
              if (pr.committed) {
                area_tracker.commitEdit(design, pr_ag);
                res.upsized_cells += 2;
                ++pass_commits;
                ++total_commits;
                advancePrev(inst);
                continue;
              }
            }
            // 1e. Compound 3-gate ChainResize on WNS-band paths
            if (!positive_push && !opts.zero_displacement_only && !areaExhausted(total_area_cap_um2) &&
                opts.allow_chain_resize &&
                pe.slack_s <= worst_end_slack + 30e-12f &&
                prev_prev_inst != ieco::kInvalidId && prev_inst != ieco::kInvalidId &&
                prev_prev_inst != prev_inst && prev_inst != inst && prev_prev_inst != inst &&
                design.isInstAlive(prev_prev_inst) && design.isInstAlive(prev_inst)) {
              const ieco::InstId chain3[3] = {prev_prev_inst, prev_inst, inst};
              const auto ch_ag = area_tracker.beginEdit(design, chain3);
              auto ch = tryChainResize(chain3, eval, candidates, dap_table, op_opts);
              if (ch.committed) {
                area_tracker.commitEdit(design, ch_ag);
                ++res.chain_resizes;
                res.upsized_cells += 3;
                ++pass_commits;
                ++total_commits;
                advancePrev(inst);
                continue;
              }
            }
            if (design.isInstSequential(inst)) {
              advancePrev(inst);
              continue;
            }
            // 3. Clone high-fanout critical driver (WNS-band targeted)
            if (!positive_push && !opts.zero_displacement_only && !areaExhausted(total_area_cap_um2) &&
                opts.allow_clone &&
                in_topo_band && clone_attempts < 48) {
              ++clone_attempts;
              const auto cl_ag = area_tracker.beginEdit(design, {&inst, 1});
              auto cl = tryCloneInst(inst, eval, op_opts, &candidates);
              if (cl.committed) {
                area_tracker.commitEdit(design, cl_ag);
                ++res.cloned_cells;
                ++pass_commits;
                ++total_commits;
                advancePrev(inst);
                continue;
              }
            }
            // 4. Timing-driven cell move (WNS-band targeted & bounded per pass;
            //    tighter budget in Post-GR so 50k-inst chips stay fast while harvesting WNS!)
            const bool post_gr_move = eval.routing().isAttached();
            const uint32_t max_mv_att = post_gr_move ? 48u : 160u;
            const uint32_t max_mv_com = post_gr_move ? 24u : 64u;
            const bool mv_band_ok = post_gr_move ? in_topo_band : in_move_band;
            if (!positive_push && !opts.zero_displacement_only && opts.allow_gate_move &&
                mv_band_ok && move_attempts < max_mv_att && move_commits_pass < max_mv_com) {
              ++move_attempts;
              auto mv = tryMoveInstTowardCriticalCenter(inst, eval, op_opts);
              if (mv.committed) {
                ++res.moved_cells;
                ++move_commits_pass;
                ++pass_commits;
                ++total_commits;
                advancePrev(inst);
                continue;
              }
            }
            advancePrev(inst);
          } else if (inst != ieco::kInvalidId) {
            advancePrev(inst);
          }

          // 5a. Off-path sibling LoadDownsize on critical net
          const ieco::NetId net = design.pinNet(p);
          if (opts.allow_load_downsize && net != ieco::kInvalidId &&
              visited_ld_nets.insert(net).second) {
            std::vector<ieco::InstId> ld_insts;
            for (ieco::PinId np : design.netPins(net)) {
              if (!design.isPinAlive(np)) continue;
              const ieco::InstId ni = design.pinInst(np);
              if (ni != ieco::kInvalidId) ld_insts.push_back(ni);
            }
            const auto ld_ag = area_tracker.beginEdit(design, ld_insts);
            auto ld = tryLoadDownsizeOnNet(net, eff_side_floor, eval, scale, candidates, op_opts);
            if (ld.committed) {
              area_tracker.commitEdit(design, ld_ag);
              ++res.load_downsizes;
              ++pass_commits;
              ++total_commits;
            }
          }

          // 5b. Dual-Polarity VG rebuffering on critical net (WNS-band targeted)
          if (!positive_push && !opts.zero_displacement_only && !areaExhausted(total_area_cap_um2) &&
              opts.allow_vg_rebuffer &&
              in_topo_band && vg_attempts < 48) {
            if (net != ieco::kInvalidId && visited_nets.insert(net).second) {
              ++vg_attempts;
              std::vector<ieco::InstId> vg_insts;
              for (ieco::PinId np : design.netPins(net)) {
                if (!design.isPinAlive(np)) continue;
                const ieco::InstId ni = design.pinInst(np);
                if (ni != ieco::kInvalidId) vg_insts.push_back(ni);
              }
              const auto vg_ag = area_tracker.beginEdit(design, vg_insts);
              auto rb = tryRebufferNetVg(net, eval, scale, candidates, op_opts);
              if (rb.committed) {
                area_tracker.commitEdit(design, vg_ag);
                ++res.rebuffered_nets;
                res.inserted_buffers += rb.inserted_buffers;
                ++pass_commits;
                ++total_commits;
              }
            }
          }
        }
      }
    }

    if (pass_commits == 0 || areaExhausted(total_area_cap_um2)) break;
    timing.updateIncremental();
  }

  timing.updateIncremental();
  const auto after = timing.globalMetrics();
  res.wns_after_s = after.setup_wns;
  res.tns_after_s = after.setup_tns;
  res.hold_wns_after_s = after.hold_wns;
  if (use_area_budget) {
    res.area_delta_um2 = area_tracker.growthUm2();
  }
  return res;
}

std::vector<std::pair<ieco::InstId, ieco::MasterId>> criticalVtSwaps(
    const ieco::DesignView& design, const ieco::TimingView& timing,
    const CellCandidates& candidates, float slack_cutoff_s, float hold_floor_s) {
  std::vector<std::pair<ieco::InstId, ieco::MasterId>> swaps;
  if (!design.isAttached() || !timing.isAttached() || candidates.vtGroups().count < 2) {
    return swaps;
  }
  // Evaluate the equivalence, drive and footprint requirements once per
  // master. Replacing a cell never changes the shape of its Abacus row.
  std::vector<ieco::MasterId> target(design.numMasters(), ieco::kInvalidId);
  for (ieco::MasterId mid = 0; mid < target.size(); ++mid) {
    const auto* current = candidates.info(mid);
    if (!current || current->is_delay_cell || timing.isMasterSequential(mid) ||
        timing.isMasterClockGating(mid) || !(current->drive_res_ohm > 0) ||
        !std::isfinite(current->drive_res_ohm)) continue;
    for (auto dst : candidates.sameDriveVtCandidates(mid)) {
      const auto* next = candidates.info(dst);
      if (!next || next->vt_rank <= current->vt_rank || design.isDontUseMaster(dst) ||
          !(next->drive_res_ohm > 0 && next->drive_res_ohm <= current->drive_res_ohm * 1.02f) ||
          design.masterSize(mid).h != design.masterSize(dst).h ||
          design.masterSiteName(mid) != design.masterSiteName(dst) ||
          design.masterTermNames(mid) != design.masterTermNames(dst)) continue;
      target[mid] = dst;
      break;
    }
  }

  timing.ensureRequiredsReady();
  for (ieco::InstId inst = 0; inst < design.numInstSlots(); ++inst) {
    if (!design.isInstAlive(inst) || design.isInstProtected(inst) ||
        design.isInstFixed(inst) || design.isInstSequential(inst)) continue;
    const auto mid = design.instMaster(inst);
    if (mid >= target.size() || target[mid] == ieco::kInvalidId) continue;
    bool safe = true;
    bool critical = false;
    for (auto pin : design.instPins(inst)) {
      if (!design.isPinAlive(pin)) continue;
      const auto net = design.pinNet(pin);
      if (net == ieco::kInvalidId) continue;
      if (timing.isClockPin(pin) || timing.isClockNet(net) || design.isDontTouchNet(net)) {
        safe = false;
        break;
      }
      if (design.pinDir(pin) != ieco::PinDir::kOutput) continue;
      // A second output can be hold-critical even when the first needs
      // setup repair. Inspect all driven outputs before allowing the swap.
      if (!(timing.pinWorstSlack(pin, ieco::CornerMode::kEarly) > hold_floor_s)) {
        safe = false;
        break;
      }
      const float setup = timing.pinWorstSlack(pin, ieco::CornerMode::kLate);
      if (std::isfinite(setup) && setup < slack_cutoff_s) critical = true;
    }
    if (critical && safe) swaps.emplace_back(inst, target[mid]);
  }
  return swaps;
}

ZeroDispPolishResult runZeroDispSameFootprintPolish(
    analysis::LocalConeEvaluator& eval, const CellCandidates& candidates,
    float hold_margin_s, uint32_t max_swaps, float slack_cutoff_s,
    bool vt_only_pin_identical, bool enforce_local_hold_floor) {
  const auto t0 = std::chrono::steady_clock::now();
  ZeroDispPolishResult res;
  auto& design = eval.design();
  auto& timing = eval.timing();

  timing.updateIncremental();
  const auto before = timing.globalMetrics();
  res.setup_wns_before_s = before.setup_wns;
  res.setup_tns_before_s = before.setup_tns;
  res.hold_wns_before_s = before.hold_wns;
  res.slew_before = before.slew_violations;
  res.cap_before = before.cap_violations;

  SetupOpOptions probe_opts;
  probe_opts.zero_displacement_only = true;  // STRICTLY zero displacement!
  probe_opts.check_hold = (hold_margin_s > -0.5f);
  probe_opts.enforce_local_hold_floor = enforce_local_hold_floor;
  probe_opts.hold_margin_s = hold_margin_s;
  probe_opts.dry_run = true;

  std::unordered_set<ieco::InstId> tried;
  std::unordered_set<ieco::InstId> tried_ep_ffs;
  std::vector<ieco::InstId> queue;
  std::vector<std::pair<ieco::InstId, ieco::PinId>> ep_ff_queue;

  std::vector<ieco::InstId> non_r2r_queue;
  for (const auto& pe : timing.findPathEnds(ieco::CornerMode::kLate, 250)) {
    if (pe.slack_s >= slack_cutoff_s) continue;
    bool is_r2r_path = true;
    if (pe.endpoint_pin != ieco::kInvalidId && design.isPinAlive(pe.endpoint_pin)) {
      if (design.pinIsIoPort(pe.endpoint_pin)) {
        is_r2r_path = false;
      } else {
        const ieco::InstId ep_ff = design.pinInst(pe.endpoint_pin);
        if (ep_ff != ieco::kInvalidId && design.isInstAlive(ep_ff)) {
          if (timing.isMasterClockGating(design.instMaster(ep_ff))) {
            is_r2r_path = false;
          } else if (design.isInstSequential(ep_ff) && tried_ep_ffs.insert(ep_ff).second) {
            ep_ff_queue.emplace_back(ep_ff, pe.endpoint_pin);
          }
        }
      }
    }
    for (ieco::PinId p : pe.path_pins) {
      if (!design.isPinAlive(p)) continue;
      const ieco::InstId inst = design.pinInst(p);
      if (inst != ieco::kInvalidId && !isProtectedClockComb(design, timing, inst) &&
          tried.insert(inst).second) {
        if (is_r2r_path) queue.push_back(inst);
        else non_r2r_queue.push_back(inst);
      }
    }
  }
  queue.insert(queue.end(), non_r2r_queue.begin(), non_r2r_queue.end());
  for (uint32_t nid = 0; nid < design.numNetSlots(); ++nid) {
    if (!design.isNetAlive(nid) || design.isClockNet(nid) || timing.isClockNet(nid)) continue;
    const ieco::PinId dp = design.netDriverPin(nid);
    if (dp == ieco::kInvalidId) continue;
    const float max_cap = timing.pinMaxCapLimit(dp);
    const float max_slew = timing.pinMaxSlewLimit(dp);
    const float cap = timing.netTotalCap(nid, ieco::CornerMode::kLate);
    const float slew = std::max(timing.pinSlew(dp, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                                timing.pinSlew(dp, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
    if ((max_cap > 0.0f && cap > max_cap) || (max_slew > 0.0f && slew > max_slew)) {
      const ieco::InstId di = design.pinInst(dp);
      if (di != ieco::kInvalidId && !isProtectedClockComb(design, timing, di) &&
          tried.insert(di).second) {
        queue.push_back(di);
      }
    }
  }

  // Strictly pin-geometry-identical same-drive VT swap probe for Post-DR zero-DRC ECO!
  auto probeVtOnlySwap = [&](ieco::InstId inst, ieco::PinId extra_watch_pin) -> ieco::MasterId {
    const ieco::MasterId cur_m = design.instMaster(inst);
    const auto* cur_info = candidates.info(cur_m);
    if (!cur_info) return ieco::kInvalidId;
    const auto vt_cands = candidates.sameDriveVtCandidates(cur_m);
    if (vt_cands.empty()) return ieco::kInvalidId;

    std::vector<ieco::InstId> seeds{inst};
    std::vector<ieco::PinId> watched;
    std::vector<ieco::NetId> local_nets;
    std::unordered_set<ieco::PinId> sp_seen;
    std::unordered_set<ieco::NetId> sn_seen;
    if (extra_watch_pin != ieco::kInvalidId && design.isPinAlive(extra_watch_pin)) {
      watched.push_back(extra_watch_pin);
      sp_seen.insert(extra_watch_pin);
      const ieco::NetId dn = design.pinNet(extra_watch_pin);
      if (dn != ieco::kInvalidId && design.isNetAlive(dn)) {
        const ieco::PinId dp = design.netDriverPin(dn);
        if (dp != ieco::kInvalidId && !design.pinIsIoPort(dp)) {
          const ieco::InstId di = design.pinInst(dp);
          if (di != ieco::kInvalidId && di != inst && design.isInstAlive(di)) seeds.push_back(di);
        }
      }
    }
    for (ieco::PinId p : design.instPins(inst)) {
      if (!design.isPinAlive(p) || timing.isClockPin(p)) continue;
      const ieco::NetId n = design.pinNet(p);
      if (n != ieco::kInvalidId && design.isNetAlive(n) && !design.isClockNet(n) &&
          !timing.isClockNet(n)) {
        const auto npins = design.netPins(n);
        const bool is_out = (design.pinDir(p) == ieco::PinDir::kOutput);
        if (!is_out && npins.size() > 128) continue;
        if (sn_seen.insert(n).second) local_nets.push_back(n);
        if (is_out) {
          if (sp_seen.insert(p).second) watched.push_back(p);
          for (ieco::PinId np : npins) {
            if (np != p && design.isPinAlive(np) && sp_seen.insert(np).second) watched.push_back(np);
          }
        }
      }
    }
    const auto base = eval.measureCone(watched, local_nets);
    for (ieco::MasterId cand_m : vt_cands) {
      const auto* ci = candidates.info(cand_m);
      if (!ci || ci->vt_rank <= cur_info->vt_rank) continue;  // Faster VT only for setup/DRV
      analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, local_nets);
      if (!design.replaceMaster(inst, cand_m)) continue;
      const auto after = trial.evaluateTrial(watched, local_nets);
      if (hold_margin_s > -0.5f) {
        const float hold_floor = std::min(base.global_hold_wns, hold_margin_s) - 1e-12f;
        if (after.global_hold_wns < hold_floor) continue;
        if (enforce_local_hold_floor &&
            std::isfinite(base.cone_worst_hold_slack) &&
            std::isfinite(after.cone_worst_hold_slack)) {
          const float local_hold_floor =
              std::min(base.cone_worst_hold_slack, std::max(0.0f, hold_margin_s)) - 1e-12f;
          if (after.cone_worst_hold_slack < local_hold_floor) continue;
        }
      }
      if (after.totalLocalDrv() > base.totalLocalDrv()) continue;
      const float wns_g = after.global_wns - base.global_wns;
      const float cone_g = after.cone_worst_slack - base.cone_worst_slack;
      const bool drv_win = after.totalLocalDrv() < base.totalLocalDrv();
      if (wns_g >= -0.5e-12f && (wns_g > 1e-12f || cone_g > 1e-12f || drv_win)) {
        return cand_m;
      }
    }
    return ieco::kInvalidId;
  };

  constexpr size_t kPolishBatch = 48;
  WaveLockState wave;
  std::vector<PendingGateEdit> pending;
  pending.reserve(kPolishBatch);
  const bool lock_small_in = !vt_only_pin_identical;

  auto flushPolishWave = [&]() {
    if (pending.empty()) return;
    const auto c = applyBatchedSingleGateWave(
        eval, pending, /*zero_displacement_only=*/true, probe_opts.check_hold,
        probe_opts.hold_margin_s, probe_opts.wns_tolerance_s, 1.0, nullptr);
    res.swapped += c.upsized + c.endpoint_ffs;
    res.pin_swapped += c.pin_swapped;
    pending.clear();
    wave.clear();
  };

  for (const auto& [ep_ff, ep_pin] : ep_ff_queue) {
    if (res.swapped + res.pin_swapped + pending.size() >= max_swaps) break;
    if (!design.isInstAlive(ep_ff) || design.isInstProtected(ep_ff)) continue;
    if (!isInstNetDisjointFromWave(design, timing, ep_ff, false, lock_small_in, wave,
                                   /*lock_clock_net=*/true)) {
      flushPolishWave();
      if (res.swapped + res.pin_swapped >= max_swaps) break;
    }
    ieco::MasterId chosen = ieco::kInvalidId;
    if (vt_only_pin_identical) {
      chosen = probeVtOnlySwap(ep_ff, ep_pin);
    } else {
      const auto ef = tryEndpointFFMove(ep_ff, ep_pin, eval, candidates, nullptr, probe_opts);
      chosen = ef.chosen_master;
    }
    if (chosen != ieco::kInvalidId) {
      pending.push_back(
          {BatchEditKind::kEndpointFF, ep_ff, chosen, ieco::kInvalidId, ieco::kInvalidId});
      lockInstInWave(design, timing, ep_ff, false, lock_small_in, wave, /*lock_clock_net=*/true);
      if (pending.size() >= kPolishBatch) flushPolishWave();
    }
  }

  flushPolishWave();

  // Multi-subwave net-disjoint polish over `queue` (defer adjacent critical-path gates to
  // the next sub-wave instead of dropping them or flushing size-1 batches on every edge!).
  std::vector<ieco::InstId> remaining = std::move(queue);
  std::vector<ieco::InstId> deferred;
  for (int subwave = 0;
       subwave < 12 && !remaining.empty() && res.swapped + res.pin_swapped < max_swaps;
       ++subwave) {
    deferred.clear();
    for (ieco::InstId inst : remaining) {
      if (res.swapped + res.pin_swapped + pending.size() >= max_swaps) break;
      if (!design.isInstAlive(inst) || design.isInstProtected(inst)) continue;
      if (!isInstNetDisjointFromWave(design, timing, inst, false, lock_small_in, wave)) {
        deferred.push_back(inst);
        continue;
      }

      if (vt_only_pin_identical) {
        const ieco::MasterId chosen = probeVtOnlySwap(inst, ieco::kInvalidId);
        if (chosen != ieco::kInvalidId) {
          pending.push_back(
              {BatchEditKind::kUpsize, inst, chosen, ieco::kInvalidId, ieco::kInvalidId});
          lockInstInWave(design, timing, inst, false, lock_small_in, wave);
          if (pending.size() >= kPolishBatch) flushPolishWave();
        }
        continue;
      }

      const auto up = tryUpsizeInst(inst, eval, candidates, nullptr, probe_opts);
      if (up.chosen_master != ieco::kInvalidId) {
        pending.push_back(
            {BatchEditKind::kUpsize, inst, up.chosen_master, ieco::kInvalidId, ieco::kInvalidId});
        lockInstInWave(design, timing, inst, false, lock_small_in, wave);
        if (pending.size() >= kPolishBatch) flushPolishWave();
        continue;
      }
      if (design.isInstSequential(inst)) continue;
      if (!isInstNetDisjointFromWave(design, timing, inst, true, true, wave)) {
        deferred.push_back(inst);
        continue;
      }
      const auto ps = trySwapEquivalentPins(inst, eval, probe_opts, &candidates);
      if (!ps.pin_perm.empty() ||
          (ps.swap_pin_a != ieco::kInvalidId && ps.swap_pin_b != ieco::kInvalidId)) {
        detail::PinPermutation perm = ps.pin_perm;
        if (perm.empty()) perm.setSingle(ps.swap_pin_a, ps.swap_pin_b);
        pending.push_back({BatchEditKind::kPinSwap, inst, ieco::kInvalidId, ps.swap_pin_a,
                           ps.swap_pin_b, perm});
        lockInstInWave(design, timing, inst, true, true, wave);
        if (pending.size() >= kPolishBatch) flushPolishWave();
      }
    }
    flushPolishWave();
    if (deferred.size() == remaining.size()) break;
    remaining.swap(deferred);
  }

  if (res.swapped > 0 || res.pin_swapped > 0) {
    timing.updateIncremental();
  }
  const auto after = timing.globalMetrics();
  res.setup_wns_after_s = after.setup_wns;
  res.setup_tns_after_s = after.setup_tns;
  res.hold_wns_after_s = after.hold_wns;
  res.slew_after = after.slew_violations;
  res.cap_after = after.cap_violations;
  if (before.slew_violations + before.cap_violations >
      after.slew_violations + after.cap_violations) {
    res.drv_fixed = (before.slew_violations + before.cap_violations) -
                    (after.slew_violations + after.cap_violations);
  }
  res.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

ForwardSlewResult runForwardSlewPass(analysis::LocalConeEvaluator& eval,
                                     const analysis::TechDesignScale& scale,
                                     const CellCandidates& candidates,
                                     const ForwardSlewOptions& opts) {
  ForwardSlewResult res;
  auto& design = eval.design();
  auto& timing = eval.timing();
  if (!design.isAttached() || !timing.isAttached()) return res;

  timing.updateIncremental();
  const auto before_m = timing.globalMetrics();
  res.wns_before_s = before_m.setup_wns;
  res.wns_after_s = before_m.setup_wns;

  const double core_area_dbu2 = analysis::computePlaceableAreaDbu2(design);
  const double init_chip_util = analysis::computePlaceableUtilization(design);
  const ieco::RoutingView* rv = eval.routing().isAttached() ? &eval.routing() : nullptr;
  const bool global_dense_or_congested =
      (init_chip_util >= 0.86) || (rv != nullptr && rv->totalOverflow() > 50.0);
  // On dense/congested dies, bound ForwardSlew's own cumulative area expansion so speculative
  // upsizes never swell the chip by +2% in one wave and trip GR overflow rollback.
  const double eff_max_util =
      global_dense_or_congested
          ? std::min(opts.max_utilization, init_chip_util + 0.008)
          : opts.max_utilization;
  const float eff_side_floor =
      std::max(opts.side_slack_floor_s, std::max(1.5f * scale.d_fo4, 60e-12f));
  const float ref_in_slew = std::max(scale.slew_typ, 15e-12f);

  // Build forward topological order of alive driver instances (source -> sink:
  // sequential/level-0 sources first, then combinational gates in Kahn order).
  auto buildForwardTopoDrivers = [&]() -> std::vector<ieco::InstId> {
    const uint32_t ni = design.numInstSlots();
    std::vector<uint32_t> indeg(ni, 0);
    std::vector<uint8_t> is_comb(ni, 0);
    for (ieco::InstId iid = 0; iid < ni; ++iid) {
      if (!design.isInstAlive(iid) || design.isInstSequential(iid)) continue;
      if (timing.isMasterClockGating(design.instMaster(iid))) continue;
      is_comb[iid] = 1;
    }
    for (ieco::InstId iid = 0; iid < ni; ++iid) {
      if (!is_comb[iid]) continue;
      for (ieco::PinId ip : design.instPins(iid)) {
        if (!design.isPinAlive(ip) || design.pinDir(ip) != ieco::PinDir::kInput ||
            timing.isClockPin(ip)) {
          continue;
        }
        const ieco::NetId inet = design.pinNet(ip);
        if (inet == ieco::kInvalidId || !design.isNetAlive(inet) || design.isClockNet(inet)) {
          continue;
        }
        const ieco::PinId dp = design.netDriverPin(inet);
        if (dp == ieco::kInvalidId || design.pinIsIoPort(dp)) continue;
        const ieco::InstId di = design.pinInst(dp);
        if (di != ieco::kInvalidId && di < ni && di != iid && is_comb[di]) {
          ++indeg[iid];
        }
      }
    }
    std::queue<ieco::InstId> q;
    std::vector<ieco::InstId> order;
    order.reserve(ni);
    for (ieco::InstId iid = 0; iid < ni; ++iid) {
      if (design.isInstAlive(iid) && !is_comb[iid] &&
          !timing.isMasterClockGating(design.instMaster(iid))) {
        order.push_back(iid);
      }
      if (is_comb[iid] && indeg[iid] == 0) q.push(iid);
    }
    while (!q.empty()) {
      const ieco::InstId u = q.front();
      q.pop();
      order.push_back(u);
      for (ieco::PinId op : design.instPins(u)) {
        if (!design.isPinAlive(op) || design.pinDir(op) != ieco::PinDir::kOutput) continue;
        const ieco::NetId onet = design.pinNet(op);
        if (onet == ieco::kInvalidId || !design.isNetAlive(onet) || design.isClockNet(onet)) {
          continue;
        }
        for (ieco::PinId lp : design.netPins(onet)) {
          if (lp == op || !design.isPinAlive(lp) || design.pinIsIoPort(lp)) continue;
          const ieco::InstId v = design.pinInst(lp);
          if (v != ieco::kInvalidId && v < ni && v != u && is_comb[v] && indeg[v] > 0) {
            if (--indeg[v] == 0) q.push(v);
          }
        }
      }
    }
    for (ieco::InstId iid = 0; iid < ni; ++iid) {
      if (is_comb[iid] && indeg[iid] > 0) order.push_back(iid);
    }
    return order;
  };

  auto predictDriverOutSlew = [&](ieco::MasterId mid, ieco::InstId inst,
                                  std::string_view out_term, float load_cap,
                                  bool& valid) -> float {
    valid = false;
    float worst = 0.0f;
    const bool is_seq = design.isInstSequential(inst);
    for (ieco::PinId ip : design.instPins(inst)) {
      if (!design.isPinAlive(ip) || design.pinDir(ip) != ieco::PinDir::kInput) continue;
      const bool is_clk = timing.isClockPin(ip);
      if (is_seq && !is_clk) continue;
      if (!is_seq && is_clk) continue;
      float in_s = std::max(timing.pinSlew(ip, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                            timing.pinSlew(ip, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
      if (!std::isfinite(in_s) || in_s <= 0.0f) in_s = ref_in_slew;
      const float in_lim = timing.pinMaxSlewLimit(ip);
      if (std::isfinite(in_lim) && in_lim > 0.0f) in_s = std::min(in_s, in_lim);
      const std::string_view in_t = design.pinTermName(ip);
      for (ieco::RiseFall rf : {ieco::RiseFall::kRise, ieco::RiseFall::kFall}) {
        const auto p = timing.predictCellArc(mid, in_t, out_term, std::max(0.0f, load_cap), in_s,
                                             ieco::CornerMode::kLate, rf);
        if (p.valid && std::isfinite(p.slew_s) && p.slew_s > 0.0f) {
          worst = std::max(worst, p.slew_s);
          valid = true;
        }
      }
    }
    return worst;
  };

  uint32_t total_edits = 0;
  for (uint32_t pass = 0; pass < opts.max_passes && total_edits < opts.max_edits; ++pass) {
    const auto topo_drivers = buildForwardTopoDrivers();
    std::unordered_set<ieco::NetId> processed_nets;
    bool pass_progress = false;

    while (total_edits < opts.max_edits) {
      double live_cell_area_dbu2 = analysis::computeMovableStdCellAreaDbu2(design);
      WaveLockState wave;
      std::vector<PendingGateEdit> pending;
      std::unordered_set<ieco::InstId> load_downsize_insts;
      std::unordered_set<ieco::NetId> wave_source_nets;
      pending.reserve(opts.wave_batch_size);

      for (ieco::InstId drv_inst : topo_drivers) {
        if (pending.size() >= opts.wave_batch_size ||
            total_edits + pending.size() >= opts.max_edits) {
          break;
        }
        if (!design.isInstAlive(drv_inst) || design.isInstFixed(drv_inst) ||
            design.isInstProtected(drv_inst) || design.isInstDontTouch(drv_inst) ||
            isProtectedClockComb(design, timing, drv_inst)) {
          continue;
        }
        const ieco::MasterId cur_mid = design.instMaster(drv_inst);
        if (timing.isMasterClockGating(cur_mid) ||
            analysis::isDelayCellName(design.masterName(cur_mid))) {
          continue;
        }

        // Defer downstream driver if an upstream net is already being fixed in this wave.
        bool upstream_in_wave = false;
        for (ieco::PinId ip : design.instPins(drv_inst)) {
          if (!design.isPinAlive(ip) || design.pinDir(ip) != ieco::PinDir::kInput) continue;
          const ieco::NetId inet = design.pinNet(ip);
          if (inet != ieco::kInvalidId && wave_source_nets.count(inet) > 0) {
            upstream_in_wave = true;
            break;
          }
        }
        if (upstream_in_wave) continue;

        // Inspect each signal output net of drv_inst.
        for (ieco::PinId op : design.instPins(drv_inst)) {
          if (pending.size() >= opts.wave_batch_size ||
              total_edits + pending.size() >= opts.max_edits) {
            break;
          }
          if (!design.isPinAlive(op) || design.pinDir(op) != ieco::PinDir::kOutput ||
              timing.isClockPin(op)) {
            continue;
          }
          const ieco::NetId nid = design.pinNet(op);
          if (nid == ieco::kInvalidId || !design.isNetAlive(nid) || design.isClockNet(nid) ||
              timing.isClockNet(nid) || design.isDontTouchNet(nid) ||
              processed_nets.count(nid) > 0) {
            continue;
          }
          const float net_cap = timing.netTotalCap(nid, ieco::CornerMode::kLate);
          const float max_cap = timing.pinMaxCapLimit(op);
          const float cap_ratio =
              (std::isfinite(net_cap) && std::isfinite(max_cap) && max_cap > 0.0f)
                  ? (net_cap / max_cap)
                  : 0.0f;

          float worst_slew = 0.0f;
          float worst_slew_ratio = 0.0f;
          float min_slew_lim = std::numeric_limits<float>::infinity();
          for (ieco::PinId p : design.netPins(nid)) {
            if (!design.isPinAlive(p)) continue;
            const float sl = std::max(timing.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                                      timing.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
            const float lim = timing.pinMaxSlewLimit(p);
            if (std::isfinite(sl) && sl > 0.0f) {
              worst_slew = std::max(worst_slew, sl);
              if (std::isfinite(lim) && lim > 0.0f) {
                min_slew_lim = std::min(min_slew_lim, lim);
                worst_slew_ratio = std::max(worst_slew_ratio, sl / lim);
              }
            }
          }
          const float net_slack = timing.pinWorstSlack(op, ieco::CornerMode::kLate);
          const bool is_neg_slack = std::isfinite(net_slack) && net_slack < 0.0f;
          const bool overloaded =
              (cap_ratio > opts.cap_ratio_thresh) ||
              (worst_slew_ratio > opts.slew_ratio_thresh) ||
              (is_neg_slack &&
               (cap_ratio > opts.crit_cap_ratio ||
                (scale.slew_typ > 0.0f && worst_slew > opts.crit_slew_mult * scale.slew_typ)));
          if (!overloaded) continue;

          processed_nets.insert(nid);

          const float target_cap_ratio = is_neg_slack ? opts.crit_cap_ratio : opts.cap_ratio_thresh;
          const float target_slew_lim = std::min(
              std::isfinite(min_slew_lim) ? (min_slew_lim * opts.slew_ratio_thresh)
                                          : std::numeric_limits<float>::infinity(),
              (is_neg_slack && scale.slew_typ > 0.0f)
                  ? (opts.crit_slew_mult * scale.slew_typ)
                  : std::numeric_limits<float>::infinity());
          const std::string_view out_term = design.pinTermName(op);

          // 1. Try slack-rich side-load downsize first (zero/negative area cap reduction!).
          float reduced_cap = std::isfinite(net_cap) ? net_cap : 0.0f;
          for (ieco::PinId lp : design.netPins(nid)) {
            if (pending.size() >= opts.wave_batch_size ||
                total_edits + pending.size() >= opts.max_edits) {
              break;
            }
            if (lp == op || !design.isPinAlive(lp) || design.pinIsIoPort(lp)) continue;
            const float l_slk = timing.pinWorstSlack(lp, ieco::CornerMode::kLate);
            if (!std::isfinite(l_slk) || l_slk < eff_side_floor) continue;
            const ieco::InstId ld_inst = design.pinInst(lp);
            if (ld_inst == ieco::kInvalidId || ld_inst == drv_inst || !design.isInstAlive(ld_inst) ||
                design.isInstFixed(ld_inst) || design.isInstProtected(ld_inst) ||
                design.isInstDontTouch(ld_inst) || design.isInstSequential(ld_inst) ||
                isProtectedClockComb(design, timing, ld_inst)) {
              continue;
            }
            if (!isInstNetDisjointFromWave(design, timing, ld_inst, false, true, wave)) continue;
            // The driver's input can be early even when a different input
            // drives a critical output. Use the same floor as LoadDownsize.
            const auto worst_load_slack = singleOutputLoadSlack(design, timing, ld_inst);
            if (!worst_load_slack || *worst_load_slack < eff_side_floor) continue;
            const ieco::MasterId ld_mid = design.instMaster(ld_inst);
            if (analysis::isDelayCellName(design.masterName(ld_mid))) continue;
            const std::string_view lp_term = design.pinTermName(lp);
            const float cur_pin_c = timing.pinInputCap(lp, ieco::CornerMode::kLate);
            if (!std::isfinite(cur_pin_c) || cur_pin_c <= 0.0f) continue;

            // Check load instance's own output net cap & slew so downsizing won't create a new DRV!
            float ld_out_cap = 0.0f;
            float ld_out_slew_lim = std::numeric_limits<float>::infinity();
            std::string_view ld_out_term;
            bool ld_already_drv = false;
            for (ieco::PinId lop : design.instPins(ld_inst)) {
              if (!design.isPinAlive(lop) || design.pinDir(lop) != ieco::PinDir::kOutput) continue;
              ld_out_term = design.pinTermName(lop);
              const float d_msl = timing.pinMaxSlewLimit(lop);
              if (std::isfinite(d_msl) && d_msl > 0.0f) {
                ld_out_slew_lim = std::min(ld_out_slew_lim, d_msl);
                const float cur_sl = std::max(
                    timing.pinSlew(lop, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                    timing.pinSlew(lop, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
                if (std::isfinite(cur_sl) && cur_sl > d_msl * 0.90f) ld_already_drv = true;
              }
              const ieco::NetId lon = design.pinNet(lop);
              if (lon != ieco::kInvalidId && design.isNetAlive(lon)) {
                const float c = timing.netTotalCap(lon, ieco::CornerMode::kLate);
                if (std::isfinite(c)) ld_out_cap = std::max(ld_out_cap, c);
                for (ieco::PinId sp : design.netPins(lon)) {
                  if (sp == lop || !design.isPinAlive(sp)) continue;
                  const float s_msl = timing.pinMaxSlewLimit(sp);
                  if (std::isfinite(s_msl) && s_msl > 0.0f) {
                    ld_out_slew_lim = std::min(ld_out_slew_lim, s_msl);
                    const float s_sl = std::max(
                        timing.pinSlew(sp, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                        timing.pinSlew(sp, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
                    if (std::isfinite(s_sl) && s_sl > s_msl * 0.90f) ld_already_drv = true;
                  }
                }
              }
            }
            if (ld_already_drv) continue;

            ieco::MasterId best_ds = ieco::kInvalidId;
            float best_red = 0.0f;
            for (ieco::MasterId cand :
                 candidates.downsizeCandidates(ld_mid, opts.zero_displacement_only, 8)) {
              if (cand == ld_mid || analysis::isDelayCellName(design.masterName(cand))) continue;
              const float cand_mcap = timing.masterMaxCap(cand);
              if (std::isfinite(cand_mcap) && cand_mcap > 0.0f &&
                  ld_out_cap > cand_mcap * 0.85f) {
                continue;
              }
              if (!ld_out_term.empty() && std::isfinite(ld_out_slew_lim)) {
                bool ok_out = false;
                const float pred_ld_slew =
                    predictDriverOutSlew(cand, ld_inst, ld_out_term, ld_out_cap, ok_out);
                if (ok_out && pred_ld_slew > ld_out_slew_lim * 0.85f) {
                  continue;
                }
              }
              const float c_r =
                  timing.masterPinCap(cand, lp_term, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
              const float c_f =
                  timing.masterPinCap(cand, lp_term, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
              if (!std::isfinite(c_r) && !std::isfinite(c_f)) continue;
              const float new_c =
                  std::max(std::isfinite(c_r) ? c_r : 0.0f, std::isfinite(c_f) ? c_f : 0.0f);
              const float red = cur_pin_c - new_c;
              if (red > best_red + 1e-17f) {
                best_red = red;
                best_ds = cand;
              }
            }
            if (best_ds != ieco::kInvalidId) {
              const auto ups_deltas = computeInstUpstreamCapDeltas(design, timing, ld_inst, best_ds);
              if (!passesWaveCapLedger(design, timing, ups_deltas, wave)) continue;
              pending.push_back(
                  {BatchEditKind::kUpsize, ld_inst, best_ds, ieco::kInvalidId, ieco::kInvalidId});
              load_downsize_insts.insert(ld_inst);
              lockInstInWave(design, timing, ld_inst, false, true, wave);
              recordWaveCapLedger(ups_deltas, wave);
              wave_source_nets.insert(nid);
              reduced_cap = std::max(0.0f, reduced_cap - best_red);
              live_cell_area_dbu2 +=
                  static_cast<double>(design.masterSize(best_ds).area()) -
                  static_cast<double>(design.masterSize(ld_mid).area());

              bool ok_ld = false;
              const float s_after =
                  predictDriverOutSlew(cur_mid, drv_inst, out_term, reduced_cap, ok_ld);
              const bool cap_clean =
                  !std::isfinite(max_cap) || (reduced_cap <= max_cap * target_cap_ratio);
              const bool slew_clean =
                  !ok_ld || !std::isfinite(target_slew_lim) || (s_after <= target_slew_lim);
              if (cap_clean && slew_clean) break;
            }
          }

          // Check whether side-load downsizing alone resolved overload.
          bool cur_ok = false;
          const float cur_s_after_ld =
              predictDriverOutSlew(cur_mid, drv_inst, out_term, reduced_cap, cur_ok);
          const bool ld_resolved =
              reduced_cap < net_cap &&
              (!std::isfinite(max_cap) || reduced_cap <= max_cap * target_cap_ratio) &&
              (!cur_ok || !std::isfinite(target_slew_lim) || cur_s_after_ld <= target_slew_lim);
          if (ld_resolved) continue;

          // 2. Upsize / faster-VT the driver in-place (ZERO buffers!).
          if (pending.size() >= opts.wave_batch_size ||
              total_edits + pending.size() >= opts.max_edits) {
            break;
          }
          if (!isInstNetDisjointFromWave(design, timing, drv_inst, false, true, wave)) continue;
          // Per-driver early-corner hold pre-filter: skip hold-tight drivers BEFORE entering the
          // batch wave so electrical-risk headroom upsizes on floo/dense dies NEVER trip wave hold
          // rollbacks while all hold-safe near-limit drivers commit cleanly!
          if (opts.check_hold && timing.hasDualCorner()) {
            const float drv_hold_lock = opts.hold_margin_s + 15e-12f;
            bool drv_hold_tight = false;
            for (ieco::PinId dp : design.instPins(drv_inst)) {
              if (!design.isPinAlive(dp)) continue;
              const float hs = timing.pinWorstSlack(dp, ieco::CornerMode::kEarly);
              if (std::isfinite(hs) && hs < drv_hold_lock) {
                drv_hold_tight = true;
                break;
              }
            }
            if (drv_hold_tight) continue;
          }
          const auto cur_sz = design.masterSize(cur_mid);
          const double cur_area = static_cast<double>(cur_sz.area());
          const float cur_res = timing.masterDriveResistance(cur_mid, ieco::CornerMode::kLate);
          const auto drv_loc = design.instLocation(drv_inst);
          const bool local_congested =
              (rv != nullptr && rv->congestionOverflowAt(drv_loc) > 0.5f) ||
              (opts.field_port != nullptr && opts.field_port->utilizationAt(drv_loc) > 0.92f);
          const bool real_or_near_drv =
              (cap_ratio >= opts.cap_ratio_thresh || worst_slew_ratio >= opts.slew_ratio_thresh);
          const bool zero_disp_only_drv =
              opts.zero_displacement_only || (local_congested && cap_ratio < 0.98f && worst_slew_ratio < 0.98f) ||
              (!real_or_near_drv && global_dense_or_congested);
          const double partial_area_mult = (local_congested || global_dense_or_congested) ? 1.8 : 2.5;

          auto cands = candidates.upsizeCandidates(cur_mid, zero_disp_only_drv, 16);
          std::sort(cands.begin(), cands.end(), [&](ieco::MasterId a, ieco::MasterId b) {
            const int64_t aa = design.masterSize(a).area();
            const int64_t ab = design.masterSize(b).area();
            if (aa != ab) return aa < ab;
            return timing.masterDriveResistance(a, ieco::CornerMode::kLate) <
                   timing.masterDriveResistance(b, ieco::CornerMode::kLate);
          });

          ieco::MasterId best_exact = ieco::kInvalidId;
          ieco::MasterId best_partial = ieco::kInvalidId;
          float best_partial_slew = std::numeric_limits<float>::infinity();

          for (ieco::MasterId cand : cands) {
            if (cand == cur_mid || analysis::isDelayCellName(design.masterName(cand))) continue;
            const auto cand_sz = design.masterSize(cand);
            const double cand_area = static_cast<double>(cand_sz.area());
            const double d_area = cand_area - cur_area;
            if (zero_disp_only_drv && cand_sz.w > cur_sz.w) continue;
            if (d_area > 0.0 &&
                ((live_cell_area_dbu2 + d_area) / core_area_dbu2) > eff_max_util) {
              continue;
            }
            const auto ups_deltas = computeInstUpstreamCapDeltas(design, timing, drv_inst, cand);
            if (!passesWaveCapLedger(design, timing, ups_deltas, wave)) continue;

            const float cand_mcap = timing.masterMaxCap(cand, out_term);
            const float cand_res = timing.masterDriveResistance(cand, ieco::CornerMode::kLate);
            bool pred_ok = false;
            const float cand_slew =
                predictDriverOutSlew(cand, drv_inst, out_term, reduced_cap, pred_ok);
            const bool cap_ok =
                !std::isfinite(cand_mcap) || (reduced_cap <= cand_mcap * target_cap_ratio);
            const bool slew_ok =
                pred_ok ? (!std::isfinite(target_slew_lim) || cand_slew <= target_slew_lim)
                        : (cand_res < cur_res * 0.80f);
            if (cap_ok && slew_ok) {
              best_exact = cand;
              break;
            }
            if (cand_area <= cur_area * partial_area_mult + 1.0 && pred_ok &&
                cand_slew < best_partial_slew && (!cur_ok || cand_slew < cur_s_after_ld * 0.92f)) {
              best_partial_slew = cand_slew;
              best_partial = cand;
            }
          }

          const ieco::MasterId chosen =
              (best_exact != ieco::kInvalidId) ? best_exact : best_partial;
          if (chosen != ieco::kInvalidId) {
            const auto ups_deltas = computeInstUpstreamCapDeltas(design, timing, drv_inst, chosen);
            pending.push_back(
                {BatchEditKind::kUpsize, drv_inst, chosen, ieco::kInvalidId, ieco::kInvalidId});
            lockInstInWave(design, timing, drv_inst, false, true, wave);
            recordWaveCapLedger(ups_deltas, wave);
            wave_source_nets.insert(nid);
            live_cell_area_dbu2 +=
                static_cast<double>(design.masterSize(chosen).area()) - cur_area;
          }
        }
      }

      if (pending.empty()) break;

      std::unordered_set<ieco::InstId> committed;
      const auto c = applyBatchedSingleGateWave(
          eval, pending, opts.zero_displacement_only, opts.check_hold, opts.hold_margin_s,
          /*wns_tol_s=*/2e-12f, opts.max_utilization, &committed);
      if (c.total() == 0) break;
      ++res.waves_committed;
      for (ieco::InstId ci : committed) {
        if (load_downsize_insts.count(ci) > 0) ++res.load_downsizes;
        else ++res.driver_upsizes;
      }
      total_edits += c.total();
      pass_progress = true;
    }

    if (!pass_progress) break;
  }

  timing.updateIncremental();
  res.wns_after_s = timing.globalMetrics().setup_wns;
  return res;
}

}  // namespace ecc_placeopt::opt
