// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/repair/area_recovery.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/opt/repair/repair_design.hpp"
#include "ecc_placeopt/opt/repair/repair_hold.hpp"
#include "ecc_placeopt/opt/repair/wave_drv_guard.hpp"
#include "ieco/eco_transaction.hpp"

namespace ecc_placeopt::opt {
namespace {

double computeTotalCellAreaUm2(const ieco::DesignView& design) {
  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
  const double inv = 1.0 / (dbu * dbu);
  double area = 0.0;
  for (uint32_t id = 0; id < design.numInstSlots(); ++id) {
    if (!design.isInstAlive(id)) continue;
    const ieco::MasterId mid = design.instMaster(id);
    if (!design.isMasterCore(mid) || design.isMasterFiller(mid) ||
        design.isMasterEndcap(mid) || design.isMasterWelltap(mid)) {
      continue;
    }
    const auto sz = design.masterSize(mid);
    area += static_cast<double>(sz.w) * static_cast<double>(sz.h) * inv;
  }
  return area;
}

int64_t netHpwlDbu(const ieco::DesignView& design, ieco::NetId net) {
  if (!design.isNetAlive(net)) return 0;
  const auto pins = design.netPins(net);
  if (pins.size() < 2) return 0;
  int32_t min_x = std::numeric_limits<int32_t>::max();
  int32_t max_x = std::numeric_limits<int32_t>::min();
  int32_t min_y = std::numeric_limits<int32_t>::max();
  int32_t max_y = std::numeric_limits<int32_t>::min();
  for (ieco::PinId p : pins) {
    if (!design.isPinAlive(p)) continue;
    const auto loc = design.pinLocation(p);
    min_x = std::min(min_x, loc.x);
    max_x = std::max(max_x, loc.x);
    min_y = std::min(min_y, loc.y);
    max_y = std::max(max_y, loc.y);
  }
  if (min_x > max_x) return 0;
  return (static_cast<int64_t>(max_x) - static_cast<int64_t>(min_x)) +
         (static_cast<int64_t>(max_y) - static_cast<int64_t>(min_y));
}

double netHpwlUm(const ieco::DesignView& design, ieco::NetId net) {
  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
  return static_cast<double>(netHpwlDbu(design, net)) / dbu;
}

void collectIncident(const ieco::DesignView& design, ieco::InstId inst,
                     std::vector<ieco::PinId>& watched, std::vector<ieco::NetId>& nets) {
  // Exclude `inst`'s own input pins & upstream driver (their frozen TrialScope requireds
  // would reward downsizing even when `inst`'s output gets much slower!).
  std::unordered_set<ieco::NetId> seen_nets;
  std::unordered_set<ieco::PinId> seen_pins;
  auto addWatch = [&](ieco::PinId p) {
    if (p != ieco::kInvalidId && design.isPinAlive(p) && seen_pins.insert(p).second) {
      watched.push_back(p);
    }
  };
  for (ieco::PinId p : design.instPins(inst)) {
    const bool is_out = (design.pinDir(p) == ieco::PinDir::kOutput);
    if (is_out) addWatch(p);
    const ieco::NetId n = design.pinNet(p);
    if (n != ieco::kInvalidId && design.isNetAlive(n) && seen_nets.insert(n).second) {
      const auto npins = design.netPins(n);
      if (!is_out && npins.size() > 128) continue;
      nets.push_back(n);
      const ieco::PinId drv = design.netDriverPin(n);
      for (ieco::PinId np : npins) {
        if (np == p) continue;
        if (!is_out && np == drv) continue;
        addWatch(np);
      }
    }
  }
}

struct ArResizeItem {
  ieco::InstId inst = ieco::kInvalidId;
  ieco::MasterId target_master = ieco::kInvalidId;
  bool is_vt_downgrade = false;
};

struct ArDelBufItem {
  ieco::InstId inst = ieco::kInvalidId;
  ieco::NetId in_net = ieco::kInvalidId;
  ieco::NetId out_net = ieco::kInvalidId;
};

bool isClockNetworkCombInst(const ieco::DesignView& design, const ieco::TimingView& timing,
                            ieco::InstId inst) {
  const std::string_view iname = design.instName(inst);
  if (iname.rfind("cts_flow_", 0) == 0 || iname.rfind("uskew_", 0) == 0) return true;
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

bool isDisjointInWave(const ieco::DesignView& design, const ieco::TimingView& timing,
                      ieco::InstId inst, const std::unordered_set<ieco::InstId>& wave_insts,
                      const std::unordered_set<ieco::NetId>& wave_nets) {
  if (wave_insts.count(inst) > 0) return false;
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p)) continue;
    const ieco::NetId n = design.pinNet(p);
    if (n == ieco::kInvalidId || !design.isNetAlive(n) || design.isClockNet(n) ||
        timing.isClockNet(n)) {
      continue;
    }
    if (design.pinDir(p) != ieco::PinDir::kOutput && design.netPins(n).size() > 128) continue;
    if (wave_nets.count(n) > 0) return false;
  }
  return true;
}

void lockInWave(const ieco::DesignView& design, const ieco::TimingView& timing, ieco::InstId inst,
                std::unordered_set<ieco::InstId>& wave_insts,
                std::unordered_set<ieco::NetId>& wave_nets) {
  wave_insts.insert(inst);
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p)) continue;
    const ieco::NetId n = design.pinNet(p);
    if (n == ieco::kInvalidId || !design.isNetAlive(n) || design.isClockNet(n) ||
        timing.isClockNet(n)) {
      continue;
    }
    if (design.pinDir(p) != ieco::PinDir::kOutput && design.netPins(n).size() > 128) continue;
    wave_nets.insert(n);
  }
}

float queryUnclampedSetupWns(const ieco::TimingView& timing, float clamped_wns_s) {
  if (clamped_wns_s < 0.0f) return clamped_wns_s;
  const auto ends = timing.findPathEnds(ieco::CornerMode::kLate, 1);
  if (!ends.empty() && std::isfinite(ends.front().slack_s)) {
    return ends.front().slack_s;
  }
  return clamped_wns_s;
}

uint32_t commitResizeWaveImpl(analysis::LocalConeEvaluator& eval,
                              std::span<const ArResizeItem> batch,
                              const AreaRecoveryOptions& opts, float stage_wns_floor_s,
                              float stage_r2r_wns_floor_s, float stage_tns_floor_s,
                              float stage_hold_floor_s, float vt_protect_floor_s,
                              bool check_hold, uint32_t& split_budget,
                              uint32_t pinpoint_retries) {
  if (batch.empty()) return 0;
  auto& design = eval.design();
  auto& timing = eval.timing();
  auto& rv = eval.routing();
  auto* abacus = (!opts.zero_displacement_only && eval.abacus() && eval.abacus()->active())
                     ? eval.abacus()
                     : nullptr;

  const auto before_det = timing.globalMetricsDetailed();
  const auto& before_m = before_det.metrics;
  const float before_raw_hold =
      std::isfinite(before_det.raw_hold_wns) ? before_det.raw_hold_wns : before_m.hold_wns;
  const bool check_raw_wns = (before_m.setup_wns >= 0.0f || stage_wns_floor_s >= 0.0f);
  const float before_raw_wns =
      check_raw_wns ? queryUnclampedSetupWns(timing, before_m.setup_wns) : before_m.setup_wns;
  const float before_r2r_wns = detail::computeRawReg2RegSetupWns(design, timing);
  const bool check_r2r_wns =
      std::isfinite(before_r2r_wns) && std::isfinite(stage_r2r_wns_floor_s);
  const float hold_floor =
      std::max(stage_hold_floor_s,
               detail::computeAreaRecoveryHoldFloor(before_raw_hold, opts.hold_margin_s)) -
      1.5e-12f;
  const int64_t row_h = std::max<int64_t>(1, design.rowHeightDbu());
  const int64_t max_disp_limit = rv.isAttached() ? (row_h * 10) : (row_h * 16);
  const int64_t small_disp_thresh = static_cast<int64_t>(std::max(1, design.siteWidthDbu())) * 2;

  std::unordered_map<ieco::NetId, analysis::SavedNetRc> orig_rcs;
  std::unordered_map<ieco::NetId, int64_t> orig_hpwls;
  std::unordered_map<ieco::PinId, ieco::PointDbu> orig_pin_locs;
  auto snapIncident = [&](ieco::InstId iid) {
    if (!design.isInstAlive(iid)) return;
    for (ieco::PinId p : design.instPins(iid)) {
      if (!design.isPinAlive(p)) continue;
      const ieco::NetId nid = design.pinNet(p);
      if (nid == ieco::kInvalidId || !design.isNetAlive(nid) || design.isClockNet(nid) ||
          timing.isClockNet(nid)) {
        continue;
      }
      if (design.pinDir(p) != ieco::PinDir::kOutput && design.netPins(nid).size() > 128) continue;
      if (orig_rcs.find(nid) == orig_rcs.end()) {
        orig_rcs.emplace(nid, eval.parasitics().snapshotNetRc(nid));
        orig_hpwls.emplace(nid, netHpwlDbu(design, nid));
        for (ieco::PinId np : design.netPins(nid)) {
          if (design.isPinAlive(np)) orig_pin_locs.try_emplace(np, design.pinLocation(np));
        }
      }
    }
  };

  std::unordered_set<ieco::NetId> cand_moved_nets;
  std::unordered_set<ieco::NetId> gr_dirty_nets;
  std::vector<ArResizeItem> applied;
  applied.reserve(batch.size());
  WaveDrvTracker drv_tracker;
  // Snapshot 100% pure pre-mutation baselines BEFORE any `replaceMaster` mutates Liberty
  // max_cap / max_slew limits or pin capacitances!
  for (const auto& item : batch) {
    if (!design.isInstAlive(item.inst) || design.isInstFixed(item.inst) ||
        design.isInstDontTouch(item.inst) || design.isInstProtected(item.inst)) {
      continue;
    }
    drv_tracker.captureInstConeBaseline(design, timing, item.inst, /*include_one_hop_ripple=*/true);
  }

  ieco::EcoTransaction wave_tx(design);
  if (abacus) abacus->beginTx();

  for (const auto& item : batch) {
    if (!design.isInstAlive(item.inst) || design.isInstFixed(item.inst) ||
        design.isInstDontTouch(item.inst) || design.isInstProtected(item.inst)) {
      continue;
    }
    const ieco::MasterId cur_m = design.instMaster(item.inst);
    if (item.target_master == cur_m) continue;
    const size_t edit_idx = applied.size();
    const auto cs = design.masterSize(cur_m);
    const auto ns = design.masterSize(item.target_master);
    if (abacus && ns.w != cs.w) {
      ieco::EcoTransaction itx(design);
      abacus->beginTx();
      bool ok = design.replaceMaster(item.inst, item.target_master);
      std::vector<ieco::InstId> moved;
      if (ok) {
        abacus->resizeCell(item.inst, ns.w);
        const auto pending = abacus->pendingInsts();
        std::unordered_map<ieco::InstId, ieco::PointDbu> pre_locs;
        for (ieco::InstId pi : pending) {
          if (design.isInstAlive(pi)) {
            pre_locs.emplace(pi, design.instLocation(pi));
            snapIncident(pi);
          }
        }
        abacus->applyPendingToDb(&moved);
        int64_t max_disp = 0;
        for (ieco::InstId mi : moved) {
          snapIncident(mi);
          auto it = pre_locs.find(mi);
          if (it != pre_locs.end() && design.isInstAlive(mi)) {
            const auto nl = design.instLocation(mi);
            max_disp = std::max(
                max_disp,
                std::abs(static_cast<int64_t>(nl.x) - static_cast<int64_t>(it->second.x)) +
                    std::abs(static_cast<int64_t>(nl.y) - static_cast<int64_t>(it->second.y)));
          }
        }
        if (!abacus->verifyTouchedSubrows() || max_disp > max_disp_limit) ok = false;
      }
      if (ok) {
        itx.commit();
        abacus->commitTx();
        drv_tracker.bindInstConeToEdit(design, timing, item.inst, edit_idx,
                                       /*include_one_hop_ripple=*/true);
        for (ieco::InstId mi : moved) {
          if (!design.isInstAlive(mi)) continue;
          if (mi != item.inst) {
            drv_tracker.bindInstConeToEdit(design, timing, mi, edit_idx,
                                           /*include_one_hop_ripple=*/false);
          }
          for (ieco::PinId p : design.instPins(mi)) {
            const ieco::NetId nid = design.pinNet(p);
            if (nid != ieco::kInvalidId && design.isNetAlive(nid) && !design.isClockNet(nid) &&
                !timing.isClockNet(nid)) {
              if (design.pinDir(p) == ieco::PinDir::kOutput || design.netPins(nid).size() <= 128) {
                cand_moved_nets.insert(nid);
              }
            }
          }
        }
        applied.push_back(item);
      } else {
        itx.rollback();
        abacus->rollbackTx();
      }
    } else {
      if (design.replaceMaster(item.inst, item.target_master)) {
        drv_tracker.bindInstConeToEdit(design, timing, item.inst, edit_idx,
                                       /*include_one_hop_ripple=*/true);
        applied.push_back(item);
      }
    }
  }

  if (applied.empty()) {
    wave_tx.rollback();
    if (abacus) abacus->rollbackTx();
    return 0;
  }

  std::vector<std::pair<ieco::PinId, int64_t>> moved_pin_disps;
  for (ieco::NetId nid : cand_moved_nets) {
    if (!design.isNetAlive(nid) || design.isClockNet(nid) || timing.isClockNet(nid)) continue;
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
        const int64_t cur_hpwl = netHpwlDbu(design, nid);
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

  timing.updateIncremental();
  const auto after_det = timing.globalMetricsDetailed();
  const auto& after_m = after_det.metrics;
  const float after_raw_hold =
      std::isfinite(after_det.raw_hold_wns) ? after_det.raw_hold_wns : after_m.hold_wns;
  const float wave_wns_tol = std::max(opts.wns_tolerance_s, 0.5e-12f);
  const float stage_wns_tol = std::max(opts.wns_tolerance_s * 2.0f, 1.5e-12f);
  const float wave_tns_tol = std::max(opts.tns_tolerance_s, 5e-12f);
  const float stage_tns_tol = std::max(opts.tns_tolerance_s * 2.0f, 10e-12f);
  const float after_raw_wns =
      check_raw_wns ? queryUnclampedSetupWns(timing, after_m.setup_wns) : after_m.setup_wns;
  const float after_r2r_wns =
      check_r2r_wns ? detail::computeRawReg2RegSetupWns(design, timing) : before_r2r_wns;
  const bool wns_ok = (after_m.setup_wns >= before_m.setup_wns - wave_wns_tol) &&
                      (after_m.setup_wns >= std::min(stage_wns_floor_s, 0.0f) - stage_wns_tol) &&
                      (!check_raw_wns ||
                       ((after_raw_wns >= before_raw_wns - wave_wns_tol) &&
                        (after_raw_wns >= stage_wns_floor_s - stage_wns_tol))) &&
                      (!check_r2r_wns ||
                       (std::isfinite(after_r2r_wns) &&
                        (after_r2r_wns >= before_r2r_wns - wave_wns_tol) &&
                        (after_r2r_wns >= stage_r2r_wns_floor_s - stage_wns_tol)));
  const bool tns_ok = (after_m.setup_tns >= before_m.setup_tns - wave_tns_tol) &&
                      (after_m.setup_tns >= stage_tns_floor_s - stage_tns_tol);
  const bool hold_sign_ok = (before_m.hold_wns < 0.0f)
                                ? (after_m.hold_wns >= before_m.hold_wns - 1.5e-12f)
                                : (after_m.hold_wns >= 0.0f);
  const bool hold_ok =
      !check_hold ||
      (hold_sign_ok &&
       (hold_floor <= 0.0f || !timing.hasDualCorner() || after_raw_hold >= hold_floor));
  bool vt_wave_ok = true;
  if (vt_protect_floor_s > 0.0f) {
    for (const auto& item : applied) {
      if (!item.is_vt_downgrade || !design.isInstAlive(item.inst)) continue;
      for (ieco::PinId p : design.instPins(item.inst)) {
        if (!design.isPinAlive(p)) continue;
        const float sl = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
        if (std::isfinite(sl) && sl < vt_protect_floor_s - stage_wns_tol) {
          vt_wave_ok = false;
          break;
        }
      }
      if (!vt_wave_ok) break;
    }
  }
  const auto drv_analysis = drv_tracker.analyzeCulprits(design, timing, /*existing_ratio_tol=*/1e-5f);
  const bool drv_ok = drv_analysis.culprits.empty();

  if (wns_ok && tns_ok && hold_ok && drv_ok && vt_wave_ok) {
    wave_tx.commit();
    if (abacus) abacus->commitTx();
    if (rv.isAttached()) {
      for (ieco::NetId nid : gr_dirty_nets) {
        if (design.isNetAlive(nid)) rv.markDirtyNet(nid);
      }
    }
    return static_cast<uint32_t>(applied.size());
  }

  wave_tx.rollback();
  if (abacus) abacus->rollbackTx();
  for (const auto& [nid, snap] : orig_rcs) {
    if (design.isNetAlive(nid)) {
      eval.parasitics().restoreNetRc(snap);
      timing.markDirtyNet(nid);
    }
  }
  timing.updateIncremental();

  if (!drv_analysis.culprits.empty() && drv_analysis.culprits.size() < applied.size() &&
      pinpoint_retries > 0u) {
    std::vector<ArResizeItem> filtered;
    filtered.reserve(applied.size() - drv_analysis.culprits.size());
    for (size_t i = 0; i < applied.size(); ++i) {
      if (drv_analysis.culprits.count(i) == 0) filtered.push_back(applied[i]);
    }
    return commitResizeWaveImpl(eval, filtered, opts, stage_wns_floor_s, stage_r2r_wns_floor_s,
                                stage_tns_floor_s, stage_hold_floor_s, vt_protect_floor_s,
                                check_hold, split_budget, pinpoint_retries - 1u);
  }

  if (!drv_ok && drv_analysis.sole_culprits.size() >= applied.size()) return 0;

  std::vector<ArResizeItem> splittable;
  std::span<const ArResizeItem> split_src = applied;
  if (!drv_ok && !drv_analysis.sole_culprits.empty() &&
      drv_analysis.sole_culprits.size() < applied.size()) {
    splittable.reserve(applied.size() - drv_analysis.sole_culprits.size());
    for (size_t i = 0; i < applied.size(); ++i) {
      if (drv_analysis.sole_culprits.count(i) == 0) splittable.push_back(applied[i]);
    }
    split_src = splittable;
  }

  if (split_src.size() <= 1 || split_budget == 0u) return 0;
  --split_budget;
  const size_t mid = split_src.size() / 2;
  const uint32_t left_c = commitResizeWaveImpl(eval, split_src.subspan(0, mid), opts,
                                               stage_wns_floor_s, stage_r2r_wns_floor_s,
                                               stage_tns_floor_s, stage_hold_floor_s,
                                               vt_protect_floor_s, check_hold, split_budget, 1u);
  const uint32_t right_c = commitResizeWaveImpl(eval, split_src.subspan(mid), opts,
                                                stage_wns_floor_s, stage_r2r_wns_floor_s,
                                                stage_tns_floor_s, stage_hold_floor_s,
                                                vt_protect_floor_s, check_hold, split_budget, 1u);
  return left_c + right_c;
}

uint32_t commitResizeWave(analysis::LocalConeEvaluator& eval,
                          std::span<const ArResizeItem> batch,
                          const AreaRecoveryOptions& opts, float stage_wns_floor_s,
                          float stage_r2r_wns_floor_s, float stage_tns_floor_s,
                          float stage_hold_floor_s, float vt_protect_floor_s, bool check_hold) {
  uint32_t split_budget = 8u;
  return commitResizeWaveImpl(eval, batch, opts, stage_wns_floor_s, stage_r2r_wns_floor_s,
                              stage_tns_floor_s, stage_hold_floor_s, vt_protect_floor_s,
                              check_hold, split_budget, /*pinpoint_retries=*/2u);
}

uint32_t commitDeleteBufferWaveImpl(analysis::LocalConeEvaluator& eval,
                                    std::span<const ArDelBufItem> batch,
                                    const AreaRecoveryOptions& opts, float stage_wns_floor_s,
                                    float stage_r2r_wns_floor_s, float stage_tns_floor_s,
                                    float stage_hold_floor_s, bool check_hold,
                                    uint32_t& split_budget, uint32_t pinpoint_retries) {
  if (batch.empty()) return 0;
  auto& design = eval.design();
  auto& timing = eval.timing();
  auto& rv = eval.routing();
  auto* abacus = (eval.abacus() && eval.abacus()->active()) ? eval.abacus() : nullptr;

  const auto before_det = timing.globalMetricsDetailed();
  const auto& before_m = before_det.metrics;
  const float before_raw_hold =
      std::isfinite(before_det.raw_hold_wns) ? before_det.raw_hold_wns : before_m.hold_wns;
  const bool check_raw_wns = (before_m.setup_wns >= 0.0f || stage_wns_floor_s >= 0.0f);
  const float before_raw_wns =
      check_raw_wns ? queryUnclampedSetupWns(timing, before_m.setup_wns) : before_m.setup_wns;
  const float before_r2r_wns = detail::computeRawReg2RegSetupWns(design, timing);
  const bool check_r2r_wns =
      std::isfinite(before_r2r_wns) && std::isfinite(stage_r2r_wns_floor_s);
  const float hold_floor =
      std::max(stage_hold_floor_s,
               detail::computeAreaRecoveryHoldFloor(before_raw_hold, opts.hold_margin_s)) -
      1.5e-12f;

  std::unordered_map<ieco::NetId, analysis::SavedNetRc> orig_rcs;
  std::unordered_map<ieco::NetId, NetDrvState> pre_net_drv;
  auto snapshotBufNet = [&](ieco::NetId nid) {
    if (nid == ieco::kInvalidId || !design.isNetAlive(nid)) return;
    if (orig_rcs.find(nid) == orig_rcs.end()) {
      orig_rcs.emplace(nid, eval.parasitics().snapshotNetRc(nid));
    }
    if (pre_net_drv.find(nid) == pre_net_drv.end()) {
      pre_net_drv.emplace(nid, measureNetDrv(design, timing, nid));
    }
  };
  for (const auto& item : batch) {
    snapshotBufNet(item.in_net);
    snapshotBufNet(item.out_net);
    if (design.isInstAlive(item.inst)) {
      for (ieco::PinId p : design.instPins(item.inst)) {
        if (design.isPinAlive(p)) snapshotBufNet(design.pinNet(p));
      }
    }
  }

  ieco::EcoTransaction wave_tx(design);
  if (abacus) abacus->beginTx();
  std::vector<ArDelBufItem> applied;
  std::vector<std::pair<ieco::NetId, ieco::NetId>> applied_live_nets;
  std::unordered_map<ieco::NetId, ieco::NetId> merged_into;
  applied.reserve(batch.size());
  applied_live_nets.reserve(batch.size());
  for (const auto& item : batch) {
    if (!design.isInstAlive(item.inst) || design.isInstFixed(item.inst) ||
        design.isInstDontTouch(item.inst) || design.isInstProtected(item.inst)) {
      continue;
    }
    ieco::NetId live_in = item.in_net;
    ieco::NetId live_out = item.out_net;
    for (ieco::PinId p : design.instPins(item.inst)) {
      if (!design.isPinAlive(p)) continue;
      if (design.pinDir(p) == ieco::PinDir::kInput) live_in = design.pinNet(p);
      else if (design.pinDir(p) == ieco::PinDir::kOutput) live_out = design.pinNet(p);
    }
    if (!design.removeBuffer(item.inst)) continue;
    if (abacus) abacus->removeCell(item.inst);
    if (live_in != ieco::kInvalidId && live_out != ieco::kInvalidId && live_in != live_out) {
      if (design.isNetAlive(live_in) && !design.isNetAlive(live_out)) {
        merged_into[live_out] = live_in;
      } else if (design.isNetAlive(live_out) && !design.isNetAlive(live_in)) {
        merged_into[live_in] = live_out;
      }
    }
    applied.push_back(item);
    applied_live_nets.emplace_back(live_in, live_out);
  }
  if (applied.empty()) {
    wave_tx.rollback();
    if (abacus) abacus->rollbackTx();
    return 0;
  }

  auto resolveSurvivingNet = [&](ieco::NetId nid) {
    for (int hop = 0; hop < 64 && nid != ieco::kInvalidId && !design.isNetAlive(nid); ++hop) {
      auto it = merged_into.find(nid);
      if (it == merged_into.end() || it->second == nid) break;
      nid = it->second;
    }
    return nid;
  };

  std::unordered_map<ieco::NetId, std::vector<size_t>> surv_owners;
  std::unordered_map<ieco::NetId, std::unordered_set<ieco::NetId>> surv_constituents;
  for (size_t i = 0; i < applied.size(); ++i) {
    const auto [lin, lout] = applied_live_nets[i];
    ieco::NetId surv = resolveSurvivingNet(lin);
    if (surv == ieco::kInvalidId || !design.isNetAlive(surv)) surv = resolveSurvivingNet(lout);
    if (surv == ieco::kInvalidId || !design.isNetAlive(surv)) continue;
    surv_owners[surv].push_back(i);
    if (lin != ieco::kInvalidId) surv_constituents[surv].insert(lin);
    if (lout != ieco::kInvalidId) surv_constituents[surv].insert(lout);
    surv_constituents[surv].insert(surv);
  }

  for (const auto& [surv, _] : surv_owners) {
    eval.parasitics().estimateNetPlacementRc(surv, /*apply_spef_scale=*/true);
    timing.markDirtyNet(surv);
  }
  timing.updateIncremental();
  const auto after_det = timing.globalMetricsDetailed();
  const auto& after_m = after_det.metrics;
  const float after_raw_hold =
      std::isfinite(after_det.raw_hold_wns) ? after_det.raw_hold_wns : after_m.hold_wns;
  const float wave_wns_tol = std::max(opts.wns_tolerance_s, 0.5e-12f);
  const float stage_wns_tol = std::max(opts.wns_tolerance_s * 2.0f, 1.5e-12f);
  const float wave_tns_tol = std::max(opts.tns_tolerance_s, 5e-12f);
  const float stage_tns_tol = std::max(opts.tns_tolerance_s * 2.0f, 10e-12f);
  const float after_raw_wns =
      check_raw_wns ? queryUnclampedSetupWns(timing, after_m.setup_wns) : after_m.setup_wns;
  const float after_r2r_wns =
      check_r2r_wns ? detail::computeRawReg2RegSetupWns(design, timing) : before_r2r_wns;
  const bool wns_ok = (after_m.setup_wns >= before_m.setup_wns - wave_wns_tol) &&
                      (after_m.setup_wns >= std::min(stage_wns_floor_s, 0.0f) - stage_wns_tol) &&
                      (!check_raw_wns ||
                       ((after_raw_wns >= before_raw_wns - wave_wns_tol) &&
                        (after_raw_wns >= stage_wns_floor_s - stage_wns_tol))) &&
                      (!check_r2r_wns ||
                       (std::isfinite(after_r2r_wns) &&
                        (after_r2r_wns >= before_r2r_wns - wave_wns_tol) &&
                        (after_r2r_wns >= stage_r2r_wns_floor_s - stage_wns_tol)));
  const bool tns_ok = (after_m.setup_tns >= before_m.setup_tns - wave_tns_tol) &&
                      (after_m.setup_tns >= stage_tns_floor_s - stage_tns_tol);
  const bool hold_sign_ok = (before_m.hold_wns < 0.0f)
                                ? (after_m.hold_wns >= before_m.hold_wns - 1.5e-12f)
                                : (after_m.hold_wns >= 0.0f);
  const bool hold_ok =
      !check_hold ||
      (hold_sign_ok &&
       (hold_floor <= 0.0f || !timing.hasDualCorner() || after_raw_hold >= hold_floor));
  const float p3_cushion = std::min(opts.drv_cushion, 0.65f);
  std::unordered_set<size_t> drv_culprits;
  std::unordered_set<size_t> sole_culprits;
  for (const auto& [surv, owners] : surv_owners) {
    uint32_t pre_slew_vios = 0;
    uint32_t pre_cap_vios = 0;
    float pre_worst_slew_r = 0.0f;
    float pre_worst_cap_r = 0.0f;
    for (ieco::NetId cn : surv_constituents[surv]) {
      auto it = pre_net_drv.find(cn);
      if (it != pre_net_drv.end()) {
        pre_slew_vios += it->second.slew_vios;
        pre_cap_vios += it->second.cap_vios;
        pre_worst_slew_r = std::max(pre_worst_slew_r, it->second.worst_slew_ratio);
        pre_worst_cap_r = std::max(pre_worst_cap_r, it->second.worst_cap_ratio);
      }
    }
    const NetDrvState after_d = measureNetDrv(design, timing, surv);
    const bool risk_ok =
        after_d.cap_vios <= pre_cap_vios && after_d.slew_vios <= pre_slew_vios &&
        after_d.worst_slew_ratio <= p3_cushion && after_d.worst_cap_ratio <= p3_cushion &&
        detail::areaRecoveryDrvRiskNonWorsening(pre_slew_vios + pre_cap_vios,
                                                after_d.slew_vios + after_d.cap_vios,
                                                pre_worst_slew_r, after_d.worst_slew_ratio,
                                                pre_worst_cap_r, after_d.worst_cap_ratio,
                                                p3_cushion);
    if (!risk_ok) {
      if (owners.size() == 1) sole_culprits.insert(owners.front());
      for (size_t idx : owners) drv_culprits.insert(idx);
    }
  }
  const bool drv_ok = drv_culprits.empty();

  if (wns_ok && tns_ok && hold_ok && drv_ok) {
    wave_tx.commit();
    if (abacus) abacus->commitTx();
    if (rv.isAttached()) {
      for (const auto& [surv, _] : surv_owners) {
        if (design.isNetAlive(surv)) rv.markDirtyNet(surv);
      }
    }
    return static_cast<uint32_t>(applied.size());
  }

  wave_tx.rollback();
  if (abacus) abacus->rollbackTx();
  for (const auto& [nid, snap] : orig_rcs) {
    if (design.isNetAlive(nid)) {
      eval.parasitics().restoreNetRc(snap);
      timing.markDirtyNet(nid);
    }
  }
  timing.updateIncremental();

  if (!drv_culprits.empty() && drv_culprits.size() < applied.size() && pinpoint_retries > 0u) {
    std::vector<ArDelBufItem> filtered;
    filtered.reserve(applied.size() - drv_culprits.size());
    for (size_t i = 0; i < applied.size(); ++i) {
      if (drv_culprits.count(i) == 0) filtered.push_back(applied[i]);
    }
    return commitDeleteBufferWaveImpl(eval, filtered, opts, stage_wns_floor_s,
                                      stage_r2r_wns_floor_s, stage_tns_floor_s, stage_hold_floor_s,
                                      check_hold, split_budget, pinpoint_retries - 1u);
  }

  if (!drv_ok && sole_culprits.size() >= applied.size()) return 0;

  std::vector<ArDelBufItem> splittable;
  std::span<const ArDelBufItem> split_src = applied;
  if (!drv_ok && !sole_culprits.empty() && sole_culprits.size() < applied.size()) {
    splittable.reserve(applied.size() - sole_culprits.size());
    for (size_t i = 0; i < applied.size(); ++i) {
      if (sole_culprits.count(i) == 0) splittable.push_back(applied[i]);
    }
    split_src = splittable;
  }

  if (split_src.size() <= 1 || split_budget == 0u) return 0;
  --split_budget;
  const size_t mid = split_src.size() / 2;
  const uint32_t left_c = commitDeleteBufferWaveImpl(eval, split_src.subspan(0, mid), opts,
                                                     stage_wns_floor_s, stage_r2r_wns_floor_s,
                                                     stage_tns_floor_s, stage_hold_floor_s,
                                                     check_hold, split_budget, 1u);
  const uint32_t right_c = commitDeleteBufferWaveImpl(eval, split_src.subspan(mid), opts,
                                                      stage_wns_floor_s, stage_r2r_wns_floor_s,
                                                      stage_tns_floor_s, stage_hold_floor_s,
                                                      check_hold, split_budget, 1u);
  return left_c + right_c;
}

uint32_t commitDeleteBufferWave(analysis::LocalConeEvaluator& eval,
                                std::span<const ArDelBufItem> batch,
                                const AreaRecoveryOptions& opts, float stage_wns_floor_s,
                                float stage_r2r_wns_floor_s, float stage_tns_floor_s,
                                float stage_hold_floor_s, bool check_hold) {
  uint32_t split_budget = 8u;
  return commitDeleteBufferWaveImpl(eval, batch, opts, stage_wns_floor_s, stage_r2r_wns_floor_s,
                                    stage_tns_floor_s, stage_hold_floor_s, check_hold, split_budget,
                                    /*pinpoint_retries=*/2u);
}

}  // namespace

std::vector<AreaDonor> enumerateAreaDonors(
    const ieco::DesignView& design,
    const ieco::TimingView& timing,
    const CellCandidates& candidates,
    const AreaDonorQuery& query) {
  std::vector<AreaDonor> donors;
  if (!design.isAttached() || !timing.isAttached() || query.max_donors == 0u) return donors;

  const auto gm = timing.globalMetrics();
  const float raw_clk_s = timing.primaryClockPeriod();
  const float eff_clk_s = (std::isfinite(raw_clk_s) && raw_clk_s > 0.0f) ? raw_clk_s : 0.0f;
  const float eff_fo4_s =
      (eff_clk_s > 0.0f) ? std::clamp(0.04f * eff_clk_s, 20e-12f, 80e-12f) : 35e-12f;
  const float raw_r2r_wns_s = detail::computeRawReg2RegSetupWns(design, timing);
  const bool setup_clean = (gm.setup_wns >= 0.0f);
  const float pos_slack_floor_s = detail::computeAreaRecoverySlackFloor(
      std::max(2.0f * eff_fo4_s, 60e-12f), 0.0f, setup_clean,
      setup_clean ? queryUnclampedSetupWns(timing, gm.setup_wns) : gm.setup_wns,
      eff_fo4_s, raw_r2r_wns_s);
  const bool has_pos_r2r = std::isfinite(raw_r2r_wns_s) && (raw_r2r_wns_s > 0.0f);
  const bool allow_wns_rel =
      query.allow_wns_relative_donors && std::isfinite(gm.setup_wns) &&
      (gm.setup_wns < -2.5f * eff_fo4_s);
  const float base_wns_rel_floor_s =
      gm.setup_wns + std::max(0.35f * std::abs(gm.setup_wns), 3.0f * eff_fo4_s);
  const float wns_rel_floor_s =
      has_pos_r2r ? std::max(base_wns_rel_floor_s, pos_slack_floor_s) : base_wns_rel_floor_s;
  const float vt_protect_floor_s =
      std::max(pos_slack_floor_s, std::max(6.0f * eff_fo4_s, 0.12f * eff_clk_s));
  const float hold_lock_s = std::max(query.hold_margin_s, 0.0f) + 2.0f * eff_fo4_s;
  const float design_slew_lim = timing.designMaxSlewLimit();
  const float drv_cushion = std::clamp(query.drv_cushion, 0.25f, 0.90f);
  const float cap_cushion = std::min(drv_cushion, 0.72f);
  const float buf_cushion = std::min(drv_cushion, 0.65f);

  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  const int32_t row_h = std::max(1, design.rowHeightDbu());
  const bool has_box = query.search_box.valid();

  auto isOnTouchedSubrow = [&](int32_t y) -> bool {
    for (int32_t ty : query.touched_row_ys) {
      if (std::abs(y - ty) <= row_h / 2) return true;
    }
    return false;
  };

  const uint32_t ni = design.numInstSlots();
  for (ieco::InstId id = 0; id < ni; ++id) {
    if (!design.isInstAlive(id) || design.isInstFixed(id) || design.isInstDontTouch(id) ||
        design.isInstProtected(id) || design.isInstSequential(id)) {
      continue;
    }
    if (query.excluded_insts && query.excluded_insts->count(id) > 0) continue;
    const auto loc = design.instLocation(id);
    if (has_box &&
        (loc.x < query.search_box.xl || loc.x > query.search_box.xh ||
         loc.y < query.search_box.yl || loc.y > query.search_box.yh)) {
      continue;
    }
    const ieco::MasterId mid = design.instMaster(id);
    if (!design.isMasterCore(mid) || design.isMasterFiller(mid) ||
        design.isMasterEndcap(mid) || design.isMasterWelltap(mid) ||
        timing.isMasterClockGating(mid) || timing.isMasterThreeState(mid)) {
      continue;
    }
    if (isClockNetworkCombInst(design, timing, id)) continue;
    if (analysis::isDelayCellName(design.masterName(mid))) continue;
    const auto* cur_ci = candidates.info(mid);
    if (!cur_ci || cur_ci->is_delay_cell || cur_ci->output_term.empty()) continue;

    ieco::PinId out_p = ieco::kInvalidId;
    ieco::PinId in_p_single = ieco::kInvalidId;
    ieco::PinId worst_in = ieco::kInvalidId;
    uint32_t out_cnt = 0u;
    uint32_t in_cnt = 0u;
    float worst_slew = 20e-12f;
    float min_late_slk = std::numeric_limits<float>::infinity();
    float min_early_slk = std::numeric_limits<float>::infinity();
    bool pins_ok = true;
    bool touches_protected_net = false;
    for (ieco::PinId p : design.instPins(id)) {
      if (!design.isPinAlive(p)) continue;
      const ieco::NetId pn = design.pinNet(p);
      if (pn == ieco::kInvalidId || !design.isNetAlive(pn) || design.isClockNet(pn) ||
          timing.isClockNet(pn) || design.isDontTouchNet(pn)) {
        pins_ok = false;
        break;
      }
      if (query.protected_nets && query.protected_nets->count(pn) > 0) {
        touches_protected_net = true;
      }
      const float ls = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
      if (std::isfinite(ls)) min_late_slk = std::min(min_late_slk, ls);
      if (query.check_hold) {
        const float es = timing.pinWorstSlack(p, ieco::CornerMode::kEarly);
        if (std::isfinite(es)) min_early_slk = std::min(min_early_slk, es);
      }
      if (design.pinDir(p) == ieco::PinDir::kOutput) {
        out_p = p;
        ++out_cnt;
      } else if (design.pinDir(p) == ieco::PinDir::kInput) {
        in_p_single = p;
        ++in_cnt;
        const float sr = timing.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        const float sf = timing.pinSlew(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
        const float sw = std::max(std::isfinite(sr) ? sr : 0.0f, std::isfinite(sf) ? sf : 0.0f);
        if (worst_in == ieco::kInvalidId || sw > worst_slew) {
          worst_in = p;
          worst_slew = std::max(10e-12f, sw);
        }
      }
    }
    if (!pins_ok || out_cnt != 1u || out_p == ieco::kInvalidId || worst_in == ieco::kInvalidId) {
      continue;
    }
    if (!std::isfinite(min_late_slk)) continue;
    const bool eligible_pos = (min_late_slk >= pos_slack_floor_s);
    const bool eligible_wns_rel = allow_wns_rel && (min_late_slk >= wns_rel_floor_s);
    if (!eligible_pos && !eligible_wns_rel) continue;

    const bool on_subrow = isOnTouchedSubrow(loc.y);
    const double dist_um =
        (std::abs(static_cast<double>(loc.x) - static_cast<double>(query.focal_pt.x)) +
         std::abs(static_cast<double>(loc.y) - static_cast<double>(query.focal_pt.y))) /
        dbu;
    const double subrow_boost = on_subrow ? 4.0 : 1.0;
    const auto orig_sz = design.masterSize(mid);
    const double orig_area_um2 = static_cast<double>(orig_sz.area()) * inv_dbu2;

    // Option 1: Structurally redundant non-inverting buffer removal (zero name-prefix filters!).
    const bool hold_safe_remove =
        !query.check_hold || (!std::isfinite(min_early_slk) || min_early_slk >= hold_lock_s);
    if (query.allow_buffer_removal && eligible_pos && hold_safe_remove && !touches_protected_net &&
        timing.isMasterBuffer(mid) && in_cnt == 1u && in_p_single != ieco::kInvalidId) {
      const ieco::NetId in_net = design.pinNet(in_p_single);
      const ieco::NetId out_net = design.pinNet(out_p);
      if (in_net != out_net && in_net != ieco::kInvalidId && out_net != ieco::kInvalidId) {
        const auto in_pins = design.netPins(in_net);
        const auto out_pins = design.netPins(out_net);
        bool has_io = false;
        for (ieco::PinId p : in_pins) {
          if (design.isPinAlive(p) && design.pinIsIoPort(p)) { has_io = true; break; }
        }
        if (!has_io) {
          for (ieco::PinId p : out_pins) {
            if (design.isPinAlive(p) && design.pinIsIoPort(p)) { has_io = true; break; }
          }
        }
        const size_t in_fo = in_pins.size() > 1 ? (in_pins.size() - 1) : 0;
        const size_t out_fo = out_pins.size() > 1 ? (out_pins.size() - 1) : 0;
        const size_t merged_fo = (in_fo > 0 ? (in_fo - 1) : 0) + out_fo;
        if (!has_io && out_fo == 1u && merged_fo <= 4u &&
            (netHpwlUm(design, in_net) + netHpwlUm(design, out_net) <= 60.0)) {
          const ieco::PinId up_drv = design.netDriverPin(in_net);
          const float up_max_cap =
              (up_drv != ieco::kInvalidId) ? timing.pinMaxCapLimit(up_drv) : 0.0f;
          const float merged_cap =
              std::max(0.0f, timing.netTotalCap(in_net, ieco::CornerMode::kLate)) +
              std::max(0.0f, timing.netTotalCap(out_net, ieco::CornerMode::kLate));
          if (detail::areaRecoveryDownsizeCapSafe(merged_cap, up_max_cap, buf_cushion)) {
            AreaDonor d;
            d.inst = id;
            d.kind = AreaDonorKind::kRedundantBufferRemove;
            d.replacement = ieco::kInvalidId;
            d.released_area_um2 = orig_area_um2;
            d.released_width_dbu = static_cast<int64_t>(orig_sz.w);
            d.row_y_dbu = loc.y;
            d.loc = loc;
            d.slack_s = min_late_slk;
            d.estimated_delay_inc_s = 0.0;
            d.on_touched_subrow = on_subrow;
            d.score = (subrow_boost * orig_area_um2) / (2e-12 * (1.0 + 0.05 * dist_um));
            donors.push_back(d);
            continue;
          }
        }
      }
    }

    // Option 2: Width-reducing downsize (same-VT preferred; VT downgrade only above vt_protect_floor_s).
    const ieco::NetId out_net = design.pinNet(out_p);
    const float load = timing.netTotalCap(out_net, ieco::CornerMode::kLate);
    if (!std::isfinite(load) || load <= 0.0f) continue;
    const std::string in_t(design.pinTermName(worst_in));
    const auto br = timing.predictCellArc(mid, in_t, cur_ci->output_term, load, worst_slew,
                                          ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const auto bf = timing.predictCellArc(mid, in_t, cur_ci->output_term, load, worst_slew,
                                          ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    if (!br.valid || !bf.valid) continue;
    const double base_d =
        std::max(static_cast<double>(br.delay_s), static_cast<double>(bf.delay_s));
    double max_d_inc = 5e-12;
    if (has_pos_r2r) {
      max_d_inc = std::max(
          5e-12, 0.50 * std::max(0.0, static_cast<double>(min_late_slk - raw_r2r_wns_s - eff_fo4_s)));
    } else if (eligible_pos) {
      max_d_inc = std::max(5e-12, 0.25 * std::max(0.0, static_cast<double>(min_late_slk)));
    } else {
      max_d_inc = std::max(
          5e-12, 0.35 * std::max(0.0, static_cast<double>(min_late_slk - wns_rel_floor_s)));
    }

    AreaDonor best_d;
    bool found = false;
    for (ieco::MasterId cand_m : candidates.downsizeCandidates(mid, /*same_width_only=*/false, 8u)) {
      if (cand_m == mid) continue;
      if (query.respect_dont_use && design.isDontUseMaster(cand_m)) continue;
      const auto cand_sz = design.masterSize(cand_m);
      if (cand_sz.h != orig_sz.h || cand_sz.w >= orig_sz.w) continue;
      const auto* cmi = candidates.info(cand_m);
      if (!cmi || cmi->is_delay_cell || cmi->output_term.empty()) continue;
      const bool vt_downgrade = (cmi->vt_rank < cur_ci->vt_rank);
      if (vt_downgrade && (!eligible_pos || min_late_slk < vt_protect_floor_s)) continue;
      const float mc_lim = timing.masterMaxCap(cand_m, cmi->output_term);
      if (!detail::areaRecoveryDownsizeCapSafe(load, mc_lim, cap_cushion)) continue;
      const auto pr = timing.predictCellArc(cand_m, in_t, cmi->output_term, load, worst_slew,
                                            ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const auto pf = timing.predictCellArc(cand_m, in_t, cmi->output_term, load, worst_slew,
                                            ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      if (!pr.valid || !pf.valid) continue;
      const double d_inc = std::max(
          0.0, std::max(static_cast<double>(pr.delay_s), static_cast<double>(pf.delay_s)) - base_d);
      if (d_inc > max_d_inc) continue;
      const float cslew = std::max(pr.slew_s, pf.slew_s);
      float slim = timing.masterMaxSlew(cand_m, cmi->output_term);
      if (std::isfinite(design_slew_lim) && design_slew_lim > 0.0f) {
        slim = (std::isfinite(slim) && slim > 0.0f) ? std::min(slim, design_slew_lim)
                                                    : design_slew_lim;
      }
      if (std::isfinite(slim) && slim > 0.0f && cslew > slim * drv_cushion) continue;

      const double cand_area_um2 = static_cast<double>(cand_sz.area()) * inv_dbu2;
      const double freed = orig_area_um2 - cand_area_um2;
      if (freed <= 1e-4) continue;
      const double kind_mult = vt_downgrade ? 0.85 : 1.15;
      const double sc =
          (subrow_boost * kind_mult * freed) / (std::max(1e-12, d_inc + 2e-12) * (1.0 + 0.05 * dist_um));
      if (!found || freed > best_d.released_area_um2 + 1e-6 ||
          (std::abs(freed - best_d.released_area_um2) <= 1e-6 && sc > best_d.score)) {
        best_d.inst = id;
        best_d.kind = vt_downgrade ? AreaDonorKind::kVtAndWidthDownsize
                                   : AreaDonorKind::kSameVtDownsize;
        best_d.replacement = cand_m;
        best_d.released_area_um2 = freed;
        best_d.released_width_dbu = static_cast<int64_t>(orig_sz.w) - static_cast<int64_t>(cand_sz.w);
        best_d.row_y_dbu = loc.y;
        best_d.loc = loc;
        best_d.slack_s = min_late_slk;
        best_d.estimated_delay_inc_s = d_inc;
        best_d.on_touched_subrow = on_subrow;
        best_d.score = sc;
        found = true;
      }
    }
    if (found) donors.push_back(best_d);
  }

  std::sort(donors.begin(), donors.end(), [](const AreaDonor& a, const AreaDonor& b) {
    if (a.on_touched_subrow != b.on_touched_subrow) return a.on_touched_subrow > b.on_touched_subrow;
    const double sa = std::isfinite(a.score) ? a.score : -1e30;
    const double sb = std::isfinite(b.score) ? b.score : -1e30;
    if (sa != sb) return sa > sb;
    return a.inst < b.inst;
  });
  if (donors.size() > query.max_donors) donors.resize(query.max_donors);
  return donors;
}

AreaRecoveryResult runAreaRecovery(analysis::LocalConeEvaluator& eval,
                                   const CellCandidates& candidates,
                                   const AreaRecoveryOptions& opts) {
  const auto t0 = std::chrono::steady_clock::now();
  AreaRecoveryResult res;
  auto& design = eval.design();
  auto& timing = eval.timing();

  res.area_before_um2 = computeTotalCellAreaUm2(design);
  timing.updateIncremental();
  const auto before_det = timing.globalMetricsDetailed();
  const auto& before_m = before_det.metrics;
  const float before_raw_hold_s =
      std::isfinite(before_det.raw_hold_wns) ? before_det.raw_hold_wns : before_m.hold_wns;
  res.wns_before_s = before_m.setup_wns;
  res.hold_wns_before_s = before_m.hold_wns;
  const bool setup_clean_ar = (before_m.setup_wns >= 0.0f);
  const float stage_wns_floor_s =
      setup_clean_ar ? queryUnclampedSetupWns(timing, before_m.setup_wns) : before_m.setup_wns;
  const float stage_tns_floor_s = before_m.setup_tns;
  const float stage_hold_floor_s =
      detail::computeAreaRecoveryHoldFloor(before_raw_hold_s, opts.hold_margin_s);
  const bool check_hold = timing.isPropagatedClock() && (opts.hold_margin_s > -0.5f);

  // Compute physical row/core utilization and clock period for dense-die anti-detour guards.
  double ar_phys_util = 0.0;
  if (eval.abacus() && eval.abacus()->active()) {
    ar_phys_util = eval.abacus()->averageSubrowUtilization();
  } else {
    ar_phys_util = analysis::computePlaceableUtilization(design);
  }
  const float raw_clk_s =
      (opts.clk_period_s > 0.0f) ? opts.clk_period_s : timing.primaryClockPeriod();
  const float eff_clk_period_s =
      (std::isfinite(raw_clk_s) && raw_clk_s > 0.0f) ? raw_clk_s : 0.0f;
  const double ar_live_ovf =
      eval.routing().isAttached() ? eval.routing().totalOverflow() : 0.0;
  const float eff_fo4_s =
      (opts.d_fo4_s > 0.0f && std::isfinite(opts.d_fo4_s))
          ? opts.d_fo4_s
          : ((eff_clk_period_s > 0.0f) ? std::clamp(0.04f * eff_clk_period_s, 20e-12f, 80e-12f)
                                       : 35e-12f);
  const bool failing_design =
      (design.aliveInstCount() >= 256u) && (before_m.setup_wns < -1.5f * eff_fo4_s);
  const bool sparse_failing_ar = failing_design && (ar_phys_util < 0.85) && (ar_live_ovf < 200.0);
  // Continuous physics-based VT protection & slack floor (no 300ps cliffs or blanket Pass-2
  // disables!): on failing designs, protect VT rank below max(6*FO4, 12% clk_period) so
  // Pass 2 trims bloated X3-X4 widths down to X1.5-X2 without ever downgrading LVT->HVT on
  // near-critical cones!
  // On already-passing (WNS >= 0) designs, skip Pass 1 (OverdriveTrim) so critical
  // positive-slack cushion gates (slack < eff_slack_floor_s) are never eroded!
  const bool eff_run_overdrive_trim = opts.run_overdrive_trim && !setup_clean_ar;
  const bool eff_run_positive_resize = opts.run_positive_resize;
  const bool eff_run_delete_buffer =
      opts.run_delete_buffer && !opts.zero_displacement_only && !sparse_failing_ar;
  const float raw_r2r_wns_s = detail::computeRawReg2RegSetupWns(design, timing);
  const float period_floor_s =
      (ar_phys_util >= 0.85 && eff_clk_period_s > 0.0f)
          ? std::min(3.5f * eff_fo4_s, 0.05f * eff_clk_period_s)
          : 0.0f;
  const float eff_slack_floor_s = detail::computeAreaRecoverySlackFloor(
      opts.slack_floor_s, period_floor_s, setup_clean_ar, stage_wns_floor_s, eff_fo4_s,
      raw_r2r_wns_s);
  const bool has_pos_r2r_fmax = std::isfinite(raw_r2r_wns_s) && (raw_r2r_wns_s > 0.0f);
  const float cold_vt_reserve_s = detail::computeAreaRecoveryColdVtReserveS(eff_clk_period_s);
  const float eff_protect_vt_s = std::max({
      failing_design
          ? std::max({opts.protect_vt_below_slack_s, 6.0f * eff_fo4_s,
                      (eff_clk_period_s > 0.0f) ? (0.12f * eff_clk_period_s) : 0.0f})
          : opts.protect_vt_below_slack_s,
      has_pos_r2r_fmax ? eff_slack_floor_s : 0.0f,
      cold_vt_reserve_s});
  // Continuous WNS-relative slack band for off-critical width trimming when global WNS is
  // deeply negative (e.g. under pessimistic GR RC): any cell well above the WNS tail
  // (`slack > WNS + max(0.35*|WNS|, 3*FO4)`) can shed oversized drive width at same VT
  // whenever global WNS, global TNS, hold, and DRV cushion all stay cleanly non-regressing.
  const bool use_wns_rel_trim =
      opts.enable_wns_relative_downsize && (before_m.setup_wns < -3.0f * eff_fo4_s);
  const float base_wns_rel_floor_s =
      before_m.setup_wns + std::max(0.35f * std::abs(before_m.setup_wns), 3.0f * eff_fo4_s);
  const float wns_rel_floor_s =
      has_pos_r2r_fmax ? std::max(base_wns_rel_floor_s, eff_slack_floor_s) : base_wns_rel_floor_s;

  uint32_t total_edits = 0;
  const uint32_t overdrive_cand_limit =
      (opts.max_overdrive_candidates > 0)
          ? opts.max_overdrive_candidates
          : std::clamp<uint32_t>(opts.max_edits, 512u, 1024u);
  const uint32_t downsize_cand_limit =
      (opts.max_downsize_candidates > 0)
          ? opts.max_downsize_candidates
          : std::clamp<uint32_t>(opts.max_edits * 2u, 512u, 1536u);
  const uint32_t buffer_cand_limit =
      (opts.max_buffer_candidates > 0)
          ? opts.max_buffer_candidates
          : std::clamp<uint32_t>(opts.max_edits, 256u, 1024u);
  const bool has_later_passes = eff_run_positive_resize || eff_run_delete_buffer;
  const uint32_t pass1_edit_limit =
      has_later_passes ? std::max<uint32_t>(1u, opts.max_edits / 2u) : opts.max_edits;
  const uint32_t pass2_edit_limit =
      eff_run_delete_buffer ? std::max<uint32_t>(1u, (opts.max_edits * 4u) / 5u)
                            : opts.max_edits;

  // Gather combinational instances sorted deterministically by (local density * area) descending.
  struct InstRank {
    ieco::InstId inst = ieco::kInvalidId;
    double score = 0.0;
    float worst_slack = 0.0f;
    double max_out_cap_f = 0.0;
    double eff_out_cap_f = 0.0;
  };
  std::vector<InstRank> insts;
  for (uint32_t id = 0; id < design.numInstSlots(); ++id) {
    if (!design.isInstAlive(id) || design.isInstFixed(id) || design.isInstDontTouch(id) ||
        design.isInstProtected(id) || design.isInstSequential(id)) {
      continue;
    }
    const ieco::MasterId mid = design.instMaster(id);
    if (!design.isMasterCore(mid) || design.isMasterFiller(mid) ||
        design.isMasterEndcap(mid) || design.isMasterWelltap(mid) ||
        timing.isMasterClockGating(mid)) {
      continue;
    }
    // NEVER downsize or delete clock-tree buffers (regular or ICG-downstream gated clocks)
    // OR hold delay buffers/cells (`hold_*` / `DLY*` / `DEL*`)!
    // Downsizing CTS/uskew buffers destroys clock skew, and speeding up hold buffers after
    // RepairHold re-opens closed hold violations.
    if (isClockNetworkCombInst(design, timing, id)) {
      continue;
    }
    const std::string_view iname = design.instName(id);
    if (iname.rfind("hold_buf", 0) == 0 || iname.rfind("hold_up_buf", 0) == 0 ||
        iname.rfind("hold_tr_buf", 0) == 0 ||
        analysis::isDelayCellName(design.masterName(mid))) {
      continue;
    }
    float min_sl = std::numeric_limits<float>::infinity();
    bool has_out_net = false;
    double max_hpwl = 0.0;
    double max_out_cap_f = 0.0;
    double eff_out_cap_f = 0.0;
    for (ieco::PinId p : design.instPins(id)) {
      const float sl = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
      if (std::isfinite(sl)) min_sl = std::min(min_sl, sl);
      if (design.pinDir(p) == ieco::PinDir::kOutput) {
        const ieco::NetId n = design.pinNet(p);
        if (n != ieco::kInvalidId && design.isNetAlive(n)) {
          has_out_net = true;
          max_hpwl = std::max(max_hpwl, netHpwlUm(design, n));
          const float nc = timing.netTotalCap(n, ieco::CornerMode::kLate);
          if (std::isfinite(nc) && nc > 0.0f) {
            max_out_cap_f = std::max(max_out_cap_f, static_cast<double>(nc));
            double adj_cap = static_cast<double>(nc);
            if (eval.routing().isAttached()) {
              const auto dloc = design.pinLocation(p);
              int32_t bx0 = dloc.x, bx1 = dloc.x, by0 = dloc.y, by1 = dloc.y;
              double pin_cap_sum = 0.0;
              for (ieco::PinId np : design.netPins(n)) {
                if (np == p || !design.isPinAlive(np)) continue;
                const auto pl = design.pinLocation(np);
                bx0 = std::min(bx0, pl.x);
                bx1 = std::max(bx1, pl.x);
                by0 = std::min(by0, pl.y);
                by1 = std::max(by1, pl.y);
                const float pc = timing.pinInputCap(np, ieco::CornerMode::kLate);
                if (std::isfinite(pc) && pc > 0.0f) pin_cap_sum += static_cast<double>(pc);
              }
              float max_ovf = eval.routing().congestionOverflowAt(dloc);
              max_ovf = std::max(max_ovf, eval.routing().congestionOverflowAt(
                                              {bx0 + (bx1 - bx0) / 2, by0 + (by1 - by0) / 2}));
              max_ovf = std::max(max_ovf, eval.routing().congestionOverflowAt({bx0, by0}));
              max_ovf = std::max(max_ovf, eval.routing().congestionOverflowAt({bx1, by1}));
              max_ovf = std::max(max_ovf, eval.routing().congestionOverflowAt({bx0, by1}));
              max_ovf = std::max(max_ovf, eval.routing().congestionOverflowAt({bx1, by0}));
              const double detour_mult = static_cast<double>(
                  detail::computeCongestionDetourCapMultiplier(
                      max_ovf, eval.parasitics().hasCapTableModel()));
              if (detour_mult > 1.001) {
                const double wire_cap = std::max(0.0, static_cast<double>(nc) - pin_cap_sum);
                adj_cap = pin_cap_sum + wire_cap * detour_mult;
              }
            }
            eff_out_cap_f = std::max(eff_out_cap_f, adj_cap);
          }
        }
      }
    }
    if (!has_out_net) continue;
    if (!std::isfinite(min_sl)) min_sl = 0.0f;
    if (max_hpwl > opts.max_resize_hpwl_um) continue;
    const auto sz = design.masterSize(mid);
    const double area = static_cast<double>(sz.w) * static_cast<double>(sz.h);
    const auto loc = design.instLocation(id);
    float dens = opts.field_port ? opts.field_port->localAreaPenaltyFactor(loc) : 1.0f;
    if (eval.routing().isAttached()) {
      const float loc_ovf = eval.routing().congestionOverflowAt(loc);
      if (loc_ovf > 0.5f) {
        dens *= (1.0f + 3.0f * std::min(loc_ovf, 8.0f));
      }
    }
    insts.push_back({id, area * static_cast<double>(dens), min_sl, max_out_cap_f, eff_out_cap_f});
  }
  std::sort(insts.begin(), insts.end(), [](const InstRank& a, const InstRank& b) {
    if (a.score != b.score) return a.score > b.score;
    return a.inst < b.inst;
  });

  // Pass 1: OverdriveTrim (wave-batched net-disjoint downsizes on near-critical paths).
  if (eff_run_overdrive_trim) {
    constexpr size_t kPass1Batch = 32;
    uint32_t tried = 0;
    uint32_t consec_misses = 0;
    std::unordered_set<ieco::InstId> wave_insts;
    std::unordered_set<ieco::NetId> wave_nets;
    std::vector<ArResizeItem> pending;
    pending.reserve(kPass1Batch);

    auto flushPass1 = [&]() {
      if (pending.empty()) return;
      const uint32_t c = commitResizeWave(eval, pending, opts, stage_wns_floor_s, raw_r2r_wns_s,
                                          stage_tns_floor_s, stage_hold_floor_s, eff_protect_vt_s,
                                          check_hold);
      res.overdrive_resized += c;
      total_edits += c;
      pending.clear();
      wave_insts.clear();
      wave_nets.clear();
    };

    for (const auto& ir : insts) {
      if (total_edits + pending.size() >= pass1_edit_limit || tried >= overdrive_cand_limit ||
          consec_misses >= 128u) {
        break;
      }
      if (ir.worst_slack >= eff_slack_floor_s || !design.isInstAlive(ir.inst)) continue;
      const ieco::MasterId cur_m = design.instMaster(ir.inst);
      const auto* cur_ci = candidates.info(cur_m);
      // Pre-filter: heavily loaded gates (>65% of max_cap) cannot gain 2-stage delay by downsizing.
      if (cur_ci && std::isfinite(cur_ci->max_cap_f) && cur_ci->max_cap_f > 0.0f &&
          ir.max_out_cap_f > 0.65 * static_cast<double>(cur_ci->max_cap_f)) {
        continue;
      }
      const auto downs = candidates.downsizeCandidates(cur_m, opts.zero_displacement_only, 4);
      if (downs.empty()) continue;
      if (!isDisjointInWave(design, timing, ir.inst, wave_insts, wave_nets)) {
        flushPass1();
        if (total_edits >= pass1_edit_limit) break;
      }
      ++tried;

      std::vector<ieco::PinId> watched;
      std::vector<ieco::NetId> local_nets;
      collectIncident(design, ir.inst, watched, local_nets);
      const auto base = eval.measureCone(watched, local_nets);

      bool accepted_this = false;
      uint32_t dm_tested = 0;
      for (ieco::MasterId dm : downs) {
        if (dm_tested >= 2u) break;
        // Port of ecc-sizer-refactor/area_recovery.cpp:1150:
        // OverdriveTrim operates on negative/near-critical slack gates to trim oversized
        // drive capacitance — NEVER downgrade VT (e.g. LVT -> HVT) on negative slack and
        // require genuine physical area reduction!
        bool is_vt_down = false;
        if (cur_ci) {
          const auto* dm_ci = candidates.info(dm);
          if (dm_ci) {
            is_vt_down = (dm_ci->vt_rank < cur_ci->vt_rank);
            if ((ir.worst_slack < 0.0f || ir.worst_slack < eff_protect_vt_s) && is_vt_down) {
              continue;
            }
            if (dm_ci->area_dbu2 >= cur_ci->area_dbu2 * 0.99) continue;
            if (!detail::areaRecoveryDownsizeCapSafe(ir.eff_out_cap_f, dm_ci->max_cap_f,
                                                     opts.drv_cushion)) {
              continue;
            }
          }
        }
        ++dm_tested;
        bool trial_accept = false;
        {
          analysis::LocalConeEvaluator::TrialScope trial(eval, {&ir.inst, 1}, local_nets);
          if (design.replaceMaster(ir.inst, dm)) {
            bool abacus_ok = true;
            if (!opts.zero_displacement_only && eval.abacus()) {
              eval.abacus()->resizeCell(ir.inst, design.masterSize(dm).w);
              abacus_ok = trial.flushAbacusMoves();
            }
            if (abacus_ok) {
              const auto after = trial.evaluateTrial(watched, local_nets);
              const float cone_hold_floor = detail::computeAreaRecoveryHoldFloor(
                  base.cone_worst_hold_slack, opts.hold_margin_s);
              const bool local_hold_ok =
                  !check_hold ||
                  !(std::isfinite(base.cone_worst_hold_slack) &&
                    std::isfinite(after.cone_worst_hold_slack)) ||
                  (after.cone_worst_hold_slack >= cone_hold_floor - 1e-12f &&
                   (base.cone_worst_hold_slack < 0.0f || after.cone_worst_hold_slack >= 0.0f));
              const bool hold_ok =
                  !check_hold ||
                  (local_hold_ok &&
                   (base.global_hold_wns < 0.0f
                        ? (after.global_hold_wns >= base.global_hold_wns - 1e-12f)
                        : (after.global_hold_wns >= 0.0f)));
              const bool vt_slack_ok = !is_vt_down || (eff_protect_vt_s <= 0.0f) ||
                                       (after.cone_worst_slack >= eff_protect_vt_s);
              const bool p1_risk_ok = detail::areaRecoveryDrvRiskNonWorsening(
                  base.totalLocalDrv(), after.totalLocalDrv(), base.worst_slew_ratio,
                  after.worst_slew_ratio, base.worst_cap_ratio, after.worst_cap_ratio,
                  opts.drv_cushion);
              const bool overdrive_gain =
                  p1_risk_ok &&
                  after.cone_worst_slack > base.cone_worst_slack + 2e-12f &&
                  after.cone_tns >= base.cone_tns - 1e-12f &&
                  after.global_wns >= base.global_wns - opts.wns_tolerance_s;
              const bool wns_rel_trim_ok =
                  use_wns_rel_trim && (ir.worst_slack >= wns_rel_floor_s) &&
                  after.totalLocalDrv() == 0 &&
                  after.worst_slew_ratio <= opts.drv_cushion &&
                  after.worst_cap_ratio <= opts.drv_cushion &&
                  after.cone_worst_slack >= wns_rel_floor_s &&
                  after.global_wns >= base.global_wns - opts.wns_tolerance_s &&
                  after.global_tns >= base.global_tns - opts.tns_tolerance_s;
              trial_accept = hold_ok && vt_slack_ok && (overdrive_gain || wns_rel_trim_ok);
            }
          }
        }
        // Destroy speculative TrialScope before mutating wave state or flushing the batch
        // so commitResizeWave does not nest inside a probe transaction that rolls back!
        if (trial_accept) {
          pending.push_back({ir.inst, dm, is_vt_down});
          lockInWave(design, timing, ir.inst, wave_insts, wave_nets);
          accepted_this = true;
          if (pending.size() >= kPass1Batch) flushPass1();
          break;
        }
      }
      if (accepted_this) consec_misses = 0;
      else ++consec_misses;
    }
    flushPass1();
  }

  // Pass 2: Positive-slack AreaDownsize + VT leakage recovery (wave-batched 64 net-disjoint gates
  // per OpenSTA refresh — 50x fewer full STA updates while keeping identical per-gate guards!).
  if (eff_run_positive_resize) {
    constexpr size_t kPass2Batch = 64;
    uint32_t tried = 0;
    uint32_t consec_misses = 0;
    std::unordered_set<ieco::InstId> wave_insts;
    std::unordered_set<ieco::NetId> wave_nets;
    std::vector<ArResizeItem> pending;
    pending.reserve(kPass2Batch);

    auto flushPass2 = [&]() {
      if (pending.empty()) return;
      const uint32_t c = commitResizeWave(eval, pending, opts, stage_wns_floor_s, raw_r2r_wns_s,
                                          stage_tns_floor_s, stage_hold_floor_s, eff_protect_vt_s,
                                          check_hold);
      res.area_resized += c;
      total_edits += c;
      pending.clear();
      wave_insts.clear();
      wave_nets.clear();
    };

    for (const auto& ir : insts) {
      if (total_edits + pending.size() >= pass2_edit_limit || tried >= downsize_cand_limit ||
          consec_misses >= 192u) {
        break;
      }
      if (ir.worst_slack < eff_slack_floor_s || !design.isInstAlive(ir.inst) ||
          design.isInstFixed(ir.inst) || design.isInstDontTouch(ir.inst) ||
          design.isInstProtected(ir.inst)) {
        continue;
      }
      const ieco::MasterId cur_m = design.instMaster(ir.inst);
      const auto* cur_ci = candidates.info(cur_m);
      const auto downs = candidates.downsizeCandidates(cur_m, opts.zero_displacement_only, 3);
      if (downs.empty()) continue;
      if (!isDisjointInWave(design, timing, ir.inst, wave_insts, wave_nets)) {
        flushPass2();
        if (total_edits >= pass2_edit_limit) break;
      }
      ++tried;

      std::vector<ieco::PinId> watched;
      std::vector<ieco::NetId> local_nets;
      collectIncident(design, ir.inst, watched, local_nets);
      const auto base = eval.measureCone(watched, local_nets);

      bool accepted_this = false;
      uint32_t dm_tested = 0;
      for (ieco::MasterId dm : downs) {
        if (dm_tested >= 2u) break;
        const auto* dm_ci = candidates.info(dm);
        if (dm_ci && !detail::areaRecoveryDownsizeCapSafe(ir.eff_out_cap_f, dm_ci->max_cap_f,
                                                          opts.drv_cushion)) {
          continue;
        }
        const bool is_vt_down = (cur_ci && dm_ci && dm_ci->vt_rank < cur_ci->vt_rank);
        if (eff_protect_vt_s > 0.0f && ir.worst_slack < eff_protect_vt_s && is_vt_down) {
          continue;
        }
        // Anti-detour weak-driver guard: uses congestion-detour-adjusted eff_out_cap_f and retains
        // GR->DR jog/wirelength uncertainty (1.35x with CapTable3DModel vs 1.60x raw LEF).
        const double rc_detour_factor = eval.parasitics().hasCapTableModel() ? 1.35 : 1.60;
        if (eff_clk_period_s > 0.0f &&
            ir.worst_slack < 0.25f * eff_clk_period_s && cur_ci && dm_ci) {
          if (cur_ci->drive_res_ohm > 0.0f &&
              dm_ci->drive_res_ohm > 1.5f * cur_ci->drive_res_ohm &&
              static_cast<double>(dm_ci->drive_res_ohm) * (rc_detour_factor * ir.eff_out_cap_f) >
                  0.08 * static_cast<double>(eff_clk_period_s)) {
            continue;
          }
        }
        ++dm_tested;
        bool trial_accept = false;
        {
          analysis::LocalConeEvaluator::TrialScope trial(eval, {&ir.inst, 1}, local_nets);
          if (design.replaceMaster(ir.inst, dm)) {
            bool abacus_ok = true;
            if (!opts.zero_displacement_only && eval.abacus()) {
              eval.abacus()->resizeCell(ir.inst, design.masterSize(dm).w);
              abacus_ok = trial.flushAbacusMoves();
            }
            if (abacus_ok) {
              const auto after = trial.evaluateTrial(watched, local_nets);
              // Shared electrical-risk non-worsening invariant: clean cones must stay within
              // drv_cushion; already-marginal cones must NEVER worsen beyond baseline ratio!
              const bool drv_ok = detail::areaRecoveryDrvRiskNonWorsening(
                  base.totalLocalDrv(), after.totalLocalDrv(), base.worst_slew_ratio,
                  after.worst_slew_ratio, base.worst_cap_ratio, after.worst_cap_ratio,
                  opts.drv_cushion);
              const bool vt_slack_ok = !is_vt_down || (eff_protect_vt_s <= 0.0f) ||
                                       (after.cone_worst_slack >= eff_protect_vt_s);
              const bool slack_ok = after.cone_worst_slack >= eff_slack_floor_s &&
                                    vt_slack_ok &&
                                    after.global_wns >= base.global_wns - opts.wns_tolerance_s &&
                                    after.global_tns >= base.global_tns - opts.tns_tolerance_s;
              const float cone_hold_floor = detail::computeAreaRecoveryHoldFloor(
                  base.cone_worst_hold_slack, opts.hold_margin_s);
              const bool local_hold_ok =
                  !check_hold ||
                  !(std::isfinite(base.cone_worst_hold_slack) &&
                    std::isfinite(after.cone_worst_hold_slack)) ||
                  (after.cone_worst_hold_slack >= cone_hold_floor - 1e-12f &&
                   (base.cone_worst_hold_slack < 0.0f || after.cone_worst_hold_slack >= 0.0f));
              const bool hold_ok =
                  !check_hold ||
                  (local_hold_ok &&
                   (base.global_hold_wns < 0.0f
                        ? (after.global_hold_wns >= base.global_hold_wns - 1e-12f)
                        : (after.global_hold_wns >= 0.0f)));
              trial_accept = drv_ok && slack_ok && hold_ok;
            }
          }
        }
        // Destroy speculative TrialScope before lockInWave / flushPass2!
        if (trial_accept) {
          pending.push_back({ir.inst, dm, is_vt_down});
          lockInWave(design, timing, ir.inst, wave_insts, wave_nets);
          accepted_this = true;
          if (pending.size() >= kPass2Batch) flushPass2();
          break;
        }
      }
      if (accepted_this) consec_misses = 0;
      else ++consec_misses;
    }
    flushPass2();
  }

  // Pass 3: Positive-slack redundant buffer pruning (wave-batched 32 net-disjoint buffers per
  // OpenSTA refresh, using fast structural local trial evaluation during probing!).
  if (eff_run_delete_buffer) {
    constexpr size_t kPass3Batch = 32;
    uint32_t tried = 0;
    std::unordered_set<ieco::InstId> wave_insts;
    std::unordered_set<ieco::NetId> wave_nets;
    std::vector<ArDelBufItem> pending;
    pending.reserve(kPass3Batch);

    auto flushPass3 = [&]() {
      if (pending.empty()) return;
      const uint32_t c = commitDeleteBufferWave(eval, pending, opts, stage_wns_floor_s,
                                                raw_r2r_wns_s, stage_tns_floor_s,
                                                stage_hold_floor_s, check_hold);
      res.deleted_buffers += c;
      total_edits += c;
      pending.clear();
      wave_insts.clear();
      wave_nets.clear();
    };

    for (const auto& ir : insts) {
      if (total_edits + pending.size() >= opts.max_edits || tried >= buffer_cand_limit) break;
      if (ir.worst_slack < eff_slack_floor_s || !design.isInstAlive(ir.inst) ||
          design.isInstFixed(ir.inst) || design.isInstDontTouch(ir.inst) ||
          design.isInstProtected(ir.inst)) {
        continue;
      }
      const ieco::MasterId mid = design.instMaster(ir.inst);
      if (!timing.isMasterBuffer(mid)) continue;
      // Structural Liberty/timing/hold eligibility (no rd_buf/vg_buf/midhfn/hfn_ prefix skips!):
      // protect delay cells and any buffer sitting on a tight early-hold path.
      if (analysis::isDelayCellName(design.masterName(mid))) {
        continue;
      }
      if (check_hold) {
        const float hold_protect = std::max(opts.hold_margin_s, 0.0f) + 2.0f * eff_fo4_s;
        bool hold_tight = false;
        for (ieco::PinId p : design.instPins(ir.inst)) {
          if (!design.isPinAlive(p)) continue;
          const float es = timing.pinWorstSlack(p, ieco::CornerMode::kEarly);
          if (std::isfinite(es) && es < hold_protect) {
            hold_tight = true;
            break;
          }
        }
        if (hold_tight) continue;
      }

      ieco::NetId in_net = ieco::kInvalidId;
      ieco::NetId out_net = ieco::kInvalidId;
      for (ieco::PinId p : design.instPins(ir.inst)) {
        if (design.pinDir(p) == ieco::PinDir::kInput) in_net = design.pinNet(p);
        else if (design.pinDir(p) == ieco::PinDir::kOutput) out_net = design.pinNet(p);
      }
      if (in_net == ieco::kInvalidId || out_net == ieco::kInvalidId || in_net == out_net ||
          design.isClockNet(in_net) || timing.isClockNet(in_net) ||
          design.isClockNet(out_net) || timing.isClockNet(out_net) ||
          design.isDontTouchNet(in_net) || design.isDontTouchNet(out_net)) {
        continue;
      }
      const auto in_pins = design.netPins(in_net);
      const auto out_pins = design.netPins(out_net);
      bool has_io_pin = false;
      for (ieco::PinId p : in_pins) {
        if (design.isPinAlive(p) && design.pinIsIoPort(p)) {
          has_io_pin = true;
          break;
        }
      }
      if (!has_io_pin) {
        for (ieco::PinId p : out_pins) {
          if (design.isPinAlive(p) && design.pinIsIoPort(p)) {
            has_io_pin = true;
            break;
          }
        }
      }
      if (has_io_pin) continue;
      const size_t in_fo = in_pins.size() > 1 ? (in_pins.size() - 1) : 0;
      const size_t out_fo = out_pins.size() > 1 ? (out_pins.size() - 1) : 0;
      const size_t merged_fo = (in_fo > 0 ? (in_fo - 1) : 0) + out_fo;
      if (eval.routing().isAttached()) {
        if (out_fo > 1 || merged_fo > 4) continue;
      } else {
        if (out_fo > 3 || (out_fo > 1 && merged_fo > 8)) continue;
      }
      if (netHpwlUm(design, in_net) + netHpwlUm(design, out_net) > opts.max_unbuffer_hpwl_um) {
        continue;
      }
      if (wave_insts.count(ir.inst) > 0 || wave_nets.count(in_net) > 0 ||
          wave_nets.count(out_net) > 0) {
        flushPass3();
        if (total_edits >= opts.max_edits) break;
      }
      ++tried;

      std::vector<ieco::PinId> watched;
      for (ieco::PinId p : in_pins) {
        if (design.pinInst(p) != ir.inst) watched.push_back(p);
      }
      for (ieco::PinId p : out_pins) {
        if (design.pinInst(p) != ir.inst) watched.push_back(p);
      }
      std::vector<ieco::NetId> orig_nets{in_net, out_net};
      const auto base = eval.routing().isAttached()
                            ? eval.measureSteinerBaseline({&ir.inst, 1}, watched, orig_nets)
                            : eval.measureCone(watched, orig_nets);

      bool trial_accept = false;
      {
        analysis::LocalConeEvaluator::TrialScope trial(eval, {&ir.inst, 1}, orig_nets);
        if (design.removeBuffer(ir.inst)) {
          if (eval.abacus()) eval.abacus()->removeCell(ir.inst);
          const auto after = trial.evaluateTrial(watched, {&in_net, 1});
          // Require extra 1.15x wire/detour headroom (cushion <= 0.65) when deleting a buffer!
          const float p3_cushion = std::min(opts.drv_cushion, 0.65f);
          const bool drv_ok = after.totalLocalDrv() == 0 &&
                              after.worst_slew_ratio <= p3_cushion &&
                              after.worst_cap_ratio <= p3_cushion;
          const bool slack_ok = after.cone_worst_slack >= eff_slack_floor_s &&
                                after.global_wns >= base.global_wns - opts.wns_tolerance_s &&
                                after.global_tns >= base.global_tns - opts.tns_tolerance_s;
          const float cone_hold_floor = detail::computeAreaRecoveryHoldFloor(
              base.cone_worst_hold_slack, opts.hold_margin_s);
          const bool local_hold_ok =
              !check_hold ||
              !(std::isfinite(base.cone_worst_hold_slack) &&
                std::isfinite(after.cone_worst_hold_slack)) ||
              (after.cone_worst_hold_slack >= cone_hold_floor - 1e-12f &&
               (base.cone_worst_hold_slack < 0.0f || after.cone_worst_hold_slack >= 0.0f));
          const bool hold_ok =
              !check_hold ||
              (local_hold_ok &&
               (base.global_hold_wns < 0.0f
                    ? (after.global_hold_wns >= base.global_hold_wns - 1e-12f)
                    : (after.global_hold_wns >= 0.0f)));
          trial_accept = drv_ok && slack_ok && hold_ok;
        }
      }
      // Destroy speculative TrialScope before queueing / flushPass3 so ir.inst is alive
      // and commitDeleteBufferWave does not commit into a rolled-back parent trial!
      if (trial_accept) {
        pending.push_back({ir.inst, in_net, out_net});
        wave_insts.insert(ir.inst);
        wave_nets.insert(in_net);
        wave_nets.insert(out_net);
        if (pending.size() >= kPass3Batch) flushPass3();
      }
    }
    flushPass3();
  }

  if (total_edits > 0) {
    timing.updateIncremental();
  }
  res.area_after_um2 = computeTotalCellAreaUm2(design);
  const auto after_m = timing.globalMetrics();
  res.wns_after_s = after_m.setup_wns;
  res.hold_wns_after_s = after_m.hold_wns;
  res.elapsed_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                       .count();
  return res;
}

}  // namespace ecc_placeopt::opt
