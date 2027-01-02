// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/repair/setup_ops.hpp"
#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/opt/repair/wave_drv_guard.hpp"
#include "ieco/eco_transaction.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <tuple>
#include <unordered_set>

#include "ecc_placeopt/opt/buffering/van_ginneken.hpp"

namespace ecc_placeopt::opt {

namespace detail {

bool applyPinPermutationAtomic(ieco::DesignView& design, ieco::InstId inst,
                               const PinPermutation& perm,
                               std::vector<ieco::NetId>* swapped_nets_out) {
  if (perm.pair_count == 0u || perm.pair_count > 2u || !design.isInstAlive(inst)) return false;
  ieco::PinId seen[4] = {ieco::kInvalidId, ieco::kInvalidId, ieco::kInvalidId, ieco::kInvalidId};
  uint8_t seen_cnt = 0;
  bool any_diff_net = false;
  std::vector<ieco::NetId> touched_nets;
  touched_nets.reserve(4u);
  for (uint8_t i = 0; i < perm.pair_count; ++i) {
    const ieco::PinId pa = perm.pairs[i].first;
    const ieco::PinId pb = perm.pairs[i].second;
    if (pa == ieco::kInvalidId || pb == ieco::kInvalidId || pa == pb) return false;
    if (!design.isPinAlive(pa) || !design.isPinAlive(pb)) return false;
    if (design.pinIsIoPort(pa) || design.pinIsIoPort(pb)) return false;
    if (design.pinInst(pa) != inst || design.pinInst(pb) != inst) return false;
    for (uint8_t j = 0; j < seen_cnt; ++j) {
      if (seen[j] == pa || seen[j] == pb) return false;
    }
    seen[seen_cnt++] = pa;
    seen[seen_cnt++] = pb;
    const ieco::NetId na = design.pinNet(pa);
    const ieco::NetId nb = design.pinNet(pb);
    if (na != nb) any_diff_net = true;
    if (na != ieco::kInvalidId) touched_nets.push_back(na);
    if (nb != ieco::kInvalidId) touched_nets.push_back(nb);
  }
  if (!any_diff_net) return false;

  ieco::EcoTransaction ptx(design);
  for (uint8_t i = 0; i < perm.pair_count; ++i) {
    if (!design.swapEquivalentPins(inst, perm.pairs[i].first, perm.pairs[i].second)) {
      ptx.rollback();
      return false;
    }
  }
  ptx.commit();
  if (swapped_nets_out != nullptr) {
    for (ieco::NetId nid : touched_nets) {
      if (std::find(swapped_nets_out->begin(), swapped_nets_out->end(), nid) ==
          swapped_nets_out->end()) {
        swapped_nets_out->push_back(nid);
      }
    }
  }
  return true;
}

}  // namespace detail

namespace {

void collectIncidentPinsAndNets(const ieco::DesignView& design, ieco::InstId inst,
                                std::vector<ieco::PinId>& watched_pins,
                                std::vector<ieco::NetId>& local_nets) {
  // Forward-only TrialScope freezes `required` times at pre-trial values:
  //   - Watching `inst`'s own input pins would pin `cone_worst_slack` to the OLD
  //     (pre-resize) path slack even when `inst` speeds up, because `arrival(inst/Y)`
  //     already incorporates any upstream input-cap delay penalty PLUS `inst`'s speedup!
  //   - Watching `inst`'s output pins, output-net sinks, and side-fanout sibling pins
  //     on `inst`'s input nets captures BOTH the true net path gain AND any side-branch
  //     input-cap loading regression exactly!
  std::unordered_set<ieco::NetId> seen_nets;
  std::unordered_set<ieco::PinId> seen_pins;
  auto addWatch = [&](ieco::PinId p) {
    if (p != ieco::kInvalidId && design.isPinAlive(p) && seen_pins.insert(p).second) {
      watched_pins.push_back(p);
    }
  };
  for (ieco::PinId p : design.instPins(inst)) {
    const bool is_out = (design.pinDir(p) == ieco::PinDir::kOutput);
    if (is_out) addWatch(p);
    const ieco::NetId n = design.pinNet(p);
    if (n != ieco::kInvalidId && design.isNetAlive(n) && seen_nets.insert(n).second) {
      const auto npins = design.netPins(n);
      // Skip tracking huge-fanout (>128-pin) input nets (e.g. unbuffered reset/enable):
      // a single sink's ~1 fF C_in change cannot affect thousands of sibling loads, while
      // scanning 3000 pins on every candidate stalls single-gate sizing loops.
      if (!is_out && npins.size() > 128) continue;
      local_nets.push_back(n);
      const ieco::PinId drv = design.netDriverPin(n);
      for (ieco::PinId np : npins) {
        if (np == p) continue;
        // Skip the upstream net's driver pin too (its required is frozen to old inst delay);
        // keep all downstream sinks of output nets AND sibling loads of input nets!
        if (!is_out && np == drv) continue;
        addWatch(np);
      }
    }
  }
}

bool isProtectedClockCombInst(const ieco::DesignView& design, const ieco::TimingView& timing,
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

bool passesHoldAndDrvGuard(const analysis::LocalConeMetrics& base,
                           const analysis::LocalConeMetrics& after,
                           const SetupOpOptions& opts) {
  if (after.totalLocalDrv() > base.totalLocalDrv()) return false;
  if (opts.check_hold) {
    const float hold_floor = std::min(base.global_hold_wns, opts.hold_margin_s) - 1e-12f;
    if (after.global_hold_wns < hold_floor) return false;
    // Only enforce local cone hold floor during post-hold polish (enforce_local_hold_floor=true),
    // and cap the local target at 0.0s (NEVER +50ps!), so positive-hold pins (+1..+49ps)
    // and pre-RepairHold cones are NEVER frozen against critical setup upsizes!
    if (opts.enforce_local_hold_floor &&
        std::isfinite(base.cone_worst_hold_slack) &&
        std::isfinite(after.cone_worst_hold_slack)) {
      const float local_hold_floor =
          std::min(base.cone_worst_hold_slack, 0.0f) - 1e-12f;
      if (after.cone_worst_hold_slack < local_hold_floor) return false;
    }
  }
  return true;
}

void collectSiblingInputPins(const ieco::DesignView& design, ieco::InstId inst,
                             std::vector<ieco::PinId>& sibling_pins, bool& has_large_in_net) {
  std::unordered_set<ieco::PinId> seen;
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput) continue;
    const ieco::NetId n = design.pinNet(p);
    if (n == ieco::kInvalidId || !design.isNetAlive(n) || design.isClockNet(n)) continue;
    const auto npins = design.netPins(n);
    if (npins.size() > 128) {
      has_large_in_net = true;
      continue;
    }
    const ieco::PinId drv = design.netDriverPin(n);
    for (ieco::PinId np : npins) {
      if (np == p || np == drv || !design.isPinAlive(np)) continue;
      if (seen.insert(np).second) sibling_pins.push_back(np);
    }
  }
}

double measureNegativeSlackSum(const ieco::DesignView& design, const ieco::TimingView& timing,
                               const std::vector<ieco::PinId>& pins) {
  double sum = 0.0;
  for (ieco::PinId p : pins) {
    if (!design.isPinAlive(p)) continue;
    const float s = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
    if (std::isfinite(s) && s < 0.0f) sum += static_cast<double>(s);
  }
  return sum;
}

bool violatesUpstreamMaxCap(const ieco::DesignView& design, const ieco::TimingView& timing,
                            const std::vector<std::pair<ieco::NetId, float>>& cap_deltas) {
  for (const auto& [nid, dcap] : cap_deltas) {
    if (dcap <= 0.0f || nid == ieco::kInvalidId || !design.isNetAlive(nid)) continue;
    const ieco::PinId drv = design.netDriverPin(nid);
    if (drv == ieco::kInvalidId || !design.isPinAlive(drv)) continue;
    const float max_cap = timing.pinMaxCapLimit(drv);
    if (!std::isfinite(max_cap) || max_cap <= 0.0f) continue;
    const float cur_cap = timing.netTotalCap(nid, ieco::CornerMode::kLate);
    if (std::isfinite(cur_cap) && cur_cap <= max_cap && (cur_cap + dcap) > max_cap) {
      return true;
    }
  }
  return false;
}

bool validBufferTrial(const analysis::LocalConeMetrics& metrics, const SetupOpOptions& opts) {
  return metrics.validity.ok(opts.check_hold) && metrics.validity.requireds_complete &&
         metrics.validity.drv_complete;
}

double computeLargeNetCapDebtS(const DelayPenaltyTable* dap_table, bool has_large_in_net,
                               float new_in_cap_f, float cur_in_cap_f) {
  if (!has_large_in_net || !dap_table || !dap_table->valid()) return 0.0;
  return std::max(0.0, dap_table->query(new_in_cap_f) - dap_table->query(cur_in_cap_f));
}

}  // namespace

std::vector<std::pair<ieco::NetId, float>> computeInstUpstreamCapDeltas(
    const ieco::DesignView& design, const ieco::TimingView& timing, ieco::InstId inst,
    ieco::MasterId next_master) {
  std::vector<std::pair<ieco::NetId, float>> out;
  if (inst == ieco::kInvalidId || next_master == ieco::kInvalidId || !design.isInstAlive(inst)) {
    return out;
  }
  std::unordered_map<ieco::NetId, float> by_net;
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput ||
        timing.isClockPin(p)) {
      continue;
    }
    const ieco::NetId nid = design.pinNet(p);
    if (nid == ieco::kInvalidId || !design.isNetAlive(nid) || design.isClockNet(nid) ||
        timing.isClockNet(nid)) {
      continue;
    }
    const float cur_c = std::max(
        timing.pinInputCap(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
        timing.pinInputCap(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
    const float nxt_c = std::max(
        timing.masterPinCap(next_master, design.pinTermName(p), ieco::CornerMode::kLate,
                            ieco::RiseFall::kRise),
        timing.masterPinCap(next_master, design.pinTermName(p), ieco::CornerMode::kLate,
                            ieco::RiseFall::kFall));
    if (std::isfinite(cur_c) && std::isfinite(nxt_c)) {
      const float delta = nxt_c - cur_c;
      if (std::abs(delta) > 1e-20f) by_net[nid] += delta;
    }
  }
  out.reserve(by_net.size());
  for (const auto& [nid, dc] : by_net) out.emplace_back(nid, dc);
  return out;
}

std::vector<std::pair<ieco::NetId, float>> computeCompoundExternalCapDeltas(
    const ieco::DesignView& design, const ieco::TimingView& timing,
    std::span<const std::pair<ieco::InstId, ieco::MasterId>> replacements) {
  std::vector<std::pair<ieco::NetId, float>> result;
  for (const auto& [inst, master] : replacements) {
    if (!design.isInstAlive(inst) || design.instMaster(inst) == master) continue;
    for (const auto& [net, delta] : computeInstUpstreamCapDeltas(design, timing, inst, master)) {
      const auto driver = design.netDriverPin(net);
      if (driver != ieco::kInvalidId && design.isPinAlive(driver)) {
        const auto driver_inst = design.pinInst(driver);
        if (std::any_of(replacements.begin(), replacements.end(), [&](const auto& replacement) {
              return driver_inst != ieco::kInvalidId && driver_inst == replacement.first &&
                     design.instMaster(driver_inst) != replacement.second;
            })) {
          continue;
        }
      }
      const auto existing = std::find_if(result.begin(), result.end(),
                                         [&](const auto& entry) { return entry.first == net; });
      if (existing == result.end()) {
        result.emplace_back(net, delta);
      } else {
        existing->second += delta;
      }
    }
  }
  return result;
}

SetupOpOutcome tryUpsizeInst(ieco::InstId inst, analysis::LocalConeEvaluator& eval,
                             const CellCandidates& candidates,
                             const DelayPenaltyTable* dap_table,
                             const SetupOpOptions& opts) {
  SetupOpOutcome out;
  auto& design = eval.design();
  if (!design.isInstAlive(inst) || design.isInstProtected(inst) ||
      isProtectedClockCombInst(design, eval.timing(), inst)) {
    return out;
  }
  const ieco::MasterId cur_m = design.instMaster(inst);
  const auto cands = candidates.upsizeCandidates(cur_m, opts.zero_displacement_only, 12);
  if (cands.empty()) return out;

  std::vector<ieco::PinId> watched;
  std::vector<ieco::NetId> local_nets;
  collectIncidentPinsAndNets(design, inst, watched, local_nets);
  std::vector<ieco::PinId> out_watched;
  for (ieco::PinId p : design.instPins(inst)) {
    if (design.pinDir(p) == ieco::PinDir::kOutput) {
      out_watched.push_back(p);
      const ieco::NetId n = design.pinNet(p);
      if (n != ieco::kInvalidId && design.isNetAlive(n)) {
        for (ieco::PinId np : design.netPins(n)) {
          if (np != p) out_watched.push_back(np);
        }
      }
    }
  }
  const auto base = eval.measureCone(watched, local_nets);
  auto worstSlackOf = [&](const std::vector<ieco::PinId>& pins) -> float {
    float w = std::numeric_limits<float>::infinity();
    for (ieco::PinId p : pins) {
      if (!design.isPinAlive(p)) continue;
      const float s = eval.timing().pinWorstSlack(p, ieco::CornerMode::kLate);
      if (std::isfinite(s)) w = std::min(w, s);
    }
    return w;
  };
  const float base_out_slack = worstSlackOf(out_watched);
  std::vector<ieco::PinId> sib_watched;
  bool has_large_in_net = false;
  if (opts.bonn_cost_model != nullptr) {
    collectSiblingInputPins(design, inst, sib_watched, has_large_in_net);
  }
  const double base_sib_tns =
      (opts.bonn_cost_model != nullptr)
          ? measureNegativeSlackSum(design, eval.timing(), sib_watched)
          : 0.0;

  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
  const auto* cur_info = candidates.info(cur_m);
  const float field_mult =
      opts.field_port ? opts.field_port->localAreaPenaltyFactor(design.instLocation(inst)) : 1.0f;

  const auto orig_loc = design.instLocation(inst);
  const int64_t max_disp_dbu =
      static_cast<int64_t>(std::max(1, design.rowHeightDbu())) * 6;
  const int64_t max_neighbor_disp_dbu =
      static_cast<int64_t>(std::max(1, design.rowHeightDbu())) *
      ((opts.use_gr_routes && eval.routing().isAttached()) ? 10 : 16);

  ieco::MasterId best_m = ieco::kInvalidId;
  bool best_is_tier0 = false;
  double best_score = 0.0;
  SetupOpOutcome best_outcome;

  const bool at_util_cap =
      !opts.zero_displacement_only && eval.abacus() && eval.abacus()->active() &&
      eval.abacus()->averageSubrowUtilization() >= opts.max_utilization;

  // Precompute critical arc baseline ONCE per driver for conservative analytical pre-filtering
  // (never skips any candidate when local DRV exists, cell is sequential, or slew/cap improves).
  const bool can_ana_prefilter =
      (base.totalLocalDrv() == 0u) && !design.isInstSequential(inst) && (cur_info != nullptr);
  std::string_view ana_in_term;
  std::string_view ana_out_term;
  float ana_load_cap_f = 0.0f;
  float ana_in_slew_s = 0.0f;
  float ana_base_delay_s = -1.0f;
  float ana_base_slew_s = -1.0f;
  auto predictArcWorst = [&](ieco::MasterId mid, std::string_view in_t, std::string_view out_t,
                             float load_c, float in_s, float& out_d, float& out_s) {
    out_d = -1.0f;
    out_s = -1.0f;
    const auto pr = eval.timing().predictCellArc(mid, in_t, out_t, load_c, in_s,
                                                 ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const auto pf = eval.timing().predictCellArc(mid, in_t, out_t, load_c, in_s,
                                                 ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    if (pr.valid && std::isfinite(pr.delay_s) && pr.delay_s > 0.0f) {
      out_d = std::max(out_d, pr.delay_s);
      if (std::isfinite(pr.slew_s) && pr.slew_s > 0.0f) {
        out_s = std::max(out_s, pr.slew_s);
      }
    }
    if (pf.valid && std::isfinite(pf.delay_s) && pf.delay_s > 0.0f) {
      out_d = std::max(out_d, pf.delay_s);
      if (std::isfinite(pf.slew_s) && pf.slew_s > 0.0f) {
        out_s = std::max(out_s, pf.slew_s);
      }
    }
  };
  if (can_ana_prefilter) {
    ieco::PinId crit_out_p = ieco::kInvalidId;
    ieco::PinId crit_in_p = ieco::kInvalidId;
    float worst_o_slk = std::numeric_limits<float>::infinity();
    float worst_i_slk = std::numeric_limits<float>::infinity();
    for (ieco::PinId p : design.instPins(inst)) {
      if (!design.isPinAlive(p)) continue;
      const auto dir = design.pinDir(p);
      if (dir == ieco::PinDir::kOutput) {
        const float sl = eval.timing().pinWorstSlack(p, ieco::CornerMode::kLate);
        if (crit_out_p == ieco::kInvalidId || (std::isfinite(sl) && sl < worst_o_slk)) {
          worst_o_slk = std::isfinite(sl) ? sl : worst_o_slk;
          crit_out_p = p;
        }
      } else if (dir == ieco::PinDir::kInput && !eval.timing().isClockPin(p)) {
        const float sl = eval.timing().pinWorstSlack(p, ieco::CornerMode::kLate);
        if (crit_in_p == ieco::kInvalidId || (std::isfinite(sl) && sl < worst_i_slk)) {
          worst_i_slk = std::isfinite(sl) ? sl : worst_i_slk;
          crit_in_p = p;
        }
      }
    }
    if (crit_out_p != ieco::kInvalidId && crit_in_p != ieco::kInvalidId) {
      const ieco::NetId on = design.pinNet(crit_out_p);
      if (on != ieco::kInvalidId && design.isNetAlive(on)) {
        const float lc = eval.timing().netTotalCap(on, ieco::CornerMode::kLate);
        const float slr = eval.timing().pinSlew(crit_in_p, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        const float slf = eval.timing().pinSlew(crit_in_p, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
        const float islw = std::max(std::isfinite(slr) ? slr : 0.0f, std::isfinite(slf) ? slf : 0.0f);
        if (std::isfinite(lc) && lc > 0.0f && islw > 0.0f) {
          ana_in_term = design.pinTermName(crit_in_p);
          ana_out_term = design.pinTermName(crit_out_p);
          ana_load_cap_f = lc;
          ana_in_slew_s = islw;
          predictArcWorst(cur_m, ana_in_term, ana_out_term, ana_load_cap_f, ana_in_slew_s,
                          ana_base_delay_s, ana_base_slew_s);
        }
      }
    }
  }

  for (ieco::MasterId cand_m : cands) {
    if (cand_m == cur_m) continue;
    if (opts.rejected_trial_cache && opts.rejected_trial_cache->isRejected(inst, cand_m)) {
      continue;
    }
    const auto cs = design.masterSize(cur_m);
    const auto ns = design.masterSize(cand_m);
    if (opts.zero_displacement_only) {
      if (ns.w > cs.w || ns.h != cs.h) continue;
    } else if (at_util_cap && ns.w > cs.w) {
      continue;
    }

    if (opts.bonn_cost_model != nullptr) {
      const auto up_deltas = computeInstUpstreamCapDeltas(design, eval.timing(), inst, cand_m);
      if (violatesUpstreamMaxCap(design, eval.timing(), up_deltas)) {
        if (opts.rejected_trial_cache) opts.rejected_trial_cache->markRejected(inst, cand_m);
        continue;
      }
    }

    const auto* ni = candidates.info(cand_m);
    if (ana_base_delay_s > 0.0f && ni != nullptr) {
      float cd = -1.0f, cslew = -1.0f;
      predictArcWorst(cand_m, ana_in_term, ana_out_term, ana_load_cap_f, ana_in_slew_s, cd, cslew);
      if (detail::isAnalyticallyDominatedUpsize(base.totalLocalDrv(), ana_base_delay_s,
                                                ana_base_slew_s, cd, cslew, cur_info->input_cap_f,
                                                ni->input_cap_f, cs.w, ns.w)) {
        if (opts.rejected_trial_cache) opts.rejected_trial_cache->markRejected(inst, cand_m);
        continue;
      }
    }

    analysis::LocalConeEvaluator::TrialScope trial(eval, {&inst, 1}, local_nets);
    if (!design.replaceMaster(inst, cand_m)) continue;
    if (!opts.zero_displacement_only && eval.abacus()) {
      if (ns.w != cs.w) {
        eval.abacus()->resizeCell(inst, ns.w);
        if (!trial.flushAbacusMoves()) {
          if (opts.rejected_trial_cache) opts.rejected_trial_cache->markRejected(inst, cand_m);
          continue;
        }
        const auto new_loc = design.instLocation(inst);
        const int64_t disp =
            std::abs(static_cast<int64_t>(new_loc.x) - static_cast<int64_t>(orig_loc.x)) +
            std::abs(static_cast<int64_t>(new_loc.y) - static_cast<int64_t>(orig_loc.y));
        if (disp > max_disp_dbu || trial.maxAbacusDisplacementDbu() > max_neighbor_disp_dbu) {
          if (opts.rejected_trial_cache) opts.rejected_trial_cache->markRejected(inst, cand_m);
          continue;
        }
      }
    }
    const auto after = trial.evaluateTrial(watched, local_nets);
    if (!passesHoldAndDrvGuard(base, after, opts)) {
      if (opts.rejected_trial_cache) opts.rejected_trial_cache->markRejected(inst, cand_m);
      continue;
    }

    const float wns_g = after.global_wns - base.global_wns;
    const float tns_g = after.global_tns - base.global_tns;
    const float cone_g = after.cone_worst_slack - base.cone_worst_slack;
    const float cone_tns_g = after.cone_tns - base.cone_tns;
    const float after_out_slack = worstSlackOf(out_watched);
    const float out_g =
        (std::isfinite(after_out_slack) && std::isfinite(base_out_slack))
            ? (after_out_slack - base_out_slack)
            : cone_g;
    if (wns_g < -opts.wns_tolerance_s || cone_g < -opts.wns_tolerance_s) {
      // Dynamic WNS/cone context rejection: do NOT persist in RejectedTrialCache.
      continue;
    }

    const double d_area_um2 =
        (static_cast<double>(ns.w) * static_cast<double>(ns.h) -
         static_cast<double>(cs.w) * static_cast<double>(cs.h)) /
        (dbu * dbu);
    const double d_leak_w = (cur_info && ni) ? (ni->leakage_w - cur_info->leakage_w) : 0.0;
    const double tot_disp_um = static_cast<double>(trial.totalAbacusDisplacementDbu()) / dbu;

    if (opts.bonn_cost_model != nullptr) {
      if (out_g <= opts.min_gain_s && wns_g <= opts.min_gain_s) {
        // Dynamic gain threshold rejection: do NOT persist in RejectedTrialCache.
        continue;
      }
      const double after_sib_tns =
          measureNegativeSlackSum(design, eval.timing(), sib_watched);
      const double sib_tns_delta = after_sib_tns - base_sib_tns;
      const double large_cap_debt =
          (cur_info && ni)
              ? computeLargeNetCapDebtS(dap_table, has_large_in_net, ni->input_cap_f,
                                        cur_info->input_cap_f)
              : 0.0;
      const double orig_slk =
          std::isfinite(opts.active_orig_slack_s) && opts.active_orig_slack_s < 1e10f
              ? static_cast<double>(opts.active_orig_slack_s)
              : static_cast<double>(std::isfinite(base_out_slack) ? base_out_slack
                                                                  : base.cone_worst_slack);
      const double rem_gap = std::max(0.0, opts.target_slack_s - orig_slk);
      const double cal =
          opts.gain_calibrator ? opts.gain_calibrator->scale(SetupOpClass::kUpsize) : 1.0;
      const double t_val = opts.bonn_cost_model->evaluateTimingValue(
          opts.cone_weight, static_cast<double>(out_g) * cal, static_cast<double>(wns_g) * cal,
          sib_tns_delta, rem_gap, large_cap_debt);
      if (t_val <= 0.0) {
        // Dynamic timing-value / cone-weight rejection: do NOT persist in RejectedTrialCache.
        continue;
      }
      const auto cb = opts.bonn_cost_model->evaluateCost(d_area_um2, d_leak_w, tot_disp_um, 0,
                                                         static_cast<double>(field_mult));
      const double roi = opts.bonn_cost_model->computeRoi(t_val, cb);
      if (!cb.is_tier0 && roi < opts.roi_shadow_price_s) continue;

      const bool beats = (best_m == ieco::kInvalidId) || (roi > best_score);
      if (beats) {
        best_score = roi;
        best_is_tier0 = cb.is_tier0;
        best_m = cand_m;
        best_outcome.wns_gain_s = wns_g;
        best_outcome.tns_gain_s = tns_g;
        best_outcome.cone_slack_gain_s = out_g;
        best_outcome.chosen_master = cand_m;
        best_outcome.area_delta_um2 = d_area_um2;
        best_outcome.leak_delta_w = d_leak_w;
        best_outcome.total_disp_um = tot_disp_um;
        best_outcome.sib_tns_delta_s = sib_tns_delta;
        best_outcome.timing_value_s = t_val;
        best_outcome.roi = roi;
        best_outcome.is_tier0 = cb.is_tier0;
      }
      continue;
    }

    double dap_pen = 0.0;
    if (dap_table && dap_table->valid() && cur_info && ni) {
      dap_pen = dap_table->penaltyDelta(
          ni->input_cap_f, cur_info->input_cap_f,
          ni->area_dbu2 / (dbu * dbu), cur_info->area_dbu2 / (dbu * dbu),
          opts.dap_area_weight_ps_per_um2 * static_cast<double>(field_mult));
    }
    // Keep DAP area/cap discipline active even on WNS-improving upsizes (scaled floor)
    // so congested hotspots never accept massive area bloat for a tiny 1-2ps WNS blip!
    const double pen_scale = (wns_g > opts.min_gain_s) ? 0.25 : 0.50;
    const double eff_gain =
        std::max({static_cast<double>(wns_g), 0.25 * static_cast<double>(tns_g),
                  static_cast<double>(cone_g), 0.25 * static_cast<double>(cone_tns_g),
                  (cone_tns_g > opts.min_gain_s ? 0.5 * static_cast<double>(out_g) : -1e9)}) -
        std::max(0.0, dap_pen * pen_scale);

    if (eff_gain > static_cast<double>(opts.min_gain_s) && eff_gain > best_score) {
      best_score = eff_gain;
      best_m = cand_m;
      best_outcome.wns_gain_s = wns_g;
      best_outcome.tns_gain_s = tns_g;
      best_outcome.cone_slack_gain_s = cone_g;
      best_outcome.chosen_master = cand_m;
      best_outcome.area_delta_um2 = d_area_um2;
      best_outcome.leak_delta_w = d_leak_w;
      best_outcome.total_disp_um = tot_disp_um;
    }
  }

  if (best_m != ieco::kInvalidId) {
    if (opts.dry_run) {
      return best_outcome;
    }
    analysis::LocalConeEvaluator::TrialScope commit_trial(eval, {&inst, 1}, local_nets);
    if (design.replaceMaster(inst, best_m)) {
      if (!opts.zero_displacement_only && eval.abacus()) {
        const auto cs = design.masterSize(cur_m);
        const auto ns = design.masterSize(best_m);
        if (ns.w != cs.w) {
          eval.abacus()->resizeCell(inst, ns.w);
          if (!commit_trial.flushAbacusMoves()) return out;
        }
      }
      commit_trial.evaluateTrial(watched, local_nets);
      commit_trial.commit();
      best_outcome.committed = true;
      return best_outcome;
    }
  }
  return out;
}

analysis::LocalConeMetrics polishFrozenConeInTrial(
    analysis::LocalConeEvaluator& eval, analysis::LocalConeEvaluator::TrialScope& trial,
    std::span<const ieco::InstId> polish_insts, std::span<const ieco::PinId> watched,
    std::span<const ieco::NetId> eval_nets, const analysis::LocalConeMetrics& eval_base,
    const analysis::LocalConeMetrics& cur_metrics, const CellCandidates& candidates,
    const SetupOpOptions& opts, uint32_t max_passes) {
  auto& design = eval.design();
  analysis::LocalConeMetrics best = cur_metrics;
  if (polish_insts.empty() || max_passes == 0) return best;
  const int64_t row_h = std::max<int64_t>(1, design.rowHeightDbu());
  const int64_t max_polish_disp =
      row_h * ((opts.use_gr_routes && eval.routing().isAttached()) ? 6 : 12);
  const bool at_util_cap =
      eval.abacus() && eval.abacus()->active() &&
      eval.abacus()->averageSubrowUtilization() >= opts.max_utilization;

  for (uint32_t pass = 0; pass < max_passes; ++pass) {
    bool any_improved = false;
    for (ieco::InstId inst : polish_insts) {
      if (inst == ieco::kInvalidId || !design.isInstAlive(inst) || design.isInstFixed(inst) ||
          design.isInstDontTouch(inst) || design.isInstProtected(inst) ||
          design.isInstSequential(inst)) {
        continue;
      }
      const ieco::MasterId cur_m = design.instMaster(inst);
      const int32_t cur_w = design.masterSize(cur_m).w;
      const uint32_t max_cands = polish_insts.size() >= 3 ? 2u : 3u;
      const auto cands = candidates.stratifiedResizeCandidates(
          cur_m, /*allow_downsize=*/true, opts.zero_displacement_only, max_cands);
      if (cands.empty()) continue;

      ieco::MasterId win_m = ieco::kInvalidId;
      analysis::LocalConeMetrics win_metrics = best;

      for (ieco::MasterId cm : cands) {
        if (cm == cur_m) continue;
        const int32_t nw = design.masterSize(cm).w;
        if (at_util_cap && nw > cur_w) continue;

        ieco::EcoTransaction inner_tx(design);
        const bool use_abacus = (eval.abacus() != nullptr && nw != cur_w);
        if (use_abacus) eval.abacus()->beginTx();

        bool ok = design.replaceMaster(inst, cm);
        if (ok && use_abacus) {
          eval.abacus()->resizeCell(inst, nw);
          ok = trial.flushAbacusMoves(nullptr, max_polish_disp);
        }
        if (ok) {
          const auto after = trial.evaluateTrial(watched, eval_nets);
          const bool drv_ok =
              !opts.use_gr_routes ||
              (after.worst_slew_ratio <= std::max(eval_base.worst_slew_ratio + 0.03f, 0.96f) &&
               after.worst_cap_ratio <= std::max(eval_base.worst_cap_ratio + 0.03f, 0.97f));
          if (drv_ok && passesHoldAndDrvGuard(eval_base, after, opts) &&
              after.global_wns >= win_metrics.global_wns - 0.1e-12f &&
              after.cone_worst_slack >= win_metrics.cone_worst_slack - 0.1e-12f) {
            const float dg_cone = after.cone_worst_slack - win_metrics.cone_worst_slack;
            const float dg_wns = after.global_wns - win_metrics.global_wns;
            const bool drv_win = after.totalLocalDrv() < win_metrics.totalLocalDrv();
            if (dg_cone > 0.25e-12f || dg_wns > 0.25e-12f || drv_win) {
              win_m = cm;
              win_metrics = after;
            }
          }
        }
        if (use_abacus) eval.abacus()->rollbackTx();
        inner_tx.rollback();
      }

      if (win_m != ieco::kInvalidId) {
        const int32_t nw = design.masterSize(win_m).w;
        if (design.replaceMaster(inst, win_m)) {
          if (eval.abacus() && nw != cur_w) {
            eval.abacus()->resizeCell(inst, nw);
            (void)trial.flushAbacusMoves(nullptr, max_polish_disp);
          }
          best = win_metrics;
          any_improved = true;
        }
      }
    }
    if (!any_improved) break;
  }
  return best;
}

std::optional<StructuralProposal> probeUpsizePair(ieco::InstId drv_inst, ieco::InstId snk_inst,
                                                  analysis::LocalConeEvaluator& eval,
                                                  const CellCandidates& candidates,
                                                  const DelayPenaltyTable* dap_table,
                                                  const SetupOpOptions& opts) {
  if ((opts.zero_displacement_only && !opts.search.ops) || drv_inst == snk_inst) {
    return std::nullopt;
  }
  auto& design = eval.design();
  if (!design.isInstAlive(drv_inst) || design.isInstProtected(drv_inst) ||
      design.isInstSequential(drv_inst) ||
      isProtectedClockCombInst(design, eval.timing(), drv_inst) ||
      !design.isInstAlive(snk_inst) || design.isInstProtected(snk_inst) ||
      design.isInstSequential(snk_inst) ||
      isProtectedClockCombInst(design, eval.timing(), snk_inst)) {
    return std::nullopt;
  }
  const ieco::MasterId cur_d = design.instMaster(drv_inst);
  const ieco::MasterId cur_s = design.instMaster(snk_inst);
  const auto dcands =
      opts.search.ops
          ? candidates.stratifiedResizeCandidates(cur_d, /*allow_downsize=*/true,
                                                  opts.zero_displacement_only, 3)
          : candidates.upsizeCandidates(cur_d, false, 3);
  const auto scands =
      opts.search.ops
          ? candidates.stratifiedResizeCandidates(cur_s, /*allow_downsize=*/true,
                                                  opts.zero_displacement_only, 3)
          : candidates.upsizeCandidates(cur_s, false, 3);
  if (dcands.empty() || scands.empty()) return std::nullopt;

  std::vector<ieco::PinId> watched;
  std::vector<ieco::NetId> local_nets;
  collectIncidentPinsAndNets(design, drv_inst, watched, local_nets);
  collectIncidentPinsAndNets(design, snk_inst, watched, local_nets);
  watched.erase(
      std::remove_if(watched.begin(), watched.end(),
                     [&](ieco::PinId p) {
                       return design.pinInst(p) == snk_inst &&
                              design.pinDir(p) == ieco::PinDir::kInput;
                     }),
      watched.end());
  std::vector<ieco::PinId> sib_watched;
  bool has_large_in = false;
  if (opts.bonn_cost_model != nullptr) {
    collectSiblingInputPins(design, drv_inst, sib_watched, has_large_in);
  }
  const double base_sib_tns =
      (opts.bonn_cost_model != nullptr)
          ? measureNegativeSlackSum(design, eval.timing(), sib_watched)
          : 0.0;
  const auto base = eval.measureCone(watched, local_nets);
  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  const auto* di0 = candidates.info(cur_d);
  const auto* si0 = candidates.info(cur_s);
  const std::array<ieco::InstId, 2> seeds{drv_inst, snk_inst};
  const float field_mult =
      opts.field_port ? std::max(opts.field_port->localAreaPenaltyFactor(design.instLocation(drv_inst)),
                                 opts.field_port->localAreaPenaltyFactor(design.instLocation(snk_inst)))
                      : 1.0f;

  const auto orig_d_loc = design.instLocation(drv_inst);
  const auto orig_s_loc = design.instLocation(snk_inst);
  const int64_t max_disp_dbu =
      static_cast<int64_t>(std::max(1, design.rowHeightDbu())) * 6;
  const int64_t max_neighbor_disp_dbu =
      static_cast<int64_t>(std::max(1, design.rowHeightDbu())) *
      ((opts.use_gr_routes && eval.routing().isAttached()) ? 10 : 16);

  std::optional<StructuralProposal> best_prop;
  double best_score = 0.0;
  bool best_is_tier0 = false;

  const bool at_util_cap =
      eval.abacus() && eval.abacus()->active() &&
      eval.abacus()->averageSubrowUtilization() >= opts.max_utilization;

  for (ieco::MasterId cd : dcands) {
    for (ieco::MasterId cs : scands) {
      if (at_util_cap &&
          (design.masterSize(cd).w > design.masterSize(cur_d).w ||
           design.masterSize(cs).w > design.masterSize(cur_s).w)) {
        continue;
      }
      const std::array<std::pair<ieco::InstId, ieco::MasterId>, 2> replacements{{
          {drv_inst, cd}, {snk_inst, cs},
      }};
      const auto up_d = computeCompoundExternalCapDeltas(design, eval.timing(), replacements);
      if (opts.bonn_cost_model != nullptr && violatesUpstreamMaxCap(design, eval.timing(), up_d)) {
        continue;
      }
      analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, local_nets);
      if (!design.replaceMaster(drv_inst, cd) || !design.replaceMaster(snk_inst, cs)) continue;
      if (eval.abacus()) {
        eval.abacus()->resizeCell(drv_inst, design.masterSize(cd).w);
        eval.abacus()->resizeCell(snk_inst, design.masterSize(cs).w);
        if (!trial.flushAbacusMoves()) continue;
        const auto nd = design.instLocation(drv_inst);
        const auto ns = design.instLocation(snk_inst);
        const int64_t disp_d =
            std::abs(static_cast<int64_t>(nd.x) - static_cast<int64_t>(orig_d_loc.x)) +
            std::abs(static_cast<int64_t>(nd.y) - static_cast<int64_t>(orig_d_loc.y));
        const int64_t disp_s =
            std::abs(static_cast<int64_t>(ns.x) - static_cast<int64_t>(orig_s_loc.x)) +
            std::abs(static_cast<int64_t>(ns.y) - static_cast<int64_t>(orig_s_loc.y));
        if (disp_d > max_disp_dbu || disp_s > max_disp_dbu ||
            trial.maxAbacusDisplacementDbu() > max_neighbor_disp_dbu) {
          continue;
        }
      }
      const auto after = trial.evaluateTrial(watched, local_nets);
      if (!passesHoldAndDrvGuard(base, after, opts)) continue;
      const float wns_g = after.global_wns - base.global_wns;
      const float cone_g = after.cone_worst_slack - base.cone_worst_slack;
      const float cone_tns_g = after.cone_tns - base.cone_tns;
      if (wns_g < -opts.wns_tolerance_s) continue;
      if (cone_g < -opts.wns_tolerance_s) continue;

      const auto* ndi = candidates.info(cd);
      const auto* nsi = candidates.info(cs);
      const double d_area =
          ((static_cast<double>(design.masterSize(cd).w) * design.masterSize(cd).h -
            static_cast<double>(design.masterSize(cur_d).w) * design.masterSize(cur_d).h) +
           (static_cast<double>(design.masterSize(cs).w) * design.masterSize(cs).h -
            static_cast<double>(design.masterSize(cur_s).w) * design.masterSize(cur_s).h)) *
          inv_dbu2;
      const double d_leak = ((ndi && di0) ? (ndi->leakage_w - di0->leakage_w) : 0.0) +
                            ((nsi && si0) ? (nsi->leakage_w - si0->leakage_w) : 0.0);
      const double tot_disp_um = static_cast<double>(trial.totalAbacusDisplacementDbu()) / dbu;

      double cand_score = 0.0;
      double t_val = 0.0;
      double sib_tns_delta = 0.0;
      bool is_tier0 = (d_area <= 1e-9);
      const float pair_gain_floor = opts.search.ops ? 1.5e-12f : 3e-12f;
      if (opts.bonn_cost_model != nullptr) {
        if (std::max(wns_g, cone_g) <= std::max(opts.min_gain_s, pair_gain_floor)) continue;
        sib_tns_delta = measureNegativeSlackSum(design, eval.timing(), sib_watched) - base_sib_tns;
        const double cap_debt =
            (di0 && ndi) ? computeLargeNetCapDebtS(dap_table, has_large_in, ndi->input_cap_f,
                                                   di0->input_cap_f)
                         : 0.0;
        const double orig_slk =
            std::isfinite(opts.active_orig_slack_s) && opts.active_orig_slack_s < 1e10f
                ? static_cast<double>(opts.active_orig_slack_s)
                : static_cast<double>(base.cone_worst_slack);
        const double rem_gap = std::max(0.0, opts.target_slack_s - orig_slk);
        const double cal =
            opts.gain_calibrator ? opts.gain_calibrator->scale(SetupOpClass::kPairResize) : 1.0;
        t_val = opts.bonn_cost_model->evaluateTimingValue(
            opts.cone_weight, static_cast<double>(cone_g) * cal, static_cast<double>(wns_g) * cal,
            sib_tns_delta, rem_gap, cap_debt);
        if (t_val <= 0.0) continue;
        const auto cb = opts.bonn_cost_model->evaluateCost(d_area, d_leak, tot_disp_um, 0,
                                                           static_cast<double>(field_mult));
        is_tier0 = cb.is_tier0;
        cand_score = opts.bonn_cost_model->computeRoi(t_val, cb);
        if (!is_tier0 && cand_score < opts.roi_shadow_price_s) continue;
      } else {
        double dap_pen = 0.0;
        if (dap_table && dap_table->valid() && di0 && si0) {
          if (ndi) {
            dap_pen += dap_table->penaltyDelta(
                ndi->input_cap_f, di0->input_cap_f, ndi->area_dbu2 * inv_dbu2,
                di0->area_dbu2 * inv_dbu2, opts.dap_area_weight_ps_per_um2);
          }
          if (nsi) {
            dap_pen += dap_table->penaltyDelta(
                nsi->input_cap_f, si0->input_cap_f, nsi->area_dbu2 * inv_dbu2,
                si0->area_dbu2 * inv_dbu2, opts.dap_area_weight_ps_per_um2);
          }
        }
        cand_score = std::max({static_cast<double>(wns_g), static_cast<double>(cone_g),
                               0.25 * static_cast<double>(cone_tns_g)}) -
                     std::max(0.0, dap_pen * 0.25);
        t_val = cand_score;
        if (cand_score <= std::max<double>(opts.min_gain_s, static_cast<double>(pair_gain_floor))) {
          continue;
        }
      }

      const bool beats = !best_prop.has_value() || (cand_score > best_score);
      if (beats) {
        best_score = cand_score;
        best_is_tier0 = is_tier0;
        StructuralProposal prop;
        prop.kind = StructuralProposalKind::kPairResize;
        prop.op_class = SetupOpClass::kPairResize;
        prop.primary_inst = snk_inst;
        prop.touched_insts = {drv_inst, snk_inst};
        prop.touched_nets = local_nets;
        prop.upstream_cap_deltas = up_d;
        prop.resize_pairs = {{drv_inst, cd}, {snk_inst, cs}};
        prop.wns_gain_s = wns_g;
        prop.tns_gain_s = after.global_tns - base.global_tns;
        prop.out_gain_s = cone_g;
        prop.sib_tns_delta_s = sib_tns_delta;
        prop.area_delta_um2 = d_area;
        prop.leak_delta_w = d_leak;
        prop.total_disp_um = tot_disp_um;
        prop.is_tier0 = is_tier0;
        prop.timing_value_s = t_val;
        prop.roi = cand_score;
        best_prop = std::move(prop);
      }
    }
  }
  // Coupled symmetric PinSwap on snk_inst (matching ECC-Sizer CompoundPair `cur_pin_swap`):
  if (opts.search.ops && best_prop.has_value() && best_prop->resize_pairs.size() == 2) {
    const ieco::MasterId best_cd = best_prop->resize_pairs[0].second;
    const ieco::MasterId best_cs = best_prop->resize_pairs[1].second;
    std::vector<ieco::PinId> s_ins;
    for (ieco::PinId p : design.instPins(snk_inst)) {
      if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kInput &&
          design.pinNet(p) != ieco::kInvalidId) {
        s_ins.push_back(p);
      }
    }
    if (s_ins.size() >= 2) {
      std::sort(s_ins.begin(), s_ins.end(), [&](ieco::PinId a, ieco::PinId b) {
        return eval.timing().pinWorstSlack(a, ieco::CornerMode::kLate) <
               eval.timing().pinWorstSlack(b, ieco::CornerMode::kLate);
      });
      const ieco::PinId p0 = s_ins.front();
      const std::string_view t0 = design.pinTermName(p0);
      for (size_t j = 1; j < s_ins.size(); ++j) {
        const ieco::PinId pj = s_ins[j];
        if (design.pinNet(pj) == design.pinNet(p0)) continue;
        if (!candidates.areInputTermsSymmetric(best_cs, t0, design.pinTermName(pj))) continue;
        analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, local_nets);
        trial.markEquivalentPinSwapNet(design.pinNet(p0));
        trial.markEquivalentPinSwapNet(design.pinNet(pj));
        if (!design.replaceMaster(drv_inst, best_cd) || !design.replaceMaster(snk_inst, best_cs) ||
            !design.swapEquivalentPins(snk_inst, p0, pj)) {
          continue;
        }
        if (eval.abacus()) {
          eval.abacus()->resizeCell(drv_inst, design.masterSize(best_cd).w);
          eval.abacus()->resizeCell(snk_inst, design.masterSize(best_cs).w);
          if (!trial.flushAbacusMoves()) continue;
        }
        const auto after = trial.evaluateTrial(watched, local_nets);
        if (!passesHoldAndDrvGuard(base, after, opts)) continue;
        const float wns_g = after.global_wns - base.global_wns;
        const float cone_g = after.cone_worst_slack - base.cone_worst_slack;
        if (wns_g >= best_prop->wns_gain_s - 0.1e-12f &&
            (cone_g > best_prop->out_gain_s + 0.5e-12f || wns_g > best_prop->wns_gain_s + 0.5e-12f)) {
          best_prop->pair_pin_swap_a = p0;
          best_prop->pair_pin_swap_b = pj;
          best_prop->wns_gain_s = wns_g;
          best_prop->tns_gain_s = after.global_tns - base.global_tns;
          best_prop->out_gain_s = cone_g;
        }
      }
    }
  }
  return best_prop;
}

SetupOpOutcome tryUpsizePair(ieco::InstId drv_inst, ieco::InstId snk_inst,
                             analysis::LocalConeEvaluator& eval,
                             const CellCandidates& candidates,
                             const DelayPenaltyTable* dap_table,
                             const SetupOpOptions& opts) {
  auto prop = probeUpsizePair(drv_inst, snk_inst, eval, candidates, dap_table, opts);
  if (!prop) return {};
  if (opts.dry_run) {
    SetupOpOutcome out;
    out.wns_gain_s = prop->wns_gain_s;
    out.tns_gain_s = prop->tns_gain_s;
    out.cone_slack_gain_s = prop->out_gain_s;
    out.chosen_master = prop->resize_pairs.back().second;
    out.area_delta_um2 = prop->area_delta_um2;
    out.leak_delta_w = prop->leak_delta_w;
    out.total_disp_um = prop->total_disp_um;
    out.sib_tns_delta_s = prop->sib_tns_delta_s;
    out.timing_value_s = prop->timing_value_s;
    out.roi = prop->roi;
    out.is_tier0 = prop->is_tier0;
    return out;
  }
  analysis::TechDesignScale dummy_scale;
  return applyStructuralProposal(*prop, eval, dummy_scale, opts);
}

SetupOpOutcome trySwapEquivalentPins(ieco::InstId inst, analysis::LocalConeEvaluator& eval,
                                     const SetupOpOptions& opts,
                                     const CellCandidates* candidates) {
  SetupOpOutcome out;
  auto& design = eval.design();
  auto& timing = eval.timing();
  if (!design.isInstAlive(inst) || design.isInstProtected(inst) ||
      design.isInstSequential(inst)) {
    return out;
  }

  const ieco::MasterId cur_m = design.instMaster(inst);
  std::vector<ieco::PinId> inputs;
  ieco::PinId out_pin = ieco::kInvalidId;
  int out_cnt = 0;
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p)) continue;
    if (design.pinDir(p) == ieco::PinDir::kOutput) {
      out_pin = p;
      ++out_cnt;
    } else if (design.pinDir(p) == ieco::PinDir::kInput && design.pinNet(p) != ieco::kInvalidId) {
      inputs.push_back(p);
    }
  }
  // Only swap pins on single-output combinational gates (multi-output cells like ADDF/ADDH
  // require joint symmetry across all outputs and are safely skipped).
  if (out_cnt != 1 || out_pin == ieco::kInvalidId || inputs.size() < 2) return out;
  const ieco::NetId out_net = design.pinNet(out_pin);
  if (out_net == ieco::kInvalidId || !design.isNetAlive(out_net)) return out;

  // Fallback Boolean symmetry checker when `candidates == nullptr` (100% LEC-safe!).
  auto areSymmetricTerms = [&](std::string_view ta, std::string_view tb) -> bool {
    if (ta == tb) return false;
    if (candidates) {
      return candidates->areInputTermsSymmetric(cur_m, ta, tb);
    }
    const auto out_t = design.pinTermName(out_pin);
    const auto rpn = timing.masterOutputFunction(cur_m, out_t);
    if (rpn.empty()) return false;
    std::vector<std::string> vars;
    for (ieco::PinId ip : inputs) {
      vars.emplace_back(design.pinTermName(ip));
    }
    std::sort(vars.begin(), vars.end());
    vars.erase(std::unique(vars.begin(), vars.end()), vars.end());
    if (vars.size() < 2 || vars.size() > 6) return false;
    int ia = -1, ib = -1;
    for (size_t k = 0; k < vars.size(); ++k) {
      if (vars[k] == ta) ia = static_cast<int>(k);
      if (vars[k] == tb) ib = static_cast<int>(k);
    }
    if (ia < 0 || ib < 0) return false;
    const size_t bits = size_t(1) << vars.size();
    const uint64_t mask = (vars.size() == 6) ? ~uint64_t(0) : ((uint64_t(1) << bits) - 1u);
    auto varMask = [&](size_t idx) -> uint64_t {
      uint64_t m = 0;
      for (size_t k = 0; k < bits; ++k) {
        if ((k >> idx) & 1u) m |= (uint64_t(1) << k);
      }
      return m & mask;
    };
    std::vector<uint64_t> stk;
    stk.reserve(rpn.size());
    for (const auto& tok : rpn) {
      switch (tok.op) {
        case ieco::LogicTermToken::Op::kPort: {
          bool ok = false;
          for (size_t i = 0; i < vars.size(); ++i) {
            if (vars[i] == tok.port_name) {
              stk.push_back(varMask(i));
              ok = true;
              break;
            }
          }
          if (!ok) return false;
          break;
        }
        case ieco::LogicTermToken::Op::kOne:
          stk.push_back(mask);
          break;
        case ieco::LogicTermToken::Op::kZero:
          stk.push_back(0);
          break;
        case ieco::LogicTermToken::Op::kNot:
          if (stk.empty()) return false;
          stk.back() = (~stk.back()) & mask;
          break;
        case ieco::LogicTermToken::Op::kAnd:
          if (stk.size() < 2) return false;
          { const uint64_t b = stk.back(); stk.pop_back(); stk.back() = (stk.back() & b) & mask; }
          break;
        case ieco::LogicTermToken::Op::kOr:
          if (stk.size() < 2) return false;
          { const uint64_t b = stk.back(); stk.pop_back(); stk.back() = (stk.back() | b) & mask; }
          break;
        case ieco::LogicTermToken::Op::kXor:
          if (stk.size() < 2) return false;
          { const uint64_t b = stk.back(); stk.pop_back(); stk.back() = (stk.back() ^ b) & mask; }
          break;
        default:
          return false;
      }
    }
    if (stk.size() != 1) return false;
    const uint64_t tt = stk.back() & mask;
    for (size_t k = 0; k < bits; ++k) {
      if (((k >> ia) & 1u) == ((k >> ib) & 1u)) continue;
      const size_t ks = k ^ (size_t(1) << ia) ^ (size_t(1) << ib);
      if (((tt >> k) & 1u) != ((tt >> ks) & 1u)) return false;
    }
    return true;
  };

  // Identify most-critical input pin and try swapping ONLY with formally Boolean-symmetric
  // less-critical input pins that have strictly faster Liberty delay or lower input cap!
  std::vector<std::pair<float, ieco::PinId>> ranked;
  ranked.reserve(inputs.size());
  for (ieco::PinId ip : inputs) {
    ranked.emplace_back(timing.pinWorstSlack(ip, ieco::CornerMode::kLate), ip);
  }
  std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first < b.first;
    return a.second < b.second;
  });

  const ieco::PinId p0 = ranked[0].second;
  const float slk0 = ranked[0].first;
  if (!std::isfinite(slk0)) return out;
  const std::string_view t0 = design.pinTermName(p0);
  const std::string_view out_t = design.pinTermName(out_pin);
  const float out_cap = std::max(1e-15f, timing.netTotalCap(out_net, ieco::CornerMode::kLate));
  const float slew0 = std::max(
      10e-12f, std::max(timing.pinSlew(p0, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                        timing.pinSlew(p0, ieco::CornerMode::kLate, ieco::RiseFall::kFall)));

  auto predMaxArcDelay = [&](std::string_view in_t) -> float {
    const auto pr = timing.predictCellArc(cur_m, in_t, out_t, out_cap, slew0,
                                          ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const auto pf = timing.predictCellArc(cur_m, in_t, out_t, out_cap, slew0,
                                          ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    float d = 0.0f;
    if (pr.valid && std::isfinite(pr.delay_s)) d = std::max(d, pr.delay_s);
    if (pf.valid && std::isfinite(pf.delay_s)) d = std::max(d, pf.delay_s);
    return d;
  };
  const float d0 = predMaxArcDelay(t0);
  const float cin0 = std::max(0.0f, timing.pinInputCap(p0));

  // O(1) Liberty pre-filter BEFORE touching DesignView / OpenSTA!
  std::vector<ieco::PinId> promising;
  for (size_t j = 1; j < ranked.size(); ++j) {
    const ieco::PinId pj = ranked[j].second;
    const float slkj = ranked[j].first;
    if (design.pinNet(pj) == design.pinNet(p0)) continue;
    if (std::isfinite(slkj) && slkj <= slk0 + std::max(opts.min_gain_s, 0.5e-12f)) continue;
    const std::string_view tj = design.pinTermName(pj);
    if (!areSymmetricTerms(t0, tj)) continue;
    const float dj = predMaxArcDelay(tj);
    const float cinj = std::max(0.0f, timing.pinInputCap(pj));
    const bool faster_arc = (d0 > 0.0f && dj > 0.0f && dj < d0 - 0.5e-12f);
    const bool lower_cap = (cin0 > 0.0f && cinj > 0.0f && cinj < cin0 - 0.05e-15f);
    const bool agg_ops = opts.search.ops || opts.unlock_aggressive_ops;
    // In aligned/aggressive ops mode, also allow pure upstream Elmore/slew asymmetry swaps when slack gap >= 5ps.
    const bool elmore_asymmetry =
        agg_ops && std::isfinite(slkj) && (slkj - slk0 > 5e-12f);
    if (faster_arc || lower_cap || elmore_asymmetry) {
      promising.push_back(pj);
    }
  }

  std::vector<ieco::PinId> watched;
  std::vector<ieco::NetId> local_nets;
  collectIncidentPinsAndNets(design, inst, watched, local_nets);
  const auto base = eval.measureCone(watched, local_nets);

  for (ieco::PinId pj : promising) {
    const ieco::NetId na = design.pinNet(p0);
    const ieco::NetId nb = design.pinNet(pj);
    if (na == nb) continue;
    analysis::LocalConeEvaluator::TrialScope trial(eval, {&inst, 1}, local_nets);
    trial.markEquivalentPinSwapNet(na);
    trial.markEquivalentPinSwapNet(nb);
    if (!design.swapEquivalentPins(inst, p0, pj)) continue;
    const auto after = trial.evaluateTrial(watched, local_nets);
    if (!passesHoldAndDrvGuard(base, after, opts)) continue;
    const float wns_g = after.global_wns - base.global_wns;
    const float cone_g = after.cone_worst_slack - base.cone_worst_slack;
    if (wns_g >= -opts.wns_tolerance_s &&
        (wns_g > opts.min_gain_s || cone_g > opts.min_gain_s)) {
      out.wns_gain_s = wns_g;
      out.tns_gain_s = after.global_tns - base.global_tns;
      out.cone_slack_gain_s = cone_g;
      out.swap_pin_a = p0;
      out.swap_pin_b = pj;
      out.pin_perm.setSingle(p0, pj);
      out.is_tier0 = true;
      if (opts.bonn_cost_model != nullptr) {
        const double orig_slk =
            std::isfinite(opts.active_orig_slack_s) && opts.active_orig_slack_s < 1e10f
                ? static_cast<double>(opts.active_orig_slack_s)
                : static_cast<double>(base.cone_worst_slack);
        const double rem_gap = std::max(0.0, opts.target_slack_s - orig_slk);
        const double cal =
            opts.gain_calibrator ? opts.gain_calibrator->scale(SetupOpClass::kPinSwap) : 1.0;
        const double t_val = opts.bonn_cost_model->evaluateTimingValue(
            opts.cone_weight, static_cast<double>(cone_g) * cal, static_cast<double>(wns_g) * cal,
            0.0, rem_gap, 0.0);
        const auto cb = opts.bonn_cost_model->evaluateCost(0.0, 0.0, 0.0, 0, 1.0);
        out.timing_value_s = t_val;
        out.roi = opts.bonn_cost_model->computeRoi(t_val, cb);
      }
      if (!opts.dry_run) {
        trial.commit();
        out.committed = true;
      }
      return out;
    }
  }

  // 2-pin symmetric group swaps (AOI22/OAI22/AO22/OA22/AOI221): swap (a1,a2) <-> (b1,b2)
  // simultaneously when single-pin swaps didn't find a win (matching Sizer PinSymmetryCache).
  if ((opts.search.ops || opts.unlock_aggressive_ops) && candidates) {
    const auto groups = candidates->symmetricPinGroupPairs(cur_m);
    if (!groups.empty()) {
      auto findPinByTerm = [&](std::string_view term) -> ieco::PinId {
        for (ieco::PinId ip : inputs) {
          if (design.pinTermName(ip) == term) return ip;
        }
        return ieco::kInvalidId;
      };
      for (const auto& grp : groups) {
        const ieco::PinId pa1 = findPinByTerm(grp.a1);
        const ieco::PinId pa2 = findPinByTerm(grp.a2);
        const ieco::PinId pb1 = findPinByTerm(grp.b1);
        const ieco::PinId pb2 = findPinByTerm(grp.b2);
        if (pa1 == ieco::kInvalidId || pa2 == ieco::kInvalidId || pb1 == ieco::kInvalidId ||
            pb2 == ieco::kInvalidId) {
          continue;
        }
        const ieco::NetId na1 = design.pinNet(pa1), na2 = design.pinNet(pa2);
        const ieco::NetId nb1 = design.pinNet(pb1), nb2 = design.pinNet(pb2);
        if ((na1 == nb1 && na2 == nb2) || (na1 == nb2 && na2 == nb1)) continue;
        analysis::LocalConeEvaluator::TrialScope trial(eval, {&inst, 1}, local_nets);
        for (ieco::NetId nn : {na1, na2, nb1, nb2}) trial.markEquivalentPinSwapNet(nn);
        if (!design.swapEquivalentPins(inst, pa1, pb1) ||
            !design.swapEquivalentPins(inst, pa2, pb2)) {
          continue;
        }
        const auto after = trial.evaluateTrial(watched, local_nets);
        if (!passesHoldAndDrvGuard(base, after, opts)) continue;
        const float wns_g = after.global_wns - base.global_wns;
        const float cone_g = after.cone_worst_slack - base.cone_worst_slack;
        if (wns_g >= -opts.wns_tolerance_s &&
            (wns_g > opts.min_gain_s || cone_g > opts.min_gain_s)) {
          out.wns_gain_s = wns_g;
          out.tns_gain_s = after.global_tns - base.global_tns;
          out.cone_slack_gain_s = cone_g;
          out.swap_pin_a = pa1;
          out.swap_pin_b = pb1;
          out.pin_perm.setDouble(pa1, pb1, pa2, pb2);
          out.is_tier0 = true;
          if (opts.bonn_cost_model != nullptr) {
            const double orig_slk =
                std::isfinite(opts.active_orig_slack_s) && opts.active_orig_slack_s < 1e10f
                    ? static_cast<double>(opts.active_orig_slack_s)
                    : static_cast<double>(base.cone_worst_slack);
            const double rem_gap = std::max(0.0, opts.target_slack_s - orig_slk);
            const double cal =
                opts.gain_calibrator ? opts.gain_calibrator->scale(SetupOpClass::kPinSwap) : 1.0;
            const double t_val = opts.bonn_cost_model->evaluateTimingValue(
                opts.cone_weight, static_cast<double>(cone_g) * cal,
                static_cast<double>(wns_g) * cal, 0.0, rem_gap, 0.0);
            const auto cb = opts.bonn_cost_model->evaluateCost(0.0, 0.0, 0.0, 0, 1.0);
            out.timing_value_s = t_val;
            out.roi = opts.bonn_cost_model->computeRoi(t_val, cb);
          }
          if (!opts.dry_run) {
            trial.commit();
            out.committed = true;
          }
          return out;
        }
      }
    }
  }
  return out;
}

std::optional<StructuralProposal> probeCloneInst(ieco::InstId inst,
                                                 analysis::LocalConeEvaluator& eval,
                                                 const SetupOpOptions& opts,
                                                 const CellCandidates* candidates) {
  if (opts.zero_displacement_only) return std::nullopt;
  auto& design = eval.design();
  auto& timing = eval.timing();
  if (!design.isInstAlive(inst) || design.isInstProtected(inst) ||
      design.isInstSequential(inst)) {
    return std::nullopt;
  }
  const ieco::RoutingView* rv = eval.routing().isAttached() ? &eval.routing() : nullptr;
  const double chip_util =
      (eval.abacus() && eval.abacus()->active()) ? eval.abacus()->averageSubrowUtilization() : 0.0;
  if (eval.abacus() && eval.abacus()->active() && chip_util >= opts.max_utilization) {
    return std::nullopt;
  }

  ieco::NetId out_net = ieco::kInvalidId;
  ieco::PinId out_pin = ieco::kInvalidId;
  uint32_t out_pin_count = 0;
  for (ieco::PinId p : design.instPins(inst)) {
    if (design.pinDir(p) == ieco::PinDir::kOutput) {
      ++out_pin_count;
      if (out_pin == ieco::kInvalidId) {
        out_pin = p;
        out_net = design.pinNet(p);
      }
    }
  }
  if (out_pin_count != 1 || out_net == ieco::kInvalidId || design.isClockNet(out_net) ||
      design.isDontTouchNet(out_net) || timing.isClockNet(out_net) ||
      isProtectedClockCombInst(design, timing, inst)) {
    return std::nullopt;
  }
  // Protect dont_touch and clock input nets before probing CloneGate.
  for (ieco::PinId p : design.instPins(inst)) {
    if (!design.isPinAlive(p) || p == out_pin) continue;
    const ieco::NetId in_n = design.pinNet(p);
    if (in_n == ieco::kInvalidId) continue;
    if (!design.isNetAlive(in_n) || design.isClockNet(in_n) || design.isDontTouchNet(in_n) ||
        timing.isClockNet(in_n)) {
      return std::nullopt;
    }
  }

  std::vector<ieco::PinId> sinks;
  for (ieco::PinId p : design.netPins(out_net)) {
    if (p != out_pin && design.isPinAlive(p)) sinks.push_back(p);
  }
  const bool agg_ops = opts.search.ops || opts.unlock_aggressive_ops;
  const size_t min_clone_fo = agg_ops ? 2u : 4u;
  if (sinks.size() < min_clone_fo) return std::nullopt;

  // High-density bottleneck filter (commit 658d6b6): on dense blocks (>= 88% util
  // or opts.dense_clone_bottlenecks_only), unlock CloneGate ONLY for drive-saturated
  // or heavy-wire bottleneck gates (stage_delay >= 120 ps) so dense rows never swell
  // while single-stage 200-400ps walls can still be broken!
  bool drive_saturated = false;
  bool heavy_wire = false;
  float stage_delay_s = 0.0f;
  {
    const float max_cap = timing.pinMaxCapLimit(out_pin);
    const float ncap = timing.netTotalCap(out_net, ieco::CornerMode::kLate);
    if (std::isfinite(max_cap) && max_cap > 0.0f && std::isfinite(ncap) && ncap > 0.60f * max_cap) {
      drive_saturated = true;
    }
    if (!drive_saturated && candidates) {
      const auto up_cands = candidates->upsizeCandidates(design.instMaster(inst), false, 2);
      if (up_cands.empty()) drive_saturated = true;
    }
    float max_elmore = 0.0f;
    float sum_sink_pin_cap = 0.0f;
    for (ieco::PinId p : sinks) {
      const float e = std::max(timing.elmoreDelay(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                               timing.elmoreDelay(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
      if (std::isfinite(e)) max_elmore = std::max(max_elmore, e);
      const float pc = timing.pinInputCap(p);
      if (std::isfinite(pc) && pc > 0.0f) sum_sink_pin_cap += pc;
    }
    const float wire_cap_f =
        std::isfinite(ncap) ? std::max(0.0f, ncap - sum_sink_pin_cap) : 0.0f;
    // On advanced nodes wire penalty appears as Elmore delay (>= 40ps); on 55nm-class
    // nodes wire R is tiny (~1ps) and long-wire penalty enters via wire capacitance
    // (>= 15fF) or high total load on high-fanout nets (>= 35% max_cap, fanout >= 6).
    if (max_elmore >= 40e-12f || wire_cap_f >= 15e-15f ||
        (std::isfinite(max_cap) && max_cap > 0.0f && std::isfinite(ncap) &&
         ncap >= 0.35f * max_cap && sinks.size() >= 6)) {
      heavy_wire = true;
    }
    const float out_arr = std::max(
        timing.pinArrival(out_pin, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
        timing.pinArrival(out_pin, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
    float max_in_arr = -std::numeric_limits<float>::infinity();
    for (ieco::PinId p : design.instPins(inst)) {
      if (design.pinDir(p) == ieco::PinDir::kInput && design.isPinAlive(p)) {
        const float ia = std::max(
            timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
            timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
        if (std::isfinite(ia)) max_in_arr = std::max(max_in_arr, ia);
      }
    }
    if (std::isfinite(out_arr) && std::isfinite(max_in_arr) && out_arr > max_in_arr) {
      stage_delay_s = out_arr - max_in_arr;
    }
  }
  const bool high_chip_util = (chip_util >= 0.88) || opts.dense_clone_bottlenecks_only;
  const bool severe_clone_need = (drive_saturated || heavy_wire) && (stage_delay_s >= 120e-12f);
  if (!opts.use_gr_routes && high_chip_util && !severe_clone_need) {
    return std::nullopt;
  }

  // Sort sinks by slack (worst first) and generate candidate sink partitions.
  std::sort(sinks.begin(), sinks.end(), [&](ieco::PinId a, ieco::PinId b) {
    return timing.pinWorstSlack(a, ieco::CornerMode::kLate) <
           timing.pinWorstSlack(b, ieco::CornerMode::kLate);
  });
  const int32_t dbu = std::max(1, design.dbuPerMicron());
  std::vector<std::vector<ieco::PinId>> partitions;
  {
    const size_t split = std::max<size_t>(1, sinks.size() / 2);
    partitions.emplace_back(sinks.begin() + static_cast<std::ptrdiff_t>(split), sinks.end());
  }
  if (agg_ops && sinks.size() >= 3) {
    // Partition 2: keep-1 critical sink on orig, move all other loads onto clone!
    partitions.emplace_back(sinks.begin() + 1, sinks.end());
    // Partition 3: slack-cliff (+30ps from worst sink)
    const float w0 = timing.pinWorstSlack(sinks.front(), ieco::CornerMode::kLate);
    if (std::isfinite(w0)) {
      std::vector<ieco::PinId> cliff;
      for (size_t i = 1; i < sinks.size(); ++i) {
        const float si = timing.pinWorstSlack(sinks[i], ieco::CornerMode::kLate);
        if (!std::isfinite(si) || si > w0 + 30e-12f) cliff.push_back(sinks[i]);
      }
      if (!cliff.empty() && cliff.size() < sinks.size()) partitions.push_back(std::move(cliff));
    }
    // Partition 4: spatial X/Y median split (along wider bounding box axis)
    int32_t minx = std::numeric_limits<int32_t>::max(), maxx = std::numeric_limits<int32_t>::min();
    int32_t miny = std::numeric_limits<int32_t>::max(), maxy = std::numeric_limits<int32_t>::min();
    for (ieco::PinId p : sinks) {
      const auto loc = design.pinLocation(p);
      minx = std::min(minx, loc.x); maxx = std::max(maxx, loc.x);
      miny = std::min(miny, loc.y); maxy = std::max(maxy, loc.y);
    }
    const bool split_x = (maxx - minx) >= (maxy - miny);
    std::vector<ieco::PinId> spat = sinks;
    std::sort(spat.begin(), spat.end(), [&](ieco::PinId a, ieco::PinId b) {
      const auto la = design.pinLocation(a), lb = design.pinLocation(b);
      return split_x ? (la.x < lb.x) : (la.y < lb.y);
    });
    const size_t half = spat.size() / 2;
    std::vector<ieco::PinId> hi(spat.begin() + static_cast<std::ptrdiff_t>(half), spat.end());
    if (!hi.empty() && hi.size() < sinks.size()) partitions.push_back(std::move(hi));
    // Deduplicate identical partitions (by sorted pin sets)
    std::vector<std::vector<ieco::PinId>> uniq;
    for (auto& pt : partitions) {
      std::vector<ieco::PinId> key = pt;
      std::sort(key.begin(), key.end());
      bool dup = false;
      for (const auto& u : uniq) {
        std::vector<ieco::PinId> uk = u;
        std::sort(uk.begin(), uk.end());
        if (uk == key) { dup = true; break; }
      }
      if (!dup && !pt.empty() && pt.size() < sinks.size()) uniq.push_back(std::move(pt));
    }
    partitions = std::move(uniq);
  }
  if (partitions.empty()) return std::nullopt;

  auto computeCloneLoc = [&](const std::vector<ieco::PinId>& mv,
                             ieco::PointDbu& out_loc) -> bool {
    int64_t sx = 0, sy = 0;
    for (ieco::PinId p : mv) {
      const auto loc = design.pinLocation(p);
      sx += loc.x;
      sy += loc.y;
    }
    ieco::PointDbu loc{static_cast<int32_t>(sx / static_cast<int64_t>(mv.size())),
                       static_cast<int32_t>(sy / static_cast<int64_t>(mv.size()))};
    if (eval.abacus() && eval.abacus()->active()) {
      const int search_rad = (high_chip_util && severe_clone_need) ? (18 * dbu) : (12 * dbu);
      const double target_dens = (high_chip_util && severe_clone_need) ? 0.90 : 0.84;
      const double max_local_dens = (high_chip_util && severe_clone_need) ? 0.965 : 0.92;
      int tx = loc.x, ty = loc.y;
      if (eval.abacus()->findLowDensityTarget(loc.x, loc.y,
                                              design.masterSize(design.instMaster(inst)).w,
                                              search_rad, target_dens, tx, ty)) {
        loc = {tx, ty};
      }
      if (eval.abacus()->localDensityAt(loc.x, loc.y, 6 * dbu, 2) > max_local_dens) {
        return false;
      }
    }
    if (opts.use_gr_routes && rv != nullptr && rv->congestionOverflowAt(loc) > 0.5f) {
      return false;
    }
    out_loc = loc;
    return true;
  };

  std::vector<ieco::PinId> watched;
  std::vector<ieco::NetId> local_nets;
  collectIncidentPinsAndNets(design, inst, watched, local_nets);
  std::vector<ieco::PinId> sib_watched;
  bool has_large_in = false;
  if (opts.bonn_cost_model != nullptr) {
    collectSiblingInputPins(design, inst, sib_watched, has_large_in);
  }
  const double base_sib_tns =
      (opts.bonn_cost_model != nullptr)
          ? measureNegativeSlackSum(design, timing, sib_watched)
          : 0.0;
  const auto base = eval.measureCone(watched, local_nets);
  const auto eval_base = (opts.use_gr_routes && rv != nullptr)
                             ? eval.measureSteinerBaseline({&inst, 1}, watched, local_nets)
                             : base;

  const ieco::MasterId orig_m = design.instMaster(inst);
  // Build (orig_master, clone_master) co-sizing pairs:
  // Supports symmetric downsize (X8->X4+X4), LVT upgrade, and asymmetric (fast orig + smaller clone).
  std::vector<std::pair<ieco::MasterId, ieco::MasterId>> master_pairs;
  if (candidates) {
    const auto down = candidates->downsizeCandidates(orig_m, /*zero_disp_only=*/false, 1);
    const ieco::MasterId down_m = (!down.empty() && down[0] != orig_m) ? down[0] : ieco::kInvalidId;
    if (down_m != ieco::kInvalidId) {
      master_pairs.emplace_back(down_m, down_m);
    }
    if (agg_ops) {
      // Fastest-VT same-footprint upgrade for orig + downsized clone (asymmetric LVT split!)
      ieco::MasterId fast_vt = orig_m;
      const auto vt_cands = candidates->sameDriveVtCandidates(orig_m);
      if (!vt_cands.empty()) {
        const auto* c_cur = candidates->info(orig_m);
        const auto* c_vt = candidates->info(vt_cands.front());
        if (c_cur && c_vt && c_vt->vt_rank > c_cur->vt_rank) fast_vt = vt_cands.front();
      }
      if (down_m != ieco::kInvalidId) {
        master_pairs.emplace_back(fast_vt, down_m);
      }
      if (fast_vt != orig_m) {
        master_pairs.emplace_back(fast_vt, fast_vt);
      }
      // On whitespace-rich dies (<86% util), try upsized critical branch + smaller/orig clone!
      if (chip_util < 0.86) {
        const auto ups = candidates->upsizeCandidates(orig_m, /*zero_disp_only=*/false, 3);
        ieco::MasterId up_m = ieco::kInvalidId;
        for (ieco::MasterId um : ups) {
          if (um != orig_m && um != fast_vt) { up_m = um; break; }
        }
        if (up_m != ieco::kInvalidId) {
          master_pairs.emplace_back(up_m, down_m != ieco::kInvalidId ? down_m : orig_m);
        }
      }
    }
  }
  master_pairs.emplace_back(orig_m, orig_m);

  const int64_t max_clone_neighbor_disp =
      static_cast<int64_t>(std::max(1, design.rowHeightDbu())) * (opts.use_gr_routes ? 8 : 12);
  const float min_clone_gain =
      std::max(opts.min_gain_s, opts.use_gr_routes ? (agg_ops ? 2.5e-12f : 6e-12f) : 1e-12f);
  const double inv_dbu2 = 1.0 / (static_cast<double>(dbu) * static_cast<double>(dbu));
  const auto orig_sz = design.masterSize(orig_m);
  const double orig_area_um2 = static_cast<double>(orig_sz.w) * orig_sz.h * inv_dbu2;
  const double orig_leak = timing.cellLeakagePowerW(orig_m);

  std::optional<StructuralProposal> best_prop;
  double best_pair_score = -1e18;

  for (const auto& moved_sinks : partitions) {
    ieco::PointDbu clone_loc{};
    if (!computeCloneLoc(moved_sinks, clone_loc)) continue;
    const float field_mult =
        opts.field_port ? opts.field_port->localAreaPenaltyFactor(clone_loc) : 1.0f;

    for (const auto& [om, pm] : master_pairs) {
      analysis::LocalConeEvaluator::TrialScope trial(eval, {&inst, 1}, local_nets);
      trial.trackAllIncidentOriginalNets(inst);
      const ieco::InstId cloned = design.cloneInst(inst, moved_sinks, clone_loc, "eco_clone");
      if (cloned == ieco::kInvalidId) continue;

      bool resize_ok = true;
      if (om != orig_m) resize_ok = resize_ok && design.replaceMaster(inst, om);
      if (pm != orig_m) resize_ok = resize_ok && design.replaceMaster(cloned, pm);
      if (!resize_ok) continue;

      std::vector<ieco::NetId> extra_nets = local_nets;
      for (ieco::PinId p : design.instPins(cloned)) {
        if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kOutput) continue;
        const ieco::NetId cn = design.pinNet(p);
        if (cn != ieco::kInvalidId && cn != out_net) {
          trial.trackCreatedNet(cn);
          extra_nets.push_back(cn);
        }
      }
      if (eval.abacus()) {
        if (om != orig_m && design.masterSize(om).w != orig_sz.w) {
          eval.abacus()->resizeCell(inst, design.masterSize(om).w);
        }
        eval.abacus()->insertCell(cloned, clone_loc.x, clone_loc.y);
        if (!trial.flushAbacusMoves()) continue;
        if (trial.maxAbacusDisplacementDbu() > max_clone_neighbor_disp) continue;
      }

      auto after = trial.evaluateTrial(watched, extra_nets);
      ieco::MasterId final_om = om;
      ieco::MasterId final_pm = pm;
      // Only spend frozen-cone polish trials on already-promising clone pairs (cuts STA trials ~8x!).
      if ((opts.search.polish || agg_ops) && candidates &&
          (after.cone_worst_slack > eval_base.cone_worst_slack + 0.5e-12f ||
           after.global_wns > eval_base.global_wns + 0.5e-12f)) {
        const std::array<ieco::InstId, 2> p_insts{inst, cloned};
        after = polishFrozenConeInTrial(eval, trial, p_insts, watched, extra_nets, eval_base,
                                        after, *candidates, opts, /*max_passes=*/1);
        final_om = design.instMaster(inst);
        final_pm = design.instMaster(cloned);
      }
      const bool drv_ratio_ok =
          !opts.use_gr_routes ||
          (after.worst_slew_ratio <= std::max(eval_base.worst_slew_ratio + 0.03f, 0.96f) &&
           after.worst_cap_ratio <= std::max(eval_base.worst_cap_ratio + 0.03f, 0.97f));
      if (!drv_ratio_ok || !passesHoldAndDrvGuard(eval_base, after, opts)) continue;
      const float wns_g = after.global_wns - eval_base.global_wns;
      const float tns_g = after.global_tns - eval_base.global_tns;
      const float cone_g = after.cone_worst_slack - eval_base.cone_worst_slack;
      const bool drv_win =
          (after.totalLocalDrv() < eval_base.totalLocalDrv()) ||
          (base.totalLocalDrv() > 0 && after.totalLocalDrv() < base.totalLocalDrv() &&
           after.worst_slew_ratio <= 0.90f && after.worst_cap_ratio <= 0.90f);
      if (wns_g < -opts.wns_tolerance_s ||
          !(wns_g > min_clone_gain || cone_g > min_clone_gain || drv_win)) {
        continue;
      }

      const auto om_sz = design.masterSize(final_om);
      const auto pm_sz = design.masterSize(final_pm);
      const double om_area_um2 = static_cast<double>(om_sz.w) * om_sz.h * inv_dbu2;
      const double pm_area_um2 = static_cast<double>(pm_sz.w) * pm_sz.h * inv_dbu2;
      const double d_area = (om_area_um2 + pm_area_um2) - orig_area_um2;
      const double d_leak =
          timing.cellLeakagePowerW(final_om) + timing.cellLeakagePowerW(final_pm) - orig_leak;
      const double tot_disp_um =
          static_cast<double>(trial.totalAbacusDisplacementDbu()) / static_cast<double>(dbu);

      double sc = 0.0;
      double t_val = 0.0;
      double sib_tns_delta = 0.0;
      bool is_tier0 = false;
      if (opts.bonn_cost_model != nullptr) {
        sib_tns_delta = measureNegativeSlackSum(design, timing, sib_watched) - base_sib_tns;
        const double orig_slk =
            std::isfinite(opts.active_orig_slack_s) && opts.active_orig_slack_s < 1e10f
                ? static_cast<double>(opts.active_orig_slack_s)
                : static_cast<double>(eval_base.cone_worst_slack);
        const double rem_gap = std::max(0.0, opts.target_slack_s - orig_slk);
        const double cal =
            opts.gain_calibrator ? opts.gain_calibrator->scale(SetupOpClass::kClone) : 1.0;
        t_val = opts.bonn_cost_model->evaluateTimingValue(
            opts.cone_weight, static_cast<double>(cone_g) * cal, static_cast<double>(wns_g) * cal,
            sib_tns_delta, rem_gap, 0.0);
        if (t_val <= 0.0 && !drv_win) continue;
        if (drv_win && t_val <= 0.0) t_val = std::max<double>(min_clone_gain, 5e-12);
        const auto cb = opts.bonn_cost_model->evaluateCost(d_area, d_leak, tot_disp_um, 1,
                                                           static_cast<double>(field_mult));
        is_tier0 = cb.is_tier0;
        sc = opts.bonn_cost_model->computeRoi(t_val, cb);
        if (!drv_win && !is_tier0 && sc < opts.roi_shadow_price_s) continue;
      } else {
        const double area_bonus = (final_pm != orig_m) ? (high_chip_util ? 12e-12 : 4e-12) : 0.0;
        sc = std::max(static_cast<double>(wns_g), static_cast<double>(cone_g)) + area_bonus;
        t_val = sc;
      }

      if (sc > best_pair_score) {
        best_pair_score = sc;
        StructuralProposal prop;
        prop.kind = StructuralProposalKind::kCloneGate;
        prop.op_class = SetupOpClass::kClone;
        prop.primary_inst = inst;
        prop.primary_net = out_net;
        prop.touched_insts = {inst};
        prop.touched_nets = local_nets;
        for (ieco::PinId p : design.instPins(inst)) {
          if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput ||
              timing.isClockPin(p)) {
            continue;
          }
          const ieco::NetId in_n = design.pinNet(p);
          if (in_n == ieco::kInvalidId || !design.isNetAlive(in_n) || design.isClockNet(in_n)) {
            continue;
          }
          const float cur_c = std::max(
              timing.pinInputCap(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
              timing.pinInputCap(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
          const float om_c = std::max(
              timing.masterPinCap(final_om, design.pinTermName(p), ieco::CornerMode::kLate,
                                  ieco::RiseFall::kRise),
              timing.masterPinCap(final_om, design.pinTermName(p), ieco::CornerMode::kLate,
                                  ieco::RiseFall::kFall));
          const float pm_c = std::max(
              timing.masterPinCap(final_pm, design.pinTermName(p), ieco::CornerMode::kLate,
                                  ieco::RiseFall::kRise),
              timing.masterPinCap(final_pm, design.pinTermName(p), ieco::CornerMode::kLate,
                                  ieco::RiseFall::kFall));
          if (std::isfinite(cur_c) && std::isfinite(om_c) && std::isfinite(pm_c)) {
            prop.upstream_cap_deltas.emplace_back(in_n, (om_c + pm_c) - cur_c);
          }
        }
        prop.clone_orig_master = final_om;
        prop.clone_pair_master = final_pm;
        prop.clone_moved_sinks = moved_sinks;
        prop.target_loc = clone_loc;
        prop.wns_gain_s = wns_g;
        prop.tns_gain_s = tns_g;
        prop.out_gain_s = cone_g;
        prop.sib_tns_delta_s = sib_tns_delta;
        prop.area_delta_um2 = d_area;
        prop.leak_delta_w = d_leak;
        prop.total_disp_um = tot_disp_um;
        prop.inserted_buffers = 1;
        prop.drv_win = drv_win;
        prop.is_tier0 = is_tier0;
        prop.timing_value_s = t_val;
        prop.roi = sc;
        best_prop = std::move(prop);
      }
    }
  }
  return best_prop;
}

SetupOpOutcome tryCloneInst(ieco::InstId inst, analysis::LocalConeEvaluator& eval,
                            const SetupOpOptions& opts,
                            const CellCandidates* candidates) {
  auto prop = probeCloneInst(inst, eval, opts, candidates);
  if (!prop) return {};
  if (opts.dry_run) {
    SetupOpOutcome out;
    out.wns_gain_s = prop->wns_gain_s;
    out.tns_gain_s = prop->tns_gain_s;
    out.cone_slack_gain_s = prop->out_gain_s;
    out.chosen_master = prop->clone_pair_master;
    out.area_delta_um2 = prop->area_delta_um2;
    out.leak_delta_w = prop->leak_delta_w;
    out.total_disp_um = prop->total_disp_um;
    out.sib_tns_delta_s = prop->sib_tns_delta_s;
    out.timing_value_s = prop->timing_value_s;
    out.roi = prop->roi;
    out.is_tier0 = prop->is_tier0;
    return out;
  }
  analysis::TechDesignScale dummy_scale;
  return applyStructuralProposal(*prop, eval, dummy_scale, opts);
}

std::optional<StructuralProposal> probeMoveInstTowardCriticalCenter(
    ieco::InstId inst, analysis::LocalConeEvaluator& eval, const SetupOpOptions& opts) {
  if (opts.zero_displacement_only) return std::nullopt;
  auto& design = eval.design();
  auto& timing = eval.timing();
  if (!design.isInstAlive(inst) || design.isInstProtected(inst) ||
      design.isInstSequential(inst)) {
    return std::nullopt;
  }
  const ieco::RoutingView* rv = eval.routing().isAttached() ? &eval.routing() : nullptr;

  const auto cur_loc = design.instLocation(inst);
  const int64_t row_h = std::max<int64_t>(1, design.rowHeightDbu());
  const int32_t dbu = std::max(1, design.dbuPerMicron());

  double wx = 0.0, wy = 0.0, wsum = 0.0;
  uint32_t in_cnt = 0;
  uint32_t out_sinks = 0;
  float max_incident_elmore = 0.0f;
  int64_t max_span_dbu = 0;
  for (ieco::PinId p : design.instPins(inst)) {
    const ieco::NetId n = design.pinNet(p);
    if (n == ieco::kInvalidId || !design.isNetAlive(n) || design.isClockNet(n)) continue;
    if (design.pinDir(p) == ieco::PinDir::kInput) {
      ++in_cnt;
      const float e = std::max(timing.elmoreDelay(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                               timing.elmoreDelay(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
      if (std::isfinite(e)) max_incident_elmore = std::max(max_incident_elmore, e);
      const ieco::PinId dp = design.netDriverPin(n);
      if (dp != ieco::kInvalidId && dp != p) {
        const auto loc = design.pinLocation(dp);
        const int64_t sp = std::abs(static_cast<int64_t>(loc.x) - static_cast<int64_t>(cur_loc.x)) +
                           std::abs(static_cast<int64_t>(loc.y) - static_cast<int64_t>(cur_loc.y));
        max_span_dbu = std::max(max_span_dbu, sp);
        const float sl = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
        const double w = (std::isfinite(sl) && sl < 0.0f) ? 3.0 : 1.0;
        wx += w * loc.x;
        wy += w * loc.y;
        wsum += w;
      }
    } else if (design.pinDir(p) == ieco::PinDir::kOutput) {
      for (ieco::PinId sp : design.netPins(n)) {
        if (sp == p || !design.isPinAlive(sp)) continue;
        ++out_sinks;
        const float e = std::max(
            timing.elmoreDelay(sp, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
            timing.elmoreDelay(sp, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
        if (std::isfinite(e)) max_incident_elmore = std::max(max_incident_elmore, e);
        const auto loc = design.pinLocation(sp);
        const int64_t span =
            std::abs(static_cast<int64_t>(loc.x) - static_cast<int64_t>(cur_loc.x)) +
            std::abs(static_cast<int64_t>(loc.y) - static_cast<int64_t>(cur_loc.y));
        max_span_dbu = std::max(max_span_dbu, span);
        const float sl = timing.pinWorstSlack(sp, ieco::CornerMode::kLate);
        const double w = (std::isfinite(sl) && sl < 0.0f) ? 3.0 : 0.5;
        wx += w * loc.x;
        wy += w * loc.y;
        wsum += w;
      }
    }
  }
  if (wsum <= 0.0) return std::nullopt;
  // Do not rip up high-fanin/high-fanout hubs or shuffle short already-local gates in Post-GR.
  if (in_cnt > 6 || out_sinks > 8) return std::nullopt;
  if (opts.use_gr_routes && rv != nullptr && max_incident_elmore < 20e-12f &&
      max_span_dbu < row_h * 20) {
    return std::nullopt;
  }

  const int64_t max_move = row_h * (opts.search.ops ? 12 : 6);
  const int32_t raw_tx = static_cast<int32_t>(std::llround(wx / wsum));
  const int32_t raw_ty = static_cast<int32_t>(std::llround(wy / wsum));
  const int64_t full_dx = static_cast<int64_t>(raw_tx) - static_cast<int64_t>(cur_loc.x);
  const int64_t full_dy = static_cast<int64_t>(raw_ty) - static_cast<int64_t>(cur_loc.y);
  const int64_t raw_dist = std::abs(full_dx) + std::abs(full_dy);
  if (raw_dist < std::max(1, design.siteWidthDbu()) * 2) return std::nullopt;

  // Test 3 step fractions {0.45, 0.75, 0.95} under aligned ops (matching Sizer GateMove).
  std::vector<double> step_fracs;
  if (opts.search.ops) {
    step_fracs = {0.45, 0.75, 0.95};
  } else {
    step_fracs = {1.0};
  }

  std::vector<ieco::PinId> watched;
  std::vector<ieco::NetId> local_nets;
  collectIncidentPinsAndNets(design, inst, watched, local_nets);
  const auto base = eval.measureCone(watched, local_nets);
  const int64_t max_nb_disp = row_h * (rv != nullptr ? 8 : 14);
  const float min_mv_gain =
      std::max(opts.min_gain_s, (opts.use_gr_routes && rv != nullptr)
                                    ? (opts.search.ops ? 3e-12f : 8e-12f)
                                    : 1e-12f);

  std::optional<StructuralProposal> best_mv;
  for (double frac : step_fracs) {
    int64_t dx = static_cast<int64_t>(std::llround(static_cast<double>(full_dx) * frac));
    int64_t dy = static_cast<int64_t>(std::llround(static_cast<double>(full_dy) * frac));
    const int64_t d_step = std::abs(dx) + std::abs(dy);
    if (d_step > max_move && d_step > 0) {
      const double s = static_cast<double>(max_move) / static_cast<double>(d_step);
      dx = static_cast<int64_t>(std::llround(static_cast<double>(dx) * s));
      dy = static_cast<int64_t>(std::llround(static_cast<double>(dy) * s));
    }
    const ieco::PointDbu target{cur_loc.x + static_cast<int32_t>(dx),
                                cur_loc.y + static_cast<int32_t>(dy)};
    const int64_t dist = std::abs(static_cast<int64_t>(target.x - cur_loc.x)) +
                         std::abs(static_cast<int64_t>(target.y - cur_loc.y));
    if (dist < std::max(1, design.siteWidthDbu()) * 2) continue;
    if (opts.use_gr_routes && rv != nullptr && rv->congestionOverflowAt(target) > 0.5f) continue;
    if (opts.field_port && opts.field_port->utilizationAt(target) > 0.94f) continue;
    if (eval.abacus() && eval.abacus()->active() &&
        eval.abacus()->localDensityAt(target.x, target.y, 6 * dbu, 2) > 0.94) continue;

    analysis::LocalConeEvaluator::TrialScope trial(eval, {&inst, 1}, local_nets);
    if (eval.abacus()) {
      eval.abacus()->moveCell(inst, target.x, target.y);
      if (!trial.flushAbacusMoves()) continue;
      if (trial.maxAbacusDisplacementDbu() > max_nb_disp) continue;
    } else {
      if (!design.moveInst(inst, target, design.instOrient(inst))) continue;
    }
    const auto after = trial.evaluateTrial(watched, local_nets);
    if (!passesHoldAndDrvGuard(base, after, opts)) continue;
    const float wns_g = after.global_wns - base.global_wns;
    const float cone_g = after.cone_worst_slack - base.cone_worst_slack;
    if (wns_g < -opts.wns_tolerance_s || !(wns_g > min_mv_gain || cone_g > min_mv_gain)) continue;

    const double tot_disp_um =
        eval.abacus() ? (static_cast<double>(trial.totalAbacusDisplacementDbu()) /
                         static_cast<double>(dbu))
                      : (static_cast<double>(dist) / static_cast<double>(dbu));

    StructuralProposal prop;
    prop.kind = StructuralProposalKind::kGateMove;
    prop.op_class = SetupOpClass::kGateMove;
    prop.primary_inst = inst;
    prop.touched_insts = {inst};
    prop.touched_nets = local_nets;
    prop.target_loc = target;
    prop.wns_gain_s = wns_g;
    prop.tns_gain_s = after.global_tns - base.global_tns;
    prop.out_gain_s = cone_g;
    prop.total_disp_um = tot_disp_um;
    prop.is_tier0 = true;
    if (opts.bonn_cost_model != nullptr) {
      const double orig_slk =
          std::isfinite(opts.active_orig_slack_s) && opts.active_orig_slack_s < 1e10f
              ? static_cast<double>(opts.active_orig_slack_s)
              : static_cast<double>(base.cone_worst_slack);
      const double rem_gap = std::max(0.0, opts.target_slack_s - orig_slk);
      const double cal =
          opts.gain_calibrator ? opts.gain_calibrator->scale(SetupOpClass::kGateMove) : 1.0;
      const double t_val = opts.bonn_cost_model->evaluateTimingValue(
          opts.cone_weight, static_cast<double>(cone_g) * cal, static_cast<double>(wns_g) * cal,
          0.0, rem_gap, 0.0);
      if (t_val <= 0.0) continue;
      const auto cb = opts.bonn_cost_model->evaluateCost(0.0, 0.0, tot_disp_um, 0, 1.0);
      prop.timing_value_s = t_val;
      prop.roi = opts.bonn_cost_model->computeRoi(t_val, cb);
      prop.is_tier0 = cb.is_tier0;
    } else {
      prop.timing_value_s = std::max(static_cast<double>(wns_g), static_cast<double>(cone_g));
      prop.roi = prop.timing_value_s;
    }
    if (!best_mv || prop.roi > best_mv->roi) best_mv = std::move(prop);
  }
  return best_mv;
}

SetupOpOutcome tryMoveInstTowardCriticalCenter(ieco::InstId inst,
                                               analysis::LocalConeEvaluator& eval,
                                               const SetupOpOptions& opts) {
  auto prop = probeMoveInstTowardCriticalCenter(inst, eval, opts);
  if (!prop) return {};
  if (opts.dry_run) {
    SetupOpOutcome out;
    out.wns_gain_s = prop->wns_gain_s;
    out.tns_gain_s = prop->tns_gain_s;
    out.cone_slack_gain_s = prop->out_gain_s;
    out.total_disp_um = prop->total_disp_um;
    out.timing_value_s = prop->timing_value_s;
    out.roi = prop->roi;
    out.is_tier0 = prop->is_tier0;
    return out;
  }
  analysis::TechDesignScale dummy_scale;
  return applyStructuralProposal(*prop, eval, dummy_scale, opts);
}

namespace {

uint32_t upstreamRepeaterDepth(const ieco::DesignView& design, const ieco::TimingView& timing,
                               ieco::InstId drv_inst, uint32_t cap = 4u) {
  uint32_t depth = 0u;
  ieco::InstId cur = drv_inst;
  std::unordered_set<ieco::InstId> visited;
  while (cur != ieco::kInvalidId && design.isInstAlive(cur) && depth < cap &&
         visited.insert(cur).second) {
    const ieco::MasterId mid = design.instMaster(cur);
    if (!timing.isMasterBuffer(mid) && !timing.isMasterInverter(mid)) break;
    ++depth;
    ieco::NetId in_net = ieco::kInvalidId;
    for (ieco::PinId p : design.instPins(cur)) {
      if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kInput) {
        in_net = design.pinNet(p);
        break;
      }
    }
    if (in_net == ieco::kInvalidId || !design.isNetAlive(in_net)) break;
    const ieco::PinId up_dp = design.netDriverPin(in_net);
    if (up_dp == ieco::kInvalidId || design.pinIsIoPort(up_dp)) break;
    cur = design.pinInst(up_dp);
  }
  return depth;
}

uint32_t downstreamRepeaterDepth(
    const ieco::DesignView& design, const ieco::TimingView& timing, ieco::PinId sink_pin,
    uint32_t cap = 4u, float crit_band_s = std::numeric_limits<float>::infinity(),
    uint32_t max_visits = 64u) {
  if (sink_pin == ieco::kInvalidId || !design.isPinAlive(sink_pin) ||
      design.pinIsIoPort(sink_pin)) {
    return 0u;
  }
  const ieco::InstId root = design.pinInst(sink_pin);
  if (root == ieco::kInvalidId || !design.isInstAlive(root)) return 0u;
  const ieco::MasterId rmid = design.instMaster(root);
  if (!timing.isMasterBuffer(rmid) && !timing.isMasterInverter(rmid)) return 0u;

  std::unordered_set<ieco::InstId> visited;
  uint32_t visits = 0u;
  std::function<uint32_t(ieco::InstId, uint32_t)> dfs = [&](ieco::InstId inst,
                                                            uint32_t cur_d) -> uint32_t {
    if (cur_d >= cap || visits >= max_visits || !visited.insert(inst).second) return cur_d;
    ++visits;
    uint32_t best = cur_d;
    for (ieco::PinId p : design.instPins(inst)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kOutput) continue;
      const ieco::NetId out_n = design.pinNet(p);
      if (out_n == ieco::kInvalidId || !design.isNetAlive(out_n)) continue;
      const auto out_pins = design.netPins(out_n);
      const size_t out_fo = out_pins.size() > 0 ? (out_pins.size() - 1u) : 0u;
      for (ieco::PinId np : out_pins) {
        if (np == p || !design.isPinAlive(np) || design.pinIsIoPort(np)) continue;
        // Follow only critical/near-critical continuations (or small-fanout serial links <= 4)
        // so a deep relaxed sibling branch never overcounts critical serial depth!
        if (out_fo > 4u && std::isfinite(crit_band_s)) {
          const float sl = timing.pinWorstSlack(np, ieco::CornerMode::kLate);
          if (std::isfinite(sl) && sl > crit_band_s) continue;
        }
        const ieco::InstId nxt = design.pinInst(np);
        if (nxt == ieco::kInvalidId || !design.isInstAlive(nxt)) continue;
        const ieco::MasterId nm = design.instMaster(nxt);
        if (timing.isMasterBuffer(nm) || timing.isMasterInverter(nm)) {
          best = std::max(best, dfs(nxt, cur_d + 1u));
          if (best >= cap || visits >= max_visits) return best;
        }
      }
    }
    return best;
  };
  return dfs(root, 1u);
}

uint32_t computeBufferTreePlanDepth(const ieco::BufferTreePlan& plan,
                                    std::vector<uint32_t>* out_node_depths = nullptr) {
  const size_t nn = plan.nodes.size();
  if (out_node_depths) out_node_depths->assign(nn, 1u);
  if (nn == 0u) return 0u;
  std::vector<uint32_t> indeg(nn, 0u);
  for (size_t i = 0; i < nn; ++i) {
    for (size_t ch : plan.nodes[i].children) {
      if (ch < nn) ++indeg[ch];
    }
  }
  std::vector<uint32_t> depth_from_root(nn, 1u);
  std::queue<size_t> bfs;
  for (size_t i = 0; i < nn; ++i) {
    if (indeg[i] == 0u) bfs.push(i);
  }
  uint32_t plan_depth = 1u;
  size_t visited_cnt = 0u;
  while (!bfs.empty() && visited_cnt <= nn * 2u) {
    const size_t u = bfs.front();
    bfs.pop();
    ++visited_cnt;
    plan_depth = std::max(plan_depth, depth_from_root[u]);
    for (size_t ch : plan.nodes[u].children) {
      if (ch >= nn) continue;
      depth_from_root[ch] = std::max(depth_from_root[ch], depth_from_root[u] + 1u);
      if (indeg[ch] > 0u && --indeg[ch] == 0u) bfs.push(ch);
    }
  }
  if (out_node_depths) *out_node_depths = std::move(depth_from_root);
  return plan_depth;
}

// A buffer at a weak gate output can reduce delay even with no slack-rich
// branch. Keep this distinct from adding another stage to an existing chain.
bool eligibleVgDriver(const ieco::DesignView& design, const ieco::TimingView& timing,
                      ieco::InstId driver, ieco::NetId net, bool repeater) {
  if (driver == ieco::kInvalidId || !design.isInstAlive(driver) ||
      design.isInstProtected(driver) || design.isInstSequential(driver) ||
      design.isClockNet(net) || timing.isClockNet(net) || design.isDontTouchNet(net)) {
    return false;
  }
  const auto master = design.instMaster(driver);
  return (timing.isMasterBuffer(master) || timing.isMasterInverter(master)) == repeater &&
         !timing.isMasterClockGating(master) && !isProtectedClockCombInst(design, timing, driver);
}

bool canIsolateLogicOutput(const ieco::DesignView& design, const ieco::TimingView& timing,
                           ieco::InstId driver, ieco::NetId net) {
  return eligibleVgDriver(design, timing, driver, net, false);
}

bool movableIsolationLoad(const ieco::DesignView& design, const ieco::TimingView& timing,
                          ieco::PinId pin) {
  return design.isPinAlive(pin) && !design.pinIsIoPort(pin) &&
         design.pinDir(pin) == ieco::PinDir::kInput && !timing.isClockPin(pin) &&
         !design.isInstProtected(design.pinInst(pin));
}

// Only a real cell timing arc couples two outputs. A shared instance alone
// does not justify spending a buffer on a lightly loaded net.
std::vector<ieco::PinId> coupledOutputs(const ieco::DesignView& design,
                                        const ieco::TimingView& timing,
                                        ieco::InstId driver, ieco::PinId from) {
  std::vector<ieco::PinId> outputs;
  if (driver == ieco::kInvalidId || !design.isInstAlive(driver) ||
      design.isInstSequential(driver) || design.isInstProtected(driver)) return outputs;
  for (const auto to : design.instPins(driver)) {
    if (to == from || !design.isPinAlive(to) || design.pinDir(to) != ieco::PinDir::kOutput ||
        timing.isClockPin(to)) continue;
    for (const auto& arc : timing.pinFaninArcs(to, ieco::CornerMode::kLate)) {
      if (arc.from_pin == from && !arc.is_wire && arc.is_combinational) {
        outputs.push_back(to);
        break;
      }
    }
  }
  return outputs;
}

bool validOutputUnloading(const ieco::DesignView& design, const ieco::TimingView& timing,
                          const analysis::TechDesignScale& scale, ieco::InstId driver,
                          ieco::NetId net, const ieco::BufferTreePlan& plan) {
  if (!canIsolateLogicOutput(design, timing, driver, net) || net != plan.net ||
      plan.driver_replacement || plan.nodes.size() != 1) return false;
  const auto& node = plan.nodes.front();
  if (node.master >= design.numMasters() || design.isDontUseMaster(node.master) ||
      !timing.isMasterBuffer(node.master) || !node.children.empty() || node.loads.empty() ||
      node.loads.size() + 1 != design.netPins(net).size()) return false;
  std::unordered_set<ieco::PinId> seen;
  for (auto pin : node.loads) {
    if (!movableIsolationLoad(design, timing, pin) || design.pinNet(pin) != net ||
        !seen.insert(pin).second) return false;
  }
  float input = 0.0f;
  for (const auto& term : design.masterTermNames(node.master)) {
    input = std::max(input, timing.masterPinCap(node.master, term));
  }
  return detail::canUnloadOutput(timing.netTotalCap(net, ieco::CornerMode::kLate),
                                 input, timing.masterMaxCap(node.master), scale.c_typ);
}

}  // namespace

bool detail::vgLoadEligible(const ieco::DesignView& design, const ieco::TimingView& timing,
                            ieco::NetId net, ieco::PinId driver, float fo4_s) {
  const auto pins = design.netPins(net);
  if (pins.size() <= 1) return false;
  if (pins.size() >= 4) return true;
  const float ncap = timing.netTotalCap(net, ieco::CornerMode::kLate);
  const float limit = timing.pinMaxCapLimit(driver);
  if (std::isfinite(limit) && limit > 0.0f && ncap > 0.40f * limit) {
    return true;
  }
  // Include heavy-wire FO=1..2 Launch-FF Q and medium-fanout logic nets based on real
  // wire capacitance rather than requiring high fanout count!
  float pin_cap_sum = 0.0f;
  for (ieco::PinId p : pins) {
    if (p == driver || !design.isPinAlive(p)) continue;
    const float pc = timing.pinInputCap(p);
    if (std::isfinite(pc) && pc > 0.0f) pin_cap_sum += pc;
  }
  const bool is_seq =
      !design.pinIsIoPort(driver) && design.pinInst(driver) != ieco::kInvalidId &&
      design.isInstAlive(design.pinInst(driver)) && design.isInstSequential(design.pinInst(driver));
  if (isHeavyWireIsolationCandidate(ncap, pin_cap_sum, /*drv_res_ohm=*/0.0f, fo4_s,
                                    /*c_buf_typ_f=*/2.5e-15f, is_seq)) {
    return true;
  }
  const float threshold = 0.20f * std::max(fo4_s, 20e-12f);
  for (ieco::PinId pin : pins) {
    if (pin == driver || !design.isPinAlive(pin)) continue;
    const float delay = std::max(
        timing.elmoreDelay(pin, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
        timing.elmoreDelay(pin, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
    if (std::isfinite(delay) && delay >= threshold) return true;
  }
  return false;
}

bool detail::sameVgTopology(const ieco::BufferTreePlan& a, const ieco::BufferTreePlan& b) {
  if (a.net != b.net || a.driver_replacement != b.driver_replacement ||
      a.nodes.size() != b.nodes.size()) return false;
  // reconstructPlan emits children before parents. Assign the same ID to
  // identical subtrees in both forests, regardless of the traversal order.
  using Key = std::tuple<ieco::MasterId, int32_t, int32_t, std::vector<ieco::PinId>,
                         std::vector<size_t>>;
  std::map<Key, size_t> ids;
  const auto roots = [&](const ieco::BufferTreePlan& plan) {
    std::vector<size_t> labels, result;
    std::vector<bool> child(plan.nodes.size());
    for (const auto& node : plan.nodes) {
      auto pins = node.loads;
      auto branches = node.children;
      for (auto& id : branches) {
        if (id >= labels.size() || child[id]) return std::optional<std::vector<size_t>>{};
        child[id] = true;
        id = labels[id];
      }
      std::sort(pins.begin(), pins.end());
      std::sort(branches.begin(), branches.end());
      Key key{node.master, node.location.x, node.location.y, std::move(pins), std::move(branches)};
      labels.push_back(ids.try_emplace(std::move(key), ids.size()).first->second);
    }
    for (size_t i = 0; i < labels.size(); ++i)
      if (!child[i]) result.push_back(labels[i]);
    std::sort(result.begin(), result.end());
    return std::optional{std::move(result)};
  };
  const auto left = roots(a);
  return left && left == roots(b);
}

namespace {

// New branches are siblings of one another. They must not add a serial
// chain, change polarity, take the entire net, or reuse a moved sink.
bool validSplitTree(const ieco::DesignView& design, const ieco::TimingView& timing,
                    const ieco::BufferTreePlan& plan, size_t fanout, uint32_t depth,
                    bool parallel) {
  if (plan.nodes.size() == 1)
    return detail::validBranchSplit(fanout, plan.nodes.front().loads.size(), depth);
  if (!parallel || plan.nodes.size() != 2 || plan.driver_replacement) return false;
  std::unordered_set<ieco::PinId> seen;
  for (const auto& n : plan.nodes) {
    if (!n.children.empty() || n.loads.empty() || n.master >= design.numMasters() ||
        design.isDontUseMaster(n.master) || !timing.isMasterBuffer(n.master)) return false;
    for (auto pin : n.loads) {
      if (!movableIsolationLoad(design, timing, pin) || design.pinNet(pin) != plan.net ||
          !seen.insert(pin).second) return false;
    }
  }
  return detail::validBranchSplit(fanout, seen.size(), depth);
}

bool sameVgPlan(const DualPolarityVgResult& a, const DualPolarityVgResult& b) {
  if (a.chosen_driver_master != b.chosen_driver_master || a.plan.nodes.size() != b.plan.nodes.size())
    return false;
  for (size_t i = 0; i < a.plan.nodes.size(); ++i) {
    const auto& x = a.plan.nodes[i];
    const auto& y = b.plan.nodes[i];
    if (x.master != y.master || x.location != y.location || x.loads != y.loads ||
        x.children != y.children) return false;
  }
  return true;
}

bool betterVgPlan(const StructuralProposal& a, const StructuralProposal& b) {
  if (a.drv_win != b.drv_win) return a.drv_win;
  if (a.is_tier0 != b.is_tier0) return a.is_tier0;
  if (a.roi != b.roi) return a.roi > b.roi;
  if (a.out_gain_s != b.out_gain_s) return a.out_gain_s > b.out_gain_s;
  return a.area_delta_um2 < b.area_delta_um2;
}

bool validVgResize(const ieco::DesignView& design, const ieco::TimingView& timing,
                   ieco::InstId inst, ieco::NetId net, ieco::MasterId replacement,
                   bool repeater_branch = false) {
  if (replacement >= design.numMasters() || design.isDontUseMaster(replacement) ||
      !eligibleVgDriver(design, timing, inst, net, repeater_branch) ||
      timing.isMasterSequential(replacement) || timing.isMasterClockGating(replacement) ||
      timing.isMasterThreeState(replacement)) return false;
  const auto current = design.instMaster(inst);
  if (repeater_branch &&
      (timing.isMasterInverter(current) != timing.isMasterInverter(replacement) ||
       timing.isMasterBuffer(current) != timing.isMasterBuffer(replacement))) return false;
  if (current == replacement || timing.isMasterThreeState(current) ||
      design.masterSize(current).h != design.masterSize(replacement).h) return false;
  const auto family = timing.equivMasters(current);
  return std::find(family.begin(), family.end(), replacement) != family.end() &&
         !violatesUpstreamMaxCap(design, timing,
                                 computeInstUpstreamCapDeltas(design, timing, inst, replacement));
}

analysis::LocalConeMetrics vgReference(analysis::LocalConeEvaluator& eval,
                                        std::span<const ieco::InstId> seeds,
                                        std::span<const ieco::PinId> watched,
                                        std::span<const ieco::NetId> nets,
                                        ieco::NetId root, bool resize) {
  if (!eval.routing().isAttached() || eval.routing().isUsingExactEgr()) {
    return eval.measureCone(watched, nets);
  }
  if (!resize) return eval.measureSteinerBaseline(seeds, watched, nets);
  analysis::LocalConeEvaluator::TrialScope reference(eval, seeds, nets);
  reference.refreshLocalNets({&root, 1});
  return reference.evaluateTrial(watched, nets);
}

// Require a benefit beyond resizing alone. A faster driver must not hide
// an unnecessary buffer. Both trials include input-net side loads.
std::optional<analysis::LocalConeMetrics> measureVgResizeOnly(
    analysis::LocalConeEvaluator& eval, ieco::InstId inst, ieco::NetId root,
    ieco::MasterId replacement, std::span<const ieco::PinId> watched,
    std::span<const ieco::NetId> nets) {
  auto& design = eval.design();
  analysis::LocalConeEvaluator::TrialScope trial(eval, {&inst, 1}, nets);
  if (!design.replaceMaster(inst, replacement)) return std::nullopt;
  if (eval.abacus()) {
    eval.abacus()->resizeCell(inst, design.masterSize(replacement).w);
    if (!trial.flushAbacusMoves()) return std::nullopt;
  }
  // Match the structural trial: only the rewired root changes to Steiner
  // RC. Unmoved input and sibling nets keep their routed parasitics.
  if (eval.routing().isAttached()) trial.refreshLocalNets({&root, 1});
  return trial.evaluateTrial(watched, nets);
}

bool betterThanResizeOnly(const analysis::LocalConeMetrics& before,
                          const analysis::LocalConeMetrics& after,
                          const SetupOpOptions& opts) {
  return passesHoldAndDrvGuard(before, after, opts) &&
         detail::branchSplitImprovesSetup(after.cone_worst_slack - before.cone_worst_slack,
                                          after.global_wns - before.global_wns,
                                          after.global_tns - before.global_tns,
                                          opts.min_gain_s, opts.wns_tolerance_s);
}

std::vector<ieco::PinId> vgNetPins(const ieco::DesignView& design, ieco::NetId net) {
  const auto pins = design.netPins(net);
  std::vector<ieco::PinId> result(pins.begin(), pins.end());
  std::sort(result.begin(), result.end());
  return result;
}

struct VgEvalCache {
  std::optional<analysis::LocalConeMetrics> base[2];
  std::optional<analysis::LocalConeMetrics> eval_base[2];
  std::unordered_map<ieco::MasterId, std::optional<analysis::LocalConeMetrics>> resize_only;
};

std::optional<StructuralProposal> evaluateVgPlan(
    ieco::NetId net, analysis::LocalConeEvaluator& eval, const analysis::TechDesignScale& scale,
    const CellCandidates& candidates, const SetupOpOptions& opts, const DualPolarityVgResult& vg,
    const std::vector<ieco::PinId>& siblings, bool split_branch, bool unload,
    bool allow_polish = true, VgEvalCache* cache = nullptr) {
  auto& design = eval.design();
  auto& timing = eval.timing();
  const auto dp = design.netDriverPin(net);
  const auto di = design.pinInst(dp);
  const auto npins = design.netPins(net);
  const auto fanout = npins.size() - 1;
  const float max_cap = timing.pinMaxCapLimit(dp);
  const float ncap = timing.netTotalCap(net, ieco::CornerMode::kLate);
  const bool has_cap_drv = std::isfinite(max_cap) && max_cap > 0.0f && ncap > max_cap;
  const bool resize = vg.chosen_driver_master != ieco::kInvalidId;
  if (resize && (!opts.vg_joint || (split_branch && !opts.search.branch_drivers) ||
                 !validVgResize(design, timing, di, net, vg.chosen_driver_master, split_branch)))
    return std::nullopt;
  const auto original = di != ieco::kInvalidId ? design.instMaster(di) : ieco::kInvalidId;
  const auto* rv = eval.routing().isAttached() ? &eval.routing() : nullptr;
  // Cap TOTAL serial repeater depth (upstream + new VG plan + downstream existing critical
  // repeater chain) to <= 2 (<= 3 even when fixing a hard max-cap DRV on an existing repeater)
  // so VG never stacks 3+ repeaters on a critical path!
  {
    std::vector<uint32_t> depth_from_root;
    const uint32_t plan_depth = computeBufferTreePlanDepth(vg.plan, &depth_from_root);
    const size_t nn = vg.plan.nodes.size();
    const uint32_t up_depth =
        (di != ieco::kInvalidId) ? upstreamRepeaterDepth(design, timing, di) : 0u;
    float worst_sink_slk = std::numeric_limits<float>::infinity();
    for (ieco::PinId p : npins) {
      if (p == dp || !design.isPinAlive(p)) continue;
      const float sl = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
      if (std::isfinite(sl)) worst_sink_slk = std::min(worst_sink_slk, sl);
    }
    const float crit_band_s =
        std::isfinite(worst_sink_slk)
            ? (worst_sink_slk + std::max(2.0f * std::max(scale.d_fo4, 20e-12f), 80e-12f))
            : std::numeric_limits<float>::infinity();
    uint32_t max_total_crit_depth = up_depth + plan_depth;
    for (size_t i = 0; i < nn; ++i) {
      for (ieco::PinId lp : vg.plan.nodes[i].loads) {
        if (!design.isPinAlive(lp)) continue;
        const float sl = timing.pinWorstSlack(lp, ieco::CornerMode::kLate);
        const bool is_crit_or_small =
            (fanout <= 4u) || !std::isfinite(crit_band_s) || (std::isfinite(sl) && sl <= crit_band_s);
        if (!is_crit_or_small) continue;
        const uint32_t down_d = downstreamRepeaterDepth(design, timing, lp, 4u, crit_band_s);
        max_total_crit_depth = std::max(max_total_crit_depth, up_depth + depth_from_root[i] + down_d);
      }
    }

    int32_t min_x = std::numeric_limits<int32_t>::max(), max_x = std::numeric_limits<int32_t>::min();
    int32_t min_y = std::numeric_limits<int32_t>::max(), max_y = std::numeric_limits<int32_t>::min();
    for (ieco::PinId p : npins) {
      if (!design.isPinAlive(p)) continue;
      const auto loc = design.pinLocation(p);
      min_x = std::min(min_x, loc.x);
      max_x = std::max(max_x, loc.x);
      min_y = std::min(min_y, loc.y);
      max_y = std::max(max_y, loc.y);
    }
    const double hpwl_um =
        (min_x <= max_x)
            ? (static_cast<double>(max_x - min_x) + static_cast<double>(max_y - min_y)) /
                  std::max(1.0, static_cast<double>(design.dbuPerMicron()))
            : 0.0;
    const uint32_t depth_cap = has_cap_drv ? 3u : 2u;
    if (split_branch) {
      if (!validSplitTree(design, timing, vg.plan, fanout, max_total_crit_depth,
                          opts.vg_joint && opts.search.branches)) {
        return std::nullopt;
      }
    } else if (plan_depth > 2u || max_total_crit_depth > depth_cap ||
               (!has_cap_drv && fanout <= 1u && hpwl_um < 400.0 && plan_depth > 1u)) {
      return std::nullopt;
    }
  }

  std::vector<ieco::InstId> seeds;
  if (di != ieco::kInvalidId && design.isInstAlive(di)) seeds.push_back(di);
  std::vector<ieco::PinId> watched;
  std::vector<ieco::NetId> local_nets;
  if (resize) {
    collectIncidentPinsAndNets(design, di, watched, local_nets);
    std::erase(watched, dp);
  } else {
    local_nets.push_back(net);
    for (auto pin : design.netPins(net)) {
      if (pin != dp) watched.push_back(pin);
    }
    watched.insert(watched.end(), siblings.begin(), siblings.end());
  }
  const int ridx = resize ? 1 : 0;
  analysis::LocalConeMetrics base;
  analysis::LocalConeMetrics eval_base;
  if (cache && cache->base[ridx] && cache->eval_base[ridx]) {
    base = *cache->base[ridx];
    eval_base = *cache->eval_base[ridx];
  } else {
    base = eval.measureCone(watched, local_nets);
    eval_base = (opts.use_gr_routes && rv != nullptr)
                    ? vgReference(eval, seeds, watched, local_nets, net, resize)
                    : base;
    if (cache) {
      cache->base[ridx] = base;
      cache->eval_base[ridx] = eval_base;
    }
  }
  std::optional<analysis::LocalConeMetrics> resize_only;
  if (resize) {
    if (cache) {
      auto it = cache->resize_only.find(vg.chosen_driver_master);
      if (it != cache->resize_only.end()) {
        resize_only = it->second;
      } else {
        resize_only =
            measureVgResizeOnly(eval, di, net, vg.chosen_driver_master, watched, local_nets);
        cache->resize_only.emplace(vg.chosen_driver_master, resize_only);
      }
    } else {
      resize_only =
          measureVgResizeOnly(eval, di, net, vg.chosen_driver_master, watched, local_nets);
    }
    if (!resize_only) return std::nullopt;
  }
  auto pins_before = opts.vg_joint ? vgNetPins(design, net) : std::vector<ieco::PinId>{};
  const auto upstream = resize ? computeInstUpstreamCapDeltas(design, timing, di, vg.chosen_driver_master)
                               : std::vector<std::pair<ieco::NetId, float>>{};

  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  double added_area_um2 = 0.0;
  double added_leak_w = 0.0;
  double field_mult = 1.0;

  analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, local_nets);
  if (resize) {
    const auto old_sz = design.masterSize(design.instMaster(di));
    const auto new_sz = design.masterSize(vg.chosen_driver_master);
    added_area_um2 += (static_cast<double>(new_sz.w) * new_sz.h -
                       static_cast<double>(old_sz.w) * old_sz.h) * inv_dbu2;
    added_leak_w += timing.cellLeakagePowerW(vg.chosen_driver_master) -
                    timing.cellLeakagePowerW(design.instMaster(di));
    if (!design.replaceMaster(di, vg.chosen_driver_master)) return std::nullopt;
    if (eval.abacus()) eval.abacus()->resizeCell(di, new_sz.w);
  }
  ieco::BufferInsertionOptions bio;
  bio.buffer_name_prefix = "vg_buf";
  bio.net_name_prefix = "vg_net";
  const auto edits = design.applyBufferTree(vg.plan, bio);
  if (!edits.ok || edits.insertions.empty()) return std::nullopt;
  std::vector<ieco::NetId> created_nets;
  for (const auto& ins : edits.insertions) {
    if (ins.output_net != ieco::kInvalidId) {
      trial.trackCreatedNet(ins.output_net);
      created_nets.push_back(ins.output_net);
    }
    if (ins.buffer != ieco::kInvalidId && design.isInstAlive(ins.buffer)) {
      const ieco::MasterId bm = design.instMaster(ins.buffer);
      const auto bsz = design.masterSize(bm);
      added_area_um2 += static_cast<double>(bsz.w) * bsz.h * inv_dbu2;
      added_leak_w += timing.cellLeakagePowerW(bm);
      const auto loc = design.instLocation(ins.buffer);
      if (opts.field_port) {
        field_mult = std::max(field_mult,
                              static_cast<double>(opts.field_port->localAreaPenaltyFactor(loc)));
      }
      if (eval.abacus()) {
        eval.abacus()->insertCell(ins.buffer, loc.x, loc.y);
      }
    }
  }
  if (eval.abacus() && !trial.flushAbacusMoves()) return std::nullopt;

  auto after = trial.evaluateTrial(watched, created_nets);
  ieco::BufferTreePlan final_plan = vg.plan;
  // In-sandbox 1-hop coordinate sizing polish on inserted VG buffers (matching Sizer polishFrozenCone).
  // Skip dead-on-arrival or hold-violating plans to keep trial count lean (~3x faster with same QoR).
  const bool vg_polish_worth =
      std::isfinite(after.cone_worst_slack) &&
      passesHoldAndDrvGuard(eval_base, after, opts) &&
      (after.cone_worst_slack >= eval_base.cone_worst_slack - 6e-12f ||
       after.totalLocalDrv() < eval_base.totalLocalDrv()) &&
      after.global_wns >= eval_base.global_wns - 6e-12f &&
      (!resize_only || after.cone_worst_slack >= resize_only->cone_worst_slack - 4e-12f);
  if (allow_polish && opts.search.polish && vg_polish_worth &&
      edits.insertions.size() == final_plan.nodes.size() &&
      edits.insertions.size() <= 4u) {
    std::vector<ieco::InstId> buf_insts;
    buf_insts.reserve(edits.insertions.size());
    for (const auto& ins : edits.insertions) {
      if (ins.buffer != ieco::kInvalidId && design.isInstAlive(ins.buffer)) {
        buf_insts.push_back(ins.buffer);
      }
    }
    if (!buf_insts.empty()) {
      after = polishFrozenConeInTrial(eval, trial, buf_insts, watched, created_nets, eval_base,
                                      after, candidates, opts, /*max_passes=*/1);
      // Sync polished buffer masters back into final_plan & recompute added area/leakage.
      double repolished_area = 0.0;
      double repolished_leak = 0.0;
      if (resize) {
        const auto old_sz = design.masterSize(original);
        const auto new_sz = design.masterSize(vg.chosen_driver_master);
        repolished_area += (static_cast<double>(new_sz.w) * new_sz.h -
                            static_cast<double>(old_sz.w) * old_sz.h) * inv_dbu2;
        repolished_leak += timing.cellLeakagePowerW(vg.chosen_driver_master) -
                           timing.cellLeakagePowerW(original);
      }
      for (size_t k = 0; k < edits.insertions.size(); ++k) {
        const ieco::InstId bi = edits.insertions[k].buffer;
        if (bi != ieco::kInvalidId && design.isInstAlive(bi)) {
          const ieco::MasterId bm = design.instMaster(bi);
          final_plan.nodes[k].master = bm;
          const auto bsz = design.masterSize(bm);
          repolished_area += static_cast<double>(bsz.w) * bsz.h * inv_dbu2;
          repolished_leak += timing.cellLeakagePowerW(bm);
        }
      }
      added_area_um2 = repolished_area;
      added_leak_w = repolished_leak;
    }
  }
  if (resize_only && !betterThanResizeOnly(*resize_only, after, opts)) return std::nullopt;
  if (!std::isfinite(after.cone_worst_slack) && std::isfinite(eval_base.cone_worst_slack)) {
    return std::nullopt;
  }
  const bool drv_ratio_ok =
      !opts.use_gr_routes ||
      (after.worst_slew_ratio <= std::max(eval_base.worst_slew_ratio + 0.03f, 0.96f) &&
       after.worst_cap_ratio <= std::max(eval_base.worst_cap_ratio + 0.03f, 0.97f));
  if (!drv_ratio_ok || !passesHoldAndDrvGuard(eval_base, after, opts)) return std::nullopt;
  const float wns_g = after.global_wns - eval_base.global_wns;
  const float cone_g = after.cone_worst_slack - eval_base.cone_worst_slack;
  const uint32_t n_ins = static_cast<uint32_t>(edits.insertions.size());
  const float min_buf_gain =
      std::max(opts.min_gain_s, std::max(3e-12f, 0.04f * scale.d_fo4) * static_cast<float>(n_ins));
  const bool drv_cleared =
      (after.totalLocalDrv() < eval_base.totalLocalDrv()) ||
      (base.totalLocalDrv() > 0 && after.totalLocalDrv() < base.totalLocalDrv() &&
       after.worst_slew_ratio <= 0.90f && after.worst_cap_ratio <= 0.90f);
  const bool strong_timing_win =
      (cone_g > min_buf_gain || wns_g > min_buf_gain) && cone_g >= -opts.wns_tolerance_s;
  const float tns_g = after.global_tns - eval_base.global_tns;
  if (resize || split_branch || !siblings.empty()) {
    if (!detail::branchSplitImprovesSetup(cone_g, wns_g, tns_g, min_buf_gain,
                                          opts.wns_tolerance_s)) {
      return std::nullopt;
    }
  } else if (wns_g < -opts.wns_tolerance_s || !(strong_timing_win || drv_cleared)) {
    return std::nullopt;
  }

  const double tot_disp_um = static_cast<double>(trial.totalAbacusDisplacementDbu()) / dbu;
  StructuralProposal prop;
  prop.kind = StructuralProposalKind::kVgRebuffer;
  prop.op_class = SetupOpClass::kVgRebuffer;
  prop.primary_inst = di;
  prop.primary_net = net;
  if (di != ieco::kInvalidId) prop.touched_insts.push_back(di);
  prop.touched_nets = local_nets;
  prop.upstream_cap_deltas = upstream;
  if (opts.vg_joint) {
    prop.vg_original_master = original;
    prop.vg_driver_pin = dp;
    prop.vg_original_pins = std::move(pins_before);
  }
  prop.vg_plan = std::move(final_plan);
  prop.vg_driver_master = vg.chosen_driver_master;
  prop.vg_siblings = siblings;
  prop.vg_unload_output = unload;
  prop.branch_split = split_branch;
  prop.wns_gain_s = wns_g;
  prop.tns_gain_s = tns_g;
  prop.out_gain_s = cone_g;
  prop.area_delta_um2 = added_area_um2;
  prop.leak_delta_w = added_leak_w;
  prop.total_disp_um = tot_disp_um;
  prop.inserted_buffers = n_ins;
  prop.drv_win = drv_cleared;

  if (opts.bonn_cost_model != nullptr) {
    const double orig_slk =
        std::isfinite(opts.active_orig_slack_s) && opts.active_orig_slack_s < 1e10f
            ? static_cast<double>(opts.active_orig_slack_s)
            : static_cast<double>(eval_base.cone_worst_slack);
    const double rem_gap = std::max(0.0, opts.target_slack_s - orig_slk);
    const double cal =
        opts.gain_calibrator ? opts.gain_calibrator->scale(SetupOpClass::kVgRebuffer) : 1.0;
    double t_val = opts.bonn_cost_model->evaluateTimingValue(
        opts.cone_weight, static_cast<double>(cone_g) * cal, static_cast<double>(wns_g) * cal,
        0.0, rem_gap, 0.0);
    if ((split_branch || (opts.vg_joint && !siblings.empty())) && tns_g > min_buf_gain) {
      // Credit at most one path's observed gain, without counting it twice.
      t_val = std::max(t_val, opts.bonn_cost_model->tns_weight * std::min(tns_g, cone_g));
    }
    if (t_val <= 0.0 && !drv_cleared) return std::nullopt;
    if (drv_cleared && t_val <= 0.0) t_val = std::max<double>(min_buf_gain, 5e-12);
    const auto cb = opts.bonn_cost_model->evaluateCost(
        added_area_um2, added_leak_w, tot_disp_um, static_cast<int>(n_ins), field_mult);
    prop.is_tier0 = cb.is_tier0;
    prop.timing_value_s = t_val;
    prop.roi = opts.bonn_cost_model->computeRoi(t_val, cb);
    if (!drv_cleared && !cb.is_tier0 && prop.roi < opts.roi_shadow_price_s) {
      return std::nullopt;
    }
  } else {
    prop.timing_value_s = std::max(static_cast<double>(wns_g), static_cast<double>(cone_g));
    prop.roi = prop.timing_value_s;
  }
  return prop;
}

}  // namespace

std::optional<StructuralProposal> probeRebufferNetVg(ieco::NetId net,
                                                     analysis::LocalConeEvaluator& eval,
                                                     const analysis::TechDesignScale& scale,
                                                     const CellCandidates& candidates,
                                                     const SetupOpOptions& opts,
                                                     std::optional<StructuralProposal>* backup) {
  if (backup) backup->reset();
  if (opts.zero_displacement_only) return std::nullopt;
  auto& design = eval.design();
  auto& timing = eval.timing();
  if (!design.isNetAlive(net) || design.isClockNet(net) || design.isDontTouchNet(net)) {
    return std::nullopt;
  }
  const ieco::PinId dp = design.netDriverPin(net);
  if (dp == ieco::kInvalidId || timing.isClockPin(dp)) return std::nullopt;
  const ieco::InstId di = design.pinInst(dp);
  if (di != ieco::kInvalidId && !design.isInstAlive(di)) return std::nullopt;
  const auto npins = design.netPins(net);
  const size_t fanout = npins.size() > 0 ? (npins.size() - 1) : 0;
  if (fanout == 0) return std::nullopt;
  const float max_cap = timing.pinMaxCapLimit(dp);
  const float ncap = timing.netTotalCap(net, ieco::CornerMode::kLate);
  const bool has_cap_drv = std::isfinite(max_cap) && max_cap > 0.0f && ncap > max_cap;
  bool split_branch = false;
  if (di != ieco::kInvalidId && design.isInstAlive(di)) {
    const ieco::MasterId dm = design.instMaster(di);
    if (timing.isMasterClockGating(dm)) return std::nullopt;
    if ((timing.isMasterBuffer(dm) || timing.isMasterInverter(dm)) && !has_cap_drv) {
      if (!opts.allow_branch_split || !opts.use_gr_routes || !eval.routing().isAttached() ||
          fanout < 3 || design.isInstProtected(di)) {
        return std::nullopt;
      }
      split_branch = true;
    }
  }
  std::vector<ieco::PinId> siblings;
  if (opts.vg_output_arcs) siblings = coupledOutputs(design, timing, di, dp);
  const bool unload = !detail::vgLoadEligible(design, timing, net, dp, scale.d_fo4);
  if (unload && (siblings.empty() || split_branch || !opts.use_gr_routes ||
                 !eval.routing().isAttached())) return std::nullopt;

  const ieco::RoutingView* rv = eval.routing().isAttached() ? &eval.routing() : nullptr;
  if (eval.abacus() && eval.abacus()->active() &&
      eval.abacus()->averageSubrowUtilization() >= opts.max_utilization) {
    return std::nullopt;
  }

  std::function<bool(int32_t, int32_t, int32_t&, int32_t&)> resolve_site;
  if (eval.abacus()) {
    const auto reps = candidates.repeaterCandidates(false);
    const int32_t ref_w = reps.empty() ? std::max(1, design.siteWidthDbu() * 2) : reps[0].width_dbu;
    const int32_t radius = std::max(1, design.rowHeightDbu()) * 4;
    resolve_site = [&eval, &opts, rv, ref_w, radius](int32_t x, int32_t y, int32_t& ox,
                                                     int32_t& oy) -> bool {
      const auto feas = eval.abacus()->queryBufferSite(x, y, ref_w, radius);
      if (feas.place_buf_ok &&
          (rv == nullptr || !opts.use_gr_routes ||
           rv->congestionOverflowAt({feas.snapped_x, feas.snapped_y}) <= 1.0f)) {
        ox = feas.snapped_x;
        oy = feas.snapped_y;
        return true;
      }
      if (rv != nullptr && opts.use_gr_routes) {
        const int32_t step = std::max(radius / 2, ref_w * 3);
        for (int ring = 1; ring <= 2; ++ring) {
          static constexpr int kDx[8] = {1, -1, 0, 0, 1, -1, 1, -1};
          static constexpr int kDy[8] = {0, 0, 1, -1, 1, 1, -1, -1};
          for (int d = 0; d < 8; ++d) {
            const int32_t px = x + kDx[d] * ring * step;
            const int32_t py = y + kDy[d] * ring * step;
            if (rv->congestionOverflowAt({px, py}) > 1.0f) continue;
            const auto f2 = eval.abacus()->queryBufferSite(px, py, ref_w, std::max(radius / 2, ref_w * 2), 0.94);
            if (f2.place_buf_ok && rv->congestionOverflowAt({f2.snapped_x, f2.snapped_y}) <= 1.0f) {
              ox = f2.snapped_x;
              oy = f2.snapped_y;
              return true;
            }
          }
        }
      }
      return false;
    };
  }

  const auto original = di != ieco::kInvalidId ? design.instMaster(di) : ieco::kInvalidId;
  const bool joint = opts.vg_joint && !split_branch && !unload &&
                     canIsolateLogicOutput(design, timing, di, net);
  const bool resize = joint && !timing.isMasterThreeState(original) &&
                      !candidates.upsizeCandidates(original, false, 1).empty();
  VgTreeConstraints tree;
  tree.preserve_frontier = opts.search.frontier && (joint && (!siblings.empty() || opts.search.multi_topo));
  tree.include_downsize_drivers = opts.search.drivers || opts.search.multi_topo;
  tree.enable_multi_topology = opts.search.multi_topo;
  tree.enable_area_aware_selection = opts.search.multi_topo;
  tree.enable_dp_physical_guards = opts.search.multi_topo;
  if (opts.search.depth && (joint || split_branch)) {
    const uint32_t cap = split_branch ? 8u : (has_cap_drv ? 3u : 2u);
    const uint32_t up = upstreamRepeaterDepth(design, timing, di);
    float worst = std::numeric_limits<float>::infinity();
    for (auto p : npins) {
      if (p == dp || !design.isPinAlive(p)) continue;
      const float sl = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
      if (std::isfinite(sl)) worst = std::min(worst, sl);
    }
    const float band = worst + std::max(2.0f * scale.d_fo4, 80e-12f);
    tree.serial_room = [&, band, cap, up](ieco::PinId p) {
      const float sl = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
      const bool critical = fanout <= 4u || !std::isfinite(band) || (std::isfinite(sl) && sl <= band);
      const auto down = critical ? downstreamRepeaterDepth(design, timing, p, 4u, band) : 0u;
      return cap > up + down ? cap - up - down : 0u;
    };
  }
  const auto solve = [&](bool drivers, bool single, bool routed, bool score_arcs,
                         bool parallel = false) {
    tree.parallel_split = parallel;
    bool scored = false;
    auto result = solveDualPolarityVgForNet(
        net, design, timing, eval.parasitics(), scale, candidates, rv, resolve_site,
        opts.include_inverters, drivers, routed, single,
        score_arcs ? std::span<const ieco::PinId>(siblings) : std::span<const ieco::PinId>{},
        &scored, joint ? 2u : 4u, tree);
    if (scored && opts.vg_stats) ++opts.vg_stats->arc_scored;
    if (result.chosen_driver_master == original) result.chosen_driver_master = ieco::kInvalidId;
    return result;
  };
  // Keep the original-driver plan even when the joint optimum changes
  // the master. Each alternative is checked on the same unedited design.
  std::vector<DualPolarityVgResult> tried;
  std::optional<StructuralProposal> best;
  DualPolarityVgResult best_vg;
  bool best_single = false, best_steiner = false, best_driver_alt = false, best_isolate = false;
  VgEvalCache eval_cache;
  auto consider = [&](DualPolarityVgResult plan, bool single, bool steiner,
                      bool driver_alternative = false, bool isolate = false) {
    if (!plan.valid || plan.plan.nodes.empty()) return;
    for (const auto& prior : tried) {
      if (sameVgPlan(prior, plan)) return;
      if ((opts.search.backup || opts.search.branches) &&
          prior.chosen_driver_master == plan.chosen_driver_master &&
          detail::sameVgTopology(prior.plan, plan.plan)) {
        if (opts.vg_stats) ++opts.vg_stats->reordered_duplicates;
        return;
      }
    }
    if (opts.vg_stats) {
      ++opts.vg_stats->plans;
      opts.vg_stats->parallel_trials += split_branch && plan.plan.nodes.size() > 1;
      opts.vg_stats->driver_alternatives += driver_alternative;
      opts.vg_stats->branch_resize_trials += split_branch && driver_alternative;
      opts.vg_stats->single_trials += single;
      opts.vg_stats->steiner_trials += steiner;
      opts.vg_stats->resize_trials += plan.chosen_driver_master != ieco::kInvalidId;
    }
    tried.push_back(std::move(plan));
    // Screen all candidate plans without per-plan polish; run 1-hop polish ONCE on the final winner.
    auto proposal = evaluateVgPlan(net, eval, scale, candidates, opts, tried.back(), siblings,
                                   split_branch, unload || isolate, /*allow_polish=*/false,
                                   &eval_cache);
    if (!proposal) return;
    proposal->vg_driver_alternative = driver_alternative;
    proposal->vg_single_alternative = single;
    proposal->vg_steiner_alternative = steiner;
    if (!best || betterVgPlan(*proposal, *best)) {
      std::swap(proposal, best);
      best_vg = tried.back();
      best_single = single;
      best_steiner = steiner;
      best_driver_alt = driver_alternative;
      best_isolate = isolate;
    }
    if (backup && opts.search.backup && proposal &&
        (!*backup || betterVgPlan(*proposal, **backup))) {
      proposal->vg_backup = true;
      *backup = std::move(proposal);
    }
  };

  DualPolarityVgResult vg;
  if (unload || (opts.search.branches && joint && !siblings.empty() && rv && opts.use_gr_routes)) {
    // The internal path bypasses the new buffer. For this otherwise
    // ineligible net, try one low-Cin non-inverting buffer near its driver.
    const auto origin = design.pinLocation(dp);
    std::vector<ieco::PinId> loads;
    for (const auto pin : npins) {
      if (pin != dp) loads.push_back(pin);
    }
    for (const auto& rep : buildDualPolarityRepeaters(design, timing, candidates, scale,
                                                      /*include_inverters=*/false, 12)) {
      if (rep.is_inverter || !detail::canUnloadOutput(ncap, rep.input_cap_f, rep.max_cap_f,
                                                     scale.c_typ)) continue;
      auto loc = origin;
      if (resolve_site && !resolve_site(origin.x, origin.y, loc.x, loc.y)) continue;
      vg.plan.net = net;
      vg.plan.nodes.push_back({rep.master, loc, loads, {}});
      if (validOutputUnloading(design, timing, scale, di, net, vg.plan)) {
        vg.valid = true;
        break;
      }
      vg.plan.nodes.clear();
    }
    consider(std::move(vg), false, false, false, true);
    if (unload) {
      if (opts.search.polish && best && best_vg.valid && best_vg.plan.nodes.size() <= 4u) {
        if (auto pol = evaluateVgPlan(net, eval, scale, candidates, opts, best_vg, siblings,
                                      split_branch, true, /*allow_polish=*/true, &eval_cache)) {
          pol->vg_driver_alternative = best_driver_alt;
          pol->vg_single_alternative = best_single;
          pol->vg_steiner_alternative = best_steiner;
          if (betterVgPlan(*pol, *best)) best = std::move(pol);
        }
      }
      return best;
    }
  }
  const bool score_arcs = joint && !siblings.empty();
  auto primary = solve(false, split_branch, opts.use_gr_routes, score_arcs);
  const bool primary_single = primary.valid && primary.plan.nodes.size() == 1;
  consider(std::move(primary), false, false);
  if (split_branch && opts.search.branches && opts.vg_joint) {
    // Keep the GR solution, but also test the Steiner partition before
    // choosing a leaf drive. Two parallel buffers leave a direct branch.
    consider(solve(false, true, false, false), true, true);
    if (fanout >= 3)
      consider(solve(false, false, true, false, true), false, false);
    if (!tried.empty() && tried.front().plan.nodes.size() == 1) {
      const auto fixed = tried.front();
      unsigned tested = 0;
      for (const auto& rep : buildDualPolarityRepeaters(design, timing, candidates, scale, false, 12)) {
        if (rep.is_inverter || rep.master == fixed.plan.nodes.front().master ||
            design.isDontUseMaster(rep.master)) continue;
        auto plan = fixed;
        plan.plan.nodes.front().master = rep.master;
        consider(std::move(plan), true, false);
        if (++tested == 3) break;
      }
    }
  }
  if (split_branch && opts.vg_joint && opts.search.branch_drivers) {
    // A fixed partial split can reduce the driver's electrical load even
    // if its original drive made the split unattractive. Try one neighboring
    // width on either side in the same library, keeping the original polarity.
    const auto fixed = std::find_if(tried.begin(), tried.end(), [&](const auto& v) {
      return validSplitTree(design, timing, v.plan, fanout, 1, opts.search.branches);
    });
    const auto* current = candidates.info(original);
    if (fixed != tried.end() && current && std::isfinite(current->drive_res_ohm) &&
        current->drive_res_ohm > 0) {
      const auto base_plan = *fixed;
      const MasterCandidateInfo* smaller = nullptr;
      const MasterCandidateInfo* larger = nullptr;
      for (auto master : candidates.equivMasters(original)) {
        const auto* candidate = candidates.info(master);
        if (!candidate || candidate->is_delay_cell || !std::isfinite(candidate->drive_res_ohm) ||
            candidate->drive_res_ohm <= 0 || candidate->width_dbu == current->width_dbu ||
            timing.masterLibraryName(master) != timing.masterLibraryName(original)) continue;
        const bool down = candidate->width_dbu < current->width_dbu;
        if ((down && candidate->drive_res_ohm <= current->drive_res_ohm) ||
            (!down && candidate->drive_res_ohm >= current->drive_res_ohm)) continue;
        if (!validVgResize(design, timing, di, net, master, true)) continue;
        const float limit = timing.masterMaxCap(master, design.pinTermName(dp));
        if (std::isfinite(limit) && limit > 0 && base_plan.root_cap_f > 0.96 * limit) continue;
        auto& target = down ? smaller : larger;
        const auto distance = [&](const auto* p) {
          return std::pair{std::abs(p->width_dbu - current->width_dbu), p->master};
        };
        if (!target || distance(candidate) < distance(target)) target = candidate;
      }
      for (const auto* candidate : {smaller, larger}) {
        if (!candidate) continue;
        auto plan = base_plan;
        plan.chosen_driver_master = candidate->master;
        consider(std::move(plan), false, false, true);
      }
    }
  }
  if (joint) {
    if (resize) {
      consider(solve(true, false, opts.use_gr_routes, score_arcs), false, false);
      if (!best) consider(solve(true, true, opts.use_gr_routes, score_arcs), true, false);
    }
    // A legal shallow plan can disappear in the unconstrained DP. Solve
    // once more with the original driver and a one-buffer budget.
    if (!primary_single && (score_arcs || !best || best->vg_driver_master != ieco::kInvalidId)) {
      consider(solve(false, true, opts.use_gr_routes, score_arcs), true, false);
    }
    if (!best && rv && opts.use_gr_routes) {
      consider(solve(false, false, false, score_arcs), false, true);
    }
    // Evaluate a fixed tree under lower-drive and alternate VT masters.
    // The same original, resize-only and live replay guards still apply.
    if (opts.search.drivers && !tried.empty() && !timing.isMasterThreeState(original)) {
      const auto fixed = std::find_if(tried.begin(), tried.end(), [](const auto& v) {
        return v.chosen_driver_master == ieco::kInvalidId;
      });
      if (fixed != tried.end()) {
        auto base_plan = *fixed;
        auto masters = candidates.downsizeCandidates(original, false, 2);
        for (auto vt : candidates.sameDriveVtCandidates(original)) {
          if (vt != original && std::find(masters.begin(), masters.end(), vt) == masters.end()) {
            masters.push_back(vt);
            break;
          }
        }
        for (const auto master : masters) {
          if (!validVgResize(design, timing, di, net, master)) continue;
          const float limit = timing.masterMaxCap(master, design.pinTermName(dp));
          if (std::isfinite(limit) && limit > 0.0f && base_plan.root_cap_f > 0.96 * limit) continue;
          auto plan = base_plan;
          plan.chosen_driver_master = master;
          consider(std::move(plan), false, false, true);
        }
      }
    }
  }
  if (opts.search.polish && best && best_vg.valid && best_vg.plan.nodes.size() <= 4u) {
    if (auto pol = evaluateVgPlan(net, eval, scale, candidates, opts, best_vg, siblings,
                                  split_branch, unload || best_isolate, /*allow_polish=*/true,
                                  &eval_cache)) {
      pol->vg_driver_alternative = best_driver_alt;
      pol->vg_single_alternative = best_single;
      pol->vg_steiner_alternative = best_steiner;
      if (betterVgPlan(*pol, *best)) best = std::move(pol);
    }
  }
  return best;
}

SetupOpOutcome tryRebufferNetVg(ieco::NetId net, analysis::LocalConeEvaluator& eval,
                                const analysis::TechDesignScale& scale,
                                const CellCandidates& candidates,
                                const SetupOpOptions& opts) {
  auto prop = probeRebufferNetVg(net, eval, scale, candidates, opts);
  if (!prop) return {};
  if (opts.dry_run) {
    SetupOpOutcome out;
    out.wns_gain_s = prop->wns_gain_s;
    out.tns_gain_s = prop->tns_gain_s;
    out.cone_slack_gain_s = prop->out_gain_s;
    out.inserted_buffers = prop->inserted_buffers;
    out.area_delta_um2 = prop->area_delta_um2;
    out.leak_delta_w = prop->leak_delta_w;
    out.total_disp_um = prop->total_disp_um;
    out.timing_value_s = prop->timing_value_s;
    out.roi = prop->roi;
    out.is_tier0 = prop->is_tier0;
    return out;
  }
  return applyStructuralProposal(*prop, eval, scale, opts);
}

std::optional<StructuralProposal> probeLoadIsolation(ieco::NetId net,
                                                     analysis::LocalConeEvaluator& eval,
                                                     const analysis::TechDesignScale& scale,
                                                     const CellCandidates& candidates,
                                                     const SetupOpOptions& opts) {
  if (opts.zero_displacement_only) return std::nullopt;
  auto& design = eval.design();
  auto& timing = eval.timing();
  if (!design.isNetAlive(net) || design.isClockNet(net) || timing.isClockNet(net) ||
      design.isDontTouchNet(net)) {
    return std::nullopt;
  }
  const ieco::PinId dp = design.netDriverPin(net);
  if (dp == ieco::kInvalidId || !design.isPinAlive(dp) || timing.isClockPin(dp)) {
    return std::nullopt;
  }
  const ieco::InstId di = design.pinIsIoPort(dp) ? ieco::kInvalidId : design.pinInst(dp);
  if (di == ieco::kInvalidId || !design.isInstAlive(di)) return std::nullopt;
  const ieco::MasterId drv_mid = design.instMaster(di);
  if (timing.isMasterClockGating(drv_mid)) return std::nullopt;
  // Never stack an isolation buffer behind an existing 2-stage repeater chain
  // (e.g. prevents `inv2_buf -> inv2_buf -> iso_buf` 3-stage stacking observed on blake2s!).
  if (upstreamRepeaterDepth(design, timing, di, 2u) >= 2u) return std::nullopt;

  const auto npins = design.netPins(net);
  const bool drv_is_seq_pre = design.isInstSequential(di);
  const bool logic_pre = opts.allow_logic_isolation && canIsolateLogicOutput(design, timing, di, net);
  // Allow FO=1 (npins == 2) whole-net unloading for heavy-wire Launch-FF Q & logic outputs
  // (e.g. DFFQX3/Q driving a 29.7 fF single-sink wire), while keeping FO>=2 subset splits!
  const size_t min_npins = (drv_is_seq_pre || logic_pre) ? 2u : 3u;
  if (npins.size() < min_npins || npins.size() > 129u) return std::nullopt;

  const ieco::RoutingView* rv = eval.routing().isAttached() ? &eval.routing() : nullptr;
  if (eval.abacus() && eval.abacus()->active() &&
      eval.abacus()->averageSubrowUtilization() >= opts.max_utilization) {
    return std::nullopt;
  }

  const float d_fo4 = (scale.d_fo4 > 0.0f) ? scale.d_fo4 : 45e-12f;
  const float slew_typ = (scale.slew_typ > 0.0f) ? scale.slew_typ : d_fo4;
  const float orig_cap = timing.netTotalCap(net, ieco::CornerMode::kLate);
  if (!std::isfinite(orig_cap) || orig_cap <= 0.0f) return std::nullopt;
  const float drv_max_cap = timing.pinMaxCapLimit(dp);
  const float drv_max_slew = timing.pinMaxSlewLimit(dp);
  const float orig_drv_slew = std::max(
      timing.pinSlew(dp, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
      timing.pinSlew(dp, ieco::CornerMode::kLate, ieco::RiseFall::kFall));

  // Characterize driver stage (supports both DFF CK->Q and combinational gates!).
  const bool drv_is_seq = design.isInstSequential(di);
  const bool logic = opts.allow_logic_isolation && canIsolateLogicOutput(design, timing, di, net);
  const std::string drv_out_t(design.pinTermName(dp));
  std::string drv_in_t;
  float orig_in_slew = slew_typ;
  float worst_in_slk = std::numeric_limits<float>::infinity();
  for (ieco::PinId ip : design.instPins(di)) {
    if (!design.isPinAlive(ip) || design.pinDir(ip) != ieco::PinDir::kInput) continue;
    const bool is_clk = timing.isClockPin(ip);
    if (drv_is_seq) {
      if (!is_clk) continue;
      drv_in_t = std::string(design.pinTermName(ip));
      const float cs = std::max(
          timing.pinSlew(ip, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
          timing.pinSlew(ip, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
      if (std::isfinite(cs) && cs > 0.0f) orig_in_slew = cs;
      break;
    }
    if (is_clk) continue;
    const float sl = timing.pinWorstSlack(ip, ieco::CornerMode::kLate);
    if (drv_in_t.empty() || (std::isfinite(sl) && sl < worst_in_slk)) {
      worst_in_slk = std::isfinite(sl) ? sl : worst_in_slk;
      drv_in_t = std::string(design.pinTermName(ip));
      const float islw = std::max(
          timing.pinSlew(ip, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
          timing.pinSlew(ip, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
      if (std::isfinite(islw) && islw > 0.0f) orig_in_slew = islw;
    }
  }
  if (drv_in_t.empty()) return std::nullopt;

  auto predictStage = [&](ieco::MasterId mid, std::string_view in_t, std::string_view out_t,
                          float cap_f, float in_s, float& out_d, float& out_s) -> bool {
    out_d = 0.0f;
    out_s = 0.0f;
    bool ok = false;
    for (ieco::RiseFall rf : {ieco::RiseFall::kRise, ieco::RiseFall::kFall}) {
      const auto p = timing.predictCellArc(mid, in_t, out_t, std::max(0.0f, cap_f), in_s,
                                           ieco::CornerMode::kLate, rf);
      if (p.valid && std::isfinite(p.delay_s) && std::isfinite(p.slew_s)) {
        out_d = std::max(out_d, p.delay_s);
        out_s = std::max(out_s, p.slew_s);
        ok = true;
      }
    }
    return ok;
  };

  float before_d = 0.0f, before_s = 0.0f;
  if (!predictStage(drv_mid, drv_in_t, drv_out_t, orig_cap, orig_in_slew, before_d, before_s)) {
    return std::nullopt;
  }
  const float cap_ratio =
      (std::isfinite(drv_max_cap) && drv_max_cap > 0.0f) ? (orig_cap / drv_max_cap) : 0.0f;
  if (before_d < 0.75f * d_fo4 && cap_ratio < 0.35f &&
      (!std::isfinite(orig_drv_slew) || orig_drv_slew < 1.35f * slew_typ)) {
    return std::nullopt;
  }

  // Collect strong fastest-VT setup buffers sorted by ascending Cin.
  struct IsoBuf {
    ieco::MasterId mid = ieco::kInvalidId;
    std::string in_t;
    std::string out_t;
    float in_cap = 0.0f;
    float max_cap = 0.0f;
    int32_t width_dbu = 1;
    double area_dbu2 = 1.0;
  };
  const auto raw_reps = candidates.repeaterCandidates(/*include_inverters=*/false);
  int max_vt = -1;
  double max_buf_cap = 0.0;
  double min_buf_area = std::numeric_limits<double>::infinity();
  for (const auto& r : raw_reps) {
    if (r.is_inverter || r.is_delay_cell) continue;
    max_vt = std::max(max_vt, r.vt_rank);
    if (std::isfinite(r.max_cap_f) && r.max_cap_f > 0.0f) {
      max_buf_cap = std::max(max_buf_cap, static_cast<double>(r.max_cap_f));
    }
    if (r.area_dbu2 > 0.0) min_buf_area = std::min(min_buf_area, r.area_dbu2);
  }
  const double min_iso_cap =
      (scale.c_buf_typ > 0.0f)
          ? std::min(9.0 * static_cast<double>(scale.c_buf_typ), 0.14 * max_buf_cap)
          : (0.14 * max_buf_cap);

  std::vector<IsoBuf> cand_bufs;
  for (const auto& r : raw_reps) {
    if (r.is_inverter || r.is_delay_cell) continue;
    if (candidates.vtGroups().count > 1 && max_vt >= 0 && r.vt_rank != max_vt) continue;
    // Small, low-Cin buffers are critical for unloading Launch-FF Q pins and medium-fanout
    // (10-35 fF) logic outputs without injecting heavy Cin on the driver!
    if (!logic && !drv_is_seq && std::isfinite(r.max_cap_f) &&
        static_cast<double>(r.max_cap_f) < min_iso_cap) {
      continue;
    }
    if (!logic && !drv_is_seq && std::isfinite(min_buf_area) && r.area_dbu2 < 1.40 * min_buf_area &&
        raw_reps.size() > 2) {
      continue;
    }
    std::string in_t, out_t;
    for (const auto& t : design.masterTermNames(r.master)) {
      if (timing.masterPinCap(r.master, t) > 0.0f && in_t.empty()) in_t = t;
      else if (!timing.masterOutputFunction(r.master, t).empty() && out_t.empty()) out_t = t;
    }
    if (in_t.empty() || out_t.empty()) continue;
    cand_bufs.push_back({r.master, std::move(in_t), std::move(out_t),
                         std::max(1e-16f, r.input_cap_f),
                         (std::isfinite(r.max_cap_f) && r.max_cap_f > 0.0f) ? r.max_cap_f : 1e-12f,
                         std::max(1, r.width_dbu), std::max(1.0, r.area_dbu2)});
  }
  if (cand_bufs.empty()) {
    // Fallback: allow any fastest-VT buffer when small test library has only 1-2 buffers.
    for (const auto& r : raw_reps) {
      if (r.is_inverter || r.is_delay_cell) continue;
      if (candidates.vtGroups().count > 1 && max_vt >= 0 && r.vt_rank != max_vt) continue;
      std::string in_t, out_t;
      for (const auto& t : design.masterTermNames(r.master)) {
        if (timing.masterPinCap(r.master, t) > 0.0f && in_t.empty()) in_t = t;
        else if (!timing.masterOutputFunction(r.master, t).empty() && out_t.empty()) out_t = t;
      }
      if (in_t.empty() || out_t.empty()) continue;
      cand_bufs.push_back({r.master, std::move(in_t), std::move(out_t),
                           std::max(1e-16f, r.input_cap_f),
                           (std::isfinite(r.max_cap_f) && r.max_cap_f > 0.0f) ? r.max_cap_f : 1e-12f,
                           std::max(1, r.width_dbu), std::max(1.0, r.area_dbu2)});
    }
  }
  if (cand_bufs.empty()) return std::nullopt;
  std::sort(cand_bufs.begin(), cand_bufs.end(), [](const IsoBuf& a, const IsoBuf& b) {
    if (a.in_cap != b.in_cap) return a.in_cap < b.in_cap;
    return a.max_cap > b.max_cap;
  });

  const auto drv_loc = design.pinLocation(dp);
  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
  const double dbu_per_m = dbu * 1e6;
  const double c_nom_per_dbu =
      std::max(1e-22, eval.parasitics().effectiveSignalCapFPerM() / dbu_per_m);
  const double fallback_r_per_dbu =
      std::max(1e-9, eval.parasitics().effectiveSignalResOhmPerM() / dbu_per_m);

  struct LoadInfo {
    size_t idx = 0;
    ieco::PinId pin = ieco::kInvalidId;
    bool movable = false;
    float cap = 0.0f;
    int32_t x = 0;
    int32_t y = 0;
    double dist_drv = 0.0;
    float slack = 0.0f;
    float elmore = 0.0f;
  };
  std::vector<LoadInfo> linfo;
  linfo.reserve(npins.size());
  double worst_slk = std::numeric_limits<double>::infinity();
  double pin_cap_sum = 0.0;
  double r_est_sum = 0.0;
  uint32_t r_est_cnt = 0;
  int32_t all_minx = drv_loc.x, all_maxx = drv_loc.x;
  int32_t all_miny = drv_loc.y, all_maxy = drv_loc.y;
  for (ieco::PinId p : npins) {
    if (p == dp || !design.isPinAlive(p)) continue;
    const float raw_rs = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
    if (std::isnan(raw_rs)) return std::nullopt;
    // Unconstrained / false-path / debug side loads have +inf slack: they are ideal
    // non-critical loads to isolate behind a buffer (never abort on +inf slack!).
    const bool is_unconstrained = !std::isfinite(raw_rs) || raw_rs > 1e-3f;
    const float rs = is_unconstrained ? 1.0f : raw_rs;
    const float wd = std::max(
        0.0f, std::max(timing.elmoreDelay(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                       timing.elmoreDelay(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall)));
    const auto pl = design.pinLocation(p);
    const double dist = std::abs(static_cast<double>(pl.x - drv_loc.x)) +
                        std::abs(static_cast<double>(pl.y - drv_loc.y));
    if (dist > 0.0 && orig_cap > 0.0f && std::isfinite(wd) && wd > 0.0f) {
      r_est_sum += static_cast<double>(wd) / (dist * static_cast<double>(orig_cap));
      ++r_est_cnt;
    }
    all_minx = std::min(all_minx, pl.x);
    all_maxx = std::max(all_maxx, pl.x);
    all_miny = std::min(all_miny, pl.y);
    all_maxy = std::max(all_maxy, pl.y);
    const float pc = std::max(0.0f, timing.pinInputCap(p));
    const bool movable = !design.pinIsIoPort(p);
    linfo.push_back({linfo.size(), p, movable, pc, pl.x, pl.y, dist, rs,
                     std::isfinite(wd) ? wd : 0.0f});
    if (!is_unconstrained) {
      worst_slk = std::min(worst_slk, static_cast<double>(rs));
    }
    pin_cap_sum += pc;
  }
  if (linfo.empty() || (!drv_is_seq && !logic && linfo.size() < 2u) || !std::isfinite(worst_slk)) {
    return std::nullopt;
  }

  const double old_hpwl =
      static_cast<double>(all_maxx - all_minx) + static_cast<double>(all_maxy - all_miny);
  const double wire_cap_total = std::max(0.0, static_cast<double>(orig_cap) - pin_cap_sum);
  // Preserve local GR detour factor so congested nets never underestimate post-split wire cap!
  const double c_eff_per_dbu = std::clamp(
      wire_cap_total / std::max(old_hpwl, 8.0 * dbu), c_nom_per_dbu, 4.0 * c_nom_per_dbu);
  const double r_per_dbu =
      (r_est_cnt > 0) ? (r_est_sum / static_cast<double>(r_est_cnt)) : fallback_r_per_dbu;

  std::vector<size_t> movable_ord;
  for (size_t i = 0; i < linfo.size(); ++i) {
    if (linfo[i].movable) movable_ord.push_back(i);
  }
  const size_t max_k = (linfo.size() > 1u) ? std::min(movable_ord.size(), linfo.size() - 1u) : 0u;
  if (max_k == 0u && !(drv_is_seq || logic)) return std::nullopt;

  // Build diverse non-critical load subsets:
  //   (A) Slack-easiest prefixes (top-1, 50%, 70%, slack-gap >= +0.15/+0.35/+0.50/+0.85 * d_fo4)
  //   (B) Remote slack-safe branches (dist >= 6*row_h with slack >= worst + 0.20*d_fo4, or
  //       dist >= 12*row_h with slack >= worst + 0.60*d_fo4) so balanced-slack medium-fanout
  //       heavy-wire nets still shed remote off-critical wire capacitance!
  std::set<std::vector<size_t>> cand_subsets;
  if (max_k > 0u) {
    // Quantize slack into deterministic 2ps buckets for strict weak ordering.
    auto slackBucket = [&](size_t idx) -> int64_t {
      const float s = linfo[idx].slack;
      if (!std::isfinite(s)) return std::numeric_limits<int64_t>::min();
      return static_cast<int64_t>(std::floor(static_cast<double>(s) / 2.0e-12));
    };
    std::sort(movable_ord.begin(), movable_ord.end(), [&](size_t a, size_t b) {
      const int64_t ba = slackBucket(a);
      const int64_t bb = slackBucket(b);
      if (ba != bb) return ba > bb;
      if (linfo[a].dist_drv != linfo[b].dist_drv) return linfo[a].dist_drv > linfo[b].dist_drv;
      return a < b;
    });
    auto addPrefix = [&](size_t k) {
      if (k >= 1u && k <= max_k) {
        std::vector<size_t> sub(movable_ord.begin(),
                                movable_ord.begin() + static_cast<ptrdiff_t>(k));
        std::sort(sub.begin(), sub.end());
        cand_subsets.insert(std::move(sub));
      }
    };
    if (static_cast<double>(linfo[movable_ord[0]].slack) >= worst_slk + 0.15 * d_fo4) {
      addPrefix(1u);
    }
    if (movable_ord.size() < linfo.size()) {
      addPrefix(movable_ord.size());
    }
    if (max_k >= 2u) {
      addPrefix(std::clamp<size_t>(linfo.size() / 2u, 2u, max_k));
    }
    if (linfo.size() >= 6u && max_k >= 2u) {
      addPrefix(std::clamp<size_t>((linfo.size() * 7u) / 10u, 2u, max_k));
    }
    for (double gap_mult : {0.15, 0.35, 0.50, 0.85}) {
      const double gap_s = gap_mult * static_cast<double>(d_fo4);
      size_t ck = 0;
      for (size_t idx : movable_ord) {
        if (static_cast<double>(linfo[idx].slack) >= worst_slk + gap_s) ++ck;
        else break;
      }
      if (ck >= 1u && ck <= max_k) addPrefix(ck);
    }

    std::vector<size_t> remote_safe;
    const double min_rem_dist = static_cast<double>(std::max(1, 6 * design.rowHeightDbu()));
    for (size_t idx : movable_ord) {
      if (static_cast<double>(linfo[idx].slack) >= worst_slk + 0.20 * d_fo4 &&
          linfo[idx].dist_drv >= min_rem_dist) {
        remote_safe.push_back(idx);
      }
    }
    std::sort(remote_safe.begin(), remote_safe.end(),
              [&](size_t a, size_t b) { return linfo[a].dist_drv > linfo[b].dist_drv; });
    for (size_t rk : {size_t(1), size_t(2), size_t(4)}) {
      if (rk <= remote_safe.size() && rk <= max_k) {
        std::vector<size_t> sub(remote_safe.begin(),
                                remote_safe.begin() + static_cast<ptrdiff_t>(rk));
        std::sort(sub.begin(), sub.end());
        cand_subsets.insert(std::move(sub));
      }
    }
  }
  if (cand_subsets.empty() && !logic && !drv_is_seq) return std::nullopt;

  // Analytically rank candidate (subset, buffer, location) tuples and keep top 2 for TrialScope.
  struct IsoCand {
    ieco::MasterId buf_mid = ieco::kInvalidId;
    ieco::PointDbu loc{};
    std::vector<ieco::PinId> moved_pins;
    double est_gain_s = 0.0;
  };
  std::vector<IsoCand> screened;
  const int32_t snap_r = std::max(1, design.rowHeightDbu()) * 8;
  const float max_iso_slew =
      (std::isfinite(drv_max_slew) && drv_max_slew > 0.0f)
          ? std::min(drv_max_slew * 0.88f, std::max(180e-12f, before_s * 0.95f))
          : std::max(220e-12f, before_s);

  for (const auto& moved_idxs : cand_subsets) {
    std::vector<uint8_t> is_moved(linfo.size(), 0);
    double moved_pin_c = 0.0;
    std::vector<ieco::PinId> moved_pins;
    moved_pins.reserve(moved_idxs.size());
    for (size_t li : moved_idxs) {
      is_moved[li] = 1;
      moved_pin_c += linfo[li].cap;
      moved_pins.push_back(linfo[li].pin);
    }

    int32_t bx = drv_loc.x, by = drv_loc.y;
    // Also compute off-critical branch centroid (25% along driver -> moved-subset centroid)
    // so packed driver neighborhoods still find a legal, low-cap trunk site!
    double moved_cx = 0.0, moved_cy = 0.0;
    for (size_t li : moved_idxs) {
      moved_cx += static_cast<double>(linfo[li].x);
      moved_cy += static_cast<double>(linfo[li].y);
    }
    const int32_t branch_x =
        moved_idxs.empty()
            ? drv_loc.x
            : static_cast<int32_t>(drv_loc.x +
                                   0.25 * (moved_cx / static_cast<double>(moved_idxs.size()) -
                                           static_cast<double>(drv_loc.x)));
    const int32_t branch_y =
        moved_idxs.empty()
            ? drv_loc.y
            : static_cast<int32_t>(drv_loc.y +
                                   0.25 * (moved_cy / static_cast<double>(moved_idxs.size()) -
                                           static_cast<double>(drv_loc.y)));
    if (eval.abacus() && eval.abacus()->active()) {
      const int32_t bw = cand_bufs.front().width_dbu;
      auto tryAnchor = [&](int32_t ax, int32_t ay, double max_dens) -> bool {
        const auto site = eval.abacus()->queryBufferSite(ax, ay, bw, snap_r, max_dens);
        if (site.place_buf_ok &&
            (rv == nullptr || !opts.use_gr_routes ||
             rv->congestionOverflowAt({site.snapped_x, site.snapped_y}) <= 1.0f)) {
          bx = site.snapped_x;
          by = site.snapped_y;
          return true;
        }
        return false;
      };
      bool site_ok = tryAnchor(drv_loc.x, drv_loc.y, 0.92);
      if (!site_ok) {
        site_ok = tryAnchor(branch_x, branch_y, 0.94);
      }
      if (!site_ok && rv != nullptr && opts.use_gr_routes) {
        const int32_t step = std::max(snap_r / 2, bw * 3);
        for (int ring = 1; ring <= 2 && !site_ok; ++ring) {
          static constexpr int kDx[8] = {1, -1, 0, 0, 1, -1, 1, -1};
          static constexpr int kDy[8] = {0, 0, 1, -1, 1, 1, -1, -1};
          for (int d = 0; d < 8; ++d) {
            const int32_t px = branch_x + kDx[d] * ring * step;
            const int32_t py = branch_y + kDy[d] * ring * step;
            if (rv->congestionOverflowAt({px, py}) > 1.0f) continue;
            const auto f2 = eval.abacus()->queryBufferSite(px, py, bw, std::max(snap_r / 2, bw * 2), 0.95);
            if (f2.place_buf_ok && rv->congestionOverflowAt({f2.snapped_x, f2.snapped_y}) <= 1.0f) {
              bx = f2.snapped_x;
              by = f2.snapped_y;
              site_ok = true;
              break;
            }
          }
        }
      }
      if (!site_ok) continue;
    }

    int32_t k_minx = std::min(drv_loc.x, bx), k_maxx = std::max(drv_loc.x, bx);
    int32_t k_miny = std::min(drv_loc.y, by), k_maxy = std::max(drv_loc.y, by);
    int32_t m_minx = bx, m_maxx = bx, m_miny = by, m_maxy = by;
    for (size_t i = 0; i < linfo.size(); ++i) {
      if (is_moved[i]) {
        m_minx = std::min(m_minx, linfo[i].x); m_maxx = std::max(m_maxx, linfo[i].x);
        m_miny = std::min(m_miny, linfo[i].y); m_maxy = std::max(m_maxy, linfo[i].y);
      } else {
        k_minx = std::min(k_minx, linfo[i].x); k_maxx = std::max(k_maxx, linfo[i].x);
        k_miny = std::min(k_miny, linfo[i].y); k_maxy = std::max(k_maxy, linfo[i].y);
      }
    }
    const double kept_hpwl = static_cast<double>(k_maxx - k_minx) + static_cast<double>(k_maxy - k_miny);
    const double moved_hpwl = static_cast<double>(m_maxx - m_minx) + static_cast<double>(m_maxy - m_miny);
    const float buf_load_cap = static_cast<float>(moved_pin_c + moved_hpwl * c_eff_per_dbu);
    const double shed_cap = moved_pin_c + std::max(0.0, old_hpwl - kept_hpwl) * c_eff_per_dbu;
    const double rem_pin_c = std::max(0.0, pin_cap_sum - moved_pin_c);
    const double rem_wire_c = kept_hpwl * c_eff_per_dbu;

    const IsoBuf* chosen = nullptr;
    float chosen_d = 0.0f, chosen_s = 0.0f;
    float orig_d1 = 0.0f, orig_s1 = 0.0f;
    for (const auto& b : cand_bufs) {
      if (static_cast<double>(b.in_cap) >= shed_cap * 0.82) continue;
      if (buf_load_cap > b.max_cap * 0.82f) continue;
      const float cand_orig_cap = static_cast<float>(rem_pin_c + rem_wire_c + b.in_cap);
      const float cap_shed_thresh = (before_s > 1.35f * slew_typ) ? 0.94f : 0.90f;
      if (cand_orig_cap >= orig_cap * cap_shed_thresh) continue;
      float od1 = 0.0f, os1 = 0.0f;
      if (!predictStage(drv_mid, drv_in_t, drv_out_t, cand_orig_cap, orig_in_slew, od1, os1)) {
        continue;
      }
      float bd = 0.0f, bs = 0.0f;
      if (!predictStage(b.mid, b.in_t, b.out_t, buf_load_cap, os1, bd, bs) || bs > max_iso_slew) {
        continue;
      }
      chosen = &b;
      chosen_d = bd;
      chosen_s = bs;
      orig_d1 = od1;
      orig_s1 = os1;
      break;
    }
    if (!chosen) continue;

    const double raw_gain = static_cast<double>(before_d - orig_d1);
    if (raw_gain <= 3e-12) continue;
    const double slew_credit =
        std::min(0.35 * raw_gain, 0.28 * std::max(0.0, static_cast<double>(before_s - orig_s1)));
    const double iso_slew_credit =
        (before_s > chosen_s + 0.75f * slew_typ)
            ? std::min(0.40 * raw_gain, 0.25 * static_cast<double>(before_s - chosen_s))
            : 0.0;
    const float new_orig_cap = static_cast<float>(rem_pin_c + rem_wire_c + chosen->in_cap);
    const double w_to_buf =
        r_per_dbu * (std::abs(static_cast<double>(drv_loc.x - bx)) +
                     std::abs(static_cast<double>(drv_loc.y - by))) *
        static_cast<double>(new_orig_cap);

    double after_min = std::numeric_limits<double>::infinity();
    bool moved_violates = false;
    for (size_t i = 0; i < linfo.size(); ++i) {
      double delta = raw_gain;
      if (!is_moved[i]) {
        delta += slew_credit;
      } else {
        const double w_leaf =
            r_per_dbu * (std::abs(static_cast<double>(bx - linfo[i].x)) +
                         std::abs(static_cast<double>(by - linfo[i].y))) *
            static_cast<double>(buf_load_cap);
        delta += iso_slew_credit - (w_to_buf + static_cast<double>(chosen_d) + w_leaf);
        if (static_cast<double>(linfo[i].slack) + delta <
            std::min(0.30 * static_cast<double>(d_fo4), static_cast<double>(linfo[i].slack))) {
          moved_violates = true;
          break;
        }
      }
      after_min = std::min(after_min, static_cast<double>(linfo[i].slack) + delta);
    }
    if (moved_violates || after_min <= worst_slk + 3e-12) continue;
    screened.push_back({chosen->mid, {bx, by}, std::move(moved_pins), after_min - worst_slk});
  }
  // Also consider one positive buffer driving the entire fanout. Equal-slack
  // sinks need this option even when there is no noncritical subset.
  if ((drv_is_seq || logic) && worst_slk < 0.0 && !design.isInstProtected(di) &&
      movable_ord.size() == linfo.size() &&
      std::all_of(linfo.begin(), linfo.end(), [&](const LoadInfo& li) {
        return movableIsolationLoad(design, timing, li.pin);
      })) {
    std::vector<ieco::PinId> sinks;
    for (const auto& li : linfo) sinks.push_back(li.pin);
    // The original tree's measured load is a better estimate for a
    // complete move than two HPWL boxes. Screen with driver delay plus the
    // added wire and buffer delay, then reuse the ordinary ECO trial.
    for (const auto& b : cand_bufs) {
      if (b.in_cap >= 0.70f * orig_cap || orig_cap > b.max_cap * 0.94f) continue;
      int32_t bx = drv_loc.x, by = drv_loc.y;
      if (eval.abacus() && eval.abacus()->active()) {
        const auto site = eval.abacus()->queryBufferSite(bx, by, b.width_dbu, snap_r, 0.92);
        if (!site.place_buf_ok) continue;
        bx = site.snapped_x;
        by = site.snapped_y;
      }
      const ieco::PointDbu loc{bx, by};
      if (rv && opts.use_gr_routes && rv->congestionOverflowAt(loc) > 1.0f) continue;
      const double dist = std::abs(static_cast<double>(drv_loc.x) - bx) +
                          std::abs(static_cast<double>(drv_loc.y) - by);
      const float new_cap = b.in_cap + static_cast<float>(c_eff_per_dbu * dist);
      if (new_cap >= 0.80f * orig_cap) continue;
      float qd = 0.0f, qs = 0.0f, bd = 0.0f, bs = 0.0f;
      if (!predictStage(drv_mid, drv_in_t, drv_out_t, new_cap, orig_in_slew, qd, qs) ||
          !predictStage(b.mid, b.in_t, b.out_t, orig_cap, qs, bd, bs) ||
          bs > max_iso_slew) continue;
      const double gain = static_cast<double>(before_d - qd - bd) -
                          r_per_dbu * dist * new_cap +
                          0.25 * std::max(0.0f, before_s - bs);
      if (!std::isfinite(gain) || gain <= (logic ? 0.0 : 3e-12)) continue;
      screened.push_back({b.mid, loc, sinks, gain});
    }
  }
  if (screened.empty()) return std::nullopt;
  std::sort(screened.begin(), screened.end(),
            [](const IsoCand& a, const IsoCand& b) { return a.est_gain_s > b.est_gain_s; });
  if (screened.size() > 2u) screened.resize(2u);

  // Verify top analytical winners inside exact LocalConeEvaluator::TrialScope!
  std::vector<ieco::InstId> seeds = {di};
  std::vector<ieco::PinId> watched;
  watched.reserve(linfo.size());
  for (const auto& li : linfo) watched.push_back(li.pin);
  const bool full_trial = opts.full_incremental_buffer_trial && rv == nullptr;
  const auto base = full_trial ? eval.measureAuthoritativeBaseline(watched, {&net, 1})
                               : eval.measureCone(watched, {&net, 1});
  if (full_trial && !validBufferTrial(base, opts)) return std::nullopt;
  // When live ExactEgr + CapTable3D trial routing is active, evaluate against the live 3D GR
  // baseline `base` (consistent with TrialScope's estimateNetTrialGlobalRouteRc) instead of
  // falling back to 2D Steiner!
  const auto eval_base = (opts.use_gr_routes && rv != nullptr && !rv->isUsingExactEgr())
                             ? eval.measureSteinerBaseline(seeds, watched, {&net, 1})
                             : base;
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  const float min_buf_gain = std::max(opts.min_gain_s, std::max(3e-12f, 0.04f * d_fo4));

  std::optional<StructuralProposal> best_prop;
  for (const auto& cand : screened) {
    const bool whole_logic = logic && cand.moved_pins.size() == linfo.size();
    ieco::BufferTreePlan plan;
    plan.net = net;
    plan.nodes.push_back(ieco::BufferTreeNode{cand.buf_mid, cand.loc, cand.moved_pins, {}});

    analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, {&net, 1});
    ieco::BufferInsertionOptions bio;
    bio.buffer_name_prefix = "iso_buf";
    bio.net_name_prefix = "iso_net";
    const auto edits = design.applyBufferTree(plan, bio);
    if (!edits.ok || edits.insertions.empty()) continue;

    std::vector<ieco::NetId> created_nets;
    double added_area_um2 = 0.0;
    double added_leak_w = 0.0;
    double field_mult = 1.0;
    for (const auto& ins : edits.insertions) {
      if (ins.output_net != ieco::kInvalidId) {
        trial.trackCreatedNet(ins.output_net);
        created_nets.push_back(ins.output_net);
      }
      if (ins.buffer != ieco::kInvalidId && design.isInstAlive(ins.buffer)) {
        const ieco::MasterId bm = design.instMaster(ins.buffer);
        const auto bsz = design.masterSize(bm);
        added_area_um2 += static_cast<double>(bsz.w) * bsz.h * inv_dbu2;
        added_leak_w += timing.cellLeakagePowerW(bm);
        const auto loc = design.instLocation(ins.buffer);
        if (opts.field_port) {
          field_mult = std::max(field_mult,
                                static_cast<double>(opts.field_port->localAreaPenaltyFactor(loc)));
        }
        if (eval.abacus()) eval.abacus()->insertCell(ins.buffer, loc.x, loc.y);
      }
    }
    if (eval.abacus() && !trial.flushAbacusMoves()) continue;

    // Two-stage screen when full_trial is requested: prune obvious DRV/hold/timing losers
    // with fast local projection before escalating to authoritative full incremental STA.
    analysis::LocalConeMetrics after;
    if (full_trial) {
      const auto fast = trial.evaluateTrial(watched, created_nets);
      const bool fast_drv_ok =
          !opts.use_gr_routes ||
          (fast.worst_slew_ratio <= std::max(eval_base.worst_slew_ratio + 0.05f, 0.98f) &&
           fast.worst_cap_ratio <= std::max(eval_base.worst_cap_ratio + 0.05f, 0.99f));
      if (!fast_drv_ok || !passesHoldAndDrvGuard(eval_base, fast, opts)) continue;
      const float fw = fast.global_wns - eval_base.global_wns;
      const float fc = (std::isfinite(fast.cone_worst_slack) &&
                        std::isfinite(eval_base.cone_worst_slack))
                           ? (fast.cone_worst_slack - eval_base.cone_worst_slack)
                           : 0.0f;
      const float ft = fast.global_tns - eval_base.global_tns;
      const bool fast_drv_win = (fast.totalLocalDrv() < eval_base.totalLocalDrv()) ||
                                (base.totalLocalDrv() > 0 && fast.totalLocalDrv() < base.totalLocalDrv());
      if (fw < -opts.wns_tolerance_s - 3e-12f) continue;
      if (!(fc > 0.5e-12f || fw > 0.5e-12f || ft > 2e-12f || fast_drv_win)) continue;
      after = trial.evaluateFullIncremental(watched, created_nets);
    } else {
      after = trial.evaluateTrial(watched, created_nets);
    }
    if (full_trial && !validBufferTrial(after, opts)) continue;
    if (!std::isfinite(after.cone_worst_slack) && std::isfinite(eval_base.cone_worst_slack)) {
      continue;
    }
    const bool drv_ratio_ok =
        !opts.use_gr_routes ||
        (after.worst_slew_ratio <= std::max(eval_base.worst_slew_ratio + 0.03f, 0.96f) &&
         after.worst_cap_ratio <= std::max(eval_base.worst_cap_ratio + 0.03f, 0.97f));
    if (!drv_ratio_ok || !passesHoldAndDrvGuard(eval_base, after, opts)) continue;

    const float wns_g = after.global_wns - eval_base.global_wns;
    const float cone_g = after.cone_worst_slack - eval_base.cone_worst_slack;
    const bool drv_cleared =
        (after.totalLocalDrv() < eval_base.totalLocalDrv()) ||
        (base.totalLocalDrv() > 0 && after.totalLocalDrv() < base.totalLocalDrv() &&
         after.worst_slew_ratio <= 0.90f && after.worst_cap_ratio <= 0.90f);
    const bool strong_timing_win =
        (cone_g > min_buf_gain || wns_g > min_buf_gain) && cone_g >= -opts.wns_tolerance_s;
    if (whole_logic) {
      if (!detail::branchSplitImprovesSetup(cone_g, wns_g, after.global_tns - eval_base.global_tns,
                                             min_buf_gain, opts.wns_tolerance_s)) continue;
    } else if (wns_g < -opts.wns_tolerance_s || !(strong_timing_win || drv_cleared)) {
      continue;
    }

    const double tot_disp_um = static_cast<double>(trial.totalAbacusDisplacementDbu()) / dbu;
    StructuralProposal prop;
    prop.kind = StructuralProposalKind::kLoadIsolation;
    prop.logic_isolation = whole_logic;
    prop.op_class = SetupOpClass::kLoadIsolation;
    prop.primary_inst = di;
    prop.primary_net = net;
    prop.touched_insts.push_back(di);
    prop.touched_nets.push_back(net);
    prop.vg_plan = std::move(plan);
    prop.wns_gain_s = wns_g;
    prop.tns_gain_s = after.global_tns - eval_base.global_tns;
    prop.out_gain_s = cone_g;
    prop.area_delta_um2 = added_area_um2;
    prop.leak_delta_w = added_leak_w;
    prop.total_disp_um = tot_disp_um;
    prop.inserted_buffers = static_cast<uint32_t>(edits.insertions.size());
    prop.drv_win = drv_cleared;

    if (opts.bonn_cost_model != nullptr) {
      const double orig_slk =
          (std::isfinite(opts.active_orig_slack_s) && opts.active_orig_slack_s < 1e10f)
              ? static_cast<double>(opts.active_orig_slack_s)
              : static_cast<double>(eval_base.cone_worst_slack);
      const double rem_gap = std::max(0.0, opts.target_slack_s - orig_slk);
      const double cal =
          opts.gain_calibrator ? opts.gain_calibrator->scale(SetupOpClass::kLoadIsolation) : 1.0;
      double t_val = opts.bonn_cost_model->evaluateTimingValue(
          opts.cone_weight, static_cast<double>(cone_g) * cal, static_cast<double>(wns_g) * cal,
          0.0, rem_gap, 0.0);
      if (t_val <= 0.0 && !drv_cleared) continue;
      if (drv_cleared && t_val <= 0.0) t_val = std::max<double>(min_buf_gain, 5e-12);
      const auto cb = opts.bonn_cost_model->evaluateCost(
          added_area_um2, added_leak_w, tot_disp_um, static_cast<int>(prop.inserted_buffers),
          field_mult);
      prop.is_tier0 = cb.is_tier0;
      prop.timing_value_s = t_val;
      prop.roi = opts.bonn_cost_model->computeRoi(t_val, cb);
      if (!drv_cleared && !cb.is_tier0 && prop.roi < opts.roi_shadow_price_s) continue;
    } else {
      prop.timing_value_s = std::max(static_cast<double>(wns_g), static_cast<double>(cone_g));
      prop.roi = prop.timing_value_s;
    }

    if (!best_prop || prop.roi > best_prop->roi) {
      best_prop = std::move(prop);
    }
  }
  return best_prop;
}

std::optional<StructuralProposal> probeInverterPair(ieco::NetId net,
                                                    analysis::LocalConeEvaluator& eval,
                                                    const analysis::TechDesignScale& scale,
                                                    const CellCandidates& candidates,
                                                    const SetupOpOptions& opts) {
  if (opts.zero_displacement_only || !opts.include_inverters) return std::nullopt;
  auto& design = eval.design();
  auto& timing = eval.timing();
  if (!design.isNetAlive(net) || design.isClockNet(net) || timing.isClockNet(net) ||
      design.isDontTouchNet(net)) {
    return std::nullopt;
  }
  const ieco::PinId dp = design.netDriverPin(net);
  if (dp == ieco::kInvalidId || !design.isPinAlive(dp) || timing.isClockPin(dp)) {
    return std::nullopt;
  }
  const ieco::InstId di = design.pinIsIoPort(dp) ? ieco::kInvalidId : design.pinInst(dp);
  if (di == ieco::kInvalidId || !design.isInstAlive(di)) return std::nullopt;
  const ieco::MasterId drv_mid = design.instMaster(di);
  // Never stack an inverter pair directly behind an existing BUF/INV repeater!
  if (timing.isMasterClockGating(drv_mid) || timing.isMasterBuffer(drv_mid) ||
      timing.isMasterInverter(drv_mid)) {
    return std::nullopt;
  }

  const auto npins = design.netPins(net);
  if (npins.size() < 2u || npins.size() > 129u) return std::nullopt;

  const ieco::RoutingView* rv = eval.routing().isAttached() ? &eval.routing() : nullptr;
  if (eval.abacus() && eval.abacus()->active() &&
      eval.abacus()->averageSubrowUtilization() >= opts.max_utilization) {
    return std::nullopt;
  }

  const auto drv_loc = design.pinLocation(dp);
  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
  const float orig_cap = timing.netTotalCap(net, ieco::CornerMode::kLate);
  if (!std::isfinite(orig_cap) || orig_cap <= 0.0f) return std::nullopt;
  const float drv_max_cap = timing.pinMaxCapLimit(dp);

  std::vector<ieco::PinId> all_movable;
  double max_dist = 0.0;
  int64_t load_x = 0, load_y = 0;
  float crit_slk = std::numeric_limits<float>::infinity();
  ieco::PointDbu crit_loc = drv_loc;
  for (ieco::PinId p : npins) {
    if (p == dp || !design.isPinAlive(p)) continue;
    if (design.pinIsIoPort(p)) continue;
    all_movable.push_back(p);
    const auto pl = design.pinLocation(p);
    load_x += pl.x;
    load_y += pl.y;
    const double d = std::abs(static_cast<double>(pl.x - drv_loc.x)) +
                     std::abs(static_cast<double>(pl.y - drv_loc.y));
    max_dist = std::max(max_dist, d);
    const float sl = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
    if (std::isfinite(sl) && sl < crit_slk) {
      crit_slk = sl;
      crit_loc = pl;
    }
  }
  if (all_movable.empty()) return std::nullopt;

  // Never stack a 2-stage INV->INV pair in front of an existing critical or sole BUF/INV
  // repeater (prevents 3-stage `inv2_buf -> inv2_buf -> rd_buf/midhfn` chains; let RTO
  // dissolve + rebuild the entire tree into a clean 2-stage tree instead!).
  const float inv2_crit_band_s =
      std::isfinite(crit_slk)
          ? (crit_slk + std::max(2.0f * std::max(scale.d_fo4, 20e-12f), 80e-12f))
          : std::numeric_limits<float>::infinity();
  for (ieco::PinId p : all_movable) {
    const float sl = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
    const bool is_crit_or_sole =
        (all_movable.size() == 1u) || !std::isfinite(inv2_crit_band_s) ||
        (std::isfinite(sl) && sl <= inv2_crit_band_s);
    if (is_crit_or_sole && downstreamRepeaterDepth(design, timing, p, 1u) >= 1u) {
      return std::nullopt;
    }
  }

  const bool use_centroid = opts.use_centroid_inverter_pair_sites || opts.search.ops;
  const double min_inv2_dist =
      std::clamp(75.0 * static_cast<double>(std::max(1, design.rowHeightDbu())), 12.0 * dbu,
                 140.0 * dbu);
  const bool heavy_cap =
      (scale.c_buf_typ > 0.0f && orig_cap >= (use_centroid ? 8.0f : 14.0f) * scale.c_buf_typ) ||
      (std::isfinite(drv_max_cap) && drv_max_cap > 0.0f && orig_cap >= 0.45f * drv_max_cap);
  if (max_dist < min_inv2_dist && !heavy_cap) return std::nullopt;

  // Collect fastest-VT inverters sorted by ascending area (matching setup_ops.cpp:4984-5085).
  const auto raw_reps = candidates.repeaterCandidates(/*include_inverters=*/true);
  int max_vt = -1;
  for (const auto& r : raw_reps) {
    if (!r.is_inverter || r.is_delay_cell) continue;
    max_vt = std::max(max_vt, r.vt_rank);
  }
  std::vector<MasterCandidateInfo> fast_invs;
  for (const auto& r : raw_reps) {
    if (!r.is_inverter || r.is_delay_cell) continue;
    if (candidates.vtGroups().count > 1 && max_vt >= 0 && r.vt_rank != max_vt) continue;
    fast_invs.push_back(r);
  }
  if (fast_invs.size() < 2u) return std::nullopt;
  std::sort(fast_invs.begin(), fast_invs.end(),
            [](const MasterCandidateInfo& a, const MasterCandidateInfo& b) {
              if (a.area_dbu2 != b.area_dbu2) return a.area_dbu2 < b.area_dbu2;
              return a.drive_res_ohm > b.drive_res_ohm;
            });

  const size_t n_inv = fast_invs.size();
  const size_t small1 = std::min(n_inv - 2u, n_inv / 5u);
  const size_t small2 = std::min(n_inv - 1u, std::max(small1 + 1u, n_inv / 3u));
  const size_t mid1 = std::min(n_inv - 2u, n_inv / 3u);
  const size_t mid2 = std::min(n_inv - 1u, std::max(mid1 + 1u, (n_inv * 2u) / 3u));
  const std::array<std::pair<size_t, size_t>, 3> pairs = {
      {{small1, small2}, {mid1, mid2}, {mid2, std::min(n_inv - 1u, mid2 + 2u)}}};

  // Place INV_1 near driver (15% toward critical sink) and INV_2 at 45% toward critical sink.
  ieco::PointDbu loc1{drv_loc.x + static_cast<int32_t>((crit_loc.x - drv_loc.x) * 0.15),
                      drv_loc.y + static_cast<int32_t>((crit_loc.y - drv_loc.y) * 0.15)};
  ieco::PointDbu loc2{drv_loc.x + static_cast<int32_t>((crit_loc.x - drv_loc.x) * 0.45),
                      drv_loc.y + static_cast<int32_t>((crit_loc.y - drv_loc.y) * 0.45)};
  const int32_t snap_r = std::max(1, design.rowHeightDbu()) * 8;
  if (!use_centroid && eval.abacus() && eval.abacus()->active()) {
    const auto s1 = eval.abacus()->queryBufferSite(loc1.x, loc1.y, fast_invs[mid1].width_dbu, snap_r, 0.92);
    const auto s2 = eval.abacus()->queryBufferSite(loc2.x, loc2.y, fast_invs[mid2].width_dbu, snap_r, 0.92);
    if (!s1.place_buf_ok || !s2.place_buf_ok) return std::nullopt;
    if (rv != nullptr && opts.use_gr_routes &&
        (rv->congestionOverflowAt({s1.snapped_x, s1.snapped_y}) > 1.0f ||
         rv->congestionOverflowAt({s2.snapped_x, s2.snapped_y}) > 1.0f)) {
      return std::nullopt;
    }
    loc1 = {s1.snapped_x, s1.snapped_y};
    loc2 = {s2.snapped_x, s2.snapped_y};
  }

  std::vector<ieco::InstId> seeds = {di};
  std::vector<ieco::PinId> watched;
  for (ieco::PinId p : npins) {
    if (p != dp && design.isPinAlive(p)) watched.push_back(p);
  }
  const bool full_trial = opts.full_incremental_buffer_trial && rv == nullptr;
  const auto base = full_trial ? eval.measureAuthoritativeBaseline(watched, {&net, 1})
                               : eval.measureCone(watched, {&net, 1});
  if (full_trial && !validBufferTrial(base, opts)) return std::nullopt;
  // When live ExactEgr + CapTable3D trial routing is active, evaluate against the live 3D GR
  // baseline `base` (consistent with TrialScope's estimateNetTrialGlobalRouteRc) instead of
  // falling back to 2D Steiner!
  const auto eval_base = (opts.use_gr_routes && rv != nullptr && !rv->isUsingExactEgr())
                             ? eval.measureSteinerBaseline(seeds, watched, {&net, 1})
                             : base;
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  const float d_fo4 = (scale.d_fo4 > 0.0f) ? scale.d_fo4 : 45e-12f;
  const float min_buf_gain = std::max(opts.min_gain_s, 2.0f * std::max(3e-12f, 0.04f * d_fo4));

  std::optional<StructuralProposal> best_prop;
  std::set<std::pair<ieco::MasterId, ieco::MasterId>> tried_pairs;
  for (const auto& [i1, i2] : pairs) {
    const auto& m1 = fast_invs[i1];
    const auto& m2 = fast_invs[i2];
    if (!tried_pairs.emplace(m1.master, m2.master).second) continue;
    // Basic sanity: INV_1 Cin must meaningfully unload orig_cap, and INV_2 max_cap must cover loads.
    if (m1.input_cap_f >= orig_cap * 0.70f) continue;
    if (std::isfinite(m2.max_cap_f) && m2.max_cap_f > 0.0f && orig_cap > m2.max_cap_f * 1.15f) {
      continue;
    }

    ieco::PointDbu first = loc1;
    ieco::PointDbu second = loc2;
    if (use_centroid) {
      const int64_t n = static_cast<int64_t>(all_movable.size());
      const int64_t dx = load_x / n - drv_loc.x;
      const int64_t dy = load_y / n - drv_loc.y;
      auto along = [&](int k) -> ieco::PointDbu {
        return {static_cast<int32_t>(drv_loc.x + k * dx / 3),
                static_cast<int32_t>(drv_loc.y + k * dy / 3)};
      };
      first = along(1);
      second = along(2);
      if (eval.abacus() && eval.abacus()->active()) {
        const auto s1 = eval.abacus()->queryBufferSite(first.x, first.y, m1.width_dbu, snap_r, 0.92);
        const auto s2 = eval.abacus()->queryBufferSite(second.x, second.y, m2.width_dbu, snap_r, 0.92);
        if (!s1.place_buf_ok || !s2.place_buf_ok) continue;
        first = {s1.snapped_x, s1.snapped_y};
        second = {s2.snapped_x, s2.snapped_y};
        if (rv != nullptr && opts.use_gr_routes &&
            (rv->congestionOverflowAt(first) > 1.0f || rv->congestionOverflowAt(second) > 1.0f)) {
          continue;
        }
      }
    }
    ieco::BufferTreePlan plan;
    plan.net = net;
    // Node 0: INV_2 driving all movable loads; Node 1 (root, indeg=0): INV_1 driving Node 0.
    plan.nodes.push_back(ieco::BufferTreeNode{m2.master, second, all_movable, {}});
    plan.nodes.push_back(ieco::BufferTreeNode{m1.master, first, {}, {0}});

    analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, {&net, 1});
    ieco::BufferInsertionOptions bio;
    bio.buffer_name_prefix = "inv2_buf";
    bio.net_name_prefix = "inv2_net";
    const auto edits = design.applyBufferTree(plan, bio);
    if (!edits.ok || edits.insertions.size() != 2u) continue;

    std::vector<ieco::NetId> created_nets;
    double added_area_um2 = 0.0;
    double added_leak_w = 0.0;
    double field_mult = 1.0;
    for (const auto& ins : edits.insertions) {
      if (ins.output_net != ieco::kInvalidId) {
        trial.trackCreatedNet(ins.output_net);
        created_nets.push_back(ins.output_net);
      }
      if (ins.buffer != ieco::kInvalidId && design.isInstAlive(ins.buffer)) {
        const ieco::MasterId bm = design.instMaster(ins.buffer);
        const auto bsz = design.masterSize(bm);
        added_area_um2 += static_cast<double>(bsz.w) * bsz.h * inv_dbu2;
        added_leak_w += timing.cellLeakagePowerW(bm);
        const auto loc = design.instLocation(ins.buffer);
        if (opts.field_port) {
          field_mult = std::max(field_mult,
                                static_cast<double>(opts.field_port->localAreaPenaltyFactor(loc)));
        }
        if (eval.abacus()) eval.abacus()->insertCell(ins.buffer, loc.x, loc.y);
      }
    }
    if (eval.abacus() && !trial.flushAbacusMoves()) continue;

    // Two-stage screen when full_trial is requested: prune obvious DRV/hold/timing losers
    // with fast local projection before escalating to authoritative full incremental STA.
    analysis::LocalConeMetrics after;
    if (full_trial) {
      const auto fast = trial.evaluateTrial(watched, created_nets);
      const bool fast_drv_ok =
          !opts.use_gr_routes ||
          (fast.worst_slew_ratio <= std::max(eval_base.worst_slew_ratio + 0.05f, 0.98f) &&
           fast.worst_cap_ratio <= std::max(eval_base.worst_cap_ratio + 0.05f, 0.99f));
      if (!fast_drv_ok || !passesHoldAndDrvGuard(eval_base, fast, opts)) continue;
      const float fw = fast.global_wns - eval_base.global_wns;
      const float fc = (std::isfinite(fast.cone_worst_slack) &&
                        std::isfinite(eval_base.cone_worst_slack))
                           ? (fast.cone_worst_slack - eval_base.cone_worst_slack)
                           : 0.0f;
      const float ft = fast.global_tns - eval_base.global_tns;
      const bool fast_drv_win = (fast.totalLocalDrv() < eval_base.totalLocalDrv()) ||
                                (base.totalLocalDrv() > 0 && fast.totalLocalDrv() < base.totalLocalDrv());
      if (fw < -opts.wns_tolerance_s - 3e-12f) continue;
      if (!(fc > 0.5e-12f || fw > 0.5e-12f || ft > 2e-12f || fast_drv_win)) continue;
      after = trial.evaluateFullIncremental(watched, created_nets);
    } else {
      after = trial.evaluateTrial(watched, created_nets);
    }
    if (full_trial && !validBufferTrial(after, opts)) continue;
    if (!std::isfinite(after.cone_worst_slack) && std::isfinite(eval_base.cone_worst_slack)) {
      continue;
    }
    const bool drv_ratio_ok =
        !opts.use_gr_routes ||
        (after.worst_slew_ratio <= std::max(eval_base.worst_slew_ratio + 0.03f, 0.96f) &&
         after.worst_cap_ratio <= std::max(eval_base.worst_cap_ratio + 0.03f, 0.97f));
    if (!drv_ratio_ok || !passesHoldAndDrvGuard(eval_base, after, opts)) continue;

    const float wns_g = after.global_wns - eval_base.global_wns;
    const float cone_g = after.cone_worst_slack - eval_base.cone_worst_slack;
    const bool drv_cleared =
        (after.totalLocalDrv() < eval_base.totalLocalDrv()) ||
        (base.totalLocalDrv() > 0 && after.totalLocalDrv() < base.totalLocalDrv() &&
         after.worst_slew_ratio <= 0.90f && after.worst_cap_ratio <= 0.90f);
    const bool strong_timing_win =
        (cone_g > min_buf_gain || wns_g > min_buf_gain) && cone_g >= -opts.wns_tolerance_s;
    if (wns_g < -opts.wns_tolerance_s || !(strong_timing_win || drv_cleared)) continue;

    const double tot_disp_um = static_cast<double>(trial.totalAbacusDisplacementDbu()) / dbu;
    StructuralProposal prop;
    prop.kind = StructuralProposalKind::kInverterPair;
    prop.op_class = SetupOpClass::kInverterPair;
    prop.primary_inst = di;
    prop.primary_net = net;
    prop.touched_insts.push_back(di);
    prop.touched_nets.push_back(net);
    prop.vg_plan = std::move(plan);
    prop.wns_gain_s = wns_g;
    prop.tns_gain_s = after.global_tns - eval_base.global_tns;
    prop.out_gain_s = cone_g;
    prop.area_delta_um2 = added_area_um2;
    prop.leak_delta_w = added_leak_w;
    prop.total_disp_um = tot_disp_um;
    prop.inserted_buffers = 2u;
    prop.drv_win = drv_cleared;

    if (opts.bonn_cost_model != nullptr) {
      const double orig_slk =
          (std::isfinite(opts.active_orig_slack_s) && opts.active_orig_slack_s < 1e10f)
              ? static_cast<double>(opts.active_orig_slack_s)
              : static_cast<double>(eval_base.cone_worst_slack);
      const double rem_gap = std::max(0.0, opts.target_slack_s - orig_slk);
      const double cal =
          opts.gain_calibrator ? opts.gain_calibrator->scale(SetupOpClass::kInverterPair) : 1.0;
      double t_val = opts.bonn_cost_model->evaluateTimingValue(
          opts.cone_weight, static_cast<double>(cone_g) * cal, static_cast<double>(wns_g) * cal,
          0.0, rem_gap, 0.0);
      if (t_val <= 0.0 && !drv_cleared) continue;
      if (drv_cleared && t_val <= 0.0) t_val = std::max<double>(min_buf_gain, 5e-12);
      const auto cb = opts.bonn_cost_model->evaluateCost(
          added_area_um2, added_leak_w, tot_disp_um, 2, field_mult);
      prop.is_tier0 = cb.is_tier0;
      prop.timing_value_s = t_val;
      prop.roi = opts.bonn_cost_model->computeRoi(t_val, cb);
      if (!drv_cleared && !cb.is_tier0 && prop.roi < opts.roi_shadow_price_s) continue;
    } else {
      prop.timing_value_s = std::max(static_cast<double>(wns_g), static_cast<double>(cone_g));
      prop.roi = prop.timing_value_s;
    }

    if (!best_prop || prop.roi > best_prop->roi) {
      best_prop = std::move(prop);
    }
  }
  return best_prop;
}

SetupOpOutcome tryEndpointFFMove(ieco::InstId ff_inst, ieco::PinId endpoint_pin,
                                 analysis::LocalConeEvaluator& eval,
                                 const CellCandidates& candidates,
                                 const DelayPenaltyTable* dap_table,
                                 const SetupOpOptions& opts) {
  SetupOpOutcome out;
  auto& design = eval.design();
  auto& timing = eval.timing();
  if (!design.isInstAlive(ff_inst) || design.isInstProtected(ff_inst) ||
      !design.isInstSequential(ff_inst) || endpoint_pin == ieco::kInvalidId ||
      !design.isPinAlive(endpoint_pin) || design.pinInst(endpoint_pin) != ff_inst) {
    return out;
  }
  const ieco::MasterId cur_m = design.instMaster(ff_inst);
  if (timing.isMasterClockGating(cur_m)) return out;

  const std::string data_term(design.pinTermName(endpoint_pin));
  auto cands = candidates.endpointFfCandidates(
      cur_m, design, timing, data_term, opts.zero_displacement_only, 8);
  // ALWAYS include faster same-drive same-footprint VT siblings
  // (0 displacement, 0 area, 0 CK-cap growth!) so HVT->RVT->LVT Capture FF promotions
  // (+38..+84ps t_su(D) reduction) are never missed by drive-sorted candidate truncation!
  const auto* cur_ci_ep = candidates.info(cur_m);
  if (cur_ci_ep) {
    const auto cur_sz_ep = design.masterSize(cur_m);
    for (ieco::MasterId vm : candidates.sameDriveVtCandidates(cur_m)) {
      const auto* vci = candidates.info(vm);
      if (!vci || vci->vt_rank <= cur_ci_ep->vt_rank) continue;
      const auto vsz = design.masterSize(vm);
      if (vsz.w != cur_sz_ep.w || vsz.h != cur_sz_ep.h) continue;
      if (std::find(cands.begin(), cands.end(), vm) == cands.end()) {
        cands.insert(cands.begin(), vm);
      }
    }
  }
  if (cands.empty()) return out;

  // Capture FF clock-pin baseline cap for two-sided CK-cap protection.
  std::string ck_term;
  float cur_ck_cap = 0.0f;
  for (ieco::PinId p : design.instPins(ff_inst)) {
    if (!design.isPinAlive(p) || !timing.isClockPin(p)) continue;
    ck_term = std::string(design.pinTermName(p));
    const float cr = timing.pinInputCap(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const float cf = timing.pinInputCap(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    cur_ck_cap = std::max(std::isfinite(cr) ? cr : 0.0f, std::isfinite(cf) ? cf : 0.0f);
    break;
  }

  const ieco::NetId d_net = design.pinNet(endpoint_pin);
  std::vector<ieco::InstId> seeds{ff_inst};
  if (d_net != ieco::kInvalidId && design.isNetAlive(d_net) && !design.isClockNet(d_net)) {
    const ieco::PinId drv = design.netDriverPin(d_net);
    if (drv != ieco::kInvalidId && !design.pinIsIoPort(drv)) {
      const ieco::InstId di = design.pinInst(drv);
      if (di != ieco::kInvalidId && di != ff_inst && design.isInstAlive(di)) {
        seeds.push_back(di);
      }
    }
  }

  std::vector<ieco::PinId> watched;
  std::vector<ieco::PinId> out_watched;
  std::vector<ieco::NetId> local_nets;
  std::unordered_set<ieco::PinId> seen_pins;
  std::unordered_set<ieco::NetId> seen_nets;
  auto addWatch = [&](ieco::PinId p) {
    if (p != ieco::kInvalidId && design.isPinAlive(p) && seen_pins.insert(p).second) {
      watched.push_back(p);
    }
  };
  addWatch(endpoint_pin);
  for (ieco::PinId p : design.instPins(ff_inst)) {
    if (!design.isPinAlive(p) || timing.isClockPin(p)) continue;
    const ieco::NetId n = design.pinNet(p);
    if (n == ieco::kInvalidId || !design.isNetAlive(n) || design.isClockNet(n)) continue;
    if (seen_nets.insert(n).second) local_nets.push_back(n);
    const bool is_out = (design.pinDir(p) == ieco::PinDir::kOutput);
    if (is_out) {
      addWatch(p);
      out_watched.push_back(p);
      for (ieco::PinId np : design.netPins(n)) {
        if (np != p && design.isPinAlive(np)) {
          addWatch(np);
          out_watched.push_back(np);
        }
      }
    } else {
      addWatch(p);
      const ieco::PinId drv = design.netDriverPin(n);
      for (ieco::PinId np : design.netPins(n)) {
        if (np != p && np != drv && design.isPinAlive(np)) addWatch(np);
      }
    }
  }

  auto worstSlackOf = [&](const std::vector<ieco::PinId>& pins) -> float {
    float w = std::numeric_limits<float>::infinity();
    for (ieco::PinId p : pins) {
      if (!design.isPinAlive(p)) continue;
      const float s = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
      if (std::isfinite(s)) w = std::min(w, s);
    }
    return w;
  };
  const auto base = eval.measureCone(watched, local_nets);
  const float base_ep_slack = timing.pinWorstSlack(endpoint_pin, ieco::CornerMode::kLate);
  const float base_out_slack = worstSlackOf(out_watched);
  if (!std::isfinite(base_ep_slack)) return out;

  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
  const auto* cur_info = candidates.info(cur_m);
  const float field_mult =
      opts.field_port ? opts.field_port->localAreaPenaltyFactor(design.instLocation(ff_inst)) : 1.0f;
  const auto orig_loc = design.instLocation(ff_inst);
  const int64_t max_disp_dbu =
      static_cast<int64_t>(std::max(1, design.rowHeightDbu())) * 4;
  const int64_t max_neighbor_disp_dbu =
      static_cast<int64_t>(std::max(1, design.rowHeightDbu())) *
      ((opts.use_gr_routes && eval.routing().isAttached()) ? 8 : 12);

  ieco::MasterId best_m = ieco::kInvalidId;
  double best_score = 0.0;
  SetupOpOutcome best_outcome;

  const bool at_util_cap =
      !opts.zero_displacement_only && eval.abacus() && eval.abacus()->active() &&
      eval.abacus()->averageSubrowUtilization() >= opts.max_utilization;

  for (ieco::MasterId cand_m : cands) {
    if (cand_m == cur_m) continue;
    const auto cs = design.masterSize(cur_m);
    const auto ns = design.masterSize(cand_m);
    if (opts.zero_displacement_only && (ns.w > cs.w || ns.h != cs.h)) continue;
    if (at_util_cap && ns.w > cs.w) continue;
    float delta_ck_cap = 0.0f;
    if (!ck_term.empty() && cur_ck_cap > 0.0f) {
      const float ncr = timing.masterPinCap(cand_m, ck_term, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const float ncf = timing.masterPinCap(cand_m, ck_term, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
      const float cand_ck = std::max(std::isfinite(ncr) ? ncr : 0.0f, std::isfinite(ncf) ? ncf : 0.0f);
      delta_ck_cap = std::max(0.0f, cand_ck - cur_ck_cap);
      // Avoid blowing up clock-tree load cap when wider FFs double CK cap on a critical leaf.
      if (ns.w > cs.w && cand_ck > cur_ck_cap * 1.40f + 1.5e-15f) continue;
    }

    analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, local_nets);
    if (!design.replaceMaster(ff_inst, cand_m)) continue;
    if (!opts.zero_displacement_only && eval.abacus() && ns.w != cs.w) {
      eval.abacus()->resizeCell(ff_inst, ns.w);
      if (!trial.flushAbacusMoves()) continue;
      const auto new_loc = design.instLocation(ff_inst);
      const int64_t disp =
          std::abs(static_cast<int64_t>(new_loc.x) - static_cast<int64_t>(orig_loc.x)) +
          std::abs(static_cast<int64_t>(new_loc.y) - static_cast<int64_t>(orig_loc.y));
      if (disp > max_disp_dbu || trial.maxAbacusDisplacementDbu() > max_neighbor_disp_dbu) continue;
    }

    const auto after = trial.evaluateTrial(watched, local_nets);
    if (!passesHoldAndDrvGuard(base, after, opts)) continue;
    const float after_ep_slack = timing.pinWorstSlack(endpoint_pin, ieco::CornerMode::kLate);
    const float after_out_slack = worstSlackOf(out_watched);
    if (!std::isfinite(after_ep_slack)) continue;

    const float ep_g = after_ep_slack - base_ep_slack;
    const float wns_g = after.global_wns - base.global_wns;
    const float cone_g = after.cone_worst_slack - base.cone_worst_slack;
    // Require real improvement on the capture endpoint itself (prevents Q-drive ping-pong!).
    if (ep_g <= std::max(opts.min_gain_s, 1e-12f)) continue;
    if (wns_g < -opts.wns_tolerance_s) continue;
    if (cone_g < -opts.wns_tolerance_s) continue;
    // Never turn an outgoing Q path into a worse bottleneck than the endpoint itself!
    if (std::isfinite(base_out_slack) && std::isfinite(after_out_slack) &&
        after_out_slack < std::min(base_out_slack, base_ep_slack) - opts.wns_tolerance_s) {
      continue;
    }
    // Two-sided outgoing Q early-hold guard when dual corner is active.
    if (opts.check_hold && timing.hasDualCorner()) {
      const float hold_floor_q = std::min(base.global_hold_wns, opts.hold_margin_s) - 1.5e-12f;
      bool q_hold_bad = false;
      for (ieco::PinId op : out_watched) {
        if (!design.isPinAlive(op)) continue;
        const float qh = timing.pinWorstSlack(op, ieco::CornerMode::kEarly);
        if (std::isfinite(qh) && qh < hold_floor_q) {
          q_hold_bad = true;
          break;
        }
      }
      if (q_hold_bad) continue;
    }
    // Mild physical CK-cap growth tie-break penalty (~500 Ohm * delta_ck_cap) so zero-width
    // HVT->LVT Capture FF promotions cleanly beat wider FFs with extra clock load!
    const double ck_pen_s = static_cast<double>(delta_ck_cap) * 500.0;

    const double d_area_um2 =
        (static_cast<double>(ns.w) * static_cast<double>(ns.h) -
         static_cast<double>(cs.w) * static_cast<double>(cs.h)) /
        (dbu * dbu);
    const auto* ni = candidates.info(cand_m);
    const double d_leak_w = (cur_info && ni) ? (ni->leakage_w - cur_info->leakage_w) : 0.0;
    const double tot_disp_um = static_cast<double>(trial.totalAbacusDisplacementDbu()) / dbu;

    if (opts.bonn_cost_model != nullptr) {
      const double rem_gap = std::max(0.0, opts.target_slack_s - static_cast<double>(base_ep_slack));
      const double cal =
          opts.gain_calibrator ? opts.gain_calibrator->scale(SetupOpClass::kEndpointFF) : 1.0;
      const double t_val = opts.bonn_cost_model->evaluateTimingValue(
          opts.cone_weight, static_cast<double>(ep_g) * cal, static_cast<double>(wns_g) * cal,
          0.0, rem_gap, 0.0);
      if (t_val <= 0.0) continue;
      const auto cb = opts.bonn_cost_model->evaluateCost(d_area_um2, d_leak_w, tot_disp_um, 0,
                                                         static_cast<double>(field_mult));
      const double roi = opts.bonn_cost_model->computeRoi(t_val, cb);
      if (!cb.is_tier0 && roi < opts.roi_shadow_price_s) continue;
      const bool beats = (best_m == ieco::kInvalidId) || (roi > best_score);
      if (beats) {
        best_score = roi;
        best_m = cand_m;
        best_outcome.wns_gain_s = wns_g;
        best_outcome.tns_gain_s = after.global_tns - base.global_tns;
        best_outcome.cone_slack_gain_s = ep_g;
        best_outcome.chosen_master = cand_m;
        best_outcome.area_delta_um2 = d_area_um2;
        best_outcome.leak_delta_w = d_leak_w;
        best_outcome.total_disp_um = tot_disp_um;
        best_outcome.timing_value_s = t_val;
        best_outcome.roi = roi;
        best_outcome.is_tier0 = cb.is_tier0;
      }
      continue;
    }

    double dap_pen = 0.0;
    if (dap_table && dap_table->valid() && cur_info && ni) {
      dap_pen = dap_table->penaltyDelta(
          ni->input_cap_f, cur_info->input_cap_f,
          ni->area_dbu2 / (dbu * dbu), cur_info->area_dbu2 / (dbu * dbu),
          opts.dap_area_weight_ps_per_um2 * static_cast<double>(field_mult));
    }
    const double pen_scale = (wns_g > opts.min_gain_s) ? 0.15 : 0.30;
    const double eff_gain =
        std::max(static_cast<double>(ep_g), static_cast<double>(wns_g)) -
        std::max(0.0, dap_pen * pen_scale) - ck_pen_s;
    if (eff_gain > std::max<double>(opts.min_gain_s, 1e-12) && eff_gain > best_score) {
      best_score = eff_gain;
      best_m = cand_m;
      best_outcome.wns_gain_s = wns_g;
      best_outcome.tns_gain_s = after.global_tns - base.global_tns;
      best_outcome.cone_slack_gain_s = ep_g;
      best_outcome.chosen_master = cand_m;
      best_outcome.area_delta_um2 = d_area_um2;
      best_outcome.leak_delta_w = d_leak_w;
      best_outcome.total_disp_um = tot_disp_um;
    }
  }

  if (best_m != ieco::kInvalidId) {
    if (opts.dry_run) {
      return best_outcome;
    }
    analysis::LocalConeEvaluator::TrialScope commit_trial(eval, seeds, local_nets);
    if (design.replaceMaster(ff_inst, best_m)) {
      if (!opts.zero_displacement_only && eval.abacus()) {
        const auto cs = design.masterSize(cur_m);
        const auto ns = design.masterSize(best_m);
        if (ns.w != cs.w) {
          eval.abacus()->resizeCell(ff_inst, ns.w);
          if (!commit_trial.flushAbacusMoves()) return out;
        }
      }
      commit_trial.evaluateTrial(watched, local_nets);
      commit_trial.commit();
      best_outcome.committed = true;
      return best_outcome;
    }
  }
  return out;
}

std::optional<float> singleOutputLoadSlack(const ieco::DesignView& design,
                                           const ieco::TimingView& timing, ieco::InstId inst) {
  uint32_t outputs = 0;
  float worst = std::numeric_limits<float>::infinity();
  for (ieco::PinId pin : design.instPins(inst)) {
    if (!design.isPinAlive(pin)) continue;
    if (design.pinDir(pin) == ieco::PinDir::kOutput && ++outputs > 1) return std::nullopt;
    const float slack = timing.pinWorstSlack(pin, ieco::CornerMode::kLate);
    if (std::isfinite(slack)) worst = std::min(worst, slack);
  }
  if (outputs != 1 || !std::isfinite(worst)) return std::nullopt;
  return worst;
}

SetupOpOutcome tryLoadDownsizeOnNet(ieco::NetId crit_net, float side_slack_floor_s,
                                    analysis::LocalConeEvaluator& eval,
                                    const analysis::TechDesignScale& scale,
                                    const CellCandidates& candidates,
                                    const SetupOpOptions& opts) {
  SetupOpOutcome out;
  auto& design = eval.design();
  auto& timing = eval.timing();
  if (!design.isNetAlive(crit_net) || design.isClockNet(crit_net) ||
      timing.isClockNet(crit_net) || design.isDontTouchNet(crit_net)) {
    return out;
  }
  const ieco::PinId drv = design.netDriverPin(crit_net);
  if (drv == ieco::kInvalidId || timing.isClockPin(drv)) return out;
  const auto npins = design.netPins(crit_net);
  if (npins.size() < 3) return out;  // Need >= 2 sinks so there is at least one off-path sibling!

  float net_worst_slack = std::numeric_limits<float>::infinity();
  for (ieco::PinId p : npins) {
    if (p == drv || !design.isPinAlive(p)) continue;
    const float s = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
    if (std::isfinite(s)) net_worst_slack = std::min(net_worst_slack, s);
  }
  if (!std::isfinite(net_worst_slack)) return out;

  const bool agg_ops = opts.search.ops || opts.unlock_aggressive_ops;
  const float fo4_s = std::max(scale.d_fo4, 25e-12f);
  const float cushion = std::max(1.5f * fo4_s, 50e-12f);
  // Critical-driver side-load qualification: on deeply failing launch nets, allow downsizing
  // off-critical siblings separated by >= 2.0*FO4 from the critical branch (never dropping
  // positive-slack siblings below 0 or letting negative siblings approach WNS!).
  const float min_side_slack =
      (agg_ops && net_worst_slack < -2.0f * fo4_s)
          ? std::min(std::max(net_worst_slack + 2.0f * fo4_s, 0.5f * net_worst_slack),
                     std::max(net_worst_slack + cushion, side_slack_floor_s))
          : std::max(net_worst_slack + cushion, side_slack_floor_s);

  struct SiblingCand {
    ieco::InstId inst;
    float cap_f;
    float slack_s;
  };
  std::vector<SiblingCand> siblings;
  std::unordered_set<ieco::InstId> seen_sibs;
  const ieco::InstId drv_inst = design.pinIsIoPort(drv) ? ieco::kInvalidId : design.pinInst(drv);

  for (ieco::PinId p : npins) {
    if (p == drv || !design.isPinAlive(p) || design.pinIsIoPort(p)) continue;
    const ieco::InstId si = design.pinInst(p);
    if (si == ieco::kInvalidId || si == drv_inst || !design.isInstAlive(si) ||
        design.isInstProtected(si) || design.isInstSequential(si) ||
        timing.isMasterClockGating(design.instMaster(si)) ||
        isProtectedClockCombInst(design, timing, si)) {
      continue;
    }
    if (!seen_sibs.insert(si).second) continue;
    const auto sib_min_slack = singleOutputLoadSlack(design, timing, si);
    if (!sib_min_slack || *sib_min_slack < min_side_slack) continue;
    const float pcap = timing.pinInputCap(p);
    if (pcap <= 0.0f) continue;
    siblings.push_back({si, pcap, *sib_min_slack});
  }
  if (siblings.empty()) return out;

  // Try largest input-cap non-critical siblings first (biggest cap savings per move!).
  std::sort(siblings.begin(), siblings.end(),
            [](const SiblingCand& a, const SiblingCand& b) { return a.cap_f > b.cap_f; });
  const size_t max_sibs = agg_ops ? 16u : 6u;
  if (siblings.size() > max_sibs) siblings.resize(max_sibs);

  std::vector<ieco::PinId> crit_sinks;
  for (ieco::PinId p : npins) {
    if (p == drv || !design.isPinAlive(p)) continue;
    const float s = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
    if (std::isfinite(s) && s <= net_worst_slack + cushion * 0.5f) {
      crit_sinks.push_back(p);
    }
  }
  if (crit_sinks.empty()) return out;

  auto worstSlackOf = [&](const std::vector<ieco::PinId>& pins) -> float {
    float w = std::numeric_limits<float>::infinity();
    for (ieco::PinId p : pins) {
      if (!design.isPinAlive(p)) continue;
      const float s = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
      if (std::isfinite(s)) w = std::min(w, s);
    }
    return w;
  };

  for (const auto& sc : siblings) {
    const ieco::InstId sib_inst = sc.inst;
    if (!design.isInstAlive(sib_inst)) continue;
    const ieco::MasterId cur_m = design.instMaster(sib_inst);
    const auto* cur_info = candidates.info(cur_m);
    if (!cur_info) continue;
    const auto raw_dcands = candidates.downsizeCandidates(cur_m, opts.zero_displacement_only, 24);
    if (raw_dcands.empty()) continue;
    // Deduplicate by cell width keeping the fastest VT (highest vt_rank) per drive step so
    // wide drive ladders (e.g. INVX20 -> X1..X16 across 3 VTs) are not truncated at X1/X2!
    std::vector<ieco::MasterId> dcands;
    dcands.reserve(8);
    for (ieco::MasterId m : raw_dcands) {
      const auto* mi = candidates.info(m);
      if (!mi || mi->input_cap_f >= cur_info->input_cap_f * 0.96f) continue;
      bool merged = false;
      for (ieco::MasterId& existing : dcands) {
        const auto* ei = candidates.info(existing);
        if (ei && ei->width_dbu == mi->width_dbu) {
          if (mi->vt_rank > ei->vt_rank) existing = m;
          merged = true;
          break;
        }
      }
      if (!merged) {
        dcands.push_back(m);
        if (dcands.size() >= 6) break;
      }
    }
    if (dcands.empty()) continue;

    std::vector<ieco::InstId> seeds{sib_inst};
    if (drv_inst != ieco::kInvalidId && design.isInstAlive(drv_inst)) seeds.push_back(drv_inst);

    std::vector<ieco::PinId> watched = crit_sinks;
    std::vector<ieco::PinId> sib_out_pins;
    std::vector<ieco::NetId> local_nets{crit_net};
    std::unordered_set<ieco::PinId> seen_p(watched.begin(), watched.end());
    std::unordered_set<ieco::NetId> seen_n{crit_net};
    for (ieco::PinId sp : design.instPins(sib_inst)) {
      if (!design.isPinAlive(sp)) continue;
      const ieco::NetId sn = design.pinNet(sp);
      if (sn != ieco::kInvalidId && design.isNetAlive(sn) && !design.isClockNet(sn)) {
        if (seen_n.insert(sn).second) local_nets.push_back(sn);
        if (design.pinDir(sp) == ieco::PinDir::kOutput) {
          if (seen_p.insert(sp).second) watched.push_back(sp);
          sib_out_pins.push_back(sp);
          for (ieco::PinId np : design.netPins(sn)) {
            if (np != sp && design.isPinAlive(np)) {
              if (seen_p.insert(np).second) watched.push_back(np);
              sib_out_pins.push_back(np);
            }
          }
        }
      }
    }
    const auto base = eval.measureCone(watched, local_nets);
    const float base_crit = worstSlackOf(crit_sinks);
    const float base_sib_out = worstSlackOf(sib_out_pins);

    const float post_sib_floor =
        (agg_ops && base_crit < -2.0f * fo4_s)
            ? ((std::isfinite(base_sib_out) && base_sib_out >= 0.0f)
                   ? 0.0f
                   : (base_crit + 1.5f * fo4_s))
            : std::max(side_slack_floor_s, base_crit + cushion * 0.5f);

    ieco::MasterId best_cand = ieco::kInvalidId;
    float best_crit_g = std::max(opts.min_gain_s, 1e-12f);
    float best_wns_g = 0.0f;
    float best_tns_g = 0.0f;

    for (ieco::MasterId cand_m : dcands) {
      const auto* ci = candidates.info(cand_m);
      if (!ci || ci->input_cap_f >= cur_info->input_cap_f * 0.96f) continue;

      analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, local_nets);
      if (!design.replaceMaster(sib_inst, cand_m)) continue;
      if (!opts.zero_displacement_only && eval.abacus()) {
        const auto cs = design.masterSize(cur_m);
        const auto ns = design.masterSize(cand_m);
        if (ns.w != cs.w) {
          eval.abacus()->resizeCell(sib_inst, ns.w);
          if (!trial.flushAbacusMoves()) continue;
        }
      }
      const auto after = trial.evaluateTrial(watched, local_nets);
      if (!passesHoldAndDrvGuard(base, after, opts)) continue;
      const float after_crit = worstSlackOf(crit_sinks);
      const float after_sib_out = worstSlackOf(sib_out_pins);
      const float crit_g = after_crit - base_crit;
      const float wns_g = after.global_wns - base.global_wns;
      const float tns_g = after.global_tns - base.global_tns;
      if (wns_g < -opts.wns_tolerance_s) continue;
      if (std::isfinite(after_sib_out) &&
          after_sib_out < std::min(base_sib_out, post_sib_floor)) {
        continue;
      }
      // When downsizing a negative-slack off-path sibling, require either a real global WNS
      // gain or non-regressing TNS so we never trade critical speedup for side-branch TNS blowup.
      if (std::isfinite(base_sib_out) && base_sib_out < side_slack_floor_s &&
          wns_g <= 0.5e-12f && tns_g < -2e-12f) {
        continue;
      }
      if (crit_g > best_crit_g) {
        best_cand = cand_m;
        best_crit_g = crit_g;
        best_wns_g = wns_g;
        best_tns_g = tns_g;
      }
    }
    if (best_cand != ieco::kInvalidId) {
      if (opts.dry_run) {
        out.wns_gain_s += best_wns_g;
        out.tns_gain_s += best_tns_g;
        out.cone_slack_gain_s += best_crit_g;
        out.chosen_master = best_cand;
        if (!agg_ops) return out;
        continue;
      }
      analysis::LocalConeEvaluator::TrialScope commit_trial(eval, seeds, local_nets);
      if (design.replaceMaster(sib_inst, best_cand)) {
        bool legal_ok = true;
        if (!opts.zero_displacement_only && eval.abacus()) {
          const auto cs = design.masterSize(cur_m);
          const auto ns = design.masterSize(best_cand);
          if (ns.w != cs.w) {
            eval.abacus()->resizeCell(sib_inst, ns.w);
            legal_ok = commit_trial.flushAbacusMoves();
          }
        }
        if (legal_ok) {
          commit_trial.evaluateTrial(watched, local_nets);
          commit_trial.commit();
          out.committed = true;
          out.wns_gain_s += best_wns_g;
          out.tns_gain_s += best_tns_g;
          out.cone_slack_gain_s += best_crit_g;
          out.chosen_master = best_cand;
          if (!agg_ops) return out;
        }
      }
    }
  }
  return out;
}

std::vector<std::pair<ieco::InstId, ieco::MasterId>> probeLoadDownsizeOnNet(
    ieco::NetId crit_net, float side_slack_floor_s, analysis::LocalConeEvaluator& eval,
    const analysis::TechDesignScale& scale, const CellCandidates& candidates,
    const SetupOpOptions& opts) {
  std::vector<std::pair<ieco::InstId, ieco::MasterId>> winners;
  auto& design = eval.design();
  auto& timing = eval.timing();
  if (!design.isNetAlive(crit_net) || design.isClockNet(crit_net) ||
      timing.isClockNet(crit_net) || design.isDontTouchNet(crit_net)) {
    return winners;
  }
  const ieco::PinId drv = design.netDriverPin(crit_net);
  if (drv == ieco::kInvalidId || timing.isClockPin(drv)) return winners;
  const auto npins = design.netPins(crit_net);
  if (npins.size() < 3) return winners;

  float net_worst_slack = std::numeric_limits<float>::infinity();
  for (ieco::PinId p : npins) {
    if (p == drv || !design.isPinAlive(p)) continue;
    const float s = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
    if (std::isfinite(s)) net_worst_slack = std::min(net_worst_slack, s);
  }
  if (!std::isfinite(net_worst_slack)) return winners;

  const bool agg_ops = opts.search.ops || opts.unlock_aggressive_ops;
  const float fo4_s = std::max(scale.d_fo4, 25e-12f);
  const float cushion = std::max(1.5f * fo4_s, 50e-12f);
  const float min_side_slack =
      (agg_ops && net_worst_slack < -2.0f * fo4_s)
          ? std::min(std::max(net_worst_slack + 2.0f * fo4_s, 0.5f * net_worst_slack),
                     std::max(net_worst_slack + cushion, side_slack_floor_s))
          : std::max(net_worst_slack + cushion, side_slack_floor_s);

  struct SiblingCand {
    ieco::InstId inst;
    float cap_f;
    float slack_s;
  };
  std::vector<SiblingCand> siblings;
  std::unordered_set<ieco::InstId> seen_sibs;
  const ieco::InstId drv_inst = design.pinIsIoPort(drv) ? ieco::kInvalidId : design.pinInst(drv);

  for (ieco::PinId p : npins) {
    if (p == drv || !design.isPinAlive(p) || design.pinIsIoPort(p)) continue;
    const ieco::InstId si = design.pinInst(p);
    if (si == ieco::kInvalidId || si == drv_inst || !design.isInstAlive(si) ||
        design.isInstProtected(si) || design.isInstSequential(si) ||
        timing.isMasterClockGating(design.instMaster(si)) ||
        isProtectedClockCombInst(design, timing, si)) {
      continue;
    }
    if (!seen_sibs.insert(si).second) continue;
    const auto sib_min_slack = singleOutputLoadSlack(design, timing, si);
    if (!sib_min_slack || *sib_min_slack < min_side_slack) continue;
    const float pcap = timing.pinInputCap(p);
    if (pcap <= 0.0f) continue;
    siblings.push_back({si, pcap, *sib_min_slack});
  }
  if (siblings.empty()) return winners;

  std::sort(siblings.begin(), siblings.end(),
            [](const SiblingCand& a, const SiblingCand& b) { return a.cap_f > b.cap_f; });
  const size_t max_sibs = agg_ops ? 16u : 6u;
  if (siblings.size() > max_sibs) siblings.resize(max_sibs);

  std::vector<ieco::PinId> crit_sinks;
  for (ieco::PinId p : npins) {
    if (p == drv || !design.isPinAlive(p)) continue;
    const float s = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
    if (std::isfinite(s) && s <= net_worst_slack + cushion * 0.5f) {
      crit_sinks.push_back(p);
    }
  }
  if (crit_sinks.empty()) return winners;

  auto worstSlackOf = [&](const std::vector<ieco::PinId>& pins) -> float {
    float w = std::numeric_limits<float>::infinity();
    for (ieco::PinId p : pins) {
      if (!design.isPinAlive(p)) continue;
      const float s = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
      if (std::isfinite(s)) w = std::min(w, s);
    }
    return w;
  };

  for (const auto& sc : siblings) {
    const ieco::InstId sib_inst = sc.inst;
    if (!design.isInstAlive(sib_inst)) continue;
    const ieco::MasterId cur_m = design.instMaster(sib_inst);
    const auto* cur_info = candidates.info(cur_m);
    if (!cur_info) continue;
    const auto raw_dcands = candidates.downsizeCandidates(cur_m, opts.zero_displacement_only, 24);
    if (raw_dcands.empty()) continue;
    std::vector<ieco::MasterId> dcands;
    dcands.reserve(8);
    for (ieco::MasterId m : raw_dcands) {
      const auto* mi = candidates.info(m);
      if (!mi || mi->input_cap_f >= cur_info->input_cap_f * 0.96f) continue;
      bool merged = false;
      for (ieco::MasterId& existing : dcands) {
        const auto* ei = candidates.info(existing);
        if (ei && ei->width_dbu == mi->width_dbu) {
          if (mi->vt_rank > ei->vt_rank) existing = m;
          merged = true;
          break;
        }
      }
      if (!merged) {
        dcands.push_back(m);
        if (dcands.size() >= 6) break;
      }
    }
    if (dcands.empty()) continue;

    std::vector<ieco::InstId> seeds{sib_inst};
    if (drv_inst != ieco::kInvalidId && design.isInstAlive(drv_inst)) seeds.push_back(drv_inst);

    std::vector<ieco::PinId> watched = crit_sinks;
    std::vector<ieco::PinId> sib_out_pins;
    std::vector<ieco::NetId> local_nets{crit_net};
    std::unordered_set<ieco::PinId> seen_p(watched.begin(), watched.end());
    std::unordered_set<ieco::NetId> seen_n{crit_net};
    for (ieco::PinId sp : design.instPins(sib_inst)) {
      if (!design.isPinAlive(sp)) continue;
      const ieco::NetId sn = design.pinNet(sp);
      if (sn != ieco::kInvalidId && design.isNetAlive(sn) && !design.isClockNet(sn)) {
        if (seen_n.insert(sn).second) local_nets.push_back(sn);
        if (design.pinDir(sp) == ieco::PinDir::kOutput) {
          if (seen_p.insert(sp).second) watched.push_back(sp);
          sib_out_pins.push_back(sp);
          for (ieco::PinId np : design.netPins(sn)) {
            if (np != sp && design.isPinAlive(np)) {
              if (seen_p.insert(np).second) watched.push_back(np);
              sib_out_pins.push_back(np);
            }
          }
        }
      }
    }
    const auto base = eval.measureCone(watched, local_nets);
    const float base_crit = worstSlackOf(crit_sinks);
    const float base_sib_out = worstSlackOf(sib_out_pins);

    const float post_sib_floor =
        (agg_ops && base_crit < -2.0f * fo4_s)
            ? ((std::isfinite(base_sib_out) && base_sib_out >= 0.0f)
                   ? 0.0f
                   : (base_crit + 1.5f * fo4_s))
            : std::max(side_slack_floor_s, base_crit + cushion * 0.5f);

    ieco::MasterId best_cand = ieco::kInvalidId;
    float best_crit_g = std::max(opts.min_gain_s, 1e-12f);

    for (ieco::MasterId cand_m : dcands) {
      const auto* ci = candidates.info(cand_m);
      if (!ci || ci->input_cap_f >= cur_info->input_cap_f * 0.96f) continue;

      analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, local_nets);
      if (!design.replaceMaster(sib_inst, cand_m)) continue;
      if (!opts.zero_displacement_only && eval.abacus()) {
        const auto cs = design.masterSize(cur_m);
        const auto ns = design.masterSize(cand_m);
        if (ns.w != cs.w) {
          eval.abacus()->resizeCell(sib_inst, ns.w);
          if (!trial.flushAbacusMoves()) continue;
        }
      }
      const auto after = trial.evaluateTrial(watched, local_nets);
      if (!passesHoldAndDrvGuard(base, after, opts)) continue;
      const float after_crit = worstSlackOf(crit_sinks);
      const float after_sib_out = worstSlackOf(sib_out_pins);
      const float crit_g = after_crit - base_crit;
      const float wns_g = after.global_wns - base.global_wns;
      const float tns_g = after.global_tns - base.global_tns;
      if (wns_g < -opts.wns_tolerance_s) continue;
      if (std::isfinite(after_sib_out) &&
          after_sib_out < std::min(base_sib_out, post_sib_floor)) {
        continue;
      }
      if (std::isfinite(base_sib_out) && base_sib_out < side_slack_floor_s &&
          wns_g <= 0.5e-12f && tns_g < -2e-12f) {
        continue;
      }
      if (crit_g > best_crit_g) {
        best_cand = cand_m;
        best_crit_g = crit_g;
      }
    }
    if (best_cand != ieco::kInvalidId) {
      winners.emplace_back(sib_inst, best_cand);
      if (!agg_ops) break;
    }
  }
  return winners;
}

std::optional<StructuralProposal> probeChainResize(std::span<const ieco::InstId> chain_insts,
                                                   analysis::LocalConeEvaluator& eval,
                                                   const CellCandidates& candidates,
                                                   const DelayPenaltyTable* dap_table,
                                                   const SetupOpOptions& opts) {
  const bool agg_ops = opts.search.ops || opts.unlock_aggressive_ops;
  const size_t K = chain_insts.size();
  if (K < 3 || K > 8) return std::nullopt;
  if (!agg_ops && (opts.zero_displacement_only || K != 3)) return std::nullopt;
  auto& design = eval.design();
  auto& timing = eval.timing();
  for (size_t i = 0; i < K; ++i) {
    const ieco::InstId g = chain_insts[i];
    if (g == ieco::kInvalidId || !design.isInstAlive(g) || design.isInstProtected(g) ||
        design.isInstSequential(g) || isProtectedClockCombInst(design, timing, g)) {
      return std::nullopt;
    }
    for (size_t j = 0; j < i; ++j) {
      if (chain_insts[j] == g) return std::nullopt;
    }
  }

  std::vector<ieco::MasterId> cur_m(K, ieco::kInvalidId);
  std::vector<ieco::PointDbu> orig_locs(K);
  for (size_t i = 0; i < K; ++i) {
    cur_m[i] = design.instMaster(chain_insts[i]);
    orig_locs[i] = design.instLocation(chain_insts[i]);
  }

  // Generate candidate full-chain master assignments to verify in live TrialScope:
  // - Legacy mode (K==3, !opts.search.ops): original 2x2x2 upsize grid.
  // - Aligned mode (opts.search.ops || K>3): 3..8-stage forward-slew DP across up to 6
  //   stratified choices/stage (including unchanged + downsize + VT + max drive) over
  //   3 area-Lagrange lambdas {0.02, 0.10, 0.35} (matching ECC-Sizer probeChainResizeMoves).
  std::vector<std::vector<ieco::MasterId>> assignments;
  if (!agg_ops && K == 3) {
    std::array<std::vector<ieco::MasterId>, 3> cands{};
    for (size_t i = 0; i < 3; ++i) {
      cands[i] = candidates.upsizeCandidates(cur_m[i], false, 2);
      if (cands[i].empty()) return std::nullopt;
    }
    for (ieco::MasterId c0 : cands[0]) {
      for (ieco::MasterId c1 : cands[1]) {
        for (ieco::MasterId c2 : cands[2]) {
          assignments.push_back({c0, c1, c2});
        }
      }
    }
  } else {
    // Identify inter-stage connection pins/nets and external load cap at each stage.
    std::vector<std::vector<ieco::MasterId>> stage_cands(K);
    std::vector<std::string> in_terms(K), out_terms(K);
    std::vector<float> ext_caps(K, 4e-15f);
    std::vector<float> base_slews(K, 25e-12f);
    for (size_t i = 0; i < K; ++i) {
      stage_cands[i].push_back(cur_m[i]);  // Always allow leaving an intermediate gate unchanged!
      auto sc = candidates.stratifiedResizeCandidates(
          cur_m[i], /*allow_downsize=*/(i + 1 < K), opts.zero_displacement_only, 5);
      for (auto m : sc) {
        if (m != cur_m[i]) stage_cands[i].push_back(m);
      }
      // Find output pin driving stage i+1 (or worst output for last stage)
      ieco::PinId op = ieco::kInvalidId;
      float worst_os = std::numeric_limits<float>::infinity();
      for (ieco::PinId p : design.instPins(chain_insts[i])) {
        if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kOutput) continue;
        const ieco::NetId n = design.pinNet(p);
        if (n == ieco::kInvalidId || !design.isNetAlive(n)) continue;
        if (i + 1 < K) {
          for (ieco::PinId sp : design.netPins(n)) {
            if (!design.pinIsIoPort(sp) && design.pinInst(sp) == chain_insts[i + 1]) {
              op = p;
              in_terms[i + 1] = std::string(design.pinTermName(sp));
              break;
            }
          }
          if (op != ieco::kInvalidId) break;
        } else {
          const float sl = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
          if (op == ieco::kInvalidId || (std::isfinite(sl) && sl < worst_os)) {
            worst_os = std::isfinite(sl) ? sl : worst_os;
            op = p;
          }
        }
      }
      if (op == ieco::kInvalidId) return std::nullopt;
      out_terms[i] = std::string(design.pinTermName(op));
      const ieco::NetId on = design.pinNet(op);
      const float tot_c =
          (on != ieco::kInvalidId && design.isNetAlive(on))
              ? std::max(1e-15f, timing.netTotalCap(on, ieco::CornerMode::kLate))
              : 4e-15f;
      if (i + 1 < K && !in_terms[i + 1].empty()) {
        const float next_c0 = std::max(
            0.0f, timing.masterPinCap(cur_m[i + 1], in_terms[i + 1], ieco::CornerMode::kLate,
                                      ieco::RiseFall::kRise));
        ext_caps[i] = std::max(0.5e-15f, tot_c - next_c0);
      } else {
        ext_caps[i] = tot_c;
      }
      if (i == 0) {
        ieco::PinId ip_best = ieco::kInvalidId;
        float w_slk = std::numeric_limits<float>::infinity();
        for (ieco::PinId p : design.instPins(chain_insts[0])) {
          if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kInput ||
              timing.isClockPin(p)) continue;
          const float sl = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
          if (ip_best == ieco::kInvalidId || (std::isfinite(sl) && sl < w_slk)) {
            w_slk = std::isfinite(sl) ? sl : w_slk;
            ip_best = p;
          }
        }
        if (ip_best == ieco::kInvalidId) return std::nullopt;
        in_terms[0] = std::string(design.pinTermName(ip_best));
        const float slw = std::max(
            timing.pinSlew(ip_best, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
            timing.pinSlew(ip_best, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
        if (std::isfinite(slw) && slw > 0.0f) base_slews[0] = slw;
      }
    }
    const double dbu_dp = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
    const double inv_dbu2_dp = 1.0 / (dbu_dp * dbu_dp);
    // Upstream resistance on stage 0 input pin
    float r_up0 = 0.0f;
    for (ieco::PinId p : design.instPins(chain_insts[0])) {
      if (design.isPinAlive(p) && design.pinTermName(p) == in_terms[0]) {
        const ieco::NetId in0 = design.pinNet(p);
        if (in0 != ieco::kInvalidId && design.isNetAlive(in0)) {
          const ieco::PinId ud = design.netDriverPin(in0);
          if (ud != ieco::kInvalidId && !design.pinIsIoPort(ud)) {
            const ieco::InstId ui = design.pinInst(ud);
            if (ui != ieco::kInvalidId && design.isInstAlive(ui)) {
              r_up0 = std::max(1.0f, timing.masterDriveResistance(design.instMaster(ui)));
            }
          }
        }
        break;
      }
    }
    const float c_in0_orig = std::max(
        0.0f, timing.masterPinCap(cur_m[0], in_terms[0], ieco::CornerMode::kLate,
                                  ieco::RiseFall::kRise));

    // Forward DP over 3 area-Lagrange lambdas (s/um^2) — lower lambdas on whitespace-rich dies!
    const double dp_chip_util =
        (eval.abacus() && eval.abacus()->active()) ? eval.abacus()->averageSubrowUtilization() : 0.85;
    const std::array<double, 3> dp_lambdas =
        (agg_ops && dp_chip_util < 0.86) ? std::array<double, 3>{0.10, 0.80, 3.50}
                                         : std::array<double, 3>{0.50, 2.50, 8.00};
    for (double lambda_ps_per_um2 : dp_lambdas) {
      const double lambda_s_per_um2 = lambda_ps_per_um2 * 1e-12;
      // dp_cost[i][c_idx] = min total objective (delay + lambda*d_area) arriving at stage i with choice c_idx
      std::vector<std::vector<double>> dp_cost(K);
      std::vector<std::vector<float>> dp_slew(K);
      std::vector<std::vector<int>> dp_prev(K);
      for (size_t i = 0; i < K; ++i) {
        dp_cost[i].assign(stage_cands[i].size(), std::numeric_limits<double>::infinity());
        dp_slew[i].assign(stage_cands[i].size(), base_slews[0]);
        dp_prev[i].assign(stage_cands[i].size(), -1);
      }
      // Base stage 0: upstream input cap delta + stage-0 area cost
      const auto osz0 = design.masterSize(cur_m[0]);
      const double area0_orig = static_cast<double>(osz0.w) * osz0.h * inv_dbu2_dp;
      for (size_t c0 = 0; c0 < stage_cands[0].size(); ++c0) {
        const ieco::MasterId m0 = stage_cands[0][c0];
        const float cin0 = std::max(
            0.0f, timing.masterPinCap(m0, in_terms[0], ieco::CornerMode::kLate,
                                      ieco::RiseFall::kRise));
        const auto nsz0 = design.masterSize(m0);
        const double d_area0 = static_cast<double>(nsz0.w) * nsz0.h * inv_dbu2_dp - area0_orig;
        dp_cost[0][c0] = static_cast<double>(r_up0 * (cin0 - c_in0_orig)) +
                         lambda_s_per_um2 * std::max(0.0, d_area0);
        dp_slew[0][c0] = base_slews[0];
      }
      // Transitions stage i -> stage i+1
      for (size_t i = 0; i + 1 < K; ++i) {
        const auto osz_next = design.masterSize(cur_m[i + 1]);
        const double area_next_orig = static_cast<double>(osz_next.w) * osz_next.h * inv_dbu2_dp;
        for (size_t ci = 0; ci < stage_cands[i].size(); ++ci) {
          if (!std::isfinite(dp_cost[i][ci])) continue;
          const ieco::MasterId mi = stage_cands[i][ci];
          const float slw_in = dp_slew[i][ci];
          for (size_t cn = 0; cn < stage_cands[i + 1].size(); ++cn) {
            const ieco::MasterId mn = stage_cands[i + 1][cn];
            const float next_cin = std::max(
                0.0f, timing.masterPinCap(mn, in_terms[i + 1], ieco::CornerMode::kLate,
                                          ieco::RiseFall::kRise));
            const float load_c = ext_caps[i] + next_cin;
            const auto pr = timing.predictCellArc(mi, in_terms[i], out_terms[i], load_c, slw_in,
                                                  ieco::CornerMode::kLate, ieco::RiseFall::kRise);
            const auto pf = timing.predictCellArc(mi, in_terms[i], out_terms[i], load_c, slw_in,
                                                  ieco::CornerMode::kLate, ieco::RiseFall::kFall);
            if (!pr.valid && !pf.valid) continue;
            const double d_stage = std::max(pr.valid ? static_cast<double>(pr.delay_s) : 0.0,
                                            pf.valid ? static_cast<double>(pf.delay_s) : 0.0);
            const float out_slw = std::max(pr.valid ? pr.slew_s : 0.0f,
                                           pf.valid ? pf.slew_s : 0.0f);
            const auto nsz_next = design.masterSize(mn);
            const double d_area_n =
                static_cast<double>(nsz_next.w) * nsz_next.h * inv_dbu2_dp - area_next_orig;
            const double cand_cost =
                dp_cost[i][ci] + d_stage + lambda_s_per_um2 * std::max(0.0, d_area_n);
            if (cand_cost < dp_cost[i + 1][cn]) {
              dp_cost[i + 1][cn] = cand_cost;
              dp_slew[i + 1][cn] = (out_slw > 0.0f) ? out_slw : slw_in;
              dp_prev[i + 1][cn] = static_cast<int>(ci);
            }
          }
        }
      }
      // Final stage K-1 delay into ext_caps[K-1]
      int best_last = -1;
      double best_tot = std::numeric_limits<double>::infinity();
      for (size_t cl = 0; cl < stage_cands[K - 1].size(); ++cl) {
        if (!std::isfinite(dp_cost[K - 1][cl])) continue;
        const ieco::MasterId ml = stage_cands[K - 1][cl];
        const auto pr = timing.predictCellArc(ml, in_terms[K - 1], out_terms[K - 1], ext_caps[K - 1],
                                              dp_slew[K - 1][cl], ieco::CornerMode::kLate,
                                              ieco::RiseFall::kRise);
        const auto pf = timing.predictCellArc(ml, in_terms[K - 1], out_terms[K - 1], ext_caps[K - 1],
                                              dp_slew[K - 1][cl], ieco::CornerMode::kLate,
                                              ieco::RiseFall::kFall);
        if (!pr.valid && !pf.valid) continue;
        const double d_last = std::max(pr.valid ? static_cast<double>(pr.delay_s) : 0.0,
                                       pf.valid ? static_cast<double>(pf.delay_s) : 0.0);
        if (dp_cost[K - 1][cl] + d_last < best_tot) {
          best_tot = dp_cost[K - 1][cl] + d_last;
          best_last = static_cast<int>(cl);
        }
      }
      if (best_last >= 0) {
        std::vector<ieco::MasterId> assign(K);
        int cur = best_last;
        int changed = 0;
        for (int i = static_cast<int>(K) - 1; i >= 0; --i) {
          assign[static_cast<size_t>(i)] = stage_cands[static_cast<size_t>(i)][static_cast<size_t>(cur)];
          if (assign[static_cast<size_t>(i)] != cur_m[static_cast<size_t>(i)]) ++changed;
          cur = dp_prev[static_cast<size_t>(i)][static_cast<size_t>(cur)];
        }
        if (changed >= 2 &&
            std::find(assignments.begin(), assignments.end(), assign) == assignments.end()) {
          assignments.push_back(std::move(assign));
        }
      }
    }
  }
  if (assignments.empty()) return std::nullopt;

  std::vector<ieco::PinId> watched;
  std::vector<ieco::NetId> local_nets;
  for (size_t i = 0; i < K; ++i) {
    collectIncidentPinsAndNets(design, chain_insts[i], watched, local_nets);
  }
  watched.erase(
      std::remove_if(watched.begin(), watched.end(),
                     [&](ieco::PinId p) {
                       if (design.pinDir(p) != ieco::PinDir::kInput) return false;
                       const ieco::InstId pi = design.pinInst(p);
                       for (size_t i = 1; i < K; ++i) {
                         if (pi == chain_insts[i]) return true;
                       }
                       return false;
                     }),
      watched.end());
  std::vector<ieco::PinId> sib_watched;
  bool has_large_in = false;
  if (opts.bonn_cost_model != nullptr) {
    collectSiblingInputPins(design, chain_insts[0], sib_watched, has_large_in);
  }
  const double base_sib_tns =
      (opts.bonn_cost_model != nullptr)
          ? measureNegativeSlackSum(design, eval.timing(), sib_watched)
          : 0.0;
  const auto base = eval.measureCone(watched, local_nets);
  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  const int64_t max_disp_dbu =
      static_cast<int64_t>(std::max(1, design.rowHeightDbu())) *
      ((opts.use_gr_routes && eval.routing().isAttached()) ? (agg_ops ? 6 : 3) : 5);
  float field_mult = 1.0f;
  if (opts.field_port) {
    for (size_t i = 0; i < K; ++i) {
      field_mult = std::max(field_mult, opts.field_port->localAreaPenaltyFactor(orig_locs[i]));
    }
  }

  std::optional<StructuralProposal> best_prop;
  double best_score = 0.0;
  const float chain_gain_floor = agg_ops ? 2.5e-12f : 6e-12f;

  for (const auto& cm : assignments) {
    std::vector<std::pair<ieco::InstId, ieco::MasterId>> replacements;
    replacements.reserve(K);
    for (size_t i = 0; i < K; ++i) {
      if (cm[i] != cur_m[i]) replacements.emplace_back(chain_insts[i], cm[i]);
    }
    if (replacements.empty()) continue;
    const auto up_d = computeCompoundExternalCapDeltas(design, eval.timing(), replacements);
    if (opts.bonn_cost_model != nullptr &&
        violatesUpstreamMaxCap(design, eval.timing(), up_d)) {
      continue;
    }
    analysis::LocalConeEvaluator::TrialScope trial(eval, chain_insts, local_nets);
    bool replaced = true;
    for (const auto& [gi, gm] : replacements) {
      if (!design.replaceMaster(gi, gm)) {
        replaced = false;
        break;
      }
    }
    if (!replaced) continue;
    if (eval.abacus()) {
      for (size_t i = 0; i < K; ++i) {
        const int32_t nw = design.masterSize(cm[i]).w;
        if (nw != design.masterSize(cur_m[i]).w) {
          eval.abacus()->resizeCell(chain_insts[i], nw);
        }
      }
      if (!trial.flushAbacusMoves()) continue;
      bool disp_ok = true;
      for (size_t i = 0; i < K; ++i) {
        const auto nl = design.instLocation(chain_insts[i]);
        const int64_t d =
            std::abs(static_cast<int64_t>(nl.x) - static_cast<int64_t>(orig_locs[i].x)) +
            std::abs(static_cast<int64_t>(nl.y) - static_cast<int64_t>(orig_locs[i].y));
        if (d > max_disp_dbu) {
          disp_ok = false;
          break;
        }
      }
      if (!disp_ok) continue;
    }
    const auto after = trial.evaluateTrial(watched, local_nets);
    if (!passesHoldAndDrvGuard(base, after, opts)) continue;
    const float wns_g = after.global_wns - base.global_wns;
    const float cone_g = after.cone_worst_slack - base.cone_worst_slack;
    const float cone_tns_g = after.cone_tns - base.cone_tns;
    if (wns_g < -opts.wns_tolerance_s || cone_g < -opts.wns_tolerance_s) continue;

    double d_area = 0.0;
    double d_leak = 0.0;
    for (size_t i = 0; i < K; ++i) {
      const auto osz = design.masterSize(cur_m[i]);
      const auto nsz = design.masterSize(cm[i]);
      d_area += (static_cast<double>(nsz.w) * nsz.h - static_cast<double>(osz.w) * osz.h) * inv_dbu2;
      const auto* oi = candidates.info(cur_m[i]);
      const auto* ni = candidates.info(cm[i]);
      if (oi && ni) d_leak += (ni->leakage_w - oi->leakage_w);
    }
    const double tot_disp_um = static_cast<double>(trial.totalAbacusDisplacementDbu()) / dbu;

    double sc = 0.0;
    double t_val = 0.0;
    double sib_tns_delta = 0.0;
    bool is_tier0 = (d_area <= 1e-9);
    if (opts.bonn_cost_model != nullptr) {
      if (std::max(wns_g, cone_g) <= std::max(opts.min_gain_s, chain_gain_floor)) continue;
      sib_tns_delta =
          measureNegativeSlackSum(design, eval.timing(), sib_watched) - base_sib_tns;
      const auto* oi0 = candidates.info(cur_m[0]);
      const auto* ni0 = candidates.info(cm[0]);
      const double cap_debt =
          (oi0 && ni0) ? computeLargeNetCapDebtS(dap_table, has_large_in, ni0->input_cap_f,
                                                 oi0->input_cap_f)
                       : 0.0;
      const double orig_slk =
          std::isfinite(opts.active_orig_slack_s) && opts.active_orig_slack_s < 1e10f
              ? static_cast<double>(opts.active_orig_slack_s)
              : static_cast<double>(base.cone_worst_slack);
      const double rem_gap = std::max(0.0, opts.target_slack_s - orig_slk);
      const double cal =
          opts.gain_calibrator ? opts.gain_calibrator->scale(SetupOpClass::kChainResize) : 1.0;
      t_val = opts.bonn_cost_model->evaluateTimingValue(
          opts.cone_weight, static_cast<double>(cone_g) * cal, static_cast<double>(wns_g) * cal,
          sib_tns_delta, rem_gap, cap_debt);
      if (t_val <= 0.0) continue;
      const auto cb = opts.bonn_cost_model->evaluateCost(d_area, d_leak, tot_disp_um, 0,
                                                         static_cast<double>(field_mult));
      is_tier0 = cb.is_tier0;
      sc = opts.bonn_cost_model->computeRoi(t_val, cb);
      if (!is_tier0 && sc < opts.roi_shadow_price_s) continue;
    } else {
      double dap_pen = 0.0;
      if (dap_table && dap_table->valid()) {
        for (size_t i = 0; i < K; ++i) {
          const auto* oi = candidates.info(cur_m[i]);
          const auto* ni = candidates.info(cm[i]);
          if (oi && ni) {
            dap_pen += dap_table->penaltyDelta(
                ni->input_cap_f, oi->input_cap_f, ni->area_dbu2 * inv_dbu2,
                oi->area_dbu2 * inv_dbu2, opts.dap_area_weight_ps_per_um2);
          }
        }
      }
      sc = std::max({static_cast<double>(wns_g), static_cast<double>(cone_g),
                     0.25 * static_cast<double>(cone_tns_g)}) -
           std::max(0.0, dap_pen * 0.25);
      t_val = sc;
      if (sc <= std::max<double>(opts.min_gain_s, static_cast<double>(chain_gain_floor))) continue;
    }

    if (!best_prop.has_value() || sc > best_score) {
      best_score = sc;
      StructuralProposal prop;
      prop.kind = StructuralProposalKind::kChainResize;
      prop.op_class = SetupOpClass::kChainResize;
      prop.primary_inst = chain_insts.back();
      prop.touched_insts.assign(chain_insts.begin(), chain_insts.end());
      prop.touched_nets = local_nets;
      prop.upstream_cap_deltas = up_d;
      prop.resize_pairs = std::move(replacements);
      prop.wns_gain_s = wns_g;
      prop.tns_gain_s = after.global_tns - base.global_tns;
      prop.out_gain_s = cone_g;
      prop.sib_tns_delta_s = sib_tns_delta;
      prop.area_delta_um2 = d_area;
      prop.leak_delta_w = d_leak;
      prop.total_disp_um = tot_disp_um;
      prop.is_tier0 = is_tier0;
      prop.timing_value_s = t_val;
      prop.roi = sc;
      best_prop = std::move(prop);
    }
  }
  return best_prop;
}

SetupOpOutcome tryChainResize(std::span<const ieco::InstId> chain_insts,
                              analysis::LocalConeEvaluator& eval,
                              const CellCandidates& candidates,
                              const DelayPenaltyTable* dap_table,
                              const SetupOpOptions& opts) {
  auto prop = probeChainResize(chain_insts, eval, candidates, dap_table, opts);
  if (!prop) return {};
  if (opts.dry_run) {
    SetupOpOutcome out;
    out.wns_gain_s = prop->wns_gain_s;
    out.tns_gain_s = prop->tns_gain_s;
    out.cone_slack_gain_s = prop->out_gain_s;
    out.chosen_master = prop->resize_pairs.back().second;
    out.area_delta_um2 = prop->area_delta_um2;
    out.leak_delta_w = prop->leak_delta_w;
    out.total_disp_um = prop->total_disp_um;
    out.sib_tns_delta_s = prop->sib_tns_delta_s;
    out.timing_value_s = prop->timing_value_s;
    out.roi = prop->roi;
    out.is_tier0 = prop->is_tier0;
    return out;
  }
  analysis::TechDesignScale dummy_scale;
  return applyStructuralProposal(*prop, eval, dummy_scale, opts);
}

SetupOpOutcome tryLogicRestructure(ieco::InstId prev_inst, ieco::InstId inst,
                                   analysis::LocalConeEvaluator& eval,
                                   const CellCandidates& candidates,
                                   const SetupOpOptions& opts) {
  SetupOpOutcome out;
  auto& design = eval.design();
  auto& timing = eval.timing();
  if (prev_inst == ieco::kInvalidId || inst == ieco::kInvalidId || prev_inst == inst) return out;
  if (!design.isInstAlive(prev_inst) || !design.isInstAlive(inst) ||
      design.isInstFixed(prev_inst) || design.isInstFixed(inst) ||
      design.isInstDontTouch(prev_inst) || design.isInstDontTouch(inst) ||
      design.isInstProtected(prev_inst) || design.isInstProtected(inst) ||
      design.isInstSequential(prev_inst) || design.isInstSequential(inst) ||
      isProtectedClockCombInst(design, timing, prev_inst) ||
      isProtectedClockCombInst(design, timing, inst)) {
    return out;
  }

  // Verify `prev_inst` has a single output net whose SOLE sink is an input pin `mid_in_pin` of `inst`.
  ieco::PinId prev_out_pin = ieco::kInvalidId;
  ieco::NetId mid_net = ieco::kInvalidId;
  int prev_out_cnt = 0;
  for (ieco::PinId p : design.instPins(prev_inst)) {
    if (!design.isPinAlive(p)) continue;
    if (design.pinDir(p) == ieco::PinDir::kOutput) {
      prev_out_pin = p;
      mid_net = design.pinNet(p);
      ++prev_out_cnt;
    }
  }
  if (prev_out_cnt != 1 || mid_net == ieco::kInvalidId || !design.isNetAlive(mid_net) ||
      design.isClockNet(mid_net) || design.isDontTouchNet(mid_net)) {
    return out;
  }
  const auto mid_pins = design.netPins(mid_net);
  if (mid_pins.size() != 2) return out;
  ieco::PinId mid_in_pin = ieco::kInvalidId;
  for (ieco::PinId p : mid_pins) {
    if (p == prev_out_pin) continue;
    if (design.pinIsIoPort(p) || design.pinInst(p) != inst) return out;
    mid_in_pin = p;
  }
  if (mid_in_pin == ieco::kInvalidId) return out;

  const ieco::MasterId m1 = design.instMaster(prev_inst);
  const ieco::MasterId m2 = design.instMaster(inst);
  const bool is_inv1 = timing.isMasterInverter(m1);
  const bool is_inv2 = timing.isMasterInverter(m2);

  auto netHasIo = [&](ieco::NetId nid) {
    for (ieco::PinId p : design.netPins(nid)) {
      if (design.isPinAlive(p) && design.pinIsIoPort(p)) return true;
    }
    return false;
  };

  // Pattern 1: InvPairBypass (INV1 -> INV2 -> delete both inverters!)
  if (is_inv1 && is_inv2) {
    ieco::NetId in_net = ieco::kInvalidId;
    for (ieco::PinId p : design.instPins(prev_inst)) {
      if (design.pinDir(p) == ieco::PinDir::kInput) in_net = design.pinNet(p);
    }
    ieco::NetId out_net = ieco::kInvalidId;
    for (ieco::PinId p : design.instPins(inst)) {
      if (design.pinDir(p) == ieco::PinDir::kOutput) out_net = design.pinNet(p);
    }
    if (in_net == ieco::kInvalidId || out_net == ieco::kInvalidId || in_net == out_net ||
        !design.isNetAlive(in_net) || !design.isNetAlive(out_net) ||
        design.isClockNet(in_net) || design.isClockNet(out_net) ||
        design.isDontTouchNet(in_net) || design.isDontTouchNet(out_net)) {
      return out;
    }
    if (netHasIo(in_net) && netHasIo(out_net)) return out;

    const ieco::NetId survivor = (!netHasIo(in_net) && netHasIo(out_net)) ? out_net : in_net;
    std::vector<ieco::PinId> watched;
    for (ieco::PinId p : design.netPins(in_net)) {
      if (design.isPinAlive(p) && design.pinInst(p) != prev_inst && p != design.netDriverPin(in_net)) {
        watched.push_back(p);
      }
    }
    for (ieco::PinId p : design.netPins(out_net)) {
      if (design.isPinAlive(p) && design.pinInst(p) != inst) watched.push_back(p);
    }
    std::vector<ieco::NetId> orig_nets{in_net, mid_net, out_net};
    std::vector<ieco::InstId> seeds{prev_inst, inst};
    const ieco::PinId drv = design.netDriverPin(in_net);
    if (drv != ieco::kInvalidId && !design.pinIsIoPort(drv)) {
      const ieco::InstId di = design.pinInst(drv);
      if (di != ieco::kInvalidId && design.isInstAlive(di)) seeds.push_back(di);
    }
    const auto base = eval.measureCone(watched, orig_nets);
    analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, orig_nets);
    if (design.removeBuffer(inst) && design.removeBuffer(prev_inst)) {
      if (eval.abacus()) {
        eval.abacus()->removeCell(inst);
        eval.abacus()->removeCell(prev_inst);
      }
      const auto after = trial.evaluateTrial(watched, {&survivor, 1});
      const bool gr_drv_headroom_ok =
          !(opts.use_gr_routes && eval.routing().isAttached()) ||
          ((after.worst_slew_ratio <= std::max(base.worst_slew_ratio, 0.88f)) &&
           (after.worst_cap_ratio <= std::max(base.worst_cap_ratio, 0.88f)));
      if (gr_drv_headroom_ok && passesHoldAndDrvGuard(base, after, opts)) {
        const float wns_g = after.global_wns - base.global_wns;
        const float cone_g = after.cone_worst_slack - base.cone_worst_slack;
        if (wns_g >= -opts.wns_tolerance_s &&
            (wns_g > opts.min_gain_s || cone_g > opts.min_gain_s)) {
          trial.commit();
          out.committed = true;
          out.wns_gain_s = wns_g;
          out.tns_gain_s = after.global_tns - base.global_tns;
          out.cone_slack_gain_s = cone_g;
          out.removed_cells = 2;
          return out;
        }
      }
    }
    return out;
  }

  // Pattern 2: GateInvFusion (G1 -> INV2 => replace G1 with exact Boolean complement & delete INV2!)
  if (!is_inv1 && !timing.isMasterBuffer(m1) && is_inv2) {
    ieco::NetId out_net = ieco::kInvalidId;
    for (ieco::PinId p : design.instPins(inst)) {
      if (design.pinDir(p) == ieco::PinDir::kOutput) out_net = design.pinNet(p);
    }
    if (out_net == ieco::kInvalidId || !design.isNetAlive(out_net) ||
        design.isClockNet(out_net) || design.isDontTouchNet(out_net)) {
      return out;
    }
    auto comp_cands = candidates.complementMasters(m1, 5);
    std::vector<PermutedComplementMaster> perm_cands;
    if (comp_cands.empty() && opts.search.ops) {
      perm_cands = candidates.complementMastersPermuted(m1, 5);
    }
    if (comp_cands.empty() && perm_cands.empty()) return out;

    std::vector<ieco::PinId> watched;
    std::vector<ieco::NetId> orig_nets;
    collectIncidentPinsAndNets(design, prev_inst, watched, orig_nets);
    orig_nets.push_back(out_net);
    for (ieco::PinId p : design.netPins(out_net)) {
      if (design.isPinAlive(p) && design.pinInst(p) != inst) watched.push_back(p);
    }
    watched.erase(
        std::remove_if(watched.begin(), watched.end(),
                       [&](ieco::PinId p) { return design.pinInst(p) == inst; }),
        watched.end());
    std::vector<ieco::InstId> seeds{prev_inst, inst};
    const auto base = eval.measureCone(watched, orig_nets);
    const ieco::NetId survivor = netHasIo(out_net) ? out_net : mid_net;
    const auto cur_sz = design.masterSize(m1);
    const auto orig_loc = design.instLocation(prev_inst);
    const int64_t max_disp_dbu =
        static_cast<int64_t>(std::max(1, design.rowHeightDbu())) *
        ((opts.use_gr_routes && eval.routing().isAttached()) ? 3 : 6);

    // Helper: apply replacement + optional pin-map rewiring (for k! permuted complements)
    auto applyFusion = [&](ieco::MasterId fm,
                           const std::vector<std::pair<std::string, std::string>>& pin_map) -> bool {
      if (pin_map.empty()) {
        return design.replaceMaster(prev_inst, fm) && design.removeBuffer(inst);
      }
      // Record (orig_in_term -> net_id) before replacing master
      std::unordered_map<std::string, ieco::NetId> orig_in_nets;
      for (ieco::PinId p : design.instPins(prev_inst)) {
        if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kInput) {
          orig_in_nets[std::string(design.pinTermName(p))] = design.pinNet(p);
        }
      }
      if (!design.replaceMaster(prev_inst, fm) || !design.removeBuffer(inst)) return false;
      // Disconnect all input pins of prev_inst, then reconnect according to pin_map
      std::unordered_map<std::string, ieco::PinId> new_in_pins;
      for (ieco::PinId p : design.instPins(prev_inst)) {
        if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kInput) {
          new_in_pins[std::string(design.pinTermName(p))] = p;
          if (design.pinNet(p) != ieco::kInvalidId && !design.disconnectPin(p)) return false;
        }
      }
      for (const auto& [old_t, new_t] : pin_map) {
        auto nit = orig_in_nets.find(old_t);
        auto pit = new_in_pins.find(new_t);
        if (nit == orig_in_nets.end() || pit == new_in_pins.end()) return false;
        if (nit->second != ieco::kInvalidId && !design.connectPin(pit->second, nit->second)) {
          return false;
        }
      }
      return true;
    };

    struct FusionCand {
      ieco::MasterId master = ieco::kInvalidId;
      std::vector<std::pair<std::string, std::string>> pin_map;
    };
    std::vector<FusionCand> all_fusions;
    for (ieco::MasterId fm : comp_cands) all_fusions.push_back({fm, {}});
    for (const auto& pc : perm_cands) all_fusions.push_back({pc.master, pc.pin_map});

    ieco::MasterId best_fused = ieco::kInvalidId;
    std::vector<std::pair<std::string, std::string>> best_pin_map;
    double best_gain = 0.0;
    SetupOpOutcome best_outcome;

    for (const auto& fc : all_fusions) {
      const ieco::MasterId fm = fc.master;
      const auto nsz = design.masterSize(fm);
      if (opts.zero_displacement_only && (nsz.w > cur_sz.w || nsz.h != cur_sz.h)) continue;
      if (nsz.h != cur_sz.h) continue;

      analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, orig_nets);
      if (!applyFusion(fm, fc.pin_map)) continue;
      if (eval.abacus()) {
        eval.abacus()->removeCell(inst);
        if (!opts.zero_displacement_only && nsz.w != cur_sz.w) {
          eval.abacus()->resizeCell(prev_inst, nsz.w);
          if (!trial.flushAbacusMoves()) continue;
          const auto nl = design.instLocation(prev_inst);
          const int64_t d =
              std::abs(static_cast<int64_t>(nl.x) - static_cast<int64_t>(orig_loc.x)) +
              std::abs(static_cast<int64_t>(nl.y) - static_cast<int64_t>(orig_loc.y));
          if (d > max_disp_dbu) continue;
        }
      }
      std::vector<ieco::NetId> eval_nets;
      for (ieco::NetId n : orig_nets) {
        if (design.isNetAlive(n)) eval_nets.push_back(n);
      }
      if (design.isNetAlive(survivor)) eval_nets.push_back(survivor);
      const auto after = trial.evaluateTrial(watched, eval_nets);
      const bool gr_drv_headroom_ok =
          !(opts.use_gr_routes && eval.routing().isAttached()) ||
          ((after.worst_slew_ratio <= std::max(base.worst_slew_ratio, 0.88f)) &&
           (after.worst_cap_ratio <= std::max(base.worst_cap_ratio, 0.88f)));
      if (!gr_drv_headroom_ok || !passesHoldAndDrvGuard(base, after, opts)) continue;
      const float wns_g = after.global_wns - base.global_wns;
      const float cone_g = after.cone_worst_slack - base.cone_worst_slack;
      if (wns_g < -opts.wns_tolerance_s || cone_g < -opts.wns_tolerance_s) continue;
      const double gain = std::max(static_cast<double>(wns_g), static_cast<double>(cone_g));
      if (gain > std::max<double>(opts.min_gain_s, 2e-12) && gain > best_gain) {
        best_gain = gain;
        best_fused = fm;
        best_pin_map = fc.pin_map;
        best_outcome.wns_gain_s = wns_g;
        best_outcome.tns_gain_s = after.global_tns - base.global_tns;
        best_outcome.cone_slack_gain_s = cone_g;
        best_outcome.chosen_master = fm;
        best_outcome.removed_cells = 1;
      }
    }
    if (best_fused != ieco::kInvalidId) {
      analysis::LocalConeEvaluator::TrialScope commit_trial(eval, seeds, orig_nets);
      if (applyFusion(best_fused, best_pin_map)) {
        if (eval.abacus()) {
          eval.abacus()->removeCell(inst);
          const auto nsz = design.masterSize(best_fused);
          if (!opts.zero_displacement_only && nsz.w != cur_sz.w) {
            eval.abacus()->resizeCell(prev_inst, nsz.w);
            if (!commit_trial.flushAbacusMoves()) return out;
          }
        }
        std::vector<ieco::NetId> eval_nets;
        for (ieco::NetId n : orig_nets) {
          if (design.isNetAlive(n)) eval_nets.push_back(n);
        }
        commit_trial.evaluateTrial(watched, eval_nets);
        commit_trial.commit();
        best_outcome.committed = true;
        return best_outcome;
      }
    }
    return out;
  }

  // Pattern 3: AssociativePinPush (g1 -> g2: identical AND/OR/XOR OR general 64-bit composed
  //            truth-table equivalence across any two 2..4-input gates <= 6 total vars under opts.search.ops!)
  const auto* i1 = candidates.info(m1);
  const auto* i2 = candidates.info(m2);
  const bool exact_assoc =
      i1 && i2 && i1->assoc_op != AssociativeOpKind::kNone && i1->assoc_op == i2->assoc_op;
  const bool general_tt_check =
      !exact_assoc && opts.search.ops && i1 && i2 && i1->has_truth_table && i2->has_truth_table &&
      i1->num_inputs >= 2 && i1->num_inputs <= 4 && i2->num_inputs >= 2 && i2->num_inputs <= 4 &&
      (static_cast<int>(i1->num_inputs) + static_cast<int>(i2->num_inputs) - 1) <= 6;
  if (exact_assoc || general_tt_check) {
    ieco::PinId p_late = ieco::kInvalidId;
    float max_arr = -std::numeric_limits<float>::infinity();
    for (ieco::PinId p : design.instPins(prev_inst)) {
      if (design.pinDir(p) != ieco::PinDir::kInput || !design.isPinAlive(p)) continue;
      const ieco::NetId n = design.pinNet(p);
      if (n == ieco::kInvalidId || !design.isNetAlive(n) || design.isClockNet(n) ||
          design.isDontTouchNet(n)) {
        continue;
      }
      const float a = std::max(timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                               timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
      if (std::isfinite(a) && a > max_arr) {
        max_arr = a;
        p_late = p;
      }
    }
    ieco::PinId p_early = ieco::kInvalidId;
    float min_arr = std::numeric_limits<float>::infinity();
    for (ieco::PinId p : design.instPins(inst)) {
      if (p == mid_in_pin || design.pinDir(p) != ieco::PinDir::kInput || !design.isPinAlive(p)) {
        continue;
      }
      const ieco::NetId n = design.pinNet(p);
      if (n == ieco::kInvalidId || !design.isNetAlive(n) || design.isClockNet(n) ||
          design.isDontTouchNet(n)) {
        continue;
      }
      const float a = std::max(timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                               timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
      if (std::isfinite(a) && a < min_arr) {
        min_arr = a;
        p_early = p;
      }
    }
    bool tt_equiv = exact_assoc;
    if (!tt_equiv && general_tt_check && p_late != ieco::kInvalidId && p_early != ieco::kInvalidId) {
      // Formally verify composed truth table g2(g1(X_1), X_2) == g2(g1(X_1'), X_2')
      // where p_late and p_early swap nets, across all 2^N_vars assignments!
      const std::string t_late(design.pinTermName(p_late));
      const std::string t_mid(design.pinTermName(mid_in_pin));
      const std::string t_early(design.pinTermName(p_early));
      std::vector<ieco::NetId> vars;
      auto varIdx = [&](ieco::NetId n) -> int {
        for (size_t k = 0; k < vars.size(); ++k) {
          if (vars[k] == n) return static_cast<int>(k);
        }
        vars.push_back(n);
        return static_cast<int>(vars.size()) - 1;
      };
      std::vector<int> g1_v(i1->num_inputs, -1), g2_v(i2->num_inputs, -1);
      int idx_late = -1, idx_mid = -1, idx_early = -1;
      bool mapped = true;
      for (size_t k = 0; k < i1->sorted_input_terms.size(); ++k) {
        ieco::NetId nn = ieco::kInvalidId;
        for (ieco::PinId p : design.instPins(prev_inst)) {
          if (design.isPinAlive(p) && design.pinTermName(p) == i1->sorted_input_terms[k]) {
            nn = design.pinNet(p);
            break;
          }
        }
        if (nn == ieco::kInvalidId) { mapped = false; break; }
        g1_v[k] = varIdx(nn);
        if (i1->sorted_input_terms[k] == t_late) idx_late = static_cast<int>(k);
      }
      for (size_t k = 0; k < i2->sorted_input_terms.size() && mapped; ++k) {
        if (i2->sorted_input_terms[k] == t_mid) {
          idx_mid = static_cast<int>(k);
          continue;
        }
        ieco::NetId nn = ieco::kInvalidId;
        for (ieco::PinId p : design.instPins(inst)) {
          if (design.isPinAlive(p) && design.pinTermName(p) == i2->sorted_input_terms[k]) {
            nn = design.pinNet(p);
            break;
          }
        }
        if (nn == ieco::kInvalidId) { mapped = false; break; }
        g2_v[k] = varIdx(nn);
        if (i2->sorted_input_terms[k] == t_early) idx_early = static_cast<int>(k);
      }
      if (mapped && vars.size() <= 6 && idx_late >= 0 && idx_mid >= 0 && idx_early >= 0) {
        const size_t bits = size_t(1) << vars.size();
        auto evalComp = [&](bool swapped) -> uint64_t {
          uint64_t res = 0;
          for (size_t a = 0; a < bits; ++a) {
            size_t k1 = 0;
            for (size_t j = 0; j < g1_v.size(); ++j) {
              const int v = (swapped && static_cast<int>(j) == idx_late) ? g2_v[idx_early] : g1_v[j];
              if ((a >> v) & 1u) k1 |= (size_t(1) << j);
            }
            const uint64_t o1 = (i1->truth_table >> k1) & 1u;
            size_t k2 = 0;
            for (size_t j = 0; j < g2_v.size(); ++j) {
              uint64_t bit = 0;
              if (static_cast<int>(j) == idx_mid) {
                bit = o1;
              } else {
                const int v = (swapped && static_cast<int>(j) == idx_early) ? g1_v[idx_late] : g2_v[j];
                bit = (a >> v) & 1u;
              }
              if (bit) k2 |= (size_t(1) << j);
            }
            if ((i2->truth_table >> k2) & 1u) res |= (uint64_t(1) << a);
          }
          return res;
        };
        tt_equiv = (evalComp(false) == evalComp(true));
      }
    }
    if (tt_equiv && p_late != ieco::kInvalidId && p_early != ieco::kInvalidId &&
        max_arr > min_arr + 10e-12f) {
      const ieco::NetId net_late = design.pinNet(p_late);
      const ieco::NetId net_early = design.pinNet(p_early);
      if (net_late != net_early) {
        std::vector<ieco::PinId> watched;
        std::vector<ieco::NetId> local_nets;
        collectIncidentPinsAndNets(design, prev_inst, watched, local_nets);
        collectIncidentPinsAndNets(design, inst, watched, local_nets);
        // Watch inst's outputs & sibling loads (drop prev_inst/inst own inputs whose required is frozen).
        watched.erase(
            std::remove_if(watched.begin(), watched.end(),
                           [&](ieco::PinId p) {
                             const ieco::InstId pi = design.pinInst(p);
                             return design.pinDir(p) == ieco::PinDir::kInput &&
                                    (pi == prev_inst || pi == inst);
                           }),
            watched.end());
        std::vector<ieco::InstId> seeds{prev_inst, inst};
        const auto base = eval.measureCone(watched, local_nets);

        analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, local_nets);
        if (design.disconnectPin(p_late) && design.disconnectPin(p_early) &&
            design.connectPin(p_late, net_early) && design.connectPin(p_early, net_late)) {
          const auto after = trial.evaluateTrial(watched, local_nets);
          if (passesHoldAndDrvGuard(base, after, opts)) {
            const float wns_g = after.global_wns - base.global_wns;
            const float cone_g = after.cone_worst_slack - base.cone_worst_slack;
            if (wns_g >= -opts.wns_tolerance_s &&
                (wns_g > std::max(opts.min_gain_s, 2e-12f) ||
                 cone_g > std::max(opts.min_gain_s, 2e-12f))) {
              trial.commit();
              out.committed = true;
              out.wns_gain_s = wns_g;
              out.tns_gain_s = after.global_tns - base.global_tns;
              out.cone_slack_gain_s = cone_g;
              return out;
            }
          }
        }
      }
    }
  }
  return out;
}

namespace {

bool applyGateInvFusionMutation(
    ieco::DesignView& design, ieco::InstId prev_inst, ieco::InstId inst, ieco::MasterId fm,
    const std::vector<std::pair<std::string, std::string>>& pin_map) {
  if (pin_map.empty()) {
    return design.replaceMaster(prev_inst, fm) && design.removeBuffer(inst);
  }
  std::unordered_map<std::string, ieco::NetId> orig_in_nets;
  for (ieco::PinId p : design.instPins(prev_inst)) {
    if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kInput) {
      orig_in_nets[std::string(design.pinTermName(p))] = design.pinNet(p);
    }
  }
  if (!design.replaceMaster(prev_inst, fm) || !design.removeBuffer(inst)) return false;
  std::unordered_map<std::string, ieco::PinId> new_in_pins;
  for (ieco::PinId p : design.instPins(prev_inst)) {
    if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kInput) {
      new_in_pins[std::string(design.pinTermName(p))] = p;
      if (design.pinNet(p) != ieco::kInvalidId && !design.disconnectPin(p)) return false;
    }
  }
  for (const auto& [old_t, new_t] : pin_map) {
    auto nit = orig_in_nets.find(old_t);
    auto pit = new_in_pins.find(new_t);
    if (nit == orig_in_nets.end() || pit == new_in_pins.end()) return false;
    if (nit->second != ieco::kInvalidId && !design.connectPin(pit->second, nit->second)) {
      return false;
    }
  }
  return true;
}

}  // namespace

std::optional<PendingLogicRestructure> probeLogicRestructure(
    ieco::InstId prev_inst, ieco::InstId inst, analysis::LocalConeEvaluator& eval,
    const CellCandidates& candidates, const SetupOpOptions& opts) {
  auto& design = eval.design();
  auto& timing = eval.timing();
  if (prev_inst == ieco::kInvalidId || inst == ieco::kInvalidId || prev_inst == inst) {
    return std::nullopt;
  }
  if (!design.isInstAlive(prev_inst) || !design.isInstAlive(inst) ||
      design.isInstFixed(prev_inst) || design.isInstFixed(inst) ||
      design.isInstDontTouch(prev_inst) || design.isInstDontTouch(inst) ||
      design.isInstProtected(prev_inst) || design.isInstProtected(inst) ||
      design.isInstSequential(prev_inst) || design.isInstSequential(inst) ||
      isProtectedClockCombInst(design, timing, prev_inst) ||
      isProtectedClockCombInst(design, timing, inst)) {
    return std::nullopt;
  }

  ieco::PinId prev_out_pin = ieco::kInvalidId;
  ieco::NetId mid_net = ieco::kInvalidId;
  int prev_out_cnt = 0;
  for (ieco::PinId p : design.instPins(prev_inst)) {
    if (!design.isPinAlive(p)) continue;
    if (design.pinDir(p) == ieco::PinDir::kOutput) {
      prev_out_pin = p;
      mid_net = design.pinNet(p);
      ++prev_out_cnt;
    }
  }
  if (prev_out_cnt != 1 || mid_net == ieco::kInvalidId || !design.isNetAlive(mid_net) ||
      design.isClockNet(mid_net) || design.isDontTouchNet(mid_net)) {
    return std::nullopt;
  }
  const auto mid_pins = design.netPins(mid_net);
  if (mid_pins.size() != 2) return std::nullopt;
  ieco::PinId mid_in_pin = ieco::kInvalidId;
  for (ieco::PinId p : mid_pins) {
    if (p == prev_out_pin) continue;
    if (design.pinIsIoPort(p) || design.pinInst(p) != inst) return std::nullopt;
    mid_in_pin = p;
  }
  if (mid_in_pin == ieco::kInvalidId) return std::nullopt;

  const ieco::MasterId m1 = design.instMaster(prev_inst);
  const ieco::MasterId m2 = design.instMaster(inst);
  const bool is_inv1 = timing.isMasterInverter(m1);
  const bool is_inv2 = timing.isMasterInverter(m2);

  auto netHasIo = [&](ieco::NetId nid) {
    for (ieco::PinId p : design.netPins(nid)) {
      if (design.isPinAlive(p) && design.pinIsIoPort(p)) return true;
    }
    return false;
  };

  // Pattern 1: InvPairBypass (INV1 -> INV2 -> delete both inverters)
  if (is_inv1 && is_inv2) {
    ieco::NetId in_net = ieco::kInvalidId;
    for (ieco::PinId p : design.instPins(prev_inst)) {
      if (design.pinDir(p) == ieco::PinDir::kInput) in_net = design.pinNet(p);
    }
    ieco::NetId out_net = ieco::kInvalidId;
    for (ieco::PinId p : design.instPins(inst)) {
      if (design.pinDir(p) == ieco::PinDir::kOutput) out_net = design.pinNet(p);
    }
    if (in_net == ieco::kInvalidId || out_net == ieco::kInvalidId || in_net == out_net ||
        !design.isNetAlive(in_net) || !design.isNetAlive(out_net) ||
        design.isClockNet(in_net) || design.isClockNet(out_net) ||
        design.isDontTouchNet(in_net) || design.isDontTouchNet(out_net)) {
      return std::nullopt;
    }
    if (netHasIo(in_net) && netHasIo(out_net)) return std::nullopt;

    const ieco::NetId survivor = (!netHasIo(in_net) && netHasIo(out_net)) ? out_net : in_net;
    std::vector<ieco::PinId> watched;
    for (ieco::PinId p : design.netPins(in_net)) {
      if (design.isPinAlive(p) && design.pinInst(p) != prev_inst &&
          p != design.netDriverPin(in_net)) {
        watched.push_back(p);
      }
    }
    for (ieco::PinId p : design.netPins(out_net)) {
      if (design.isPinAlive(p) && design.pinInst(p) != inst) watched.push_back(p);
    }
    std::vector<ieco::NetId> orig_nets{in_net, mid_net, out_net};
    std::vector<ieco::InstId> seeds{prev_inst, inst};
    const ieco::PinId drv = design.netDriverPin(in_net);
    if (drv != ieco::kInvalidId && !design.pinIsIoPort(drv)) {
      const ieco::InstId di = design.pinInst(drv);
      if (di != ieco::kInvalidId && design.isInstAlive(di)) seeds.push_back(di);
    }
    const auto base = eval.measureCone(watched, orig_nets);
    analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, orig_nets);
    if (design.removeBuffer(inst) && design.removeBuffer(prev_inst)) {
      if (eval.abacus()) {
        eval.abacus()->removeCell(inst);
        eval.abacus()->removeCell(prev_inst);
      }
      const auto after = trial.evaluateTrial(watched, {&survivor, 1});
      const bool gr_drv_headroom_ok =
          !(opts.use_gr_routes && eval.routing().isAttached()) ||
          ((after.worst_slew_ratio <= std::max(base.worst_slew_ratio, 0.88f)) &&
           (after.worst_cap_ratio <= std::max(base.worst_cap_ratio, 0.88f)));
      if (gr_drv_headroom_ok && passesHoldAndDrvGuard(base, after, opts)) {
        const float wns_g = after.global_wns - base.global_wns;
        const float cone_g = after.cone_worst_slack - base.cone_worst_slack;
        if (wns_g >= -opts.wns_tolerance_s &&
            (wns_g > opts.min_gain_s || cone_g > opts.min_gain_s)) {
          PendingLogicRestructure p;
          p.kind = LogicRestructureKind::kInvPairBypass;
          p.prev_inst = prev_inst;
          p.inst = inst;
          p.write_nets = {in_net, mid_net, out_net};
          return p;
        }
      }
    }
    return std::nullopt;
  }

  // Pattern 2: GateInvFusion (G1 -> INV2 => complement cell + delete INV2)
  if (!is_inv1 && !timing.isMasterBuffer(m1) && is_inv2) {
    ieco::NetId out_net = ieco::kInvalidId;
    for (ieco::PinId p : design.instPins(inst)) {
      if (design.pinDir(p) == ieco::PinDir::kOutput) out_net = design.pinNet(p);
    }
    if (out_net == ieco::kInvalidId || !design.isNetAlive(out_net) ||
        design.isClockNet(out_net) || design.isDontTouchNet(out_net)) {
      return std::nullopt;
    }
    auto comp_cands = candidates.complementMasters(m1, 5);
    std::vector<PermutedComplementMaster> perm_cands;
    if (comp_cands.empty() && opts.search.ops) {
      perm_cands = candidates.complementMastersPermuted(m1, 5);
    }
    if (comp_cands.empty() && perm_cands.empty()) return std::nullopt;

    std::vector<ieco::PinId> watched;
    std::vector<ieco::NetId> orig_nets;
    collectIncidentPinsAndNets(design, prev_inst, watched, orig_nets);
    orig_nets.push_back(out_net);
    for (ieco::PinId p : design.netPins(out_net)) {
      if (design.isPinAlive(p) && design.pinInst(p) != inst) watched.push_back(p);
    }
    watched.erase(
        std::remove_if(watched.begin(), watched.end(),
                       [&](ieco::PinId p) { return design.pinInst(p) == inst; }),
        watched.end());
    std::vector<ieco::InstId> seeds{prev_inst, inst};
    const auto base = eval.measureCone(watched, orig_nets);
    const ieco::NetId survivor = netHasIo(out_net) ? out_net : mid_net;
    const auto cur_sz = design.masterSize(m1);
    const auto orig_loc = design.instLocation(prev_inst);
    const int64_t max_disp_dbu =
        static_cast<int64_t>(std::max(1, design.rowHeightDbu())) *
        ((opts.use_gr_routes && eval.routing().isAttached()) ? 3 : 6);

    struct FusionCand {
      ieco::MasterId master = ieco::kInvalidId;
      std::vector<std::pair<std::string, std::string>> pin_map;
    };
    std::vector<FusionCand> all_fusions;
    for (ieco::MasterId fm : comp_cands) all_fusions.push_back({fm, {}});
    for (const auto& pc : perm_cands) all_fusions.push_back({pc.master, pc.pin_map});

    ieco::MasterId best_fused = ieco::kInvalidId;
    std::vector<std::pair<std::string, std::string>> best_pin_map;
    double best_gain = 0.0;

    for (const auto& fc : all_fusions) {
      const ieco::MasterId fm = fc.master;
      const auto nsz = design.masterSize(fm);
      if (opts.zero_displacement_only && (nsz.w > cur_sz.w || nsz.h != cur_sz.h)) continue;
      if (nsz.h != cur_sz.h) continue;

      analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, orig_nets);
      if (!applyGateInvFusionMutation(design, prev_inst, inst, fm, fc.pin_map)) continue;
      if (eval.abacus()) {
        eval.abacus()->removeCell(inst);
        if (!opts.zero_displacement_only && nsz.w != cur_sz.w) {
          eval.abacus()->resizeCell(prev_inst, nsz.w);
          if (!trial.flushAbacusMoves()) continue;
          const auto nl = design.instLocation(prev_inst);
          const int64_t d =
              std::abs(static_cast<int64_t>(nl.x) - static_cast<int64_t>(orig_loc.x)) +
              std::abs(static_cast<int64_t>(nl.y) - static_cast<int64_t>(orig_loc.y));
          if (d > max_disp_dbu) continue;
        }
      }
      std::vector<ieco::NetId> eval_nets;
      for (ieco::NetId n : orig_nets) {
        if (design.isNetAlive(n)) eval_nets.push_back(n);
      }
      if (design.isNetAlive(survivor)) eval_nets.push_back(survivor);
      const auto after = trial.evaluateTrial(watched, eval_nets);
      const bool gr_drv_headroom_ok =
          !(opts.use_gr_routes && eval.routing().isAttached()) ||
          ((after.worst_slew_ratio <= std::max(base.worst_slew_ratio, 0.88f)) &&
           (after.worst_cap_ratio <= std::max(base.worst_cap_ratio, 0.88f)));
      if (!gr_drv_headroom_ok || !passesHoldAndDrvGuard(base, after, opts)) continue;
      const float wns_g = after.global_wns - base.global_wns;
      const float cone_g = after.cone_worst_slack - base.cone_worst_slack;
      if (wns_g < -opts.wns_tolerance_s || cone_g < -opts.wns_tolerance_s) continue;
      const double gain = std::max(static_cast<double>(wns_g), static_cast<double>(cone_g));
      if (gain > std::max<double>(opts.min_gain_s, 2e-12) && gain > best_gain) {
        best_gain = gain;
        best_fused = fm;
        best_pin_map = fc.pin_map;
      }
    }
    if (best_fused != ieco::kInvalidId) {
      PendingLogicRestructure p;
      p.kind = LogicRestructureKind::kGateInvFusion;
      p.prev_inst = prev_inst;
      p.inst = inst;
      p.fused_master = best_fused;
      p.pin_map = std::move(best_pin_map);
      p.write_nets = {mid_net, out_net};
      for (ieco::PinId pin : design.instPins(prev_inst)) {
        if (!design.isPinAlive(pin) || design.pinDir(pin) != ieco::PinDir::kInput) continue;
        const ieco::NetId n = design.pinNet(pin);
        if (n != ieco::kInvalidId && design.isNetAlive(n) && !design.isClockNet(n) &&
            !timing.isClockNet(n) && design.netPins(n).size() <= 64u) {
          p.read_nets.push_back(n);
        }
      }
      return p;
    }
    return std::nullopt;
  }

  // Pattern 3: AssociativePinPush
  const auto* i1 = candidates.info(m1);
  const auto* i2 = candidates.info(m2);
  const bool exact_assoc =
      i1 && i2 && i1->assoc_op != AssociativeOpKind::kNone && i1->assoc_op == i2->assoc_op;
  const bool general_tt_check =
      !exact_assoc && opts.search.ops && i1 && i2 && i1->has_truth_table && i2->has_truth_table &&
      i1->num_inputs >= 2 && i1->num_inputs <= 4 && i2->num_inputs >= 2 && i2->num_inputs <= 4 &&
      (static_cast<int>(i1->num_inputs) + static_cast<int>(i2->num_inputs) - 1) <= 6;
  if (exact_assoc || general_tt_check) {
    ieco::PinId p_late = ieco::kInvalidId;
    float max_arr = -std::numeric_limits<float>::infinity();
    for (ieco::PinId p : design.instPins(prev_inst)) {
      if (design.pinDir(p) != ieco::PinDir::kInput || !design.isPinAlive(p)) continue;
      const ieco::NetId n = design.pinNet(p);
      if (n == ieco::kInvalidId || !design.isNetAlive(n) || design.isClockNet(n) ||
          design.isDontTouchNet(n)) {
        continue;
      }
      const float a = std::max(timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                               timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
      if (std::isfinite(a) && a > max_arr) {
        max_arr = a;
        p_late = p;
      }
    }
    ieco::PinId p_early = ieco::kInvalidId;
    float min_arr = std::numeric_limits<float>::infinity();
    for (ieco::PinId p : design.instPins(inst)) {
      if (p == mid_in_pin || design.pinDir(p) != ieco::PinDir::kInput || !design.isPinAlive(p)) {
        continue;
      }
      const ieco::NetId n = design.pinNet(p);
      if (n == ieco::kInvalidId || !design.isNetAlive(n) || design.isClockNet(n) ||
          design.isDontTouchNet(n)) {
        continue;
      }
      const float a = std::max(timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                               timing.pinArrival(p, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
      if (std::isfinite(a) && a < min_arr) {
        min_arr = a;
        p_early = p;
      }
    }
    bool tt_equiv = exact_assoc;
    if (!tt_equiv && general_tt_check && p_late != ieco::kInvalidId &&
        p_early != ieco::kInvalidId) {
      const std::string t_late(design.pinTermName(p_late));
      const std::string t_mid(design.pinTermName(mid_in_pin));
      const std::string t_early(design.pinTermName(p_early));
      std::vector<ieco::NetId> vars;
      auto varIdx = [&](ieco::NetId n) -> int {
        for (size_t k = 0; k < vars.size(); ++k) {
          if (vars[k] == n) return static_cast<int>(k);
        }
        vars.push_back(n);
        return static_cast<int>(vars.size()) - 1;
      };
      std::vector<int> g1_v(i1->num_inputs, -1), g2_v(i2->num_inputs, -1);
      int idx_late = -1, idx_mid = -1, idx_early = -1;
      bool mapped = true;
      for (size_t k = 0; k < i1->sorted_input_terms.size(); ++k) {
        ieco::NetId nn = ieco::kInvalidId;
        for (ieco::PinId p : design.instPins(prev_inst)) {
          if (design.isPinAlive(p) && design.pinTermName(p) == i1->sorted_input_terms[k]) {
            nn = design.pinNet(p);
            break;
          }
        }
        if (nn == ieco::kInvalidId) { mapped = false; break; }
        g1_v[k] = varIdx(nn);
        if (i1->sorted_input_terms[k] == t_late) idx_late = static_cast<int>(k);
      }
      for (size_t k = 0; k < i2->sorted_input_terms.size() && mapped; ++k) {
        if (i2->sorted_input_terms[k] == t_mid) {
          idx_mid = static_cast<int>(k);
          continue;
        }
        ieco::NetId nn = ieco::kInvalidId;
        for (ieco::PinId p : design.instPins(inst)) {
          if (design.isPinAlive(p) && design.pinTermName(p) == i2->sorted_input_terms[k]) {
            nn = design.pinNet(p);
            break;
          }
        }
        if (nn == ieco::kInvalidId) { mapped = false; break; }
        g2_v[k] = varIdx(nn);
        if (i2->sorted_input_terms[k] == t_early) idx_early = static_cast<int>(k);
      }
      if (mapped && vars.size() <= 6 && idx_late >= 0 && idx_mid >= 0 && idx_early >= 0) {
        const size_t bits = size_t(1) << vars.size();
        auto evalComp = [&](bool swapped) -> uint64_t {
          uint64_t res = 0;
          for (size_t a = 0; a < bits; ++a) {
            size_t k1 = 0;
            for (size_t j = 0; j < g1_v.size(); ++j) {
              const int v =
                  (swapped && static_cast<int>(j) == idx_late) ? g2_v[idx_early] : g1_v[j];
              if ((a >> v) & 1u) k1 |= (size_t(1) << j);
            }
            const uint64_t o1 = (i1->truth_table >> k1) & 1u;
            size_t k2 = 0;
            for (size_t j = 0; j < g2_v.size(); ++j) {
              uint64_t bit = 0;
              if (static_cast<int>(j) == idx_mid) {
                bit = o1;
              } else {
                const int v =
                    (swapped && static_cast<int>(j) == idx_early) ? g1_v[idx_late] : g2_v[j];
                bit = (a >> v) & 1u;
              }
              if (bit) k2 |= (size_t(1) << j);
            }
            if ((i2->truth_table >> k2) & 1u) res |= (uint64_t(1) << a);
          }
          return res;
        };
        tt_equiv = (evalComp(false) == evalComp(true));
      }
    }
    if (tt_equiv && p_late != ieco::kInvalidId && p_early != ieco::kInvalidId &&
        max_arr > min_arr + 10e-12f) {
      const ieco::NetId net_late = design.pinNet(p_late);
      const ieco::NetId net_early = design.pinNet(p_early);
      if (net_late != net_early) {
        std::vector<ieco::PinId> watched;
        std::vector<ieco::NetId> local_nets;
        collectIncidentPinsAndNets(design, prev_inst, watched, local_nets);
        collectIncidentPinsAndNets(design, inst, watched, local_nets);
        watched.erase(
            std::remove_if(watched.begin(), watched.end(),
                           [&](ieco::PinId p) {
                             const ieco::InstId pi = design.pinInst(p);
                             return design.pinDir(p) == ieco::PinDir::kInput &&
                                    (pi == prev_inst || pi == inst);
                           }),
            watched.end());
        std::vector<ieco::InstId> seeds{prev_inst, inst};
        const auto base = eval.measureCone(watched, local_nets);

        analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, local_nets);
        if (design.disconnectPin(p_late) && design.disconnectPin(p_early) &&
            design.connectPin(p_late, net_early) && design.connectPin(p_early, net_late)) {
          const auto after = trial.evaluateTrial(watched, local_nets);
          if (passesHoldAndDrvGuard(base, after, opts)) {
            const float wns_g = after.global_wns - base.global_wns;
            const float cone_g = after.cone_worst_slack - base.cone_worst_slack;
            if (wns_g >= -opts.wns_tolerance_s &&
                (wns_g > std::max(opts.min_gain_s, 2e-12f) ||
                 cone_g > std::max(opts.min_gain_s, 2e-12f))) {
              PendingLogicRestructure p;
              p.kind = LogicRestructureKind::kAssocPinPush;
              p.prev_inst = prev_inst;
              p.inst = inst;
              p.pin_late = p_late;
              p.pin_early = p_early;
              p.write_nets = {net_late, net_early, mid_net};
              for (ieco::PinId op : design.instPins(inst)) {
                if (design.isPinAlive(op) && design.pinDir(op) == ieco::PinDir::kOutput) {
                  const ieco::NetId on = design.pinNet(op);
                  if (on != ieco::kInvalidId && design.isNetAlive(on)) p.write_nets.push_back(on);
                }
              }
              return p;
            }
          }
        }
      }
    }
  }
  return std::nullopt;
}

SetupOpOutcome tryUnbufferInst(ieco::InstId buf_inst, analysis::LocalConeEvaluator& eval,
                               const SetupOpOptions& opts, const CellCandidates* candidates) {
  SetupOpOutcome out;
  auto& design = eval.design();
  auto& timing = eval.timing();
  if (!design.isInstAlive(buf_inst) || design.isInstFixed(buf_inst) ||
      design.isInstDontTouch(buf_inst) || design.isInstProtected(buf_inst) ||
      isProtectedClockCombInst(design, timing, buf_inst)) {
    return out;
  }
  if (!timing.isMasterBuffer(design.instMaster(buf_inst))) return out;

  ieco::NetId in_net = ieco::kInvalidId;
  ieco::NetId out_net = ieco::kInvalidId;
  for (ieco::PinId p : design.instPins(buf_inst)) {
    if (!design.isPinAlive(p)) continue;
    if (design.pinDir(p) == ieco::PinDir::kInput) in_net = design.pinNet(p);
    else if (design.pinDir(p) == ieco::PinDir::kOutput) out_net = design.pinNet(p);
  }
  if (in_net == ieco::kInvalidId || out_net == ieco::kInvalidId || in_net == out_net ||
      !design.isNetAlive(in_net) || !design.isNetAlive(out_net) ||
      design.isClockNet(in_net) || timing.isClockNet(in_net) ||
      design.isClockNet(out_net) || timing.isClockNet(out_net) ||
      design.isDontTouchNet(in_net) || design.isDontTouchNet(out_net)) {
    return out;
  }
  const ieco::PinId in_drv = design.netDriverPin(in_net);
  if (in_drv == ieco::kInvalidId || timing.isClockPin(in_drv)) return out;

  const auto in_pins = design.netPins(in_net);
  const auto out_pins = design.netPins(out_net);
  const size_t in_fo = in_pins.size() > 1 ? (in_pins.size() - 1) : 0;
  const size_t out_fo = out_pins.size() > 1 ? (out_pins.size() - 1) : 0;
  const size_t merged_fo = (in_fo > 0 ? (in_fo - 1) : 0) + out_fo;
  const bool post_gr = opts.use_gr_routes && eval.routing().isAttached();
  const bool allow_co_upsize = (candidates != nullptr && opts.search.ops && !opts.zero_displacement_only);
  if (post_gr) {
    if (!allow_co_upsize && (out_fo > 2 || (out_fo > 1 && merged_fo > 6))) return out;
    if (allow_co_upsize && (out_fo > 4 || (out_fo > 1 && merged_fo > 12))) return out;
  } else {
    if (out_fo > 4 || (out_fo > 1 && merged_fo > 10)) return out;
  }

  auto netHasIo = [&](ieco::NetId nid) {
    for (ieco::PinId p : design.netPins(nid)) {
      if (design.isPinAlive(p) && design.pinIsIoPort(p)) return true;
    }
    return false;
  };
  if (netHasIo(in_net) && netHasIo(out_net)) return out;
  const ieco::NetId survivor = (!netHasIo(in_net) && netHasIo(out_net)) ? out_net : in_net;

  std::vector<ieco::PinId> watched;
  for (ieco::PinId p : in_pins) {
    if (design.isPinAlive(p) && p != in_drv && design.pinInst(p) != buf_inst) watched.push_back(p);
  }
  for (ieco::PinId p : out_pins) {
    if (design.isPinAlive(p) && design.pinInst(p) != buf_inst) watched.push_back(p);
  }
  if (watched.empty()) return out;

  std::vector<ieco::NetId> pair_nets{in_net, out_net};
  std::vector<ieco::InstId> seeds{buf_inst};
  ieco::InstId up_drv_inst = ieco::kInvalidId;
  if (!design.pinIsIoPort(in_drv)) {
    const ieco::InstId di = design.pinInst(in_drv);
    if (di != ieco::kInvalidId && design.isInstAlive(di)) {
      seeds.push_back(di);
      up_drv_inst = di;
    }
  }
  // Build candidate upstream driver replacements: {kInvalidId (no resize)} + up to 4 fastest-VT upsizes
  std::vector<ieco::MasterId> up_cands{ieco::kInvalidId};
  if (allow_co_upsize && up_drv_inst != ieco::kInvalidId && !design.isInstProtected(up_drv_inst) &&
      !design.isInstFixed(up_drv_inst) && !design.isInstDontTouch(up_drv_inst) &&
      !design.isInstSequential(up_drv_inst)) {
    const ieco::MasterId cur_um = design.instMaster(up_drv_inst);
    const auto ups = candidates->stratifiedResizeCandidates(
        cur_um, /*allow_downsize=*/false, /*zero_displacement_only=*/false, 4);
    for (ieco::MasterId um : ups) {
      if (um != cur_um) up_cands.push_back(um);
    }
    // Include upstream driver's input nets in pair_nets so Cin impact is measured accurately!
    if (up_cands.size() > 1) {
      collectIncidentPinsAndNets(design, up_drv_inst, watched, pair_nets);
      std::erase(watched, in_drv);
    }
  }
  const auto base = post_gr ? eval.measureSteinerBaseline(seeds, watched, pair_nets)
                            : eval.measureCone(watched, pair_nets);
  const float min_gain =
      std::max(opts.min_gain_s, post_gr ? (allow_co_upsize ? 2.5e-12f : 5e-12f) : 1e-12f);

  ieco::MasterId best_up_m = ieco::kInvalidId;
  bool found = false;
  float best_gain = -1.0f;
  SetupOpOutcome best_out;

  for (ieco::MasterId up_m : up_cands) {
    analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, pair_nets);
    if (!design.removeBuffer(buf_inst)) continue;
    if (eval.abacus()) eval.abacus()->removeCell(buf_inst);
    if (up_m != ieco::kInvalidId) {
      if (!design.replaceMaster(up_drv_inst, up_m)) continue;
      if (eval.abacus()) {
        eval.abacus()->resizeCell(up_drv_inst, design.masterSize(up_m).w);
        if (!trial.flushAbacusMoves()) continue;
      }
    }
    std::vector<ieco::NetId> eval_nets;
    for (ieco::NetId n : pair_nets) {
      if (design.isNetAlive(n)) eval_nets.push_back(n);
    }
    if (design.isNetAlive(survivor) &&
        std::find(eval_nets.begin(), eval_nets.end(), survivor) == eval_nets.end()) {
      eval_nets.push_back(survivor);
    }
    const auto after = trial.evaluateTrial(watched, eval_nets);
    const bool gr_drv_headroom_ok =
        !post_gr ||
        ((after.worst_slew_ratio <= std::max(base.worst_slew_ratio, 0.88f)) &&
         (after.worst_cap_ratio <= std::max(base.worst_cap_ratio, 0.88f)));
    if (!gr_drv_headroom_ok || !passesHoldAndDrvGuard(base, after, opts)) continue;
    const float wns_g = after.global_wns - base.global_wns;
    const float cone_g = after.cone_worst_slack - base.cone_worst_slack;
    if (wns_g >= -opts.wns_tolerance_s && (wns_g > min_gain || cone_g > min_gain)) {
      const float g = std::max(wns_g, cone_g);
      if (!found || g > best_gain) {
        found = true;
        best_gain = g;
        best_up_m = up_m;
        best_out.wns_gain_s = wns_g;
        best_out.tns_gain_s = after.global_tns - base.global_tns;
        best_out.cone_slack_gain_s = cone_g;
        best_out.chosen_master = up_m;
        best_out.co_resized_inst = (up_m != ieco::kInvalidId) ? up_drv_inst : ieco::kInvalidId;
        best_out.removed_cells = 1;
      }
    }
  }
  if (found) {
    if (opts.dry_run) {
      best_out.committed = false;
      return best_out;
    }
    analysis::LocalConeEvaluator::TrialScope commit_trial(eval, seeds, pair_nets);
    if (design.removeBuffer(buf_inst)) {
      if (eval.abacus()) eval.abacus()->removeCell(buf_inst);
      bool ok = true;
      if (best_up_m != ieco::kInvalidId) {
        ok = design.replaceMaster(up_drv_inst, best_up_m);
        if (ok && eval.abacus()) {
          eval.abacus()->resizeCell(up_drv_inst, design.masterSize(best_up_m).w);
          ok = commit_trial.flushAbacusMoves();
        }
      }
      if (ok) {
        std::vector<ieco::NetId> eval_nets;
        for (ieco::NetId n : pair_nets) {
          if (design.isNetAlive(n)) eval_nets.push_back(n);
        }
        commit_trial.evaluateTrial(watched, eval_nets);
        commit_trial.commit();
        best_out.committed = true;
        return best_out;
      }
    }
  }
  return out;
}

SetupOpOutcome applyStructuralProposal(const StructuralProposal& prop,
                                       analysis::LocalConeEvaluator& eval,
                                       const analysis::TechDesignScale& scale,
                                       const SetupOpOptions& opts) {
  SetupOpOutcome out;
  auto& design = eval.design();
  auto& timing = eval.timing();
  const ieco::RoutingView* rv = eval.routing().isAttached() ? &eval.routing() : nullptr;
  const int64_t row_h = std::max<int64_t>(1, design.rowHeightDbu());
  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));

  switch (prop.kind) {
    case StructuralProposalKind::kPairResize:
    case StructuralProposalKind::kChainResize: {
      if (prop.resize_pairs.empty()) return out;
      std::vector<ieco::InstId> seeds;
      std::vector<ieco::PinId> watched;
      std::vector<ieco::NetId> local_nets;
      seeds.reserve(prop.resize_pairs.size());
      for (const auto& [iid, _] : prop.resize_pairs) {
        if (iid == ieco::kInvalidId || !design.isInstAlive(iid) || design.isInstProtected(iid)) {
          return out;
        }
        seeds.push_back(iid);
        collectIncidentPinsAndNets(design, iid, watched, local_nets);
      }
      watched.erase(
          std::remove_if(watched.begin(), watched.end(),
                         [&](ieco::PinId p) {
                           if (design.pinDir(p) != ieco::PinDir::kInput) return false;
                           const ieco::InstId pi = design.pinInst(p);
                           for (size_t k = 1; k < seeds.size(); ++k) {
                             if (pi == seeds[k]) return true;
                           }
                           return false;
                         }),
          watched.end());
      const auto base = eval.measureCone(watched, local_nets);
      analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, local_nets);
      std::vector<int32_t> old_w(prop.resize_pairs.size(), 0);
      for (size_t i = 0; i < prop.resize_pairs.size(); ++i) {
        old_w[i] = design.masterSize(design.instMaster(prop.resize_pairs[i].first)).w;
        if (!design.replaceMaster(prop.resize_pairs[i].first, prop.resize_pairs[i].second)) {
          return out;
        }
      }
      if (prop.pair_pin_swap_a != ieco::kInvalidId && prop.pair_pin_swap_b != ieco::kInvalidId &&
          design.isPinAlive(prop.pair_pin_swap_a) && design.isPinAlive(prop.pair_pin_swap_b)) {
        const ieco::NetId na = design.pinNet(prop.pair_pin_swap_a);
        const ieco::NetId nb = design.pinNet(prop.pair_pin_swap_b);
        if (na != ieco::kInvalidId) trial.markEquivalentPinSwapNet(na);
        if (nb != ieco::kInvalidId) trial.markEquivalentPinSwapNet(nb);
        if (!design.swapEquivalentPins(prop.primary_inst, prop.pair_pin_swap_a,
                                       prop.pair_pin_swap_b)) {
          return out;
        }
      }
      if (eval.abacus()) {
        for (size_t i = 0; i < prop.resize_pairs.size(); ++i) {
          const int32_t nw = design.masterSize(prop.resize_pairs[i].second).w;
          if (nw != old_w[i]) eval.abacus()->resizeCell(prop.resize_pairs[i].first, nw);
        }
        if (!trial.flushAbacusMoves()) return out;
      }
      const auto after = trial.evaluateTrial(watched, local_nets);
      if (!passesHoldAndDrvGuard(base, after, opts)) return out;
      const float wns_g = after.global_wns - base.global_wns;
      const float cone_g = after.cone_worst_slack - base.cone_worst_slack;
      if (wns_g < -opts.wns_tolerance_s || cone_g < -opts.wns_tolerance_s) return out;
      if (wns_g <= opts.min_gain_s && cone_g <= opts.min_gain_s) return out;
      trial.commit();
      out.committed = true;
      out.wns_gain_s = wns_g;
      out.tns_gain_s = after.global_tns - base.global_tns;
      out.cone_slack_gain_s = cone_g;
      out.chosen_master = prop.resize_pairs.back().second;
      out.area_delta_um2 = prop.area_delta_um2;
      out.leak_delta_w = prop.leak_delta_w;
      out.total_disp_um = static_cast<double>(trial.totalAbacusDisplacementDbu()) / dbu;
      out.roi = prop.roi;
      out.is_tier0 = prop.is_tier0;
      return out;
    }
    case StructuralProposalKind::kCloneGate: {
      const ieco::InstId inst = prop.primary_inst;
      if (inst == ieco::kInvalidId || !design.isInstAlive(inst) || design.isInstProtected(inst) ||
          prop.clone_moved_sinks.empty()) {
        return out;
      }
      for (ieco::PinId sp : prop.clone_moved_sinks) {
        if (!design.isPinAlive(sp) || design.pinNet(sp) != prop.primary_net) return out;
      }
      const ieco::MasterId orig_m = design.instMaster(inst);
      const int32_t orig_w = design.masterSize(orig_m).w;
      std::vector<ieco::PinId> watched;
      std::vector<ieco::NetId> local_nets;
      collectIncidentPinsAndNets(design, inst, watched, local_nets);
      const auto base = eval.measureCone(watched, local_nets);
      const auto eval_base = (opts.use_gr_routes && rv != nullptr)
                                 ? eval.measureSteinerBaseline({&inst, 1}, watched, local_nets)
                                 : base;
      const int64_t max_clone_nb_disp = row_h * (opts.use_gr_routes ? 8 : 12);

      analysis::LocalConeEvaluator::TrialScope trial(eval, {&inst, 1}, local_nets);
      trial.trackAllIncidentOriginalNets(inst);
      const ieco::InstId cloned =
          design.cloneInst(inst, prop.clone_moved_sinks, prop.target_loc, "eco_clone");
      if (cloned == ieco::kInvalidId) return out;
      const ieco::MasterId om =
          (prop.clone_orig_master != ieco::kInvalidId) ? prop.clone_orig_master
                                                       : prop.clone_pair_master;
      if (om != ieco::kInvalidId && om != orig_m) {
        if (!design.replaceMaster(inst, om)) return out;
      }
      if (prop.clone_pair_master != ieco::kInvalidId && prop.clone_pair_master != orig_m) {
        if (!design.replaceMaster(cloned, prop.clone_pair_master)) return out;
      }
      std::vector<ieco::NetId> extra_nets = local_nets;
      for (ieco::PinId p : design.instPins(cloned)) {
        if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kOutput) continue;
        const ieco::NetId cn = design.pinNet(p);
        if (cn != ieco::kInvalidId && cn != prop.primary_net) {
          trial.trackCreatedNet(cn);
          extra_nets.push_back(cn);
        }
      }
      if (eval.abacus()) {
        if (om != ieco::kInvalidId && om != orig_m && design.masterSize(om).w != orig_w) {
          eval.abacus()->resizeCell(inst, design.masterSize(om).w);
        }
        eval.abacus()->insertCell(cloned, prop.target_loc.x, prop.target_loc.y);
        if (!trial.flushAbacusMoves()) return out;
        if (trial.maxAbacusDisplacementDbu() > max_clone_nb_disp) return out;
      }
      const auto after = trial.evaluateTrial(watched, extra_nets);
      const bool drv_ratio_ok =
          !opts.use_gr_routes ||
          (after.worst_slew_ratio <= std::max(eval_base.worst_slew_ratio + 0.03f, 0.96f) &&
           after.worst_cap_ratio <= std::max(eval_base.worst_cap_ratio + 0.03f, 0.97f));
      if (!drv_ratio_ok || !passesHoldAndDrvGuard(eval_base, after, opts)) return out;
      const float wns_g = after.global_wns - eval_base.global_wns;
      const float cone_g = after.cone_worst_slack - eval_base.cone_worst_slack;
      const bool drv_win = (after.totalLocalDrv() < eval_base.totalLocalDrv());
      if (wns_g < -opts.wns_tolerance_s ||
          !(wns_g > opts.min_gain_s || cone_g > opts.min_gain_s || drv_win)) {
        return out;
      }
      trial.commit();
      out.committed = true;
      out.wns_gain_s = wns_g;
      out.tns_gain_s = after.global_tns - eval_base.global_tns;
      out.cone_slack_gain_s = cone_g;
      out.chosen_master = prop.clone_pair_master;
      out.area_delta_um2 = prop.area_delta_um2;
      out.leak_delta_w = prop.leak_delta_w;
      out.total_disp_um = static_cast<double>(trial.totalAbacusDisplacementDbu()) / dbu;
      out.roi = prop.roi;
      out.is_tier0 = prop.is_tier0;
      return out;
    }
    case StructuralProposalKind::kGateMove: {
      const ieco::InstId inst = prop.primary_inst;
      if (inst == ieco::kInvalidId || !design.isInstAlive(inst) || design.isInstProtected(inst)) {
        return out;
      }
      std::vector<ieco::PinId> watched;
      std::vector<ieco::NetId> local_nets;
      collectIncidentPinsAndNets(design, inst, watched, local_nets);
      const auto base = eval.measureCone(watched, local_nets);
      const int64_t max_nb_disp = row_h * (rv != nullptr ? 8 : 14);
      analysis::LocalConeEvaluator::TrialScope trial(eval, {&inst, 1}, local_nets);
      if (eval.abacus()) {
        eval.abacus()->moveCell(inst, prop.target_loc.x, prop.target_loc.y);
        if (!trial.flushAbacusMoves()) return out;
        if (trial.maxAbacusDisplacementDbu() > max_nb_disp) return out;
      } else {
        if (!design.moveInst(inst, prop.target_loc, design.instOrient(inst))) return out;
      }
      const auto after = trial.evaluateTrial(watched, local_nets);
      if (!passesHoldAndDrvGuard(base, after, opts)) return out;
      const float wns_g = after.global_wns - base.global_wns;
      const float cone_g = after.cone_worst_slack - base.cone_worst_slack;
      const float min_mv_gain =
          std::max(opts.min_gain_s, (opts.use_gr_routes && rv != nullptr)
                                        ? (opts.search.ops ? 3e-12f : 8e-12f)
                                        : 1e-12f);
      if (wns_g < -opts.wns_tolerance_s || !(wns_g > min_mv_gain || cone_g > min_mv_gain)) {
        return out;
      }
      trial.commit();
      out.committed = true;
      out.wns_gain_s = wns_g;
      out.tns_gain_s = after.global_tns - base.global_tns;
      out.cone_slack_gain_s = cone_g;
      out.total_disp_um =
          eval.abacus() ? (static_cast<double>(trial.totalAbacusDisplacementDbu()) / dbu)
                        : prop.total_disp_um;
      out.roi = prop.roi;
      out.is_tier0 = true;
      return out;
    }
    case StructuralProposalKind::kVgRebuffer:
    case StructuralProposalKind::kLoadIsolation:
    case StructuralProposalKind::kInverterPair: {
      const ieco::NetId net = prop.primary_net;
      if (net == ieco::kInvalidId || !design.isNetAlive(net) || prop.vg_plan.nodes.empty()) {
        return out;
      }
      const ieco::PinId dp = design.netDriverPin(net);
      if (dp == ieco::kInvalidId || timing.isClockPin(dp)) return out;
      const ieco::InstId di = design.pinIsIoPort(dp) ? ieco::kInvalidId : design.pinInst(dp);
      // Revalidate live serial repeater depth before replay so stale queued proposals from
      // earlier in the wave cannot stack 3+ repeaters behind newly committed edits!
      const bool resize = prop.vg_driver_master != ieco::kInvalidId;
      if (resize && prop.kind != StructuralProposalKind::kVgRebuffer) return out;
      if (prop.kind == StructuralProposalKind::kVgRebuffer &&
          (opts.vg_joint || prop.vg_driver_pin != ieco::kInvalidId || resize)) {
        if (!opts.vg_joint || opts.zero_displacement_only || dp != prop.vg_driver_pin ||
            di == ieco::kInvalidId || !design.isInstAlive(di) || di != prop.primary_inst ||
            design.isInstProtected(di) || design.instMaster(di) != prop.vg_original_master ||
            design.isClockNet(net) || timing.isClockNet(net) || design.isDontTouchNet(net) ||
            prop.vg_plan.net != net || prop.vg_plan.driver_replacement ||
            vgNetPins(design, net) != prop.vg_original_pins) return out;
        if (resize && (prop.vg_unload_output ||
                       (prop.branch_split && !opts.search.branch_drivers) ||
                       !validVgResize(design, timing, di, net, prop.vg_driver_master,
                                      prop.branch_split))) return out;
        for (const auto& node : prop.vg_plan.nodes) {
          if (node.master >= design.numMasters() || design.isDontUseMaster(node.master) ||
              (!timing.isMasterBuffer(node.master) && !timing.isMasterInverter(node.master))) return out;
          for (auto pin : node.loads) {
            if (!design.isPinAlive(pin) || pin == dp || design.pinNet(pin) != net) return out;
          }
        }
      }
      if (prop.kind == StructuralProposalKind::kInverterPair) {
        if (di == ieco::kInvalidId || !design.isInstAlive(di)) return out;
        const ieco::MasterId dmid = design.instMaster(di);
        if (timing.isMasterBuffer(dmid) || timing.isMasterInverter(dmid)) return out;
        const auto cur_pins = design.netPins(net);
        const size_t cur_fo = cur_pins.size() > 0 ? (cur_pins.size() - 1u) : 0u;
        float worst_slk = std::numeric_limits<float>::infinity();
        for (ieco::PinId p : cur_pins) {
          if (p == dp || !design.isPinAlive(p) || design.pinIsIoPort(p)) continue;
          const float sl = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
          if (std::isfinite(sl)) worst_slk = std::min(worst_slk, sl);
        }
        const float band_s =
            std::isfinite(worst_slk)
                ? (worst_slk + std::max(2.0f * std::max(scale.d_fo4, 20e-12f), 80e-12f))
                : std::numeric_limits<float>::infinity();
        for (ieco::PinId p : cur_pins) {
          if (p == dp || !design.isPinAlive(p) || design.pinIsIoPort(p)) continue;
          const float sl = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
          const bool is_crit_or_sole =
              (cur_fo <= 1u) || !std::isfinite(band_s) || (std::isfinite(sl) && sl <= band_s);
          if (is_crit_or_sole && downstreamRepeaterDepth(design, timing, p, 1u) >= 1u) {
            return out;
          }
        }
      } else if (prop.kind == StructuralProposalKind::kLoadIsolation) {
        if (prop.logic_isolation) {
          // Reject stale plans, including a partial replay after another
          // edit changed the driver or the set of sinks.
          if (!opts.allow_logic_isolation || opts.zero_displacement_only ||
              prop.primary_inst != di || !canIsolateLogicOutput(design, timing, di, net) ||
              prop.vg_plan.net != net || prop.vg_plan.nodes.size() != 1) return out;
          const auto& node = prop.vg_plan.nodes.front();
          if (!node.children.empty() || !timing.isMasterBuffer(node.master) ||
              node.loads.size() < 2 || node.loads.size() + 1 != design.netPins(net).size()) {
            return out;
          }
          std::unordered_set<ieco::PinId> seen;
          for (auto load : node.loads) {
            if (!movableIsolationLoad(design, timing, load) || design.pinNet(load) != net ||
                !seen.insert(load).second) return out;
          }
        }
        if (di != ieco::kInvalidId && design.isInstAlive(di) &&
            upstreamRepeaterDepth(design, timing, di, 2u) >= 2u) {
          return out;
        }
      } else if (prop.kind == StructuralProposalKind::kVgRebuffer) {
        if (prop.vg_unload_output || !prop.vg_siblings.empty()) {
          if (!opts.vg_output_arcs || di != prop.primary_inst || prop.vg_siblings.empty() ||
              coupledOutputs(design, timing, di, dp) != prop.vg_siblings) return out;
          if (prop.vg_unload_output &&
              (!rv || !opts.use_gr_routes || opts.zero_displacement_only ||
               prop.vg_driver_master != ieco::kInvalidId ||
               !validOutputUnloading(design, timing, scale, di, net, prop.vg_plan))) return out;
        }
        const float max_cap = timing.pinMaxCapLimit(dp);
        const float ncap = timing.netTotalCap(net, ieco::CornerMode::kLate);
        const bool has_cap_drv = std::isfinite(max_cap) && max_cap > 0.0f && ncap > max_cap;
        const uint32_t up_d =
            (di != ieco::kInvalidId && design.isInstAlive(di))
                ? upstreamRepeaterDepth(design, timing, di)
                : 0u;
        std::vector<uint32_t> node_depths;
        const uint32_t plan_d = computeBufferTreePlanDepth(prop.vg_plan, &node_depths);
        const auto cur_pins = design.netPins(net);
        const size_t cur_fo = cur_pins.size() > 0 ? (cur_pins.size() - 1u) : 0u;
        float worst_slk = std::numeric_limits<float>::infinity();
        for (ieco::PinId p : cur_pins) {
          if (p == dp || !design.isPinAlive(p)) continue;
          const float sl = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
          if (std::isfinite(sl)) worst_slk = std::min(worst_slk, sl);
        }
        const float band_s =
            std::isfinite(worst_slk)
                ? (worst_slk + std::max(2.0f * std::max(scale.d_fo4, 20e-12f), 80e-12f))
                : std::numeric_limits<float>::infinity();
        uint32_t max_tot = up_d + plan_d;
        for (size_t i = 0; i < prop.vg_plan.nodes.size(); ++i) {
          for (ieco::PinId lp : prop.vg_plan.nodes[i].loads) {
            if (!design.isPinAlive(lp)) continue;
            const float sl = timing.pinWorstSlack(lp, ieco::CornerMode::kLate);
            if (cur_fo <= 4u || !std::isfinite(band_s) || (std::isfinite(sl) && sl <= band_s)) {
              max_tot = std::max(
                  max_tot, up_d + node_depths[i] + downstreamRepeaterDepth(design, timing, lp, 4u, band_s));
            }
          }
        }
        if (prop.branch_split) {
          if (!opts.allow_branch_split || !opts.use_gr_routes || !rv ||
              di != prop.primary_inst || di == ieco::kInvalidId || !design.isInstAlive(di) ||
              design.isInstProtected(di) || design.isClockNet(net) || timing.isClockNet(net) ||
              design.isDontTouchNet(net) ||
              !validSplitTree(design, timing, prop.vg_plan, cur_fo, max_tot,
                              opts.vg_joint && opts.search.branches)) {
            return out;
          }
          const auto driver = design.instMaster(di);
          if (!timing.isMasterBuffer(driver) && !timing.isMasterInverter(driver)) return out;
        } else if (plan_d > 2u || max_tot > (has_cap_drv ? 3u : 2u)) {
          return out;
        }
      }
      std::vector<ieco::InstId> seeds;
      if (di != ieco::kInvalidId && design.isInstAlive(di)) seeds.push_back(di);
      std::vector<ieco::PinId> watched;
      std::vector<ieco::NetId> local_nets;
      if (resize) {
        collectIncidentPinsAndNets(design, di, watched, local_nets);
        std::erase(watched, dp);
        if (local_nets != prop.touched_nets) return out;
      } else {
        local_nets.push_back(net);
        for (ieco::PinId p : design.netPins(net)) {
          if (p != dp) watched.push_back(p);
        }
        watched.insert(watched.end(), prop.vg_siblings.begin(), prop.vg_siblings.end());
      }
      const bool full_trial = opts.full_incremental_buffer_trial && rv == nullptr;
      const auto base = full_trial ? eval.measureAuthoritativeBaseline(watched, local_nets)
                                   : eval.measureCone(watched, local_nets);
      if (full_trial && !validBufferTrial(base, opts)) return out;
      const auto eval_base = (opts.use_gr_routes && rv != nullptr)
                                 ? vgReference(eval, seeds, watched, local_nets, net, resize)
                                 : base;
      std::optional<analysis::LocalConeMetrics> resize_only;
      if (resize) {
        resize_only = measureVgResizeOnly(eval, di, net, prop.vg_driver_master, watched, local_nets);
        if (!resize_only) return out;
      }

      analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, local_nets);
      if (resize) {
        if (!design.replaceMaster(di, prop.vg_driver_master)) return out;
        if (eval.abacus()) {
          eval.abacus()->resizeCell(di, design.masterSize(prop.vg_driver_master).w);
        }
      }
      ieco::BufferInsertionOptions bio;
      if (prop.kind == StructuralProposalKind::kLoadIsolation) {
        bio.buffer_name_prefix = "iso_buf";
        bio.net_name_prefix = "iso_net";
      } else if (prop.kind == StructuralProposalKind::kInverterPair) {
        bio.buffer_name_prefix = "inv2_buf";
        bio.net_name_prefix = "inv2_net";
      } else {
        bio.buffer_name_prefix = "vg_buf";
        bio.net_name_prefix = "vg_net";
      }
      const auto edits = design.applyBufferTree(prop.vg_plan, bio);
      if (!edits.ok || edits.insertions.empty()) return out;
      std::vector<ieco::NetId> created_nets;
      for (const auto& ins : edits.insertions) {
        if (ins.output_net != ieco::kInvalidId) {
          trial.trackCreatedNet(ins.output_net);
          created_nets.push_back(ins.output_net);
        }
        if (eval.abacus() && ins.buffer != ieco::kInvalidId) {
          const auto loc = design.instLocation(ins.buffer);
          eval.abacus()->insertCell(ins.buffer, loc.x, loc.y);
        }
      }
      if (eval.abacus() && !trial.flushAbacusMoves()) return out;
      const auto after = full_trial ? trial.evaluateFullIncremental(watched, created_nets)
                                    : trial.evaluateTrial(watched, created_nets);
      if (resize_only && !betterThanResizeOnly(*resize_only, after, opts)) return out;
      if (full_trial && !validBufferTrial(after, opts)) return out;
      if (!std::isfinite(after.cone_worst_slack) && std::isfinite(eval_base.cone_worst_slack)) {
        return out;
      }
      const bool drv_ratio_ok =
          !opts.use_gr_routes ||
          (after.worst_slew_ratio <= std::max(eval_base.worst_slew_ratio + 0.03f, 0.96f) &&
           after.worst_cap_ratio <= std::max(eval_base.worst_cap_ratio + 0.03f, 0.97f));
      if (!drv_ratio_ok || !passesHoldAndDrvGuard(eval_base, after, opts)) return out;
      const float wns_g = after.global_wns - eval_base.global_wns;
      const float cone_g = after.cone_worst_slack - eval_base.cone_worst_slack;
      const uint32_t n_ins = static_cast<uint32_t>(edits.insertions.size());
      const float min_buf_gain =
          std::max(opts.min_gain_s,
                   std::max(3e-12f, 0.04f * scale.d_fo4) * static_cast<float>(n_ins));
      const bool drv_cleared =
          (after.totalLocalDrv() < eval_base.totalLocalDrv()) ||
          (base.totalLocalDrv() > 0 && after.totalLocalDrv() < base.totalLocalDrv() &&
           after.worst_slew_ratio <= 0.90f && after.worst_cap_ratio <= 0.90f);
      const bool strong_timing_win =
          (cone_g > min_buf_gain || wns_g > min_buf_gain) && cone_g >= -opts.wns_tolerance_s;
      if (resize || prop.branch_split || prop.logic_isolation || !prop.vg_siblings.empty()) {
        if (!detail::branchSplitImprovesSetup(cone_g, wns_g, after.global_tns - eval_base.global_tns,
                                              min_buf_gain, opts.wns_tolerance_s)) {
          return out;
        }
      } else if (wns_g < -opts.wns_tolerance_s || !(strong_timing_win || drv_cleared)) {
        return out;
      }
      trial.commit();
      out.committed = true;
      out.wns_gain_s = wns_g;
      out.tns_gain_s = after.global_tns - eval_base.global_tns;
      out.cone_slack_gain_s = cone_g;
      out.inserted_buffers = n_ins;
      out.area_delta_um2 = prop.area_delta_um2;
      out.leak_delta_w = prop.leak_delta_w;
      out.total_disp_um = static_cast<double>(trial.totalAbacusDisplacementDbu()) / dbu;
      out.roi = prop.roi;
      out.is_tier0 = prop.is_tier0;
      return out;
    }
  }
  return out;
}

namespace {

int64_t batchNetHpwlDbu(const ieco::DesignView& dv, ieco::NetId nid) {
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

uint32_t applyLogicRestructureBatchImpl(std::span<const PendingLogicRestructure> batch,
                                        analysis::LocalConeEvaluator& eval,
                                        const SetupOpOptions& opts,
                                        const CellCandidates& candidates,
                                        uint32_t& top_split_budget,
                                        uint32_t top_pinpoint_retries,
                                        std::vector<bool>* committed_flags_out);

uint32_t applyLogicRestructureBatch(std::span<const PendingLogicRestructure> batch,
                                    analysis::LocalConeEvaluator& eval, const SetupOpOptions& opts,
                                    const CellCandidates& candidates,
                                    std::vector<bool>* committed_flags_out) {
  uint32_t split_budget = 2u;
  return applyLogicRestructureBatchImpl(batch, eval, opts, candidates, split_budget,
                                        /*top_pinpoint_retries=*/1u, committed_flags_out);
}

uint32_t applyLogicRestructureBatchImpl(std::span<const PendingLogicRestructure> batch,
                                        analysis::LocalConeEvaluator& eval,
                                        const SetupOpOptions& opts,
                                        const CellCandidates& candidates,
                                        uint32_t& top_split_budget,
                                        uint32_t top_pinpoint_retries,
                                        std::vector<bool>* committed_flags_out) {
  if (committed_flags_out) committed_flags_out->assign(batch.size(), false);
  if (batch.empty()) return 0u;

  auto& design = eval.design();
  auto& timing = eval.timing();
  auto& rv = eval.routing();
  auto* abacus =
      (!opts.zero_displacement_only && eval.abacus() && eval.abacus()->active()) ? eval.abacus()
                                                                                : nullptr;

  std::function<uint32_t(size_t, size_t, uint32_t&, uint32_t)> applyRange =
      [&](size_t start, size_t len, uint32_t& split_budget, uint32_t pinpoint_retries) -> uint32_t {
    if (len == 0u) return 0u;
    if (len == 1u) {
      const auto& e = batch[start];
      const auto lr = tryLogicRestructure(e.prev_inst, e.inst, eval, candidates, opts);
      if (lr.committed) {
        if (committed_flags_out) (*committed_flags_out)[start] = true;
        return 1u;
      }
      return 0u;
    }

    const auto before_m = timing.globalMetrics();
    const float eff_wns_floor =
        before_m.setup_wns - std::min(std::max(opts.wns_tolerance_s, 0.5e-12f), 0.5e-12f);
    const float hold_floor = std::min(before_m.hold_wns, opts.hold_margin_s) - 1.5e-12f;
    const int64_t row_h = std::max<int64_t>(1, design.rowHeightDbu());
    const int64_t max_disp_dbu = row_h * ((opts.use_gr_routes && rv.isAttached()) ? 3 : 6);
    const int64_t max_nb_disp_dbu = row_h * (rv.isAttached() ? 10 : 16);
    const int64_t small_disp_thresh = static_cast<int64_t>(std::max(1, design.siteWidthDbu())) * 2;
    const bool post_gr = opts.use_gr_routes && rv.isAttached();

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
      orig_hpwls.emplace(nid, batchNetHpwlDbu(design, nid));
      for (ieco::PinId p : design.netPins(nid)) {
        if (design.isPinAlive(p)) orig_pin_locs.try_emplace(p, design.pinLocation(p));
      }
    };
    auto snapshotInstNets = [&](ieco::InstId iid) {
      if (iid == ieco::kInvalidId || !design.isInstAlive(iid)) return;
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

    WaveDrvTracker drv_tracker;
    for (size_t k = 0; k < len; ++k) {
      const auto& e = batch[start + k];
      if (e.prev_inst != ieco::kInvalidId && design.isInstAlive(e.prev_inst)) {
        drv_tracker.captureInstConeBaseline(design, timing, e.prev_inst, true);
        snapshotInstNets(e.prev_inst);
      }
      if (e.inst != ieco::kInvalidId && design.isInstAlive(e.inst)) {
        drv_tracker.captureInstConeBaseline(design, timing, e.inst, true);
        snapshotInstNets(e.inst);
      }
      for (ieco::NetId wn : e.write_nets) {
        if (wn != ieco::kInvalidId && design.isNetAlive(wn)) {
          drv_tracker.captureNetBaseline(design, timing, wn);
          snapshotNetOnce(wn);
        }
      }
    }

    std::unordered_set<ieco::NetId> struct_nets;
    std::unordered_set<ieco::NetId> gr_headroom_nets;
    std::unordered_set<ieco::NetId> candidate_moved_nets;
    std::vector<size_t> applied_indices;
    applied_indices.reserve(len);

    bool batch_ok = false;
    bool grew_slots = false;
    std::unordered_set<size_t> pinpoint_drop;
    std::unordered_set<size_t> sole_drop;
    bool try_pinpoint = false;
    const size_t orig_inst_slots = design.numInstSlots();
    const size_t orig_net_slots = design.numNetSlots();
    const size_t orig_pin_slots = design.numPinSlots();
    {
      ieco::EcoTransaction batch_tx(design);
      if (abacus) abacus->beginTx();

      for (size_t k = 0; k < len; ++k) {
        const size_t idx = start + k;
        const auto& e = batch[idx];
        if (e.prev_inst == ieco::kInvalidId || e.inst == ieco::kInvalidId ||
            !design.isInstAlive(e.prev_inst) || !design.isInstAlive(e.inst) ||
            design.isInstProtected(e.prev_inst) || design.isInstProtected(e.inst)) {
          continue;
        }
        std::vector<ieco::NetId> item_nets = e.write_nets;
        for (ieco::NetId n : item_nets) snapshotNetOnce(n);

        ieco::EcoTransaction item_tx(design);
        if (abacus) abacus->beginTx();
        bool ok = false;
        bool check_headroom = false;
        std::vector<ieco::InstId> moved;

        if (e.kind == LogicRestructureKind::kInvPairBypass) {
          ok = design.removeBuffer(e.inst) && design.removeBuffer(e.prev_inst);
          if (ok && abacus) {
            abacus->removeCell(e.inst);
            abacus->removeCell(e.prev_inst);
          }
          check_headroom = true;
        } else if (e.kind == LogicRestructureKind::kGateInvFusion) {
          const auto cur_sz = design.masterSize(design.instMaster(e.prev_inst));
          const auto nsz = design.masterSize(e.fused_master);
          const auto orig_loc = design.instLocation(e.prev_inst);
          ok = applyGateInvFusionMutation(design, e.prev_inst, e.inst, e.fused_master, e.pin_map);
          if (ok && abacus) {
            abacus->removeCell(e.inst);
            if (!opts.zero_displacement_only && nsz.w != cur_sz.w) {
              abacus->resizeCell(e.prev_inst, nsz.w);
              const auto pend = abacus->pendingInsts();
              std::unordered_map<ieco::InstId, ieco::PointDbu> pre_locs;
              for (ieco::InstId pi : pend) {
                if (design.isInstAlive(pi)) {
                  pre_locs.emplace(pi, design.instLocation(pi));
                  snapshotInstNets(pi);
                }
              }
              abacus->applyPendingToDb(&moved);
              int64_t max_disp = 0;
              for (ieco::InstId mi : moved) {
                snapshotInstNets(mi);
                auto pit = pre_locs.find(mi);
                if (pit != pre_locs.end() && design.isInstAlive(mi)) {
                  const auto nl = design.instLocation(mi);
                  max_disp = std::max(max_disp,
                                      static_cast<int64_t>(std::abs(nl.x - pit->second.x)) +
                                          static_cast<int64_t>(std::abs(nl.y - pit->second.y)));
                }
              }
              const auto self_nl = design.instLocation(e.prev_inst);
              const int64_t self_d =
                  static_cast<int64_t>(std::abs(self_nl.x - orig_loc.x)) +
                  static_cast<int64_t>(std::abs(self_nl.y - orig_loc.y));
              if (!abacus->verifyTouchedSubrows() || self_d > max_disp_dbu ||
                  max_disp > max_nb_disp_dbu) {
                ok = false;
              }
            }
          }
          check_headroom = true;
        } else if (e.kind == LogicRestructureKind::kAssocPinPush) {
          if (e.pin_late != ieco::kInvalidId && e.pin_early != ieco::kInvalidId &&
              design.isPinAlive(e.pin_late) && design.isPinAlive(e.pin_early)) {
            const ieco::NetId net_late = design.pinNet(e.pin_late);
            const ieco::NetId net_early = design.pinNet(e.pin_early);
            if (net_late != ieco::kInvalidId && net_early != ieco::kInvalidId &&
                net_late != net_early && design.isNetAlive(net_late) &&
                design.isNetAlive(net_early)) {
              snapshotNetOnce(net_late);
              snapshotNetOnce(net_early);
              ok = design.disconnectPin(e.pin_late) && design.disconnectPin(e.pin_early) &&
                   design.connectPin(e.pin_late, net_early) &&
                   design.connectPin(e.pin_early, net_late);
            }
          }
        }

        if (ok) {
          item_tx.commit();
          if (abacus) abacus->commitTx();
          const size_t edit_idx = applied_indices.size();
          for (ieco::NetId n : item_nets) {
            struct_nets.insert(n);
            if (check_headroom) gr_headroom_nets.insert(n);
            if (design.isNetAlive(n)) drv_tracker.bindNetToEdit(design, timing, n, edit_idx, true);
          }
          if (design.isInstAlive(e.prev_inst)) {
            drv_tracker.bindInstConeToEdit(design, timing, e.prev_inst, edit_idx, true);
          }
          if (design.isInstAlive(e.inst)) {
            drv_tracker.bindInstConeToEdit(design, timing, e.inst, edit_idx, true);
          }
          for (ieco::InstId mi : moved) {
            if (!design.isInstAlive(mi)) continue;
            if (mi != e.prev_inst && mi != e.inst) {
              drv_tracker.bindInstConeToEdit(design, timing, mi, edit_idx, false);
            }
            for (ieco::PinId p : design.instPins(mi)) {
              const ieco::NetId nid = design.pinNet(p);
              if (nid != ieco::kInvalidId && design.isNetAlive(nid) && !design.isClockNet(nid) &&
                  !timing.isClockNet(nid) &&
                  (design.pinDir(p) == ieco::PinDir::kOutput || design.netPins(nid).size() <= 128)) {
                candidate_moved_nets.insert(nid);
              }
            }
          }
          applied_indices.push_back(idx);
        } else {
          if (abacus) abacus->rollbackTx();
          item_tx.rollback();
        }
      }

      if (!applied_indices.empty()) {
        std::vector<ieco::NetId> refresh_nets;
        for (ieco::NetId nid : struct_nets) {
          if (!design.isNetAlive(nid)) {
            timing.markDirtyNet(nid);
            continue;
          }
          if (!design.isClockNet(nid) && !timing.isClockNet(nid)) {
            refresh_nets.push_back(nid);
          }
        }
        std::vector<std::pair<ieco::PinId, int64_t>> moved_pin_disps;
        for (ieco::NetId nid : candidate_moved_nets) {
          if (struct_nets.count(nid) > 0 || !design.isNetAlive(nid) || design.isClockNet(nid) ||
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
            const int64_t d = static_cast<int64_t>(std::abs(cl.x - oit->second.x)) +
                              static_cast<int64_t>(std::abs(cl.y - oit->second.y));
            if (d > 0) {
              moved_pin_disps.emplace_back(p, d);
              max_pin_disp = std::max(max_pin_disp, d);
            }
          }
          if (max_pin_disp > small_disp_thresh) {
            if (rv.isAttached() && !rv.isUsingExactEgr()) {
              auto sit = orig_rcs.find(nid);
              auto hit = orig_hpwls.find(nid);
              const int64_t ohpwl = (hit != orig_hpwls.end()) ? hit->second : 0;
              const int64_t chpwl = batchNetHpwlDbu(design, nid);
              if (sit != orig_rcs.end() &&
                  eval.parasitics().applyIncrementalDisplacementRc(nid, sit->second, ohpwl, chpwl,
                                                                   moved_pin_disps)) {
                timing.markDirtyNet(nid);
              } else {
                refresh_nets.push_back(nid);
              }
            } else {
              refresh_nets.push_back(nid);
            }
          }
        }
        if (!refresh_nets.empty()) {
          eval.refreshLocalNets(refresh_nets, /*update_timing=*/false);
        }
        for (size_t idx : applied_indices) {
          const auto& e = batch[idx];
          if (design.isInstAlive(e.prev_inst)) timing.markDirtyInst(e.prev_inst);
          if (design.isInstAlive(e.inst)) timing.markDirtyInst(e.inst);
        }
        timing.updateIncremental();

        const auto after_m = timing.globalMetrics();
        const bool wns_ok = after_m.setup_wns >= eff_wns_floor;
        const bool hold_ok = !opts.check_hold || after_m.hold_wns >= hold_floor;
        const bool tns_ok = after_m.setup_tns >= before_m.setup_tns - 5e-12f;
        const auto drv_culprits = drv_tracker.analyzeCulprits(design, timing);
        bool post_gr_headroom_ok = true;
        if (post_gr) {
          for (ieco::NetId nid : gr_headroom_nets) {
            if (!design.isNetAlive(nid)) continue;
            const auto ns = measureNetDrv(design, timing, nid);
            if (ns.worst_slew_ratio > 0.88f || ns.worst_cap_ratio > 0.88f) {
              post_gr_headroom_ok = false;
              break;
            }
          }
        }

        if (wns_ok && tns_ok && hold_ok && drv_culprits.culprits.empty() && post_gr_headroom_ok) {
          if (rv.isAttached()) {
            for (ieco::NetId nid : batch_tx.affectedNets()) rv.markDirtyNet(nid);
            for (ieco::NetId nid : struct_nets) rv.markDirtyNet(nid);
          }
          if (abacus) abacus->commitTx();
          batch_tx.commit();
          batch_ok = true;
        } else {
          for (size_t c_edit : drv_culprits.sole_culprits) {
            if (c_edit < applied_indices.size()) sole_drop.insert(applied_indices[c_edit]);
          }
          if (wns_ok && tns_ok && hold_ok && post_gr_headroom_ok &&
              !drv_culprits.culprits.empty() && drv_culprits.culprits.size() < applied_indices.size() &&
              pinpoint_retries > 0u) {
            for (size_t c_edit : drv_culprits.culprits) {
              if (c_edit < applied_indices.size()) pinpoint_drop.insert(applied_indices[c_edit]);
            }
            try_pinpoint = !pinpoint_drop.empty();
          }
        }
      }

      if (!batch_ok) {
        grew_slots = (design.numInstSlots() > orig_inst_slots) ||
                     (design.numNetSlots() > orig_net_slots) ||
                     (design.numPinSlots() > orig_pin_slots);
        if (abacus) abacus->rollbackTx();
        batch_tx.rollback();
        for (const auto& [nid, snap] : orig_rcs) {
          if (design.isNetAlive(nid)) {
            eval.parasitics().restoreNetRc(snap);
            timing.markDirtyNet(nid);
          }
        }
      }
    }

    if (batch_ok) {
      for (size_t idx : applied_indices) {
        if (committed_flags_out) (*committed_flags_out)[idx] = true;
      }
      return static_cast<uint32_t>(applied_indices.size());
    }

    if (grew_slots) timing.reconcileReclaimedSlots();
    timing.updateIncremental();

    if (try_pinpoint) {
      std::vector<PendingLogicRestructure> clean_batch;
      std::vector<size_t> clean_map;
      clean_batch.reserve(len - pinpoint_drop.size());
      clean_map.reserve(len - pinpoint_drop.size());
      for (size_t k = 0; k < len; ++k) {
        const size_t orig_idx = start + k;
        if (pinpoint_drop.count(orig_idx) == 0) {
          clean_batch.push_back(batch[orig_idx]);
          clean_map.push_back(orig_idx);
        }
      }
      if (clean_batch.empty()) return 0u;
      std::vector<bool> clean_flags;
      const uint32_t committed = applyLogicRestructureBatchImpl(
          clean_batch, eval, opts, candidates, split_budget,
          (pinpoint_retries > 0u) ? (pinpoint_retries - 1u) : 0u, &clean_flags);
      if (committed_flags_out) {
        for (size_t si = 0; si < clean_map.size(); ++si) {
          if (clean_flags[si]) (*committed_flags_out)[clean_map[si]] = true;
        }
      }
      return committed;
    }

    if (sole_drop.size() >= applied_indices.size() && !applied_indices.empty()) return 0u;
    if (len <= 1u || split_budget == 0u) return 0u;
    --split_budget;
    const size_t mid = len / 2u;
    uint32_t left_budget = split_budget / 2u;
    uint32_t right_budget = split_budget - left_budget;
    const uint32_t left_committed = applyRange(start, mid, left_budget, 0u);
    right_budget += left_budget;
    const uint32_t right_committed = applyRange(start + mid, len - mid, right_budget, 0u);
    split_budget = right_budget;
    return left_committed + right_committed;
  };

  return applyRange(0u, batch.size(), top_split_budget, top_pinpoint_retries);
}

uint32_t applyUnbufferBatchImpl(std::span<const PendingUnbufferEdit> batch,
                                analysis::LocalConeEvaluator& eval, const SetupOpOptions& opts,
                                const CellCandidates* candidates, uint32_t& top_split_budget,
                                uint32_t top_pinpoint_retries,
                                std::vector<bool>* committed_flags_out);

uint32_t applyUnbufferBatch(std::span<const PendingUnbufferEdit> batch,
                            analysis::LocalConeEvaluator& eval, const SetupOpOptions& opts,
                            const CellCandidates* candidates,
                            std::vector<bool>* committed_flags_out) {
  uint32_t split_budget = 2u;
  return applyUnbufferBatchImpl(batch, eval, opts, candidates, split_budget,
                                /*top_pinpoint_retries=*/1u, committed_flags_out);
}

uint32_t applyUnbufferBatchImpl(std::span<const PendingUnbufferEdit> batch,
                                analysis::LocalConeEvaluator& eval, const SetupOpOptions& opts,
                                const CellCandidates* candidates, uint32_t& top_split_budget,
                                uint32_t top_pinpoint_retries,
                                std::vector<bool>* committed_flags_out) {
  if (committed_flags_out) committed_flags_out->assign(batch.size(), false);
  if (batch.empty()) return 0u;

  auto& design = eval.design();
  auto& timing = eval.timing();
  auto& rv = eval.routing();
  auto* abacus =
      (!opts.zero_displacement_only && eval.abacus() && eval.abacus()->active()) ? eval.abacus()
                                                                                : nullptr;

  std::function<uint32_t(size_t, size_t, uint32_t&, uint32_t)> applyRange =
      [&](size_t start, size_t len, uint32_t& split_budget, uint32_t pinpoint_retries) -> uint32_t {
    if (len == 0u) return 0u;
    if (len == 1u) {
      SetupOpOptions single_opts = opts;
      single_opts.dry_run = false;
      const auto ub = tryUnbufferInst(batch[start].buf_inst, eval, single_opts, candidates);
      if (ub.committed) {
        if (committed_flags_out) (*committed_flags_out)[start] = true;
        return 1u;
      }
      return 0u;
    }

    const auto before_m = timing.globalMetrics();
    const float eff_wns_floor =
        before_m.setup_wns - std::min(std::max(opts.wns_tolerance_s, 0.5e-12f), 0.5e-12f);
    const float hold_floor = std::min(before_m.hold_wns, opts.hold_margin_s) - 1.5e-12f;
    const int64_t row_h = std::max<int64_t>(1, design.rowHeightDbu());
    const int64_t max_nb_disp_dbu = row_h * (rv.isAttached() ? 10 : 16);
    const int64_t small_disp_thresh = static_cast<int64_t>(std::max(1, design.siteWidthDbu())) * 2;
    const bool post_gr = opts.use_gr_routes && rv.isAttached();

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
      orig_hpwls.emplace(nid, batchNetHpwlDbu(design, nid));
      for (ieco::PinId p : design.netPins(nid)) {
        if (design.isPinAlive(p)) orig_pin_locs.try_emplace(p, design.pinLocation(p));
      }
    };
    auto snapshotInstNets = [&](ieco::InstId iid) {
      if (iid == ieco::kInvalidId || !design.isInstAlive(iid)) return;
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

    WaveDrvTracker drv_tracker;
    for (size_t k = 0; k < len; ++k) {
      const auto& e = batch[start + k];
      if (e.buf_inst != ieco::kInvalidId && design.isInstAlive(e.buf_inst)) {
        drv_tracker.captureInstConeBaseline(design, timing, e.buf_inst, true);
        snapshotInstNets(e.buf_inst);
      }
      if (e.up_drv_inst != ieco::kInvalidId && design.isInstAlive(e.up_drv_inst)) {
        drv_tracker.captureInstConeBaseline(design, timing, e.up_drv_inst, true);
        snapshotInstNets(e.up_drv_inst);
      }
    }

    std::unordered_set<ieco::NetId> struct_nets;
    std::unordered_set<ieco::NetId> candidate_moved_nets;
    std::vector<size_t> applied_indices;
    applied_indices.reserve(len);

    bool batch_ok = false;
    bool grew_slots = false;
    std::unordered_set<size_t> pinpoint_drop;
    std::unordered_set<size_t> sole_drop;
    bool try_pinpoint = false;
    const size_t orig_inst_slots = design.numInstSlots();
    const size_t orig_net_slots = design.numNetSlots();
    const size_t orig_pin_slots = design.numPinSlots();
    {
      ieco::EcoTransaction batch_tx(design);
      if (abacus) abacus->beginTx();

      for (size_t k = 0; k < len; ++k) {
        const size_t idx = start + k;
        const auto& e = batch[idx];
        if (e.buf_inst == ieco::kInvalidId || !design.isInstAlive(e.buf_inst) ||
            design.isInstProtected(e.buf_inst)) {
          continue;
        }
        std::vector<ieco::NetId> item_buf_nets;
        for (ieco::PinId p : design.instPins(e.buf_inst)) {
          if (!design.isPinAlive(p)) continue;
          const ieco::NetId n = design.pinNet(p);
          if (n != ieco::kInvalidId && design.isNetAlive(n)) {
            snapshotNetOnce(n);
            item_buf_nets.push_back(n);
          }
        }

        ieco::EcoTransaction item_tx(design);
        if (abacus) abacus->beginTx();
        bool ok = design.removeBuffer(e.buf_inst);
        if (ok && abacus) abacus->removeCell(e.buf_inst);
        std::vector<ieco::InstId> moved;
        if (ok && e.up_master != ieco::kInvalidId && e.up_drv_inst != ieco::kInvalidId &&
            design.isInstAlive(e.up_drv_inst)) {
          ok = design.replaceMaster(e.up_drv_inst, e.up_master);
          if (ok && abacus) {
            abacus->resizeCell(e.up_drv_inst, design.masterSize(e.up_master).w);
            const auto pend = abacus->pendingInsts();
            std::unordered_map<ieco::InstId, ieco::PointDbu> pre_locs;
            for (ieco::InstId pi : pend) {
              if (design.isInstAlive(pi)) {
                pre_locs.emplace(pi, design.instLocation(pi));
                snapshotInstNets(pi);
              }
            }
            abacus->applyPendingToDb(&moved);
            int64_t max_disp = 0;
            for (ieco::InstId mi : moved) {
              snapshotInstNets(mi);
              auto pit = pre_locs.find(mi);
              if (pit != pre_locs.end() && design.isInstAlive(mi)) {
                const auto nl = design.instLocation(mi);
                max_disp = std::max(max_disp,
                                    static_cast<int64_t>(std::abs(nl.x - pit->second.x)) +
                                        static_cast<int64_t>(std::abs(nl.y - pit->second.y)));
              }
            }
            if (!abacus->verifyTouchedSubrows() || max_disp > max_nb_disp_dbu) ok = false;
          }
        }
        if (ok) {
          item_tx.commit();
          if (abacus) abacus->commitTx();
          const size_t edit_idx = applied_indices.size();
          for (ieco::NetId bn : item_buf_nets) {
            struct_nets.insert(bn);
            if (design.isNetAlive(bn)) drv_tracker.bindNetToEdit(design, timing, bn, edit_idx, true);
          }
          if (e.up_drv_inst != ieco::kInvalidId && design.isInstAlive(e.up_drv_inst)) {
            drv_tracker.bindInstConeToEdit(design, timing, e.up_drv_inst, edit_idx, true);
          }
          for (ieco::InstId mi : moved) {
            if (!design.isInstAlive(mi)) continue;
            if (mi != e.up_drv_inst) {
              drv_tracker.bindInstConeToEdit(design, timing, mi, edit_idx, false);
            }
            for (ieco::PinId p : design.instPins(mi)) {
              const ieco::NetId nid = design.pinNet(p);
              if (nid != ieco::kInvalidId && design.isNetAlive(nid) && !design.isClockNet(nid) &&
                  !timing.isClockNet(nid) &&
                  (design.pinDir(p) == ieco::PinDir::kOutput || design.netPins(nid).size() <= 128)) {
                candidate_moved_nets.insert(nid);
              }
            }
          }
          applied_indices.push_back(idx);
        } else {
          if (abacus) abacus->rollbackTx();
          item_tx.rollback();
        }
      }

      if (!applied_indices.empty()) {
        std::vector<ieco::NetId> refresh_nets;
        for (ieco::NetId nid : struct_nets) {
          if (!design.isNetAlive(nid)) {
            timing.markDirtyNet(nid);
            continue;
          }
          if (!design.isClockNet(nid) && !timing.isClockNet(nid)) {
            refresh_nets.push_back(nid);
          }
        }
        std::vector<std::pair<ieco::PinId, int64_t>> moved_pin_disps;
        for (ieco::NetId nid : candidate_moved_nets) {
          if (struct_nets.count(nid) > 0 || !design.isNetAlive(nid) || design.isClockNet(nid) ||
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
            const int64_t d = static_cast<int64_t>(std::abs(cl.x - oit->second.x)) +
                              static_cast<int64_t>(std::abs(cl.y - oit->second.y));
            if (d > 0) {
              moved_pin_disps.emplace_back(p, d);
              max_pin_disp = std::max(max_pin_disp, d);
            }
          }
          if (max_pin_disp > small_disp_thresh) {
            if (rv.isAttached() && !rv.isUsingExactEgr()) {
              auto sit = orig_rcs.find(nid);
              auto hit = orig_hpwls.find(nid);
              const int64_t ohpwl = (hit != orig_hpwls.end()) ? hit->second : 0;
              const int64_t chpwl = batchNetHpwlDbu(design, nid);
              if (sit != orig_rcs.end() &&
                  eval.parasitics().applyIncrementalDisplacementRc(nid, sit->second, ohpwl, chpwl,
                                                                   moved_pin_disps)) {
                timing.markDirtyNet(nid);
              } else {
                refresh_nets.push_back(nid);
              }
            } else {
              refresh_nets.push_back(nid);
            }
          }
        }
        if (!refresh_nets.empty()) {
          eval.refreshLocalNets(refresh_nets, /*update_timing=*/false);
        }
        for (size_t idx : applied_indices) {
          const auto& e = batch[idx];
          if (e.up_drv_inst != ieco::kInvalidId && design.isInstAlive(e.up_drv_inst)) {
            timing.markDirtyInst(e.up_drv_inst);
          }
        }
        timing.updateIncremental();

        const auto after_m = timing.globalMetrics();
        const bool wns_ok = after_m.setup_wns >= eff_wns_floor;
        const bool hold_ok = !opts.check_hold || after_m.hold_wns >= hold_floor;
        // Exact per-net local DRV verification on every net touched by this batch
        // (matching applyBatchedSingleGateWaveImpl — immune to unrelated chip-wide DRV jitter).
        const auto drv_culprits = drv_tracker.analyzeCulprits(design, timing);
        bool post_gr_headroom_ok = true;
        if (post_gr) {
          for (ieco::NetId nid : struct_nets) {
            if (!design.isNetAlive(nid)) continue;
            const auto ns = measureNetDrv(design, timing, nid);
            if (ns.worst_slew_ratio > 0.88f || ns.worst_cap_ratio > 0.88f) {
              post_gr_headroom_ok = false;
              break;
            }
          }
        }
        // Every queued unbuffer already passed individual cone_g > min_gain in dry-run probe;
        // do NOT falsely reject reconvergent-branch unbuffers whose global WNS/TNS delta is 0!
        const bool tns_ok = after_m.setup_tns >= before_m.setup_tns - 5e-12f;

        if (wns_ok && tns_ok && hold_ok && drv_culprits.culprits.empty() &&
            post_gr_headroom_ok) {
          if (rv.isAttached()) {
            for (ieco::NetId nid : batch_tx.affectedNets()) rv.markDirtyNet(nid);
            for (ieco::NetId nid : struct_nets) rv.markDirtyNet(nid);
          }
          if (abacus) abacus->commitTx();
          batch_tx.commit();
          batch_ok = true;
        } else {
          for (size_t c_edit : drv_culprits.sole_culprits) {
            if (c_edit < applied_indices.size()) sole_drop.insert(applied_indices[c_edit]);
          }
          if (wns_ok && tns_ok && hold_ok && post_gr_headroom_ok &&
              !drv_culprits.culprits.empty() &&
              drv_culprits.culprits.size() < applied_indices.size() && pinpoint_retries > 0u) {
            for (size_t c_edit : drv_culprits.culprits) {
              if (c_edit < applied_indices.size()) pinpoint_drop.insert(applied_indices[c_edit]);
            }
            try_pinpoint = !pinpoint_drop.empty();
          }
        }
      }

      if (!batch_ok) {
        grew_slots = (design.numInstSlots() > orig_inst_slots) ||
                     (design.numNetSlots() > orig_net_slots) ||
                     (design.numPinSlots() > orig_pin_slots);
        if (abacus) abacus->rollbackTx();
        batch_tx.rollback();
        for (const auto& [nid, snap] : orig_rcs) {
          if (design.isNetAlive(nid)) {
            eval.parasitics().restoreNetRc(snap);
            timing.markDirtyNet(nid);
          }
        }
      }
    }

    if (batch_ok) {
      for (size_t idx : applied_indices) {
        if (committed_flags_out) (*committed_flags_out)[idx] = true;
      }
      return static_cast<uint32_t>(applied_indices.size());
    }

    if (grew_slots) timing.reconcileReclaimedSlots();
    timing.updateIncremental();
    if (try_pinpoint) {
      std::vector<PendingUnbufferEdit> clean_batch;
      std::vector<size_t> clean_map;
      clean_batch.reserve(len - pinpoint_drop.size());
      clean_map.reserve(len - pinpoint_drop.size());
      for (size_t k = 0; k < len; ++k) {
        const size_t orig_idx = start + k;
        if (pinpoint_drop.count(orig_idx) == 0) {
          clean_batch.push_back(batch[orig_idx]);
          clean_map.push_back(orig_idx);
        }
      }
      if (clean_batch.empty()) return 0u;
      std::vector<bool> clean_flags;
      const uint32_t committed = applyUnbufferBatchImpl(
          clean_batch, eval, opts, candidates, split_budget,
          (pinpoint_retries > 0u) ? (pinpoint_retries - 1u) : 0u, &clean_flags);
      if (committed_flags_out) {
        for (size_t si = 0; si < clean_map.size(); ++si) {
          if (clean_flags[si]) (*committed_flags_out)[clean_map[si]] = true;
        }
      }
      return committed;
    }
    if (sole_drop.size() >= applied_indices.size() && !applied_indices.empty()) return 0u;
    if (len <= 1u || split_budget == 0u) return 0u;
    --split_budget;
    const size_t mid = len / 2u;
    uint32_t left_budget = split_budget / 2u;
    uint32_t right_budget = split_budget - left_budget;
    const uint32_t left_committed = applyRange(start, mid, left_budget, 0u);
    right_budget += left_budget;
    const uint32_t right_committed = applyRange(start + mid, len - mid, right_budget, 0u);
    split_budget = right_budget;
    return left_committed + right_committed;
  };

  return applyRange(0u, batch.size(), top_split_budget, top_pinpoint_retries);
}

BatchedProposalResult applyStructuralProposalsBatchedImpl(
    std::span<const BatchedProposalItem> items, analysis::LocalConeEvaluator& eval,
    const analysis::TechDesignScale& scale, bool check_hold, float hold_margin_s,
    float wns_tol_s, double max_utilization, uint32_t& top_split_budget,
    uint32_t top_pinpoint_retries);

BatchedProposalResult applyStructuralProposalsBatched(
    std::span<const BatchedProposalItem> items, analysis::LocalConeEvaluator& eval,
    const analysis::TechDesignScale& scale, bool check_hold, float hold_margin_s,
    float wns_tol_s, double max_utilization) {
  uint32_t split_budget = 2u;
  return applyStructuralProposalsBatchedImpl(items, eval, scale, check_hold, hold_margin_s,
                                             wns_tol_s, max_utilization, split_budget,
                                             /*top_pinpoint_retries=*/1u);
}

BatchedProposalResult applyStructuralProposalsBatchedImpl(
    std::span<const BatchedProposalItem> items, analysis::LocalConeEvaluator& eval,
    const analysis::TechDesignScale& scale, bool check_hold, float hold_margin_s,
    float wns_tol_s, double max_utilization, uint32_t& top_split_budget,
    uint32_t top_pinpoint_retries) {
  BatchedProposalResult result;
  result.outcomes.resize(items.size());
  if (items.empty()) return result;

  auto& design = eval.design();
  auto& timing = eval.timing();
  auto& rv_ref = eval.routing();
  const ieco::RoutingView* rv = rv_ref.isAttached() ? &rv_ref : nullptr;
  auto* abacus = (eval.abacus() && eval.abacus()->active()) ? eval.abacus() : nullptr;
  const int64_t row_h = std::max<int64_t>(1, design.rowHeightDbu());
  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));
  const int64_t small_disp_thresh = static_cast<int64_t>(std::max(1, design.siteWidthDbu())) * 2;

  std::function<void(size_t, size_t, uint32_t&, uint32_t)> applyRange =
      [&](size_t start, size_t len, uint32_t& split_budget, uint32_t pinpoint_retries) {
    if (len == 0u) return;
    if (len == 1u) {
      if (items[start].prop != nullptr) {
        result.outcomes[start] =
            applyStructuralProposal(*items[start].prop, eval, scale, items[start].opts);
        if (result.outcomes[start].committed) ++result.committed_count;
      }
      return;
    }

    const auto before_m = timing.globalMetrics();
    const float eff_wns_floor =
        before_m.setup_wns - std::min(std::max(wns_tol_s, 0.5e-12f), 0.5e-12f);
    const float hold_floor = std::min(before_m.hold_wns, hold_margin_s) - 1.5e-12f;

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
      orig_hpwls.emplace(nid, batchNetHpwlDbu(design, nid));
      for (ieco::PinId p : design.netPins(nid)) {
        if (design.isPinAlive(p)) orig_pin_locs.try_emplace(p, design.pinLocation(p));
      }
    };
    auto snapshotInstNets = [&](ieco::InstId iid) {
      if (iid == ieco::kInvalidId || !design.isInstAlive(iid)) return;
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

    WaveDrvTracker drv_tracker;
    bool any_drv_win_prop = false;
    for (size_t k = 0; k < len; ++k) {
      const auto* prop = items[start + k].prop;
      if (!prop) continue;
      if (prop->drv_win) any_drv_win_prop = true;
      if (prop->primary_inst != ieco::kInvalidId && design.isInstAlive(prop->primary_inst)) {
        drv_tracker.captureInstConeBaseline(design, timing, prop->primary_inst, true);
        snapshotInstNets(prop->primary_inst);
      }
      for (ieco::InstId ti : prop->touched_insts) {
        if (ti != ieco::kInvalidId && design.isInstAlive(ti)) {
          drv_tracker.captureInstConeBaseline(design, timing, ti, true);
          snapshotInstNets(ti);
        }
      }
      if (prop->primary_net != ieco::kInvalidId && design.isNetAlive(prop->primary_net)) {
        drv_tracker.captureNetBaseline(design, timing, prop->primary_net);
        snapshotNetOnce(prop->primary_net);
      }
      for (ieco::NetId tn : prop->touched_nets) {
        if (tn != ieco::kInvalidId && design.isNetAlive(tn)) {
          drv_tracker.captureNetBaseline(design, timing, tn);
          snapshotNetOnce(tn);
        }
      }
    }

    struct AppliedRec {
      size_t idx = 0;
      uint32_t inserted_buffers = 0;
      double disp_um = 0.0;
      ieco::MasterId chosen_master = ieco::kInvalidId;
    };
    std::vector<AppliedRec> applied;
    applied.reserve(len);
    std::vector<ieco::NetId> created_nets;
    std::unordered_set<ieco::NetId> struct_nets;
    std::unordered_set<ieco::NetId> swapped_nets;
    std::unordered_set<ieco::NetId> candidate_moved_nets;
    std::vector<ieco::InstId> dirty_seed_insts;

    bool batch_ok = false;
    bool grew_slots = false;
    std::unordered_set<size_t> pinpoint_drop;
    std::unordered_set<size_t> sole_drop;
    bool try_pinpoint = false;
    const size_t orig_inst_slots = design.numInstSlots();
    const size_t orig_net_slots = design.numNetSlots();
    const size_t orig_pin_slots = design.numPinSlots();
    {
      ieco::EcoTransaction batch_tx(design);
      if (abacus) abacus->beginTx();

      auto flushItemAbacus = [&](int64_t max_disp_limit, std::vector<ieco::InstId>& moved_out,
                                 double& total_disp_um_out) -> bool {
        if (!abacus) return true;
        const auto pend = abacus->pendingInsts();
        std::unordered_map<ieco::InstId, ieco::PointDbu> pre_locs;
        pre_locs.reserve(pend.size() * 2 + 4);
        for (ieco::InstId pi : pend) {
          if (design.isInstAlive(pi)) {
            pre_locs.emplace(pi, design.instLocation(pi));
            snapshotInstNets(pi);
          }
        }
        abacus->applyPendingToDb(&moved_out);
        int64_t max_d = 0;
        int64_t sum_d = 0;
        for (ieco::InstId mi : moved_out) {
          snapshotInstNets(mi);
          auto pit = pre_locs.find(mi);
          if (pit != pre_locs.end() && design.isInstAlive(mi)) {
            const auto nl = design.instLocation(mi);
            const int64_t d = static_cast<int64_t>(std::abs(nl.x - pit->second.x)) +
                              static_cast<int64_t>(std::abs(nl.y - pit->second.y));
            max_d = std::max(max_d, d);
            sum_d += d;
          }
        }
        total_disp_um_out = static_cast<double>(sum_d) / dbu;
        return abacus->verifyTouchedSubrows() && max_d <= max_disp_limit;
      };

      const int64_t default_max_disp = row_h * (rv != nullptr ? 10 : 16);

      for (size_t k = 0; k < len; ++k) {
        const size_t idx = start + k;
        if (items[idx].prop == nullptr) continue;
        const StructuralProposal& prop = *items[idx].prop;
        const SetupOpOptions& opts = items[idx].opts;

        ieco::EcoTransaction item_tx(design);
        if (abacus) abacus->beginTx();

        bool ok = false;
        uint32_t item_ins_bufs = 0;
        double item_disp_um = 0.0;
        ieco::MasterId item_master = ieco::kInvalidId;
        std::vector<ieco::NetId> item_created_nets;
        std::vector<ieco::NetId> item_struct_nets;
        std::vector<ieco::NetId> item_swapped_nets;
        std::vector<ieco::InstId> item_moved;
        std::vector<ieco::InstId> item_seeds;

        switch (prop.kind) {
          case StructuralProposalKind::kPairResize:
          case StructuralProposalKind::kChainResize: {
            if (!prop.resize_pairs.empty()) {
              ok = true;
              std::vector<int32_t> old_w(prop.resize_pairs.size(), 0);
              for (size_t i = 0; i < prop.resize_pairs.size(); ++i) {
                const ieco::InstId iid = prop.resize_pairs[i].first;
                if (iid == ieco::kInvalidId || !design.isInstAlive(iid) ||
                    design.isInstProtected(iid)) {
                  ok = false;
                  break;
                }
                item_seeds.push_back(iid);
                old_w[i] = design.masterSize(design.instMaster(iid)).w;
                if (!design.replaceMaster(iid, prop.resize_pairs[i].second)) {
                  ok = false;
                  break;
                }
              }
              if (ok && prop.pair_pin_swap_a != ieco::kInvalidId &&
                  prop.pair_pin_swap_b != ieco::kInvalidId &&
                  design.isPinAlive(prop.pair_pin_swap_a) &&
                  design.isPinAlive(prop.pair_pin_swap_b)) {
                const ieco::NetId na = design.pinNet(prop.pair_pin_swap_a);
                const ieco::NetId nb = design.pinNet(prop.pair_pin_swap_b);
                if (na != ieco::kInvalidId) {
                  snapshotNetOnce(na);
                  item_swapped_nets.push_back(na);
                }
                if (nb != ieco::kInvalidId) {
                  snapshotNetOnce(nb);
                  item_swapped_nets.push_back(nb);
                }
                if (!design.swapEquivalentPins(prop.primary_inst, prop.pair_pin_swap_a,
                                               prop.pair_pin_swap_b)) {
                  ok = false;
                }
              }
              if (ok && abacus) {
                for (size_t i = 0; i < prop.resize_pairs.size(); ++i) {
                  const int32_t nw = design.masterSize(prop.resize_pairs[i].second).w;
                  if (nw != old_w[i]) abacus->resizeCell(prop.resize_pairs[i].first, nw);
                }
                ok = flushItemAbacus(default_max_disp, item_moved, item_disp_um);
              }
              if (ok) item_master = prop.resize_pairs.back().second;
            }
            break;
          }
          case StructuralProposalKind::kCloneGate: {
            const ieco::InstId inst = prop.primary_inst;
            if (inst != ieco::kInvalidId && design.isInstAlive(inst) &&
                !design.isInstProtected(inst) && !prop.clone_moved_sinks.empty()) {
              bool sinks_ok = true;
              for (ieco::PinId sp : prop.clone_moved_sinks) {
                if (!design.isPinAlive(sp) || design.pinNet(sp) != prop.primary_net) {
                  sinks_ok = false;
                  break;
                }
              }
              if (sinks_ok) {
                const ieco::MasterId orig_m = design.instMaster(inst);
                const int32_t orig_w = design.masterSize(orig_m).w;
                snapshotInstNets(inst);
                const ieco::InstId cloned =
                    design.cloneInst(inst, prop.clone_moved_sinks, prop.target_loc, "eco_clone");
                if (cloned != ieco::kInvalidId) {
                  ok = true;
                  item_seeds.push_back(inst);
                  item_seeds.push_back(cloned);
                  const ieco::MasterId om = (prop.clone_orig_master != ieco::kInvalidId)
                                                ? prop.clone_orig_master
                                                : prop.clone_pair_master;
                  if (om != ieco::kInvalidId && om != orig_m && !design.replaceMaster(inst, om)) {
                    ok = false;
                  }
                  if (ok && prop.clone_pair_master != ieco::kInvalidId &&
                      prop.clone_pair_master != orig_m &&
                      !design.replaceMaster(cloned, prop.clone_pair_master)) {
                    ok = false;
                  }
                  if (ok) {
                    if (prop.primary_net != ieco::kInvalidId) {
                      item_struct_nets.push_back(prop.primary_net);
                    }
                    for (ieco::PinId p : design.instPins(inst)) {
                      if (design.isPinAlive(p) && design.pinDir(p) == ieco::PinDir::kInput) {
                        const ieco::NetId in_n = design.pinNet(p);
                        if (in_n != ieco::kInvalidId) item_struct_nets.push_back(in_n);
                      }
                    }
                    for (ieco::PinId p : design.instPins(cloned)) {
                      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kOutput) {
                        continue;
                      }
                      const ieco::NetId cn = design.pinNet(p);
                      if (cn != ieco::kInvalidId && cn != prop.primary_net) {
                        item_created_nets.push_back(cn);
                      }
                    }
                    if (abacus) {
                      if (om != ieco::kInvalidId && om != orig_m &&
                          design.masterSize(om).w != orig_w) {
                        abacus->resizeCell(inst, design.masterSize(om).w);
                      }
                      abacus->insertCell(cloned, prop.target_loc.x, prop.target_loc.y);
                      const int64_t max_clone_disp = row_h * (opts.use_gr_routes ? 8 : 12);
                      ok = flushItemAbacus(max_clone_disp, item_moved, item_disp_um);
                    }
                    item_master = prop.clone_pair_master;
                  }
                }
              }
            }
            break;
          }
          case StructuralProposalKind::kGateMove: {
            const ieco::InstId inst = prop.primary_inst;
            if (inst != ieco::kInvalidId && design.isInstAlive(inst) &&
                !design.isInstProtected(inst)) {
              snapshotInstNets(inst);
              item_seeds.push_back(inst);
              const int64_t max_mv_disp = row_h * (rv != nullptr ? 8 : 14);
              if (abacus) {
                abacus->moveCell(inst, prop.target_loc.x, prop.target_loc.y);
                ok = flushItemAbacus(max_mv_disp, item_moved, item_disp_um);
              } else {
                ok = design.moveInst(inst, prop.target_loc, design.instOrient(inst));
                item_moved.push_back(inst);
                item_disp_um = prop.total_disp_um;
              }
            }
            break;
          }
          case StructuralProposalKind::kVgRebuffer:
          case StructuralProposalKind::kLoadIsolation:
          case StructuralProposalKind::kInverterPair: {
            const ieco::NetId net = prop.primary_net;
            if (net == ieco::kInvalidId || !design.isNetAlive(net) || prop.vg_plan.nodes.empty()) {
              break;
            }
            const ieco::PinId dp = design.netDriverPin(net);
            if (dp == ieco::kInvalidId || timing.isClockPin(dp)) break;
            const ieco::InstId di = design.pinIsIoPort(dp) ? ieco::kInvalidId : design.pinInst(dp);
            const bool resize = prop.vg_driver_master != ieco::kInvalidId;
            if (resize && prop.kind != StructuralProposalKind::kVgRebuffer) break;

            bool pre_ok = true;
            if (prop.kind == StructuralProposalKind::kVgRebuffer &&
                (opts.vg_joint || prop.vg_driver_pin != ieco::kInvalidId || resize)) {
              if (!opts.vg_joint || opts.zero_displacement_only || dp != prop.vg_driver_pin ||
                  di == ieco::kInvalidId || !design.isInstAlive(di) || di != prop.primary_inst ||
                  design.isInstProtected(di) || design.instMaster(di) != prop.vg_original_master ||
                  design.isClockNet(net) || timing.isClockNet(net) || design.isDontTouchNet(net) ||
                  prop.vg_plan.net != net || prop.vg_plan.driver_replacement ||
                  vgNetPins(design, net) != prop.vg_original_pins) {
                pre_ok = false;
              }
              if (pre_ok && resize &&
                  (prop.vg_unload_output || (prop.branch_split && !opts.search.branch_drivers) ||
                   !validVgResize(design, timing, di, net, prop.vg_driver_master,
                                  prop.branch_split))) {
                pre_ok = false;
              }
              if (pre_ok) {
                for (const auto& node : prop.vg_plan.nodes) {
                  if (node.master >= design.numMasters() || design.isDontUseMaster(node.master) ||
                      (!timing.isMasterBuffer(node.master) &&
                       !timing.isMasterInverter(node.master))) {
                    pre_ok = false;
                    break;
                  }
                  for (auto pin : node.loads) {
                    if (!design.isPinAlive(pin) || pin == dp || design.pinNet(pin) != net) {
                      pre_ok = false;
                      break;
                    }
                  }
                  if (!pre_ok) break;
                }
              }
            }
            if (pre_ok && prop.kind == StructuralProposalKind::kInverterPair) {
              if (di == ieco::kInvalidId || !design.isInstAlive(di)) {
                pre_ok = false;
              } else {
                const ieco::MasterId dmid = design.instMaster(di);
                if (timing.isMasterBuffer(dmid) || timing.isMasterInverter(dmid)) pre_ok = false;
              }
            } else if (pre_ok && prop.kind == StructuralProposalKind::kLoadIsolation) {
              if (prop.logic_isolation) {
                if (!opts.allow_logic_isolation || opts.zero_displacement_only ||
                    prop.primary_inst != di || !canIsolateLogicOutput(design, timing, di, net) ||
                    prop.vg_plan.net != net || prop.vg_plan.nodes.size() != 1) {
                  pre_ok = false;
                }
              }
              if (pre_ok && di != ieco::kInvalidId && design.isInstAlive(di) &&
                  upstreamRepeaterDepth(design, timing, di, 2u) >= 2u) {
                pre_ok = false;
              }
            } else if (pre_ok && prop.kind == StructuralProposalKind::kVgRebuffer) {
              if (prop.vg_unload_output || !prop.vg_siblings.empty()) {
                if (!opts.vg_output_arcs || di != prop.primary_inst || prop.vg_siblings.empty() ||
                    coupledOutputs(design, timing, di, dp) != prop.vg_siblings) {
                  pre_ok = false;
                }
                if (pre_ok && prop.vg_unload_output &&
                    (!rv || !opts.use_gr_routes || opts.zero_displacement_only ||
                     prop.vg_driver_master != ieco::kInvalidId ||
                     !validOutputUnloading(design, timing, scale, di, net, prop.vg_plan))) {
                  pre_ok = false;
                }
              }
              if (pre_ok && prop.branch_split) {
                if (!opts.allow_branch_split || !opts.use_gr_routes || !rv ||
                    di != prop.primary_inst || di == ieco::kInvalidId || !design.isInstAlive(di) ||
                    design.isInstProtected(di)) {
                  pre_ok = false;
                }
              }
            }
            if (!pre_ok) break;

            ok = true;
            if (di != ieco::kInvalidId && design.isInstAlive(di)) {
              item_seeds.push_back(di);
              snapshotInstNets(di);
            }
            snapshotNetOnce(net);
            if (resize) {
              if (!design.replaceMaster(di, prop.vg_driver_master)) {
                ok = false;
              } else if (abacus) {
                abacus->resizeCell(di, design.masterSize(prop.vg_driver_master).w);
              }
            }
            if (ok) {
              ieco::BufferInsertionOptions bio;
              if (prop.kind == StructuralProposalKind::kLoadIsolation) {
                bio.buffer_name_prefix = "iso_buf";
                bio.net_name_prefix = "iso_net";
              } else if (prop.kind == StructuralProposalKind::kInverterPair) {
                bio.buffer_name_prefix = "inv2_buf";
                bio.net_name_prefix = "inv2_net";
              } else {
                bio.buffer_name_prefix = "vg_buf";
                bio.net_name_prefix = "vg_net";
              }
              const auto edits = design.applyBufferTree(prop.vg_plan, bio);
              if (!edits.ok || edits.insertions.empty()) {
                ok = false;
              } else {
                item_ins_bufs = static_cast<uint32_t>(edits.insertions.size());
                item_struct_nets.push_back(net);
                for (const auto& ins : edits.insertions) {
                  if (ins.output_net != ieco::kInvalidId) {
                    item_created_nets.push_back(ins.output_net);
                  }
                  if (abacus && ins.buffer != ieco::kInvalidId && design.isInstAlive(ins.buffer)) {
                    const auto loc = design.instLocation(ins.buffer);
                    abacus->insertCell(ins.buffer, loc.x, loc.y);
                  }
                }
                if (abacus) ok = flushItemAbacus(default_max_disp, item_moved, item_disp_um);
              }
            }
            break;
          }
        }

        if (ok) {
          item_tx.commit();
          if (abacus) abacus->commitTx();
          const size_t edit_idx = applied.size();
          for (ieco::InstId si : item_seeds) {
            dirty_seed_insts.push_back(si);
            if (design.isInstAlive(si)) drv_tracker.bindInstConeToEdit(design, timing, si, edit_idx, true);
          }
          for (ieco::NetId cn : item_created_nets) {
            created_nets.push_back(cn);
            drv_tracker.bindCreatedNetToEdit(design, timing, cn, edit_idx);
          }
          for (ieco::NetId sn : item_struct_nets) {
            struct_nets.insert(sn);
            drv_tracker.bindNetToEdit(design, timing, sn, edit_idx, true);
          }
          for (ieco::NetId wn : item_swapped_nets) {
            swapped_nets.insert(wn);
            drv_tracker.bindNetToEdit(design, timing, wn, edit_idx, true);
          }
          for (ieco::InstId mi : item_moved) {
            if (!design.isInstAlive(mi)) continue;
            drv_tracker.bindInstConeToEdit(design, timing, mi, edit_idx, false);
            for (ieco::PinId p : design.instPins(mi)) {
              const ieco::NetId nid = design.pinNet(p);
              if (nid != ieco::kInvalidId && design.isNetAlive(nid) && !design.isClockNet(nid) &&
                  !timing.isClockNet(nid) &&
                  (design.pinDir(p) == ieco::PinDir::kOutput || design.netPins(nid).size() <= 128)) {
                candidate_moved_nets.insert(nid);
              }
            }
          }
          applied.push_back({idx, item_ins_bufs, item_disp_um, item_master});
        } else {
          if (abacus) abacus->rollbackTx();
          item_tx.rollback();
        }
      }

      if (!applied.empty()) {
        std::vector<ieco::NetId> refresh_nets;
        std::unordered_set<ieco::NetId> ref_seen;
        auto addRefresh = [&](ieco::NetId nid) {
          if (nid != ieco::kInvalidId && design.isNetAlive(nid) && !design.isClockNet(nid) &&
              !timing.isClockNet(nid) && ref_seen.insert(nid).second) {
            refresh_nets.push_back(nid);
          }
        };
        for (ieco::NetId cn : created_nets) addRefresh(cn);
        for (ieco::NetId sn : struct_nets) addRefresh(sn);
        for (ieco::NetId wn : swapped_nets) {
          if (!design.isNetAlive(wn) || design.isClockNet(wn) || timing.isClockNet(wn)) continue;
          if (rv && rv->netRouteTree(wn).valid() &&
              eval.parasitics().estimateNetGlobalRouteRc(wn)) {
            timing.markDirtyNet(wn);
          } else {
            addRefresh(wn);
          }
        }
        std::vector<std::pair<ieco::PinId, int64_t>> moved_pin_disps;
        for (ieco::NetId nid : candidate_moved_nets) {
          if (ref_seen.count(nid) > 0 || swapped_nets.count(nid) > 0 || !design.isNetAlive(nid) ||
              design.isClockNet(nid) || timing.isClockNet(nid)) {
            continue;
          }
          moved_pin_disps.clear();
          int64_t max_pin_disp = 0;
          for (ieco::PinId p : design.netPins(nid)) {
            if (!design.isPinAlive(p)) continue;
            auto oit = orig_pin_locs.find(p);
            if (oit == orig_pin_locs.end()) continue;
            const auto cl = design.pinLocation(p);
            const int64_t d = static_cast<int64_t>(std::abs(cl.x - oit->second.x)) +
                              static_cast<int64_t>(std::abs(cl.y - oit->second.y));
            if (d > 0) {
              moved_pin_disps.emplace_back(p, d);
              max_pin_disp = std::max(max_pin_disp, d);
            }
          }
          if (max_pin_disp > small_disp_thresh) {
            if (rv && !rv->isUsingExactEgr()) {
              auto sit = orig_rcs.find(nid);
              auto hit = orig_hpwls.find(nid);
              const int64_t ohpwl = (hit != orig_hpwls.end()) ? hit->second : 0;
              const int64_t chpwl = batchNetHpwlDbu(design, nid);
              if (sit != orig_rcs.end() &&
                  eval.parasitics().applyIncrementalDisplacementRc(nid, sit->second, ohpwl, chpwl,
                                                                   moved_pin_disps)) {
                timing.markDirtyNet(nid);
              } else {
                addRefresh(nid);
              }
            } else if (rv && rv->isUsingExactEgr() && design.netPins(nid).size() > 64) {
              timing.markDirtyNet(nid);
            } else {
              addRefresh(nid);
            }
          }
        }
        if (!refresh_nets.empty()) {
          eval.refreshLocalNets(refresh_nets, /*update_timing=*/false);
        }
        for (ieco::InstId si : dirty_seed_insts) {
          if (design.isInstAlive(si)) timing.markDirtyInst(si);
        }
        timing.updateIncremental();

        const auto after_m = timing.globalMetrics();
        const bool legal_ok = !abacus || abacus->verifyTouchedSubrows();
        const bool util_ok =
            !(max_utilization > 0.0 && max_utilization < 1.0) ||
            analysis::computePlaceableUtilization(design) <= max_utilization + 1e-4;
        const bool wns_ok = after_m.setup_wns >= eff_wns_floor;
        const bool hold_ok = !check_hold || after_m.hold_wns >= hold_floor;
        // Exact per-net local DRV verification on every net touched by this batch
        // (matching applyBatchedSingleGateWaveImpl — immune to unrelated chip-wide DRV jitter).
        const auto drv_culprits = drv_tracker.analyzeCulprits(design, timing);
        // Every queued proposal already passed individual cone_g/wns_g/drv_win validation in its
        // probe; do NOT falsely reject reconvergent-cone wins whose global WNS/TNS delta is 0!
        const bool tns_ok =
            any_drv_win_prop || (before_m.setup_wns >= 0.0f && after_m.setup_wns >= 0.0f) ||
            (after_m.setup_tns >= before_m.setup_tns - 5e-12f);

        if (legal_ok && util_ok && wns_ok && tns_ok && hold_ok &&
            drv_culprits.culprits.empty()) {
          if (rv_ref.isAttached()) {
            for (ieco::NetId nid : batch_tx.affectedNets()) rv_ref.markDirtyNet(nid);
            for (ieco::NetId cn : created_nets) rv_ref.markDirtyNet(cn);
            for (ieco::NetId sn : struct_nets) rv_ref.markDirtyNet(sn);
          }
          if (abacus) abacus->commitTx();
          batch_tx.commit();
          batch_ok = true;
        } else {
          for (size_t c_edit : drv_culprits.sole_culprits) {
            if (c_edit < applied.size()) sole_drop.insert(applied[c_edit].idx);
          }
          if (legal_ok && util_ok && wns_ok && tns_ok && hold_ok &&
              !drv_culprits.culprits.empty() && drv_culprits.culprits.size() < applied.size() &&
              pinpoint_retries > 0u) {
            for (size_t c_edit : drv_culprits.culprits) {
              if (c_edit < applied.size()) pinpoint_drop.insert(applied[c_edit].idx);
            }
            try_pinpoint = !pinpoint_drop.empty();
          }
        }
      }

      if (!batch_ok) {
        grew_slots = (design.numInstSlots() > orig_inst_slots) ||
                     (design.numNetSlots() > orig_net_slots) ||
                     (design.numPinSlots() > orig_pin_slots);
        for (ieco::NetId cn : created_nets) eval.parasitics().eraseNetRc(cn);
        if (abacus) abacus->rollbackTx();
        batch_tx.rollback();
        for (const auto& [nid, snap] : orig_rcs) {
          if (design.isNetAlive(nid)) {
            eval.parasitics().restoreNetRc(snap);
            timing.markDirtyNet(nid);
          }
        }
      }
    }

    if (batch_ok) {
      for (const auto& rec : applied) {
        const StructuralProposal& prop = *items[rec.idx].prop;
        auto& out = result.outcomes[rec.idx];
        out.committed = true;
        out.wns_gain_s = prop.wns_gain_s;
        out.tns_gain_s = prop.tns_gain_s;
        out.cone_slack_gain_s = prop.out_gain_s;
        out.inserted_buffers = rec.inserted_buffers;
        out.chosen_master = rec.chosen_master;
        out.area_delta_um2 = prop.area_delta_um2;
        out.leak_delta_w = prop.leak_delta_w;
        out.total_disp_um = rec.disp_um;
        out.roi = prop.roi;
        out.is_tier0 = prop.is_tier0;
        ++result.committed_count;
      }
      return;
    }

    ++result.batch_rollbacks;
    if (grew_slots) timing.reconcileReclaimedSlots();
    timing.updateIncremental();
    if (try_pinpoint) {
      std::vector<BatchedProposalItem> clean_items;
      std::vector<size_t> clean_map;
      clean_items.reserve(len - pinpoint_drop.size());
      clean_map.reserve(len - pinpoint_drop.size());
      for (size_t k = 0; k < len; ++k) {
        const size_t orig_idx = start + k;
        if (pinpoint_drop.count(orig_idx) == 0 && items[orig_idx].prop != nullptr) {
          clean_items.push_back(items[orig_idx]);
          clean_map.push_back(orig_idx);
        }
      }
      if (!clean_items.empty()) {
        const auto sub = applyStructuralProposalsBatchedImpl(
            clean_items, eval, scale, check_hold, hold_margin_s, wns_tol_s, max_utilization,
            split_budget, (pinpoint_retries > 0u) ? (pinpoint_retries - 1u) : 0u);
        result.batch_rollbacks += sub.batch_rollbacks;
        result.batch_splits += sub.batch_splits;
        for (size_t si = 0; si < clean_map.size(); ++si) {
          result.outcomes[clean_map[si]] = sub.outcomes[si];
          if (sub.outcomes[si].committed) ++result.committed_count;
        }
      }
      return;
    }
    if (sole_drop.size() >= applied.size() && !applied.empty()) return;
    if (len <= 1u || split_budget == 0u) return;
    --split_budget;
    ++result.batch_splits;
    const size_t mid = len / 2u;
    uint32_t left_budget = split_budget / 2u;
    uint32_t right_budget = split_budget - left_budget;
    applyRange(start, mid, left_budget, 0u);
    right_budget += left_budget;
    applyRange(start + mid, len - mid, right_budget, 0u);
    split_budget = right_budget;
  };

  applyRange(0u, items.size(), top_split_budget, top_pinpoint_retries);
  return result;
}

}  // namespace ecc_placeopt::opt
