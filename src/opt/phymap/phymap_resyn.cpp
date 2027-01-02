// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/phymap/phymap_resyn.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>

#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/db/abc_bridge/abc_liberty_builder.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_splicer.hpp"
#include "ecc_placeopt/legalizer/incremental_abacus.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/repair/area_recovery.hpp"
#include "ecc_placeopt/opt/repair/repair_hold.hpp"
#include "ieco/eco_transaction.hpp"
#include "ieco/event_bus.hpp"

namespace ecc_placeopt::phymap {

namespace {

using Clock = std::chrono::steady_clock;

bool validGuardLimits(const PhyMapConeResynOptions& opts) {
  return std::isfinite(opts.max_wns_regression_ps) && std::isfinite(opts.max_tns_regression_ps) &&
         std::isfinite(opts.max_area_ratio) && opts.max_utilization > 0 &&
         opts.max_utilization <= 1.0;
}

struct StaSample {
  ieco::TrialTimingResult detail;
  ieco::MeasuredEndpointPins endpoints;
  bool valid() const {
    return detail.valid && detail.complete_requireds && detail.complete_drv &&
           !endpoints.setup.empty() && endpoints.setup.size() == detail.measured_setup_endpoints &&
           endpoints.hold.size() == detail.measured_hold_endpoints &&
           std::isfinite(detail.raw_setup_wns) && std::isfinite(detail.metrics.setup_tns) &&
           std::abs(detail.raw_setup_wns) < 1e-3f;
  }
  bool validLocal() const {
    return detail.valid && std::isfinite(detail.raw_setup_wns) &&
           std::isfinite(detail.metrics.setup_tns) && std::abs(detail.raw_setup_wns) < 1e-3f;
  }
  float wns() const { return detail.raw_setup_wns * 1e12f; }
  double tns() const { return static_cast<double>(detail.metrics.setup_tns) * 1e12; }
};

StaSample sample(ieco::TimingView& timing) {
  timing.updateIncremental();
  timing.ensureRequiredsReady();
  timing.rebuildAllDrvSets();
  auto eps = timing.measuredEndpointPins();
  return {timing.globalMetricsDetailed(), std::move(eps)};
}

// Fast O(1) read of the already-clean authoritative baseline established by TimingView::TrialScope
// (zero full-chip updateIncremental/findRequireds/rebuildAllDrvSets on consecutive trials!).
StaSample sampleCachedBaseline(ieco::TimingView& timing, bool collect_endpoints) {
  StaSample s;
  s.detail = timing.globalMetricsDetailed();
  if (collect_endpoints) s.endpoints = timing.measuredEndpointPins();
  return s;
}

using Region = std::unordered_set<ieco::InstId>;
using Nets = std::unordered_set<ieco::NetId>;
using Outside = std::map<ieco::NetId, std::vector<ieco::PinId>>;

Outside externalPins(const ieco::DesignView& d, const Region& region, const Nets& nets) {
  Outside result;
  for (auto n : nets) {
    auto& pins = result[n];
    for (auto p : d.netPins(n))
      if (d.isPinAlive(p) && (d.pinIsIoPort(p) || !region.count(d.pinInst(p)))) pins.push_back(p);
    std::sort(pins.begin(), pins.end());
  }
  return result;
}

struct BoundaryTiming {
  bool has_po = false;
  float po_wns_ps = std::numeric_limits<float>::infinity();
  double po_tns_ps = 0.0;
  bool has_pi_side = false;
  float pi_side_wns_ps = std::numeric_limits<float>::infinity();
};

BoundaryTiming measureBoundaryTiming(const ieco::DesignView& d, const ieco::TimingView& t,
                                     const abc_bridge::ExtractedCone& cone,
                                     const Outside& outside) {
  BoundaryTiming bt;
  constexpr auto late = ieco::CornerMode::kLate;
  auto valid_slack = [](float s) { return std::isfinite(s) && std::abs(s) < 1e-3f; };
  std::unordered_set<ieco::PinId> seen_po, seen_side;
  for (ieco::NetId n : cone.po_nets) {
    auto it = outside.find(n);
    if (it == outside.end()) continue;
    const ieco::PinId drv = d.netDriverPin(n);
    for (ieco::PinId p : it->second) {
      if (p == drv || !d.isPinAlive(p) || !seen_po.insert(p).second) continue;
      const float sl = t.pinWorstSlack(p, late);
      if (!valid_slack(sl)) continue;
      const float sl_ps = sl * 1e12f;
      bt.has_po = true;
      bt.po_wns_ps = std::min(bt.po_wns_ps, sl_ps);
      if (sl_ps < 0.0f) bt.po_tns_ps += static_cast<double>(sl_ps);
    }
  }
  const std::unordered_set<ieco::NetId> po_set(cone.po_nets.begin(), cone.po_nets.end());
  for (ieco::NetId n : cone.pi_nets) {
    if (po_set.count(n)) continue;
    auto it = outside.find(n);
    if (it == outside.end()) continue;
    const ieco::PinId drv = d.netDriverPin(n);
    for (ieco::PinId p : it->second) {
      if (p == drv || !d.isPinAlive(p) || !seen_side.insert(p).second) continue;
      const float sl = t.pinWorstSlack(p, late);
      if (!valid_slack(sl)) continue;
      const float sl_ps = sl * 1e12f;
      bt.has_pi_side = true;
      bt.pi_side_wns_ps = std::min(bt.pi_side_wns_ps, sl_ps);
    }
  }
  return bt;
}

double upstreamDriverSlope(const ieco::DesignView& d, const ieco::TimingView& t,
                           ieco::PinId driver, ieco::RiseFall rf) {
  if (!d.isPinAlive(driver) || d.pinIsIoPort(driver)) return 0.0;
  const ieco::InstId id = d.pinInst(driver);
  const ieco::MasterId m = d.instMaster(id);
  const float load = t.netTotalCap(d.pinNet(driver), ieco::CornerMode::kLate);
  if (!std::isfinite(load) || load <= 0.0f) return 0.0;
  const float step = std::max(0.25e-15f, 0.05f * load);
  const float low = std::max(0.0f, load - step);
  double worst = 0.0;
  for (auto ip : d.instPins(id)) {
    if (!d.isPinAlive(ip) || d.pinDir(ip) != ieco::PinDir::kInput ||
        (t.isMasterSequential(m) && !t.isClockPin(ip)))
      continue;
    const float sr = t.pinSlew(ip, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const float sf = t.pinSlew(ip, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    const float slew = std::max(std::isfinite(sr) ? sr : 0.0f, std::isfinite(sf) ? sf : 0.0f);
    if (!(slew > 0.0f) || slew >= 1e-6f) continue;
    const auto lo = t.predictCellArc(m, d.pinTermName(ip), d.pinTermName(driver), low, slew,
                                     ieco::CornerMode::kLate, rf);
    const auto hi = t.predictCellArc(m, d.pinTermName(ip), d.pinTermName(driver), load + step, slew,
                                     ieco::CornerMode::kLate, rf);
    if (lo.valid && hi.valid && std::isfinite(lo.delay_s) && std::isfinite(hi.delay_s)) {
      worst = std::max(worst, static_cast<double>(hi.delay_s - lo.delay_s) / (load + step - low));
    }
  }
  if (worst <= 0.0) {
    const float r_drv = t.masterDriveResistance(m, ieco::CornerMode::kLate);
    if (std::isfinite(r_drv) && r_drv > 0.0f) worst = static_cast<double>(r_drv);
  }
  return worst;
}

bool sameLogicFunction(const opt::MasterCandidateInfo& a, const opt::MasterCandidateInfo& b) {
  return a.has_truth_table && b.has_truth_table && a.truth_table == b.truth_table &&
         a.sorted_input_terms == b.sorted_input_terms && a.output_term == b.output_term &&
         !a.is_delay_cell && !b.is_delay_cell;
}

/// Symmetric bundled local NLDM drive sizer run inside the active ConeTrial transaction.
/// Optimizes drive strengths (including >X6 drives) using real OpenSTA DMP-Ceff + Elmore RC
/// arrivals/slews/requireds and per-pin early hold slacks synced via `ConeTrial`'s `TrialScope`
/// (`kLocalProjection` on each round — zero full-chip `updateIncremental`/`rebuildAllDrvSets`!).
uint32_t runLocalConeSizing(ieco::DesignView& d, ieco::TimingView& t,
                            const opt::CellCandidates& cells,
                            std::span<const ieco::InstId> insts,
                            const abc_bridge::ExtractedCone& cone, const Outside& outside,
                            const PhyMapConeResynOptions& opts, double orig_cone_area_um2,
                            const std::function<bool()>& sync_local_timing, bool is_new_cone,
                            double precomputed_movable_um2 = -1.0) {
  if (opts.local_sizing_rounds == 0 || insts.empty()) return 0;
  constexpr auto late = ieco::CornerMode::kLate;
  constexpr std::array transitions{ieco::RiseFall::kRise, ieco::RiseFall::kFall};
  auto valid_time = [](double s) { return std::isfinite(s) && std::abs(s) < 1e-3; };

  std::unordered_map<ieco::InstId, size_t> idx;
  idx.reserve(insts.size() * 2 + 4);
  for (size_t i = 0; i < insts.size(); ++i) idx.emplace(insts[i], i);

  std::vector<size_t> indeg(insts.size(), 0);
  std::vector<std::vector<size_t>> succ(insts.size());
  for (size_t i = 0; i < insts.size(); ++i) {
    if (!d.isInstAlive(insts[i])) return 0;
    for (ieco::PinId pin : d.instPins(insts[i])) {
      if (!d.isPinAlive(pin) || d.pinDir(pin) != ieco::PinDir::kInput) continue;
      const ieco::PinId drv = d.netDriverPin(d.pinNet(pin));
      if (!d.isPinAlive(drv) || d.pinIsIoPort(drv)) continue;
      auto it = idx.find(d.pinInst(drv));
      if (it == idx.end()) continue;
      ++indeg[i];
      succ[it->second].push_back(i);
    }
  }
  std::vector<size_t> topo;
  topo.reserve(insts.size());
  for (size_t i = 0; i < insts.size(); ++i)
    if (indeg[i] == 0) topo.push_back(i);
  for (size_t k = 0; k < topo.size(); ++k)
    for (size_t nxt : succ[topo[k]])
      if (--indeg[nxt] == 0) topo.push_back(nxt);
  if (topo.size() != insts.size()) return 0;

  const std::unordered_set<ieco::NetId> pi_set(cone.pi_nets.begin(), cone.pi_nets.end());
  const double dbu = std::max(1, d.dbuPerMicron());
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  const double placeable_um2 = analysis::computePlaceableAreaUm2(d);
  const double area_pen = std::max(1.0, static_cast<double>(opts.local_area_penalty));

  double cone_area_um2 = 0.0;
  for (ieco::InstId id : insts) {
    cone_area_um2 += static_cast<double>(d.masterSize(d.instMaster(id)).area()) * inv_dbu2;
  }
  double movable_um2 =
      (precomputed_movable_um2 >= 0.0) ? precomputed_movable_um2
                                       : analysis::computeMovableStdCellAreaUm2(d);
  const double max_movable_um2 = opts.max_utilization * placeable_um2;
  const double max_cone_area_um2 =
      (opts.max_area_ratio > 0.0) ? (orig_cone_area_um2 * opts.max_area_ratio)
                                  : std::numeric_limits<double>::infinity();

  struct LocalInputArc {
    ieco::PinId pin;
    ieco::NetId net;
    ieco::RiseFall rf;
    float arrival = 0.0f;
    float slew = 0.0f;
    float cap = 0.0f;
    double slope = 0.0;
    float pi_net_cap = 0.0f;
    float pi_max_cap = 0.0f;
    bool is_pi = false;
    bool pi_has_side = false;
    bool pi_side_tight = false;
    bool positive = false;
    bool negative = false;
  };

  uint32_t total_resizes = 0;
  std::vector<size_t> rev_topo(topo.rbegin(), topo.rend());
  for (uint32_t round = 0; round < opts.local_sizing_rounds; ++round) {
    if (round > 0 || is_new_cone) {
      if (sync_local_timing) {
        if (!sync_local_timing()) break;
      } else {
        t.updateIncremental();
        t.ensureRequiredsReady();
      }
    }

    // Find cone-local worst output slack to distinguish critical vs non-critical gates.
    float cone_worst_sl_s = std::numeric_limits<float>::infinity();
    std::vector<float> gate_slack_s(insts.size(), std::numeric_limits<float>::infinity());
    for (size_t i = 0; i < insts.size(); ++i) {
      const auto* ci = cells.info(d.instMaster(insts[i]));
      if (!ci || ci->output_term.empty()) continue;
      const ieco::PinId out_p = d.findInstPin(insts[i], ci->output_term);
      if (!d.isPinAlive(out_p)) continue;
      const float sl = t.pinWorstSlack(out_p, late);
      if (valid_time(sl)) {
        gate_slack_s[i] = sl;
        cone_worst_sl_s = std::min(cone_worst_sl_s, sl);
      }
    }

    std::vector<std::pair<ieco::InstId, ieco::MasterId>> chosen_swaps;
    chosen_swaps.reserve(insts.size());

    for (size_t pos : rev_topo) {
      const ieco::InstId id = insts[pos];
      if (!d.isInstAlive(id) || d.isInstFixed(id) || d.isInstProtected(id)) continue;
      const ieco::MasterId orig = d.instMaster(id);
      const auto* ci = cells.info(orig);
      if (!ci || !ci->has_truth_table || ci->num_inputs > 6 ||
          ci->sorted_input_terms.size() != ci->num_inputs || ci->is_delay_cell)
        continue;
      const ieco::PinId out_p = d.findInstPin(id, ci->output_term);
      if (!d.isPinAlive(out_p)) continue;
      const float load = t.netTotalCap(d.pinNet(out_p), late);
      if (!std::isfinite(load) || load <= 0.0f) continue;

      std::vector<LocalInputArc> inputs;
      inputs.reserve(ci->sorted_input_terms.size() * 2);
      bool pins_ok = true;
      for (size_t pi_i = 0; pi_i < ci->sorted_input_terms.size(); ++pi_i) {
        const ieco::PinId ip = d.findInstPin(id, ci->sorted_input_terms[pi_i]);
        if (!d.isPinAlive(ip)) {
          pins_ok = false;
          break;
        }
        const ieco::NetId inet = d.pinNet(ip);
        const ieco::PinId drv = d.netDriverPin(inet);
        const bool is_pi = pi_set.count(inet) > 0;
        bool has_side = false;
        float pi_side_wns_s = std::numeric_limits<float>::infinity();
        if (is_pi) {
          auto oit = outside.find(inet);
          if (oit != outside.end()) {
            for (ieco::PinId ep : oit->second) {
              if (ep != drv && d.isPinAlive(ep)) {
                has_side = true;
                const float esl = t.pinWorstSlack(ep, late);
                if (valid_time(esl)) pi_side_wns_s = std::min(pi_side_wns_s, esl);
              }
            }
          }
        }
        const bool pi_side_tight =
            is_pi && has_side && std::isfinite(pi_side_wns_s) && pi_side_wns_s < 200e-12f &&
            (!std::isfinite(cone_worst_sl_s) || pi_side_wns_s < cone_worst_sl_s + 150e-12f);
        const float pi_net_cap = is_pi ? t.netTotalCap(inet, late) : 0.0f;
        const float pi_max_cap =
            (is_pi && d.isPinAlive(drv)) ? t.pinMaxCapLimit(drv) : 0.0f;

        bool pos_u = false, neg_u = false;
        const unsigned bit = 1u << pi_i;
        for (unsigned row = 0; row < (1u << ci->num_inputs); ++row) {
          if (row & bit) continue;
          const bool lo_v = (ci->truth_table >> row) & 1u;
          const bool hi_v = (ci->truth_table >> (row | bit)) & 1u;
          pos_u |= (!lo_v && hi_v);
          neg_u |= (lo_v && !hi_v);
        }
        for (auto rf : transitions) {
          const float a = t.pinArrival(ip, late, rf);
          const float s = t.pinSlew(ip, late, rf);
          if (!valid_time(a) || !valid_time(s) || !(s > 0.0f)) continue;
          LocalInputArc arc;
          arc.pin = ip;
          arc.net = inet;
          arc.rf = rf;
          arc.arrival = a;
          arc.slew = s;
          arc.cap = t.pinInputCap(ip, late, rf);
          arc.slope = upstreamDriverSlope(d, t, drv, rf);
          arc.pi_net_cap = std::isfinite(pi_net_cap) ? pi_net_cap : 0.0f;
          arc.pi_max_cap = std::isfinite(pi_max_cap) ? pi_max_cap : 0.0f;
          arc.is_pi = is_pi;
          arc.pi_has_side = has_side;
          arc.pi_side_tight = pi_side_tight;
          arc.positive = pos_u;
          arc.negative = neg_u;
          inputs.push_back(arc);
        }
      }
      if (!pins_ok || inputs.empty()) continue;

      const float gsl = gate_slack_s[pos];
      const bool is_noncrit = std::isfinite(gsl) && std::isfinite(cone_worst_sl_s) &&
                              gsl > cone_worst_sl_s + 150e-12f && gsl > 20e-12f;
      const double area_w_s_per_um2 =
          is_noncrit ? (8.0e-12 * area_pen) : (2.2e-12 * area_pen);
      const double orig_area_um2 = static_cast<double>(d.masterSize(orig).area()) * inv_dbu2;

      auto evalMaster = [&](const opt::MasterCandidateInfo& c, bool is_orig) -> double {
        const float max_c = t.masterMaxCap(c.master, c.output_term);
        if (max_c > 0.0f && load > max_c) return std::numeric_limits<double>::infinity();
        const double cand_area_um2 = static_cast<double>(d.masterSize(c.master).area()) * inv_dbu2;
        const double da_um2 = cand_area_um2 - orig_area_um2;
        if (!is_orig && da_um2 > 1e-9) {
          if (movable_um2 + da_um2 > max_movable_um2 + 1e-9)
            return std::numeric_limits<double>::infinity();
          if (cone_area_um2 + da_um2 > max_cone_area_um2 + 1e-9)
            return std::numeric_limits<double>::infinity();
        }
        double worst = -std::numeric_limits<double>::infinity();
        for (const auto& ip : inputs) {
          const auto term = d.pinTermName(ip.pin);
          const double cand_cap = t.masterPinCap(c.master, term, late, ip.rf);
          const double delta_c = cand_cap - ip.cap;
          if (!is_orig && ip.is_pi && delta_c > 0.0 && ip.pi_max_cap > 0.0f &&
              ip.pi_net_cap + static_cast<float>(delta_c) > 0.92f * ip.pi_max_cap) {
            return std::numeric_limits<double>::infinity();
          }
          if (!is_orig && ip.pi_side_tight && delta_c > 0.0 &&
              opts.max_pi_side_regression_ps > 0.0f &&
              delta_c * ip.slope >
                  0.50 * static_cast<double>(opts.max_pi_side_regression_ps) * 1e-12) {
            return std::numeric_limits<double>::infinity();
          }
          const double side_mult =
              (ip.is_pi && ip.pi_side_tight)
                  ? 4.0
                  : ((ip.is_pi && ip.pi_has_side && delta_c > 0.0) ? 1.5 : 1.0);
          const double up_delta_s =
              (ip.is_pi && ip.pi_side_tight) ? (cand_cap * ip.slope * side_mult)
                                             : (delta_c * ip.slope * side_mult);
          for (auto rf : transitions) {
            if (rf == ip.rf ? !ip.positive : !ip.negative) continue;
            const auto pred = t.predictCellArc(c.master, term, c.output_term, load, ip.slew, late, rf);
            if (!pred.valid || !valid_time(pred.delay_s) || !valid_time(pred.slew_s))
              return std::numeric_limits<double>::infinity();
            const float max_slew = t.masterMaxSlew(c.master, c.output_term);
            if (max_slew > 0.0f && pred.slew_s > max_slew)
              return std::numeric_limits<double>::infinity();
            worst = std::max(worst, ip.arrival + up_delta_s + pred.delay_s + 0.12 * pred.slew_s);
          }
        }
        if (!std::isfinite(worst)) return std::numeric_limits<double>::infinity();
        return worst + area_w_s_per_um2 * da_um2;
      };

      ieco::MasterId best = orig;
      double best_cost = evalMaster(*ci, true);
      const int32_t orig_h = d.masterSize(orig).h;
      const bool hold_tight =
          opts.check_hold &&
          (t.pinWorstSlack(out_p, ieco::CornerMode::kEarly) < opts.hold_margin_s + 20e-12f);
      for (ieco::MasterId m : cells.equivMasters(orig)) {
        const auto* c = cells.info(m);
        if (m == orig || !c || (opts.sizing_respect_dont_use && d.isDontUseMaster(m)) ||
            !sameLogicFunction(*ci, *c) || d.masterSize(m).h != orig_h)
          continue;
        if (hold_tight && c->area_dbu2 > ci->area_dbu2 * 1.01) continue;
        if (!is_noncrit && c->vt_rank < ci->vt_rank) continue;
        const double next = evalMaster(*c, false);
        if (!std::isfinite(next)) continue;
        if (next + 1.5e-12 < best_cost ||
            (next <= best_cost + 0.1e-12 && c->area_dbu2 < cells.info(best)->area_dbu2)) {
          best_cost = next;
          best = m;
        }
      }
      if (best != orig) {
        const double da_um2 =
            static_cast<double>(d.masterSize(best).area() - d.masterSize(orig).area()) * inv_dbu2;
        if (da_um2 <= 0.0 ||
            (movable_um2 + da_um2 <= max_movable_um2 + 1e-9 &&
             cone_area_um2 + da_um2 <= max_cone_area_um2 + 1e-9)) {
          chosen_swaps.emplace_back(id, best);
          movable_um2 += da_um2;
          cone_area_um2 += da_um2;
        }
      }
    }

    if (chosen_swaps.empty()) break;
    bool any_changed = false;
    for (const auto& [id, chosen] : chosen_swaps) {
      if (d.replaceMaster(id, chosen)) {
        t.markDirtyInst(id);
        for (ieco::PinId p : d.instPins(id)) {
          if (d.isPinAlive(p)) t.markDirtyNet(d.pinNet(p));
        }
        ++total_resizes;
        any_changed = true;
      }
    }
    if (!any_changed) break;
  }
  return total_resizes;
}

// Reconstruct the live boundary rather than trusting a possibly stale caller manifest.
bool validateBoundary(ieco::DesignView& d, ieco::TimingView& t,
                      const abc_bridge::ExtractedCone& cone, const PhyMapConeResynOptions& opts,
                      Nets& nets, Outside& outside, double& area) {
  Region region(cone.cone_insts.begin(), cone.cone_insts.end());
  if (region.size() != cone.cone_insts.size()) return false;
  Nets inputs, outputs;
  area = 0;
  const double dbu = std::max(1, d.dbuPerMicron());
  for (auto i : cone.cone_insts) {
    if (!d.isInstAlive(i) || d.isInstFixed(i) || d.isInstProtected(i)) return false;
    if (!opts.allow_branch_aware_repeaters && opts.protect_hfn_repeaters &&
        abc_bridge::isProtectedHfnRepeater(d, t, i, true, true)) {
      return false;
    }
    const auto mid = d.instMaster(i);
    if (!d.isMasterCore(mid) || t.isMasterSequential(mid) || t.isMasterClockGating(mid) ||
        t.isMasterThreeState(mid))
      return false;
    const bool is_rep = t.isMasterBuffer(mid) || t.isMasterInverter(mid);
    const uint32_t eff_fo_cap =
        (opts.allow_branch_aware_repeaters && is_rep && opts.max_internal_fanout > 0u)
            ? std::max<uint32_t>(opts.max_internal_fanout, 24u)
            : opts.max_internal_fanout;
    area += d.masterSize(mid).area() / (dbu * dbu);
    unsigned drivers = 0;
    for (auto p : d.instPins(i)) {
      if (!d.isPinAlive(p)) continue;
      const auto n = d.pinNet(p);
      if (!d.isNetAlive(n) || d.isClockNet(n) || t.isClockNet(n) || d.isDontTouchNet(n) ||
          t.isClockPin(p))
        return false;
      nets.insert(n);
      const auto driver = d.netDriverPin(n);
      if (driver == ieco::kInvalidId || abc_bridge::countNetDrivers(d, n) != 1) return false;
      if (d.pinDir(p) == ieco::PinDir::kInput) {
        if (d.pinIsIoPort(driver) || !region.count(d.pinInst(driver))) inputs.insert(n);
      } else if (d.pinDir(p) == ieco::PinDir::kOutput) {
        ++drivers;
        unsigned fanout = 0;
        for (auto q : d.netPins(n)) {
          if (!d.isPinAlive(q) || p == q) continue;
          if (d.pinDir(q) == ieco::PinDir::kInout) return false;
          ++fanout;
          if (d.pinIsIoPort(q) || !region.count(d.pinInst(q))) outputs.insert(n);
        }
        if (eff_fo_cap && fanout > eff_fo_cap) return false;
      } else
        return false;
    }
    if (drivers != 1) return false;
  }
  auto matches = [](const Nets& ns, const auto& declared) {
    return ns.size() == declared.size() && ns == Nets(declared.begin(), declared.end());
  };
  if (!matches(inputs, cone.pi_nets) || !matches(outputs, cone.po_nets) ||
      abc_bridge::hasExternalCombinationalReentry(d, t, region, cone.pi_nets, cone.po_nets))
    return false;
  inputs.insert(outputs.begin(), outputs.end());
  outside = externalPins(d, region, inputs);
  return true;
}

struct GoldenDeleter {
  void operator()(abc::Abc_Ntk_t* ntk) const {
    std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
    abc_bridge::deleteAbcNtkLocked(ntk);
  }
};

// Wave 2A-2: Transactional ConeTrial backed by TimingView::TrialScope + ScopedCallbackPause.
// Preserves exact early/late RC trees across every rejection AND uses local-subgraph DMP-Ceff
// screening (`kLocalProjection`) + fast non-polluting rollback (keeping OpenSTA's read-only
// baseline valid across consecutive rolled-back candidates with ZERO full-chip STA rebuilds!).
class ConeTrial {
 public:
  ConeTrial(ieco::EcoSession& session, analysis::ParasiticEstimator& pe,
            std::span<const ieco::InstId> seed_insts, const Nets& nets,
            legalizer::IncrementalAbacus* abacus = nullptr)
      : pe_(pe),
        abacus_((abacus && abacus->active()) ? abacus : nullptr),
        old_slots_(pe.design().numNetSlots()),
        pause_guard_(std::make_unique<ieco::ScopedCallbackPause>(session.eventBus())),
        tx_(pe.design()) {
    for (auto n : nets) {
      if (tracked_.insert(n).second) saved_.push_back(pe.snapshotNetRc(n));
    }
    if (abacus_) abacus_->beginTx();
    if (pe.timing().isAttached()) {
      timing_scope_ = std::make_unique<ieco::TimingView::TrialScope>(pe.timing(), seed_insts);
    }
  }
  void trackExtraOriginalNet(ieco::NetId n) {
    if (n == ieco::kInvalidId || n >= old_slots_ || !pe_.design().isNetAlive(n)) return;
    if (tracked_.insert(n).second) saved_.push_back(pe_.snapshotNetRc(n));
  }
  void trackCreatedNet(ieco::NetId n) {
    if (n == ieco::kInvalidId || tracked_.count(n) > 0) return;
    if (created_set_.insert(n).second) created_nets_.push_back(n);
  }
  ieco::TrialTimingResult evaluateLocal(const Nets& touched_nets) {
    auto& dv = pe_.design();
    auto& tv = pe_.timing();
    for (ieco::NetId n : touched_nets) {
      if (dv.isNetAlive(n)) tv.markDirtyNet(n);
    }
    if (!timing_scope_) return tv.globalMetricsDetailed();
    return timing_scope_->evaluateTrialDetailed(ieco::TrialAccuracy::kLocalProjection);
  }
  ieco::TrialTimingResult evaluateFullIncremental(const Nets& touched_nets) {
    auto& dv = pe_.design();
    auto& tv = pe_.timing();
    for (ieco::NetId n : touched_nets) {
      if (dv.isNetAlive(n)) tv.markDirtyNet(n);
    }
    if (!timing_scope_) {
      tv.updateIncremental();
      tv.ensureRequiredsReady();
      tv.rebuildAllDrvSets();
      return tv.globalMetricsDetailed();
    }
    return timing_scope_->evaluateTrialDetailed(ieco::TrialAccuracy::kFullIncremental);
  }
  ~ConeTrial() {
    if (done_) return;
    // Erase ONLY trial-created net IDs directly in O(|created| + |affected|) instead
    // of scanning all 5 whole-chip ParasiticEstimator maps via eraseNetsFrom(old_slots_)!
    for (ieco::NetId n : created_nets_) {
      if (tracked_.count(n) == 0) pe_.eraseNetRc(n);
    }
    for (ieco::NetId n : tx_.affectedNets()) {
      if (n >= old_slots_ && tracked_.count(n) == 0 && created_set_.count(n) == 0) {
        pe_.eraseNetRc(n);
      }
    }
    if (abacus_) abacus_->rollbackTx();
    tx_.rollback();
    for (const auto& s : saved_) pe_.restoreNetRc(s);
    // Destroy TimingView::TrialScope AFTER restoring DesignView & RC trees so OpenSTA sees
    // the rolled-back state and restores cached metrics/DRV/RC cleanly without full-chip STA!
    timing_scope_.reset();
    pause_guard_.reset();
    pe_.timing().reconcileReclaimedSlots();
  }
  void commit() {
    if (done_) return;
    // Release TimingView::TrialScope first (DesignView is committed -> retains synced STA state).
    timing_scope_.reset();
    if (abacus_) abacus_->commitTx();
    if (auto* rv = pe_.routing(); rv && rv->isAttached()) {
      for (ieco::NetId n : tx_.affectedNets()) rv->markDirtyNet(n);
    }
    tx_.commit();
    pause_guard_.reset();
    done_ = true;
    for (const auto& s : saved_)
      if (!pe_.design().isNetAlive(s.net)) pe_.eraseNetRc(s.net);
  }

 private:
  analysis::ParasiticEstimator& pe_;
  legalizer::IncrementalAbacus* abacus_ = nullptr;
  ieco::NetId old_slots_;
  std::unique_ptr<ieco::ScopedCallbackPause> pause_guard_;
  ieco::EcoTransaction tx_;
  std::unique_ptr<ieco::TimingView::TrialScope> timing_scope_;
  std::unordered_set<ieco::NetId> tracked_;
  std::unordered_set<ieco::NetId> created_set_;
  std::vector<ieco::NetId> created_nets_;
  std::vector<analysis::SavedNetRc> saved_;
  bool done_ = false;
};

bool staAvailable(ieco::EcoSession& session, const PhyMapConeResynOptions& opts) {
  return session.design().isAttached() && session.timing().isAttached() &&
         (!opts.verify_opensta ||
          session.timing().activeBackend() == ieco::TimingBackendKind::kOpenSta);
}

bool ownsParasitics(ieco::EcoSession& session, const PhyMapConeResynOptions& opts) {
  auto* pe = opts.parasitics;
  return pe && &pe->design() == &session.design() && &pe->timing() == &session.timing() &&
         (pe->source() == analysis::ParasiticsSrc::kPlacement ||
          pe->source() == analysis::ParasiticsSrc::kGlobalRouting ||
          pe->source() == analysis::ParasiticsSrc::kSpef);
}

template <class GetCandidate>
PhyMapConeResynOutcome evaluateCone(ieco::EcoSession& session, const abc_bridge::ExtractedCone& cone,
                                    const PhyMapConeResynOptions& opts, const StaSample* initial,
                                    GetCandidate&& get_candidate) {
  PhyMapConeResynOutcome out;
  out.orig_gates = static_cast<uint32_t>(cone.cone_insts.size());
  out.orig_area_um2 = cone.orig_physical_area_um2;

  auto& design = session.design();
  auto& timing = session.timing();

  if (!staAvailable(session, opts) || !cone.valid()) {
    out.reject_reason = "invalid_cone_library_or_timing_backend";
    return out;
  }
  if (!validGuardLimits(opts)) {
    out.reject_reason = "invalid_guard_limits";
    return out;
  }
  timing.updateIncremental();
  timing.ensureRequiredsReady();
  Nets nets;
  Outside outside;
  if (!validateBoundary(design, timing, cone, opts, nets, outside, out.orig_area_um2)) {
    out.reject_reason = "invalid_live_boundary";
    return out;
  }
  auto* pe = opts.parasitics;
  if (!ownsParasitics(session, opts)) {
    out.reject_reason = "requires_live_placement_or_spef_estimator";
    return out;
  }
  const auto* candidate = get_candidate(out);
  if (!candidate) return out;
  const auto& mc = *candidate;
  std::string err;
  if (mc.input_nets != cone.pi_nets || mc.output_nets != cone.po_nets ||
      mc.output_driver_signals.size() != cone.po_nets.size() || mc.nodes.empty()) {
    out.reject_reason = "mapped_boundary_mismatch";
    return out;
  }
  out.mapped_gates = mc.nodes.size();
  const double dbu = std::max(1, design.dbuPerMicron());
  size_t next_signal = mc.input_nets.size();
  for (const auto& node : mc.nodes) {
    if (node.master >= design.numMasters() || !design.isMasterCore(node.master) ||
        std::any_of(node.input_connections.begin(), node.input_connections.end(),
                    [&](const auto& input) { return input.second >= next_signal; })) {
      out.reject_reason = "invalid_mapped_node";
      return out;
    }
    ++next_signal;
    out.mapped_area_um2 += design.masterSize(node.master).area() / (dbu * dbu);
  }
  for (const auto signal : mc.output_driver_signals) {
    if (signal < mc.input_nets.size() || signal >= next_signal) {
      out.reject_reason = "invalid_mapped_output";
      return out;
    }
  }
  const bool oversized_raw =
      opts.local_sizing_rounds == 0 && opts.max_area_ratio > 0 &&
      out.mapped_area_um2 > out.orig_area_um2 * opts.max_area_ratio;
  if (oversized_raw && !opts.shadow) {
    out.reject_reason = "area_ratio_exceeded";
    return out;
  }

  std::unique_ptr<abc::Abc_Ntk_t, GoldenDeleter> golden;
  if (opts.verify_cec) {
    std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
    abc_bridge::ensureAbcStarted();
    golden.reset(abc_bridge::extractConeToAbcAigLocked(design, timing, cone));
    if (!golden) {
      out.reject_reason = "golden_aig_extract_failed";
      return out;
    }
  }
  ieco::DesignView::ScopedSpeculativeNoPublish no_publish(design);
  std::optional<ieco::DesignView::ScopedTrialNaming> trial_names;
  if (opts.shadow) trial_names.emplace(design, "phymap");
  auto* abacus = (opts.abacus && opts.abacus->active()) ? opts.abacus : nullptr;
  double pre_max_dens = 0.0;
  const int32_t row_h = abacus ? std::max(1, abacus->siteHeight()) : 1;
  const int32_t dens_half_w = std::max<int32_t>(6 * row_h, 1);
  int32_t orig_xmin = std::numeric_limits<int32_t>::max();
  int32_t orig_xmax = std::numeric_limits<int32_t>::min();
  int32_t orig_ymin = std::numeric_limits<int32_t>::max();
  int32_t orig_ymax = std::numeric_limits<int32_t>::min();
  if (abacus) {
    for (ieco::InstId ci : cone.cone_insts) {
      if (design.isInstAlive(ci)) {
        const auto loc = design.instLocation(ci);
        orig_xmin = std::min(orig_xmin, loc.x);
        orig_xmax = std::max(orig_xmax, loc.x);
        orig_ymin = std::min(orig_ymin, loc.y);
        orig_ymax = std::max(orig_ymax, loc.y);
        pre_max_dens = std::max(pre_max_dens, abacus->localDensityAt(loc.x, loc.y, dens_half_w, 3));
      }
    }
  }
  // Open ConeTrial (TimingView::TrialScope) BEFORE sampling baseline so beginTrialScope
  // establishes the clean read-only OpenSTA baseline ONCE per committed state (O(1) on all
  // subsequent rolled-back shadow candidates!).
  ConeTrial tx(session, *pe, cone.cone_insts, nets, abacus);
  StaSample before;
  BoundaryTiming bt_before;
  float before_r2r_wns_s = std::numeric_limits<float>::infinity();
  std::vector<std::pair<ieco::PinId, float>> before_po_ext_holds;
  auto capturePoExternalHolds = [&]() {
    before_po_ext_holds.clear();
    for (ieco::NetId po : cone.po_nets) {
      if (po == ieco::kInvalidId || !design.isNetAlive(po)) continue;
      auto oit = outside.find(po);
      if (oit == outside.end()) continue;
      for (ieco::PinId p : oit->second) {
        if (!design.isPinAlive(p)) continue;
        const float hs = timing.pinWorstSlack(p, ieco::CornerMode::kEarly);
        if (std::isfinite(hs)) before_po_ext_holds.emplace_back(p, hs);
      }
    }
  };
  if (opts.verify_opensta) {
    before = sampleCachedBaseline(timing, /*collect_endpoints=*/!opts.shadow);
    const bool base_ok = opts.shadow ? before.validLocal() : before.valid();
    if (!base_ok) {
      before = sample(timing);
      if (!before.valid()) {
        out.reject_reason = "invalid_sta_baseline";
        return out;
      }
    }
    out.sta_wns_before_ps = before.wns();
    out.sta_tns_before_ps = before.tns();
    bt_before = measureBoundaryTiming(design, timing, cone, outside);
    before_r2r_wns_s = opt::detail::computeRawReg2RegSetupWns(design, timing);
    if (opts.allow_branch_aware_repeaters && opts.check_hold) {
      capturePoExternalHolds();
    }
    out.has_cone_po_timing = bt_before.has_po;
    out.cone_po_wns_before_ps = bt_before.has_po ? bt_before.po_wns_ps : 0.0f;
    out.cone_po_tns_before_ps = bt_before.po_tns_ps;
    out.has_pi_side_timing = bt_before.has_pi_side;
    out.pi_side_wns_before_ps = bt_before.has_pi_side ? bt_before.pi_side_wns_ps : 0.0f;
  }
  if (abacus) {
    for (ieco::InstId ci : cone.cone_insts) {
      if (!abacus->removeCell(ci)) {
        out.reject_reason = "abacus_remove_failed";
        return out;
      }
    }
  }
  const auto edit = abc_bridge::spliceConeIntoDesign(design, cone, mc);
  if (!edit.ok || edit.created_insts.size() != mc.nodes.size()) {
    out.reject_reason = "splice_failed:" + edit.message;
    return out;
  }
  const Region created(edit.created_insts.begin(), edit.created_insts.end());
  Nets boundary(cone.pi_nets.begin(), cone.pi_nets.end());
  boundary.insert(cone.po_nets.begin(), cone.po_nets.end());
  if (externalPins(design, created, boundary) != outside ||
      abc_bridge::hasExternalCombinationalReentry(design, timing, created, cone.pi_nets,
                                                  cone.po_nets)) {
    out.reject_reason = "changed_boundary_or_reentry";
    return out;
  }
  for (auto n : boundary) {
    if (abc_bridge::countNetDrivers(design, n) != 1) {
      out.reject_reason = "invalid_boundary_driver";
      return out;
    }
  }
  for (ieco::NetId cn : edit.created_nets) {
    tx.trackCreatedNet(cn);
  }
  nets.insert(edit.created_nets.begin(), edit.created_nets.end());
  for (auto n : nets) {
    if (!design.isNetAlive(n)) continue;
    if (pe->refreshNet(n, true)) continue;
    // A net with no spatial extent has no wire tree.
    auto pos = design.pinLocation(design.netDriverPin(n));
    for (auto p : design.netPins(n)) {
      if (design.isPinAlive(p) && design.pinLocation(p) != pos) {
        out.reject_reason = "rc_refresh_failed";
        return out;
      }
    }
  }
  // Bundled local NLDM drive sizing inside the same transaction BEFORE legalization & final CEC/STA.
  // Syncs real OpenSTA DMP-Ceff + Elmore RC + per-pin hold slacks via TrialScope kLocalProjection!
  if (opts.local_sizing_rounds > 0 && opts.sizing_candidates != nullptr) {
    double pre_size_movable_um2 = -1.0;
    if (abacus && abacus->active()) {
      double spliced_cone_um2 = 0.0;
      for (ieco::InstId ci : edit.created_insts) {
        if (design.isInstAlive(ci)) {
          spliced_cone_um2 += design.masterSize(design.instMaster(ci)).area() / (dbu * dbu);
        }
      }
      pre_size_movable_um2 = abacus->movableAreaUm2() + spliced_cone_um2;
    }
    out.local_resizes = runLocalConeSizing(
        design, timing, *opts.sizing_candidates, edit.created_insts, cone, outside, opts,
        out.orig_area_um2, [&]() { return tx.evaluateLocal(nets).valid; },
        /*is_new_cone=*/true, pre_size_movable_um2);
    // Recompute exact post-sizing mapped cone area.
    double sized_area = 0.0;
    for (ieco::InstId ci : edit.created_insts) {
      if (design.isInstAlive(ci)) {
        sized_area += design.masterSize(design.instMaster(ci)).area() / (dbu * dbu);
      }
    }
    out.mapped_area_um2 = sized_area;
  }
  // Optional incremental Abacus legalization for post-placement / post-CTS resynthesis.
  if (abacus) {
    // Detect collapsed single-point initial placement (common on ABC-mapped cones where all nodes
    // start at cone.centroid_dbu) and gently spread created cells across the original cone's bbox
    // so Abacus does not pile 15+ cells onto one subrow!
    const bool has_orig_bbox = (orig_xmax > orig_xmin || orig_ymax > orig_ymin);
    bool all_same_loc = (edit.created_insts.size() >= 3u);
    if (all_same_loc) {
      const auto p0 = design.instLocation(edit.created_insts.front());
      for (size_t k = 1; k < edit.created_insts.size(); ++k) {
        if (design.instLocation(edit.created_insts[k]) != p0) {
          all_same_loc = false;
          break;
        }
      }
    }
    const size_t n_cr = edit.created_insts.size();
    std::vector<ieco::PointDbu> target_created_locs(n_cr);
    for (size_t k = 0; k < n_cr; ++k) {
      const ieco::InstId ci = edit.created_insts[k];
      if (!design.isInstAlive(ci)) continue;
      auto loc = design.instLocation(ci);
      if (all_same_loc && has_orig_bbox && n_cr > 1u) {
        const double t = static_cast<double>(k) / static_cast<double>(n_cr - 1u);
        const int32_t row_off = static_cast<int32_t>(k % 3u) - 1;
        loc.x = orig_xmin + static_cast<int32_t>(std::llround(t * (orig_xmax - orig_xmin)));
        loc.y = orig_ymin + static_cast<int32_t>(std::llround(t * (orig_ymax - orig_ymin))) +
                row_off * row_h;
      }
      target_created_locs[k] = loc;
    }

    auto tryInsertCreated = [&](std::unordered_map<ieco::InstId, ieco::PointDbu>& plocs,
                                bool apply_to_db) -> bool {
      bool ins_ok = true;
      for (size_t k = 0; k < n_cr; ++k) {
        const ieco::InstId ci = edit.created_insts[k];
        if (!design.isInstAlive(ci)) continue;
        if (!abacus->insertCell(ci, target_created_locs[k].x, target_created_locs[k].y)) {
          ins_ok = false;
          break;
        }
      }
      for (ieco::InstId pi : abacus->pendingInsts()) {
        if (!design.isInstAlive(pi)) continue;
        if (!created.count(pi) && !plocs.count(pi)) {
          plocs[pi] = design.instLocation(pi);
          for (ieco::PinId pin : design.instPins(pi)) {
            if (design.isPinAlive(pin)) {
              const ieco::NetId pn = design.pinNet(pin);
              tx.trackExtraOriginalNet(pn);
              nets.insert(pn);
            }
          }
        }
      }
      if (apply_to_db) abacus->applyPendingToDb();
      return ins_ok;
    };

    abacus->beginTx();
    std::unordered_map<ieco::InstId, ieco::PointDbu> pre_locs;
    bool insert_ok = tryInsertCreated(pre_locs, /*apply_to_db=*/true);
    auto measureMaxDisp = [&]() -> int64_t {
      int64_t md = 0;
      for (const auto& [mi, old_p] : pre_locs) {
        if (!design.isInstAlive(mi)) continue;
        const auto cur = design.instLocation(mi);
        const int64_t d = std::abs(static_cast<int64_t>(cur.x) - old_p.x) +
                          std::abs(static_cast<int64_t>(cur.y) - old_p.y);
        md = std::max(md, d);
      }
      return md;
    };
    auto checkLocalDensity = [&](int64_t cur_max_disp, ieco::PointDbu& out_hot_pt) -> bool {
      if (!(out.mapped_area_um2 > out.orig_area_um2 + 1e-4 &&
            cur_max_disp > static_cast<int64_t>(row_h) * 3 / 2)) {
        return true;
      }
      const double dens_floor = std::max(opts.max_local_density, 0.96);
      const double dens_allow = std::min(1.0 + 1e-6, std::max(dens_floor, pre_max_dens + 0.04));
      for (ieco::InstId ci : edit.created_insts) {
        if (!design.isInstAlive(ci)) continue;
        const auto loc = design.instLocation(ci);
        const double post_dens = abacus->localDensityAt(loc.x, loc.y, dens_half_w, 3);
        if (post_dens > dens_allow && post_dens > pre_max_dens + 0.02) {
          out_hot_pt = loc;
          return false;
        }
      }
      return true;
    };

    const int64_t max_disp_dbu =
        static_cast<int64_t>(std::max(1, opts.max_abacus_disp_rows)) * static_cast<int64_t>(row_h);
    int64_t max_disp = measureMaxDisp();
    ieco::PointDbu hot_pt{orig_xmin, orig_ymin};
    bool legal_ok = insert_ok && abacus->verifyTouchedSubrows() && (max_disp <= max_disp_dbu);
    bool dens_ok = legal_ok && checkLocalDensity(max_disp, hot_pt);

    // Atomic Local Donor-Receiver Area Exchange:
    // When an area-growing candidate triggers local density, displacement, or global utilization
    // pressure on saturated rows, query `enumerateAreaDonors` on the touched subrows (same-VT width downsizes incl. WNS-relative off-critical gates + safe
    // redundant buffer removals) so `delta_A_receiver + sum(delta_A_donors) <= 0` in ONE atomic
    // transaction verified jointly by CEC + OpenSTA!
    const double placeable_check_um2 = analysis::computePlaceableAreaUm2(design);
    const bool pre_util_exceeded =
        (placeable_check_um2 > 0.0) &&
        ((abacus->movableAreaUm2() / placeable_check_um2) > opts.max_utilization);
    if ((!legal_ok || !dens_ok || pre_util_exceeded) && opts.enable_paired_local_reclaim &&
        opts.sizing_candidates != nullptr && out.mapped_area_um2 > out.orig_area_um2 + 1e-4) {
      const double need_um2 = std::max(0.5, 1.15 * (out.mapped_area_um2 - out.orig_area_um2));
      opt::AreaDonorQuery dquery;
      dquery.search_box = {std::min(orig_xmin, hot_pt.x) - dens_half_w,
                           std::min(orig_ymin, hot_pt.y) - 3 * row_h,
                           std::max(orig_xmax, hot_pt.x) + dens_half_w,
                           std::max(orig_ymax, hot_pt.y) + 3 * row_h};
      dquery.focal_pt = hot_pt;
      dquery.touched_row_ys.push_back(hot_pt.y);
      for (const auto& tloc : target_created_locs) {
        if (std::find(dquery.touched_row_ys.begin(), dquery.touched_row_ys.end(), tloc.y) ==
            dquery.touched_row_ys.end()) {
          dquery.touched_row_ys.push_back(tloc.y);
        }
      }
      dquery.target_area_um2 = need_um2;
      dquery.drv_cushion = 0.78f;
      dquery.hold_margin_s = opts.hold_margin_s;
      dquery.check_hold = opts.check_hold;
      dquery.respect_dont_use = opts.sizing_respect_dont_use;
      dquery.allow_buffer_removal = true;
      dquery.allow_wns_relative_donors = true;
      dquery.max_donors = 32u;
      dquery.excluded_insts = &created;
      dquery.protected_nets = &boundary;

      const auto donors =
          opt::enumerateAreaDonors(design, timing, *opts.sizing_candidates, dquery);
      if (!donors.empty()) {
        // Roll back the failed initial Abacus insert cleanly, restore moved neighbors in DesignView,
        // apply subrow-prioritized local donors FIRST, then re-insert created cells cleanly!
        // Reset legal_ok/dens_ok immediately on rollback so a failed or empty donor retry can
        // NEVER leave created cells missing from Abacus while reporting legal_ok == true!
        abacus->rollbackTx();
        legal_ok = false;
        dens_ok = false;
        for (const auto& [mi, old_p] : pre_locs) {
          if (design.isInstAlive(mi)) {
            design.moveInst(mi, old_p, design.instOrient(mi));
          }
        }
        pre_locs.clear();
        abacus->beginTx();
        double reclaimed_um2 = 0.0;
        uint32_t reclaimed_cnt = 0u;
        bool donor_abacus_ok = true;
        for (const auto& donor : donors) {
          if (reclaimed_um2 >= need_um2 || reclaimed_cnt >= 16u) break;
          if (!design.isInstAlive(donor.inst) || created.count(donor.inst)) continue;
          if (donor.kind == opt::AreaDonorKind::kRedundantBufferRemove) {
            bool touches_cone_net = false;
            std::vector<ieco::NetId> dnets;
            for (ieco::PinId pin : design.instPins(donor.inst)) {
              if (!design.isPinAlive(pin)) continue;
              const ieco::NetId pn = design.pinNet(pin);
              if (boundary.count(pn) > 0) {
                touches_cone_net = true;
                break;
              }
              dnets.push_back(pn);
            }
            if (touches_cone_net) continue;
            for (ieco::NetId pn : dnets) {
              tx.trackExtraOriginalNet(pn);
              nets.insert(pn);
            }
            if (!design.removeBuffer(donor.inst)) continue;
            if (!abacus->removeCell(donor.inst)) {
              donor_abacus_ok = false;
              break;
            }
            reclaimed_um2 += donor.released_area_um2;
            ++reclaimed_cnt;
          } else {
            for (ieco::PinId pin : design.instPins(donor.inst)) {
              if (design.isPinAlive(pin)) {
                const ieco::NetId pn = design.pinNet(pin);
                tx.trackExtraOriginalNet(pn);
                nets.insert(pn);
              }
            }
            if (!design.replaceMaster(donor.inst, donor.replacement)) continue;
            const auto nsz = design.masterSize(donor.replacement);
            if (!abacus->resizeCell(donor.inst, nsz.w)) {
              donor_abacus_ok = false;
              break;
            }
            reclaimed_um2 += donor.released_area_um2;
            ++reclaimed_cnt;
          }
        }
        if (donor_abacus_ok && reclaimed_cnt > 0u) {
          for (ieco::InstId pi : abacus->pendingInsts()) {
            if (!design.isInstAlive(pi) || created.count(pi)) continue;
            if (!pre_locs.count(pi)) pre_locs[pi] = design.instLocation(pi);
          }
          abacus->applyPendingToDb();
          const bool reinsert_ok = tryInsertCreated(pre_locs, /*apply_to_db=*/true);
          out.paired_local_reclaims = reclaimed_cnt;
          out.donor_reclaimed_area_um2 = reclaimed_um2;
          max_disp = measureMaxDisp();
          legal_ok = reinsert_ok && abacus->verifyTouchedSubrows() && (max_disp <= max_disp_dbu);
          dens_ok = legal_ok && checkLocalDensity(max_disp, hot_pt);
        }
      }
    }
    if (legal_ok && dens_ok) {
      abacus->commitTx();
    } else {
      abacus->rollbackTx();
    }

    if (!legal_ok) {
      out.reject_reason = "abacus_legal_or_disp";
      return out;
    }
    if (!dens_ok) {
      out.reject_reason = "abacus_local_density";
      return out;
    }
    for (auto n : nets) {
      if (!design.isNetAlive(n)) continue;
      (void)pe->refreshNet(n, true);
    }
  }
  if (golden) {
    std::lock_guard<std::mutex> lk(abc_bridge::abcGlobalMutex());
    out.cec_passed = abc_bridge::verifyLiveSubcircuitEquivalenceLocked(
        design, timing, cone.pi_nets, cone.po_nets, edit.created_insts, golden.get(), &err);
    if (!out.cec_passed) {
      out.reject_reason = "live_sat_cec_failed:" + err;
      return out;
    }
  }
  // The live view contains prior commits plus this trial (including bundled local sizing).
  // Rollbacks release their area automatically, including independent trials in shadow mode.
  const double placeable_um2_t = analysis::computePlaceableAreaUm2(design);
  out.trial_utilization =
      (abacus && abacus->active() && placeable_um2_t > 0.0)
          ? (abacus->movableAreaUm2() / placeable_um2_t)
          : analysis::computePlaceableUtilization(design);
  const bool oversized =
      opts.max_area_ratio > 0 && out.mapped_area_um2 > out.orig_area_um2 * opts.max_area_ratio;
  const bool too_dense = out.trial_utilization > opts.max_utilization;
  if ((oversized || too_dense) && !opts.shadow) {
    out.reject_reason = oversized ? "area_ratio_exceeded" : "utilization_cap_exceeded";
    return out;
  }
  StaSample after;
  BoundaryTiming bt_after;
  auto checkTimingGuards = [&](const StaSample& cur_after, const BoundaryTiming& cur_bt,
                               bool local_screen, std::string& reason_out) -> bool {
    const float wns_tol = local_screen ? 3.0f : 0.0f;
    const double tns_tol = local_screen ? 10.0 : 0.0;
    const float hold_tol_s = local_screen ? 3e-12f : 1e-12f;
    const bool is_local_proj =
        (cur_after.detail.actual_accuracy == ieco::TrialAccuracy::kLocalProjection);
    // kLocalProjection clamps raw_setup_wns <= 0 on setup-met designs; compare against clamped
    // baseline WNS there (and escalate setup-met winners to kFullIncremental below!).
    const float ref_before_wns = is_local_proj ? std::min(0.0f, before.wns()) : before.wns();
    const float ref_init_wns =
        initial ? (is_local_proj ? std::min(0.0f, initial->wns()) : initial->wns()) : 0.0f;
    if (cur_after.wns() < ref_before_wns - opts.max_wns_regression_ps - wns_tol ||
        (initial && cur_after.wns() < ref_init_wns - opts.max_wns_regression_ps - wns_tol)) {
      reason_out = "opensta_wns_regressed";
      return false;
    }
    if (is_local_proj && before.wns() > 0.0f && bt_before.has_po && cur_bt.has_po &&
        cur_bt.po_wns_ps < bt_before.po_wns_ps - opts.max_wns_regression_ps - wns_tol) {
      reason_out = "opensta_wns_regressed";
      return false;
    }
    if (cur_after.tns() <
            before.tns() - static_cast<double>(opts.max_tns_regression_ps) - tns_tol ||
        (initial && cur_after.tns() < initial->tns() -
                                          static_cast<double>(opts.max_tns_regression_ps) -
                                          tns_tol)) {
      reason_out = "opensta_tns_regressed";
      return false;
    }
    const bool side_is_critical =
        bt_before.pi_side_wns_ps < 200.0f &&
        (!bt_before.has_po || bt_before.pi_side_wns_ps < bt_before.po_wns_ps + 150.0f);
    if (opts.max_pi_side_regression_ps > 0.0f && bt_before.has_pi_side && cur_bt.has_pi_side &&
        side_is_critical &&
        cur_bt.pi_side_wns_ps < bt_before.pi_side_wns_ps - opts.max_pi_side_regression_ps - wns_tol) {
      reason_out = "pi_side_branch_regressed";
      return false;
    }
    const auto& a = cur_after.detail.metrics;
    const auto& b = before.detail.metrics;
    if (a.slew_violations > b.slew_violations || a.cap_violations > b.cap_violations ||
        a.fanout_violations > b.fanout_violations) {
      reason_out = "opensta_drv_regressed";
      return false;
    }
    if (opts.check_hold) {
      if (!std::isfinite(a.hold_wns) || !std::isfinite(a.hold_tns) ||
          a.hold_wns < std::min(b.hold_wns, opts.hold_margin_s) - hold_tol_s ||
          a.hold_tns < b.hold_tns - (local_screen ? 10e-12f : 1e-12f)) {
        reason_out = "opensta_hold_regressed";
        return false;
      }
      if (!local_screen && opts.allow_branch_aware_repeaters && !before_po_ext_holds.empty()) {
        for (const auto& [pin, before_hs] : before_po_ext_holds) {
          if (!design.isPinAlive(pin)) {
            reason_out = "po_side_hold_regressed";
            return false;
          }
          const float after_hs = timing.pinWorstSlack(pin, ieco::CornerMode::kEarly);
          if (!std::isfinite(after_hs) ||
              after_hs < std::min(before_hs, opts.hold_margin_s) - 1e-12f) {
            reason_out = "po_side_hold_regressed";
            return false;
          }
        }
      }
    }
    if (!local_screen && std::isfinite(before_r2r_wns_s) &&
        before.wns() < before_r2r_wns_s * 1e12f - 5.0f) {
      const float after_r2r_wns_s = opt::detail::computeRawReg2RegSetupWns(design, timing);
      const float r2r_tol_s = std::max(opts.max_wns_regression_ps, 0.5f) * 1e-12f;
      if (!std::isfinite(after_r2r_wns_s) || after_r2r_wns_s < before_r2r_wns_s - r2r_tol_s) {
        reason_out = "opensta_reg2reg_regressed";
        return false;
      }
    }
    return true;
  };

  const bool local_only_shadow = opts.shadow && opts.shadow_local_only;
  if (opts.verify_opensta) {
    // Stage 1: Fast local-subgraph DMP-Ceff + O(|touched|) DRV screening via TimingView::TrialScope.
    // Rejects ~88-97% of non-winning candidates in ~0.2ms. When `shadow_local_only` is set on
    // large chips, shadow ranking (both Osz and candidates) stays strictly on `kLocalProjection`
    // and only the winning commit (`shadow == false`) escalates to authoritative `kFullIncremental`.
    after.detail = tx.evaluateLocal(nets);
    bt_after = measureBoundaryTiming(design, timing, cone, outside);
    if (local_only_shadow &&
        (!after.validLocal() ||
         after.detail.measured_setup_endpoints != before.detail.measured_setup_endpoints ||
         after.detail.measured_hold_endpoints != before.detail.measured_hold_endpoints)) {
      out.reject_reason = "sta_endpoint_coverage";
      return out;
    }
    bool need_full = !local_only_shadow &&
                     (!after.validLocal() ||
                      after.detail.measured_setup_endpoints != before.detail.measured_setup_endpoints ||
                      after.detail.measured_hold_endpoints != before.detail.measured_hold_endpoints ||
                      (before.wns() > -0.5f));
    if (!need_full) {
      std::string screen_reason;
      const bool screen_ok = checkTimingGuards(after, bt_after, /*local_screen=*/true,
                                               screen_reason);
      bool keep_orig_screen = false;
      if (screen_ok && opts.require_improvement) {
        const bool area_imp_s = out.mapped_area_um2 + 1e-6 < out.orig_area_um2;
        const bool gwns_imp_s = after.wns() > before.wns() + 0.05f;
        const bool gtns_imp_s = after.tns() > before.tns() + 0.5;
        const bool po_any_imp_s =
            bt_before.has_po && bt_after.has_po &&
            (bt_after.po_wns_ps > bt_before.po_wns_ps - 0.5f ||
             bt_after.po_tns_ps > bt_before.po_tns_ps - 2.0);
        const bool pi_side_imp_s =
            bt_before.has_pi_side && bt_after.has_pi_side &&
            bt_after.pi_side_wns_ps > bt_before.pi_side_wns_ps + 0.05f;
        if (!area_imp_s && !gwns_imp_s && !gtns_imp_s && !po_any_imp_s && !pi_side_imp_s) {
          keep_orig_screen = true;
        }
      }
      if (!screen_ok || keep_orig_screen) {
        out.sta_wns_after_ps = after.wns();
        out.sta_tns_after_ps = after.tns();
        out.cone_po_wns_after_ps = bt_after.has_po ? bt_after.po_wns_ps : 0.0f;
        out.cone_po_tns_after_ps = bt_after.po_tns_ps;
        out.pi_side_wns_after_ps = bt_after.has_pi_side ? bt_after.pi_side_wns_ps : 0.0f;
        if (oversized || too_dense) {
          out.reject_reason = oversized ? "area_ratio_exceeded" : "utilization_cap_exceeded";
        } else {
          out.reject_reason = keep_orig_screen ? "keep_original" : screen_reason;
        }
        return out;
      }
      if (!local_only_shadow) need_full = true;
    }
    if (oversized || too_dense) {
      out.sta_wns_after_ps = after.wns();
      out.sta_tns_after_ps = after.tns();
      out.cone_po_wns_after_ps = bt_after.has_po ? bt_after.po_wns_ps : 0.0f;
      out.cone_po_tns_after_ps = bt_after.po_tns_ps;
      out.pi_side_wns_after_ps = bt_after.has_pi_side ? bt_after.pi_side_wns_ps : 0.0f;
      out.reject_reason = oversized ? "area_ratio_exceeded" : "utilization_cap_exceeded";
      return out;
    }
    if (need_full) {
      // Stage 2: Authoritative reversible full-incremental OpenSTA + exact endpoint membership.
      after.detail = tx.evaluateFullIncremental(nets);
      if (!opts.shadow) after.endpoints = timing.measuredEndpointPins();
      bt_after = measureBoundaryTiming(design, timing, cone, outside);
    }
    out.sta_wns_after_ps = after.wns();
    out.sta_tns_after_ps = after.tns();
    out.cone_po_wns_after_ps = bt_after.has_po ? bt_after.po_wns_ps : 0.0f;
    out.cone_po_tns_after_ps = bt_after.po_tns_ps;
    out.pi_side_wns_after_ps = bt_after.has_pi_side ? bt_after.pi_side_wns_ps : 0.0f;
    const bool ep_ok =
        opts.shadow
            ? (after.validLocal() &&
               after.detail.measured_setup_endpoints == before.detail.measured_setup_endpoints &&
               after.detail.measured_hold_endpoints == before.detail.measured_hold_endpoints)
            : (after.valid() && after.endpoints.setup == before.endpoints.setup &&
               after.endpoints.hold == before.endpoints.hold);
    if (!ep_ok) {
      out.reject_reason = "sta_endpoint_coverage";
      return out;
    }
  } else {
    timing.updateIncremental();
  }
  if (oversized || too_dense) {
    out.reject_reason = oversized ? "area_ratio_exceeded" : "utilization_cap_exceeded";
    return out;
  }
  if (opts.verify_opensta && !local_only_shadow) {
    std::string guard_reason;
    if (!checkTimingGuards(after, bt_after, /*local_screen=*/false, guard_reason)) {
      out.reject_reason = guard_reason;
      return out;
    }
  }
  const bool global_wns_imp = out.sta_wns_after_ps > out.sta_wns_before_ps + 0.05f;
  const bool global_tns_imp = out.sta_tns_after_ps > out.sta_tns_before_ps + 0.5;
  const bool area_imp = out.mapped_area_um2 + 1e-6 < out.orig_area_um2;
  const bool cone_po_imp =
      opts.allow_cone_po_improvement && bt_before.has_po && bt_after.has_po &&
      (out.cone_po_wns_after_ps > out.cone_po_wns_before_ps + opts.min_cone_po_gain_ps ||
       (out.cone_po_wns_after_ps >= out.cone_po_wns_before_ps - 0.5f &&
        out.cone_po_tns_after_ps > out.cone_po_tns_before_ps + opts.min_cone_po_gain_ps));
  if (opts.require_improvement &&
      !(global_wns_imp || global_tns_imp || area_imp || cone_po_imp)) {
    out.reject_reason = "keep_original";
    return out;
  }
  out.passed_guards = true;
  if (opts.shadow) return out;
  out.created_insts = edit.created_insts;
  tx.commit();
  out.accepted = true;
  return out;
}

PhyMapConeResynOutcome runCone(ieco::EcoSession& session, const PhyMapLibrary& lib,
                               const abc_bridge::ExtractedCone& cone,
                               const PhyMapConeResynOptions& opts, const StaSample* initial) {
  auto start = Clock::now();
  ieco::MappedCone mapped;
  auto out = evaluateCone(session, cone, opts, initial, [&](PhyMapConeResynOutcome& diag) {
    return generatePhyMapCandidate(session, lib, cone, opts, mapped, diag) ? &mapped : nullptr;
  });
  out.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  if (opts.verbose) {
    std::clog << "[PHYMAP] accepted=" << out.accepted << " passed=" << out.passed_guards
              << " cec=" << out.cec_passed << " reason=" << out.reject_reason
              << " gates=" << out.orig_gates << "->" << out.mapped_gates
              << " area=" << out.orig_area_um2 << "->" << out.mapped_area_um2
              << " trial_util=" << out.trial_utilization << " max_util=" << opts.max_utilization
              << " mapper_slack_ps=" << out.mapper_wns_before_ps << "->" << out.mapper_wns_after_ps
              << " wns_ps=" << out.sta_wns_before_ps << "->" << out.sta_wns_after_ps
              << " tns_ps=" << out.sta_tns_before_ps << "->" << out.sta_tns_after_ps
              << " ms=" << out.elapsed_ms << "\n";
  }
  return out;
}

}  // namespace

namespace {

SegmentWireRcFn buildCapTableSegmentWireRcFn(const ieco::DesignView& design,
                                             const analysis::ParasiticEstimator& parasitics) {
  const auto* ct = parasitics.capTableModel();
  if (!ct || !ct->isLoaded() || ct->numBoundLayers() == 0) return nullptr;
  const double dbu = static_cast<double>(std::max(1, design.dbuPerMicron()));
  const int32_t n_layers = static_cast<int32_t>(ct->numBoundLayers());
  const int32_t h_layer = std::min<int32_t>(1, n_layers - 1);
  const int32_t v_layer = std::min<int32_t>(2, n_layers - 1);
  const double fallback_r_kohm_um = parasitics.effectiveSignalResOhmPerM() * 1e-9;
  const double hr_raw = ct->layerResOhmPerM(h_layer) * 1e-9;
  const double vr_raw = ct->layerResOhmPerM(v_layer) * 1e-9;
  const float r_h = static_cast<float>(hr_raw > 0.0 ? hr_raw : fallback_r_kohm_um);
  const float r_v = static_cast<float>(vr_raw > 0.0 ? vr_raw : fallback_r_kohm_um);
  return [ct, dbu, h_layer, v_layer, r_h, r_v](float x0_um, float y0_um, float x1_um,
                                               float y1_um) -> SegmentWireRc {
    const int32_t x0 = static_cast<int32_t>(std::llround(static_cast<double>(x0_um) * dbu));
    const int32_t y0 = static_cast<int32_t>(std::llround(static_cast<double>(y0_um) * dbu));
    const int32_t x1 = static_cast<int32_t>(std::llround(static_cast<double>(x1_um) * dbu));
    const int32_t y1 = static_cast<int32_t>(std::llround(static_cast<double>(y1_um) * dbu));
    double cap_f = 0.0;
    if (x0 != x1) cap_f += ct->segmentCapF(h_layer, x0, y0, x1, y0, dbu, false);
    if (y0 != y1) cap_f += ct->segmentCapF(v_layer, x1, y0, x1, y1, dbu, false);
    const float dx = std::abs(x1_um - x0_um);
    const float dy = std::abs(y1_um - y0_um);
    return {static_cast<float>(std::max(0.0, cap_f * 1e15)), r_h * dx + r_v * dy};
  };
}

}  // namespace

bool generatePhyMapCandidate(ieco::EcoSession& session, const PhyMapLibrary& lib,
                             const abc_bridge::ExtractedCone& cone,
                             const PhyMapConeResynOptions& opts, ieco::MappedCone& mapped,
                             PhyMapConeResynOutcome& out) {
  if (!lib.valid() || !ownsParasitics(session, opts)) {
    out.reject_reason = "invalid_library_or_parasitics";
    return false;
  }
  PhyAig aig;
  std::string err;
  if (!buildPhyAigFromCone(session.design(), session.timing(), cone, aig, &err)) {
    out.reject_reason = "build_aig_failed:" + err;
    return false;
  }
  auto mapping = opts.map_opts;
  if (opts.use_estimator_wire_rc) {
    mapping.wire_res_kohm_per_um = opts.parasitics->effectiveSignalResOhmPerM() * 1e-9;
    mapping.wire_cap_ff_per_um = opts.parasitics->effectiveSignalCapFPerM() * 1e9;
    if (!mapping.segment_wire_rc_fn && opts.parasitics->hasCapTableModel()) {
      mapping.segment_wire_rc_fn = buildCapTableSegmentWireRcFn(session.design(), *opts.parasitics);
    }
  }
  const auto result = mapPhyAig(aig, lib, mapping);
  if (!result.success) {
    out.reject_reason = "map_failed:" + result.error;
    return false;
  }
  out.est_hpwl_um = result.est_hpwl_um;
  out.mapper_wns_before_ps = result.pass1_wns_ps;
  out.mapper_wns_after_ps = result.final_wns_ps;
  if (!buildIecoMappedCone(session.design(), cone, lib, result, opts.name_prefix, mapped, &err)) {
    out.reject_reason = "build_mapped_cone_failed:" + err;
    return false;
  }
  return true;
}

bool generatePhyMapCandidateFromSeedCone(ieco::EcoSession& session, const PhyMapLibrary& lib,
                                         const abc_bridge::ExtractedCone& cone,
                                         const ieco::MappedCone& seed_mapped,
                                         const PhyMapConeResynOptions& opts,
                                         ieco::MappedCone& mapped,
                                         PhyMapConeResynOutcome& out) {
  if (!lib.valid() || !ownsParasitics(session, opts)) {
    out.reject_reason = "invalid_library_or_parasitics";
    return false;
  }
  PhyAig aig;
  std::string err;
  if (!buildPhyAigFromMappedCone(session.design(), session.timing(), cone, seed_mapped, aig,
                                 &err)) {
    out.reject_reason = "build_seed_aig_failed:" + err;
    return false;
  }
  auto mapping = opts.map_opts;
  if (opts.use_estimator_wire_rc) {
    mapping.wire_res_kohm_per_um = opts.parasitics->effectiveSignalResOhmPerM() * 1e-9;
    mapping.wire_cap_ff_per_um = opts.parasitics->effectiveSignalCapFPerM() * 1e9;
    if (!mapping.segment_wire_rc_fn && opts.parasitics->hasCapTableModel()) {
      mapping.segment_wire_rc_fn = buildCapTableSegmentWireRcFn(session.design(), *opts.parasitics);
    }
  }
  const auto result = mapPhyAig(aig, lib, mapping);
  if (!result.success) {
    out.reject_reason = "map_failed:" + result.error;
    return false;
  }
  out.est_hpwl_um = result.est_hpwl_um;
  out.mapper_wns_before_ps = result.pass1_wns_ps;
  out.mapper_wns_after_ps = result.final_wns_ps;
  if (!buildIecoMappedCone(session.design(), cone, lib, result, opts.name_prefix, mapped, &err)) {
    out.reject_reason = "build_mapped_cone_failed:" + err;
    return false;
  }
  return true;
}

PhyMapConeResynOutcome evaluateMappedCandidate(ieco::EcoSession& session,
                                               const abc_bridge::ExtractedCone& cone,
                                               const ieco::MappedCone& mapped,
                                               const PhyMapConeResynOptions& opts) {
  return evaluateCone(session, cone, opts, nullptr, [&](PhyMapConeResynOutcome&) { return &mapped; });
}

PhyMapConeResynOutcome evaluateOriginalConeWithLocalSizing(ieco::EcoSession& session,
                                                           const abc_bridge::ExtractedCone& cone,
                                                           const PhyMapConeResynOptions& opts) {
  PhyMapConeResynOutcome out;
  out.orig_gates = static_cast<uint32_t>(cone.cone_insts.size());
  out.mapped_gates = out.orig_gates;
  out.orig_area_um2 = cone.orig_physical_area_um2;
  out.mapped_area_um2 = cone.orig_physical_area_um2;

  auto& design = session.design();
  auto& timing = session.timing();
  if (!staAvailable(session, opts) || !cone.valid() || !validGuardLimits(opts) ||
      !ownsParasitics(session, opts)) {
    out.reject_reason = "invalid_baseline_setup";
    return out;
  }
  timing.updateIncremental();
  timing.ensureRequiredsReady();
  Nets nets;
  Outside outside;
  if (!validateBoundary(design, timing, cone, opts, nets, outside, out.orig_area_um2)) {
    out.reject_reason = "invalid_live_boundary";
    return out;
  }
  out.mapped_area_um2 = out.orig_area_um2;
  auto* pe = opts.parasitics;
  auto* abacus = (opts.abacus && opts.abacus->active()) ? opts.abacus : nullptr;
  const double dbu = std::max(1, design.dbuPerMicron());
  ieco::DesignView::ScopedSpeculativeNoPublish no_publish(design);
  ConeTrial tx(session, *pe, cone.cone_insts, nets, abacus);
  StaSample before = sampleCachedBaseline(timing, /*collect_endpoints=*/false);
  if (!before.validLocal()) {
    before = sample(timing);
    if (!before.valid()) {
      out.reject_reason = "invalid_sta_baseline";
      return out;
    }
  }
  const auto bt_before = measureBoundaryTiming(design, timing, cone, outside);
  out.sta_wns_before_ps = out.sta_wns_after_ps = before.wns();
  out.sta_tns_before_ps = out.sta_tns_after_ps = before.tns();
  out.has_cone_po_timing = bt_before.has_po;
  out.cone_po_wns_before_ps = out.cone_po_wns_after_ps =
      bt_before.has_po ? bt_before.po_wns_ps : 0.0f;
  out.cone_po_tns_before_ps = out.cone_po_tns_after_ps = bt_before.po_tns_ps;
  out.has_pi_side_timing = bt_before.has_pi_side;
  out.pi_side_wns_before_ps = out.pi_side_wns_after_ps =
      bt_before.has_pi_side ? bt_before.pi_side_wns_ps : 0.0f;
  const double placeable_um2_t = analysis::computePlaceableAreaUm2(design);
  out.trial_utilization =
      (abacus && abacus->active() && placeable_um2_t > 0.0)
          ? (abacus->movableAreaUm2() / placeable_um2_t)
          : analysis::computePlaceableUtilization(design);
  out.cec_passed = true;
  out.passed_guards = (out.trial_utilization <= opts.max_utilization);

  if (opts.local_sizing_rounds == 0 || opts.sizing_candidates == nullptr || !out.passed_guards) {
    return out;
  }

  std::unordered_map<ieco::InstId, int32_t> orig_widths;
  if (abacus) {
    for (ieco::InstId ci : cone.cone_insts) {
      if (design.isInstAlive(ci)) orig_widths[ci] = design.masterSize(design.instMaster(ci)).w;
    }
  }
  const double pre_size_mov_um2 = (abacus && abacus->active()) ? abacus->movableAreaUm2() : -1.0;
  const uint32_t resizes = runLocalConeSizing(
      design, timing, *opts.sizing_candidates, cone.cone_insts, cone, outside, opts,
      out.orig_area_um2, [&]() { return tx.evaluateLocal(nets).valid; },
      /*is_new_cone=*/false, pre_size_mov_um2);
  if (resizes == 0) return out;
  if (abacus) {
    bool leg_ok = true;
    for (ieco::InstId ci : cone.cone_insts) {
      if (!design.isInstAlive(ci)) continue;
      const int32_t nw = design.masterSize(design.instMaster(ci)).w;
      auto it = orig_widths.find(ci);
      if (it != orig_widths.end() && nw != it->second) {
        if (!abacus->resizeCell(ci, nw)) {
          leg_ok = false;
          break;
        }
      }
    }
    if (!leg_ok) return out;
    for (ieco::InstId pi : abacus->pendingInsts()) {
      if (!design.isInstAlive(pi)) continue;
      for (ieco::PinId pin : design.instPins(pi)) {
        if (design.isPinAlive(pin)) {
          const ieco::NetId pn = design.pinNet(pin);
          tx.trackExtraOriginalNet(pn);
          nets.insert(pn);
        }
      }
    }
    abacus->applyPendingToDb();
    if (!abacus->verifyTouchedSubrows()) return out;
    for (auto n : nets) {
      if (design.isNetAlive(n)) (void)pe->refreshNet(n, true);
    }
  }
  double sized_area = 0.0;
  for (ieco::InstId ci : cone.cone_insts) {
    if (design.isInstAlive(ci)) {
      sized_area += design.masterSize(design.instMaster(ci)).area() / (dbu * dbu);
    }
  }
  const double trial_util =
      (abacus && abacus->active() && placeable_um2_t > 0.0)
          ? (abacus->movableAreaUm2() / placeable_um2_t)
          : analysis::computePlaceableUtilization(design);
  // Use symmetric kLocalProjection for Osz when `shadow_local_only` is enabled on large chips;
  // otherwise keep authoritative kFullIncremental for bit-exact small/medium-chip Osz parity.
  const bool local_only_shadow = opts.shadow && opts.shadow_local_only;
  StaSample after;
  after.detail = local_only_shadow ? tx.evaluateLocal(nets) : tx.evaluateFullIncremental(nets);
  const auto bt_after = measureBoundaryTiming(design, timing, cone, outside);
  const bool drv_ok = after.validLocal() &&
                      (local_only_shadow ||
                       (after.detail.complete_requireds && after.detail.complete_drv)) &&
                      after.detail.metrics.slew_violations <= before.detail.metrics.slew_violations &&
                      after.detail.metrics.cap_violations <= before.detail.metrics.cap_violations &&
                      after.detail.metrics.fanout_violations <= before.detail.metrics.fanout_violations;
  const float hold_tol_s = local_only_shadow ? 3e-12f : 1e-12f;
  const float hold_tns_tol_s = local_only_shadow ? 10e-12f : 1e-12f;
  const bool hold_ok =
      !opts.check_hold ||
      (std::isfinite(after.detail.metrics.hold_wns) &&
       std::isfinite(after.detail.metrics.hold_tns) &&
       after.detail.metrics.hold_wns >=
           std::min(before.detail.metrics.hold_wns, opts.hold_margin_s) - hold_tol_s &&
       after.detail.metrics.hold_tns >= before.detail.metrics.hold_tns - hold_tns_tol_s);
  const bool side_is_critical =
      bt_before.pi_side_wns_ps < 200.0f &&
      (!bt_before.has_po || bt_before.pi_side_wns_ps < bt_before.po_wns_ps + 150.0f);
  const float side_tol_ps = local_only_shadow ? 3.0f : 0.0f;
  const bool side_ok =
      !(opts.max_pi_side_regression_ps > 0.0f && bt_before.has_pi_side && bt_after.has_pi_side &&
        side_is_critical &&
        bt_after.pi_side_wns_ps < bt_before.pi_side_wns_ps - opts.max_pi_side_regression_ps - side_tol_ps);
  const bool util_ok = trial_util <= opts.max_utilization &&
                       (!(opts.max_area_ratio > 0.0) ||
                        sized_area <= out.orig_area_um2 * opts.max_area_ratio);
  const bool is_local_proj =
      (after.detail.actual_accuracy == ieco::TrialAccuracy::kLocalProjection);
  const float ref_before_wns = is_local_proj ? std::min(0.0f, before.wns()) : before.wns();
  const float wns_tol_ps = local_only_shadow ? 3.0f : 0.0f;
  const double tns_tol_ps = local_only_shadow ? 10.0 : 0.0;
  const bool improved_or_equal =
      after.wns() >= ref_before_wns - opts.max_wns_regression_ps - wns_tol_ps &&
      after.tns() >= before.tns() - static_cast<double>(opts.max_tns_regression_ps) - tns_tol_ps &&
      (!bt_before.has_po || !bt_after.has_po ||
       bt_after.po_wns_ps >= bt_before.po_wns_ps - 0.5f);
  if (drv_ok && hold_ok && side_ok && util_ok && improved_or_equal) {
    out.local_resizes = resizes;
    out.mapped_area_um2 = sized_area;
    out.trial_utilization = trial_util;
    out.sta_wns_after_ps = after.wns();
    out.sta_tns_after_ps = after.tns();
    out.cone_po_wns_after_ps = bt_after.has_po ? bt_after.po_wns_ps : 0.0f;
    out.cone_po_tns_after_ps = bt_after.po_tns_ps;
    out.pi_side_wns_after_ps = bt_after.has_pi_side ? bt_after.pi_side_wns_ps : 0.0f;
  }
  // ConeTrial destructor automatically rolls back the shadow original-sizing trial.
  return out;
}

PhyMapConeResynOutcome resynthesizeConeWithPhyMap(ieco::EcoSession& session,
                                                  const PhyMapLibrary& lib,
                                                  const abc_bridge::ExtractedCone& cone,
                                                  const PhyMapConeResynOptions& opts) {
  return runCone(session, lib, cone, opts, nullptr);
}

PhyMapResynSummary runPhyMapResyn(ieco::EcoSession& session, const PhyMapResynOptions& opts) {
  const auto t0 = Clock::now();
  PhyMapResynSummary sum;

  auto& design = session.design();
  auto& timing = session.timing();
  if (!validGuardLimits(opts.cone_opts)) {
    sum.error = "invalid_guard_limits";
    return sum;
  }
  if (!staAvailable(session, opts.cone_opts) || !ownsParasitics(session, opts.cone_opts)) {
    sum.error = "missing_live_timing_or_parasitics";
    return sum;
  }
  const auto initial = sample(timing);
  if (opts.cone_opts.verify_opensta && !initial.valid()) {
    sum.error = "invalid_sta_baseline";
    return sum;
  }
  sum.sta_wns_before_ps = initial.wns();
  sum.utilization_before = analysis::computePlaceableUtilization(design);
  sum.utilization_after = sum.utilization_before;

  const PhyMapLibrary lib = buildPhyMapLibraryFromIeco(design, timing, opts.lib_opts);
  if (!lib.valid()) {
    sum.error = "failed_to_build_phymap_library";
    return sum;
  }

  // Collect combinational seed instances sorted by worst late slack ascending.
  struct SeedCand {
    ieco::InstId inst;
    float slack_ps;
  };
  std::vector<SeedCand> seeds;
  for (ieco::InstId iid = 0; iid < design.numInstSlots(); ++iid) {
    if (!design.isInstAlive(iid) || design.isInstFixed(iid) || design.isInstProtected(iid))
      continue;
    const ieco::MasterId mid = design.instMaster(iid);
    if (!design.isMasterCore(mid) || timing.isMasterSequential(mid) ||
        timing.isMasterClockGating(mid) || timing.isMasterThreeState(mid)) {
      continue;
    }
    if (opts.protect_hfn_repeaters &&
        abc_bridge::isProtectedHfnRepeater(design, timing, iid, true, true)) {
      continue;
    }
    float best_sl = 1e30f;
    for (ieco::PinId p : design.instPins(iid)) {
      if (!design.isPinAlive(p) || design.pinDir(p) != ieco::PinDir::kOutput) continue;
      if (opts.cone_opts.max_internal_fanout &&
          design.netPins(design.pinNet(p)).size() > size_t(opts.cone_opts.max_internal_fanout) + 1)
        continue;
      const float sl_s = timing.pinWorstSlack(p, ieco::CornerMode::kLate);
      if (std::isfinite(sl_s) && std::abs(sl_s) < 1e-3f) {
        best_sl = std::min(best_sl, sl_s * 1e12f);
      }
    }
    if (best_sl <= opts.seed_slack_margin_ps) {
      seeds.push_back({iid, best_sl});
    }
  }
  std::sort(seeds.begin(), seeds.end(), [](const SeedCand& a, const SeedCand& b) {
    return a.slack_ps != b.slack_ps ? a.slack_ps < b.slack_ps : a.inst < b.inst;
  });

  std::unordered_set<ieco::InstId> touched;
  for (const auto& sc : seeds) {
    if (sum.cones_tried >= opts.max_cones) {
      sum.hit_limit = true;
      std::clog << "[PHYMAP] WARN max_cones reached: " << sum.cones_tried << "\n";
      break;
    }
    if (!design.isInstAlive(sc.inst) || touched.count(sc.inst) > 0) continue;

    abc_bridge::ConeExtractOptions copt;
    copt.max_fanin_hops = opts.max_fanin_hops;
    copt.max_cone_insts = opts.max_cone_insts;
    copt.max_pi_count = opts.max_pi_count;
    copt.allow_multi_output_cone = true;
    copt.exclude_hfn_inv_trees = opts.protect_hfn_repeaters;
    copt.exclude_hfn_buf_trees = opts.protect_hfn_repeaters;
    copt.require_convex_boundary = true;

    const std::array<ieco::InstId, 1> seed_arr{sc.inst};
    const auto cone = abc_bridge::collectCombinationalCone(design, timing, seed_arr, copt);
    if (!cone.valid() || cone.cone_insts.size() < 2) continue;

    // Skip overlapping cones already processed in this pass.
    bool overlaps = false;
    for (ieco::InstId ci : cone.cone_insts) {
      if (touched.count(ci) > 0) {
        overlaps = true;
        break;
      }
    }
    if (overlaps) continue;

    ++sum.cones_tried;
    PhyMapConeResynOptions cone_opts = opts.cone_opts;
    cone_opts.name_prefix = opts.cone_opts.name_prefix + "_c" + std::to_string(sum.cones_tried);
    cone_opts.protect_hfn_repeaters = opts.protect_hfn_repeaters;
    const auto res = runCone(session, lib, cone, cone_opts, &initial);
    if (res.passed_guards) ++sum.cones_passed_guards;
    if (!res.reject_reason.empty()) ++sum.rejection_counts[res.reject_reason];
    if (res.cec_passed) ++sum.cones_cec_passed;
    if (res.accepted) {
      touched.insert(res.created_insts.begin(), res.created_insts.end());
      ++sum.cones_accepted;
      sum.total_orig_gates += res.orig_gates;
      sum.total_mapped_gates += res.mapped_gates;
      sum.total_area_delta_um2 += (res.mapped_area_um2 - res.orig_area_um2);
    }
  }

  timing.updateIncremental();
  sum.sta_wns_after_ps = sample(timing).wns();
  sum.utilization_after = analysis::computePlaceableUtilization(design);
  sum.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  sum.ok = true;
  return sum;
}

}  // namespace ecc_placeopt::phymap
