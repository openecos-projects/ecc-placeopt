// SPDX-License-Identifier: Apache-2.0
#include "ecc_placeopt/opt/resyn/module_a_electrical.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <utility>

#include "ecc_placeopt/db/abc_bridge/cone_extractor.hpp"

namespace ecc_placeopt::opt {
namespace {
using namespace ieco;
constexpr auto late = CornerMode::kLate;
constexpr std::array transitions{RiseFall::kRise, RiseFall::kFall};

bool validTime(double s) { return std::isfinite(s) && std::abs(s) < 1e-3; }

bool eligible(const DesignView& d, const TimingView& t, InstId id) {
  if (!d.isInstAlive(id) || d.isInstFixed(id) || d.isInstProtected(id)) return false;
  const auto m = d.instMaster(id);
  if (!d.isMasterCore(m) || t.isMasterSequential(m) || t.isMasterThreeState(m) ||
      t.isMasterClockGating(m) || abc_bridge::isProtectedHfnRepeater(d, t, id, true, true))
    return false;
  for (auto pin : d.instPins(id)) {
    const auto net = d.pinNet(pin);
    if (!d.isNetAlive(net) || d.isDontTouchNet(net) || d.isClockNet(net) || t.isClockNet(net))
      return false;
  }
  return true;
}

// Cost of changing this gate's input pin cap, charged to the preceding driver.
// No geometric wire term is added: netTotalCap already includes Steiner RC.
double driverSlope(const DesignView& d, const TimingView& t, PinId driver, RiseFall rf) {
  if (!d.isPinAlive(driver) || d.pinIsIoPort(driver)) return 0;
  const InstId id = d.pinInst(driver);
  const MasterId m = d.instMaster(id);
  const float load = t.netTotalCap(d.pinNet(driver), late);
  if (!std::isfinite(load) || load <= 0) return 0;
  const float step = std::max(0.25e-15f, 0.05f * load);
  const float low = std::max(0.0f, load - step);
  double worst = 0;
  for (auto ip : d.instPins(id)) {
    if (d.pinDir(ip) != PinDir::kInput || (t.isMasterSequential(m) && !t.isClockPin(ip))) continue;
    const float slew =
        std::max(t.pinSlew(ip, late, RiseFall::kRise), t.pinSlew(ip, late, RiseFall::kFall));
    if (!validTime(slew) || slew <= 0) continue;
    const auto lo =
        t.predictCellArc(m, d.pinTermName(ip), d.pinTermName(driver), low, slew, late, rf);
    const auto hi =
        t.predictCellArc(m, d.pinTermName(ip), d.pinTermName(driver), load + step, slew, late, rf);
    if (lo.valid && hi.valid)
      worst = std::max(worst, double(hi.delay_s - lo.delay_s) / (load + step - low));
  }
  return worst;
}

bool sameFunction(const MasterCandidateInfo& a, const MasterCandidateInfo& b) {
  return a.has_truth_table && b.has_truth_table && a.truth_table == b.truth_table &&
         a.sorted_input_terms == b.sorted_input_terms && a.output_term == b.output_term &&
         !a.is_delay_cell && !b.is_delay_cell;
}

struct InputArc {
  PinId pin;
  RiseFall rf;
  float arrival, slew, cap;
  double slope;
  bool positive = false, negative = false;
};

MasterId selectDrive(const DesignView& d, const TimingView& t, const CellCandidates& cells,
                     InstId id) {
  const auto orig = d.instMaster(id);
  const auto* ci = cells.info(orig);
  if (!ci || !ci->has_truth_table || ci->num_inputs > 6 ||
      ci->sorted_input_terms.size() != ci->num_inputs || ci->is_delay_cell || !eligible(d, t, id))
    return orig;
  const auto out = d.findInstPin(id, ci->output_term);
  if (!d.isPinAlive(out)) return orig;
  const float load = t.netTotalCap(d.pinNet(out), late);
  if (!std::isfinite(load) || load <= 0) return orig;

  std::vector<InputArc> inputs;
  for (size_t i = 0; i < ci->sorted_input_terms.size(); ++i) {
    const auto ip = d.findInstPin(id, ci->sorted_input_terms[i]);
    if (!d.isPinAlive(ip)) return orig;
    const auto driver = d.netDriverPin(d.pinNet(ip));
    for (auto rf : transitions) {
      const float a = t.pinArrival(ip, late, rf), s = t.pinSlew(ip, late, rf);
      if (!validTime(a) || !validTime(s) || s <= 0) continue;
      InputArc arc{ip, rf, a, s, t.pinInputCap(ip, late, rf), driverSlope(d, t, driver, rf)};
      const unsigned bit = 1u << i;
      for (unsigned row = 0; row < (1u << ci->num_inputs); ++row) {
        if (row & bit) continue;
        const bool lo = (ci->truth_table >> row) & 1u;
        const bool hi = (ci->truth_table >> (row | bit)) & 1u;
        arc.positive |= !lo && hi;
        arc.negative |= lo && !hi;
      }
      inputs.push_back(arc);
    }
  }
  if (inputs.empty()) return orig;
  auto cost = [&](const MasterCandidateInfo& c) {
    const float max_c = t.masterMaxCap(c.master, c.output_term);
    if (max_c > 0 && load > max_c) return std::numeric_limits<double>::infinity();
    double worst = -std::numeric_limits<double>::infinity();
    for (const auto& ip : inputs) {
      const auto term = d.pinTermName(ip.pin);
      const double delta = t.masterPinCap(c.master, term, late, ip.rf) - ip.cap;
      for (auto rf : transitions) {
        if (rf == ip.rf ? !ip.positive : !ip.negative) continue;
        const auto pred = t.predictCellArc(c.master, term, c.output_term, load, ip.slew, late, rf);
        if (!pred.valid || !validTime(pred.delay_s) || !validTime(pred.slew_s))
          return std::numeric_limits<double>::infinity();
        const auto max_slew = t.masterMaxSlew(c.master, c.output_term);
        if (max_slew > 0 && pred.slew_s > max_slew) return std::numeric_limits<double>::infinity();
        // Use the slew penalty only for screening. The final timing pass propagates the full slew.
        worst = std::max(worst, ip.arrival + delta * ip.slope + pred.delay_s + 0.15 * pred.slew_s);
      }
    }
    return worst;
  };
  MasterId best = orig;
  double best_cost = cost(*ci);
  for (auto m : cells.equivMasters(orig)) {
    const auto* c = cells.info(m);
    if (m == orig || !c || d.isDontUseMaster(m) || !sameFunction(*ci, *c) ||
        c->vt_rank < ci->vt_rank || d.masterSize(m).h != d.masterSize(orig).h)
      continue;
    const double next = cost(*c);
    if (!std::isfinite(next)) continue;
    if (next + 0.5e-12 < best_cost ||
        (next <= best_cost && c->area_dbu2 < cells.info(best)->area_dbu2)) {
      best_cost = next;
      best = m;
    }
  }
  return best;
}

}  // namespace

ElectricalPivots rankElectricalPivots(const ieco::DesignView& d, const ieco::TimingView& t,
                                      const analysis::TechDesignScale& scale,
                                      const CellCandidates& cells,
                                      const std::vector<AnalyzedSetupPath>& paths) {
  ElectricalPivots pivots;
  if (paths.empty()) return pivots;
  const auto buffers = cells.repeaterCandidates(false);
  double worst = paths.front().path.slack_s;
  for (const auto& p : paths) worst = std::min(worst, p.path.slack_s);
  std::unordered_map<InstId, std::unordered_set<PinId>> covered;
  for (const auto& ap : paths) {
    const auto& path = ap.path;
    for (const auto& arc : path.arcs) {
      if (arc.is_wire || arc.is_clock_to_q || !d.isPinAlive(arc.to) || !d.isPinAlive(arc.from))
        continue;
      const InstId id = d.pinInst(arc.to);
      if (id == kInvalidId || id != d.pinInst(arc.from) ||
          !covered[id].insert(path.capture_data_pin).second)
        continue;
      const auto* ci = cells.info(d.instMaster(id));
      if (!ci || !ci->has_truth_table || ci->is_buffer || ci->is_inverter || ci->is_delay_cell ||
          !eligible(d, t, id))
        continue;
      auto& p = pivots[id];
      p.weight += std::exp((worst - path.slack_s) / 75e-12);
      if (p.endpoint != kInvalidId && p.slack_s <= path.slack_s) continue;
      p.endpoint = path.capture_data_pin;
      p.slack_s = path.slack_s;
      p.arc = arc;
    }
  }
  for (auto& [id, p] : pivots) {
    const auto& arc = p.arc;
    const auto m = d.instMaster(id);
    const float load = t.netTotalCap(d.pinNet(arc.to), late);
    const float slew = t.pinSlew(arc.from, late, arc.from_rf);
    const auto pred = [&](float c) {
      return t.predictCellArc(m, d.pinTermName(arc.from), d.pinTermName(arc.to), c, slew, late,
                              arc.to_rf);
    };
    if (!validTime(slew) || slew <= 0 || !std::isfinite(load) || load <= 0) continue;
    const auto base = pred(load);
    if (!base.valid || !validTime(base.delay_s)) continue;
    const float step = std::max(0.25e-15f, 0.05f * load), low = std::max(0.0f, load - step);
    const auto lo = pred(low), hi = pred(load + step);
    if (lo.valid && hi.valid)
      p.slope_ps_ff = std::max(0.0, double(hi.delay_s - lo.delay_s) / (load + step - low) * 1e-3);
    p.load_ff = load * 1e15;
    const auto light = pred(std::min(load, std::max(1e-15f, scale.c_typ)));
    if (light.valid) p.load_penalty_ps = std::max(0.0, (base.delay_s - light.delay_s) * 1e12);
    // Two row heights of local wire for the initial driver-to-buffer estimate.
    const float stub = std::max(0.25e-15f, 0.1f * scale.c_wire_base);
    for (const auto& b : buffers) {
      if (!b.has_truth_table || b.truth_table != 2u || b.num_inputs != 1 || b.is_delay_cell ||
          d.isDontUseMaster(b.master) || (b.max_cap_f > 0 && b.max_cap_f < load))
        continue;
      const auto& pin = b.sorted_input_terms.front();
      const float new_load = t.masterPinCap(b.master, pin, late, arc.to_rf) + stub;
      if (new_load >= load) continue;
      const auto first = pred(new_load);
      if (!first.valid || first.slew_s <= 0) continue;
      const auto last =
          t.predictCellArc(b.master, pin, b.output_term, load, first.slew_s, late, arc.to_rf);
      if (!last.valid) continue;
      const double saving = (base.delay_s - first.delay_s - last.delay_s) * 1e12;
      if (saving > p.buffer_gain_ps) {
        p.buffer = b.master;
        p.buffer_gain_ps = saving;
      }
    }
    const double effort = std::min(p.load_penalty_ps, p.slope_ps_ff * p.load_ff);
    p.score_ps = std::max(p.buffer_gain_ps, effort) * (1 + 0.3 * std::log2(1 + p.weight));
  }
  return pivots;
}

bool sizeResynWindow(analysis::LocalConeEvaluator& eval,
                     analysis::LocalConeEvaluator::TrialScope& trial, const CellCandidates& cells,
                     std::span<const ieco::InstId> created, std::span<const ieco::NetId> affected,
                     int64_t max_disp_dbu, bool& failed_abacus) {
  auto& d = eval.design();
  auto& t = eval.timing();
  auto* abacus = eval.abacus();
  if (!abacus) return false;
  std::unordered_map<InstId, size_t> idx;
  for (size_t i = 0; i < created.size(); ++i) idx.emplace(created[i], i);
  std::vector<size_t> indegree(created.size());
  std::vector<std::vector<size_t>> succ(created.size());
  for (size_t i = 0; i < created.size(); ++i) {
    for (auto pin : d.instPins(created[i])) {
      if (d.pinDir(pin) != PinDir::kInput) continue;
      const auto drv = d.netDriverPin(d.pinNet(pin));
      if (!d.isPinAlive(drv) || d.pinIsIoPort(drv)) continue;
      auto it = idx.find(d.pinInst(drv));
      if (it == idx.end()) continue;
      ++indegree[i];
      succ[it->second].push_back(i);
    }
  }
  std::vector<size_t> order;
  for (size_t i = 0; i < created.size(); ++i)
    if (!indegree[i]) order.push_back(i);
  for (size_t i = 0; i < order.size(); ++i)
    for (auto j : succ[order[i]])
      if (--indegree[j] == 0) order.push_back(j);
  if (order.size() != created.size()) return false;
  for (int round = 0; round < 3; ++round) {
    // Wave 2A-4: Synchronize newly created cone pins via fast local-subgraph DMP-Ceff trial eval
    // (the caller runs authoritative evaluateFullIncremental before committing!).
    const auto snapshot = trial.evaluateTrial({}, affected);
    if (!snapshot.validity.ok(t.hasDualCorner())) return false;
    std::reverse(order.begin(), order.end());
    bool changed = false;
    // Read one consistent STA snapshot, then mutate the database as a batch.
    std::vector<std::pair<InstId, MasterId>> choices;
    for (size_t i : order) {
      const auto id = created[i];
      choices.emplace_back(id, selectDrive(d, t, cells, id));
    }
    for (auto [id, chosen] : choices) {
      const auto old = d.instMaster(id);
      if (chosen == old) continue;
      if (!d.replaceMaster(id, chosen)) return false;
      const int width = d.masterSize(chosen).w;
      if (width != d.masterSize(old).w && !abacus->resizeCell(id, width)) {
        failed_abacus = true;
        return false;
      }
      changed = true;
    }
    if (!changed) break;
    for (auto id : abacus->pendingInsts()) trial.trackAllIncidentOriginalNets(id);
    if (!trial.flushAbacusMoves(nullptr, max_disp_dbu)) {
      failed_abacus = true;
      return false;
    }
  }
  return true;
}

bool tryElectricalRepair(analysis::LocalConeEvaluator& eval, const analysis::TechDesignScale& scale,
                         const CellCandidates& cells, const ElectricalPivots& pivots,
                         const AndOrRestructureOptions& opts, AndOrRestructureResult& result,
                         std::unordered_set<ieco::InstId>& tried, int64_t max_disp_dbu,
                         bool early_probe) {
  auto& d = eval.design();
  auto& t = eval.timing();
  auto* ab = eval.abacus();
  if (!ab || !ab->active()) return false;
  const auto row = std::max(1, scale.row_h_dbu);
  const double dbu = std::max(1, d.dbuPerMicron());
  std::vector<InstId> order;
  for (const auto& [id, p] : pivots)
    if (p.score_ps >= 12 && !tried.count(id)) order.push_back(id);
  std::sort(order.begin(), order.end(), [&](InstId a, InstId b) {
    const auto& x = pivots.at(a);
    const auto& y = pivots.at(b);
    const double sx = x.score_ps - x.slack_s * 1e12, sy = y.score_ps - y.slack_s * 1e12;
    return sx != sy ? sx > sy : a < b;
  });
  const unsigned limit = early_probe ? 3 : 12;
  auto outOfBudget = [&]() {
    return result.trials_evaluated >= opts.max_trials || result.electrical_trials >= limit;
  };
  for (auto id : order) {
    if (outOfBudget() || tried.size() >= 32) break;
    const auto& p = pivots.at(id);
    const auto net = d.pinNet(p.arc.to);
    if (d.netDriverPin(net) != p.arc.to || abc_bridge::countNetDrivers(d, net) != 1) continue;
    std::vector<PinId> loads;
    bool safe = true;
    for (auto pin : d.netPins(net)) {
      if (pin == p.arc.to) continue;
      if (!d.isPinAlive(pin) || d.pinIsIoPort(pin) || d.pinDir(pin) != PinDir::kInput ||
          t.isClockPin(pin) || d.isInstProtected(d.pinInst(pin))) {
        safe = false;
        break;
      }
      loads.push_back(pin);
    }
    if (!safe || loads.empty() || loads.size() > 32) continue;

    // Large receiver pins can dominate a weak driver's load. Try a same-function
    // downsize first, including single-sink receivers off the worst path.
    InstId receiver = kInvalidId;
    MasterId smaller = kInvalidId;
    float saved_cap = 0;
    for (auto pin : loads) {
      const auto rid = d.pinInst(pin);
      const float old_cap = t.pinInputCap(pin, late, p.arc.to_rf);
      if (old_cap <= saved_cap || old_cap * p.slope_ps_ff * 1e15 < 8 || !eligible(d, t, rid))
        continue;
      const auto old = d.instMaster(rid);
      const auto* info = cells.info(old);
      if (!info || !info->has_truth_table || info->is_delay_cell) continue;
      const auto candidate = selectDrive(d, t, cells, rid);
      if (candidate == old || d.masterSize(candidate).w > d.masterSize(old).w) continue;
      const float reduction =
          old_cap - t.masterPinCap(candidate, d.pinTermName(pin), late, p.arc.to_rf);
      if (reduction > saved_cap && reduction * p.slope_ps_ff * 1e15 >= 5) {
        saved_cap = reduction;
        receiver = rid;
        smaller = candidate;
      }
    }
    const auto* driver = cells.info(d.instMaster(id));
    if (early_probe && receiver == kInvalidId && driver && driver->num_inputs >= 3) continue;
    tried.insert(id);
    for (bool trim : {true, false}) {
      if (trim && receiver == kInvalidId) continue;
      if (outOfBudget()) break;
      const auto target = trim ? smaller : p.buffer;
      if (!trim && (target == kInvalidId || p.buffer_gain_ps < 10 || opts.max_net_gate_growth < 1))
        continue;
      if (!trim && loads.size() == 1 && t.isMasterBuffer(d.instMaster(d.pinInst(loads[0]))))
        continue;
      const auto* target_info = cells.info(target);
      if (!target_info || !target_info->has_truth_table || d.isDontUseMaster(target)) continue;
      if (!trim && (!target_info->is_buffer || target_info->num_inputs != 1 ||
                    target_info->truth_table != 2))
        continue;
      const auto old_receiver = trim ? d.instMaster(receiver) : kInvalidId;
      const double area_delta = (double(d.masterSize(target).area()) -
                                 (trim ? double(d.masterSize(old_receiver).area()) : 0.0)) /
                                (dbu * dbu);
      if ((opts.use_area_budget || opts.max_area_growth_um2 > 0) &&
          result.net_area_delta_um2 + area_delta > opts.max_area_growth_um2)
        continue;
      std::vector<InstId> seeds{id};
      std::vector<NetId> nets{net};
      std::vector<PinId> watched = loads;
      watched.push_back(p.endpoint);
      if (trim) {
        seeds.push_back(receiver);
        for (auto pin : d.instPins(receiver)) {
          const auto other = d.pinNet(pin);
          if (other != net) nets.push_back(other);
          if (d.pinDir(pin) == PinDir::kOutput)
            for (auto sink : d.netPins(other))
              if (sink != pin) watched.push_back(sink);
        }
      }
      const auto base = eval.measureAuthoritativeBaseline(watched, nets);
      if (!base.validity.ok(opts.check_hold) || !base.validity.requireds_complete ||
          !base.validity.drv_complete)
        continue;
      const float before = t.pinWorstSlack(p.endpoint, late);
      const auto center = d.instLocation(trim ? receiver : id);
      const double initial_density = ab->localDensityAt(center.x, center.y, 6 * row, 3);
      ++result.trials_evaluated;
      ++result.electrical_trials;
      bool ok = false;
      {
        analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, nets);
        for (auto seed : seeds) trial.trackAllIncidentOriginalNets(seed);
        auto apply = [&]() {
          InstId changed = receiver;
          if (trim) {
            if (!d.replaceMaster(receiver, target)) return false;
            if (d.masterSize(target).w != d.masterSize(old_receiver).w &&
                !ab->resizeCell(receiver, d.masterSize(target).w))
              return false;
          } else {
            BufferInsertionOptions ins;
            ins.location = d.pinLocation(p.arc.to);
            ins.buffer_name_prefix = "a1_buf";
            ins.net_name_prefix = "a1_branch";
            const auto edit = d.insertBuffer(net, loads, target, ins);
            if (!edit.ok()) return false;
            trial.trackCreatedNet(edit.output_net);
            nets.push_back(edit.output_net);
            changed = edit.buffer;
            if (d.pinNet(edit.input_pin) != net ||
                d.netDriverPin(edit.output_net) != edit.output_pin ||
                d.netPins(edit.output_net).size() != loads.size() + 1 || d.netPins(net).size() != 2)
              return false;
            for (auto sink : loads)
              if (d.pinNet(sink) != edit.output_net) return false;
            const auto loc = d.instLocation(changed);
            if (!ab->insertCell(changed, loc.x, loc.y)) return false;
          }
          for (auto moved : ab->pendingInsts()) trial.trackAllIncidentOriginalNets(moved);
          if (!trial.flushAbacusMoves(nullptr, max_disp_dbu) || !ab->verifyTouchedSubrows() ||
              trial.movedAbacusInstCount() > opts.max_moved_old_insts ||
              trial.totalAbacusDisplacementDbu() > int64_t(trial.movedAbacusInstCount()) * 4 * row)
            return false;
          const auto loc = d.instLocation(changed);
          return ab->localDensityAt(loc.x, loc.y, 6 * row, 3) <=
                 std::max(opts.max_local_density, initial_density);
        };
        if (!apply()) {
          ++result.rejected_legal;
        } else {
          // Wave 2A-4: Two-stage exact gate — fast kLocalProjection screen first, escalating
          // ONLY passing repairs to authoritative kFullIncremental before commit!
          const auto fast = trial.evaluateTrial(watched, nets);
          const float fdelta = t.pinWorstSlack(p.endpoint, late) - before;
          const bool fast_drv =
              fast.validity.ok(opts.check_hold) &&
              fast.global_slew_vios <= base.global_slew_vios &&
              fast.global_cap_vios <= base.global_cap_vios &&
              fast.global_fanout_vios <= base.global_fanout_vios &&
              fast.local_slew_vios <= base.local_slew_vios &&
              fast.local_cap_vios <= base.local_cap_vios &&
              fast.local_fanout_vios <= base.local_fanout_vios &&
              (!opts.check_hold ||
               (fast.global_hold_wns >= base.global_hold_wns - 3e-12f &&
                fast.global_hold_tns >= base.global_hold_tns - 10e-12f));
          if (!fast_drv) {
            ++result.rejected_drv_hold;
          } else if (!validTime(fdelta) || fdelta < 2e-12f ||
                     fast.global_wns < base.global_wns - 3e-12f ||
                     fast.global_tns < base.global_tns - 10e-12f ||
                     fast.cone_worst_slack < base.cone_worst_slack - 3e-12f) {
            ++result.rejected_timing;
          } else {
            const auto after = trial.evaluateFullIncremental(watched, nets);
            const float delta = t.pinWorstSlack(p.endpoint, late) - before;
            const bool valid =
                after.validity.ok(opts.check_hold) && after.validity.drv_complete &&
                after.validity.requireds_complete &&
                after.validity.measured_setup_endpoints == base.validity.measured_setup_endpoints &&
                (!opts.check_hold ||
                 (after.validity.measured_hold_endpoints == base.validity.measured_hold_endpoints &&
                  after.global_hold_wns >= base.global_hold_wns &&
                  after.global_hold_tns >= base.global_hold_tns));
            const bool drv = after.global_slew_vios <= base.global_slew_vios &&
                             after.global_cap_vios <= base.global_cap_vios &&
                             after.global_fanout_vios <= base.global_fanout_vios &&
                             after.local_slew_vios <= base.local_slew_vios &&
                             after.local_cap_vios <= base.local_cap_vios &&
                             after.local_fanout_vios <= base.local_fanout_vios;
            if (!valid || !drv)
              ++result.rejected_drv_hold;
            else if (!validTime(delta) || delta < 5e-12f || after.global_wns < base.global_wns ||
                     after.global_tns < base.global_tns ||
                     after.cone_worst_slack < base.cone_worst_slack)
              ++result.rejected_timing;
            else {
              trial.commit();
              ok = true;
            }
          }
        }
        if (!ok) trial.rollback();
      }
      if (!ok)
        t.reconcileReclaimedSlots();
      else {
        t.updateIncremental();
        ++result.commits;
        result.net_area_delta_um2 += area_delta;
        if (trim)
          ++result.receiver_trims;
        else {
          ++result.output_buffers;
          ++result.net_gate_delta;
        }
      }
      std::clog << "[iECO-MODA-ELECTRICAL] driver=" << d.instName(id) << " fo=" << loads.size()
                << " load_ff=" << p.load_ff << " slope_ps_ff=" << p.slope_ps_ff
                << " action=" << (trim ? "receiver_trim" : "buffer")
                << " target=" << d.masterName(target)
                << " estimated_ps=" << (trim ? saved_cap * p.slope_ps_ff * 1e15 : p.buffer_gain_ps)
                << " commit=" << ok << '\n';
      if (ok) return true;
    }
  }
  return false;
}

}  // namespace ecc_placeopt::opt
