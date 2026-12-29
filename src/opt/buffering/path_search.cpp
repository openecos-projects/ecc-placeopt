// SPDX-License-Identifier: MIT
#include "ecc_placeopt/opt/buffering/path_search.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_set>

#include "ecc_placeopt/db/abc_bridge/cone_extractor.hpp"
#include "ecc_placeopt/opt/buffering/van_ginneken.hpp"

namespace ecc_placeopt::opt {

void EndpointSlackProfile::add(double slack_s) {
  if (std::isfinite(slack_s)) slacks_.push_back(slack_s);
}

void EndpointSlackProfile::finish() {
  std::sort(slacks_.begin(), slacks_.end());
  prefix_.assign(slacks_.size() + 1, 0.0);
  for (size_t i = 0; i < slacks_.size(); ++i) {
    prefix_[i + 1] = prefix_[i] + slacks_[i];
  }
  before_ = negativeSum(0.0);
}

double EndpointSlackProfile::negativeSum(double gain_s) const {
  // Sum of (s + gain_s) for all endpoints where s + gain_s < 0 => s < -gain_s.
  auto it = std::lower_bound(slacks_.begin(), slacks_.end(), -gain_s);
  const size_t k = static_cast<size_t>(it - slacks_.begin());
  return prefix_[k] + static_cast<double>(k) * gain_s;
}

double EndpointSlackProfile::gain(double delay_gain_s) const {
  if (slacks_.empty()) return 0.0;
  return negativeSum(delay_gain_s) - before_;
}

void GainCalibration::observe(double predicted, double measured) {
  if (!std::isfinite(predicted) || !std::isfinite(measured)) return;
  xx += predicted * predicted;
  xy += predicted * measured;
  measured_sum += measured;
  ++samples;
}

double GainCalibration::predict(double raw) const {
  if (samples < 2 || xx <= 1e-30) return raw;
  const double slope = std::clamp(xy / xx, 0.1, 2.0);
  return raw * slope;
}

ExplorationFrontier::Decision ExplorationFrontier::decide(Gains predicted, Gains floor) const {
  if (rejected_.empty()) return Decision::kExplore;
  const bool dominated = std::any_of(rejected_.begin(), rejected_.end(), [&](const Gains& r) {
    return predicted.wns <= r.wns && predicted.tns <= r.tns;
  });
  if (!dominated) return Decision::kExplore;
  if (predicted.wns + error_.wns >= floor.wns || predicted.tns + error_.tns >= floor.tns) {
    return Decision::kExplore;
  }
  return audited_ ? Decision::kSuspend : Decision::kAudit;
}

void ExplorationFrontier::observe(Gains predicted, Gains actual, bool rejected, bool audit) {
  error_.wns = std::max(error_.wns, actual.wns - predicted.wns);
  error_.tns = std::max(error_.tns, actual.tns - predicted.tns);
  if (rejected) {
    rejected_.push_back(predicted);
    if (audit) audited_ = true;
  } else {
    rejected_.clear();
    audited_ = false;
  }
}

std::vector<PathCandidate> generatePathCandidates(
    const ieco::DesignView& design, const ieco::TimingView& timing,
    const analysis::ParasiticEstimator& parasitics,
    const analysis::TechDesignScale& scale, const CellCandidates& candidates,
    const DelayPenaltyTable* dap_table, const ieco::RoutingView* routing,
    const PathSearchOptions& opts) {
  std::vector<PathCandidate> out;
  const auto ends = timing.findPathEnds(ieco::CornerMode::kLate, opts.max_paths);
  if (ends.empty()) return out;

  EndpointSlackProfile profile;
  for (const auto& pe : ends) profile.add(pe.slack_s);
  profile.finish();

  std::unordered_set<ieco::NetId> seen_nets;
  const double dbu = std::max(1.0, static_cast<double>(design.dbuPerMicron()));

  for (const auto& pe : ends) {
    if (pe.slack_s >= 0.0f) continue;
    for (ieco::PinId p : pe.path_pins) {
      if (!design.isPinAlive(p)) continue;
      const ieco::NetId net = design.pinNet(p);
      if (net == ieco::kInvalidId || !seen_nets.insert(net).second) continue;
      if (abc_bridge::isProtectedOrClockOrTristateNet(design, timing, net)) continue;
      const auto net_pins = design.netPins(net);
      if (net_pins.size() < 2) continue;

      const auto vg = solveDualPolarityVgForNet(
          net, design, timing, parasitics, scale, candidates, routing, {},
          opts.include_inverters, /*include_driver_candidates=*/true, opts.use_gr_routes);
      if (!vg.valid || vg.plan.nodes.empty()) continue;

      const ieco::PinId dp = design.netDriverPin(net);
      const float cur_slack =
          (dp != ieco::kInvalidId) ? timing.pinWorstSlack(dp, ieco::CornerMode::kLate) : pe.slack_s;
      const double raw_gain = vg.root_slack_s - static_cast<double>(cur_slack);
      if (raw_gain <= 1e-13) continue;

      double dap_pen = 0.0;
      if (opts.use_dap && dap_table && dap_table->valid() && dp != ieco::kInvalidId) {
        const ieco::InstId di = design.pinInst(dp);
        if (di != ieco::kInvalidId && design.isInstAlive(di) &&
            vg.chosen_driver_master != ieco::kInvalidId) {
          const ieco::MasterId old_m = design.instMaster(di);
          const auto* oi = candidates.info(old_m);
          const auto* ni = candidates.info(vg.chosen_driver_master);
          double extra_buf_um2 = 0.0;
          for (const auto& bn : vg.plan.nodes) {
            const auto sz = design.masterSize(bn.master);
            extra_buf_um2 += (static_cast<double>(sz.w) * static_cast<double>(sz.h)) /
                             (dbu * dbu);
          }
          if (oi && ni) {
            dap_pen = dap_table->jointPenaltyDelta(
                ni->input_cap_f, oi->input_cap_f, ni->area_dbu2 / (dbu * dbu),
                oi->area_dbu2 / (dbu * dbu), extra_buf_um2, opts.dap_area_weight_ps_per_um2);
          }
        }
      }

      PathCandidate pc;
      pc.net = net;
      pc.plan = vg.plan;
      pc.chosen_driver_master = vg.chosen_driver_master;
      pc.slack_s = cur_slack;
      pc.predicted_wns_gain_s = static_cast<float>(raw_gain - dap_pen);
      pc.predicted_tns_gain_s = static_cast<float>(profile.gain(std::max(0.0, raw_gain - dap_pen)));
      pc.dap_penalty_s = dap_pen;
      if (pc.predicted_wns_gain_s > 0.0f) {
        out.push_back(std::move(pc));
      }
      if (out.size() >= opts.max_candidates) break;
    }
    if (out.size() >= opts.max_candidates) break;
  }

  std::sort(out.begin(), out.end(), [](const PathCandidate& a, const PathCandidate& b) {
    if (a.predicted_wns_gain_s != b.predicted_wns_gain_s) {
      return a.predicted_wns_gain_s > b.predicted_wns_gain_s;
    }
    return a.predicted_tns_gain_s > b.predicted_tns_gain_s;
  });
  return out;
}

}  // namespace ecc_placeopt::opt
