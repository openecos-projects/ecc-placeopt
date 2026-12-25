// SPDX-License-Identifier: Apache-2.0
#include "ecc_placeopt/opt/candidates/delay_penalty.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "ecc_placeopt/analysis/tech_design_scale.hpp"

namespace ecc_placeopt::opt {

void DelayPenaltyTable::prunePareto(std::vector<DapState>& states) {
  if (states.size() <= 1) return;
  std::sort(states.begin(), states.end(), [](const DapState& a, const DapState& b) {
    if (a.output_slew != b.output_slew) return a.output_slew < b.output_slew;
    return a.delay < b.delay;
  });
  std::vector<DapState> pruned;
  pruned.reserve(states.size());
  double best_delay = std::numeric_limits<double>::infinity();
  for (const auto& s : states) {
    if (!std::isfinite(s.delay) || !std::isfinite(s.output_slew)) continue;
    if (s.delay < best_delay - 1e-16) {
      best_delay = s.delay;
      pruned.push_back(s);
    }
  }
  states = std::move(pruned);
}

DelayPenaltyTable DelayPenaltyTable::build(std::vector<DapBufferModel> buffers,
                                           double nominal_slew, double c_max,
                                           std::size_t table_size) {
  DelayPenaltyTable tbl;
  // Filter valid positive-cap buffers and sort by ascending input_cap
  buffers.erase(std::remove_if(buffers.begin(), buffers.end(),
                               [](const DapBufferModel& b) {
                                 return !b.evaluate || !std::isfinite(b.input_cap) ||
                                        b.input_cap <= 0.0;
                               }),
                buffers.end());
  if (buffers.empty()) return tbl;

  std::sort(buffers.begin(), buffers.end(), [](const DapBufferModel& a, const DapBufferModel& b) {
    if (a.input_cap != b.input_cap) return a.input_cap < b.input_cap;
    return a.area_um2 < b.area_um2;
  });
  tbl.buffers_ = std::move(buffers);
  const double c_b1 = tbl.buffers_.front().input_cap;
  const double c_bn = tbl.buffers_.back().input_cap;

  // Self-consistent FO4 slew calibration on smallest buffer C_B1 when nominal_slew <= 0
  double slew = nominal_slew;
  if (!std::isfinite(slew) || slew <= 0.0) {
    slew = 0.0;
    for (int it = 0; it < 4; ++it) {
      const auto [d, ns] = tbl.buffers_.front().evaluate(4.0 * c_b1, slew);
      (void)d;
      if (!std::isfinite(ns) || ns <= 0.0) break;
      slew = ns;
    }
    if (!std::isfinite(slew) || slew <= 0.0) slew = 20e-12;
  }
  tbl.nominal_slew_ = slew;

  // Forward DP computing Pareto-optimal (delay, output_slew) frontiers to reach each buffer i.
  // Only minimum-cap buffers (~c_b1) can be driven directly at 0 upstream stage delay;
  // every larger buffer must be driven by a strictly smaller buffer j within max_cap.
  const size_t n = tbl.buffers_.size();
  tbl.frontiers_.resize(n);
  constexpr size_t kMaxDapFrontier = 64;
  tbl.frontiers_[0] = {{0.0, slew}};
  for (size_t i = 1; i < n; ++i) {
    std::vector<DapState> cands;
    if (tbl.buffers_[i].input_cap <= c_b1 * 1.01) {
      cands.push_back({0.0, slew});
    }
    for (size_t j = 0; j < i; ++j) {
      if (tbl.buffers_[j].input_cap >= tbl.buffers_[i].input_cap * 0.999) continue;
      if (tbl.buffers_[i].input_cap > tbl.buffers_[j].max_cap) continue;
      for (const auto& st : tbl.frontiers_[j]) {
        const auto [dj, sj] = tbl.buffers_[j].evaluate(tbl.buffers_[i].input_cap, st.output_slew);
        if (std::isfinite(dj) && dj >= 0.0 && std::isfinite(sj) && sj >= 0.0) {
          cands.push_back({st.delay + dj, sj});
        }
      }
    }
    if (cands.empty()) {
      // Fallback if max_cap prevented any smaller stage from reaching buffer i:
      // allow driving via buffer 0 so the frontier stays well-defined.
      for (const auto& st : tbl.frontiers_[0]) {
        const auto [dj, sj] = tbl.buffers_[0].evaluate(tbl.buffers_[i].input_cap, st.output_slew);
        if (std::isfinite(dj) && dj >= 0.0 && std::isfinite(sj) && sj >= 0.0) {
          cands.push_back({st.delay + dj, sj});
        }
      }
    }
    prunePareto(cands);
    if (cands.size() > kMaxDapFrontier) {
      std::vector<DapState> sampled;
      sampled.reserve(kMaxDapFrontier);
      for (size_t k = 0; k < kMaxDapFrontier; ++k) {
        const size_t idx = (k == kMaxDapFrontier - 1)
                               ? (cands.size() - 1)
                               : (k * (cands.size() - 1)) / (kMaxDapFrontier - 1);
        sampled.push_back(cands[idx]);
      }
      cands = std::move(sampled);
    }
    tbl.frontiers_[i] = std::move(cands);
  }

  tbl.c_min_ = c_b1;
  tbl.c_max_ = (std::isfinite(c_max) && c_max > c_b1 * 1.1) ? c_max : (100.0 * std::max(c_bn, c_b1));
  tbl.base_delay_ = tbl.rawChainDelay(c_b1);

  const size_t npts = std::max<size_t>(16, table_size);
  tbl.lut_.resize(npts, 0.0);
  const double log_ratio = std::log(tbl.c_max_ / tbl.c_min_);
  tbl.inv_log_ratio_ = (log_ratio > 1e-12) ? (static_cast<double>(npts - 1) / log_ratio) : 0.0;
  for (size_t k = 0; k < npts; ++k) {
    const double t = static_cast<double>(k) / static_cast<double>(npts - 1);
    const double c = tbl.c_min_ * std::exp(t * log_ratio);
    const double d = std::max(0.0, tbl.evaluateExact(c));
    tbl.lut_[k] = (k > 0) ? std::max(tbl.lut_[k - 1], d) : d;
  }
  if (npts >= 2) {
    const double c_prev =
        tbl.c_min_ * std::exp((static_cast<double>(npts - 2) / (npts - 1)) * log_ratio);
    tbl.top_slope_ = std::max(0.0, (tbl.lut_[npts - 1] - tbl.lut_[npts - 2]) /
                                       std::max(1e-24, tbl.c_max_ - c_prev));
  }
  return tbl;
}

DelayPenaltyTable DelayPenaltyTable::buildFromIeco(const ieco::DesignView& design,
                                                   const ieco::TimingView& timing,
                                                   double nominal_slew, double c_max,
                                                   std::size_t table_size) {
  if (!design.isAttached() || !timing.isAttached()) return {};
  const double dbu = static_cast<double>(std::max(1, design.dbuPerMicron()));
  const double inv_dbu2 = 1.0 / (dbu * dbu);
  std::vector<DapBufferModel> models;

  const uint32_t nm = design.numMasters();
  for (ieco::MasterId mid = 0; mid < nm; ++mid) {
    if (!design.isMasterCore(mid) || design.isDontUseMaster(mid)) continue;
    if (!timing.isMasterBuffer(mid)) continue;
    const std::string mname(design.masterName(mid));
    if (analysis::isDelayCellName(mname)) continue;

    std::string in_t, out_t;
    for (const auto& t : design.masterTermNames(mid)) {
      if (!timing.masterOutputFunction(mid, t).empty()) out_t = t;
    }
    if (out_t.empty()) continue;
    for (const auto& t : design.masterTermNames(mid)) {
      if (t == out_t) continue;
      if (timing.predictCellArc(mid, t, out_t, 4e-15f, 20e-12f).valid) {
        in_t = t;
        break;
      }
    }
    if (in_t.empty()) continue;

    const float cin =
        std::max(timing.masterPinCap(mid, in_t, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                 timing.masterPinCap(mid, in_t, ieco::CornerMode::kLate, ieco::RiseFall::kFall));
    if (!std::isfinite(cin) || cin <= 0.0f) continue;

    const float mcap = timing.masterMaxCap(mid, out_t);
    DapBufferModel bm;
    bm.name = mname;
    bm.input_cap = static_cast<double>(cin);
    bm.area_um2 = static_cast<double>(design.masterSize(mid).area()) * inv_dbu2;
    bm.max_cap = (std::isfinite(mcap) && mcap > 0.0f) ? static_cast<double>(mcap)
                                                      : std::numeric_limits<double>::infinity();
    bm.evaluate = [&timing, mid, in_t, out_t](double cap_f,
                                              double in_slew_s) -> std::pair<double, double> {
      const auto pr = timing.predictCellArc(mid, in_t, out_t, static_cast<float>(cap_f),
                                            static_cast<float>(in_slew_s), ieco::CornerMode::kLate,
                                            ieco::RiseFall::kRise);
      const auto pf = timing.predictCellArc(mid, in_t, out_t, static_cast<float>(cap_f),
                                            static_cast<float>(in_slew_s), ieco::CornerMode::kLate,
                                            ieco::RiseFall::kFall);
      double d = 0.0, s = 0.0;
      bool ok = false;
      if (pr.valid) {
        d = std::max<double>(d, pr.delay_s);
        s = std::max<double>(s, pr.slew_s);
        ok = true;
      }
      if (pf.valid) {
        d = std::max<double>(d, pf.delay_s);
        s = std::max<double>(s, pf.slew_s);
        ok = true;
      }
      if (!ok) return {std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::infinity()};
      return {d, s};
    };
    models.push_back(std::move(bm));
  }
  return build(std::move(models), nominal_slew, c_max, table_size);
}

double DelayPenaltyTable::rawChainDelay(double load_cap) const {
  if (buffers_.empty() || !std::isfinite(load_cap) || load_cap <= 0.0) return 0.0;
  double best = std::numeric_limits<double>::infinity();
  for (size_t j = 0; j < buffers_.size(); ++j) {
    if (load_cap > buffers_[j].max_cap) continue;
    for (const auto& st : frontiers_[j]) {
      const auto [dj, _] = buffers_[j].evaluate(load_cap, st.output_slew);
      if (std::isfinite(dj)) best = std::min(best, st.delay + dj);
    }
  }
  if (!std::isfinite(best)) {
    // Fallback when load_cap exceeds every buffer's max_cap (extrapolation above c_max)
    for (size_t j = 0; j < buffers_.size(); ++j) {
      for (const auto& st : frontiers_[j]) {
        const auto [dj, _] = buffers_[j].evaluate(load_cap, st.output_slew);
        if (std::isfinite(dj)) best = std::min(best, st.delay + dj);
      }
    }
  }
  return std::isfinite(best) ? best : 0.0;
}

double DelayPenaltyTable::evaluateExact(double load_cap) const {
  if (buffers_.empty() || load_cap <= c_min_) return 0.0;
  return std::max(0.0, rawChainDelay(load_cap) - base_delay_);
}

double DelayPenaltyTable::query(double load_cap) const {
  if (lut_.empty() || !std::isfinite(load_cap) || load_cap <= c_min_) return 0.0;
  if (load_cap >= c_max_) {
    return lut_.back() + top_slope_ * (load_cap - c_max_);
  }
  const double pos = std::log(load_cap / c_min_) * inv_log_ratio_;
  const size_t idx =
      std::min(lut_.size() - 2, static_cast<size_t>(std::max(0.0, std::floor(pos))));
  const double frac = std::clamp(pos - static_cast<double>(idx), 0.0, 1.0);
  return lut_[idx] + frac * (lut_[idx + 1] - lut_[idx]);
}

double DelayPenaltyTable::penaltyDelta(double c_p, double c_p0, double area_p_um2,
                                       double area_p0_um2, double alpha_ps_per_um2) const {
  return (query(c_p) - query(c_p0)) + (alpha_ps_per_um2 * 1e-12) * (area_p_um2 - area_p0_um2);
}

double DelayPenaltyTable::jointPenaltyDelta(double c_p, double c_p0, double area_p_um2,
                                            double area_p0_um2, double extra_buffer_area_um2,
                                            double alpha_ps_per_um2) const {
  return (query(c_p) - query(c_p0)) +
         (alpha_ps_per_um2 * 1e-12) * ((area_p_um2 - area_p0_um2) + extra_buffer_area_um2);
}

}  // namespace ecc_placeopt::opt
