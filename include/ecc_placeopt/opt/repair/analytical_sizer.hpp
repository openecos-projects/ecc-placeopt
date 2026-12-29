// SPDX-License-Identifier: MIT
// Unified Bonn-ROI cost model, per-operator measured-gain calibrator, and
// read-only 2-stage NLDM analytical pre-prober (ecc-sizer FastSize parity).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ecc_placeopt/analysis/critical_cone_graph.hpp"
#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/physical_field_port.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ieco/design_view.hpp"
#include "ieco/timing_view.hpp"
#include "ieco/types.hpp"

namespace ecc_placeopt::opt {

enum class SetupOpClass : uint8_t {
  kUpsize = 0,
  kEndpointFF = 1,
  kPinSwap = 2,
  kUnbuffer = 3,
  kLogicRestructure = 4,
  kLoadDownsize = 5,
  kPairResize = 6,
  kChainResize = 7,
  kClone = 8,
  kGateMove = 9,
  kVgRebuffer = 10,
  kLoadIsolation = 11,
  kInverterPair = 12,
  kCount = 13,
};

/// Per-operator-class EMA calibrator tracking measured/predicted gain ratio
/// (ported from ecc-sizer-refactor/src/repair/cone_opt.cpp).
class OpGainCalibrator {
 public:
  OpGainCalibrator() { scales_.fill(1.0); }

  double scale(SetupOpClass cls) const {
    const size_t idx = static_cast<size_t>(cls);
    return (idx < scales_.size()) ? scales_[idx] : 1.0;
  }

  void observe(SetupOpClass cls, double predicted_gain_s, double measured_gain_s) {
    const size_t idx = static_cast<size_t>(cls);
    if (idx >= scales_.size() || !std::isfinite(predicted_gain_s) ||
        !std::isfinite(measured_gain_s) || predicted_gain_s <= 1e-13) {
      return;
    }
    const double ratio = std::clamp(measured_gain_s / predicted_gain_s, 0.25, 2.0);
    scales_[idx] = std::clamp(0.75 * scales_[idx] + 0.25 * ratio, 0.35, 1.50);
  }

 private:
  std::array<double, static_cast<size_t>(SetupOpClass::kCount)> scales_{};
};

struct BonnRoiCostBreakdown {
  bool is_tier0 = false;
  double c_norm = 0.0;
  double c_eff = 1.0;
};

/// Single unified Bonn-ROI value & cost evaluator shared across analytical
/// pre-probing, within-cell master selection, and cross-operator ranking.
struct BonnRoiCostModel {
  double w_area = 1.0;
  double w_leak = 0.06;
  double w_disp = 0.08;   // Applied to summed moved-cell displacement / row_h when Abacus active
  double w_buf = 0.35;    // Per net newly inserted cell
  double eps_cost = 0.25; // Touch/legalization overhead on Tier-1 edits (1.0 in WnsFocus)
  double typical_area_um2 = 1.0;
  double typical_leakage_w = 1e-9;
  double row_h_um = 1.0;
  double wns_weight = 1.0;
  double tns_weight = 1.0;
  double total_ep_mass = 1.0;
  bool has_abacus = false;
  bool has_neg_violations = true;
  bool reward_negative_cost = false;  // Sizer unified 1/sqrt(1-2C) reward for shrinking edits

  /// Piecewise-linear continuous boundary Hold price (port of ECC-Sizer hold_price.h:30-50).
  static double vgHoldPrice(double hold_before_s, double hold_after_s, double d_fo4_s) {
    if (!std::isfinite(hold_before_s) || !std::isfinite(hold_after_s)) return 0.0;
    const double dh = hold_before_s - hold_after_s;  // positive = hold degraded
    if (dh <= 0.0) return 0.0;
    const double band = std::max(10e-12, 0.25 * std::max(1e-12, d_fo4_s));
    if (hold_after_s < 0.0) {
      return 3.0 * dh;  // New or worsened hold violation
    }
    if (hold_after_s < band) {
      return 0.80 * dh;  // Entering tight 0.25*FO4 hold guardband
    }
    return 0.05 * dh;  // Mild shadow cost on ample headroom
  }

  static BonnRoiCostModel fromScale(const analysis::TechDesignScale& scale,
                                    const analysis::CriticalConeGraph& cone,
                                    bool has_abacus_in, double wns_w, double tns_w,
                                    double eps_cost_in = 0.25) {
    BonnRoiCostModel m;
    const double dbu = std::max(1.0, static_cast<double>(scale.dbu_per_micron));
    m.typical_area_um2 = std::max(1e-4, scale.a_typ_dbu2 / (dbu * dbu));
    m.typical_leakage_w = std::max(1e-15, scale.l_typ_w);
    m.row_h_um = std::max(1e-3, static_cast<double>(scale.row_h_dbu) / dbu);
    m.wns_weight = wns_w;
    m.tns_weight = cone.hasNegViolations() ? tns_w : 0.0;
    m.total_ep_mass = std::max(1.0, cone.totalEpMass());
    m.has_abacus = has_abacus_in;
    m.has_neg_violations = cone.hasNegViolations();
    m.w_disp = has_abacus_in ? 0.08 : 0.0;
    m.eps_cost = std::max(0.05, eps_cost_in);
    return m;
  }

  std::pair<double, double> calibratedRoiBounds(const analysis::TechDesignScale& scale) const {
    return scale.syntheticRoiBounds(w_area, w_leak + (has_abacus ? w_disp : 0.0));
  }

  BonnRoiCostBreakdown evaluateCost(double delta_area_um2, double delta_leak_w,
                                    double total_disp_um, int delta_bufs,
                                    double field_mult = 1.0) const {
    BonnRoiCostBreakdown out;
    const double fm = std::max(1.0, field_mult);
    const double c_a = w_area * fm * std::max(0.0, delta_area_um2) / typical_area_um2;
    const double c_l = w_leak * std::max(0.0, delta_leak_w) / typical_leakage_w;
    const double c_d = w_disp * std::max(0.0, total_disp_um) / row_h_um;
    const double c_b = w_buf * static_cast<double>(std::max(0, delta_bufs));
    out.is_tier0 = (delta_area_um2 <= 1e-9 && delta_bufs <= 0);
    out.c_norm = c_a + c_l + c_d + c_b;
    if (reward_negative_cost && out.is_tier0 && (delta_area_um2 < -1e-9 || delta_bufs < 0)) {
      // Unified Sizer denominator 1 / sqrt(1 - 2*C) for C < 0 (rewards area/buffer reduction).
      const double neg_c =
          w_area * std::min(0.0, delta_area_um2) / typical_area_um2 +
          w_buf * static_cast<double>(std::min(0, delta_bufs));
      out.c_eff = (1.0 + c_l + c_d) / std::sqrt(std::max(1.0, 1.0 - 2.0 * neg_c));
    } else {
      out.c_eff = out.is_tier0 ? (1.0 + c_l + c_d) : (eps_cost + out.c_norm);
    }
    return out;
  }

  /// Signed composite timing value V(m) in seconds-equivalent.
  /// Never hides negative sibling TNS regressions behind max().
  double evaluateTimingValue(double cone_weight, double out_gain_s, double wns_gain_s,
                             double sib_tns_delta_s, double remaining_gap_s,
                             double large_net_cap_debt_s = 0.0) const {
    const double clamped_out =
        std::min(std::max(0.0, out_gain_s), std::max(0.0, remaining_gap_s)) -
        std::max(0.0, large_net_cap_debt_s);
    const double wns_bonus =
        wns_weight * std::max(0.0, wns_gain_s - std::max(0.0, out_gain_s));
    const double sib_pen =
        (has_neg_violations && total_ep_mass > 0.0)
            ? (tns_weight * std::min(0.0, sib_tns_delta_s) / total_ep_mass)
            : 0.0;
    return cone_weight * clamped_out + wns_bonus + sib_pen;
  }

  double computeRoi(double timing_value_s, const BonnRoiCostBreakdown& cost) const {
    if (!std::isfinite(timing_value_s) || timing_value_s <= 0.0 || cost.c_eff <= 0.0) {
      return 0.0;
    }
    return timing_value_s / cost.c_eff;
  }
};

struct AnalyticalSizingCandidate {
  ieco::InstId inst = ieco::kInvalidId;
  ieco::MasterId best_master = ieco::kInvalidId;
  bool is_tier0 = false;
  uint8_t slack_bucket = 2;
  float orig_slack_s = 0.0f;
  double cone_weight = 1.0;
  double pred_gain_s = 0.0;
  double pred_sib_tns_delta_s = 0.0;
  double delta_area_um2 = 0.0;
  double delta_leak_w = 0.0;
  double roi = 0.0;
};

namespace detail {

/// Epoch-keyed cache of worst late-corner input pin capacitance per (MasterId, pin_term).
/// Avoids millions of repeated string-keyed OpenSTA `masterPinCap` FFI lookups across
/// analytical pre-probing and inner KKT Lagrangian sizing iterations while auto-resetting
/// whenever the TimingView identity, master count, or characterization fingerprint changes.
class MasterPinCapCache {
 public:
  static uint64_t computeCharacterizationFingerprint(const ieco::DesignView& design,
                                                     const ieco::TimingView& timing) {
    auto mix = [](uint64_t h, uint64_t v) -> uint64_t {
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      return h;
    };
    auto floatBits = [](float f) -> uint64_t {
      if (!std::isfinite(f)) return 0x7ff8000000000000ULL;
      const float nf = (f == 0.0f) ? 0.0f : f;
      uint32_t bits = 0;
      static_assert(sizeof(bits) == sizeof(nf));
      std::memcpy(&bits, &nf, sizeof(bits));
      return static_cast<uint64_t>(bits);
    };
    const uint32_t nm = design.numMasters();
    uint64_t h = 0xcbf29ce484222325ULL;
    h = mix(h, static_cast<uint64_t>(nm));
    h = mix(h, floatBits(timing.primaryClockPeriod()));
    h = mix(h, floatBits(timing.designMaxSlewLimit()));
    h = mix(h, floatBits(timing.designMaxCapLimit()));
    const uint32_t step = std::max<uint32_t>(1u, nm / 16u);
    for (uint32_t mid = 0; mid < nm; mid += step) {
      const std::string_view mname = design.masterName(mid);
      h = mix(h, static_cast<uint64_t>(std::hash<std::string_view>{}(mname)));
      const auto sz = design.masterSize(mid);
      h = mix(h, (static_cast<uint64_t>(static_cast<uint32_t>(sz.w)) << 32) |
                     static_cast<uint32_t>(sz.h));
      const auto terms = design.masterTermNames(mid);
      if (!terms.empty()) {
        const float cr =
            timing.masterPinCap(mid, terms.front(), ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        h = mix(h, floatBits(cr));
      }
    }
    return h;
  }

  void syncEpoch(const void* timing_token, uint32_t num_masters,
                 uint64_t characterization_fp = 0u) {
    if (timing_token != timing_token_ || num_masters != num_masters_ ||
        characterization_fp != characterization_fp_) {
      clear();
      timing_token_ = timing_token;
      num_masters_ = num_masters;
      characterization_fp_ = characterization_fp;
      by_master_.resize(num_masters_);
    }
  }

  float worstLatePinCap(const ieco::TimingView& timing, ieco::MasterId mid,
                        std::string_view term) {
    if (mid == ieco::kInvalidId) return 0.0f;
    if (mid >= by_master_.size()) by_master_.resize(static_cast<size_t>(mid) + 1u);
    auto& entries = by_master_[mid];
    for (const auto& [name, cap] : entries) {
      if (name == term) {
        ++hits_;
        return cap;
      }
    }
    ++misses_;
    const float cr = timing.masterPinCap(mid, term, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
    const float cf = timing.masterPinCap(mid, term, ieco::CornerMode::kLate, ieco::RiseFall::kFall);
    const bool cr_ok = std::isfinite(cr) && cr >= 0.0f;
    const bool cf_ok = std::isfinite(cf) && cf >= 0.0f;
    if (!cr_ok && !cf_ok) {
      // Never cache failed or non-finite FFI lookups as 0.0f.
      return 0.0f;
    }
    const float cap = std::max(cr_ok ? cr : 0.0f, cf_ok ? cf : 0.0f);
    entries.emplace_back(std::string(term), cap);
    return cap;
  }

  // Testable direct insert/lookup overload without requiring a live TimingView.
  void insertForTest(ieco::MasterId mid, std::string_view term, float cap_f) {
    if (!std::isfinite(cap_f) || cap_f < 0.0f) return;
    if (mid >= by_master_.size()) by_master_.resize(static_cast<size_t>(mid) + 1u);
    by_master_[mid].emplace_back(std::string(term), cap_f);
  }
  bool lookupForTest(ieco::MasterId mid, std::string_view term, float& out_cap_f) {
    if (mid >= by_master_.size()) return false;
    for (const auto& [name, cap] : by_master_[mid]) {
      if (name == term) {
        ++hits_;
        out_cap_f = cap;
        return true;
      }
    }
    return false;
  }

  uint64_t hits() const { return hits_; }
  uint64_t misses() const { return misses_; }
  void clear() {
    by_master_.clear();
    timing_token_ = nullptr;
    num_masters_ = 0;
    characterization_fp_ = 0u;
  }

 private:
  const void* timing_token_ = nullptr;
  uint32_t num_masters_ = 0;
  uint64_t characterization_fp_ = 0u;
  std::vector<std::vector<std::pair<std::string, float>>> by_master_;
  uint64_t hits_ = 0;
  uint64_t misses_ = 0;
};

/// Safe analytical slew clamp: guarantees lo <= hi even when `base_slew_s < 2 ps`
/// (prevents UB in `std::clamp` when `2.5f * base_slew_s < 5e-12f`).
inline float clampAnalyticalSlew(float candidate_slew_s, float base_slew_s) {
  const float safe_base = (std::isfinite(base_slew_s) && base_slew_s > 0.0f) ? base_slew_s : 5e-12f;
  const float lo = std::min(5e-12f, safe_base);
  const float hi = std::max(5e-12f, 2.5f * safe_base);
  if (!std::isfinite(candidate_slew_s)) return std::clamp(safe_base, lo, hi);
  return std::clamp(candidate_slew_s, lo, hi);
}

}  // namespace detail

struct AnalyticalPreProbeOptions {
  bool zero_displacement_only = false;
  bool flow_ranking = false;
  bool exclude_buffers = false;
  bool exclude_inverters = false;
  uint32_t max_drivers = 1024;
  float min_gain_s = 0.5e-12f;
  double roi_cutoff_s = 0.0;
  double target_slack_s = 0.0;
  const analysis::PhysicalFieldPort* field_port = nullptr;
  const std::unordered_set<ieco::InstId>* skip_insts = nullptr;
  const OpGainCalibrator* calibrator = nullptr;
};

struct AnalyticalPreProbeResult {
  std::vector<AnalyticalSizingCandidate> candidates;
  uint32_t drivers_evaluated = 0;
  uint32_t masters_evaluated = 0;
  uint64_t pin_cap_cache_hits = 0;
  uint64_t pin_cap_cache_misses = 0;
};

/// Fast read-only 2-stage NLDM pre-prober scanning up to `max_drivers` cone
/// instances using TimingView::predictCellArc (zero STA / Abacus mutations).
AnalyticalPreProbeResult runAnalyticalPreProbe(const ieco::DesignView& design,
                                               const ieco::TimingView& timing,
                                               const analysis::CriticalConeGraph& cone,
                                               const analysis::TechDesignScale& scale,
                                               const CellCandidates& cell_cands,
                                               const BonnRoiCostModel& cost_model,
                                               const AnalyticalPreProbeOptions& opts = {});

namespace detail {

/// Linear-time O(|V|+|E|) log-space Daboul-Held (TCAD 2018, Alg. 1) EDGEWEIGHTS:
/// computes flow-conserving exponential path-edge Lagrange multipliers
///   lambda_e = (1/Z) * sum_{P ni e} exp(gamma * Y(P))
/// normalized so max_e lambda_e == 1.0 (zero overflow/underflow for arbitrary depth).
std::vector<double> computeDaboulHeldEdgeWeights(const analysis::CriticalConeGraph& cone,
                                                 const std::vector<double>& edge_usage,
                                                 double gamma, double t_ref_s);

/// Exact Kirchoff flow-conserving projection (sum(in) == sum(out) at every internal node)
/// followed by a single uniform scalar normalization so max_e edge_lambda[e] <= max_cap
/// WITHOUT breaking flow conservation on shared multi-fanout stems!
/// Returns the post-normalization median positive multiplier (`p50_after > 0`) so area /
/// hysteresis shadow prices stay 100% scale-invariant on deep reconvergent cones.
double projectKktFlowConservingMultipliers(const analysis::CriticalConeGraph& cone,
                                           std::vector<double>& edge_lambda,
                                           double max_cap = 256.0);

/// Two-sided sequential FF safety predicate:
///   - When `is_capture_promotion == true` (HVT->RVT->LVT for setup): checks outgoing Q early
///     hold slack (`>= hold_lock_s`) and bounded CK-pin cap growth, NOT incoming D early hold
///     (since faster VT reduces/improves capture t_hold(D)!).
///   - When `is_capture_promotion == false` (LVT->RVT->HVT for hold): forbids slowing any
///     FF whose incoming D late slack is below `setup_floor_s` or whose CK cap grows excessively.
bool captureFfTwoSidedSafe(bool is_capture_promotion,
                           float incoming_d_late_slack_s,
                           float outgoing_q_early_slack_s,
                           float setup_floor_s,
                           float hold_lock_s,
                           float delta_ck_cap_f = 0.0f,
                           float max_ck_cap_growth_f = 2.0e-15f);

/// Class-D1 WNS-anchored analytical LR incumbent check: prevents TNS-only noise from overwriting
/// a WNS-improving iterate and guarantees WNS-degrading iterates below `init_wns - 0.5ps` are
/// never selected as the analytical incumbent.
bool isBetterLrIncumbent(float init_wns_s, float best_wns_s, double best_tns_s,
                         float iter_wns_s, double iter_tns_s);

struct LrEditGroupInput {
  uint32_t id = 0;
  uint8_t slack_bucket = 2;
  double priority = 0.0;
  float orig_slack_s = 0.0f;
  int32_t row_y = 0;
  int32_t x = 0;
  int32_t max_w = 0;
  std::vector<uint32_t> nets;
};

/// Class-D2 dependency-component grouping via Union-Find: groups proposed LR edits sharing a
/// signal net (driver<->receiver & sibling downsize+upsize pairs) or sitting within
/// `row_proximity_mult * max(w_i, w_j)` on the same placement row so coupled edits are never
/// torn apart across verification waves. Components are ordered by best (bucket, priority, slack).
inline std::vector<std::vector<size_t>> groupLrEditsByDependency(
    const std::vector<LrEditGroupInput>& items, int32_t row_proximity_mult = 4) {
  const size_t n = items.size();
  if (n == 0) return {};

  std::vector<size_t> parent(n);
  for (size_t i = 0; i < n; ++i) parent[i] = i;
  auto findRoot = [&](size_t x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  auto unite = [&](size_t a, size_t b) {
    a = findRoot(a);
    b = findRoot(b);
    if (a != b) parent[b] = a;
  };

  std::unordered_map<uint32_t, std::vector<size_t>> net_members;
  net_members.reserve(n * 2 + 8);
  for (size_t i = 0; i < n; ++i) {
    for (uint32_t nid : items[i].nets) {
      net_members[nid].push_back(i);
    }
  }
  for (const auto& [nid, members] : net_members) {
    (void)nid;
    if (members.size() < 2u || members.size() > 64u) continue;
    for (size_t k = 1; k < members.size(); ++k) unite(members[0], members[k]);
  }

  if (row_proximity_mult > 0) {
    std::unordered_map<int32_t, std::vector<size_t>> row_members;
    row_members.reserve(n);
    for (size_t i = 0; i < n; ++i) row_members[items[i].row_y].push_back(i);
    for (auto& [ry, members] : row_members) {
      (void)ry;
      if (members.size() < 2u) continue;
      std::sort(members.begin(), members.end(), [&](size_t a, size_t b) {
        if (items[a].x != items[b].x) return items[a].x < items[b].x;
        return items[a].id < items[b].id;
      });
      for (size_t k = 1; k < members.size(); ++k) {
        const size_t prev = members[k - 1];
        const size_t cur = members[k];
        const int64_t gap = static_cast<int64_t>(items[cur].x) - static_cast<int64_t>(items[prev].x);
        const int64_t max_w = std::max<int64_t>(1, std::max(items[cur].max_w, items[prev].max_w));
        if (gap <= static_cast<int64_t>(row_proximity_mult) * max_w) {
          unite(prev, cur);
        }
      }
    }
  }

  std::unordered_map<size_t, std::vector<size_t>> comp_map;
  comp_map.reserve(n);
  for (size_t i = 0; i < n; ++i) comp_map[findRoot(i)].push_back(i);

  struct CompKey {
    uint8_t bucket = 2;
    double prio = -1e30;
    float slack = std::numeric_limits<float>::infinity();
    uint32_t min_id = std::numeric_limits<uint32_t>::max();
    std::vector<size_t> members;
  };
  std::vector<CompKey> comps;
  comps.reserve(comp_map.size());
  for (auto& [root, mems] : comp_map) {
    (void)root;
    CompKey ck;
    std::sort(mems.begin(), mems.end(), [&](size_t a, size_t b) {
      if (items[a].slack_bucket != items[b].slack_bucket) {
        return items[a].slack_bucket < items[b].slack_bucket;
      }
      const double pa = std::isfinite(items[a].priority) ? items[a].priority : -1e30;
      const double pb = std::isfinite(items[b].priority) ? items[b].priority : -1e30;
      if (pa != pb) return pa > pb;
      return items[a].id < items[b].id;
    });
    for (size_t idx : mems) {
      ck.bucket = std::min(ck.bucket, items[idx].slack_bucket);
      const double p_fin = std::isfinite(items[idx].priority) ? items[idx].priority : -1e30;
      ck.prio = std::max(ck.prio, p_fin);
      ck.slack = std::min(ck.slack, items[idx].orig_slack_s);
      ck.min_id = std::min(ck.min_id, items[idx].id);
    }
    ck.members = std::move(mems);
    comps.push_back(std::move(ck));
  }
  std::sort(comps.begin(), comps.end(), [](const CompKey& a, const CompKey& b) {
    if (a.bucket != b.bucket) return a.bucket < b.bucket;
    const double pa = std::isfinite(a.prio) ? a.prio : -1e30;
    const double pb = std::isfinite(b.prio) ? b.prio : -1e30;
    if (pa != pb) return pa > pb;
    const float sa = std::isfinite(a.slack) ? a.slack : 1e30f;
    const float sb = std::isfinite(b.slack) ? b.slack : 1e30f;
    if (sa != sb) return sa < sb;
    return a.min_id < b.min_id;
  });

  std::vector<std::vector<size_t>> out;
  out.reserve(comps.size());
  for (auto& ck : comps) out.push_back(std::move(ck.members));
  return out;
}

/// Continuous local site-density barrier multiplier for LR width expansion:
/// returns `1.0` when local placement headroom is ample (`<= 0.78`) and rises smoothly as
/// `1 / max(1 - local_density, 0.02)` tightens (stronger in speculative positive-slack Class-D3
/// mode so dense pockets prefer same-width VT swaps over cell widening without any binary cutoff).
double computeLocalSiteDensityPressure(double local_density, bool is_positive_slack_mode);

/// Continuous KKT downsize area credit for `AnalyticalSizer`:
/// - Strictly 0.0 on WNS-critical negative gates (`slack_bucket == 0` or within the WNS tail),
///   so critical gates only downsize when 2-stage electrical delay strictly improves.
/// - Negative credit (area reward) for positive-slack gates AND for off-WNS-tail negative-slack
///   gates (`orig_slack_s > init_wns_s + max(0.30*|init_wns_s|, 2.5*d_fo4)` and `slack_bucket >= 1`),
///   preventing pre-CTS width bloat on failing designs while protecting WNS & positive reg2reg.
inline double computeLrDownsizeAreaCredit(float gate_slack_s, uint8_t slack_bucket,
                                          float init_wns_s, float d_fo4_s, double eff_lambda_area,
                                          double field_mult, double da_orig_um2,
                                          bool protects_pos_r2r_tail = false) {
  if (!(da_orig_um2 < 0.0) || !std::isfinite(gate_slack_s) || !std::isfinite(eff_lambda_area) ||
      eff_lambda_area <= 0.0) {
    return 0.0;
  }
  if (protects_pos_r2r_tail) return 0.0;
  const double eff_fo4 = std::max(15e-12, static_cast<double>(d_fo4_s));
  const double fm = std::clamp(std::isfinite(field_mult) ? field_mult : 1.0, 1.0, 2.5);
  if (gate_slack_s >= 0.0f) {
    return 0.35 * eff_lambda_area * fm * da_orig_um2;
  }
  if (slack_bucket == 0u || !std::isfinite(init_wns_s) || init_wns_s >= -2.0f * eff_fo4) {
    return 0.0;
  }
  const double abs_wns = std::abs(static_cast<double>(init_wns_s));
  const double protect_cut =
      static_cast<double>(init_wns_s) + std::max(0.30 * abs_wns, 2.5 * eff_fo4);
  if (static_cast<double>(gate_slack_s) <= protect_cut) return 0.0;
  const double span = std::max(2.0 * eff_fo4, 0.25 * abs_wns);
  const double headroom_frac =
      std::clamp((static_cast<double>(gate_slack_s) - protect_cut) / span, 0.0, 1.0);
  return (0.35 * headroom_frac) * eff_lambda_area * fm * da_orig_um2;
}

/// Group-normalized relative slack for LR multiplier updates so a failing `reg2icg` or `reg2out`
/// group (`eff_target_s == 0`) NEVER decays `reg2reg` edge multipliers when `reg2reg` is positive
/// or less negative than global WNS.
inline double computeGroupNormalizedLrRelSlack(double edge_slack_s, double eff_target_s,
                                               uint8_t ep_group_mask, double raw_r2r_wns_s,
                                               double r2r_group_slack_s, double d_fo4_s,
                                               bool masked_r2r) {
  const double global_rel = edge_slack_s - eff_target_s;
  if (!masked_r2r || (ep_group_mask & analysis::kEpGroupMaskReg2Reg) == 0u ||
      !std::isfinite(raw_r2r_wns_s)) {
    return global_rel;
  }
  const double eff_fo4 = std::max(15e-12, d_fo4_s);
  const double g_slk = std::isfinite(r2r_group_slack_s) ? r2r_group_slack_s : edge_slack_s;
  const double r2r_target =
      (raw_r2r_wns_s >= 0.0)
          ? (raw_r2r_wns_s + std::max(2.0 * eff_fo4, eff_target_s))
          : std::max(eff_target_s, 0.0);
  const double r2r_rel = g_slk - r2r_target;
  return std::min(global_rel, r2r_rel);
}

}  // namespace detail

struct LrRollbackStats {
  uint32_t wns = 0;
  uint32_t tns = 0;
  uint32_t hold = 0;
  uint32_t drv = 0;
  uint32_t legal = 0;
  uint32_t no_progress = 0;

  LrRollbackStats& operator+=(const LrRollbackStats& o) {
    wns += o.wns;
    tns += o.tns;
    hold += o.hold;
    drv += o.drv;
    legal += o.legal;
    no_progress += o.no_progress;
    return *this;
  }
};

struct LagrangianSizingOptions {
  bool zero_displacement_only = false;
  bool allow_downsize = true;
  bool check_hold = true;
  float hold_margin_s = 0.0f;
  float target_slack_s = 0.0f;  // >0 enables unclipped raw positive-slack `min T` LR (Class D3)
  float wns_tolerance_s = 1.0e-12f;
  double max_utilization = 0.965;
  bool use_area_budget = false;
  double max_area_growth_um2 = 0.0;
  uint32_t max_outer_rounds = 8;
  uint32_t max_iterations = 14;
  uint32_t max_cone_insts = 6144;
  uint32_t max_commits = 8192;
  uint32_t max_commits_per_round = 1024;
  uint32_t max_candidates_per_gate = 20;
  double base_area_lambda_s_per_um2 = 0.0;  // <=0 => continuous physical-headroom barrier price
  float cone_band_ratio = 0.45f;
  bool use_gr_routes = true;
  const analysis::PhysicalFieldPort* field_port = nullptr;
};

struct WholeConeVtPromotionResult {
  uint32_t eligible_insts = 0;
  uint32_t promoted_insts = 0;
  uint32_t rollbacks = 0;
  float wns_before_s = 0.0f;
  float wns_after_s = 0.0f;
  float tns_before_s = 0.0f;
  float tns_after_s = 0.0f;
  double elapsed_ms = 0.0;
};

/// Whole-cone zero-displacement, zero-area Liberty-VT promotion: promotes all
/// negative/near-critical cone cells to their fastest same-footprint Liberty VT
/// rank (respecting early-corner hold safety and local DRV) in O(1) STA waves.
WholeConeVtPromotionResult runWholeConeVtPromotion(analysis::LocalConeEvaluator& eval,
                                                   const analysis::TechDesignScale& scale,
                                                   const CellCandidates& candidates,
                                                   bool check_hold = true,
                                                   float hold_margin_s = 0.0f,
                                                   float target_slack_s = 0.0f);

struct RawSlackPolishResult {
  uint32_t vt_promoted = 0;
  uint32_t weak_upsized = 0;
  float r2r_before_s = 0.0f;
  float r2r_after_s = 0.0f;
  float icg_before_s = 0.0f;
  float icg_after_s = 0.0f;
  double elapsed_ms = 0.0;
};

/// Fast, bounded, hold-safe raw-slack polish for designs that already report WNS >= 0 in GR
/// (tracks reg2reg separately from reg2icg so ICG paths cannot starve reg2reg Fmax, promotes
/// slow VT cells in O(1) wave, and upsizes weak high-resistance drivers on raw-limiting paths).
RawSlackPolishResult runRawSlackPositivePolish(analysis::LocalConeEvaluator& eval,
                                               const analysis::TechDesignScale& scale,
                                               const CellCandidates& candidates,
                                               bool check_hold = true,
                                               float hold_margin_s = 0.0f,
                                               float over_target_s = 0.0f,
                                               double max_utilization = 0.96,
                                               bool use_gr_routes = true,
                                               const analysis::PhysicalFieldPort* field_port = nullptr,
                                               bool allow_area_growth = true);

struct LagrangianSizingResult {
  uint32_t outer_rounds = 0;
  uint32_t iterations_run = 0;
  uint32_t cone_insts = 0;
  uint32_t proposed_swaps = 0;
  uint32_t committed_swaps = 0;
  uint32_t waves_committed = 0;
  uint32_t waves_rolled_back = 0;
  LrRollbackStats rollback_stats;
  float wns_before_s = 0.0f;
  float wns_after_s = 0.0f;
  float tns_before_s = 0.0f;
  float tns_after_s = 0.0f;
  double area_delta_um2 = 0.0;
  double elapsed_ms = 0.0;
};

/// Global Daboul-Held (TCAD 2018) Resource-Sharing / Lagrangian-Relaxation discrete
/// gate sizer over CriticalConeGraph. Sizes coupled multi-stage critical paths
/// simultaneously in analytical NLDM space (breaking single-gate Nash equilibria)
/// and commits verified legalized waves with full Abacus/DRV/Hold/RC rollback guards.
LagrangianSizingResult runLagrangianGateSizing(analysis::LocalConeEvaluator& eval,
                                               const analysis::TechDesignScale& scale,
                                               const CellCandidates& candidates,
                                               const LagrangianSizingOptions& opts = {});

}  // namespace ecc_placeopt::opt
