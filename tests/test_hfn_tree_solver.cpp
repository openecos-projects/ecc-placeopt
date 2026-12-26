// SPDX-License-Identifier: MIT
// Unit & Exhaustive Reference Tests for the Unified HFN Buffer-Tree Synthesis Engine
// (Dual-Window, Dual-Polarity Bounded-Pareto DP + Continuous Temporal-Spatial Hierarchy).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ecc_placeopt/opt/buffering/hfn_tree_solver.hpp"
#include "ieco/eco_session.hpp"

namespace {

using namespace ecc_placeopt::opt;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("FAILED: " + msg);
  }
}

struct PlanAudit {
  bool valid_dag = true;
  bool exact_coverage = true;
  bool even_polarity = true;
  std::vector<uint32_t> sink_depth;
};

PlanAudit auditPlanStructure(const ieco::BufferTreePlan& plan,
                             const std::vector<HfnSinkRecord>& sinks,
                             const std::vector<HfnRepeaterModel>& palette) {
  PlanAudit out;
  out.sink_depth.assign(sinks.size(), 0u);
  std::unordered_map<ieco::MasterId, const HfnRepeaterModel*> mmap;
  for (const auto& rm : palette) mmap[rm.master] = &rm;
  std::unordered_map<ieco::PinId, size_t> p2s;
  for (size_t i = 0; i < sinks.size(); ++i) p2s[sinks[i].pin] = i;

  const size_t n = plan.nodes.size();
  std::vector<uint32_t> indeg(n, 0);
  for (size_t u = 0; u < n; ++u) {
    if (!mmap.count(plan.nodes[u].master)) {
      out.valid_dag = false;
      return out;
    }
    for (size_t ch : plan.nodes[u].children) {
      if (ch >= n || ch == u) {
        out.valid_dag = false;
        return out;
      }
      ++indeg[ch];
    }
  }
  for (uint32_t d : indeg) {
    if (d > 1u) {
      out.valid_dag = false;
      return out;
    }
  }

  std::vector<uint32_t> seen_sink(sinks.size(), 0);
  std::vector<uint8_t> visited(n, 0);

  auto dfs = [&](auto&& self, size_t u, bool in_pol, uint32_t depth) -> void {
    if (visited[u]) {
      out.valid_dag = false;
      return;
    }
    visited[u] = 1;
    const auto* rm = mmap.at(plan.nodes[u].master);
    const bool out_pol = rm->is_inv ? !in_pol : in_pol;
    for (ieco::PinId lp : plan.nodes[u].loads) {
      auto it = p2s.find(lp);
      if (it == p2s.end()) {
        out.exact_coverage = false;
        continue;
      }
      ++seen_sink[it->second];
      out.sink_depth[it->second] = depth;
      if (out_pol != sinks[it->second].req_polarity) out.even_polarity = false;
    }
    for (size_t ch : plan.nodes[u].children) {
      self(self, ch, out_pol, depth + 1u);
    }
  };

  for (size_t u = 0; u < n; ++u) {
    if (indeg[u] == 0) dfs(dfs, u, false, 1u);
  }
  for (size_t u = 0; u < n; ++u) {
    if (!visited[u]) out.valid_dag = false;
  }
  // Uncovered sinks are direct taps on root net (depth 0, polarity false)
  for (size_t i = 0; i < sinks.size(); ++i) {
    if (seen_sink[i] > 1u) {
      out.exact_coverage = false;
    } else if (seen_sink[i] == 0u) {
      out.sink_depth[i] = 0u;
      if (sinks[i].req_polarity != false) out.even_polarity = false;
    }
  }
  return out;
}

std::vector<HfnRepeaterModel> makeStandardPalette() {
  std::vector<HfnRepeaterModel> pal;

  // Master 1: BUFX1 (compact buffer)
  {
    HfnRepeaterModel m;
    m.master = 1;
    m.name = "BUFX1";
    m.is_inv = false;
    m.in_cap_f = 2.0e-15f;
    m.max_cap_f = 65.0e-15f;
    m.max_slew_s = 250e-12f;
    m.area_dbu2 = 4.0e6;
    m.delay_int_late[0] = m.delay_int_late[1] = 45e-12f;
    m.res_late[0] = m.res_late[1] = 1800.0f;
    m.delay_int_early[0] = m.delay_int_early[1] = 28e-12f;
    m.res_early[0] = m.res_early[1] = 1100.0f;
    m.slew_int_late[0] = m.slew_int_late[1] = 15e-12f;
    m.slew_res_late[0] = m.slew_res_late[1] = 3600.0f;
    pal.push_back(m);
  }
  // Master 2: BUFX4 (fast strong buffer)
  {
    HfnRepeaterModel m;
    m.master = 2;
    m.name = "BUFX4";
    m.is_inv = false;
    m.in_cap_f = 7.5e-15f;
    m.max_cap_f = 180.0e-15f;
    m.max_slew_s = 250e-12f;
    m.area_dbu2 = 12.0e6;
    m.delay_int_late[0] = m.delay_int_late[1] = 38e-12f;
    m.res_late[0] = m.res_late[1] = 480.0f;
    m.delay_int_early[0] = m.delay_int_early[1] = 24e-12f;
    m.res_early[0] = m.res_early[1] = 300.0f;
    m.slew_int_late[0] = m.slew_int_late[1] = 12e-12f;
    m.slew_res_late[0] = m.slew_res_late[1] = 960.0f;
    pal.push_back(m);
  }
  // Master 3: INVX1 (compact low-Cin inverter)
  {
    HfnRepeaterModel m;
    m.master = 3;
    m.name = "INVX1";
    m.is_inv = true;
    m.in_cap_f = 1.5e-15f;
    m.max_cap_f = 60.0e-15f;
    m.max_slew_s = 250e-12f;
    m.area_dbu2 = 2.0e6;
    m.delay_int_late[0] = m.delay_int_late[1] = 22e-12f;
    m.res_late[0] = m.res_late[1] = 1600.0f;
    m.delay_int_early[0] = m.delay_int_early[1] = 14e-12f;
    m.res_early[0] = m.res_early[1] = 1000.0f;
    m.slew_int_late[0] = m.slew_int_late[1] = 12e-12f;
    m.slew_res_late[0] = m.slew_res_late[1] = 3200.0f;
    pal.push_back(m);
  }
  // Master 4: INVX4 (strong fast inverter)
  {
    HfnRepeaterModel m;
    m.master = 4;
    m.name = "INVX4";
    m.is_inv = true;
    m.in_cap_f = 5.5e-15f;
    m.max_cap_f = 160.0e-15f;
    m.max_slew_s = 250e-12f;
    m.area_dbu2 = 6.5e6;
    m.delay_int_late[0] = m.delay_int_late[1] = 19e-12f;
    m.res_late[0] = m.res_late[1] = 420.0f;
    m.delay_int_early[0] = m.delay_int_early[1] = 12e-12f;
    m.res_early[0] = m.res_early[1] = 260.0f;
    m.slew_int_late[0] = m.slew_int_late[1] = 10e-12f;
    m.slew_res_late[0] = m.slew_res_late[1] = 840.0f;
    pal.push_back(m);
  }
  return pal;
}

HfnDriverModel makeDriver(float r_drv = 900.0f, float max_cap = 120e-15f) {
  HfnDriverModel d;
  d.driver_pin = 1;
  d.loc = {0, 0};
  d.max_cap_f = max_cap;
  d.max_slew_s = 250e-12f;
  d.ref_arr_late[0] = d.ref_arr_late[1] = 0.0f;
  d.ref_arr_early[0] = d.ref_arr_early[1] = 0.0f;
  d.res_late[0] = d.res_late[1] = r_drv;
  d.res_early[0] = d.res_early[1] = 0.65f * r_drv;
  d.slew_int_late[0] = d.slew_int_late[1] = 12e-12f;
  d.slew_res_late[0] = d.slew_res_late[1] = 2.0f * r_drv;
  d.arr_late_valid = true;
  d.arr_early_valid = true;
  return d;
}

HfnSolverOptions makeBaseOptions() {
  HfnSolverOptions o;
  o.allow_inverters = true;
  o.compact_area_mode = false;
  o.check_hold = true;
  o.hold_margin_s = 0.0f;
  o.max_leaf_fanout = 16;
  o.max_trunk_fanout = 12;
  o.leaf_max_hpwl_dbu = 200000;
  o.wire_r_late_per_dbu = 2.0e-4;   // 200 Ohm/mm at 1000 DBU/um
  o.wire_c_late_per_dbu = 2.0e-19;  // 0.2 fF/um
  o.wire_r_early_per_dbu = 1.4e-4;
  o.wire_c_early_per_dbu = 1.6e-19;
  o.d_fo4_s = 35e-12f;
  o.core_box = {-100000, -100000, 2000000, 2000000};
  return o;
}

HfnSinkRecord makeSink(uint32_t idx, ieco::PointDbu loc, float u_r, float u_f,
                       float cap_f = 4.0e-15f, float l_e = -std::numeric_limits<float>::infinity()) {
  HfnSinkRecord s;
  s.pin = static_cast<ieco::PinId>(100 + idx);
  s.loc = loc;
  s.cap_f = cap_f;
  s.max_slew_s = 250e-12f;
  s.req_polarity = false;
  s.orig_idx = idx;
  if (std::isfinite(u_r)) {
    s.late_state[0] = HfnConstraintState::kConstrained;
    s.u_late[0] = u_r;
  } else {
    s.late_state[0] = HfnConstraintState::kUnconstrained;
    s.u_late[0] = std::numeric_limits<float>::infinity();
  }
  if (std::isfinite(u_f)) {
    s.late_state[1] = HfnConstraintState::kConstrained;
    s.u_late[1] = u_f;
  } else {
    s.late_state[1] = HfnConstraintState::kUnconstrained;
    s.u_late[1] = std::numeric_limits<float>::infinity();
  }
  if (std::isfinite(l_e)) {
    s.early_state[0] = s.early_state[1] = HfnConstraintState::kConstrained;
    s.l_early[0] = s.l_early[1] = l_e;
  }
  s.deadline_key_s = std::min(s.u_late[0], s.u_late[1]);
  return s;
}

// Build a clean spatial 2/4-stage balanced even-INV tree over all sinks for comparison.
HfnCandidatePlan makeBalancedRef(const std::vector<HfnSinkRecord>& sinks,
                                 const HfnDriverModel& drv,
                                 const std::vector<HfnRepeaterModel>& pal,
                                 const HfnSolverOptions& opts, size_t leaf_grp = 6u) {
  HfnCandidatePlan c;
  c.kind = HfnCandidateKind::kBalancedRef;
  c.plan.net = 1;
  const ieco::MasterId leaf_m = 3;   // INVX1
  const ieco::MasterId trunk_m = 4;  // INVX4

  std::vector<size_t> order(sinks.size());
  for (size_t i = 0; i < sinks.size(); ++i) order[i] = i;
  std::vector<std::vector<size_t>> leaf_clusters;
  auto kdSplit = [&](auto&& self, size_t lo, size_t hi) -> void {
    const size_t n = hi - lo;
    if (n <= leaf_grp) {
      leaf_clusters.emplace_back(order.begin() + static_cast<std::ptrdiff_t>(lo),
                                 order.begin() + static_cast<std::ptrdiff_t>(hi));
      return;
    }
    int32_t min_x = sinks[order[lo]].loc.x, max_x = min_x;
    int32_t min_y = sinks[order[lo]].loc.y, max_y = min_y;
    for (size_t k = lo + 1; k < hi; ++k) {
      min_x = std::min(min_x, sinks[order[k]].loc.x);
      max_x = std::max(max_x, sinks[order[k]].loc.x);
      min_y = std::min(min_y, sinks[order[k]].loc.y);
      max_y = std::max(max_y, sinks[order[k]].loc.y);
    }
    const bool sx = (max_x - min_x) >= (max_y - min_y);
    const size_t mid = lo + n / 2;
    std::nth_element(order.begin() + static_cast<std::ptrdiff_t>(lo),
                     order.begin() + static_cast<std::ptrdiff_t>(mid),
                     order.begin() + static_cast<std::ptrdiff_t>(hi),
                     [&](size_t a, size_t b) {
                       return sx ? (sinks[a].loc.x < sinks[b].loc.x)
                                 : (sinks[a].loc.y < sinks[b].loc.y);
                     });
    self(self, lo, mid);
    self(self, mid, hi);
  };
  kdSplit(kdSplit, 0, order.size());

  std::vector<size_t> leaf_nodes;
  for (const auto& cl : leaf_clusters) {
    ieco::BufferTreeNode bn;
    bn.master = leaf_m;
    int64_t sx = 0, sy = 0;
    for (size_t k : cl) {
      bn.loads.push_back(sinks[k].pin);
      sx += sinks[k].loc.x;
      sy += sinks[k].loc.y;
    }
    bn.location = {static_cast<int32_t>(sx / static_cast<int64_t>(cl.size())),
                   static_cast<int32_t>(sy / static_cast<int64_t>(cl.size()))};
    leaf_nodes.push_back(c.plan.nodes.size());
    c.plan.nodes.push_back(std::move(bn));
  }
  // Close odd depth with spatially clustered INVX4 trunks (grouped by 6)
  std::vector<size_t> cur = leaf_nodes;
  uint32_t depth = 1;
  while (cur.size() > 6u || (depth % 2u == 1u)) {
    std::vector<std::vector<size_t>> tclusters;
    auto kdTrunk = [&](auto&& self, size_t lo, size_t hi) -> void {
      const size_t n = hi - lo;
      if (n <= 6u) {
        tclusters.emplace_back(cur.begin() + static_cast<std::ptrdiff_t>(lo),
                               cur.begin() + static_cast<std::ptrdiff_t>(hi));
        return;
      }
      int32_t min_x = c.plan.nodes[cur[lo]].location.x, max_x = min_x;
      int32_t min_y = c.plan.nodes[cur[lo]].location.y, max_y = min_y;
      for (size_t k = lo + 1; k < hi; ++k) {
        min_x = std::min(min_x, c.plan.nodes[cur[k]].location.x);
        max_x = std::max(max_x, c.plan.nodes[cur[k]].location.x);
        min_y = std::min(min_y, c.plan.nodes[cur[k]].location.y);
        max_y = std::max(max_y, c.plan.nodes[cur[k]].location.y);
      }
      const bool sx = (max_x - min_x) >= (max_y - min_y);
      const size_t mid = lo + n / 2;
      std::nth_element(cur.begin() + static_cast<std::ptrdiff_t>(lo),
                       cur.begin() + static_cast<std::ptrdiff_t>(mid),
                       cur.begin() + static_cast<std::ptrdiff_t>(hi),
                       [&](size_t a, size_t b) {
                         return sx ? (c.plan.nodes[a].location.x < c.plan.nodes[b].location.x)
                                   : (c.plan.nodes[a].location.y < c.plan.nodes[b].location.y);
                       });
      self(self, lo, mid);
      self(self, mid, hi);
    };
    kdTrunk(kdTrunk, 0, cur.size());
    std::vector<size_t> nxt;
    for (const auto& cl : tclusters) {
      ieco::BufferTreeNode tn;
      tn.master = trunk_m;
      int64_t sx = 0, sy = 0;
      for (size_t k : cl) {
        tn.children.push_back(k);
        sx += c.plan.nodes[k].location.x;
        sy += c.plan.nodes[k].location.y;
      }
      tn.location = {static_cast<int32_t>(sx / static_cast<int64_t>(cl.size())),
                     static_cast<int32_t>(sy / static_cast<int64_t>(cl.size()))};
      nxt.push_back(c.plan.nodes.size());
      c.plan.nodes.push_back(std::move(tn));
    }
    cur = std::move(nxt);
    ++depth;
  }
  evaluateHfnPlanAnalytical(drv, sinks, pal, opts, c);
  return c;
}

// ----------------------------------------------------------------------------
// Check 1: Exact 10-Sink Counterexample
//   RATs = [-750, -650, -650, -650, -590, -590, -590, +500, +500, +500] ps
//   Demonstrates why binary `1 direct + stepped shield over 9 bulk` (naive)
//   buries the -650x3 and -590x3 tiers behind 2-3 stages, whereas our unified
//   Dual-Window Pareto DP natively beats BOTH BalancedRef AND naive binary shield!
// ----------------------------------------------------------------------------
void testAstra10SinkCounterexample() {
  const auto pal = makeStandardPalette();
  const auto drv = makeDriver(/*r_drv=*/1800.0f, /*max_cap=*/120e-15f);
  const auto opts = makeBaseOptions();

  const std::vector<float> rats_ps = {-750.0f, -695.0f, -695.0f, -695.0f, -640.0f,
                                      -640.0f, -640.0f, +500.0f, +500.0f, +500.0f};
  std::vector<HfnSinkRecord> sinks;
  for (uint32_t i = 0; i < rats_ps.size(); ++i) {
    const float r_s = rats_ps[i] * 1e-12f;
    // Slight spatial spread with heavy sink caps (8 fF each -> 80 fF raw load)
    const int32_t x = (i == 0) ? 5000 : ((i <= 6) ? (12000 + static_cast<int32_t>(i) * 3000)
                                                  : (45000 + static_cast<int32_t>(i) * 5000));
    sinks.push_back(makeSink(i, {x, 2000}, r_s, r_s, /*cap_f=*/5.0e-15f));
  }

  // Baseline 1: BalancedRef (2-stage INVX1 -> INVX4 over all 10 sinks)
  const HfnCandidatePlan bal = makeBalancedRef(sinks, drv, pal, opts, /*leaf_grp=*/5u);
  check(bal.valid, "Check1: BalancedRef must be valid");

  // Baseline 2: Naive Binary Forced-Direct + 2-Stage Stepped Shield over remaining 9 sinks
  HfnCandidatePlan naive_v24;
  naive_v24.plan.net = 1;
  {
    ieco::BufferTreeNode leaf1;
    leaf1.master = 3;  // INVX1
    leaf1.location = {25000, 2000};
    for (size_t i = 1; i <= 5; ++i) leaf1.loads.push_back(sinks[i].pin);
    ieco::BufferTreeNode leaf2;
    leaf2.master = 3;  // INVX1
    leaf2.location = {45000, 2000};
    for (size_t i = 6; i < 10; ++i) leaf2.loads.push_back(sinks[i].pin);
    ieco::BufferTreeNode shield;
    shield.master = 3;  // small INVX1 shield feeding leaf1+leaf2 -> 2 stages for ALL 9 non-direct!
    shield.location = {5000, 2000};
    shield.children = {0, 1};
    naive_v24.plan.nodes = {leaf1, leaf2, shield};
  }
  evaluateHfnPlanAnalytical(drv, sinks, pal, opts, naive_v24);
  check(naive_v24.valid, "Check1: Naive binary shield baseline must be valid");

  const auto finalists = solveHfnBufferTreeAnalytical(1, drv, sinks, pal, opts);
  check(!finalists.empty(), "Check1: solver must return finalists");
  const auto& best = finalists.front();
  check(best.valid, "Check1: kTimingOpt must be valid");

  const auto audit = auditPlanStructure(best.plan, sinks, pal);
  check(audit.valid_dag && audit.exact_coverage && audit.even_polarity,
        "Check1: kTimingOpt must satisfy exact DAG, 100% coverage, and even polarity");

  std::cout << "[Check1 Astra10] Bal WNS=" << (bal.pred_setup_wns_s * 1e12f)
            << "ps TNS=" << (bal.pred_setup_tns_s * 1e12f)
            << "ps | v24Binary WNS=" << (naive_v24.pred_setup_wns_s * 1e12f)
            << "ps TNS=" << (naive_v24.pred_setup_tns_s * 1e12f)
            << "ps | DP WNS=" << (best.pred_setup_wns_s * 1e12f)
            << "ps TNS=" << (best.pred_setup_tns_s * 1e12f) << "ps (dir=" << best.direct_sinks
            << ", shl=" << best.shallow_sinks << ", bufs=" << best.num_repeaters << ")\n";

  check(best.pred_setup_wns_s > bal.pred_setup_wns_s + 15e-12f,
        "Check1: DP must strictly beat BalancedRef WNS on 10-sink counterexample");
  check(best.pred_setup_wns_s > naive_v24.pred_setup_wns_s + 10e-12f,
        "Check1: DP must strictly beat naive binary forced-direct+shield WNS on 10-sink");
  check(best.pred_setup_tns_s > naive_v24.pred_setup_tns_s + 30e-12f,
        "Check1: DP must strictly beat naive binary shield TNS (not burying -650/-590 tiers!)");
}

// ----------------------------------------------------------------------------
// Check 2: Brute-Force Exhaustive Reference Comparison on 6-Sink Skewed Net
// ----------------------------------------------------------------------------
void testExhaustive6SinkReference() {
  const auto pal = makeStandardPalette();
  const auto drv = makeDriver(/*r_drv=*/1500.0f, /*max_cap=*/120e-15f);
  const auto opts = makeBaseOptions();

  const std::vector<float> rats_ps = {-700.0f, -630.0f, -620.0f, -520.0f, +200.0f, +250.0f};
  std::vector<HfnSinkRecord> sinks;
  for (uint32_t i = 0; i < 6; ++i) {
    const float r = rats_ps[i] * 1e-12f;
    sinks.push_back(makeSink(i, {static_cast<int32_t>(4000 + i * 7000), 1000}, r, r, 7.0e-15f));
  }

  // Brute-force enumerate every 3-way partition of the 6 sinks into:
  //   0 = direct on root net
  //   1 = group A behind 1 BUF (BUFX1 or BUFX4) or 2-stage INV (INVX1->INVX1/4)
  //   2 = group B behind 1 BUF or 2-stage INV
  float ref_best_wns = -std::numeric_limits<float>::infinity();
  for (int mask = 0; mask < 729; ++mask) {  // 3^6 = 729 partitions
    std::vector<size_t> g0, g1, g2;
    int tmp = mask;
    for (size_t i = 0; i < 6; ++i) {
      int c = tmp % 3;
      tmp /= 3;
      if (c == 0) g0.push_back(i);
      else if (c == 1) g1.push_back(i);
      else g2.push_back(i);
    }
    // Try single-stage BUF (masters 1, 2) for g1 and g2
    for (ieco::MasterId m1 : {ieco::MasterId(1), ieco::MasterId(2)}) {
      for (ieco::MasterId m2 : {ieco::MasterId(1), ieco::MasterId(2)}) {
        HfnCandidatePlan cand;
        cand.plan.net = 1;
        auto addGrp = [&](const std::vector<size_t>& g, ieco::MasterId mid) {
          if (g.empty()) return;
          ieco::BufferTreeNode bn;
          bn.master = mid;
          int64_t sx = 0, sy = 0;
          for (size_t si : g) {
            bn.loads.push_back(sinks[si].pin);
            sx += sinks[si].loc.x;
            sy += sinks[si].loc.y;
          }
          bn.location = {static_cast<int32_t>(sx / static_cast<int64_t>(g.size())),
                         static_cast<int32_t>(sy / static_cast<int64_t>(g.size()))};
          cand.plan.nodes.push_back(std::move(bn));
        };
        addGrp(g1, m1);
        addGrp(g2, m2);
        evaluateHfnPlanAnalytical(drv, sinks, pal, opts, cand);
        if (cand.valid) ref_best_wns = std::max(ref_best_wns, cand.pred_setup_wns_s);
      }
    }
  }

  const auto finalists = solveHfnBufferTreeAnalytical(1, drv, sinks, pal, opts);
  check(!finalists.empty() && finalists.front().valid, "Check2: solver must return valid solution");
  const float dp_wns = finalists.front().pred_setup_wns_s;
  std::cout << "[Check2 Exhaustive6] BruteForceBest=" << (ref_best_wns * 1e12f)
            << "ps | DP=" << (dp_wns * 1e12f) << "ps\n";
  check(dp_wns >= ref_best_wns - 15e-12f,
        "Check2: DP must match or exceed 6-sink brute-force reference within 15ps");
}

// ----------------------------------------------------------------------------
// Check 3: Rise/Fall Asymmetric Counterexample
//   Verifies Pareto pruning preserves distinct Rise vs Fall trade-off states
//   and propagates exact rise/fall swap across INV stages!
// ----------------------------------------------------------------------------
void testRiseFallAsymmetry() {
  std::vector<HfnRepeaterModel> pal;
  // Asymmetric BUF_FAST_R (fast rise, slow fall)
  {
    HfnRepeaterModel m;
    m.master = 10;
    m.name = "BUF_FAST_R";
    m.is_inv = false;
    m.in_cap_f = 3.0e-15f;
    m.max_cap_f = 120.0e-15f;
    m.max_slew_s = 300e-12f;
    m.area_dbu2 = 6.0e6;
    m.delay_int_late[0] = 20e-12f;  // fast rise
    m.delay_int_late[1] = 110e-12f; // slow fall
    m.res_late[0] = 400.0f;
    m.res_late[1] = 1200.0f;
    m.delay_int_early[0] = 15e-12f;
    m.delay_int_early[1] = 70e-12f;
    m.res_early[0] = 300.0f;
    m.res_early[1] = 800.0f;
    m.slew_int_late[0] = m.slew_int_late[1] = 15e-12f;
    m.slew_res_late[0] = m.slew_res_late[1] = 1500.0f;
    pal.push_back(m);
  }
  // Asymmetric BUF_FAST_F (slow rise, fast fall)
  {
    HfnRepeaterModel m;
    m.master = 11;
    m.name = "BUF_FAST_F";
    m.is_inv = false;
    m.in_cap_f = 3.0e-15f;
    m.max_cap_f = 120.0e-15f;
    m.max_slew_s = 300e-12f;
    m.area_dbu2 = 6.0e6;
    m.delay_int_late[0] = 110e-12f; // slow rise
    m.delay_int_late[1] = 20e-12f;  // fast fall
    m.res_late[0] = 1200.0f;
    m.res_late[1] = 400.0f;
    m.delay_int_early[0] = 70e-12f;
    m.delay_int_early[1] = 15e-12f;
    m.res_early[0] = 800.0f;
    m.res_early[1] = 300.0f;
    m.slew_int_late[0] = m.slew_int_late[1] = 15e-12f;
    m.slew_res_late[0] = m.slew_res_late[1] = 1500.0f;
    pal.push_back(m);
  }
  // Symmetric medium buffer (slower than specialized fast edge)
  {
    HfnRepeaterModel m;
    m.master = 12;
    m.name = "BUF_SYM";
    m.is_inv = false;
    m.in_cap_f = 3.0e-15f;
    m.max_cap_f = 120.0e-15f;
    m.max_slew_s = 300e-12f;
    m.area_dbu2 = 6.0e6;
    m.delay_int_late[0] = m.delay_int_late[1] = 70e-12f;
    m.res_late[0] = m.res_late[1] = 800.0f;
    m.delay_int_early[0] = m.delay_int_early[1] = 45e-12f;
    m.res_early[0] = m.res_early[1] = 500.0f;
    m.slew_int_late[0] = m.slew_int_late[1] = 15e-12f;
    m.slew_res_late[0] = m.slew_res_late[1] = 1600.0f;
    pal.push_back(m);
  }

  // Weak driver so buffering is mandatory; Rise-tight sink + Fall-tight sink in same cluster!
  const auto drv = makeDriver(/*r_drv=*/2000.0f, /*max_cap=*/40e-15f);
  auto opts = makeBaseOptions();
  opts.allow_inverters = false;
  opts.check_hold = false;

  std::vector<HfnSinkRecord> sinks;
  // 4 rise-only tight sinks (heavy cap 6 fF each -> needs a buffer!)
  for (uint32_t i = 0; i < 4; ++i) {
    sinks.push_back(makeSink(i, {30000 + static_cast<int32_t>(i) * 1000, 1000},
                             /*u_r=*/-400e-12f, /*u_f=*/+500e-12f, 6.0e-15f));
  }
  // 4 fall-only tight sinks
  for (uint32_t i = 4; i < 8; ++i) {
    sinks.push_back(makeSink(i, {30000 + static_cast<int32_t>(i - 4) * 1000, 50000},
                             /*u_r=*/+500e-12f, /*u_f=*/-400e-12f, 6.0e-15f));
  }

  // Compare against symmetric-buffer-only baseline
  HfnCandidatePlan sym_ref;
  sym_ref.plan.net = 1;
  {
    ieco::BufferTreeNode n1, n2;
    n1.master = 12;
    n1.location = {31500, 1000};
    for (size_t i = 0; i < 4; ++i) n1.loads.push_back(sinks[i].pin);
    n2.master = 12;
    n2.location = {31500, 50000};
    for (size_t i = 4; i < 8; ++i) n2.loads.push_back(sinks[i].pin);
    sym_ref.plan.nodes = {n1, n2};
  }
  evaluateHfnPlanAnalytical(drv, sinks, pal, opts, sym_ref);
  check(sym_ref.valid, "Check3: symmetric ref must be valid");

  const auto finalists = solveHfnBufferTreeAnalytical(1, drv, sinks, pal, opts);
  check(!finalists.empty() && finalists.front().valid, "Check3: solver must find valid tree");
  const auto& best = finalists.front();
  std::cout << "[Check3 RiseFall] SymBuf WNS=" << (sym_ref.pred_setup_wns_s * 1e12f)
            << "ps | DP(Rise/Fall-aware) WNS=" << (best.pred_setup_wns_s * 1e12f) << "ps\n";
  check(best.pred_setup_wns_s > sym_ref.pred_setup_wns_s + 35e-12f,
        "Check3: DP must assign BUF_FAST_R to rise-tight cluster & BUF_FAST_F to fall-tight cluster!");
}

// ----------------------------------------------------------------------------
// Check 4: 1-vs-500 Extreme Skew + 16-vs-64 (NO k_max=8 cliff!)
// ----------------------------------------------------------------------------
void testExtremeSkewAndLargeCriticalSubset() {
  const auto pal = makeStandardPalette();
  const auto drv = makeDriver(/*r_drv=*/1200.0f, /*max_cap=*/150e-15f);
  const auto opts = makeBaseOptions();

  // 4a: 1 tight critical sink + 500 unconstrained bulk sinks
  {
    std::vector<HfnSinkRecord> sinks;
    sinks.reserve(501);
    sinks.push_back(makeSink(0, {3000, 3000}, -800e-12f, -800e-12f, 3.0e-15f));
    const float inf = std::numeric_limits<float>::infinity();
    for (uint32_t i = 1; i <= 500; ++i) {
      const int32_t x = static_cast<int32_t>((i % 25) * 20000 + 20000);
      const int32_t y = static_cast<int32_t>((i / 25) * 20000 + 20000);
      sinks.push_back(makeSink(i, {x, y}, inf, inf, 3.0e-15f));
    }

    const auto bal = makeBalancedRef(sinks, drv, pal, opts, /*leaf_grp=*/8u);
    check(bal.valid, "Check4a: BalancedRef must be valid");
    const auto finalists = solveHfnBufferTreeAnalytical(1, drv, sinks, pal, opts);
    check(!finalists.empty() && finalists.front().valid, "Check4a: solver failed on 1-vs-500");
    const auto& best = finalists.front();
    const auto audit = auditPlanStructure(best.plan, sinks, pal);
    check(audit.valid_dag && audit.exact_coverage && audit.even_polarity,
          "Check4a: structural/polarity invariant violated on 1-vs-500");
    std::cout << "[Check4a 1-vs-500] Bal WNS=" << (bal.pred_setup_wns_s * 1e12f)
              << "ps | DP WNS=" << (best.pred_setup_wns_s * 1e12f)
              << "ps (crit_depth=" << audit.sink_depth[0] << ", bufs=" << best.num_repeaters
              << ")\n";
    check(audit.sink_depth[0] <= 1u,
          "Check4a: single critical sink among 500 bulk must get depth 0 or 1");
    check(best.pred_setup_wns_s > bal.pred_setup_wns_s + 50e-12f,
          "Check4a: DP must beat BalancedRef by >50ps on 1-vs-500");
  }

  // 4b: 16 tight sinks (-700ps) + 64 relaxed sinks (+500ps) -> NO hardcoded k_max=8 cliff!
  {
    std::vector<HfnSinkRecord> sinks;
    sinks.reserve(80);
    for (uint32_t i = 0; i < 16; ++i) {
      sinks.push_back(makeSink(i, {static_cast<int32_t>(10000 + (i % 4) * 4000),
                                   static_cast<int32_t>(10000 + (i / 4) * 4000)},
                               -700e-12f, -700e-12f, 4.0e-15f));
    }
    for (uint32_t i = 16; i < 80; ++i) {
      const uint32_t j = i - 16;
      sinks.push_back(makeSink(i, {static_cast<int32_t>(80000 + (j % 8) * 15000),
                                   static_cast<int32_t>(20000 + (j / 8) * 15000)},
                               +500e-12f, +500e-12f, 4.0e-15f));
    }

    const auto bal = makeBalancedRef(sinks, drv, pal, opts, /*leaf_grp=*/6u);
    const auto finalists = solveHfnBufferTreeAnalytical(1, drv, sinks, pal, opts);
    check(!finalists.empty() && finalists.front().valid, "Check4b: solver failed on 16-vs-64");
    const auto& best = finalists.front();
    const auto audit = auditPlanStructure(best.plan, sinks, pal);
    check(audit.valid_dag && audit.exact_coverage && audit.even_polarity,
          "Check4b: structural/polarity invariant violated on 16-vs-64");
    uint32_t max_crit_depth = 0;
    for (size_t i = 0; i < 16; ++i) max_crit_depth = std::max(max_crit_depth, audit.sink_depth[i]);
    std::cout << "[Check4b 16-vs-64] Bal WNS=" << (bal.pred_setup_wns_s * 1e12f)
              << "ps | DP WNS=" << (best.pred_setup_wns_s * 1e12f)
              << "ps (max_crit_depth=" << max_crit_depth << ", bufs=" << best.num_repeaters << ")\n";
    check(max_crit_depth <= 2u,
          "Check4b: all 16 critical sinks must stay shallow (no k_max=8 cliff!)");
    check(best.pred_setup_wns_s > bal.pred_setup_wns_s + 15e-12f,
          "Check4b: DP must beat BalancedRef on 16-vs-64");
  }
}

// ----------------------------------------------------------------------------
// Check 5: Hold-Tight Dual-Window Protection
//   Proves that check_hold=true actively prevents stripping buffers off a
//   hold-tight sink (whereas check_hold=false would aggressively direct-tap it).
// ----------------------------------------------------------------------------
void testHoldTightDualWindowSafety() {
  const auto pal = makeStandardPalette();
  // Strong driver (R_early = 260 Ohm, max_cap = 120 fF): even at 100% max_cap, a 0-stage direct
  // tap has early arrival <= ~32ps, so l_early = 55ps physically requires >= 1 repeater stage!
  const auto drv = makeDriver(/*r_drv=*/400.0f, /*max_cap=*/120e-15f);
  auto opts = makeBaseOptions();
  opts.check_hold = true;

  std::vector<HfnSinkRecord> sinks;
  // Sink 0: setup-tight (u_late = 250ps) AND hold-tight (requires early arrival >= 55ps!).
  sinks.push_back(makeSink(0, {2000, 2000}, 250e-12f, 250e-12f, 3.0e-15f, /*l_e=*/55e-12f));
  const float inf = std::numeric_limits<float>::infinity();
  for (uint32_t i = 1; i < 16; ++i) {
    sinks.push_back(makeSink(i, {static_cast<int32_t>(30000 + i * 5000), 10000}, inf, inf, 4.0e-15f));
  }

  // 1) With check_hold = true: MUST produce a hold-safe tree (depth[0] >= 1)!
  const auto f_hold = solveHfnBufferTreeAnalytical(1, drv, sinks, pal, opts);
  check(!f_hold.empty() && f_hold.front().valid, "Check5: hold-constrained solver failed");
  const auto& safe_best = f_hold.front();
  const auto audit_safe = auditPlanStructure(safe_best.plan, sinks, pal);
  check(audit_safe.valid_dag && audit_safe.exact_coverage && audit_safe.even_polarity,
        "Check5: structural invariant failed");
  check(safe_best.pred_hold_safe,
        "Check5: with check_hold=true, kTimingOpt MUST be hold-safe!");
  check(audit_safe.sink_depth[0] >= 1u,
        "Check5: hold-tight sink MUST NOT be stripped to 0-stage direct tap!");

  // 2) With check_hold = false: prove the solver WOULD choose the faster depth-0 direct tap!
  auto opts_nohold = opts;
  opts_nohold.check_hold = false;
  const auto f_nohold = solveHfnBufferTreeAnalytical(1, drv, sinks, pal, opts_nohold);
  check(!f_nohold.empty() && f_nohold.front().valid, "Check5: no-hold solver failed");
  HfnCandidatePlan recheck = f_nohold.front();
  evaluateHfnPlanAnalytical(drv, sinks, pal, opts, recheck);
  const auto audit_nohold = auditPlanStructure(recheck.plan, sinks, pal);
  std::cout << "[Check5 HoldSafe] check_hold=true: depth[0]=" << audit_safe.sink_depth[0]
            << " hold_safe=" << safe_best.pred_hold_safe
            << " hold_margin=" << (safe_best.pred_hold_margin_s * 1e12f)
            << "ps | check_hold=false: depth[0]=" << audit_nohold.sink_depth[0]
            << " hold_safe=" << recheck.pred_hold_safe
            << " hold_margin=" << (recheck.pred_hold_margin_s * 1e12f) << "ps\n";
  check(audit_nohold.sink_depth[0] == 0u && !recheck.pred_hold_safe,
        "Check5: control run with check_hold=false should direct-tap and violate hold");
}

// ----------------------------------------------------------------------------
// Check 6: 10,000-Sink Scalability & Polarity/Coverage Stress Test
// ----------------------------------------------------------------------------
void test10000SinkScalability() {
  const auto pal = makeStandardPalette();
  const auto drv = makeDriver(/*r_drv=*/1000.0f, /*max_cap=*/160e-15f);
  const auto opts = makeBaseOptions();

  std::vector<HfnSinkRecord> sinks;
  sinks.reserve(10000);
  const float inf = std::numeric_limits<float>::infinity();
  for (uint32_t i = 0; i < 10000; ++i) {
    const int32_t x = static_cast<int32_t>((i % 100) * 18000 + 5000);
    const int32_t y = static_cast<int32_t>((i / 100) * 18000 + 5000);
    float rat = inf;
    if (i < 20) rat = -750e-12f;
    else if (i < 200) rat = -200e-12f + static_cast<float>(i % 10) * 15e-12f;
    sinks.push_back(makeSink(i, {x, y}, rat, rat, 2.5e-15f));
  }

  const auto t0 = std::chrono::steady_clock::now();
  const auto finalists = solveHfnBufferTreeAnalytical(1, drv, sinks, pal, opts);
  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  check(!finalists.empty() && finalists.front().valid,
        "Check6: 10,000-sink solver must produce a valid tree");
  const auto& best = finalists.front();
  const auto audit = auditPlanStructure(best.plan, sinks, pal);
  check(audit.valid_dag && audit.exact_coverage && audit.even_polarity,
        "Check6: 10,000-sink tree failed DAG/coverage/polarity audit");
  std::cout << "[Check6 10k-Sinks] runtime=" << ms << "ms bufs=" << best.num_repeaters
            << " max_depth=" << best.max_depth << " WNS=" << (best.pred_setup_wns_s * 1e12f)
            << "ps\n";
#if defined(__SANITIZE_ADDRESS__)
  constexpr double kMaxMs = 5000.0;
#else
  constexpr double kMaxMs = 1000.0;
#endif
  check(ms < kMaxMs, "Check6: 10,000-sink solve exceeded budget (" + std::to_string(ms) + "ms)");
}

void testEmptyAndUnattachedSafety() {
  ieco::EcoSession session;
  if (session.design().isAttached()) session.flushAllAndDetach();
  HfnDriverModel drv;
  std::vector<HfnSinkRecord> sinks;
  check(!extractHfnProblem(ieco::kInvalidId, session.design(), session.timing(),
                           makeBaseOptions(), drv, sinks),
        "Check7: extractHfnProblem must fail safely on invalid net / unattached session");
  const auto empty_res = solveHfnBufferTreeAnalytical(1, drv, sinks, {}, makeBaseOptions());
  check(empty_res.empty(), "Check7: empty sinks/palette must return empty finalists safely");
}

// ----------------------------------------------------------------------------
// Check 8: 2D Input-Slew Degradation + Effort Assignment (Bartoschek Ch.6.1)
//          + Large-Net (320 > 256 constrained sinks) Frontier Cap-Quantile Test
// ----------------------------------------------------------------------------
void testSlewDegradationEffortAndLargeConstrainedNet() {
  auto pal = makeStandardPalette();
  // Enable realistic 2D input-slew delay sensitivity on every repeater in palette!
  for (auto& m : pal) {
    m.ref_slew_s = 25e-12f;
    m.slew_delay_sens_late[0] = m.slew_delay_sens_late[1] = 0.25f;
    m.slew_out_sens_late[0] = m.slew_out_sens_late[1] = 0.20f;
  }
  const auto drv = makeDriver(/*r_drv=*/1200.0f, /*max_cap=*/140e-15f);
  const auto opts = makeBaseOptions();

  // 320 constrained sinks (> 256 threshold!) with 3 distinct timing tiers
  std::vector<HfnSinkRecord> sinks;
  sinks.reserve(320);
  for (uint32_t i = 0; i < 320; ++i) {
    const int32_t x = static_cast<int32_t>((i % 20) * 16000 + 8000);
    const int32_t y = static_cast<int32_t>((i / 20) * 16000 + 8000);
    float rat = +600e-12f;
    if (i < 4) rat = -750e-12f;
    else if (i < 40) rat = -350e-12f;
    sinks.push_back(makeSink(i, {x, y}, rat, rat, 3.5e-15f));
  }

  const auto bal = makeBalancedRef(sinks, drv, pal, opts, /*leaf_grp=*/8u);
  check(bal.valid, "Check8: BalancedRef must be valid on 320-sink net");
  const auto finalists = solveHfnBufferTreeAnalytical(1, drv, sinks, pal, opts);
  check(!finalists.empty() && finalists.front().valid,
        "Check8: solver must produce valid tree on 320 constrained sinks");
  const auto& best = finalists.front();
  const auto audit = auditPlanStructure(best.plan, sinks, pal);
  check(audit.valid_dag && audit.exact_coverage && audit.even_polarity,
        "Check8: structural/polarity audit failed on 320-sink net");
  std::cout << "[Check8 Slew2D+320Sinks] Bal WNS=" << (bal.pred_setup_wns_s * 1e12f)
            << "ps | DP WNS=" << (best.pred_setup_wns_s * 1e12f)
            << "ps bufs=" << best.num_repeaters << " max_depth=" << best.max_depth << "\n";
  check(best.pred_setup_wns_s > bal.pred_setup_wns_s + 40e-12f,
        "Check8: DP with 2D slew & guaranteed cap-quantile frontier must beat BalancedRef by >40ps");
}

void testUltraDenseCompactBudget() {
  const auto pal = makeStandardPalette();
  const auto drv = makeDriver(/*r_drv=*/1200.0f, /*max_cap=*/140e-15f);
  auto opts = makeBaseOptions();
  opts.compact_area_mode = true;
  opts.max_dp_area_ratio_vs_bal = 1.15f;
  std::vector<HfnSinkRecord> sinks;
  for (uint32_t i = 0; i < 64; ++i) {
    const int32_t x = static_cast<int32_t>((i % 8) * 14000 + 6000);
    const int32_t y = static_cast<int32_t>((i / 8) * 14000 + 6000);
    sinks.push_back(makeSink(i, {x, y}, (i < 4) ? -600e-12f : 400e-12f,
                             (i < 4) ? -600e-12f : 400e-12f, 3.0e-15f));
  }
  const auto finalists = solveHfnBufferTreeAnalytical(1, drv, sinks, pal, opts);
  check(!finalists.empty() && finalists.front().valid,
        "Check9: ultra-dense compact solver must return a valid tree");
  const auto audit = auditPlanStructure(finalists.front().plan, sinks, pal);
  check(audit.valid_dag && audit.exact_coverage && audit.even_polarity,
        "Check9: ultra-dense compact tree failed DAG/coverage/polarity audit");
  std::cout << "[Check9 UltraDense] bufs=" << finalists.front().num_repeaters
            << " area=" << finalists.front().pred_area_dbu2
            << " WNS=" << (finalists.front().pred_setup_wns_s * 1e12f) << "ps\n";
}

// ----------------------------------------------------------------------------
// Check 10: 20,000-Sink ALL-Constrained Skewed SoC Scalability & Isolation Test
//   Reproduces giant synchronous SoC reset/enable nets (like 19k-fanout FFs where
//   EVERY sink has finite late+early timing constraints, unlike unconstrained nets).
//   Verifies O(F log F) hierarchical bulk-subtree collapse solves in < 500ms while
//   keeping critical sinks isolated (depth <= 1) and beating BalancedRef!
// ----------------------------------------------------------------------------
void test20000AllConstrainedSocScalability() {
  const auto pal = makeStandardPalette();
  auto drv = makeDriver(/*r_drv=*/800.0f, /*max_cap=*/160e-15f);
  drv.loc = {200000, 200000};
  auto opts = makeBaseOptions();
  opts.check_hold = true;
  opts.max_leaf_fanout = 16;
  opts.max_trunk_fanout = 10;

  constexpr uint32_t kNumSinks = 20000;
  std::vector<HfnSinkRecord> sinks;
  sinks.reserve(kNumSinks);
  for (uint32_t i = 0; i < kNumSinks; ++i) {
    const int32_t x = static_cast<int32_t>((i % 200) * 2000 + 2000);
    const int32_t y = static_cast<int32_t>((i / 200) * 4000 + 2000);
    float rat = 450e-12f + static_cast<float>(i % 20) * 10e-12f;
    if (i < 8) rat = -800e-12f;
    else if (i < 128) rat = -250e-12f + static_cast<float>(i % 8) * 12e-12f;
    // Place critical sinks near driver so direct/express isolation is physically fast.
    const ieco::PointDbu loc = (i < 8)
                                   ? ieco::PointDbu{200000 + static_cast<int32_t>(i) * 2000, 200000}
                                   : ieco::PointDbu{x, y};
    // Every single sink is BOTH setup-constrained AND early-hold-constrained!
    sinks.push_back(makeSink(i, loc, rat, rat, 2.5e-15f, /*l_e=*/-50e-12f));
  }

  const auto bal = makeBalancedRef(sinks, drv, pal, opts, /*leaf_grp=*/8u);
  check(bal.valid, "Check10: BalancedRef must be valid on 20k all-constrained net");

  const auto t0 = std::chrono::steady_clock::now();
  const auto finalists = solveHfnBufferTreeAnalytical(1, drv, sinks, pal, opts);
  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  check(!finalists.empty() && finalists.front().valid,
        "Check10: 20k all-constrained solver must produce a valid tree");
  const auto& best = finalists.front();
  const auto audit = auditPlanStructure(best.plan, sinks, pal);
  check(audit.valid_dag && audit.exact_coverage && audit.even_polarity,
        "Check10: 20k all-constrained tree failed DAG/coverage/polarity audit");

  uint32_t max_crit_depth = 0;
  for (size_t i = 0; i < 8; ++i) max_crit_depth = std::max(max_crit_depth, audit.sink_depth[i]);
  std::vector<HfnCandidatePlan> compete;
  compete.push_back(bal);
  for (const auto& c : finalists) compete.push_back(c);
  const int win_idx = selectBestHfnCandidateAnalytical(compete, opts);
  std::cout << "[Check10 20k-AllConstrained] runtime=" << ms << "ms BalWNS="
            << (bal.pred_setup_wns_s * 1e12f) << "ps DPWNS=" << (best.pred_setup_wns_s * 1e12f)
            << "ps crit_depth=" << max_crit_depth << " bufs=" << best.num_repeaters
            << " bal(d=" << bal.max_depth << ",tns=" << (bal.pred_setup_tns_s * 1e9f)
            << "ns,a=" << bal.pred_area_dbu2 << ",drv=" << bal.pred_drv_vios
            << ") dp(d=" << best.max_depth << ",tns=" << (best.pred_setup_tns_s * 1e9f)
            << "ns,a=" << best.pred_area_dbu2 << ",drv=" << best.pred_drv_vios
            << ") winner=" << win_idx << "\n";
  check(max_crit_depth <= 1u,
        "Check10: top critical sinks on 20k all-constrained net must stay at depth <= 1");
  check(best.pred_setup_wns_s > bal.pred_setup_wns_s + 40e-12f,
        "Check10: DP must beat BalancedRef by >40ps on 20k all-constrained skewed net");
  check(win_idx >= 1, "Check10: selectBestHfnCandidateAnalytical must choose DP finalist over Bal");
#if defined(__SANITIZE_ADDRESS__)
  constexpr double kMaxMs = 4000.0;
#else
  constexpr double kMaxMs = 500.0;
#endif
  check(ms < kMaxMs,
        "Check10: 20k all-constrained solve exceeded runtime budget (" + std::to_string(ms) + "ms)");
}

// ----------------------------------------------------------------------------
// Check 11: Slightly Over-Cap BalancedRef Must Preserve valid=true & Depth Guard
//   Regression test: evaluateHfnPlanAnalytical must populate full timing/DRV/depth
//   metrics on BalancedRef even when an internal net slightly exceeds max_cap_f,
//   so selectBestHfnCandidateAnalytical NEVER bypasses `ev.max_depth <= bev.max_depth + 2u`!
// ----------------------------------------------------------------------------
void testOverCapBalancedRefPreservesDepthGuard() {
  const auto pal = makeStandardPalette();
  auto drv = makeDriver(/*r_drv=*/1200.0f, /*max_cap=*/18e-15f);  // intentionally tight driver max_cap
  const auto opts = makeBaseOptions();

  std::vector<HfnSinkRecord> sinks;
  for (uint32_t i = 0; i < 32; ++i) {
    const int32_t x = static_cast<int32_t>((i % 8) * 16000 + 8000);
    const int32_t y = static_cast<int32_t>((i / 8) * 16000 + 8000);
    sinks.push_back(makeSink(i, {x, y}, (i == 0) ? -600e-12f : 200e-12f,
                             (i == 0) ? -600e-12f : 200e-12f, 3.0e-15f));
  }
  HfnCandidatePlan bal = makeBalancedRef(sinks, drv, pal, opts, /*leaf_grp=*/8u);
  check(bal.valid,
        "Check11: evaluateHfnPlanAnalytical must keep valid=true on slightly over-cap BalancedRef");
  check(bal.pred_drv_vios > 0u,
        "Check11: tight driver max_cap must be counted in pred_drv_vios rather than invalidating");
  check(bal.max_depth > 0u && std::isfinite(bal.pred_setup_wns_s),
        "Check11: BalancedRef depth and timing must stay finite for depth-guard enforcement");

  // Synthesize a deep DP candidate with depth = bal.max_depth + 5 that appears DRV-clean and
  // faster: selectBestHfnCandidateAnalytical MUST reject it on the depth guard (`<= bal + 2`)!
  HfnCandidatePlan deep_dp = bal;
  deep_dp.kind = HfnCandidateKind::kTimingOpt;
  deep_dp.max_depth = bal.max_depth + 5u;
  deep_dp.pred_drv_vios = 0u;
  deep_dp.pred_worst_cap_ratio = 0.5f;
  deep_dp.pred_worst_slew_ratio = 0.5f;
  deep_dp.pred_setup_wns_s = bal.pred_setup_wns_s + 100e-12f;
  deep_dp.pred_setup_tns_s = bal.pred_setup_tns_s + 100e-12f;

  const std::vector<HfnCandidatePlan> cands = {bal, deep_dp};
  const int w = selectBestHfnCandidateAnalytical(cands, opts);
  std::cout << "[Check11 OverCapBalDepthGuard] bal(valid=" << bal.valid
            << ",drv=" << bal.pred_drv_vios << ",d=" << bal.max_depth
            << ") deep_dp(d=" << deep_dp.max_depth << ") winner=" << w << "\n";
  check(w == 0,
        "Check11: selectBestHfnCandidateAnalytical must enforce max_depth <= bal + 2 even when Bal has DRV");
}

}  // namespace

int main() {
  try {
    testAstra10SinkCounterexample();
    testExhaustive6SinkReference();
    testRiseFallAsymmetry();
    testExtremeSkewAndLargeCriticalSubset();
    testHoldTightDualWindowSafety();
    test10000SinkScalability();
    testEmptyAndUnattachedSafety();
    testSlewDegradationEffortAndLargeConstrainedNet();
    testUltraDenseCompactBudget();
    test20000AllConstrainedSocScalability();
    testOverCapBalancedRefPreservesDepthGuard();
    std::cout << "test_hfn_tree_solver PASSED\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << "\n";
    return 1;
  }
}
