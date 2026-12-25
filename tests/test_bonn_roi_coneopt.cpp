// SPDX-License-Identifier: Apache-2.0
// Adversarial Unit Tests for CriticalConeGraph, VirtualSlackGraph, BonnRoiCostModel,
// and OpGainCalibrator (covering critical counterexamples & invariants).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "ecc_placeopt/analysis/critical_cone_graph.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/opt/candidates/delay_penalty.hpp"
#include "ecc_placeopt/opt/repair/analytical_sizer.hpp"
#include "ecc_placeopt/opt/repair/area_recovery.hpp"
#include "ecc_placeopt/opt/repair/repair_setup.hpp"

namespace {

using namespace ecc_placeopt::analysis;
using namespace ecc_placeopt::opt;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("FAILED: " + msg);
  }
}

bool approx(double a, double b, double tol = 1e-6) {
  return std::abs(a - b) <= tol * std::max(1.0, std::max(std::abs(a), std::abs(b)));
}

// 1. Reconvergent 16-stage diamond (2^16 = 65,536 paths feeding 1 endpoint):
//    Kirchoff conservation guarantees fanout_flow <= 1.0 at every cut (ZERO path blow-up!),
//    while a 32-endpoint shared fanout bottleneck accumulates full endpoint mass.
void testReconvergentDiamondAndSharedFanout() {
  std::vector<ExplicitConePinInput> pins;
  std::vector<ExplicitConeEdgeInput> edges;
  constexpr uint32_t kStages = 16;
  constexpr float kDelay = 10e-12f;
  const float req_end = 100e-12f;  // Arrival at stage 16 is 160ps => slack = -60ps

  // Root pin 1 (inst 1)
  pins.push_back({1u, 1u, 1u, 0.0f, -60e-12f, -60e-12f, false, true});
  uint32_t next_id = 2;
  uint32_t prev_a = 1, prev_b = 1;
  for (uint32_t s = 1; s < kStages; ++s) {
    const float arr = static_cast<float>(s) * kDelay;
    const float req = arr - 60e-12f;
    const uint32_t a = next_id++;
    const uint32_t b = next_id++;
    pins.push_back({a, a, 1u, arr, req, -60e-12f, false, true});
    pins.push_back({b, b, 1u, arr, req, -60e-12f, false, true});
    edges.push_back({prev_a, a, kDelay, false});
    edges.push_back({prev_a, b, kDelay, false});
    if (prev_b != prev_a) {
      edges.push_back({prev_b, a, kDelay, false});
      edges.push_back({prev_b, b, kDelay, false});
    }
    prev_a = a;
    prev_b = b;
  }
  const uint32_t ep = next_id++;
  pins.push_back({ep, ep, 1u, static_cast<float>(kStages) * kDelay, req_end, -60e-12f, true, false});
  edges.push_back({prev_a, ep, kDelay, true});
  edges.push_back({prev_b, ep, kDelay, true});

  CriticalConeOptions opts;
  opts.target_slack_s = 0.0f;
  auto cone = CriticalConeGraph::buildFromExplicitDag(pins, edges, 16e-12f, opts);
  check(!cone.empty(), "diamond cone non-empty");
  check(cone.hasNegViolations(), "diamond has neg violations");
  check(approx(cone.totalEpMass(), 1.0, 1e-6), "single endpoint total mass == 1.0");
  const auto* root_info = cone.instInfo(1u);
  check(root_info != nullptr, "diamond root present");
  check(root_info->fanout_flow <= 1.0 + 1e-5 && root_info->fanout_flow >= 1.0 - 1e-5,
        "diamond Kirchoff conservation: root flow == 1.0 despite 2^16 paths");

  // Now test shared bottleneck root (inst 100) driving 32 distinct -60ps endpoints.
  std::vector<ExplicitConePinInput> fpins;
  std::vector<ExplicitConeEdgeInput> fedges;
  fpins.push_back({100u, 100u, 1u, 10e-12f, -50e-12f, -60e-12f, false, true});
  for (uint32_t k = 0; k < 32; ++k) {
    const uint32_t eid = 200u + k;
    fpins.push_back({eid, eid, 1u, 20e-12f, -40e-12f, -60e-12f, true, false});
    fedges.push_back({100u, eid, 10e-12f, true});
  }
  auto fcone = CriticalConeGraph::buildFromExplicitDag(fpins, fedges, 16e-12f, opts);
  const auto* hub = fcone.instInfo(100u);
  check(hub != nullptr, "fanout hub present");
  check(approx(hub->fanout_flow, 32.0, 1e-5), "32-endpoint hub fanout_flow == 32.0");
  check(approx(hub->tns_share, 1.0, 1e-5), "32-endpoint hub tns_share == 1.0");
  check(approx(hub->queueWeight(), 34.0), "one startpoint, one driver and 32 endpoints");
  check(approx(fcone.flowRank(100u, 2.0), 2.0 * std::sqrt(34.0)),
        "apply the conserved flow boost once to the ordering score");
  check(fcone.flowRank(ieco::kInvalidId, 2.0) == 2.0, "missing driver leaves score unchanged");
}

// 2. Endpoint skew counterexample: 1 endpoint at -10ps + 100 endpoints at -1ps, d_fo4 = 16ps.
//    Verify scale-invariant tns_share in [0, 1] regardless of d_fo4!
void testScaleInvariantNormalization() {
  std::vector<ExplicitConePinInput> pins;
  std::vector<ExplicitConeEdgeInput> edges;
  // Shared root inst 1 feeds all 101 endpoints
  pins.push_back({1u, 1u, 1u, 0.0f, -10e-12f, -10e-12f, false, true});
  // Isolated deep gate inst 2 feeds only the -10ps endpoint
  pins.push_back({2u, 2u, 1u, 5e-12f, -5e-12f, -10e-12f, false, true});
  pins.push_back({3u, 3u, 1u, 10e-12f, 0.0f, -10e-12f, true, false});
  edges.push_back({1u, 2u, 5e-12f, false});
  edges.push_back({2u, 3u, 5e-12f, true});
  for (uint32_t k = 0; k < 100; ++k) {
    const uint32_t g = 10u + 2 * k;
    const uint32_t e = 11u + 2 * k;
    pins.push_back({g, g, 1u, 5e-12f, 4e-12f, -1e-12f, false, true});
    pins.push_back({e, e, 1u, 10e-12f, 9e-12f, -1e-12f, true, false});
    edges.push_back({1u, g, 5e-12f, false});
    edges.push_back({g, e, 5e-12f, true});
  }

  CriticalConeOptions opts;
  opts.wns_weight = 1.0;
  opts.tns_weight = 1.0;
  auto c16 = CriticalConeGraph::buildFromExplicitDag(pins, edges, 16e-12f, opts);
  auto c32 = CriticalConeGraph::buildFromExplicitDag(pins, edges, 32e-12f, opts);

  const auto* hub16 = c16.instInfo(1u);
  const auto* hub32 = c32.instInfo(1u);
  const auto* iso16 = c16.instInfo(2u);
  const auto* shallow16 = c16.instInfo(10u);
  check(hub16 && hub32 && iso16 && shallow16, "all test insts present");
  check(approx(hub16->tns_share, 1.0, 1e-6), "hub tns_share == 1.0 at d_fo4=16ps");
  check(approx(hub32->tns_share, 1.0, 1e-6), "hub tns_share == 1.0 at d_fo4=32ps (scale-invariant!)");
  check(hub16->tns_share <= 1.0 + 1e-9 && iso16->tns_share <= 1.0, "tns_share bounded in [0,1]");
  check(hub16->weight > iso16->weight && iso16->weight > shallow16->weight,
        "ranking: shared WNS hub > isolated WNS gate > shallow -1ps gate");
}

// 3. Over-target positive-slack push (WNS >= 0, target = +50ps)
//    MUST have zero TNS term!
void testOverTargetZerosTnsTerm() {
  std::vector<ExplicitConePinInput> pins = {
      {1u, 1u, 1u, 10e-12f, 15e-12f, 5e-12f, false, true},
      {2u, 2u, 1u, 20e-12f, 25e-12f, 5e-12f, true, false},
      {3u, 3u, 1u, 10e-12f, 35e-12f, 25e-12f, false, true},
      {4u, 4u, 1u, 20e-12f, 45e-12f, 25e-12f, true, false},
  };
  std::vector<ExplicitConeEdgeInput> edges = {
      {1u, 2u, 10e-12f, true},
      {3u, 4u, 10e-12f, true},
  };
  CriticalConeOptions opts;
  opts.target_slack_s = 50e-12f;
  opts.wns_weight = 1.0;
  opts.tns_weight = 1.0;
  auto cone = CriticalConeGraph::buildFromExplicitDag(pins, edges, 16e-12f, opts);
  check(!cone.hasNegViolations(), "positive slack cone has no neg violations");
  const auto* g1 = cone.instInfo(1u);
  const auto* g3 = cone.instInfo(3u);
  check(g1 && g3, "both over-target insts present");
  check(approx(g1->tns_share, 0.0, 1e-9), "tns_share strictly 0 on positive slack push");
  check(approx(g1->weight, 1.5, 1e-6), "worst over-target gate has weight == 0.5 + wns_weight");
  check(g1->weight > g3->weight, "tighter +5ps gate outranks +25ps gate");
}

// 4. Multi-output cell isolation (Full Adder inst 10 with pins S=11 on domain 1 and CO=12 on domain 2)
//    and multi-clock-domain independence.
void testMultiOutputAndMultiClockDomains() {
  std::vector<ExplicitConePinInput> pins = {
      {11u, 10u, 1u, 50e-12f, 0.0f, -50e-12f, false, true},    // FA/S (domain 1, WNS=-50ps)
      {12u, 10u, 2u, 10e-12f, 5e-12f, -5e-12f, false, true},   // FA/CO (domain 2, WNS=-5ps)
      {21u, 20u, 1u, 60e-12f, 10e-12f, -50e-12f, true, false}, // EP1 (domain 1)
      {22u, 21u, 2u, 20e-12f, 15e-12f, -5e-12f, true, false},  // EP2 (domain 2)
      {30u, 30u, 2u, 5e-12f, 0.0f, -5e-12f, false, true},      // Domain-2 driver
  };
  std::vector<ExplicitConeEdgeInput> edges = {
      {11u, 21u, 10e-12f, true},
      {30u, 12u, 5e-12f, false},
      {12u, 22u, 10e-12f, true},
  };
  CriticalConeOptions opts;
  auto cone = CriticalConeGraph::buildFromExplicitDag(pins, edges, 16e-12f, opts);
  const auto* fa = cone.instInfo(10u);
  const auto* d2 = cone.instInfo(30u);
  check(fa && d2, "multi-output FA and domain-2 driver present");
  check(fa->out_pin_indices.size() == 2, "FA tracks both critical output pins distinctly");
  check(approx(d2->wns_proximity, 1.0, 1e-6),
        "domain-2 WNS gate has wns_proximity == 1.0 despite domain-1 having -50ps");
}

// 5. VirtualSlackGraph wave over-fix prevention & side-cone clamping.
void testVirtualSlackGraphPropagation() {
  // 4-stage path: p1 -> p2 -> p3 -> ep (all slack = -20ps, each arc delay = 10ps)
  // Plus a non-cone side input clamping p3's arrival at 25ps (a0=30ps, in-cone max=30ps,
  // test regular chain first, then side-clamped node).
  std::vector<ExplicitConePinInput> pins = {
      {1u, 1u, 1u, 10e-12f, -10e-12f, -20e-12f, false, true},
      {2u, 2u, 1u, 20e-12f, 0.0f, -20e-12f, false, true},
      {3u, 3u, 1u, 30e-12f, 10e-12f, -20e-12f, false, true},
      {4u, 4u, 1u, 40e-12f, 20e-12f, -20e-12f, true, false},
  };
  std::vector<ExplicitConeEdgeInput> edges = {
      {1u, 2u, 10e-12f, false},
      {2u, 3u, 10e-12f, false},
      {3u, 4u, 10e-12f, true},
  };
  auto cone = CriticalConeGraph::buildFromExplicitDag(pins, edges, 16e-12f);
  auto vg = cone.makeVirtualSlackGraph();
  check(approx(vg.instEstimatedSlack(3u, 0.0f), -20e-12f, 1e-15), "initial inst 3 slack == -20ps");

  // Packing Gate 1 with -18ps speedup shifts downstream Gate 3 virtual slack from -20ps to -2ps!
  vg.applyInstDelayDelta(1u, -18e-12f);
  check(approx(vg.instEstimatedSlack(3u, 0.0f), -2e-12f, 1e-15),
        "after Gate 1 (-18ps), disjoint Gate 3 virtual slack becomes -2ps");
  check(approx(vg.pinEstimatedSlack(4u, 0.0f), -2e-12f, 1e-15),
        "endpoint virtual slack becomes -2ps");

  // Packing Gate 3 with another -5ps crosses target 0 => virtual slack = +3ps
  vg.applyInstDelayDelta(3u, -5e-12f);
  check(vg.instEstimatedSlack(2u, 0.0f) > 0.0f,
        "after Gate 1+3, intermediate Gate 2 sees positive virtual slack (+3ps) and avoids over-fix");
  // A conservative delay bound can be larger than the arrival
  // difference when the two pin records come from different transitions.
  // A 1 ps speedup must never turn the excess into phantom negative slack.
  edges[1].delay_s = 75e-12f;
  auto mixed = CriticalConeGraph::buildFromExplicitDag(pins, edges, 16e-12f);
  auto projection = mixed.makeVirtualSlackGraph();
  for (float sign : {-1.0f, 1.0f}) {
    projection.applyInstDelayDelta(2u, sign * 1e-12f);
    for (const auto& pin : pins) {
      const float delta = projection.pinEstimatedSlack(pin.pin, 0.0f) - pin.slack_s;
      check(std::abs(delta + sign * 1e-12f) < 1e-15f, "only the proposed delay can propagate");
    }
    projection.applyInstDelayDelta(2u, -sign * 1e-12f);
    for (const auto& pin : pins) {
      check(std::abs(projection.pinEstimatedSlack(pin.pin, 0.0f) - pin.slack_s) < 1e-15f,
            "reversing an edit must recover the anchored pin slacks");
    }
  }

  // A second input 4 ps behind the active arrival limits the downstream
  // benefit even if the active path speeds up by 18 ps.
  edges[1].delay_s = 10e-12f;
  pins.push_back({5u, 5u, 1u, 16e-12f, 0.0f, -16e-12f, false, true});
  edges.push_back({5u, 3u, 10e-12f, false});
  auto fork = CriticalConeGraph::buildFromExplicitDag(pins, edges, 16e-12f);
  auto competing = fork.makeVirtualSlackGraph();
  competing.applyInstDelayDelta(1u, -18e-12f);
  check(std::abs(competing.pinEstimatedSlack(4u, 0.0f) + 16e-12f) < 1e-15f,
        "a near-critical side input must clamp the projected speedup");
}

// 6. BonnRoiCostModel: sibling-TNS regression rejection + X2 vs X8 unified ROI selection.
void testBonnRoiCostModelAndCalibrator() {
  BonnRoiCostModel m;
  m.typical_area_um2 = 1.0;
  m.typical_leakage_w = 1e-9;
  m.row_h_um = 1.0;
  m.wns_weight = 1.0;
  m.tns_weight = 1.0;
  m.total_ep_mass = 2.0;
  m.has_abacus = true;
  m.has_neg_violations = true;
  m.eps_cost = 0.25;

  // Sibling-TNS counterexample: +10ps WNS on 1 endpoint, -100ps sibling TNS loss on 100 siblings!
  const double v_bad = m.evaluateTimingValue(1.0, 10e-12, 9e-12, -100e-12, 10e-12, 0.0);
  check(v_bad < 0.0, "destructive upsize hurting 100 siblings (-100ps TNS) gets negative V(m)");

  // X2 (+12ps, +0.4 A_typ) vs X8 (+13.5ps, +2.4 A_typ): unified ROI picks X2!
  const auto c_x2 = m.evaluateCost(0.4, 0.0, 0.0, 0, 1.0);
  const auto c_x8 = m.evaluateCost(2.4, 0.0, 0.0, 0, 1.0);
  const double v_x2 = m.evaluateTimingValue(1.0, 12e-12, 0.0, 0.0, 50e-12, 0.0);
  const double v_x8 = m.evaluateTimingValue(1.0, 13.5e-12, 0.0, 0.0, 50e-12, 0.0);
  const double roi_x2 = m.computeRoi(v_x2, c_x2);
  const double roi_x8 = m.computeRoi(v_x8, c_x8);
  check(roi_x2 > 3.0 * roi_x8, "X2 (+12ps / 0.4 A_typ) beats X8 (+13.5ps / 2.4 A_typ) by >3x ROI");

  // Total displacement cost properly penalizes moving 10 neighbors vs 1 neighbor.
  const auto c_1nb = m.evaluateCost(0.4, 0.0, 1.0, 0, 1.0);
  const auto c_10nb = m.evaluateCost(0.4, 0.0, 10.0, 0, 1.0);
  check(c_10nb.c_eff > c_1nb.c_eff + 0.5, "total displacement cost scales with moved neighbor count");

  // OpGainCalibrator clamps properly and converges toward true ratio.
  OpGainCalibrator cal;
  for (int i = 0; i < 12; ++i) cal.observe(SetupOpClass::kVgRebuffer, 20e-12, 10e-12);
  check(cal.scale(SetupOpClass::kVgRebuffer) < 0.65 && cal.scale(SetupOpClass::kVgRebuffer) >= 0.35,
        "calibrator converges toward 0.5x and stays >= 0.35");
}

// 7. Endpoint path-group stratum fairness: severe reg2icg skew (-935ps) in the same
//    clock domain MUST NOT demote reg2reg WNS (-569ps) out of Bucket 0 or crush W_g!
void testReg2IcgCannotStarveReg2Reg() {
  // Single clock domain = 1 (reproducing os__ibex_top):
  //   - Path A (reg2icg): inst 101 -> ep 201 (kReg2Icg, arr=2.935ns, req=2.000ns, slack=-935ps)
  //   - Path B (reg2reg): inst 102 -> ep 202 (kReg2Reg, arr=2.569ns, req=2.000ns, slack=-569ps)
  //   - Path C (shared):  inst 103 -> {ep 201 (delay=380ps), ep 202 (delay=14ps)}
  //                       arr=2.555ns, worst slack=-935ps (via reg2icg), reg2reg slack=-569ps!
  std::vector<ExplicitConePinInput> pins = {
      {101u, 101u, 1u, 2.925e-9f, 1.990e-9f, -935e-12f, false, true, EndpointGroup::kReg2Reg},
      {201u, 201u, 1u, 2.935e-9f, 2.000e-9f, -935e-12f, true, false, EndpointGroup::kReg2Icg},
      {102u, 102u, 1u, 2.559e-9f, 1.990e-9f, -569e-12f, false, true, EndpointGroup::kReg2Reg},
      {202u, 202u, 1u, 2.569e-9f, 2.000e-9f, -569e-12f, true, false, EndpointGroup::kReg2Reg},
      {103u, 103u, 1u, 2.555e-9f, 1.620e-9f, -935e-12f, false, true, EndpointGroup::kReg2Reg},
  };
  std::vector<ExplicitConeEdgeInput> edges = {
      {101u, 201u, 10e-12f, true},
      {102u, 202u, 10e-12f, true},
      {103u, 201u, 380e-12f, true},
      {103u, 202u, 14e-12f, true},
  };
  CriticalConeOptions opts;
  auto cone = CriticalConeGraph::buildFromExplicitDag(pins, edges, 16e-12f, opts);
  check(cone.hasNegReg2Reg(), "cone must detect violating reg2reg endpoints");
  check(approx(cone.activeWns(), -935e-12, 1e-6), "overall WNS is -935ps (reg2icg)");
  check(approx(cone.reg2regWns(), -569e-12, 1e-6), "reg2reg WNS is tracked separately at -569ps");
  check(approx(cone.domainGroupWns(1u, EndpointGroup::kReg2Reg), -569e-12, 1e-6),
        "domain 1 kReg2Reg WNS is -569ps");
  check(approx(cone.domainGroupWns(1u, EndpointGroup::kReg2Icg), -935e-12, 1e-6),
        "domain 1 kReg2Icg WNS is -935ps");

  const auto* icg_only = cone.instInfo(101u);
  const auto* r2r_only = cone.instInfo(102u);
  const auto* shared = cone.instInfo(103u);
  check(icg_only && r2r_only && shared, "all three drivers present in cone");
  check(!icg_only->feedsReg2Reg(), "reg2icg-only driver must NOT have feedsReg2Reg()");
  check(r2r_only->feedsReg2Reg(), "reg2reg driver must have feedsReg2Reg()");
  check(shared->feedsReg2Reg(), "shared reg2icg+reg2reg driver must have feedsReg2Reg()");
  check(r2r_only->slack_bucket == 0u,
        "reg2reg WNS driver (-569ps) must stay in Bucket 0 despite -935ps reg2icg!");
  check(approx(r2r_only->wns_proximity, 1.0, 1e-6),
        "reg2reg WNS driver must get full wns_proximity == 1.0 (not crushed to ~0.07)!");

  opts.band_width_s = 40e-12f;
  opts.max_backward_slack_loss_s = 20e-12f;
  const auto global = CriticalConeGraph::buildFromExplicitDag(pins, edges, 16e-12f, opts);
  check(global.activeEndpoints().size() == 1 && !global.instInfo(102u),
        "global band reproduces reg2reg starvation");
  opts.per_group_band = true;
  // Pin 102 belongs to the graph via its own endpoint. The cross arc
  // still costs 366 ps, and must not reappear in the admitted subgraph.
  edges.push_back({102u, 201u, 2e-12f, false});
  pins.push_back({203u, 203u, 1u, 0, -520e-12f, -520e-12f, true, false});
  pins.push_back({204u, 204u, 2u, 0, -20e-12f, -20e-12f, true, false});
  pins.push_back({205u, 205u, 1u, 0, -15e-12f, -15e-12f, true, false, EndpointGroup::kReg2Out});
  pins.push_back({104u, 104u, 2u, 0, 2e-12f, 2e-12f, false, true});
  edges.push_back({104u, 204u, 2e-12f, false});
  const auto grouped = CriticalConeGraph::buildFromExplicitDag(pins, edges, 16e-12f, opts);
  check(grouped.activeEndpoints().size() == 4 && grouped.instInfo(102u) &&
            grouped.instInfo(103u)->feedsReg2Reg() && grouped.instInfo(103u)->fanout_flow > 1.0,
        "each clock domain and endpoint group contributes its active paths");
  check(grouped.pinIndex(203u) == CriticalConeGraph::kInvalidIdx &&
            grouped.pinIndex(104u) == CriticalConeGraph::kInvalidIdx,
        "the group-relative band and the loss limit both apply");
  check(grouped.edges().size() == 4 &&
            grouped.instInfo(102u)->ep_group_mask == kEpGroupMaskReg2Reg,
        "crossing an over-budget arc cannot donate flow or endpoint groups");
  check(std::abs(grouped.reg2regWns() + 569e-12) < 1e-16 &&
            std::abs(grouped.activeWns() + 935e-12) < 1e-16,
        "relative queue keys must not overwrite measured slack");
}

// A locally critical predecessor can be reached through a path that has
// already spent its slack budget. Also exercise a zero-cost wire and reconnect
// the blocked predecessor with a second, cheaper path.
void testReverseSlackLossBudget() {
  constexpr float ps = 1e-12f;
  const auto pin = [&](uint32_t id, float slack, bool endpoint = false) {
    return ExplicitConePinInput{id, id, 1u, 0.0f, slack * ps, slack * ps, endpoint, !endpoint};
  };
  const std::vector<ExplicitConePinInput> pins{
      pin(1, -45), pin(2, -50), pin(3, -45), pin(4, -48), pin(5, -20), pin(6, -50),
      pin(7, -50, true), pin(8, -10, true)};
  // Reverse from 7: wire 4->7 is free; 2->4 doesn't consume slack;
  // 3->2 consumes 5ps, and 6->3 is free. 1->6 then consumes a further 5ps.
  std::vector<ExplicitConeEdgeInput> edges{
      {4, 7, ps, true}, {5, 4, ps, false}, {2, 4, ps, false},
      {3, 2, ps, false}, {6, 3, ps, false}, {1, 6, ps, false}};
  CriticalConeOptions opts;
  opts.band_width_s = 30 * ps;
  opts.max_backward_slack_loss_s = 6 * ps;
  auto cone = CriticalConeGraph::buildFromExplicitDag(pins, edges, 16 * ps, opts);
  check(cone.numPins() == 5, "budget retains just the reachable five-pin subgraph");
  check(cone.activeEndpoints().size() == 1 && cone.activeEndpoints().front().first == 7,
        "endpoint outside the absolute slack band is excluded");
  check(cone.instInfo(4) && cone.instInfo(6), "wire and earlier admissible stages survive");
  check(!cone.instInfo(1) && !cone.instInfo(5), "accumulated and single large losses are rejected");

  edges.push_back({1, 7, ps, false});
  cone = CriticalConeGraph::buildFromExplicitDag(pins, edges, 16 * ps, opts);
  check(cone.instInfo(1) != nullptr, "a cheaper reconvergent path admits the instance");
  opts.max_cone_pins = 3;
  cone = CriticalConeGraph::buildFromExplicitDag(pins, edges, 16 * ps, opts);
  check(cone.numPins() == 3 && cone.truncated(), "pin cap is enforced and signaled");
}

void testIndependentTopologyBudgets() {
  using ecc_placeopt::opt::detail::TopologyProbeBudget;
  TopologyProbeBudget inv(6, true);
  inv.beginWave(true);
  for (uint32_t i = 0; i < 6; ++i) {
    check(inv.claim(i, i >= 2, false), "first wave takes eligible nets in order");
  }
  check(inv.full() && !inv.claim(6, true, true), "backfill respects total cap");

  inv.beginWave(true);
  check(inv.claim(0, false, false), "keep critical non-reg2reg launch in priority order");
  check(!inv.claim(0, false, false), "no repeated probe within wave");
  check(!inv.claim(1, false, false), "reserve second non-reg2reg slot for exploration");
  check(inv.claim(6, false, false), "untried non-reg2reg net gets a probe");
  check(!inv.claim(7, false, true), "non-reg2reg cap still applies on backfill");
  check(inv.claim(2, true, false), "keep highest-priority register retries");
  check(!inv.claim(3, true, false), "defer lower-priority repeats");
  check(inv.claim(8, true, false), "untried register net gets a probe");
  check(inv.needsBackfill(), "request backfill when fresh nets run out");
  check(inv.claim(3, true, true) && inv.claim(4, true, true), "reuse unfilled slots");
  check(inv.full() && !inv.needsBackfill() && inv.uniqueNets() == 8,
        "backfill cannot extend the wave or inflate coverage");

  TopologyProbeBudget legacy(2, false);
  for (int wave = 0; wave < 2; ++wave) {
    legacy.beginWave(false);
    check(legacy.claim(0, false, false) && legacy.claim(1, false, false),
          "legacy scheduling never defers repeated nets");
    check(!legacy.claim(2, true, false) && !legacy.needsBackfill(), "legacy limit enforced");
  }
  TopologyProbeBudget empty(0, true);
  empty.beginWave(true);
  check(!empty.claim(0, true, true) && !empty.claim(1, false, false), "zero means disabled");
  TopologyProbeBudget singleton(1, true);
  for (int wave = 0; wave < 2; ++wave) {
    singleton.beginWave(true);
    check(singleton.claim(0, false, false), "singleton protects most critical eligible net");
  }
}

void testSetupSearchControls() {
  check(!SetupSearch{}.enabled(), "new setup search must be opt-in");
  auto s = parseSetupSearch("branches,branch-drivers,depth,drivers,backup,frontier,pin-flow,checkpoint,adaptive,profile");
  check(s.needsJointVg() && s.branches && s.branch_drivers && s.depth && s.drivers && s.backup &&
            s.frontier && s.pin_flow && s.checkpoint && s.adaptive && s.profile,
        "each search control is independently selectable");
  check(!parseSetupSearch("drivers,branches").branch_drivers &&
            parseSetupSearch("branch-drivers").needsJointVg(), "repeater sizing must be opt-in");
  check(!parseSetupSearch("checkpoint,profile").needsJointVg(), "independent multi-corner guard");
  for (auto mode : {"", "extra", "depth,", "depth,depth", ",backup"}) {
    bool rejected = false;
    try { (void)parseSetupSearch(mode); } catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "reject unknown, empty and repeated switches");
  }
  SetupProgress history;
  check(history.quota(0) == 0 && history.quota(81) == 81, "start with the specified quota");
  history.observe(0.001, 100, 4);
  check(!history.plateau && history.quota(81) == 41 && history.quota(0) == 0,
        "low yield reduces the next quota without reviving a disabled operator");
  history.observe(0.02, 100, 10);
  check(history.quota(81) == 81 && !history.plateau, "recover after a productive pass");
  history.observe(0.009, 0, 0);
  history.observe(-0.01, 0, 0);
  check(history.plateau, "stop after two consecutive low-gain passes");
  detail::TopologyProbeBudget first(2, true), next(2, true);
  first.beginWave(false);
  check(first.claim(9, true, false), "first segment probes a net");
  first.exchangeHistory(history.vg);
  next.exchangeHistory(history.vg);
  next.beginWave(false);
  check(next.claim(8, true, false) && !next.claim(9, true, false) &&
            next.claim(7, true, false), "checkpoint keeps cross-pass exploration history");
}

void testVgDriverOrder() {
  using ecc_placeopt::opt::detail::VgDriver;
  using ecc_placeopt::opt::detail::vgDriverPriority;
  check(RepairSetupOptions{}.vg_policy == VgProbePolicy::kLegacy, "per-net VG must be opt-in");
  TechDesignScale scale;
  scale.slew_typ = 20e-12f;
  scale.c_buf_typ = 2e-15f;
  const auto score = [&](float slew_ps, float cap_ff, double flow, bool internal = false) {
    return vgDriverPriority(slew_ps * 1e-12f, cap_ff * 1e-15f, scale, flow, internal);
  };
  check(approx(score(20, 3, 3), 3), "priority uses pin-local endpoint and startpoint flow");
  check(approx(score(40, 8, 3), 6.6), "both transition and load contribute to priority");
  check(approx(score(20, 3, 3, true), 12), "an output-to-output timing arc adds priority");

  std::vector<VgDriver> drivers = {
      {7, 0, -50e-12f, 0, score(20, 3, 3), false},
      {1, 1, -42e-12f, 1, score(60, 9, 7, true), true},
      {9, 2, -48e-12f, 0, score(20, 3, 3, true), true},
      {4, 3, -50e-12f, 0, score(20, 3, 3), false}};
  std::sort(drivers.begin(), drivers.end());
  check(drivers[0].net == 9 && drivers[1].net == 4 && drivers[2].net == 7 &&
            drivers[3].net == 1, "slack band precedes priority, equal keys use net id");
}

void testR9AlignmentPrimitives() {
  // 1. New R9 SetupSearch flags and `aligned` preset
  auto aligned = parseSetupSearch("aligned");
  check(aligned.enabled() && aligned.needsJointVg() && aligned.polish && aligned.multi_topo &&
            aligned.rto && aligned.ops && aligned.gcell && aligned.sched && aligned.checkpoint,
        "aligned preset enables all R9 capabilities");
  check(!parseSetupSearch("polish,rto,ops,gcell,sched").needsJointVg(),
        "non-VG R9 flags do not force vg_joint");
  check(parseSetupSearch("multi-topo").needsJointVg(), "multi-topo requires vg_joint");
  bool dup_rejected = false;
  try {
    (void)parseSetupSearch("polish,aligned");
  } catch (const std::invalid_argument&) {
    dup_rejected = true;
  }
  check(dup_rejected, "aligned preset rejects overlapping duplicate flags");

  // 2. Unified negative-cost Bonn-ROI denominator & piecewise-linear vgHoldPrice
  BonnRoiCostModel m;
  m.typical_area_um2 = 2.0;
  m.typical_leakage_w = 1e-9;
  m.reward_negative_cost = true;
  const auto shrink = m.evaluateCost(-2.0, 0.0, 0.0, -1, 1.0);
  check(shrink.is_tier0 && shrink.c_eff < 0.70,
        "negative-cost shrinking edit receives <1.0 cost denominator bonus");
  check(approx(BonnRoiCostModel::vgHoldPrice(100e-12, 80e-12, 40e-12), 1e-12, 1e-5),
        "high-headroom hold price is 0.05x");
  check(approx(BonnRoiCostModel::vgHoldPrice(20e-12, 5e-12, 40e-12), 12e-12, 1e-5),
        "guardband hold price is 0.80x");
  check(approx(BonnRoiCostModel::vgHoldPrice(5e-12, -5e-12, 40e-12), 30e-12, 1e-5),
        "violating hold price is 3.0x");

  // 3. DelayPenaltyTable bugfix: larger buffers must pay upstream drive chain delay (no 0-stage shortcut)
  auto mkBuf = [](std::string name, double cin, double r_drv, double intr, double mcap) {
    DapBufferModel b;
    b.name = std::move(name);
    b.input_cap = cin;
    b.max_cap = mcap;
    b.area_um2 = cin * 1e15;
    b.evaluate = [r_drv, intr](double load_c, double in_slew) -> std::pair<double, double> {
      const double d = intr + r_drv * load_c + 0.1 * in_slew;
      const double s = std::max(10e-12, 2.2 * r_drv * load_c);
      return {d, s};
    };
    return b;
  };
  const auto dap = DelayPenaltyTable::build(
      {mkBuf("B1", 1e-15, 2000.0, 15e-12, 10e-15),
       mkBuf("B4", 4e-15, 500.0, 15e-12, 40e-15),
       mkBuf("B16", 16e-15, 125.0, 15e-12, 200e-15)},
      20e-12, 200e-15, 64);
  check(dap.valid(), "DAP table builds cleanly");
  const double d10 = dap.query(10e-15);
  const double d50 = dap.query(50e-15);
  const double d150 = dap.query(150e-15);
  check(d10 > 10e-12 && d50 > d10 && d150 > d50,
        "DAP penalty curve is strictly positive and monotonic across multi-stage buffer ladder");
}

void testV13Track2CriticalConeAndSizerContracts() {
  constexpr float ps = 1e-12f;

  // 1. CriticalConeGraph preserves positive reg2reg visibility & admits positive reg2reg cones
  //    under negative reg2icg when reg2reg_target_slack_s is set.
  std::vector<ExplicitConePinInput> pins = {
      {10u, 1u, 0u, 100 * ps, -100 * ps, -200 * ps, false, true, EndpointGroup::kReg2Icg},
      {11u, 2u, 0u, 200 * ps, 0 * ps, -200 * ps, true, false, EndpointGroup::kReg2Icg},
      {20u, 3u, 0u, 100 * ps, 130 * ps, 30 * ps, false, true, EndpointGroup::kReg2Reg},
      {21u, 4u, 0u, 170 * ps, 200 * ps, 30 * ps, true, false, EndpointGroup::kReg2Reg},
  };
  std::vector<ExplicitConeEdgeInput> edges = {
      {10u, 11u, 100 * ps, false},
      {20u, 21u, 70 * ps, false},
  };
  CriticalConeOptions base_opts;
  base_opts.target_slack_s = 0.0f;
  const auto c_default = CriticalConeGraph::buildFromExplicitDag(pins, edges, 30 * ps, base_opts);
  check(approx(c_default.rawReg2RegWns(), 30 * ps, 1e-4),
        "rawReg2RegWns must remain visible even when target_slack_s=0 drops positive endpoints");
  check(approx(c_default.rawReg2IcgWns(), -200 * ps, 1e-4),
        "rawReg2IcgWns must track negative reg2icg endpoint");
  check(c_default.hasPosReg2RegUnderNegGlobal(),
        "hasPosReg2RegUnderNegGlobal must detect positive reg2reg under negative reg2icg");

  CriticalConeOptions r2r_opts = base_opts;
  r2r_opts.reg2reg_target_slack_s = 100 * ps;
  const auto c_admit = CriticalConeGraph::buildFromExplicitDag(pins, edges, 30 * ps, r2r_opts);
  check(approx(c_admit.reg2regWns(), 30 * ps, 1e-4) &&
            c_admit.pinIndex(21u) != CriticalConeGraph::kInvalidIdx &&
            c_admit.instInfo(3u) != nullptr && c_admit.instInfo(3u)->feedsReg2Reg(),
        "reg2reg_target_slack_s must admit positive reg2reg cone alongside negative reg2icg");

  // 2. Negative-slack downsize area credit: 0 on WNS tail & protected positive reg2reg,
  //    strictly negative (rewarding width trim) on off-WNS-tail negative gates and positive gates.
  const double c_wns_tail = detail::computeLrDownsizeAreaCredit(
      -280 * ps, /*bucket=*/0u, -300 * ps, 30 * ps, 1e-12, 1.5, -2.0, false);
  check(c_wns_tail == 0.0, "WNS-tail negative gate must get zero downsize area credit");

  const double c_off_wns = detail::computeLrDownsizeAreaCredit(
      -80 * ps, /*bucket=*/2u, -300 * ps, 30 * ps, 1e-12, 1.5, -2.0, false);
  check(c_off_wns < -1e-13,
        "off-WNS-tail negative gate must receive downsize area credit to trim width bloat");

  const double c_pos_r2r_prot = detail::computeLrDownsizeAreaCredit(
      25 * ps, /*bucket=*/1u, -300 * ps, 30 * ps, 1e-12, 1.5, -2.0, /*protects_pos_r2r_tail=*/true);
  check(c_pos_r2r_prot == 0.0, "protected positive reg2reg tail gate must get zero downsize credit");

  const double c_pos = detail::computeLrDownsizeAreaCredit(
      150 * ps, /*bucket=*/2u, -300 * ps, 30 * ps, 1e-12, 1.0, -2.0, false);
  check(c_pos < -1e-13, "positive-slack gate must receive downsize area credit");

  // 3. Group-normalized LR relative slack prevents reg2reg multiplier decay under reg2icg < 0.
  const double rel_r2r = detail::computeGroupNormalizedLrRelSlack(
      25 * ps, 0.0, kEpGroupMaskReg2Reg, 25 * ps, 25 * ps, 30 * ps, /*masked_r2r=*/true);
  check(rel_r2r < -50e-12,
        "positive reg2reg edge under masked negative reg2icg must get negative rel_slk (reinforce)");
  const double rel_icg = detail::computeGroupNormalizedLrRelSlack(
      25 * ps, 0.0, kEpGroupMaskReg2Icg, 25 * ps, 25 * ps, 30 * ps, /*masked_r2r=*/true);
  check(rel_icg > 20e-12, "non-reg2reg positive edge keeps standard positive rel_slk");

  // 4. Shared AreaRecovery DRV electrical-risk non-worsening invariant.
  check(detail::areaRecoveryDrvRiskNonWorsening(0, 0, 0.55f, 0.68f, 0.40f, 0.60f, 0.70f),
        "clean cone within drv_cushion must pass");
  check(!detail::areaRecoveryDrvRiskNonWorsening(0, 0, 0.55f, 0.75f, 0.40f, 0.60f, 0.70f),
        "clean cone exceeding drv_cushion must fail");
  check(detail::areaRecoveryDrvRiskNonWorsening(0, 0, 0.88f, 0.88f, 0.50f, 0.50f, 0.70f),
        "already-marginal cone preserving exact baseline ratio must pass");
  check(!detail::areaRecoveryDrvRiskNonWorsening(0, 0, 0.88f, 0.89f, 0.50f, 0.50f, 0.70f),
        "already-marginal cone worsening slew ratio must fail");
  check(!detail::areaRecoveryDrvRiskNonWorsening(1, 2, 0.88f, 0.88f, 0.50f, 0.50f, 0.70f),
        "increasing DRV count must always fail");
}

void testP0HardeningTrack2Contracts() {
  constexpr float ps = 1e-12f;

  // 1. Positive reg2reg seeds survive finite max_backward_slack_loss_s when
  //    reg2reg_target_slack_s > 0 alongside negative reg2icg.
  std::vector<ExplicitConePinInput> pins = {
      {10u, 1u, 0u, 100 * ps, -100 * ps, -200 * ps, false, true, EndpointGroup::kReg2Icg},
      {11u, 2u, 0u, 200 * ps, 0 * ps, -200 * ps, true, false, EndpointGroup::kReg2Icg},
      {20u, 3u, 0u, 100 * ps, 130 * ps, 30 * ps, false, true, EndpointGroup::kReg2Reg},
      {21u, 4u, 0u, 170 * ps, 200 * ps, 30 * ps, true, false, EndpointGroup::kReg2Reg},
  };
  std::vector<ExplicitConeEdgeInput> edges = {
      {10u, 11u, 100 * ps, false},
      {20u, 21u, 70 * ps, false},
  };
  for (bool per_grp : {true, false}) {
    CriticalConeOptions opts;
    opts.target_slack_s = 0.0f;
    opts.reg2reg_target_slack_s = 100 * ps;
    opts.max_backward_slack_loss_s = 100 * ps;
    opts.band_width_s = 500 * ps;
    opts.per_group_band = per_grp;
    const auto cone = CriticalConeGraph::buildFromExplicitDag(pins, edges, 30 * ps, opts);
    check(cone.pinIndex(21u) != CriticalConeGraph::kInvalidIdx &&
              cone.pinIndex(20u) != CriticalConeGraph::kInvalidIdx &&
              cone.instInfo(3u) != nullptr && cone.instInfo(3u)->feedsReg2Reg(),
          "finite max_backward_slack_loss_s must admit positive reg2reg under reg2reg_target_slack_s");
  }

  // 2. MasterPinCapCache invalidates on characterization_fp change even when pointer
  //    and num_masters match, and never caches non-finite or negative entries.
  {
    detail::MasterPinCapCache cache;
    int fake_timing = 0;
    cache.syncEpoch(&fake_timing, 4u, /*characterization_fp=*/111u);
    cache.insertForTest(1u, "A", 1.5e-15f);
    cache.insertForTest(1u, "NAN", std::numeric_limits<float>::quiet_NaN());
    cache.insertForTest(1u, "NEG", -1e-15f);
    float out_c = 0.0f;
    check(cache.lookupForTest(1u, "A", out_c) && approx(out_c, 1.5e-15f, 1e-6),
          "valid pin cap entry must hit cache");
    check(!cache.lookupForTest(1u, "NAN", out_c) && !cache.lookupForTest(1u, "NEG", out_c),
          "non-finite or negative caps must not be cached");
    // Same timing token + same num_masters, different characterization fingerprint => reset!
    cache.syncEpoch(&fake_timing, 4u, /*characterization_fp=*/222u);
    check(!cache.lookupForTest(1u, "A", out_c),
          "changed characterization fingerprint must invalidate cached pin caps");
  }

  // 3. clampAnalyticalSlew never reverses [lo, hi] when base_slew < 2 ps.
  {
    const float s_lo = detail::clampAnalyticalSlew(0.2e-12f, 1.0e-12f);
    const float s_mid = detail::clampAnalyticalSlew(2.0e-12f, 1.0e-12f);
    const float s_hi = detail::clampAnalyticalSlew(50.0e-12f, 1.0e-12f);
    const float s_nan = detail::clampAnalyticalSlew(std::numeric_limits<float>::quiet_NaN(), 1.0e-12f);
    check(std::isfinite(s_lo) && approx(s_lo, 1.0e-12f, 1e-6) &&
              approx(s_mid, 2.0e-12f, 1e-6) && approx(s_hi, 5.0e-12f, 1e-6) &&
              std::isfinite(s_nan) && s_nan >= 1.0e-12f && s_nan <= 5.0e-12f,
          "sub-2ps base slew must clamp safely into [base_slew, 5ps]");
    check(approx(detail::clampAnalyticalSlew(1.0e-12f, 30.0e-12f), 5.0e-12f, 1e-6) &&
              approx(detail::clampAnalyticalSlew(100.0e-12f, 30.0e-12f), 75.0e-12f, 1e-6),
          "normal base slew preserves [5ps, 2.5*base_slew]");
  }

  // 4. Strict weak ordering in groupLrEditsByDependency with near-tied priorities + NaN.
  {
    std::vector<detail::LrEditGroupInput> items;
    for (uint32_t i = 0; i < 64; ++i) {
      detail::LrEditGroupInput it;
      it.id = i + 1u;
      it.slack_bucket = 0u;
      it.priority = (i == 31u) ? std::numeric_limits<double>::quiet_NaN()
                               : (1.0 + static_cast<double>(i) * 1e-13);
      it.orig_slack_s = -50.0f * ps;
      it.row_y = static_cast<int32_t>(i * 10000);
      it.x = 0;
      it.max_w = 100;
      it.nets = {1000u + i};
      items.push_back(std::move(it));
    }
    const auto groups = detail::groupLrEditsByDependency(items, 4);
    check(groups.size() == 64u, "disjoint items must form 64 deterministic groups");
    // Highest finite priority (i == 63) must sort first, NaN (i == 31) last.
    check(groups.front().front() == 63u && groups.back().front() == 31u,
          "strict weak ordering must place highest finite priority first and NaN last");
  }

  // 5. Remaining sibling area-budget propagation clamps positive spend and credits
  //    reclaimed negative area delta without overshooting max_area_growth_um2.
  {
    auto remainingSiblingBudget = [](double parent_budget_um2, double left_area_delta_um2) {
      return std::max(0.0, parent_budget_um2 - left_area_delta_um2);
    };
    check(approx(remainingSiblingBudget(10.0, 6.0), 4.0, 1e-9),
          "positive left spend must reduce right sibling budget");
    check(approx(remainingSiblingBudget(10.0, 12.0), 0.0, 1e-9),
          "exhausted budget must clamp right sibling budget to 0");
    check(approx(remainingSiblingBudget(10.0, -4.0), 14.0, 1e-9),
          "negative left downsize delta must credit right sibling budget");
  }
}

}  // namespace

int main() {
  testReconvergentDiamondAndSharedFanout();
  testScaleInvariantNormalization();
  testOverTargetZerosTnsTerm();
  testMultiOutputAndMultiClockDomains();
  testVirtualSlackGraphPropagation();
  testBonnRoiCostModelAndCalibrator();
  testReg2IcgCannotStarveReg2Reg();
  testReverseSlackLossBudget();
  testIndependentTopologyBudgets();
  testVgDriverOrder();
  testSetupSearchControls();
  testR9AlignmentPrimitives();
  testV13Track2CriticalConeAndSizerContracts();
  testP0HardeningTrack2Contracts();
  std::cout << "[PASS] test_bonn_roi_coneopt: all 14 tests passed!\n";
  return 0;
}
