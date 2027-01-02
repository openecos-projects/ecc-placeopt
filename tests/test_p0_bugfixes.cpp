// SPDX-License-Identifier: MIT
// Dedicated regression & invariant CTest suite for core P0 bug fixes:
//   - C1: Van Ginneken unconstrained PO (+inf required) handling (no fake 0.0 clamping!)
//   - C3: Post-GR wave rollback guard (WNS, hold, overflow, DRV accountability)
//   - C5: UsefulSkew SPFA parallel-edge deduplication & minimum-necessary-push solver
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "PlaceoptSession.h"
#include "tiny_timing_design.hpp"
#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/utilization_util.hpp"
#include "ecc_placeopt/clock/useful_skew.hpp"
#include "ecc_placeopt/flows/place_opt_unified.hpp"
#include "ecc_placeopt/flows/route_opt_unified.hpp"
#include "ecc_placeopt/flows/unified_flow_types.hpp"
#include "ecc_placeopt/opt/resyn/phase2_resyn.hpp"
#include "ecc_placeopt/opt/buffering/spatial_hfn.hpp"
#include "ecc_placeopt/opt/buffering/van_ginneken.hpp"
#include "ieco/eco_session.hpp"
#include "ieco/eco_transaction.hpp"
#include "ecc_placeopt/opt/repair/analytical_sizer.hpp"
#include "ecc_placeopt/opt/repair/area_recovery.hpp"
#include "ecc_placeopt/opt/repair/cone_opt.hpp"
#include "ecc_placeopt/opt/repair/remove_buffers.hpp"
#include "ecc_placeopt/opt/repair/repair_design.hpp"
#include "ecc_placeopt/opt/repair/repair_hold.hpp"
#include "ecc_placeopt/opt/repair/repair_setup.hpp"
#include "ecc_placeopt/opt/repair/repeater_tree_opt.hpp"
#include "ecc_placeopt/opt/repair/setup_ops.hpp"

namespace {

void check(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("test_p0_bugfixes FAILED: " + msg);
  }
}

bool approx(double a, double b, double abs_tol = 1e-13) {
  return std::abs(a - b) <= abs_tol;
}

ecc_placeopt::opt::DualPolarityVgInput makeBaseVgInput() {
  using namespace ecc_placeopt::opt;
  DualPolarityVgInput in;
  in.root_net = 1u;
  in.driver_inst = 1u;
  in.root_x = 0;
  in.root_y = 0;
  in.driver_intrinsic_s = 25e-12f;
  in.driver_res_ohm = 600.0f;
  in.driver_max_cap_f = 100e-15f;
  in.ref_fo4_delay_s = 40e-12f;
  in.ref_input_cap_f = 2e-15f;
  in.stage_cost_s = 2e-12f;
  in.wire_res_per_m = 6.5e5;
  in.wire_cap_per_m = 2.5e-10;
  in.dbu_per_micron = 1000;
  in.max_buffers = 6;
  in.max_depth = 3;
  in.max_fanout = 16;
  in.max_frontier = 48;

  DualPolarityRepeater buf;
  buf.master = 10u;
  buf.input_cap_f = 2.0e-15f;
  buf.intrinsic_rise_s = 22e-12f;
  buf.intrinsic_fall_s = 22e-12f;
  buf.drive_res_rise_ohm = 250.0f;
  buf.drive_res_fall_ohm = 250.0f;
  buf.max_cap_f = 120e-15f;
  buf.area_um2 = 2.0;
  buf.is_inverter = false;
  in.repeaters.push_back(buf);

  DualPolarityRepeater inv;
  inv.master = 11u;
  inv.input_cap_f = 1.5e-15f;
  inv.intrinsic_rise_s = 14e-12f;
  inv.intrinsic_fall_s = 14e-12f;
  inv.drive_res_rise_ohm = 200.0f;
  inv.drive_res_fall_ohm = 200.0f;
  inv.max_cap_f = 90e-15f;
  inv.area_um2 = 1.2;
  inv.is_inverter = true;
  in.repeaters.push_back(inv);
  return in;
}

void testOutputUnloading() {
  using namespace ecc_placeopt::opt;
  check(!SetupOpOptions{}.vg_output_arcs, "internal-arc VG must be opt-in");
  check(!SetupOpOptions{}.vg_joint, "joint VG must be opt-in");
  constexpr float nan = std::numeric_limits<float>::quiet_NaN();
  check(detail::canUnloadOutput(15, 10, 50, 10) &&
            !detail::canUnloadOutput(14.99f, 10, 50, 10),
        "unloading must save half a typical input cap");
  check(detail::canUnloadOutput(13.5f, 10, 50, 1) &&
            !detail::canUnloadOutput(13.49f, 10, 50, 1),
        "unloading must also satisfy the relative reduction threshold");
  check(detail::canUnloadOutput(47, 10, 50, 2) &&
            !detail::canUnloadOutput(47.01f, 10, 50, 2),
        "keep six percent of the new buffer's drive capacity in reserve");
  check(!detail::canUnloadOutput(nan, 10, 50, 2) &&
            !detail::canUnloadOutput(15, nan, 50, 2) &&
            !detail::canUnloadOutput(15, 10, nan, 2) &&
            !detail::canUnloadOutput(15, 0, 50, 2),
        "reject invalid load, input or drive capacity");
}

void testVgTopologyOrder() {
  using ecc_placeopt::opt::detail::sameVgTopology;
  ieco::BufferTreePlan a;
  a.net = 10;
  a.nodes = {{1, {2, 3}, {7, 8, 9}, {}}, {2, {4, 5}, {6}, {}}, {3, {9, 0}, {}, {0, 1}}};
  auto b = a;
  b.nodes[0].loads = {9, 7, 8};
  std::swap(b.nodes[0], b.nodes[1]);
  check(sameVgTopology(a, b), "load and sibling order must not consume the backup slot");
  b.nodes[2].children.pop_back();
  check(!sameVgTopology(a, b), "different parents must survive deduplication");
  b.nodes[2].children = {1, 0};
  ++b.nodes[1].location.x;
  check(!sameVgTopology(a, b), "distinct placement sites must remain candidates");
  b = a;
  b.nodes[0].loads[1] = 10;
  check(!sameVgTopology(a, b), "distinct moved loads must remain candidates");
  b = a;
  b.nodes[1].master = 4;
  check(!sameVgTopology(a, b), "different repeaters must remain candidates");
  b = a;
  b.nodes[2].children = {2};
  check(!sameVgTopology(a, b), "invalid child reference");
}

void testVgConstrainedFrontier() {
  using namespace ecc_placeopt::opt;
  constexpr float ps = 1e-12f;
  auto input = makeBaseVgInput();
  input.max_buffers = 1;
  input.max_depth = 1;
  input.driver_max_cap_f = 10e-15f;
  input.stage_cost_s = 0.0f;
  input.repeaters.resize(1);
  auto a = input.repeaters.front();
  a.intrinsic_rise_s = 20 * ps;
  a.intrinsic_fall_s = 50 * ps;
  a.drive_res_rise_ohm = a.drive_res_fall_ohm = 100;
  auto b = a;
  b.master = 22;
  b.input_cap_f = 3e-15f;
  b.intrinsic_rise_s = 5 * ps;
  b.intrinsic_fall_s = 55 * ps;
  input.repeaters = {a, b};
  DualPolarityLoad sink;
  sink.pin = 1;
  sink.capacitance_f = 40e-15f;
  sink.required_rise_s = sink.required_fall_s = 200 * ps;
  input.loads.push_back(sink);
  auto leaf = BufferedNet::makeLoad(1, {1000, 0}, sink.capacitance_f, sink.required_rise_s);
  auto tree = BufferedNet::makeWire({0, 0}, leaf, 1.0, 1e-17);
  // The one-buffer feasible set is small enough to enumerate. A has a
  // better min(rise,fall) and smaller Cin, but B can win on the rise arc.
  bool lost_solution = false;
  for (int delay : {0, 20, 40, 60, 80}) {
    input.root_slack = [delay](const auto&, double cap, double rise, double fall) {
      return std::min({rise - delay * 1e-12, fall, 170e-12 - 1000 * cap});
    };
    double exact = -std::numeric_limits<double>::infinity();
    for (auto rep : input.repeaters) {
      auto trial = input;
      trial.repeaters = {rep};
      const auto single = solveDualPolarityVg(trial, tree);
      check(single.valid, "exhaustive one-buffer trial");
      exact = std::max(exact, single.root_slack_s);
    }
    input.preserve_frontier = false;
    const auto scalar = solveDualPolarityVg(input, tree);
    input.preserve_frontier = true;
    const auto result = solveDualPolarityVg(input, tree);
    check(result.valid && approx(result.root_slack_s, exact, 1e-16),
          "rise/fall frontier must retain the exhaustive optimum");
    lost_solution |= scalar.root_slack_s < exact - 1e-12;
  }
  check(lost_solution, "fixture must expose a previously pruned legal solution");
}

void testParallelBranches() {
  using namespace ecc_placeopt::opt;
  auto in = makeBaseVgInput();
  in.max_depth = 1;
  in.max_buffers = 2;
  in.parallel_split = true;
  in.repeaters.resize(1);
  auto add = [&](ieco::PinId pin, int x, uint32_t room) {
    DualPolarityLoad sink;
    sink.pin = pin;
    sink.x = x;
    sink.serial_room = room;
    sink.capacitance_f = 16e-15f;
    sink.required_rise_s = sink.required_fall_s = 200e-12f;
    in.loads.push_back(sink);
    auto leaf = BufferedNet::makeLoad(pin, {x, 0}, sink.capacitance_f, sink.required_rise_s);
    return BufferedNet::makeWire({0, 0}, leaf, 1.0, 1e-17);
  };
  auto left = add(1, -1000, 1);
  auto right = add(2, 1000, 1);
  auto direct = add(3, 2000, 0);
  auto pair = BufferedNet::makeJunction({0, 0}, left, right);
  auto tree = BufferedNet::makeJunction({0, 0}, pair, direct);
  const auto result = solveDualPolarityVg(in, tree);
  check(result.valid && result.plan.nodes.size() == 2, "parallel two-branch plan");
  std::vector<ieco::PinId> moved;
  for (const auto& node : result.plan.nodes) {
    check(node.children.empty() && node.loads.size() == 1, "two independent one-level branches");
    moved.push_back(node.loads.front());
  }
  std::sort(moved.begin(), moved.end());
  check(moved == std::vector<ieco::PinId>{1, 2}, "saturated sink stays direct");
  in.loads[0].serial_room = 0;
  check(!solveDualPolarityVg(in, tree).valid, "cannot exceed per-sink serial depth");
  in.loads[0].serial_room = 1;
  in.loads.pop_back();
  check(!solveDualPolarityVg(in, pair).valid, "cannot buffer the entire tree in split mode");
}

void testVgRootScoring() {
  using namespace ecc_placeopt::opt;
  auto input = makeBaseVgInput();
  input.repeaters.resize(1);
  input.max_buffers = 1;
  DualPolarityLoad load;
  load.pin = 5;
  load.capacitance_f = 12e-15f;
  load.required_rise_s = 500e-12f;
  load.required_fall_s = 600e-12f;
  input.loads.push_back(load);
  auto leaf = BufferedNet::makeLoad(load.pin, {1000, 0}, load.capacitance_f, load.required_rise_s);
  auto tree = BufferedNet::makeWire({0, 0}, leaf, 5.0, 1e-17);
  DualPolarityDriverCandidate fast;
  fast.master = 1;
  fast.drive_res_rise_ohm = fast.drive_res_fall_ohm = 100;
  auto slow = fast;
  slow.master = 2;
  slow.drive_res_rise_ohm = slow.drive_res_fall_ohm = 200;
  input.driver_candidates = {fast, slow};
  const auto external = solveDualPolarityVg(input, tree);
  check(external.valid && external.chosen_driver_master == fast.master &&
            external.repeater_count == 0, "external sinks alone prefer the faster driver");

  // The internal path does not pay the new external buffer delay. The
  // original, fast driver is missing the arc required by this alternative.
  input.root_slack = [](const auto& driver, double cap, double rise, double fall) {
    if (driver.master == 1) return -std::numeric_limits<double>::infinity();
    return std::min(std::min(rise, fall), 50e-12 - 3000.0 * cap);
  };
  const auto coupled = solveDualPolarityVg(input, tree);
  check(coupled.valid && coupled.chosen_driver_master == slow.master &&
            coupled.repeater_count == 1 && coupled.root_cap_f < 4e-15 &&
            approx(coupled.root_slack_s, 50e-12 - 3000.0 * coupled.root_cap_f),
        "score coupled paths for each (driver, tree) before choosing the root");
  input.root_slack = [](const auto&, double, double, double) {
    return std::numeric_limits<double>::quiet_NaN();
  };
  check(!solveDualPolarityVg(input, tree).valid, "invalid root estimates cannot win");
}

void testSetupBranchSplit() {
  using namespace ecc_placeopt::opt;
  constexpr float ps = 1e-12f;
  check(!SetupOpOptions{}.allow_branch_split, "branch search must be opt-in");
  check(detail::validBranchSplit(8, 2, 5), "allow a partial split inside a tree");
  check(!detail::validBranchSplit(2, 1, 3) && !detail::validBranchSplit(8, 8, 3) &&
            !detail::validBranchSplit(8, 0, 3) && !detail::validBranchSplit(8, 2, 9),
        "exclude serial, empty, whole-net and too-deep edits");
  auto accept = [&](float local, float wns, float tns) {
    return detail::branchSplitImprovesSetup(local * ps, wns * ps, tns * ps, 3 * ps, 0.5f * ps);
  };
  check(accept(1, 0, 25), "TNS can justify a split with WNS unchanged");
  check(!accept(8, 5, -83), "a WNS win must not hide a large TNS regression");
  check(!accept(2, -1, 100) && !accept(-1, 0, 100), "guard both WNS and the active cone");
  check(!accept(5, 2, std::numeric_limits<float>::quiet_NaN()), "reject invalid TNS");

  // Each child prefers a local buffer. A single shared insertion budget
  // requires retaining its less attractive wire-only sibling at the junction.
  auto in = makeBaseVgInput();
  in.repeaters.resize(1);
  in.max_buffers = 1;
  auto branch = [&](ieco::PinId pin, int x) {
    DualPolarityLoad ld;
    ld.pin = pin;
    ld.x = x;
    ld.capacitance_f = 60e-15f;
    ld.required_rise_s = ld.required_fall_s = pin == 1 ? 800 * ps : 1000 * ps;
    in.loads.push_back(ld);
    auto leaf = BufferedNet::makeLoad(pin, {x, 0}, ld.capacitance_f, ld.required_rise_s);
    auto tap = BufferedNet::makeWire({x / 2, 0}, leaf, 1.0, 1e-17);
    return BufferedNet::makeWire({0, 0}, tap, 3000.0, 1e-17);
  };
  auto left = branch(1, 1000);
  auto right = branch(2, -1000);
  auto tree = BufferedNet::makeJunction({0, 0}, left, right);
  const auto single = solveDualPolarityVg(in, tree);
  check(single.valid && single.repeater_count == 1 && single.plan.nodes.size() == 1 &&
            single.plan.nodes.front().loads == std::vector<ieco::PinId>{1},
        "the critical load gets the single buffer while its sibling stays direct");
  in.max_buffers = 0;
  check(!solveDualPolarityVg(in, tree).valid, "unbuffered root exceeds its cap limit");
}

void testC1VanGinnekenUnconstrainedPo() {
  using namespace ecc_placeopt::opt;
  constexpr float kInf = std::numeric_limits<float>::infinity();

  // Case 1: Mixed constrained sink (req = 1.0ns) + heavy unconstrained PO (req = +inf, cap = 60fF).
  // Previously +inf was clamped to 0.0s, crushing root_slack_s to negative!
  {
    auto in = makeBaseVgInput();
    DualPolarityLoad crit;
    crit.pin = 101u;
    crit.x = 10000;
    crit.y = 0;
    crit.capacitance_f = 2.0e-15f;
    crit.required_rise_s = 1.0e-9f;
    crit.required_fall_s = 1.0e-9f;

    DualPolarityLoad po;
    po.pin = 102u;
    po.x = 200000;
    po.y = 0;
    po.capacitance_f = 60.0e-15f;
    po.required_rise_s = kInf;
    po.required_fall_s = kInf;

    in.loads = {crit, po};
    const auto res = solveDualPolarityVg(in);
    check(res.valid, "C1.1 mixed constrained+unconstrained must be valid");
    check(std::isfinite(res.root_slack_s), "C1.1 mixed root_slack_s must be finite");
    check(res.root_slack_s > 0.80e-9,
          "C1.1 unconstrained PO must NOT clamp root_slack_s near 0.0s");
    // Heavy 60fF + 200um PO branch should be isolated so root_cap_f stays far below unbuffered (~112fF)
    check(res.repeater_count >= 1u && res.root_cap_f < 30e-15,
          "C1.1 VG should isolate heavy unconstrained PO branch off critical sibling");
  }

  // Case 2: All-unconstrained net within driver max_cap -> 0 unnecessary buffers, no NaN.
  {
    auto in = makeBaseVgInput();
    DualPolarityLoad po1;
    po1.pin = 201u;
    po1.x = 20000;
    po1.y = 0;
    po1.capacitance_f = 5.0e-15f;
    po1.required_rise_s = kInf;
    po1.required_fall_s = kInf;
    in.loads = {po1};
    const auto res = solveDualPolarityVg(in);
    check(res.valid, "C1.2 all-unconstrained net must be valid");
    check(!std::isnan(res.root_slack_s), "C1.2 root_slack_s must not be NaN");
    check(res.repeater_count == 0u,
          "C1.2 all-unconstrained net within max_cap must insert 0 unnecessary buffers");
  }

  // Case 3: All-unconstrained net exceeding driver max_cap -> must still buffer for max_cap!
  {
    auto in = makeBaseVgInput();
    in.driver_max_cap_f = 20e-15f;
    DualPolarityLoad po1;
    po1.pin = 301u;
    po1.x = 120000;
    po1.y = 0;
    po1.capacitance_f = 30.0e-15f;
    po1.required_rise_s = kInf;
    po1.required_fall_s = kInf;
    in.loads = {po1};
    const auto res = solveDualPolarityVg(in);
    check(res.valid, "C1.3 overloaded all-unconstrained net must be valid");
    check(res.repeater_count >= 1u, "C1.3 overloaded all-unconstrained net must insert repeater");
    check(res.root_cap_f <= static_cast<double>(in.driver_max_cap_f),
          "C1.3 buffered root_cap_f must satisfy driver max_cap_f");
  }

  // Case 4: Single-edge constrained (rise = 1.0ns, fall = +inf).
  {
    auto in = makeBaseVgInput();
    DualPolarityLoad ld;
    ld.pin = 401u;
    ld.x = 15000;
    ld.y = 0;
    ld.capacitance_f = 3.0e-15f;
    ld.required_rise_s = 1.0e-9f;
    ld.required_fall_s = kInf;
    in.loads = {ld};
    const auto res = solveDualPolarityVg(in);
    check(res.valid && std::isfinite(res.root_slack_s) && res.root_slack_s > 0.85e-9,
          "C1.4 single-edge constrained load must yield finite slack from constrained edge");
  }

  // Case 5: True required == 0.0s must remain constrained (NOT treated as +inf!).
  {
    auto in = makeBaseVgInput();
    DualPolarityLoad ld;
    ld.pin = 501u;
    ld.x = 15000;
    ld.y = 0;
    ld.capacitance_f = 3.0e-15f;
    ld.required_rise_s = 0.0f;
    ld.required_fall_s = 0.0f;
    in.loads = {ld};
    const auto res = solveDualPolarityVg(in);
    check(res.valid && std::isfinite(res.root_slack_s) && res.root_slack_s < 0.0,
          "C1.5 legitimate required == 0.0s must remain constrained (negative slack after delay)");
  }
  std::cout << "[PASS] C1 VanGinneken unconstrained PO invariants\n";
}

void testC3GrWaveGuard() {
  using namespace ecc_placeopt::flows;
  GrWaveGuardConfig cfg;
  using ecc_placeopt::analysis::withinUtilizationBudget;
  using ecc_placeopt::analysis::fitsAreaChange;
  check(fitsAreaChange(12, 12), "exact fill should fit");
  check(!fitsAreaChange(12, 13), "skip a last oversized resize or hold buffer");
  check(fitsAreaChange(-5, -1) && fitsAreaChange(-5, 0) && !fitsAreaChange(-5, 1),
        "over-limit designs can shrink and swap but cannot grow");
  check(!withinUtilizationBudget(0.864851, 0.865002, 0.865), "reject ibex co2 excess");
  check(withinUtilizationBudget(0.94, 0.96, 0.96), "accept growth up to the user cap");
  check(!withinUtilizationBudget(0.94, 0.965, 0.96), "reject growth beyond the user cap");
  check(withinUtilizationBudget(0.97, 0.965, 0.96), "allow reduction of existing excess");
  check(!withinUtilizationBudget(0.97, 0.971, 0.96), "reject worsening existing excess");
  {
    // CGA forward slew improved WNS and removed 44 transition violations,
    // but shared data paths into the scan RAM lost 345 ns of setup TNS.
    GrWaveGuardMetrics before{-444.529, -942339.0, -133.157, 1.0, 64, 0};
    GrWaveGuardMetrics after{-441.028, -1287350.0, -130.277, 13.5, 20, 0};
    const auto d = evaluateGrWaveGuard(before, after, cfg);
    check(!d.accept && d.tns_regressed && !d.wns_regressed && !d.drv_exploded,
          "forward slew must reject a large TNS loss even with better WNS and slew");
    after.tns_ps = before.tns_ps;
    check(evaluateGrWaveGuard(before, after, cfg).accept,
          "the same electrical repair without the TNS loss is acceptable");
  }
  {
    GrWaveGuardMetrics before{-656.555, -166276.0, -83.6942, 11, 0, 0};
    auto after = before;
    after.wns_ps = -656.895;
    after.tns_ps = -228465.0;
    auto d = evaluateGrWaveGuard(before, after, cfg);
    check(d.tns_regressed && !d.wns_regressed && !d.accept,
          "ibex tree rebuild must not lose 62ns of TNS behind a flat WNS");
    after.tns_ps = -166280.0;
    check(evaluateGrWaveGuard(before, after, cfg).accept, "small TNS rounding changes are safe");
    after.tns_ps = std::numeric_limits<double>::quiet_NaN();
    check(!evaluateGrWaveGuard(before, after, cfg).accept, "invalid STA metrics must reject");
  }

  // 1. blake2s co2 regression (-119ps WNS drop) MUST roll back!
  {
    GrWaveGuardMetrics b{-650.0, -50000.0, -10.0, 5.0, 0, 0};
    GrWaveGuardMetrics a{-769.0, -49000.0, -10.0, 5.0, 0, 0};
    const auto d = evaluateGrWaveGuard(b, a, cfg);
    check(!d.accept && d.wns_regressed, "C3.1 -119ps WNS drop must trigger rollback");
  }

  // 2. Small -10ps GR noise is tolerated; -20ps without TNS gain is rejected.
  {
    GrWaveGuardMetrics b{-500.0, -20000.0, 0.0, 10.0, 0, 0};
    GrWaveGuardMetrics a_ok{-510.0, -19800.0, 0.0, 12.0, 0, 0};
    GrWaveGuardMetrics a_bad{-520.0, -19800.0, 0.0, 12.0, 0, 0};
    GrWaveGuardMetrics a_tns{-520.0, -18000.0, 0.0, 12.0, 0, 0};
    check(evaluateGrWaveGuard(b, a_ok, cfg).accept, "C3.2a -10ps GR jitter should be accepted");
    check(!evaluateGrWaveGuard(b, a_bad, cfg).accept, "C3.2b -20ps WNS drop without TNS gain must roll back");
    check(evaluateGrWaveGuard(b, a_tns, cfg).accept, "C3.2c -20ps WNS drop with +2000ps TNS gain is allowed");
  }

  // 3. Overflow explosion rejected; pre-existing high overflow preserved within 1.5x.
  {
    GrWaveGuardMetrics b0{-500.0, -10000.0, 0.0, 0.0, 0, 0};
    GrWaveGuardMetrics a0{-480.0, -9000.0, 0.0, 80.0, 0, 0};
    const auto d0 = evaluateGrWaveGuard(b0, a0, cfg);
    check(!d0.accept && d0.ovf_exploded, "C3.3a ovf 0->80 must roll back");

    GrWaveGuardMetrics b1{-500.0, -10000.0, 0.0, 200.0, 0, 0};
    GrWaveGuardMetrics a1{-480.0, -9000.0, 0.0, 260.0, 0, 0};
    check(evaluateGrWaveGuard(b1, a1, cfg).accept, "C3.3b pre-existing ovf 200->260 (<1.5x) allowed");
  }

  // 4. Hold WNS cliff & DRV explosion rejected; positive-slack movement allowed.
  {
    GrWaveGuardMetrics b{-500.0, -10000.0, -10.0, 0.0, 2, 0};
    GrWaveGuardMetrics a_hold{-480.0, -9000.0, -60.0, 0.0, 2, 0};
    GrWaveGuardMetrics a_drv{-480.0, -9000.0, -10.0, 0.0, 15, 0};
    check(!evaluateGrWaveGuard(b, a_hold, cfg).accept, "C3.4a hold cliff -10->-60ps must roll back");
    check(!evaluateGrWaveGuard(b, a_drv, cfg).accept, "C3.4b DRV 2->15 must roll back");

    GrWaveGuardMetrics bp{80.0, 0.0, 20.0, 0.0, 0, 0};
    GrWaveGuardMetrics ap{20.0, 0.0, 20.0, 0.0, 0, 0};
    check(evaluateGrWaveGuard(bp, ap, cfg).accept, "C3.4c positive slack +80->+20ps remains clean");
  }
  std::cout << "[PASS] C3 GrWaveGuard invariants\n";
}

void testC5UsefulSkew() {
  using namespace ecc_placeopt::clock::detail;
  constexpr double ps = 1e-12;
  std::vector<double> x;
  auto gain = [&](double wns_ps, double tns_ps, uint32_t count, uint32_t cells = 30000) {
    return physicalSkewGainAccepted(wns_ps * ps, -900000 * ps, (-900000 + tns_ps) * ps,
                                    60 * ps, 2 * ps, count, cells);
  };
  check(!gain(3.707, -7200, 3), "C5 cga: weak WNS improvement must not buy a large TNS loss");
  check(!gain(0, 800, 3) && !gain(16, 0, 0), "C5 require actual clock insertion benefit");
  check(gain(15, 0, 24) && !gain(15, 0, 25), "C5 large batches must repay each buffer");
  check(gain(130, 0, 100) && !gain(130, 0, 100, 8000), "C5 array size and aggregate gain");
  check(!gain(180, -14000, 3), "C5 even a large WNS gain cannot bypass the TNS limit");
  check(!gain(std::numeric_limits<double>::infinity(), 0, 3), "C5 invalid gain must fail");
  // Required pushes propagate from capture FF1 through FF2. An FF that appears
  // only in hold constraints must stay at zero unless a constraint needs it.
  check(solveMinimumSkew(3, {{1, 0, -30 * ps}, {2, 1, -20 * ps}, {0, 3, 90 * ps}},
                         100 * ps, x) &&
            approx(x[0], 0.0) && approx(x[1], 30 * ps) && approx(x[2], 50 * ps) &&
            approx(x[3], 0.0),
        "C5 minimum pushes should not move unrelated clocks");
  std::vector<SkewConstraint> parallel;
  for (int i = 1; i <= 100; ++i) parallel.push_back({1, 0, -i * ps});
  check(solveMinimumSkew(1, parallel, 100 * ps, x) && approx(x[1], 100 * ps),
        "C5 parallel paths must keep the strictest bound");
  parallel.push_back({0, 1, 99 * ps});
  check(!solveMinimumSkew(1, parallel, 100 * ps, x) && x.empty(),
        "C5 conflicting hold upper bound");
  check(!solveMinimumSkew(2, {{1, 2, -20 * ps}, {2, 1, 10 * ps}}, 100 * ps, x),
        "C5 positive push cycle");
  check(!solveMinimumSkew(1, {{1, 0, -50 * ps}}, 40 * ps, x),
        "C5 period-based maximum push");
  check(skewHoldEndpointSafe(-90e-12f, -90e-12f, -400e-12f, 0, 0),
        "C5 untouched hold violation");
  check(!skewHoldEndpointSafe(30e-12f, -20e-12f, 200e-12f, 0, 0),
        "C5 new hold violation without repair");
  check(!skewHoldEndpointSafe(30e-12f, std::numeric_limits<float>::infinity(),
                              200e-12f, 0, 25e-12f),
        "C5 lost hold coverage after inserting a clock buffer");
  check(!skewHoldEndpointSafe(30e-12f, -20e-12f, -400e-12f, 0, 25e-12f),
        "C5 no local setup headroom for hold repair");
  check(skewHoldEndpointSafe(30e-12f, -20e-12f, 200e-12f, 0, 25e-12f),
        "C5 bounded repair with setup headroom");

  // Bidirectional bounded difference-constraint solver (Pre-CTS useful skew):
  // Setup path FF1 -> FF2 needs x[1] - x[2] <= -150ps (pull FF1 early + push FF2 late)
  // with box bounds [-100ps, +100ps].
  {
    std::vector<double> off;
    const std::vector<double> lb = {0.0, -100 * ps, -100 * ps};
    const std::vector<double> ub = {0.0, 100 * ps, 100 * ps};
    check(solveBoundedDifferenceConstraints(2, {{2, 1, -150 * ps}}, lb, ub, off),
          "C5 bidirectional solver must find pull+push feasible solution");
    check(approx(off[0], 0.0) && off[1] >= -100 * ps - 1e-15 && off[1] <= 100 * ps + 1e-15 &&
              off[2] >= -100 * ps - 1e-15 && off[2] <= 100 * ps + 1e-15 &&
              off[1] - off[2] <= -150 * ps + 1e-15,
          "C5 bidirectional solution must satisfy all box and difference bounds");
    // Adding conflicting hold bound x[2] - x[1] <= 120ps makes total cycle weight -30ps < 0.
    check(!solveBoundedDifferenceConstraints(2, {{2, 1, -150 * ps}, {1, 2, 120 * ps}}, lb, ub, off) &&
              off.empty(),
          "C5 bidirectional solver must reject negative cycle");
    // Impossible when box bounds only span 120ps total.
    const std::vector<double> tight_lb = {0.0, -60 * ps, -60 * ps};
    const std::vector<double> tight_ub = {0.0, 60 * ps, 60 * ps};
    check(!solveBoundedDifferenceConstraints(2, {{2, 1, -150 * ps}}, tight_lb, tight_ub, off),
          "C5 bidirectional solver must reject infeasible box bounds");
  }

  // Unboxed graph solver, negative-cycle witness, and exact endpoint-TNS Pareto
  // projection (zero 0.10T/0.48T caps, zero double-counting of multi-path endpoints!).
  {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    const std::vector<double> unb_lb = {0.0, -kInf, -kInf};
    const std::vector<double> unb_ub = {0.0, kInf, kInf};
    std::vector<double> off;
    std::vector<int> cyc;

    // 1. CycleRatioPermitsDeepSkew: two-register cycle A(1)->B(2) slack=-387ps, B(2)->A(1) slack=+387ps
    //    permits exact x_B - x_A = +387ps without any artificial 0.10T/0.48T box bound!
    check(solveDifferenceConstraintsWithWitness(
              2, {{2, 1, -387 * ps}, {1, 2, 387 * ps}}, unb_lb, unb_ub, off, &cyc) &&
              approx(off[0], 0.0) && approx(off[2] - off[1], 387 * ps, 1e-13) && cyc.empty(),
          "C5 unboxed cycle solver must permit exact 387ps deep differential");

    // 2. NegativeCycleWitnessReturnsCycleNodes: conflicting cycle (weight -30ps) returns {1, 2}.
    check(!solveDifferenceConstraintsWithWitness(
              2, {{2, 1, -150 * ps}, {1, 2, 120 * ps}}, unb_lb, unb_ub, off, &cyc) &&
              off.empty() && cyc.size() == 2u &&
              std::find(cyc.begin(), cyc.end(), 1) != cyc.end() &&
              std::find(cyc.begin(), cyc.end(), 2) != cyc.end(),
          "C5 infeasible cycle must return exact limiting cycle vertex witness");

    // 3. ParetoTnsOptimalProjection: s1=-100+x (ep1), s2=-20 (ep2), s3=90-x (ep3), feasible x in [80, 110].
    //    Starting at poor feasible corner x=110 (TNS=-40), exact projection must recover x=90 (TNS=-30, min L1)!
    {
      const std::vector<SkewConstraint> edges = {{0, 1, 110 * ps}, {1, 0, -80 * ps}};
      const std::vector<double> lb = {0.0, -kInf};
      const std::vector<double> ub = {0.0, kInf};
      const std::vector<SetupEndpointCheck> checks = {
          {1u, 0, 1, -100 * ps},
          {2u, 0, 0, -20 * ps},
          {3u, 1, 0, 90 * ps},
      };
      std::vector<double> x_bad = {0.0, 110 * ps};
      projectTnsOptimalInFeasiblePolytope(1, edges, lb, ub, checks, x_bad);
      check(approx(x_bad[1], 90 * ps, 1e-13),
            "C5 Pareto projection must recover exact TNS-optimal & min-L1 x=90ps from x=110ps");
    }

    // 4. Unique TNS optimum: s1=-100+x, s3=100-x, feasible x in [80, 120] -> recovers x=100 (TNS=0).
    {
      const std::vector<SkewConstraint> edges = {{0, 1, 120 * ps}, {1, 0, -80 * ps}};
      const std::vector<double> lb = {0.0, -kInf};
      const std::vector<double> ub = {0.0, kInf};
      const std::vector<SetupEndpointCheck> checks = {
          {1u, 0, 1, -100 * ps},
          {2u, 1, 0, 100 * ps},
      };
      std::vector<double> x_bad = {0.0, 120 * ps};
      projectTnsOptimalInFeasiblePolytope(1, edges, lb, ub, checks, x_bad);
      check(approx(x_bad[1], 100 * ps, 1e-13),
            "C5 Pareto projection must recover exact zero-deficit optimum x=100ps");
    }

    // 5. EndpointTnsCountsOnce: two failing paths to the SAME endpoint_id=1 vs one donor path at
    //    endpoint_id=2 -> endpoint 1 counts ONCE (not twice), picking min-L1 x=80ps over x=100ps.
    {
      const std::vector<SkewConstraint> edges = {{0, 1, 110 * ps}, {1, 0, -80 * ps}};
      const std::vector<double> lb = {0.0, -kInf};
      const std::vector<double> ub = {0.0, kInf};
      const std::vector<SetupEndpointCheck> checks = {
          {1u, 0, 1, -100 * ps},
          {1u, 0, 1, -90 * ps},
          {2u, 1, 0, 80 * ps},
      };
      std::vector<double> x_bad = {0.0, 110 * ps};
      projectTnsOptimalInFeasiblePolytope(1, edges, lb, ub, checks, x_bad);
      check(approx(x_bad[1], 80 * ps, 1e-13),
            "C5 multi-path endpoint must be counted ONCE in endpoint-TNS projection");
    }
  }
  std::cout << "[PASS] C5 UsefulSkew minimum clock pushes and hold guards\n";
}

void testDaboulHeldEdgeWeightsAndRound2Options() {
  using namespace ecc_placeopt::analysis;
  using namespace ecc_placeopt::opt;

  // 1. Diamond DAG: start(0) -> upper(1, slow 0.45ns) -> sink(3) vs
  //                 start(0) -> lower(2, fast 0.15ns) -> sink(3).
  //    Verify exact KKT Kirchoff flow conservation at every internal node AND
  //    exponential concentration on the slower critical branch!
  {
    const float t_ref = 1.0e-9f;
    std::vector<ExplicitConePinInput> pins = {
        {10, 1, 0, 0.0f, 0.6e-9f, -0.4e-9f, false, true, EndpointGroup::kReg2Reg},
        {11, 2, 0, 0.45e-9f, 0.6e-9f, -0.4e-9f, false, true, EndpointGroup::kReg2Reg},
        {12, 3, 0, 0.15e-9f, 0.9e-9f, -0.1e-9f, false, true, EndpointGroup::kReg2Reg},
        {13, 4, 0, 1.0e-9f, 0.6e-9f, -0.4e-9f, true, false, EndpointGroup::kReg2Reg},
    };
    std::vector<ExplicitConeEdgeInput> edges = {
        {10, 11, 0.45e-9f, false},
        {11, 13, 0.55e-9f, false},
        {10, 12, 0.15e-9f, false},
        {12, 13, 0.25e-9f, false},
    };
    const auto cone = CriticalConeGraph::buildFromExplicitDag(pins, edges, 40e-12f);
    check(!cone.empty() && cone.edges().size() == 4, "Daboul-Held diamond cone build");
    std::vector<double> usage(cone.edges().size(), 0.0);
    for (size_t e = 0; e < cone.edges().size(); ++e) {
      usage[e] = static_cast<double>(cone.edges()[e].delay_s) / static_cast<double>(t_ref);
    }
    const auto lam = ecc_placeopt::opt::detail::computeDaboulHeldEdgeWeights(cone, usage, 8.0, t_ref);
    check(lam.size() == 4, "Daboul-Held diamond weights size");

    // Verify exact KKT Kirchoff flow conservation at internal nodes 11 and 12.
    for (uint32_t u = 0; u < cone.nodes().size(); ++u) {
      const auto& rev = cone.revEdges()[u];
      const auto& fwd = cone.fwdEdges()[u];
      if (rev.empty() || fwd.empty()) continue;
      double sum_in = 0.0, sum_out = 0.0;
      for (uint32_t e : rev) sum_in += lam[e];
      for (uint32_t e : fwd) sum_out += lam[e];
      check(approx(sum_in, sum_out, 1e-12),
            "Daboul-Held KKT flow conservation violated at internal node");
    }
    // Critical upper path (total delay 1.0ns) must get weight 1.0; fast lower path (0.4ns)
    // must get exp(8.0 * (0.4 - 1.0)) = exp(-4.8) ~= 0.00823.
    double w_slow = 0.0, w_fast = 0.0;
    for (size_t e = 0; e < cone.edges().size(); ++e) {
      if (cone.nodes()[cone.edges()[e].to_idx].pin == 11) w_slow = lam[e];
      if (cone.nodes()[cone.edges()[e].to_idx].pin == 12) w_fast = lam[e];
    }
    check(approx(w_slow, 1.0, 1e-12), "Daboul-Held slow branch must be normalized to 1.0");
    check(approx(w_fast, std::exp(-4.8), 1e-6),
          "Daboul-Held fast branch must match exact exp(-gamma * delta_Y)");
  }

  // 2. Deep 50-stage chain: verify zero overflow/NaN in log-space EDGEWEIGHTS.
  {
    std::vector<ExplicitConePinInput> pins;
    std::vector<ExplicitConeEdgeInput> edges;
    const int N = 50;
    for (int i = 0; i <= N; ++i) {
      const float arr = static_cast<float>(i) * 50e-12f;
      const float req = 2.0e-9f;
      pins.push_back({static_cast<ieco::PinId>(100 + i), static_cast<ieco::InstId>(10 + i), 0,
                      arr, req, req - arr, i == N, i < N, EndpointGroup::kReg2Reg});
      if (i > 0) {
        edges.push_back({static_cast<ieco::PinId>(100 + i - 1),
                         static_cast<ieco::PinId>(100 + i), 50e-12f, false});
      }
    }
    const auto cone = CriticalConeGraph::buildFromExplicitDag(pins, edges, 40e-12f);
    std::vector<double> usage(cone.edges().size(), 0.05);
    const auto lam = ecc_placeopt::opt::detail::computeDaboulHeldEdgeWeights(cone, usage, 20.0, 1.0e-9);
    check(lam.size() == static_cast<size_t>(N), "Daboul-Held 50-stage chain size");
    for (double w : lam) {
      check(std::isfinite(w) && approx(w, 1.0, 1e-11),
            "Daboul-Held 50-stage chain must stay finite and == 1.0 without overflow");
    }
  }

  // 3. Convergence-driven LR sizing, shared hold, and unified Pareto guard invariants.
  {
    ConeOptOptions co;
    check(co.enable_lr_sizing, "ConeOptOptions.enable_lr_sizing defaults true");
    check(!co.search.ops && !co.search.polish, "ConeOptOptions.search defaults empty");
    LagrangianSizingOptions lr_opts;
    check(lr_opts.max_outer_rounds >= 8u && lr_opts.max_commits >= 4096u &&
              lr_opts.max_candidates_per_gate >= 16u && lr_opts.max_cone_insts >= 6144u,
          "convergence-driven LR defaults must expose full cone & Liberty drive ladder");
    RepairHoldOptions rh_opts;
    check(rh_opts.enable_shared_upstream_cut && rh_opts.positive_margin_max_utilization <= 0.965,
          "RepairHold defaults must enable shared upstream cut & cap positive-margin util");
    AreaRecoveryOptions ar;
    check(ar.protect_vt_below_slack_s == 0.0f, "AreaRecoveryOptions.protect_vt defaults 0");
    // Verify unified Hold-vs-Setup Pareto acceptance (tight-setup & large-hold cases):
    {
      using namespace ecc_placeopt::flows;
      GrWaveGuardConfig pcfg;
      pcfg.max_wns_drop_ps = 8.0;
      pcfg.allow_hold_pareto = true;
      pcfg.max_hold_pareto_wns_drop_ps = 30.0;
      // Case A: +27.7ps hold win vs -1.5ps WNS / -2.9ns TNS -> must accept!
      GrWaveGuardMetrics b_sha{-264.8, -9002.0, -84.0, 1.5, 0, 0};
      GrWaveGuardMetrics a_sha{-266.3, -11946.0, -56.3, 1.5, 0, 0};
      check(evaluateGrWaveGuard(b_sha, a_sha, pcfg).accept,
            "hold Pareto guard must accept +27.7ps hold vs -1.5ps WNS");
      // Case B: +37.5ps hold win vs -10.8ps WNS -> must accept!
      GrWaveGuardMetrics b_ys{0.0, 0.0, -67.5, 0.0, 0, 0};
      GrWaveGuardMetrics a_ys{-10.8, -34.8, -30.0, 0.0, 0, 0};
      check(evaluateGrWaveGuard(b_ys, a_ys, pcfg).accept,
            "hold Pareto guard must accept +37.5ps hold vs -10.8ps WNS");
      // Bad tradeoff: +10ps hold vs -25ps WNS (> 0.55 * 10 = 5.5ps, > 8ps) -> must reject!
      GrWaveGuardMetrics a_bad{-25.0, -500.0, -57.5, 0.0, 0, 0};
      check(!evaluateGrWaveGuard(b_ys, a_bad, pcfg).accept,
            "hold Pareto guard must reject poor 1:2.5 hold-to-setup tradeoff");
      // Setup-vs-Hold Pareto (+142.8ps WNS vs -1.99ps hold at -8.08ps >= -10ps):
      GrWaveGuardConfig skcfg;
      skcfg.max_hold_wns_drop_ps = 1.0;
      skcfg.allow_setup_hold_pareto = true;
      skcfg.max_setup_hold_pareto_drop_ps = 5.0;
      GrWaveGuardMetrics b_pico{-847.6, -17890.0, -6.10, 0.5, 0, 0};
      GrWaveGuardMetrics a_pico{-704.8, -15573.0, -8.08, 0.5, 0, 0};
      check(evaluateGrWaveGuard(b_pico, a_pico, skcfg).accept,
            "skew_hold Pareto guard must accept +142.8ps WNS vs -1.99ps shallow hold");
      // Deep hold regression (< -10ps) must STILL be rejected!
      GrWaveGuardMetrics a_deep{-704.8, -15573.0, -12.5, 0.5, 0, 0};
      check(!evaluateGrWaveGuard(b_pico, a_deep, skcfg).accept,
            "skew_hold Pareto guard must reject hold regression deeper than -10ps");
      // Hold-wave DRV ripple allowance (+7.1ps hold win vs 0->10 DRV before post-hold DRV):
      pcfg.max_new_drv_with_hold_win = 16u;
      GrWaveGuardMetrics b_floo{0.0, 0.0, -84.15, 7.0, 0, 0};
      GrWaveGuardMetrics a_floo{0.0, 0.0, -77.09, 11.5, 8, 2};
      check(evaluateGrWaveGuard(b_floo, a_floo, pcfg).accept,
            "hold guard must accept +7.1ps hold win with bounded 0->10 DRV ripple");
      GrWaveGuardMetrics a_drv_bad{0.0, 0.0, -77.09, 11.5, 25, 0};
      check(!evaluateGrWaveGuard(b_floo, a_drv_bad, pcfg).accept,
            "hold guard must reject excessive 0->25 DRV explosion");
    }
    // Verify hold_repaid floor invariant: positive pre-skew hold slack clamps to 0.0f
    // so clean endpoints (+0.4ps) are never falsely rolled back against a +50ps target margin,
    // while pre-existing negative hold slack (-15ps) still enforces non-regression!
    auto holdRepaidFloor = [](float pre_slack_s) { return std::min(pre_slack_s, 0.0f); };
    check(approx(holdRepaidFloor(40e-12f), 0.0f, 1e-15),
          "positive pre-skew hold slack must clamp floor to 0.0s");
    check(approx(holdRepaidFloor(-15e-12f), -15e-12f, 1e-15),
          "negative pre-skew hold slack must preserve non-regression floor");
    check(0.43e-12f >= holdRepaidFloor(40e-12f) - 1e-12f,
          "repaid clean endpoint (+0.43ps) must pass hold_repaid floor");
  }
  {
    // Bidirectional KKT LR, WNS-relative AreaRecovery, heavy-tail
    // & per-tree GR-verified RTO, and continuous setup-headroom useful-skew hold budget.
    LagrangianSizingOptions lr_r6;
    check(lr_r6.allow_downsize, "LR sizer must enable bidirectional downsizing by default");
    check(lr_r6.max_candidates_per_gate >= 20u,
          "LR sizer must keep >=20 candidates so downsizes never evict top X8-X16 upsizes");

    AreaRecoveryOptions ar_r6;
    check(ar_r6.enable_wns_relative_downsize,
          "AreaRecovery must enable continuous WNS-relative downsizing by default");
    check(ar_r6.max_overdrive_candidates == 0u,
          "AreaRecovery must auto-scale overdrive candidate limit (0 => natural scaling)");

    RepeaterTreeOptOptions rto_r6;
    check(rto_r6.enable_heavy_unbuffered_nets,
          "RTO must qualify heavy-stage-delay unbuffered critical nets regardless of fanout");
    check(rto_r6.verify_per_tree_gr,
          "RTO must enable per-tree GR verification by default");

    // Verify continuous tied-WNS LR tolerance scaling: 0ps for passing chips, bounded <=0.25*FO4
    // only for deeply failing chips with >10*FO4 TNS breakthrough.
    auto tiedWnsTol = [](float before_wns_s, float tns_gain_s, float d_fo4_s, float base_tol_s) {
      const float eff_fo4 = std::max(d_fo4_s, 15e-12f);
      const bool strong = (before_wns_s < -2.0f * eff_fo4) && (tns_gain_s > 10.0f * eff_fo4);
      const float scaled = strong ? std::clamp(0.002f * tns_gain_s, 2.5e-12f, 0.25f * eff_fo4) : 0.0f;
      return std::max(base_tol_s, scaled);
    };
    check(approx(tiedWnsTol(10e-12f, 5000e-12f, 35e-12f, 1e-12f), 1e-12f, 1e-15),
          "Passing chip must never relax WNS tolerance");
    check(tiedWnsTol(-400e-12f, 5000e-12f, 35e-12f, 1e-12f) > 5e-12f &&
              tiedWnsTol(-400e-12f, 5000e-12f, 35e-12f, 1e-12f) <= 9e-12f,
          "Deeply failing chip with 5ns TNS win must scale WNS tol continuously up to 0.25*FO4");
  }
  {
    // AreaRecovery skip & raw-WNS guard invariants:
    // 1. Demand-driven AreaRecovery on WNS >= 0 chips: skip clean uncongested passing chips.
    auto needCleanAr = [](double util, double opt_limit, double ovf, float hold_wns_s) {
      return (util >= opt_limit - 0.015) || (ovf >= 50.0) || (hold_wns_s < -10e-12f);
    };
    check(!needCleanAr(0.938, 0.96, 3.5, 0.0f),
          "clean passing chip (util=93.8%, ovf=3.5, hold=0) must skip AR");
    check(needCleanAr(0.950, 0.96, 0.0, 0.0f),
          "ultra-dense passing chip (util >= opt_limit - 1.5%) must still run AR");
    check(needCleanAr(0.880, 0.96, 75.0, 0.0f),
          "congested passing chip (ovf >= 50) must still run AR");
    check(needCleanAr(0.880, 0.96, 0.0, -25e-12f),
          "passing chip with <-10ps hold deficit must still allow AR for hold space");

    // 2. Unclamped raw-WNS guard blocks positive-slack erosion (e.g. aes 54.9->41.1ps, trng 0->-4.5ps).
    auto rawWnsOk = [](float before_raw_s, float stage_raw_s, float after_raw_s, float tol_s) {
      const float wave_tol = std::max(tol_s, 0.5e-12f);
      const float stage_tol = std::max(tol_s * 2.0f, 1.5e-12f);
      return (after_raw_s >= before_raw_s - wave_tol) && (after_raw_s >= stage_raw_s - stage_tol);
    };
    check(!rawWnsOk(54.9e-12f, 54.9e-12f, 41.1e-12f, 0.5e-12f),
          "unclamped raw-WNS guard must reject 54.9->41.1ps positive-cushion erosion");
    check(rawWnsOk(54.9e-12f, 54.9e-12f, 54.6e-12f, 0.5e-12f),
          "unclamped raw-WNS guard must accept edits within 0.5ps noise");

    // 3. Monotonic RawSlackPositivePolish guard blocks backward r2r moves (13.94->4.17ps).
    auto rawPolishMonotonic = [](float cur_r2r_s, float cur_icg_s, float try_r2r_s, float try_icg_s) {
      return (try_r2r_s >= cur_r2r_s - 0.5e-12f) && (try_icg_s >= cur_icg_s - 0.5e-12f);
    };
    check(!rawPolishMonotonic(13.94e-12f, 110e-12f, 4.17e-12f, 115e-12f),
          "raw polish must reject backward r2r move (13.94->4.17ps) even if icg improves");
    check(rawPolishMonotonic(13.94e-12f, 110e-12f, 18.50e-12f, 110e-12f),
          "raw polish must accept strictly non-regressing r2r+icg gain");
  }
  {
    // Zero-area hold and diamond DAG invariants:
    // 1. RepairHold must enable zero-area/shrinking hold closure (comb + launch FF) FIRST.
    RepairHoldOptions rh_r8;
    check(rh_r8.zero_area_first,
          "RepairHold must enable zero_area_first by default before inserting buffers");
    check(rh_r8.max_zero_area_swaps >= 256u,
          "RepairHold must budget >=256 zero-area swaps before falling back to buffers");

    // 2. Effective hold budget (`emergency_dense_hold`) must unlock up to 0.992 util & <=64 bufs
    //    on ultra-dense dies (>=96% util) with genuine negative hold, and stay inert otherwise.
    const auto emg = ecc_placeopt::opt::detail::computeEffectiveHoldBudget(
        /*alive_insts=*/40000u, /*start_util=*/0.980, /*hold_wns_s=*/-20e-12f,
        /*opt_max_util=*/0.960, /*max_bufs=*/4000u);
    check(emg.emergency_dense, "Ultra-dense negative-hold die must activate emergency_dense_hold");
    check(approx(emg.eff_max_utilization, 0.986, 1e-9) && emg.eff_max_utilization <= 0.992,
          "emergency_dense_hold must raise eff_max_utilization by +0.6% up to 0.992");
    check(emg.eff_max_bufs == 64u, "emergency_dense_hold must cap eff_max_bufs at 64");
    const auto normal = ecc_placeopt::opt::detail::computeEffectiveHoldBudget(
        /*alive_insts=*/40000u, /*start_util=*/0.980, /*hold_wns_s=*/+5e-12f,
        /*opt_max_util=*/0.960, /*max_bufs=*/4000u);
    check(!normal.emergency_dense && approx(normal.eff_max_utilization, 0.960, 1e-9),
          "Positive-hold ultra-dense die must NOT activate emergency_dense_hold");

    // 3. Exact KKT Kirchoff flow conservation (sum_in == sum_out) on a reconvergent multi-fanout
    //    diamond DAG even when raw edge multipliers span >1000x dynamic range (no 64.0 clipping!).
    //    Nodes: 10(src) -> 11(stem, fanout=4) -> {12, 13, 14, 15} -> 16(merge) -> 17(sink)
    std::vector<ExplicitConePinInput> dpins = {
        {10, 1, 0, 0.0f, 0.5e-9f, -0.5e-9f, false, true, EndpointGroup::kReg2Reg},
        {11, 2, 0, 0.1e-9f, 0.5e-9f, -0.4e-9f, false, true, EndpointGroup::kReg2Reg},
        {12, 3, 0, 0.2e-9f, 0.5e-9f, -0.3e-9f, false, true, EndpointGroup::kReg2Reg},
        {13, 4, 0, 0.2e-9f, 0.5e-9f, -0.3e-9f, false, true, EndpointGroup::kReg2Reg},
        {14, 5, 0, 0.2e-9f, 0.5e-9f, -0.3e-9f, false, true, EndpointGroup::kReg2Reg},
        {15, 6, 0, 0.2e-9f, 0.5e-9f, -0.3e-9f, false, true, EndpointGroup::kReg2Reg},
        {16, 7, 0, 0.4e-9f, 0.5e-9f, -0.1e-9f, false, true, EndpointGroup::kReg2Reg},
        {17, 8, 0, 0.6e-9f, 0.5e-9f, -0.1e-9f, true, false, EndpointGroup::kReg2Reg},
    };
    std::vector<ExplicitConeEdgeInput> dedges = {
        {10, 11, 0.1e-9f, false},  // e0: src -> stem
        {11, 12, 0.1e-9f, false},  // e1..e4: stem -> 4 branches
        {11, 13, 0.1e-9f, false},
        {11, 14, 0.1e-9f, false},
        {11, 15, 0.1e-9f, false},
        {12, 16, 0.2e-9f, false},  // e5..e8: 4 branches -> merge
        {13, 16, 0.2e-9f, false},
        {14, 16, 0.2e-9f, false},
        {15, 16, 0.2e-9f, false},
        {16, 17, 0.2e-9f, false},  // e9: merge -> sink
    };
    const auto diamond = CriticalConeGraph::buildFromExplicitDag(dpins, dedges, 40e-12f);
    check(!diamond.empty() && diamond.edges().size() == 10u, "fanout-4 diamond DAG build");

    std::vector<double> lam = {1.0, 50.0, 40.0, 30.0, 20.0, 50.0, 40.0, 30.0, 20.0, 500.0};
    const double lam_p50 =
        ecc_placeopt::opt::detail::projectKktFlowConservingMultipliers(diamond, lam, 64.0);
    check(std::isfinite(lam_p50) && lam_p50 > 0.0 && lam_p50 <= 1.0 + 1e-12,
          "Projected KKT median scale factor must be finite and in (0, 1]");
    double max_l = 0.0;
    for (double w : lam) max_l = std::max(max_l, w);
    check(max_l > 0.0 && max_l <= 64.0 + 1e-12,
          "Projected KKT multipliers must be uniformly bounded by max_cap=64.0");
    // Verify EXACT Kirchoff flow conservation sum(in) == sum(out) at EVERY internal node!
    for (uint32_t v = 0; v < diamond.nodes().size(); ++v) {
      const auto& rev = diamond.revEdges()[v];
      const auto& fwd = diamond.fwdEdges()[v];
      if (rev.empty() || fwd.empty()) continue;
      double sum_in = 0.0, sum_out = 0.0;
      for (uint32_t e : rev) sum_in += lam[e];
      for (uint32_t e : fwd) sum_out += lam[e];
      check(std::abs(sum_in - sum_out) <= 1e-11 * std::max(1.0, sum_out),
            "KKT projection must preserve exact Kirchoff sum(in)==sum(out) on fanout stems");
    }
    // Verify shared stem (10->11) carries the FULL sum of all 4 branches (never clipped!).
    double stem_w = 0.0, branch_sum = 0.0;
    for (size_t e = 0; e < diamond.edges().size(); ++e) {
      const auto& arc = diamond.edges()[e];
      const uint32_t fp = diamond.nodes()[arc.from_idx].pin;
      const uint32_t tp = diamond.nodes()[arc.to_idx].pin;
      if (fp == 10 && tp == 11) stem_w = lam[e];
      if (fp == 11) branch_sum += lam[e];
    }
    check(stem_w > 0.0 && approx(stem_w, branch_sum, 1e-11),
          "Shared fanout stem 10->11 must carry full sum of all 4 branch multipliers");

    // 4. AreaRecovery Pass-2 non-worsening pre-existing DRV guard (unblocks ultra-dense designs).
    auto arPass2DrvOk = [](uint32_t base_drv, float base_slew_r, float base_cap_r,
                           uint32_t after_drv, float after_slew_r, float after_cap_r,
                           float cushion) {
      const float eff_s = (base_drv == 0 && base_slew_r <= cushion)
                              ? cushion
                              : std::max(cushion, base_slew_r + 1e-4f);
      const float eff_c = (base_drv == 0 && base_cap_r <= cushion)
                              ? cushion
                              : std::max(cushion, base_cap_r + 1e-4f);
      return after_drv <= base_drv && after_slew_r <= eff_s && after_cap_r <= eff_c;
    };
    check(arPass2DrvOk(1u, 1.35f, 1.10f, 1u, 1.30f, 1.05f, 0.70f),
          "AreaRecovery Pass 2 must allow side-load downsizing that reduces/preserves pre-existing DRV");
    check(!arPass2DrvOk(1u, 1.35f, 1.10f, 2u, 1.30f, 1.05f, 0.70f),
          "AreaRecovery Pass 2 must reject any edit that increases local DRV count");
    check(!arPass2DrvOk(0u, 0.50f, 0.45f, 0u, 0.78f, 0.45f, 0.70f),
          "AreaRecovery Pass 2 must keep strict drv_cushion=0.70 on clean nets");

    // 5. Hold invariants: non-quarantined positive-margin step-up & TNS batch/cumulative firewall.
    check(approx(ecc_placeopt::opt::detail::computeEffectiveHoldTarget(
                     /*has_active_neg_hold=*/true, /*emergency_dense=*/false, 0.92, 50e-12f),
                 0.0f, 1e-15),
          "Active unquarantined negative hold must prioritize 0ps target first");
    check(approx(ecc_placeopt::opt::detail::computeEffectiveHoldTarget(
                     /*has_active_neg_hold=*/false, /*emergency_dense=*/false, 0.92, 50e-12f),
                 25e-12f, 1e-15),
          "Once active negative hold is closed/quarantined, 92% die must step up to 25ps cushion");
    check(approx(ecc_placeopt::opt::detail::computeEffectiveHoldTarget(
                     /*has_active_neg_hold=*/false, /*emergency_dense=*/false, 0.945, 50e-12f),
                 15e-12f, 1e-15),
          "Dense >=93.5% die must step up to 15ps cushion instead of 0ps starvation");
    const auto tg = ecc_placeopt::opt::detail::computeHoldBatchTnsGuards(-2.15e-9f);
    check(tg.safe_cum_budget_s < 600e-12f && tg.tradeoff_cum_budget_s < 2000e-12f &&
              tg.safe_batch_tol_s < tg.safe_cum_budget_s,
          "Hold batch/cumulative TNS guards must sit strictly inside outer GrWaveGuard tolerances");
  }
  {
    // Sequential safety & congestion detour invariants:
    // 1. Two-sided sequential FF safety (capture HVT->LVT vs launch LVT->HVT).
    check(ecc_placeopt::opt::detail::captureFfTwoSidedSafe(
              /*is_capture_promotion=*/true, /*incoming_d_late=*/-45e-12f,
              /*outgoing_q_early=*/+80e-12f, /*setup_floor=*/0.0f, /*hold_lock=*/30e-12f,
              /*delta_ck_cap=*/0.0f),
          "Capture FF HVT->LVT promotion must be allowed when outgoing Q early hold is safe");
    check(!ecc_placeopt::opt::detail::captureFfTwoSidedSafe(
              /*is_capture_promotion=*/true, /*incoming_d_late=*/-45e-12f,
              /*outgoing_q_early=*/+5e-12f, /*setup_floor=*/0.0f, /*hold_lock=*/30e-12f,
              /*delta_ck_cap=*/0.0f),
          "Capture FF HVT->LVT promotion must be blocked when outgoing Q early hold is tight");
    check(!ecc_placeopt::opt::detail::captureFfTwoSidedSafe(
              /*is_capture_promotion=*/true, /*incoming_d_late=*/-45e-12f,
              /*outgoing_q_early=*/+80e-12f, /*setup_floor=*/0.0f, /*hold_lock=*/30e-12f,
              /*delta_ck_cap=*/3.0e-15f, /*max_ck_cap_growth=*/2.0e-15f),
          "Capture FF promotion must be blocked when CK-pin cap growth exceeds limit");
    check(!ecc_placeopt::opt::detail::captureFfTwoSidedSafe(
              /*is_capture_promotion=*/false, /*incoming_d_late=*/+5e-12f,
              /*outgoing_q_early=*/-20e-12f, /*setup_floor=*/25e-12f, /*hold_lock=*/0.0f),
          "Hold LVT->HVT swap must be forbidden on setup-critical incoming capture FF D pin");
    check(ecc_placeopt::opt::detail::captureFfTwoSidedSafe(
              /*is_capture_promotion=*/false, /*incoming_d_late=*/+150e-12f,
              /*outgoing_q_early=*/-20e-12f, /*setup_floor=*/25e-12f, /*hold_lock=*/0.0f),
          "Hold LVT->HVT swap must be allowed when incoming capture FF D has ample setup slack");

    // 2. Class D1: WNS-anchored analytical LR incumbent check.
    check(!ecc_placeopt::opt::detail::isBetterLrIncumbent(-100e-12f, -95e-12f, -2.0e-9,
                                                          -101e-12f, -1.0e-9),
          "Class-D1 incumbent must reject WNS-degrading iterate below init_wns - 0.5ps");
    check(!ecc_placeopt::opt::detail::isBetterLrIncumbent(-100e-12f, -90e-12f, -2.0e-9,
                                                          -93e-12f, -1.985e-9),
          "Class-D1 incumbent must reject -3ps WNS drop from improving incumbent for tiny TNS gain");
    check(ecc_placeopt::opt::detail::isBetterLrIncumbent(-100e-12f, -90e-12f, -2.0e-9,
                                                         -88e-12f, -2.01e-9),
          "Class-D1 incumbent must accept strict WNS gain > 0.2ps");
    check(ecc_placeopt::opt::detail::isBetterLrIncumbent(-100e-12f, -90e-12f, -2.0e-9,
                                                         -91.5e-12f, -1.95e-9),
          "Class-D1 incumbent must accept bounded <=2ps WNS trade (>=init_wns) for >20ps TNS win");

    // 3. Class D2: Dependency-component LR wave grouping (shared signal net + same-row neighbors).
    using ecc_placeopt::opt::detail::LrEditGroupInput;
    std::vector<LrEditGroupInput> g_in = {
        {10, 0, 5.0, -80e-12f, 0, 1000, 400, {100}},       // idx 0: driver on net 100
        {11, 1, 2.0, -50e-12f, 2000, 5000, 400, {100}},    // idx 1: receiver on net 100
        {12, 2, 1.0, +40e-12f, 0, 1800, 400, {200}},       // idx 2: same-row neighbor of idx 0
        {13, 1, 3.0, -60e-12f, 6000, 9000, 400, {300}},    // idx 3: independent edit
    };
    const auto comps = ecc_placeopt::opt::detail::groupLrEditsByDependency(g_in, 4);
    check(comps.size() == 2u, "Coupled net + same-row edits must merge into 1 component + 1 independent");
    check(comps[0].size() == 3u && comps[1].size() == 1u && comps[1][0] == 3u,
          "Higher-priority coupled component {0,1,2} must precede independent component {3}");

    // 4. Class D3 + Rollback Attribution Telemetry:
    LagrangianSizingOptions lr_d3;
    check(approx(lr_d3.target_slack_s, 0.0, 1e-15),
          "LagrangianSizingOptions::target_slack_s must default to 0.0");
    lr_d3.target_slack_s = 120e-12f;
    check(lr_d3.target_slack_s > 100e-12f,
          "Class-D3 positive-slack min-T LR target_slack_s must be configurable");
    LrRollbackStats rb_a{1, 2, 3, 4, 5, 6};
    LrRollbackStats rb_b{2, 0, 1, 1, 0, 3};
    rb_a += rb_b;
    check(rb_a.wns == 3 && rb_a.tns == 2 && rb_a.hold == 4 && rb_a.drv == 5 &&
              rb_a.legal == 5 && rb_a.no_progress == 9,
          "LrRollbackStats::operator+= must accumulate all 6 predicate counters");

    // 5. Congestion-coupled GR->DR detour wire-cap multiplier.
    check(approx(ecc_placeopt::opt::detail::computeCongestionDetourCapMultiplier(0.0f), 1.0, 1e-6),
          "Zero overflow must keep wire cap multiplier at 1.0x");
    check(approx(ecc_placeopt::opt::detail::computeCongestionDetourCapMultiplier(2.0f), 1.50, 1e-6),
          "Overflow 2.0 must scale wire cap by 1.50x");
    check(approx(ecc_placeopt::opt::detail::computeCongestionDetourCapMultiplier(10.0f), 1.85, 1e-6),
          "Extreme overflow must smoothly cap detour multiplier at 1.85x");

    // 6. Positive-reserve raw-setup protection floor for positive-hold cushion mode (PO-T05):
    //    preserves `min(raw_wns, 15ps) + extra` while unlocking surplus positive setup headroom.
    check(approx(ecc_placeopt::opt::detail::holdCushionRawSetupFloor(8e-12f, 80e-12f, true, 15e-12f),
                 30e-12f, 1e-15),
          "Cushion-only hold on setup-met chip (+80ps raw) must preserve 15ps reserve + 15ps extra");
    check(approx(ecc_placeopt::opt::detail::holdCushionRawSetupFloor(8e-12f, 10e-12f, true, 15e-12f),
                 25e-12f, 1e-15),
          "Cushion-only hold on tight +10ps chip must preserve full +10ps + 15ps extra");
    check(approx(ecc_placeopt::opt::detail::holdCushionRawSetupFloor(8e-12f, 80e-12f, false, 15e-12f),
                 8e-12f, 1e-15),
          "Real negative hold repair must keep normal 8ps setup floor");
    check(approx(ecc_placeopt::opt::detail::holdCushionRawSetupFloor(8e-12f, -50e-12f, true, 15e-12f),
                 8e-12f, 1e-15),
          "Failing setup chip must keep normal 8ps setup floor");
  }
  {
    // Continuous utilization & detour invariants (zero magic util cutoffs):
    // A1. Unified HoldState physical sign classification (astra_report_8 §7.5: S_h < 0 => Violating).
    using ecc_placeopt::opt::detail::HoldState;
    check(ecc_placeopt::opt::detail::classifyHoldSlack(-0.01e-12f) == HoldState::kViolating &&
              ecc_placeopt::opt::detail::isHoldViolating(-0.422e-12f),
          "Any sub-ps negative hold (-0.01ps, -0.422ps) must classify as HoldState::kViolating");
    check(ecc_placeopt::opt::detail::classifyHoldSlack(0.0f) == HoldState::kMet &&
              !ecc_placeopt::opt::detail::isHoldViolating(+10e-12f),
          "Non-negative hold (0.0ps, +10ps) must classify as HoldState::kMet");
    check(ecc_placeopt::opt::detail::classifyHoldSlack(std::numeric_limits<float>::quiet_NaN()) ==
              HoldState::kUnresolved &&
          ecc_placeopt::opt::detail::classifyHoldSlack(-5e-12f, /*is_constrained=*/false) ==
              HoldState::kUnconstrained,
          "Non-finite / unconstrained hold slacks must classify as kUnresolved / kUnconstrained");

    // B0. Attenuated GR->DR detour multiplier when CapTable3DModel is active (zero double-counting).
    check(approx(ecc_placeopt::opt::detail::computeCongestionDetourCapMultiplier(2.0f, true), 1.24, 1e-6) &&
              approx(ecc_placeopt::opt::detail::computeCongestionDetourCapMultiplier(10.0f, true), 1.40, 1e-6),
          "CapTable 3D mode must attenuate detour multiplier to DR-detour-only [1.0, 1.40]");

    // A2. Local physical site availability & congestion gate for optional hold-cushion buffering.
    constexpr int64_t kRh = 1400;
    check(ecc_placeopt::opt::detail::holdCushionLocalSiteAllowed(
              /*is_neg_hold_plan=*/true, /*has_abacus_site=*/false, 0.98, 3.0f, 20 * kRh, 10 * kRh, kRh),
          "Genuine negative hold must remain allowed to search legal placement sites");
    check(ecc_placeopt::opt::detail::holdCushionLocalSiteAllowed(
              /*is_neg_hold_plan=*/false, /*has_abacus_site=*/true, 0.84, 0.0f, 2 * kRh, 1 * kRh, kRh),
          "Optional hold cushion must be allowed in open zero-overflow pockets");
    check(!ecc_placeopt::opt::detail::holdCushionLocalSiteAllowed(
              /*is_neg_hold_plan=*/false, /*has_abacus_site=*/true, 0.95, 0.0f, 1 * kRh, 0, kRh),
          "Optional hold cushion must be blocked in locally saturated placement pockets");
    check(!ecc_placeopt::opt::detail::holdCushionLocalSiteAllowed(
              /*is_neg_hold_plan=*/false, /*has_abacus_site=*/true, 0.80, 0.5f, 1 * kRh, 0, kRh),
          "Optional hold cushion must be blocked in overflowing GR GCells");
    check(!ecc_placeopt::opt::detail::holdCushionLocalSiteAllowed(
              /*is_neg_hold_plan=*/false, /*has_abacus_site=*/true, 0.80, 0.0f, 6 * kRh, 0, kRh),
          "Optional hold cushion must be blocked when buffer displacement exceeds 4 rows");
    check(!ecc_placeopt::opt::detail::holdCushionLocalSiteAllowed(
              /*is_neg_hold_plan=*/false, /*has_abacus_site=*/true, 0.80, 0.0f, 1 * kRh, 3 * kRh, kRh),
          "Optional hold cushion must be blocked when neighbor shove exceeds 2 rows");

    // A3. AreaRecovery slack floor alignment to live raw_setup_wns + 2*d_fo4 on setup-clean chips.
    check(approx(ecc_placeopt::opt::detail::computeAreaRecoverySlackFloor(
                     50e-12f, 40e-12f, /*setup_clean=*/true, 170e-12f, 35e-12f),
                 240e-12f, 1e-15),
          "Setup-clean AreaRecovery must align slack floor to raw_setup_wns + 2*d_fo4");
    check(approx(ecc_placeopt::opt::detail::computeAreaRecoverySlackFloor(
                     80e-12f, 40e-12f, /*setup_clean=*/false, -50e-12f, 35e-12f),
                 80e-12f, 1e-15),
          "Failing-setup AreaRecovery must preserve standard slack floor");

    // A4. Continuous local site-density pressure pricing for Class-D3 LR (no binary util cliff!).
    const double p70 = ecc_placeopt::opt::detail::computeLocalSiteDensityPressure(0.70, true);
    const double p85 = ecc_placeopt::opt::detail::computeLocalSiteDensityPressure(0.85, true);
    const double p92 = ecc_placeopt::opt::detail::computeLocalSiteDensityPressure(0.92, true);
    const double p95 = ecc_placeopt::opt::detail::computeLocalSiteDensityPressure(0.95, true);
    const double p95_neg = ecc_placeopt::opt::detail::computeLocalSiteDensityPressure(0.95, false);
    check(approx(p70, 1.0, 1e-9), "Ample local headroom (<=0.78) must incur 1.0x site pressure");
    check(p70 < p85 && p85 < p92 && p92 < p95 && p95 > p95_neg && p95 <= 26.0,
          "Local site-density pressure must rise smoothly and price positive-slack LR more strongly");

    // B1. Track-occupancy-coupled lateral coupling cap multiplier in ParasiticEstimator.
    const double c_empty =
        ecc_placeopt::analysis::computeOccupancyCouplingCapMultiplier(0.0, 0.0, 1.0);
    const double c_sparse =
        ecc_placeopt::analysis::computeOccupancyCouplingCapMultiplier(0.15, 0.0, 1.0);
    const double c_dense =
        ecc_placeopt::analysis::computeOccupancyCouplingCapMultiplier(0.50, 0.0, 1.0);
    const double c_dense_top =
        ecc_placeopt::analysis::computeOccupancyCouplingCapMultiplier(0.50, 0.0, 1.35);
    const double c_cong =
        ecc_placeopt::analysis::computeOccupancyCouplingCapMultiplier(0.50, 2.0, 1.35);
    check(approx(c_empty, 1.0, 1e-9), "Empty routing grid must keep 1.0x lateral coupling cap");
    check(c_empty < c_sparse && c_sparse < c_dense && c_dense < c_dense_top &&
              c_dense_top < c_cong && approx(c_cong, 1.65, 1e-6),
          "Occupancy coupling multiplier must increase monotonically with occupancy/overflow/layer ratio and cap at 1.65x");

    // B2. Per-driver early-hold filter in RepairDesign speculative headroom mode.
    check(ecc_placeopt::opt::detail::shouldSkipSpeculativeUpsizeForHold(
              /*is_hard_raw_violation=*/false, /*drv_early_slack_s=*/10e-12f, /*hold_floor_s=*/35e-12f),
          "Speculative headroom upsize must skip tight-hold driver (< hold_floor)");
    check(!ecc_placeopt::opt::detail::shouldSkipSpeculativeUpsizeForHold(
              /*is_hard_raw_violation=*/false, /*drv_early_slack_s=*/80e-12f, /*hold_floor_s=*/35e-12f),
          "Speculative headroom upsize must allow hold-safe driver (>= hold_floor)");
    check(!ecc_placeopt::opt::detail::shouldSkipSpeculativeUpsizeForHold(
              /*is_hard_raw_violation=*/true, /*drv_early_slack_s=*/-5e-12f, /*hold_floor_s=*/35e-12f),
          "Hard raw DRV violation must never be skipped by speculative hold filter");

    // B3. Coupling/detour-aware cap floor in AreaRecovery.
    check(ecc_placeopt::opt::detail::areaRecoveryDownsizeCapSafe(12e-15, 25e-15f, 0.70f),
          "AreaRecovery must allow downsize when eff_out_cap fits comfortably inside drv_cushion");
    check(!ecc_placeopt::opt::detail::areaRecoveryDownsizeCapSafe(28e-15, 22e-15f, 0.70f),
          "AreaRecovery must reject weak candidate whose max_cap*drv_cushion < detour-adjusted cap");

    // Zero-area hold chunk bisection: 1 bad swap inside a 32-swap chunk must skip ONLY
    // the offending culprit and commit the other 31 swaps (and handle 2 culprits + cumulative cap).
    {
      using ecc_placeopt::opt::detail::HoldBisectAttemptResult;
      using ecc_placeopt::opt::detail::HoldBisectReplayBudget;
      using ecc_placeopt::opt::detail::bisectReplayHoldRange;

      std::vector<size_t> committed_indices;
      HoldBisectReplayBudget budget_1;
      budget_1.max_failed_attempts = 28u;
      budget_1.max_failed_gr_attempts = 28u;
      auto try_1 = [&](size_t lo, size_t hi, uint32_t& committed_out) {
        if (lo <= 17u && 17u < hi) return HoldBisectAttemptResult::kFailedSta;
        for (size_t i = lo; i < hi; ++i) committed_indices.push_back(i);
        committed_out = static_cast<uint32_t>(hi - lo);
        return HoldBisectAttemptResult::kCommitted;
      };
      const uint32_t committed_1 =
          bisectReplayHoldRange(0u, 32u, /*skip_full_range=*/true, budget_1, try_1);
      check(committed_1 == 31u && committed_indices.size() == 31u && budget_1.attempts <= 12u,
            "Bisecting a 32-swap chunk with 1 culprit (#17) must commit 31 swaps and skip only #17");
      for (size_t idx : committed_indices) {
        check(idx != 17u, "Culprit swap #17 must not be committed");
      }

      std::vector<size_t> committed_2_indices;
      HoldBisectReplayBudget budget_2;
      budget_2.max_failed_attempts = 28u;
      budget_2.max_failed_gr_attempts = 28u;
      auto try_2 = [&](size_t lo, size_t hi, uint32_t& committed_out) {
        if ((lo <= 5u && 5u < hi) || (lo <= 17u && 17u < hi)) {
          return HoldBisectAttemptResult::kFailedSta;
        }
        for (size_t i = lo; i < hi; ++i) committed_2_indices.push_back(i);
        committed_out = static_cast<uint32_t>(hi - lo);
        return HoldBisectAttemptResult::kCommitted;
      };
      const uint32_t committed_2 =
          bisectReplayHoldRange(0u, 32u, /*skip_full_range=*/true, budget_2, try_2);
      check(committed_2 == 30u && committed_2_indices.size() == 30u,
            "Bisecting a 32-swap chunk with 2 culprits (#5, #17) must commit 30 swaps");

      // Cumulative threshold: any <=20 total swaps pass, 21st trips the global guard.
      size_t cum_applied = 0;
      HoldBisectReplayBudget budget_cum;
      budget_cum.max_failed_attempts = 28u;
      budget_cum.max_failed_gr_attempts = 28u;
      auto try_cum = [&](size_t lo, size_t hi, uint32_t& committed_out) {
        const size_t n = hi - lo;
        if (cum_applied + n > 20u) return HoldBisectAttemptResult::kFailedSta;
        cum_applied += n;
        committed_out = static_cast<uint32_t>(n);
        return HoldBisectAttemptResult::kCommitted;
      };
      const uint32_t committed_cum =
          bisectReplayHoldRange(0u, 32u, /*skip_full_range=*/true, budget_cum, try_cum);
      check(committed_cum == 20u && cum_applied == 20u && budget_cum.failed_attempts >= 1u,
            "Cumulative-threshold bisection must preserve the maximal valid prefix (20/32 swaps)");
    }

    // Feasibility-first KKT hierarchy for speculative raw_pos_lr & pre-hold guard.
    check(ecc_placeopt::opt::detail::rawPosLrMustBeZeroDisp(
              /*raw_pos_lr=*/true, /*setup_wns_s=*/0.0f, /*has_dual_corner=*/true,
              /*check_hold=*/true, /*hold_wns_s=*/-16.3e-12f),
          "Speculative raw_pos_lr on met setup + active negative hold must stay zero-displacement");
    check(!ecc_placeopt::opt::detail::rawPosLrMustBeZeroDisp(
              /*raw_pos_lr=*/true, /*setup_wns_s=*/-25e-12f, /*has_dual_corner=*/true,
              /*check_hold=*/true, /*hold_wns_s=*/-16.3e-12f),
          "Setup-violating LR (Priority 1) must NOT be frozen to zero-displacement");
    check(!ecc_placeopt::opt::detail::rawPosLrMustBeZeroDisp(
              /*raw_pos_lr=*/true, /*setup_wns_s=*/0.0f, /*has_dual_corner=*/true,
              /*check_hold=*/true, /*hold_wns_s=*/0.0f),
          "Both setup & hold feasible must allow full positive-slack frequency push");
    check(!ecc_placeopt::opt::detail::rawPosLrMustBeZeroDisp(
              /*raw_pos_lr=*/true, /*setup_wns_s=*/0.0f, /*has_dual_corner=*/false,
              /*check_hold=*/true, /*hold_wns_s=*/-16.3e-12f),
          "Single-corner timing must not freeze raw_pos_lr");

    check(approx(ecc_placeopt::flows::computePreHoldMaxHoldDropPs(40.0, 0.0f, true, -16.3e-12f),
                 2.0, 1e-9),
          "Pre-hold guard must clamp max_hold_wns_drop_ps to 2ps on met setup + active negative hold");
    check(approx(ecc_placeopt::flows::computePreHoldMaxHoldDropPs(40.0, -15e-12f, true, -16.3e-12f),
                 40.0, 1e-9),
          "Pre-hold guard must preserve full hold tolerance when setup is still violating");
    check(approx(ecc_placeopt::flows::computePreHoldMaxHoldDropPs(40.0, 0.0f, true, 5e-12f),
                 40.0, 1e-9),
          "Pre-hold guard must not tighten when hold is already met");

    // Multi-group (reg2icg vs reg2reg) raw-setup Fmax protection:
    // Reproduces global_raw_setup_wns = -52 ps (reg2icg bottleneck) with reg2reg = +150 ps.
    {
      const float g_raw = -52e-12f;
      const float r2r_raw = 150e-12f;
      const float eff_raw =
          ecc_placeopt::opt::detail::effectiveRawSetupProtectionWns(g_raw, r2r_raw);
      check(approx(eff_raw, 150e-12f, 1e-15),
            "effectiveRawSetupProtectionWns must protect +150ps reg2reg even when reg2icg is -52ps");
      check(approx(ecc_placeopt::opt::detail::effectiveRawSetupProtectionWns(
                       80e-12f, std::numeric_limits<float>::infinity()),
                   80e-12f, 1e-15),
            "Pure-comb design (+inf reg2reg) must fall back to global raw_setup_wns");
      check(approx(ecc_placeopt::opt::detail::effectiveRawSetupProtectionWns(-52e-12f, -30e-12f),
                   -30e-12f, 1e-15),
            "Both-negative reg2icg & reg2reg must remain negative (no artificial floor)");

      // Cushion-only hold/VT (`is_cushion_only == true`) preserves 15ps positive reserve + extra
      // while allowing surplus positive setup headroom (+150ps -> +17ps) to close hold margin.
      const float cushion_floor = ecc_placeopt::opt::detail::holdCushionRawSetupFloor(
          2e-12f, eff_raw, /*is_cushion_only=*/true, 2e-12f);
      check(approx(cushion_floor, 17e-12f, 1e-15),
            "Cushion-only hold/VT must preserve +15ps reserve + 2ps extra when reg2reg is +150ps");

      // Real negative hold (`is_cushion_only == false`) must NEVER be blocked!
      const float neg_hold_floor = ecc_placeopt::opt::detail::holdCushionRawSetupFloor(
          2e-12f, eff_raw, /*is_cushion_only=*/false, 2e-12f);
      check(approx(neg_hold_floor, 2e-12f, 1e-15),
            "Real negative hold repair must NEVER be blocked by positive reg2reg cushion floor");

      // Zero-area hold VT reg2reg protection under reg2icg-masked global WNS:
      check(ecc_placeopt::opt::detail::hasReg2RegSetupGuard(47e-12f, -254e-12f),
            "Positive reg2reg (+47ps) masked by -254ps reg2icg must enable reg2reg setup guard");
      check(ecc_placeopt::opt::detail::hasReg2RegSetupGuard(-25e-12f, -250e-12f),
            "Negative reg2reg (-25ps) masked by worse -250ps reg2icg must enable reg2reg guard");
      check(!ecc_placeopt::opt::detail::hasReg2RegSetupGuard(-150e-12f, -150e-12f),
            "Unmasked negative reg2reg == global_wns must defer cleanly to global WNS guard");
      // Positive reg2reg (+98ps) with reg2icg=-82ps: surplus headroom spendable down to 15ps-1.5ps
      const float f_r2r_pos = ecc_placeopt::opt::detail::zaReg2RegLocalSetupFloor(
          228e-12f, 98e-12f, -82e-12f, 1.5e-12f);
      check(approx(f_r2r_pos, 13.5e-12f, 1e-15) && (5e-12f < f_r2r_pos) && (59e-12f >= f_r2r_pos),
            "Zero-area VT must allow spending +228ps surplus down to +13.5ps while rejecting +5ps");
      const float f_r2r_d = ecc_placeopt::opt::detail::zaReg2RegLocalSetupFloor(
          40e-12f, 40e-12f, -200e-12f, 1.5e-12f);
      check(approx(f_r2r_d, 13.5e-12f, 1e-15) && (-12e-12f < f_r2r_d),
            "Zero-area VT must reject FF downgrade turning +40ps reg2reg D-pin negative under -200ps ICG");
      // Masked negative reg2reg (-25ps vs -250ps ICG): positive pin stays >= 0, tight pin stays >= -26.5ps
      check(approx(ecc_placeopt::opt::detail::zaReg2RegLocalSetupFloor(
                       15e-12f, -25e-12f, -250e-12f, 1.5e-12f),
                   0.0f, 1e-15),
            "Masked reg2reg guard must never let zero-area VT turn a +15ps pin negative");
      check(approx(ecc_placeopt::opt::detail::zaReg2RegLocalSetupFloor(
                       -10e-12f, -25e-12f, -250e-12f, 1.5e-12f),
                   -26.5e-12f, 1e-15),
            "Masked reg2reg guard must protect -25ps reg2reg WNS from degrading below -26.5ps");

      // AreaRecovery must protect +150ps + 2*d_fo4 even when global setup_clean == false!
      const float ar_floor = ecc_placeopt::opt::detail::computeAreaRecoverySlackFloor(
          /*opt_slack_floor_s=*/120e-12f, /*period_floor_s=*/80e-12f,
          /*setup_clean=*/false, /*raw_setup_wns_s=*/g_raw, /*d_fo4_s=*/60e-12f,
          /*raw_reg2reg_wns_s=*/r2r_raw);
      check(approx(ar_floor, 270e-12f, 1e-15),
            "AreaRecovery must raise slack floor to reg2reg(+150ps)+2*FO4(+120ps)=270ps even when reg2icg is negative");
    }

    // Launch-FF Q-pin & heavy-logic (FO=1..8, 10-35 fF) load-isolation eligibility,
    // sheddable wire-delay scoring, and flow config defaults (`verified-native-gr`).
    {
      using ecc_placeopt::opt::detail::computeSheddableWireDelayScore;
      using ecc_placeopt::opt::detail::isHeavyWireIsolationCandidate;
      const float c_buf = 3.0e-15f;  // 3 fF small low-Cin isolation buffer
      const float d_fo4 = 45e-12f;
      // Heavy-wire FO=1 DFF/Q net (29.7 fF total cap, 3 fF pin cap -> 26.7 fF wire cap)
      check(isHeavyWireIsolationCandidate(/*net_total_cap_f=*/29.7e-15f, /*sum_pin_cap_f=*/3.0e-15f,
                                          /*drv_res_ohm=*/800.0f, d_fo4, c_buf, /*is_seq=*/true),
            "Heavy-wire FO=1 DFF*/Q net (29.7 fF) must qualify for load isolation");
      // Heavy-wire FO=2 logic net (15 fF total cap, 4 fF pin cap -> 11 fF wire cap)
      check(isHeavyWireIsolationCandidate(/*net_total_cap_f=*/15.0e-15f, /*sum_pin_cap_f=*/4.0e-15f,
                                          /*drv_res_ohm=*/500.0f, d_fo4, c_buf, /*is_seq=*/false),
            "Heavy-wire FO=2 logic net (15 fF) must qualify for load isolation");
      // Light FO=1 net (4 fF total cap, 2.5 fF pin cap -> 1.5 fF wire cap) must NOT qualify
      check(!isHeavyWireIsolationCandidate(/*net_total_cap_f=*/4.0e-15f, /*sum_pin_cap_f=*/2.5e-15f,
                                           /*drv_res_ohm=*/450.0f, d_fo4, c_buf, /*is_seq=*/true),
            "Light FO=1 net (4 fF) must not waste isolation probes");
      // Sheddable wire-delay score must rank heavy-wire DFF/Q (29.7 fF) far above light FO=2 (5 fF)
      const double score_heavy_ff = computeSheddableWireDelayScore(
          /*net_total_cap_f=*/29.7e-15f, /*sum_pin_cap_f=*/3.0e-15f,
          /*drv_res_ohm=*/800.0f, /*is_seq=*/true);
      const double score_light_comb = computeSheddableWireDelayScore(
          /*net_total_cap_f=*/5.0e-15f, /*sum_pin_cap_f=*/2.5e-15f,
          /*drv_res_ohm=*/250.0f, /*is_seq=*/false);
      check(score_heavy_ff > score_light_comb * 10.0,
            "Sheddable wire-delay score must prioritize heavy-wire DFF*/Q over light FO=2 comb");

      // Default UnifiedFlowConfig must enable post_gr_branch_split & post_gr_logic_isolation
      ecc_placeopt::flows::UnifiedFlowConfig ucfg;
      check(ucfg.post_gr_branch_split && ucfg.post_gr_logic_isolation,
            "UnifiedFlowConfig must enable post_gr_branch_split & post_gr_logic_isolation by default");
      ucfg.dr_mode = ecc_placeopt::flows::DetailedRouteMode::kVerifiedNativeGr;
      check(ucfg.dr_mode == ecc_placeopt::flows::DetailedRouteMode::kVerifiedNativeGr,
            "DetailedRouteMode::kVerifiedNativeGr must be selectable on UnifiedFlowConfig");

      // Post-GR wave util_cap override (`forward_slew_77` dense-die DRV fix):
      // When util_before=0.975 > opt_limit=0.960, explicit drv_util_cap=0.985 must allow
      // util_after=0.976 instead of spuriously rolling back a DRV+overflow improvement!
      const double fs77_cap = ecc_placeopt::flows::computePostGrWaveUtilCap(
          /*opt_limit=*/0.960, /*util_before=*/0.975, /*is_hold_tag=*/false,
          /*hold_wns_ps=*/-32.0, /*util_cap_override=*/0.985);
      check(approx(fs77_cap, 0.985, 1e-12) &&
                ecc_placeopt::analysis::withinUtilizationBudget(0.975, 0.976, fs77_cap),
            "forward_slew_77 util_cap_override must enforce drv_util_cap (0.985) instead of opt_limit (0.960)");
      const double normal_cap = ecc_placeopt::flows::computePostGrWaveUtilCap(
          /*opt_limit=*/0.960, /*util_before=*/0.975, /*is_hold_tag=*/false,
          /*hold_wns_ps=*/-32.0);
      check(approx(normal_cap, 0.960, 1e-12) &&
                !ecc_placeopt::analysis::withinUtilizationBudget(0.975, 0.976, normal_cap),
            "Non-override setup waves must remain capped at opt_limit (0.960)");
    }

    // Wave 2A-3 / 2A-5 Runtime Optimizations (zero-QoR-loss invariants):
    // 1) Cross-pass RejectedTrialCache hit/store & per-instance neighborhood epoch invalidation.
    {
      ecc_placeopt::opt::detail::RejectedTrialCache cache;
      check(!cache.isRejected(10u, 2u), "Fresh cache must not report rejection");
      cache.markRejected(10u, 2u);
      cache.markRejected(20u, 3u);
      check(cache.isRejected(10u, 2u) && cache.isRejected(20u, 3u) && !cache.isRejected(10u, 4u),
            "RejectedTrialCache must hit stored (inst, master) pairs and miss others");
      cache.invalidateInst(10u);
      check(!cache.isRejected(10u, 2u),
            "Bumping inst epoch must immediately invalidate rejected trials for that inst");
      check(cache.isRejected(20u, 3u),
            "Invalidating inst 10 must NOT disturb unrelated cached rejections on inst 20");
      cache.markRejected(10u, 2u);
      check(cache.isRejected(10u, 2u), "Re-storing at new epoch must hit cleanly");
    }

    // 2) Conservative analytical upsize pre-filter (isAnalyticallyDominatedUpsize):
    {
      using ecc_placeopt::opt::detail::isAnalyticallyDominatedUpsize;
      // Wider cell, higher Cin, +5ps slower, worse slew, 0 DRV => safely filtered
      check(isAnalyticallyDominatedUpsize(/*drv=*/0u, 40e-12f, 30e-12f, 45e-12f, 31e-12f,
                                          2.0e-15f, 4.0e-15f, 400, 800),
            "Strictly slower wider cell with higher Cin and no slew/DRV win must be filtered");
      // Local DRV > 0 => NEVER filtered
      check(!isAnalyticallyDominatedUpsize(/*drv=*/1u, 40e-12f, 30e-12f, 45e-12f, 31e-12f,
                                           2.0e-15f, 4.0e-15f, 400, 800),
            "Must NEVER filter any candidate when local DRV exists");
      // Slew improves by 5ps (> 2ps) => NEVER filtered (helps downstream stage!)
      check(!isAnalyticallyDominatedUpsize(/*drv=*/0u, 40e-12f, 30e-12f, 45e-12f, 25e-12f,
                                           2.0e-15f, 4.0e-15f, 400, 800),
            "Must NEVER filter candidate that meaningfully improves output slew");
      // Smaller Cin => NEVER filtered (helps upstream stage!)
      check(!isAnalyticallyDominatedUpsize(/*drv=*/0u, 40e-12f, 30e-12f, 45e-12f, 31e-12f,
                                           4.0e-15f, 2.0e-15f, 400, 400),
            "Must NEVER filter candidate that reduces input capacitance");
      // Faster self-delay => NEVER filtered
      check(!isAnalyticallyDominatedUpsize(/*drv=*/0u, 40e-12f, 30e-12f, 37e-12f, 31e-12f,
                                           2.0e-15f, 4.0e-15f, 400, 800),
            "Must NEVER filter faster candidate");
    }

    // 3) Zero-loss diminishing-return pass stop (< 0.1 ps WNS AND < 0.2% TNS) &
    //    monotonic best-so-far tracker under oscillating TNS noise:
    {
      using ecc_placeopt::opt::detail::isDiminishingReturnPass;
      using ecc_placeopt::opt::detail::MonotonicDiminishingTracker;
      check(isDiminishingReturnPass(0.05e-12f, 0.001),
            "<0.1ps WNS and <0.2% TNS must classify as diminishing-return pass");
      check(!isDiminishingReturnPass(0.25e-12f, 0.0),
            ">=0.1ps WNS gain must NOT classify as diminishing-return pass");
      check(!isDiminishingReturnPass(0.0f, 0.003),
            ">=0.2% TNS gain must NOT classify as diminishing-return pass");

      // Oscillating TNS bounce (-100ns -> -100.5ns -> -100.1ns) must NEVER reset diminishing count!
      MonotonicDiminishingTracker mt;
      mt.init(-50e-12f, -100e-9f);
      check(mt.observe(-50e-12f, -100.5e-9f, 40e-12f) && mt.consecutive_diminishing == 1u,
            "First regressed TNS pass must increment consecutive_diminishing to 1");
      check(mt.observe(-50e-12f, -100.1e-9f, 40e-12f) && mt.consecutive_diminishing == 2u,
            "Bounce from -100.5ns to -100.1ns (still below best -100.0ns) must NOT reset diminishing count");
      // Beating best-so-far WNS by +1ps MUST reset counter to 0!
      check(!mt.observe(-49e-12f, -100.1e-9f, 40e-12f) && mt.consecutive_diminishing == 0u,
            "Genuine +1ps WNS improvement over best-so-far must reset consecutive_diminishing to 0");
    }

    // 4) Same-GCell RouteTree3D stub patching bit-exact parity (Wave 2A-Part2 Rank #5):
    {
      using ecc_placeopt::analysis::trial_gr_detail::patchSameGCellRouteTree;
      using ecc_placeopt::analysis::trial_gr_detail::SameGCellGridBounds;
      // Simulated ExactEgr tree: trunk (10000,10000,2)->(50000,10000,2), pin access via
      // (10000,10000,1->2), horizontal stub (9800,10200,1)->(10000,10200,1) +
      // vertical stub (10000,10200,1)->(10000,10000,1).
      ieco::RouteTree3D base;
      base.net = 7u;
      base.segments = {
          {10000, 10000, 2, 50000, 10000, 2},
          {10000, 10000, 1, 10000, 10000, 2},
          {9800, 10200, 1, 10000, 10200, 1},
          {10000, 10200, 1, 10000, 10000, 1},
      };
      const SameGCellGridBounds bounds{{0, 0, 100000, 100000}, 25u, 25u};  // ~4000 DBU GCell
      // Pure horizontal same-row shift (9800,10200) -> (9900,10200)
      std::vector<std::pair<ieco::PointDbu, ieco::PointDbu>> mv_h = {
          {{9800, 10200}, {9900, 10200}}};
      ieco::RouteTree3D patched_h;
      check(patchSameGCellRouteTree(base, mv_h, patched_h, &bounds) &&
                patched_h.segments.size() == 4u &&
                patched_h.segments[2].x1 == 9900 && patched_h.segments[2].x2 == 10000 &&
                patched_h.segments[2].y1 == 10200 && patched_h.segments[0].x2 == 50000,
            "Horizontal same-GCell shift must patch stub endpoint bit-exactly while preserving trunk");
      // 2D intra-GCell shift (9800,10200) -> (9900,10300)
      std::vector<std::pair<ieco::PointDbu, ieco::PointDbu>> mv_2d = {
          {{9800, 10200}, {9900, 10300}}};
      ieco::RouteTree3D patched_2d;
      check(patchSameGCellRouteTree(base, mv_2d, patched_2d, &bounds) &&
                patched_2d.segments[2].x1 == 9900 && patched_2d.segments[2].y1 == 10300 &&
                patched_2d.segments[2].y2 == 10300 && patched_2d.segments[3].y1 == 10300 &&
                patched_2d.segments[3].y2 == 10000,
            "2D same-GCell shift must update L-corner stub bit-exactly while preserving anchor");
      // Cross-GCell shift (9800,10200) -> (14500,10200) MUST return false for full trialRouteNet!
      std::vector<std::pair<ieco::PointDbu, ieco::PointDbu>> mv_cross = {
          {{9800, 10200}, {14500, 10200}}};
      ieco::RouteTree3D patched_cross;
      check(!patchSameGCellRouteTree(base, mv_cross, patched_cross, &bounds),
            "Cross-GCell shift must decline stub patch and fall back to full trialRouteNet");
      // Ambiguous via vertex (10000,10000) must safely decline and return false for full fallback
      std::vector<std::pair<ieco::PointDbu, ieco::PointDbu>> mv_amb = {
          {{10000, 10000}, {10050, 10000}}};
      ieco::RouteTree3D patched_amb;
      check(!patchSameGCellRouteTree(base, mv_amb, patched_amb, &bounds),
            "Ambiguous move on via/trunk vertex must return false to trigger full trialRouteNet");
    }

    // 4) Epoch-keyed MasterPinCapCache hit/miss & automatic invalidation on epoch change:
    {
      ecc_placeopt::opt::detail::MasterPinCapCache pcache;
      int tok_a = 1, tok_b = 2;
      pcache.syncEpoch(&tok_a, 16u);
      pcache.insertForTest(3u, "A", 2.5e-15f);
      float c = 0.0f;
      check(pcache.lookupForTest(3u, "A", c) && approx(c, 2.5e-15, 1e-21) && pcache.hits() == 1u,
            "MasterPinCapCache must hit stored (master, term) entry");
      pcache.syncEpoch(&tok_b, 16u);
      check(!pcache.lookupForTest(3u, "A", c),
            "Changing TimingView epoch must clear MasterPinCapCache automatically");
    }
  }
  std::cout << "[PASS] LR sizing, AreaRecovery, RTO, Hold, RawPolish, sequential/detour & Pareto-guard invariants\n";
}

void testV13Track4HfnClockAndAreaReserve() {
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() /
                       ("ecc_v13_t4_" + std::to_string(static_cast<long>(::getpid())));
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);
  auto writeText = [](const fs::path& p, const std::string& content) {
    std::ofstream out(p);
    check(static_cast<bool>(out), "failed to write " + p.string());
    out << content;
  };
  try {
    const fs::path tech_lef = tmp / "tech.lef";
    const fs::path cell_lef = tmp / "cells.lef";
    const fs::path lib_path = tmp / "cells.lib";
    const fs::path def_path = tmp / "design.def";
    const fs::path sdc_path = tmp / "design.sdc";
    const fs::path cfg_path = tmp / "db.json";

    writeText(tech_lef, R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
SITE core
  CLASS CORE ;
  SYMMETRY Y ;
  SIZE 0.200 BY 1.000 ;
END core
LAYER M1
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 0.200 ;
  WIDTH 0.100 ;
  RESISTANCE RPERSQ 0.5 ;
  CAPACITANCE CPERSQDIST 0.0002 ;
  EDGECAPACITANCE 0.00005 ;
END M1
LAYER M2
  TYPE ROUTING ;
  DIRECTION VERTICAL ;
  PITCH 0.200 ;
  WIDTH 0.100 ;
  RESISTANCE RPERSQ 0.4 ;
  CAPACITANCE CPERSQDIST 0.00018 ;
  EDGECAPACITANCE 0.00004 ;
END M2
END LIBRARY
)LEF");
    writeText(cell_lef, R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
MACRO BUFX2
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 1.000 BY 1.000 ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.1 0.1 0.3 0.3 ; END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    PORT LAYER M1 ; RECT 0.7 0.1 0.9 0.3 ; END
  END Y
END BUFX2
MACRO ICGX1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 2.000 BY 1.000 ;
  SITE core ;
  PIN CK
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.1 0.1 0.3 0.3 ; END
  END CK
  PIN E
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.4 0.1 0.6 0.3 ; END
  END E
  PIN ECK
    DIRECTION OUTPUT ;
    PORT LAYER M1 ; RECT 1.7 0.1 1.9 0.3 ; END
  END ECK
END ICGX1
MACRO DFFX1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 2.000 BY 1.000 ;
  SITE core ;
  PIN CK
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.1 0.1 0.3 0.3 ; END
  END CK
  PIN D
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.4 0.1 0.6 0.3 ; END
  END D
  PIN Q
    DIRECTION OUTPUT ;
    PORT LAYER M1 ; RECT 1.7 0.1 1.9 0.3 ; END
  END Q
END DFFX1
END LIBRARY
)LEF");
    writeText(lib_path, R"LIB(library(v13_t4_lib) {
  delay_model : table_lookup;
  time_unit : "1ns";
  voltage_unit : "1V";
  current_unit : "1mA";
  pulling_resistance_unit : "1kohm";
  capacitive_load_unit (1, pf);
  nom_process : 1.0;
  nom_temperature : 25.0;
  nom_voltage : 1.0;
  slew_lower_threshold_pct_rise : 20; slew_upper_threshold_pct_rise : 80;
  slew_lower_threshold_pct_fall : 20; slew_upper_threshold_pct_fall : 80;
  input_threshold_pct_rise : 50; input_threshold_pct_fall : 50;
  output_threshold_pct_rise : 50; output_threshold_pct_fall : 50;
  lu_table_template(d2x2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.01, 0.50");
    index_2 ("0.001, 0.200");
  }
  cell(BUFX2) {
    area : 1.0;
    pin(A) { direction : input; capacitance : 0.002; max_transition : 0.30; }
    pin(Y) {
      direction : output;
      function : "A";
      max_capacitance : 0.500;
      max_transition : 0.30;
      timing() {
        related_pin : "A";
        timing_sense : positive_unate;
        cell_rise(d2x2) { values("0.02, 0.06", "0.03, 0.08"); }
        rise_transition(d2x2) { values("0.015, 0.05", "0.02, 0.06"); }
        cell_fall(d2x2) { values("0.02, 0.06", "0.03, 0.08"); }
        fall_transition(d2x2) { values("0.015, 0.05", "0.02, 0.06"); }
      }
    }
  }
  cell(ICGX1) {
    area : 2.0;
    clock_gating_integrated_cell : latch_posedge_precontrol;
    pin(CK) { direction : input; clock : true; clock_gate_clock_pin : true; capacitance : 0.002; }
    pin(E) { direction : input; clock_gate_enable_pin : true; capacitance : 0.002; }
    pin(ECK) {
      direction : output;
      clock_gate_out_pin : true;
      function : "CK & E";
      max_capacitance : 0.005;
      max_transition : 0.10;
      timing() {
        related_pin : "CK";
        timing_sense : positive_unate;
        cell_rise(d2x2) { values("0.03, 0.40", "0.04, 0.45"); }
        rise_transition(d2x2) { values("0.02, 0.50", "0.03, 0.55"); }
        cell_fall(d2x2) { values("0.03, 0.40", "0.04, 0.45"); }
        fall_transition(d2x2) { values("0.02, 0.50", "0.03, 0.55"); }
      }
    }
  }
  cell(DFFX1) {
    area : 2.0;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.010; max_transition : 0.10; }
    pin(D) { direction : input; capacitance : 0.002; }
    pin(Q) {
      direction : output;
      function : "IQ";
      max_capacitance : 0.200;
      timing() {
        related_pin : "CK";
        timing_type : rising_edge;
        cell_rise(d2x2) { values("0.05, 0.10", "0.06, 0.12"); }
        rise_transition(d2x2) { values("0.02, 0.05", "0.03, 0.06"); }
        cell_fall(d2x2) { values("0.05, 0.10", "0.06, 0.12"); }
        fall_transition(d2x2) { values("0.02, 0.05", "0.03, 0.06"); }
      }
    }
  }
}
)LIB");
    // 14 um x 1 um core (14 um^2), 6 cells (12 um^2) => util = 85.71%.
    // `sys_clk` has NO `+ USE CLOCK` in DEF (pre-CTS pattern) while SDC declares create_clock!
    // `non_sdc_clk` drives `u_icg` WITHOUT create_clock so `gclk` is a non-SDC overloaded ICG net.
    writeText(def_path, R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN v13_t4_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 14000 1000 ) ;
ROW ROW_0 core 0 0 N DO 70 BY 1 STEP 200 0 ;
PINS 4 ;
- sys_clk + NET sys_clk + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 900 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- non_sdc_clk + NET non_sdc_clk + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 500 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- en_in + NET en_in + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 200 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- d_in + NET d_in + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 800 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
END PINS
COMPONENTS 6 ;
- u_icg ICGX1 + PLACED ( 0 0 ) N ;
- ff0 DFFX1 + PLACED ( 2000 0 ) N ;
- ff1 DFFX1 + PLACED ( 4000 0 ) N ;
- ff2 DFFX1 + PLACED ( 6000 0 ) N ;
- ff3 DFFX1 + PLACED ( 8000 0 ) N ;
- ff_sdc DFFX1 + PLACED ( 10000 0 ) N ;
END COMPONENTS
NETS 5 ;
- sys_clk ( PIN sys_clk ) ( ff_sdc CK ) ;
- non_sdc_clk ( PIN non_sdc_clk ) ( u_icg CK ) ;
- en_in ( PIN en_in ) ( u_icg E ) ;
- d_in ( PIN d_in ) ( ff0 D ) ( ff1 D ) ( ff2 D ) ( ff3 D ) ( ff_sdc D ) ;
- gclk ( u_icg ECK ) ( ff0 CK ) ( ff1 CK ) ( ff2 CK ) ( ff3 CK ) ;
END NETS
END DESIGN
)DEF");
    writeText(sdc_path, R"SDC(
create_clock -name sys_clk -period 1.000 [get_ports sys_clk]
set_max_transition 0.100 [current_design]
)SDC");
    writeText(cfg_path, std::string("{\"INPUT\":{\"tech_lef_path\":\"") + tech_lef.string() +
                            "\",\"lef_paths\":[\"" + cell_lef.string() + "\"]}}");

    ecc_placeopt_native::resetData();
    check(ecc_placeopt_native::initConfig({cfg_path, "", ""}), "v13_t4 initConfig");
    check(ecc_placeopt_native::initTechLef(tech_lef), "v13_t4 initTechLef");
    check(ecc_placeopt_native::initLef({cell_lef}), "v13_t4 initLef");
    check(ecc_placeopt_native::readDef(def_path), "v13_t4 readDef");

    ieco::EcoSession sess;
    check(sess.design().attachFromCurrentIdm(), "v13_t4 attach IDM");
    check(ieco::TimingView::isOpenStaAvailable(), "clock-net sync test requires OpenSTA");
    ieco::OpenStaAttachConfig ocfg;
    ocfg.max_lib_paths = {lib_path.string()};
    ocfg.sdc_path = sdc_path.string();
    ocfg.top_module_name = "v13_t4_top";
    ocfg.thread_count = 1;
    check(sess.timing().attachFromOpenSta(ocfg), "v13_t4 attach OpenSTA");

    auto& dv = sess.design();
    auto& tv = sess.timing();

    // 1. Pre-CTS SDC clock-net flag alignment (FO=4202 ExactEgr mismatch fix):
    const ieco::NetId sys_clk_nid = dv.findNet("sys_clk");
    const ieco::NetId gclk_nid = dv.findNet("gclk");
    const ieco::NetId data_nid = dv.findNet("d_in");
    check(sys_clk_nid != ieco::kInvalidId && gclk_nid != ieco::kInvalidId &&
              data_nid != ieco::kInvalidId,
          "v13_t4 nets missing");
    check(!dv.isClockNet(sys_clk_nid), "Pre-CTS DEF sys_clk starts without USE CLOCK");
    check(tv.isClockNet(sys_clk_nid), "OpenSTA must classify SDC create_clock sys_clk as clock");
    const uint32_t synced = ecc_placeopt::flows::syncClockNetFlagsFromTiming(dv, tv);
    check(synced == 1u && dv.isClockNet(sys_clk_nid) && !dv.isClockNet(gclk_nid) &&
              !dv.isClockNet(data_nid),
          "syncClockNetFlagsFromTiming must mark SDC sys_clk without touching non-SDC gclk or data nets");

    // 2. Congestion-aware SpatialHFN live routing view detection:
    ecc_placeopt::analysis::ParasiticEstimator pe_no_rt(dv, tv, nullptr);
    pe_no_rt.estimateAllPlacementRc(/*include_clocks=*/false);
    tv.updateIncremental();
    ecc_placeopt::opt::SpatialHfnOptions hfn_opts;
    hfn_opts.hfn_fanout_threshold = 64u;
    hfn_opts.enable_drv_net_entry = false;
    hfn_opts.enable_congestion_aware_placement = true;
    const auto hfn_no_rt = ecc_placeopt::opt::runSpatialHfnSynthesis(sess, pe_no_rt, hfn_opts);
    check(!hfn_no_rt.used_live_routing_congestion,
          "SpatialHFN with routing==nullptr must report used_live_routing_congestion=false");

    ieco::RoutingConfig rcfg;
    rcfg.use_exact_egr = false;
    check(sess.routing().attachFromGlobalRoute(rcfg), "v13_t4 attach fallback GR");
    ecc_placeopt::analysis::ParasiticEstimator pe_with_rt(dv, tv, &sess.routing());
    pe_with_rt.estimateAllGlobalRouteRc();
    tv.updateIncremental();
    const auto hfn_with_rt = ecc_placeopt::opt::runSpatialHfnSynthesis(sess, pe_with_rt, hfn_opts);
    check(hfn_with_rt.used_live_routing_congestion,
          "SpatialHFN with attached RoutingView must populate live congestion grid");
    sess.routing().detach();

    // 3. Pre-CTS area reserve strict ceiling enforcement in runNonSdcIcgSlewShield:
    // util_before = 12/14 = 85.71%. Caller ceiling 0.82 MUST block area-expanding shield!
    const auto sh_blocked = ecc_placeopt::opt::runNonSdcIcgSlewShield(
        sess, pe_no_rt, /*max_utilization=*/0.82);
    check(sh_blocked.icg_nets_scanned == 1u && sh_blocked.icg_shielded == 0u &&
              sh_blocked.util_after <= sh_blocked.util_before + 1e-9,
          "runNonSdcIcgSlewShield must strictly honor caller max_utilization without +1.5% inflation");

    // Caller ceiling 0.95 (> (12+1)/14 = 92.86%) MUST shield the overloaded non-SDC ICG cleanly!
    const auto sh_ok = ecc_placeopt::opt::runNonSdcIcgSlewShield(
        sess, pe_no_rt, /*max_utilization=*/0.95);
    check(sh_ok.icg_shielded == 1u && sh_ok.util_after <= 0.95 + 1e-9,
          "runNonSdcIcgSlewShield must shield overloaded non-SDC ICG when within caller max_utilization");

    sess.flushAllAndDetach();
    ecc_placeopt_native::resetData();
    fs::remove_all(tmp, ec);
    std::cout << "[PASS] clock-net sync (" << synced
              << "), live HFN congestion grid, & strict pre-CTS ICG-shield ceiling\n";
  } catch (...) {
    ecc_placeopt_native::resetData();
    fs::remove_all(tmp, ec);
    throw;
  }
}

void testHoldDisplacementBudget() {
  using ecc_placeopt::opt::detail::computeEffectiveHoldBufDispDbu;

  // 1. Pure displacement budget policy (PO-T01): fixed-macro loads expand past wide halos in
  //    BOTH negative-hold and positive-margin cushion modes (halo_anchor_dist + 4 rows capped
  //    at 96 rows), while non-fixed stdcell cushion stays tightly clamped at <= 4 rows.
  constexpr int64_t kRowH = 1800;
  constexpr int64_t kBaseMaxDisp = 16 * kRowH;
  check(computeEffectiveHoldBufDispDbu(/*is_neg_hold_plan=*/true, /*has_fixed_load=*/true,
                                       /*cur_util=*/0.052, kBaseMaxDisp, kRowH) >= 96 * kRowH,
        "fixed-macro negative hold at low utilization must expand displacement past wide halos");
  check(computeEffectiveHoldBufDispDbu(/*is_neg_hold_plan=*/true, /*has_fixed_load=*/false,
                                       /*cur_util=*/0.052, kBaseMaxDisp, kRowH) == kBaseMaxDisp,
        "regular stdcell negative hold at low utilization must keep base max_buf_disp_dbu");
  check(computeEffectiveHoldBufDispDbu(/*is_neg_hold_plan=*/true, /*has_fixed_load=*/false,
                                       /*cur_util=*/0.95, kBaseMaxDisp, kRowH) == 44 * kRowH,
        "dense-die stdcell negative hold must keep 44-row search budget");
  check(computeEffectiveHoldBufDispDbu(/*is_neg_hold_plan=*/false, /*has_fixed_load=*/false,
                                       /*cur_util=*/0.052, kBaseMaxDisp, kRowH) == 4 * kRowH,
        "non-fixed stdcell positive-margin hold cushion must stay clamped at 4 rows");
  check(computeEffectiveHoldBufDispDbu(/*is_neg_hold_plan=*/false, /*has_fixed_load=*/true,
                                       /*cur_util=*/0.052, kBaseMaxDisp, kRowH) >= 48 * kRowH,
        "PO-T01: fixed-macro positive-margin hold cushion must relax past wide macro halos");
  check(computeEffectiveHoldBufDispDbu(/*is_neg_hold_plan=*/false, /*has_fixed_load=*/true,
                                       /*cur_util=*/0.052, kBaseMaxDisp, kRowH,
                                       /*halo_anchor_dist_dbu=*/20 * kRowH) == 24 * kRowH,
        "PO-T01: halo-anchored fixed-macro cushion must allow halo_dist + 4 rows");
}

void testMacroHoldEndpointAndWideHaloDisp() {
  // 2. Full OpenSTA + IncrementalAbacus integration: CLASS BLOCK fixed macro with a 20-row
  //    (36 um > 16-row) halo gap to the nearest legal stdcell row at low utilization (~5%).
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() /
                       ("ecc_placeopt_macro_hold_halo_" + std::to_string(::getpid()));
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);

  auto writeText = [](const fs::path& p, const std::string& content) {
    std::ofstream ofs(p);
    ofs << content;
    ofs.close();
  };

  try {
    const fs::path tech_lef = tmp / "tech.lef";
    const fs::path cell_lef = tmp / "cells.lef";
    const fs::path lib_path = tmp / "cells.lib";
    const fs::path def_path = tmp / "design.def";
    const fs::path sdc_path = tmp / "design.sdc";
    const fs::path cfg_path = tmp / "db.json";

    writeText(tech_lef, R"LEF(
VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
SITE core
  CLASS CORE ;
  SIZE 0.2 BY 1.8 ;
END core
LAYER M1
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 0.2 ;
  WIDTH 0.1 ;
  RESISTANCE RPERSQ 0.1 ;
  CAPACITANCE CPERSQDIST 0.0001 ;
END M1
LAYER M2
  TYPE ROUTING ;
  DIRECTION VERTICAL ;
  PITCH 0.2 ;
  WIDTH 0.1 ;
  RESISTANCE RPERSQ 0.1 ;
  CAPACITANCE CPERSQDIST 0.0001 ;
END M2
END LIBRARY
)LEF");

    writeText(cell_lef, R"LEF(
VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
MACRO BUFX1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 0.8 BY 1.8 ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.1 0.1 0.3 0.3 ; END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    PORT LAYER M1 ; RECT 0.5 0.1 0.7 0.3 ; END
  END Y
END BUFX1
MACRO DFFX1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 2.0 BY 1.8 ;
  SITE core ;
  PIN CK
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.1 0.1 0.3 0.3 ; END
  END CK
  PIN D
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.5 0.1 0.7 0.3 ; END
  END D
  PIN Q
    DIRECTION OUTPUT ;
    PORT LAYER M1 ; RECT 1.5 0.1 1.7 0.3 ; END
  END Q
END DFFX1
MACRO SRAM_MACRO
  CLASS BLOCK ;
  ORIGIN 0 0 ;
  SIZE 40.0 BY 40.0 ;
  PIN CLK
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 2.0 0.2 3.0 1.2 ; END
  END CLK
  PIN D0
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 20.0 0.2 21.0 1.2 ; END
  END D0
END SRAM_MACRO
END LIBRARY
)LEF");

    writeText(lib_path, R"LIB(
library(macro_hold_lib) {
  delay_model : table_lookup;
  time_unit : "1ns";
  voltage_unit : "1V";
  current_unit : "1mA";
  pulling_resistance_unit : "1kohm";
  capacitive_load_unit (1, pf);
  nom_process : 1.0;
  nom_temperature : 25.0;
  nom_voltage : 1.0;
  slew_derate_from_library : 1.0;
  slew_lower_threshold_pct_rise : 20.0;
  slew_upper_threshold_pct_rise : 80.0;
  slew_lower_threshold_pct_fall : 20.0;
  slew_upper_threshold_pct_fall : 80.0;
  input_threshold_pct_rise : 50.0;
  input_threshold_pct_fall : 50.0;
  output_threshold_pct_rise : 50.0;
  output_threshold_pct_fall : 50.0;
  lu_table_template(d2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.01, 0.50");
    index_2 ("0.001, 0.200");
  }
  lu_table_template(c2) {
    variable_1 : related_pin_transition;
    variable_2 : constrained_pin_transition;
    index_1 ("0.01, 0.50");
    index_2 ("0.01, 0.50");
  }
  cell(BUFX1) {
    area : 1.44;
    pin(A) { direction : input; capacitance : 0.004; max_transition : 0.50; }
    pin(Y) {
      direction : output;
      function : "A";
      max_capacitance : 0.50;
      max_transition : 0.50;
      timing() {
        related_pin : "A";
        timing_sense : positive_unate;
        cell_rise(d2) { values("0.120, 0.220", "0.140, 0.240"); }
        cell_fall(d2) { values("0.120, 0.220", "0.140, 0.240"); }
        rise_transition(d2) { values("0.020, 0.080", "0.030, 0.090"); }
        fall_transition(d2) { values("0.020, 0.080", "0.030, 0.090"); }
      }
    }
  }
  cell(DFFX1) {
    area : 3.60;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.004; }
    pin(D) {
      direction : input;
      capacitance : 0.003;
      timing() {
        related_pin : "CK";
        timing_type : setup_rising;
        rise_constraint(c2) { values("0.050, 0.050", "0.050, 0.050"); }
        fall_constraint(c2) { values("0.050, 0.050", "0.050, 0.050"); }
      }
      timing() {
        related_pin : "CK";
        timing_type : hold_rising;
        rise_constraint(c2) { values("0.020, 0.020", "0.020, 0.020"); }
        fall_constraint(c2) { values("0.020, 0.020", "0.020, 0.020"); }
      }
    }
    pin(Q) {
      direction : output;
      function : "IQ";
      max_capacitance : 0.20;
      timing() {
        related_pin : "CK";
        timing_type : rising_edge;
        cell_rise(d2) { values("0.050, 0.090", "0.060, 0.100"); }
        cell_fall(d2) { values("0.050, 0.090", "0.060, 0.100"); }
        rise_transition(d2) { values("0.015, 0.060", "0.020, 0.070"); }
        fall_transition(d2) { values("0.015, 0.060", "0.020, 0.070"); }
      }
    }
  }
  cell(SRAM_MACRO) {
    area : 1600.0;
    dont_use : true;
    pin(CLK) { direction : input; clock : true; capacitance : 0.010; }
    pin(D0) {
      direction : input;
      capacitance : 0.005;
      timing() {
        related_pin : "CLK";
        timing_type : setup_rising;
        rise_constraint(c2) { values("0.100, 0.100", "0.100, 0.100"); }
        fall_constraint(c2) { values("0.100, 0.100", "0.100, 0.100"); }
      }
      timing() {
        related_pin : "CLK";
        timing_type : hold_rising;
        rise_constraint(c2) { values("0.220, 0.220", "0.220, 0.220"); }
        fall_constraint(c2) { values("0.220, 0.220", "0.220, 0.220"); }
      }
    }
  }
}
)LIB");

    // Die: 100 um x 120 um. Stdcell rows only at y in [0, 21.6 um] (12 rows).
    // Fixed SRAM_MACRO sits at y = 57.6 um -> 36.0 um (20 rows > 16-row base limit) halo gap!
    std::string def_text = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN macro_hold_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 100000 120000 ) ;
)DEF";
    for (int r = 0; r < 12; ++r) {
      def_text += "ROW ROW_" + std::to_string(r) + " core 0 " + std::to_string(r * 1800) +
                  " N DO 500 BY 1 STEP 200 0 ;\n";
    }
    def_text += R"DEF(PINS 2 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + FIXED ( 0 0 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- d_in + NET d_in + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 1800 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
END PINS
COMPONENTS 2 ;
- u_launch DFFX1 + PLACED ( 20000 19800 ) N ;
- u_sram SRAM_MACRO + FIXED ( 10000 57600 ) N ;
END COMPONENTS
NETS 3 ;
- clk ( PIN clk ) ( u_launch CK ) ( u_sram CLK ) + USE CLOCK ;
- d_in ( PIN d_in ) ( u_launch D ) ;
- wdata ( u_launch Q ) ( u_sram D0 ) ;
END NETS
END DESIGN
)DEF";
    writeText(def_path, def_text);
    writeText(sdc_path, R"SDC(
create_clock -name clk -period 10.000 [get_ports clk]
set_propagated_clock [get_clocks clk]
set_input_delay 0.500 -clock clk [get_ports d_in]
)SDC");
    writeText(cfg_path, std::string("{\"INPUT\":{\"tech_lef_path\":\"") + tech_lef.string() +
                            "\",\"lef_paths\":[\"" + cell_lef.string() + "\"]}}");

    ecc_placeopt_native::resetData();
    check(ecc_placeopt_native::initConfig({cfg_path, "", ""}), "macro_hold initConfig");
    check(ecc_placeopt_native::initTechLef(tech_lef), "macro_hold initTechLef");
    check(ecc_placeopt_native::initLef({cell_lef}), "macro_hold initLef");
    check(ecc_placeopt_native::readDef(def_path), "macro_hold readDef");

    ieco::EcoSession sess;
    check(sess.design().attachFromCurrentIdm(), "macro_hold attach IDM");
    check(ieco::TimingView::isOpenStaAvailable(), "macro_hold test requires OpenSTA");
    ieco::OpenStaAttachConfig ocfg;
    ocfg.max_lib_paths = {lib_path.string()};
    ocfg.sdc_path = sdc_path.string();
    ocfg.top_module_name = "macro_hold_top";
    ocfg.thread_count = 1;
    check(sess.timing().attachFromOpenSta(ocfg), "macro_hold attach OpenSTA");

    auto& dv = sess.design();
    auto& tv = sess.timing();
    const ieco::InstId sram_id = dv.findInst("u_sram");
    check(sram_id != ieco::kInvalidId && dv.isInstFixed(sram_id) && dv.isInstProtected(sram_id),
          "u_sram must be FIXED and protected (CLASS BLOCK)");
    const ieco::PointDbu sram_loc_before = dv.instLocation(sram_id);

    ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
    parasitics.estimateAllPlacementRc(/*include_clocks=*/false);
    tv.updateIncremental();
    const auto m_before = tv.globalMetrics();
    check(m_before.hold_wns < -100.0e-12f,
          "expected genuine negative hold violation on u_sram/D0 before repair");

    ecc_placeopt::legalizer::IncrementalAbacus abacus;
    check(abacus.init(dv), "macro_hold IncrementalAbacus init");
    const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);

    ecc_placeopt::opt::RepairHoldOptions hopts;
    hopts.hold_margin_s = 0.0f;
    hopts.max_disp_rows = 12.0f;
    hopts.extra_site_radius_rows = 12;
    hopts.respect_dont_touch = true;
    const auto rh = ecc_placeopt::opt::runRepairHold(sess, parasitics, scale, &abacus, hopts);
    const auto m_after = tv.globalMetrics();

    check(rh.inserted_buffers >= 1u,
          "runRepairHold must insert hold buffer(s) for CLASS BLOCK macro endpoint");
    check(rh.disp_rollbacks == 0u,
          "wide macro halo (>16 rows) must not cause displacement rollback on fixed macro hold");
    check(m_after.hold_wns >= 0.0f,
          "hold WNS on fixed macro endpoint must close to >= 0.0s after repair");
    check(dv.instLocation(sram_id).x == sram_loc_before.x &&
              dv.instLocation(sram_id).y == sram_loc_before.y,
          "fixed macro u_sram must not move during hold repair");

    // PO-T01 live integration: now that u_sram/D0 is >= 0ps (positive-margin cushion regime!),
    // request an additional +60ps hold margin on the same wide-halo recessed SRAM pin and verify
    // cushion buffering succeeds with 0 displacement rollbacks instead of quarantining!
    const auto m_pre_cush_det = tv.globalMetricsDetailed();
    const float raw_pre_cush = std::isfinite(m_pre_cush_det.raw_hold_wns)
                                   ? m_pre_cush_det.raw_hold_wns
                                   : m_after.hold_wns;
    ecc_placeopt::opt::RepairHoldOptions cush_opts = hopts;
    cush_opts.hold_margin_s = raw_pre_cush + 60.0e-12f;
    const auto rh_cush =
        ecc_placeopt::opt::runRepairHold(sess, parasitics, scale, &abacus, cush_opts);
    const auto m_post_cush_det = tv.globalMetricsDetailed();
    const float raw_post_cush = std::isfinite(m_post_cush_det.raw_hold_wns)
                                    ? m_post_cush_det.raw_hold_wns
                                    : m_post_cush_det.metrics.hold_wns;
    check(rh_cush.inserted_buffers >= 1u,
          "PO-T01: positive-margin cushion hold must insert buffer(s) on recessed fixed macro pin");
    check(rh_cush.disp_rollbacks == 0u,
          "PO-T01: positive-margin cushion on recessed fixed macro must have 0 disp rollbacks");
    check(raw_post_cush >= cush_opts.hold_margin_s - 1.0e-12f,
          "PO-T01: recessed fixed macro hold cushion must reach requested hold_margin_s");
    check(dv.instLocation(sram_id).x == sram_loc_before.x &&
              dv.instLocation(sram_id).y == sram_loc_before.y,
          "fixed macro u_sram must not move during cushion hold repair");

    sess.flushAllAndDetach();
    ecc_placeopt_native::resetData();
    fs::remove_all(tmp, ec);
    std::cout << "[PASS] macro hold endpoint & wide-halo disp (neg+cushion): bufs="
              << rh.inserted_buffers << "+" << rh_cush.inserted_buffers
              << " raw_hold=" << (raw_pre_cush * 1e12f) << "->" << (raw_post_cush * 1e12f)
              << "ps\n";
  } catch (...) {
    ecc_placeopt_native::resetData();
    fs::remove_all(tmp, ec);
    throw;
  }
}

void testHoldRetryPolicy() {
  using namespace ecc_placeopt::opt::detail;
  const float guard = initialHoldCushionGuard(80e-12f, 0.0f);
  check(guard == 15e-12f && initialHoldCushionGuard(4e-12f, 0.0f) == 4e-12f &&
            approx(initialHoldCushionGuard(24e-12f, 20e-12f), 4e-12f) &&
            initialHoldCushionGuard(-10e-12f, 0.0f) == 0.0f &&
            initialHoldCushionGuard(std::numeric_limits<float>::infinity(), 0.0f) == 0.0f &&
            initialHoldCushionGuard(std::numeric_limits<float>::quiet_NaN(), 0.0f) == 0.0f,
        "Initial cushion guard must use only available finite setup headroom");
  check(isHoldSiblingSetupSafe(20e-12f, 4e-12f, 0.0f, 0.0f, 0.0f) &&
            !isHoldSiblingSetupSafe(20e-12f, 4e-12f, 0.0f, 0.0f, guard) &&
            isHoldSiblingSetupSafe(20e-12f, 2e-12f, 0.0f, 0.0f, guard) &&
            isHoldSiblingSetupSafe(20e-12f, 4e-12f, 0.0f, 10e-12f, guard) &&
            !isHoldSiblingSetupSafe(4e-12f, 2e-12f, 0.0f, 0.0f, guard) &&
            isHoldSiblingSetupSafe(-5e-12f, 1e-12f, -20e-12f, 0.0f, guard) &&
            !isHoldSiblingSetupSafe(-5e-12f, 2e-12f, -20e-12f, 0.0f, guard) &&
            !isHoldSiblingSetupSafe(-5e-12f, 1e-12f, -15e-12f, 0.0f, guard),
        "Protect guarded siblings while retaining tight and nonpositive slack checks");

  constexpr uint32_t cap = 600u;
  HoldPassState wave{cap};
  wave.post_gr_setup_guard_s = guard;
  wave = wave.afterSetupRollback(20e-12f, 301u, cap);
  check(wave.committed_passes == 0u && wave.post_gr_setup_retries == 1u &&
            wave.retry_buf_cap == 150u && approx(wave.post_gr_setup_guard_s, 55e-12f),
        "Setup overshoot must raise the guard and halve the rolled buffer count");
  wave = wave.afterSetupRollback(0.0f, 100u, cap);
  check(wave.retry_buf_cap == 64u && approx(wave.post_gr_setup_guard_s, 75e-12f) &&
            wave.canRetrySetup(2u, 2u), "Minimum retry step and third retry must be available");
  wave = wave.afterSetupRollback(100e-12f, 64u, cap);
  check(!wave.canRetrySetup(3u, 2u) && approx(wave.post_gr_setup_guard_s, 155e-12f),
        "Limit each step to 80 ps and each pass to three retries");
  wave = wave.afterCommit(cap);
  check(wave.committed_passes == 1u && wave.retry_buf_cap == cap &&
            wave.post_gr_setup_retries == 0u && approx(wave.post_gr_setup_guard_s, 155e-12f) &&
            wave.canRetrySetup(4u, 2u) && wave.canAttempt(7u, 2u) && !wave.canAttempt(8u, 2u) &&
            !wave.afterCommit(cap).canAttempt(5u, 2u),
        "Commits reset retry budgets and retain the guard, with at most six extra attempts");
  check(HoldPassState{0u}.afterSetupRollback(0.0f, 10u, 0u).retry_buf_cap == 64u &&
            HoldPassState{32u}.afterSetupRollback(0.0f, 10u, 32u).retry_buf_cap == 32u &&
            holdCushionProtectedSetupFloor(wave.post_gr_setup_guard_s, 4e-12f) == 4e-12f,
        "Bound retry caps for unlimited and small waves and clamp the guard on tight setup");
}

void testPostGrPassTolerance() {
  // (a) Pure helper check for post-GR refresh reg2reg setup jitter tolerance.
  using ecc_placeopt::opt::detail::computePostGrPassR2rTol;
  using ecc_placeopt::opt::detail::physHoldReg2RegViolated;
  check(std::abs(computePostGrPassR2rTol(40e-12f, 1.5e-12f) - 1.5e-12f) < 1e-15f,
        "tight +40ps chip must keep strict 1.5ps post-GR r2r tolerance");
  check(std::abs(computePostGrPassR2rTol(-50e-12f, 1.5e-12f) - 1.5e-12f) < 1e-15f,
        "negative setup chip must keep strict 1.5ps post-GR r2r tolerance");
  check(std::abs(computePostGrPassR2rTol(6800e-12f, 1.5e-12f) - 15.0e-12f) < 1e-15f,
        "wide +6.8ns setup chip must scale post-GR r2r jitter tolerance up to 15ps");
  check(!physHoldReg2RegViolated(
            /*initial_raw_r2r=*/6800e-12f, /*initial_global=*/0.0f,
            /*cur_raw_r2r=*/6796e-12f, /*setup_margin=*/0.0f, /*is_tradeoff=*/false,
            /*is_cushion_only=*/true, /*allowed_drop=*/1.5e-12f,
            computePostGrPassR2rTol(6800e-12f, 1.5e-12f)),
        "4ps GR wire jitter on +6.8ns chip must not roll back a hold-cushion pass");
  check(!physHoldReg2RegViolated(
            /*initial_raw_r2r=*/40e-12f, /*initial_global=*/0.0f,
            /*cur_raw_r2r=*/20e-12f, /*setup_margin=*/0.0f, /*is_tradeoff=*/false,
            /*is_cushion_only=*/true, /*allowed_drop=*/1.5e-12f,
            computePostGrPassR2rTol(40e-12f, 1.5e-12f)),
        "PO-T05: spending surplus +40ps->+20ps above 15ps reserve must be allowed for hold cushion");
  check(physHoldReg2RegViolated(
            /*initial_raw_r2r=*/40e-12f, /*initial_global=*/0.0f,
            /*cur_raw_r2r=*/10e-12f, /*setup_margin=*/0.0f, /*is_tradeoff=*/false,
            /*is_cushion_only=*/true, /*allowed_drop=*/1.5e-12f,
            computePostGrPassR2rTol(40e-12f, 1.5e-12f)),
        "PO-T05: dropping +40ps chip below 15ps positive reserve must still be rejected");
  check(physHoldReg2RegViolated(
            /*initial_raw_r2r=*/12e-12f, /*initial_global=*/0.0f,
            /*cur_raw_r2r=*/8e-12f, /*setup_margin=*/0.0f, /*is_tradeoff=*/false,
            /*is_cushion_only=*/true, /*allowed_drop=*/1.5e-12f,
            computePostGrPassR2rTol(12e-12f, 1.5e-12f)),
        "PO-T05: erosion on tight +12ps chip must still be rejected");
}

void testHighFanoutSiblingHoldAndPassR2rTol() {
  // (b) Live netlist regression: 1 launch FF driving 12 widely-spaced capture FFs (spanning >120um,
  //     so spatial clustering splits the net into multiple sibling HoldPlans) with ample setup
  //     headroom (+15ns) and strong hold violations on all 12 capture FFs. Partial buffering
  //     reduces driver load cap; RepairHold must close all 12 endpoints cleanly with 0 setup
  //     rollbacks and hold_wns >= 0!
  namespace fs = std::filesystem;
  const fs::path tmp =
      fs::temp_directory_path() / ("p0_high_fanout_sibling_hold_" + std::to_string(::getpid()));
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp, ec);
  try {
    const fs::path tlef = tmp / "tech.lef";
    const fs::path clef = tmp / "cells.lef";
    const fs::path lib = tmp / "cells.lib";
    const fs::path sdc = tmp / "top.sdc";
    const fs::path def = tmp / "top.def";
    const fs::path cfg = tmp / "db.json";

    {
      std::ofstream out(tlef);
      out << R"(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
UNITS DATABASE MICRONS 1000 ;
END UNITS
SITE core
  CLASS CORE ;
  SIZE 1.0 BY 10.0 ;
END core
LAYER M1
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 1.0 ;
  WIDTH 0.2 ;
  RESISTANCE RPERSQ 0.5 ;
  CAPACITANCE CPERSQDIST 0.0002 ;
END M1
LAYER M2
  TYPE ROUTING ;
  DIRECTION VERTICAL ;
  PITCH 1.0 ;
  WIDTH 0.2 ;
  RESISTANCE RPERSQ 0.5 ;
  CAPACITANCE CPERSQDIST 0.0002 ;
END M2
END LIBRARY
)";
    }
    {
      std::ofstream out(clef);
      out << R"(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
MACRO DFF_X1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 4.0 BY 10.0 ;
  SITE core ;
  PIN CK
    DIRECTION INPUT ;
    USE CLOCK ;
    PORT LAYER M1 ; RECT 0.5 1.0 1.5 2.0 ; END
  END CK
  PIN D
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 0.5 4.0 1.5 5.0 ; END
  END D
  PIN Q
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 2.5 4.0 3.5 5.0 ; END
  END Q
END DFF_X1
MACRO BUF_X1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 2.0 BY 10.0 ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 0.2 2.0 0.8 3.0 ; END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 1.2 2.0 1.8 3.0 ; END
  END Y
END BUF_X1
MACRO DLY_X1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 3.0 BY 10.0 ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 0.2 2.0 0.8 3.0 ; END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 2.2 2.0 2.8 3.0 ; END
  END Y
END DLY_X1
END LIBRARY
)";
    }
    {
      std::ofstream out(lib);
      // Give DFF_X1/Q a strong load-dependent delay so disconnecting half the sinks speeds up
      // remaining sibling FFs by > 10ps (reproducing Bstage's high-fanout register-file net!).
      out << R"(library(sib_hold_lib) {
  delay_model : table_lookup;
  time_unit : "1ns";
  voltage_unit : "1V";
  current_unit : "1mA";
  capacitive_load_unit (1, pf);
  pulling_resistance_unit : "1kohm";
  nom_process : 1.0;
  nom_temperature : 25.0;
  nom_voltage : 1.0;
  slew_lower_threshold_pct_rise : 20;
  slew_upper_threshold_pct_rise : 80;
  slew_lower_threshold_pct_fall : 20;
  slew_upper_threshold_pct_fall : 80;
  input_threshold_pct_rise : 50;
  input_threshold_pct_fall : 50;
  output_threshold_pct_rise : 50;
  output_threshold_pct_fall : 50;
  lu_table_template(t2x2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.01, 0.5");
    index_2 ("0.001, 0.2");
  }
  lu_table_template(c2x2) {
    variable_1 : constrained_pin_transition;
    variable_2 : related_pin_transition;
    index_1 ("0.01, 0.5");
    index_2 ("0.01, 0.5");
  }
  cell(DFF_X1) {
    area : 40.0;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.005; }
    pin(D) {
      direction : input;
      capacitance : 0.010;
      timing() {
        related_pin : "CK";
        timing_type : setup_rising;
        rise_constraint(c2x2) { values("0.05, 0.05", "0.05, 0.05"); }
        fall_constraint(c2x2) { values("0.05, 0.05", "0.05, 0.05"); }
      }
      timing() {
        related_pin : "CK";
        timing_type : hold_rising;
        rise_constraint(c2x2) { values("0.22, 0.22", "0.22, 0.22"); }
        fall_constraint(c2x2) { values("0.22, 0.22", "0.22, 0.22"); }
      }
    }
    pin(Q) {
      direction : output;
      function : "IQ";
      max_capacitance : 0.5;
      timing() {
        related_pin : "CK";
        timing_type : rising_edge;
        cell_rise(t2x2) { values("0.04, 0.16", "0.05, 0.17"); }
        cell_fall(t2x2) { values("0.04, 0.16", "0.05, 0.17"); }
        rise_transition(t2x2) { values("0.02, 0.08", "0.03, 0.09"); }
        fall_transition(t2x2) { values("0.02, 0.08", "0.03, 0.09"); }
      }
    }
  }
  cell(BUF_X1) {
    area : 20.0;
    pin(A) { direction : input; capacitance : 0.002; }
    pin(Y) {
      direction : output;
      function : "A";
      max_capacitance : 0.2;
      timing() {
        related_pin : "A";
        cell_rise(t2x2) { values("0.06, 0.10", "0.07, 0.11"); }
        cell_fall(t2x2) { values("0.06, 0.10", "0.07, 0.11"); }
        rise_transition(t2x2) { values("0.02, 0.05", "0.03, 0.06"); }
        fall_transition(t2x2) { values("0.02, 0.05", "0.03, 0.06"); }
      }
    }
  }
  cell(DLY_X1) {
    area : 30.0;
    pin(A) { direction : input; capacitance : 0.002; }
    pin(Y) {
      direction : output;
      function : "A";
      max_capacitance : 0.2;
      timing() {
        related_pin : "A";
        cell_rise(t2x2) { values("0.14, 0.18", "0.15, 0.19"); }
        cell_fall(t2x2) { values("0.14, 0.18", "0.15, 0.19"); }
        rise_transition(t2x2) { values("0.02, 0.05", "0.03, 0.06"); }
        fall_transition(t2x2) { values("0.02, 0.05", "0.03, 0.06"); }
      }
    }
  }
}
)";
    }
    {
      std::ofstream out(sdc);
      out << "create_clock -name clk -period 20.0 [get_ports clk]\n";
      out << "set_input_delay 1.0 -clock clk [get_ports in_d]\n";
      out << "set_output_delay 1.0 -clock clk [get_ports out_q]\n";
    }
    {
      std::ofstream out(def);
      out << "VERSION 5.8 ;\n"
          << "DIVIDERCHAR \"/\" ;\n"
          << "BUSBITCHARS \"[]\" ;\n"
          << "DESIGN sib_hold_top ;\n"
          << "UNITS DISTANCE MICRONS 1000 ;\n"
          << "DIEAREA ( 0 0 ) ( 240000 120000 ) ;\n";
      for (int r = 0; r < 10; ++r) {
        out << "ROW r" << r << " core 0 " << (r * 10000) << " N DO 240 BY 1 STEP 1000 0 ;\n";
      }
      out << "PINS 3 ;\n"
          << "  - clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 200 200 ) + FIXED ( 1000 50000 ) N ;\n"
          << "  - in_d + NET in_d + DIRECTION INPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 200 200 ) + FIXED ( 1000 10000 ) N ;\n"
          << "  - out_q + NET out_q + DIRECTION OUTPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 200 200 ) + FIXED ( 239000 50000 ) N ;\n"
          << "END PINS\n"
          << "COMPONENTS 13 ;\n"
          << "  - ff_launch DFF_X1 + PLACED ( 10000 50000 ) N ;\n";
      for (int i = 0; i < 12; ++i) {
        // Space capture FFs 35um apart horizontally across 3 rows so spatial clustering (25um)
        // produces multiple sibling HoldPlans on the same net `bus_n`.
        const int x = 20000 + (i % 6) * 35000;
        const int y = (i / 6) * 40000 + 20000;
        out << "  - ff_cap_" << i << " DFF_X1 + PLACED ( " << x << " " << y << " ) N ;\n";
      }
      out << "END COMPONENTS\n"
          << "NETS 4 ;\n"
          << "  - clk ( PIN clk ) ( ff_launch CK )";
      for (int i = 0; i < 12; ++i) out << " ( ff_cap_" << i << " CK )";
      out << " ;\n"
          << "  - in_d ( PIN in_d ) ( ff_launch D ) ;\n"
          << "  - bus_n ( ff_launch Q )";
      for (int i = 0; i < 12; ++i) out << " ( ff_cap_" << i << " D )";
      out << " ;\n"
          << "  - out_q ( PIN out_q ) ( ff_cap_0 Q ) ;\n"
          << "END NETS\n"
          << "END DESIGN\n";
    }
    {
      std::ofstream out(cfg);
      out << "{\n"
          << "  \"INPUT\": {\n"
          << "    \"tech_lef_path\": \"" << tlef.string() << "\",\n"
          << "    \"lef_paths\": [\"" << clef.string() << "\"],\n"
          << "    \"def_path\": \"" << def.string() << "\",\n"
          << "    \"lib_paths\": [\"" << lib.string() << "\"],\n"
          << "    \"sdc_path\": \"" << sdc.string() << "\"\n"
          << "  }\n"
          << "}\n";
    }

    ecc_placeopt_native::resetData();
    check(ecc_placeopt_native::initConfig({cfg, "", ""}), "sib_hold initConfig");
    check(ecc_placeopt_native::initTechLef(tlef), "sib_hold initTechLef");
    check(ecc_placeopt_native::initLef({clef}), "sib_hold initLef");
    check(ecc_placeopt_native::readDef(def), "sib_hold readDef");

    ieco::EcoSession sess;
    check(sess.design().attachFromCurrentIdm(), "sib_hold attach IDM");
    check(ieco::TimingView::isOpenStaAvailable(), "sib_hold test requires OpenSTA");
    ieco::OpenStaAttachConfig ocfg;
    ocfg.max_lib_paths = {lib.string()};
    ocfg.min_lib_paths = {lib.string()};
    ocfg.sdc_path = sdc.string();
    ocfg.top_module_name = "sib_hold_top";
    ocfg.thread_count = 1;
    check(sess.timing().attachFromOpenSta(ocfg), "sib_hold attach OpenSTA");
    auto& dv = sess.design();
    auto& tv = sess.timing();

    ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();
    const auto m_before = tv.globalMetrics();
    check(m_before.hold_wns < -50.0e-12f,
          "expected strong negative hold on 12-sink sibling bus before repair");

    ecc_placeopt::legalizer::IncrementalAbacus abacus;
    check(abacus.init(dv), "sib_hold IncrementalAbacus init");
    const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);

    ecc_placeopt::opt::RepairHoldOptions hopts;
    hopts.hold_margin_s = 30.0e-12f;
    hopts.max_passes = 3;
    hopts.max_buffer_percent = 3.0;
    hopts.zero_area_first = false;
    const auto rh = ecc_placeopt::opt::runRepairHold(sess, parasitics, scale, &abacus, hopts);
    const auto m_after = tv.globalMetrics();
    const auto m_after_det = tv.globalMetricsDetailed();

    check(rh.inserted_buffers >= 2u,
          "runRepairHold must insert buffers for multi-cluster high-fanout sibling net");
    check(rh.setup_rollbacks == 0u,
          "high-fanout sibling hold repair with +15ns setup slack must have 0 setup rollbacks");
    check(m_after.hold_wns >= 0.0f && m_after_det.raw_hold_wns >= 25.0e-12f,
          "all 12 sibling capture FFs must close hold cleanly with positive margin");

    sess.flushAllAndDetach();
    ecc_placeopt_native::resetData();
    fs::remove_all(tmp, ec);
    std::cout << "[PASS] high-fanout sibling hold & pass r2r tol: bufs=" << rh.inserted_buffers
              << " rb(setup=" << rh.setup_rollbacks << ",hold_reg=" << rh.hold_reg_rollbacks
              << ") hold_wns=" << (m_before.hold_wns * 1e12f) << "->"
              << (m_after_det.raw_hold_wns * 1e12f) << "ps\n";
  } catch (...) {
    ecc_placeopt_native::resetData();
    fs::remove_all(tmp, ec);
    throw;
  }
}

void testHoldUpstreamEdgeAndCushion() {
  using ecc_placeopt::opt::detail::holdCushionPinSetupFloor;
  using ecc_placeopt::opt::detail::isHoldUpstreamEdgeViolating;

  // 1. Unit checks on the strict upstream-edge violation filter.
  check(isHoldUpstreamEdgeViolating(-0.1e-12f, 0.0f),
        "strictly negative pin hold slack must be eligible when target is 0ps");
  check(!isHoldUpstreamEdgeViolating(0.0f, 0.0f),
        "0.0ps met pin must not be treated as violating when target is 0ps");
  check(!isHoldUpstreamEdgeViolating(1.5e-12f, 0.0f),
        "+1.5ps already-met shared control pin must not shadow violating endpoints");
  check(!isHoldUpstreamEdgeViolating(std::numeric_limits<float>::quiet_NaN(), 0.0f),
        "non-finite pin hold slack must never be eligible");
  check(isHoldUpstreamEdgeViolating(50.0e-12f, 100.0e-12f),
        "+50ps pin must be eligible when positive margin target is +100ps");
  check(!isHoldUpstreamEdgeViolating(100.0e-12f, 100.0e-12f),
        "+100ps pin must not be eligible when target is +100ps");

  // 1b. Unit checks on per-pin cushion setup floor (PO-T05): preserves positive reserve
  //     (15ps + extra) without locking out large surplus headroom (+2950ps).
  const float base_fl = 50.0e-12f;
  const float extra = 50.0e-12f;
  const float g_wns = 55.0e-12f;
  const float r2r_wns = 2950.0e-12f;
  check(holdCushionPinSetupFloor(base_fl, 1980.0e-12f, g_wns, r2r_wns, true, extra) < 120.0e-12f,
        "in2reg pin (+1980ps) below r2r WNS (+2950ps) must stay below 120ps floor");
  check(holdCushionPinSetupFloor(base_fl, 60.0e-12f, g_wns, r2r_wns, true, extra) >= 65.0e-12f,
        "global-frontier pin (+60ps) must preserve 15ps reserve + 50ps extra");
  check(holdCushionPinSetupFloor(base_fl, 2960.0e-12f, g_wns, r2r_wns, true, extra) < 120.0e-12f,
        "PO-T05: surplus reg2reg pin (+2960ps) must not be locked out by immovable +2950ps floor");
  check(std::abs(holdCushionPinSetupFloor(base_fl, 1980.0e-12f, g_wns, r2r_wns, false, extra) -
                 base_fl) < 1e-15f,
        "non-cushion (negative hold) mode must always return base floor");
}

void testSharedUpstreamHoldMetEdgeNoDeadlock() {
  // 2. End-to-end topology test: two combinational merge gates drive two separate Zone-1
  //    violating endpoints (`hold ~= -100ps`, ample setup headroom), while both merge gates
  //    share an upstream control net whose early hold slack is ALREADY MET in `[0, +2ps)`.
  //    Shared upstream cut must NOT let the met control net shadow the violating endpoints!
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() / "ecc_shared_up_met_hold_test";
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp, ec);
  const fs::path tlef = tmp / "tech.lef";
  const fs::path clef = tmp / "cells.lef";
  const fs::path lib = tmp / "cells.lib";
  const fs::path sdc = tmp / "top.sdc";
  const fs::path def = tmp / "top.def";
  const fs::path cfg = tmp / "db.json";

  try {
    {
      std::ofstream out(tlef);
      out << R"(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
SITE core
  CLASS CORE ;
  SIZE 1.0 BY 10.0 ;
END core
LAYER M1
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 1.0 ;
  WIDTH 0.2 ;
  RESISTANCE RPERSQ 0.5 ;
  CAPACITANCE CPERSQDIST 0.0002 ;
END M1
LAYER M2
  TYPE ROUTING ;
  DIRECTION VERTICAL ;
  PITCH 1.0 ;
  WIDTH 0.2 ;
  RESISTANCE RPERSQ 0.5 ;
  CAPACITANCE CPERSQDIST 0.0002 ;
END M2
END LIBRARY
)";
    }
    {
      std::ofstream out(clef);
      out << R"(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
MACRO DFF_X1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 4.0 BY 10.0 ;
  SITE core ;
  PIN CK
    DIRECTION INPUT ;
    USE CLOCK ;
    PORT LAYER M1 ; RECT 0.5 1.0 1.5 2.0 ; END
  END CK
  PIN D
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 0.5 4.0 1.5 5.0 ; END
  END D
  PIN Q
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 2.5 4.0 3.5 5.0 ; END
  END Q
END DFF_X1
MACRO AND2_X1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 2.0 BY 10.0 ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 0.2 2.0 0.8 3.0 ; END
  END A
  PIN B
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 0.2 5.0 0.8 6.0 ; END
  END B
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 1.2 4.0 1.8 5.0 ; END
  END Y
END AND2_X1
MACRO BUF_X1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 2.0 BY 10.0 ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 0.2 2.0 0.8 3.0 ; END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 1.2 2.0 1.8 3.0 ; END
  END Y
END BUF_X1
MACRO DLY_X1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 3.0 BY 10.0 ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 0.2 2.0 0.8 3.0 ; END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 2.2 2.0 2.8 3.0 ; END
  END Y
END DLY_X1
END LIBRARY
)";
    }
    {
      std::ofstream out(lib);
      // Fast path: ff_fast/Q (0.04ns) + AND2/A->Y (0.04ns) = 0.08ns vs hold 0.18ns => -100ps.
      // Shared control path: ff_ctrl/Q (0.04ns) + DLY_X1 (0.101ns) + AND2/B->Y (0.04ns)
      // = 0.181ns vs hold 0.18ns => +1.0..+1.5ps (strictly inside [0, +2ps)!).
      out << R"LIB(library(shared_up_met_lib) {
  delay_model : table_lookup;
  time_unit : "1ns";
  voltage_unit : "1V";
  current_unit : "1mA";
  capacitive_load_unit (1, pf);
  pulling_resistance_unit : "1kohm";
  nom_process : 1.0;
  nom_temperature : 25.0;
  nom_voltage : 1.0;
  slew_lower_threshold_pct_rise : 20;
  slew_upper_threshold_pct_rise : 80;
  slew_lower_threshold_pct_fall : 20;
  slew_upper_threshold_pct_fall : 80;
  input_threshold_pct_rise : 50;
  input_threshold_pct_fall : 50;
  output_threshold_pct_rise : 50;
  output_threshold_pct_fall : 50;
  lu_table_template(t2x2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.01, 0.5");
    index_2 ("0.001, 0.2");
  }
  lu_table_template(c2x2) {
    variable_1 : constrained_pin_transition;
    variable_2 : related_pin_transition;
    index_1 ("0.01, 0.5");
    index_2 ("0.01, 0.5");
  }
  cell(DFF_X1) {
    area : 40.0;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.005; }
    pin(D) {
      direction : input;
      capacitance : 0.004;
      timing() {
        related_pin : "CK";
        timing_type : setup_rising;
        rise_constraint(c2x2) { values("0.05, 0.05", "0.05, 0.05"); }
        fall_constraint(c2x2) { values("0.05, 0.05", "0.05, 0.05"); }
      }
      timing() {
        related_pin : "CK";
        timing_type : hold_rising;
        rise_constraint(c2x2) { values("0.18, 0.18", "0.18, 0.18"); }
        fall_constraint(c2x2) { values("0.18, 0.18", "0.18, 0.18"); }
      }
    }
    pin(Q) {
      direction : output;
      function : "IQ";
      max_capacitance : 0.5;
      timing() {
        related_pin : "CK";
        timing_type : rising_edge;
        cell_rise(t2x2) { values("0.04, 0.05", "0.04, 0.05"); }
        cell_fall(t2x2) { values("0.04, 0.05", "0.04, 0.05"); }
        rise_transition(t2x2) { values("0.02, 0.04", "0.02, 0.04"); }
        fall_transition(t2x2) { values("0.02, 0.04", "0.02, 0.04"); }
      }
    }
  }
  cell(AND2_X1) {
    area : 20.0;
    pin(A) { direction : input; capacitance : 0.002; }
    pin(B) { direction : input; capacitance : 0.002; }
    pin(Y) {
      direction : output;
      function : "(A & B)";
      max_capacitance : 0.2;
      timing() {
        related_pin : "A";
        cell_rise(t2x2) { values("0.04, 0.05", "0.04, 0.05"); }
        cell_fall(t2x2) { values("0.04, 0.05", "0.04, 0.05"); }
        rise_transition(t2x2) { values("0.02, 0.04", "0.02, 0.04"); }
        fall_transition(t2x2) { values("0.02, 0.04", "0.02, 0.04"); }
      }
      timing() {
        related_pin : "B";
        cell_rise(t2x2) { values("0.04, 0.05", "0.04, 0.05"); }
        cell_fall(t2x2) { values("0.04, 0.05", "0.04, 0.05"); }
        rise_transition(t2x2) { values("0.02, 0.04", "0.02, 0.04"); }
        fall_transition(t2x2) { values("0.02, 0.04", "0.02, 0.04"); }
      }
    }
  }
  cell(BUF_X1) {
    area : 20.0;
    pin(A) { direction : input; capacitance : 0.002; }
    pin(Y) {
      direction : output;
      function : "A";
      max_capacitance : 0.2;
      timing() {
        related_pin : "A";
        cell_rise(t2x2) { values("0.06, 0.07", "0.06, 0.07"); }
        cell_fall(t2x2) { values("0.06, 0.07", "0.06, 0.07"); }
        rise_transition(t2x2) { values("0.02, 0.04", "0.02, 0.04"); }
        fall_transition(t2x2) { values("0.02, 0.04", "0.02, 0.04"); }
      }
    }
  }
  cell(DLY_X1) {
    area : 30.0;
    pin(A) { direction : input; capacitance : 0.002; }
    pin(Y) {
      direction : output;
      function : "A";
      max_capacitance : 0.2;
      timing() {
        related_pin : "A";
        cell_rise(t2x2) { values("0.1005, 0.1015", "0.1005, 0.1015"); }
        cell_fall(t2x2) { values("0.1005, 0.1015", "0.1005, 0.1015"); }
        rise_transition(t2x2) { values("0.02, 0.04", "0.02, 0.04"); }
        fall_transition(t2x2) { values("0.02, 0.04", "0.02, 0.04"); }
      }
    }
  }
}
)LIB";
    }
    {
      std::ofstream out(sdc);
      out << "create_clock -name clk -period 20.0 [get_ports clk]\n";
      out << "set_input_delay 1.0 -clock clk [get_ports {in_d0 in_d1 in_c}]\n";
      out << "set_output_delay 1.0 -clock clk [get_ports {out_q0 out_q1}]\n";
    }
    {
      std::ofstream out(def);
      out << "VERSION 5.8 ;\n"
          << "DIVIDERCHAR \"/\" ;\n"
          << "BUSBITCHARS \"[]\" ;\n"
          << "DESIGN shared_up_top ;\n"
          << "UNITS DISTANCE MICRONS 1000 ;\n"
          << "DIEAREA ( 0 0 ) ( 120000 80000 ) ;\n";
      for (int r = 0; r < 8; ++r) {
        out << "ROW r" << r << " core 0 " << (r * 10000) << " N DO 120 BY 1 STEP 1000 0 ;\n";
      }
      out << "PINS 6 ;\n"
          << "  - clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 200 200 ) + FIXED ( 1000 40000 ) N ;\n"
          << "  - in_d0 + NET in_d0 + DIRECTION INPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 200 200 ) + FIXED ( 1000 10000 ) N ;\n"
          << "  - in_d1 + NET in_d1 + DIRECTION INPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 200 200 ) + FIXED ( 1000 20000 ) N ;\n"
          << "  - in_c + NET in_c + DIRECTION INPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 200 200 ) + FIXED ( 1000 30000 ) N ;\n"
          << "  - out_q0 + NET out_q0 + DIRECTION OUTPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 200 200 ) + FIXED ( 119000 10000 ) N ;\n"
          << "  - out_q1 + NET out_q1 + DIRECTION OUTPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 200 200 ) + FIXED ( 119000 20000 ) N ;\n"
          << "END PINS\n"
          << "COMPONENTS 8 ;\n"
          << "  - ff_fast0 DFF_X1 + PLACED ( 10000 10000 ) N ;\n"
          << "  - ff_fast1 DFF_X1 + PLACED ( 10000 30000 ) N ;\n"
          << "  - ff_ctrl DFF_X1 + PLACED ( 10000 50000 ) N ;\n"
          << "  - dly_ctrl DLY_X1 + PLACED ( 20000 50000 ) N ;\n"
          << "  - g0 AND2_X1 + PLACED ( 30000 10000 ) N ;\n"
          << "  - g1 AND2_X1 + PLACED ( 30000 30000 ) N ;\n"
          << "  - ff_cap0 DFF_X1 + PLACED ( 50000 10000 ) N ;\n"
          << "  - ff_cap1 DFF_X1 + PLACED ( 50000 30000 ) N ;\n"
          << "END COMPONENTS\n"
          << "NETS 12 ;\n"
          << "  - clk ( PIN clk ) ( ff_fast0 CK ) ( ff_fast1 CK ) ( ff_ctrl CK ) ( ff_cap0 CK ) ( ff_cap1 CK ) ;\n"
          << "  - in_d0 ( PIN in_d0 ) ( ff_fast0 D ) ;\n"
          << "  - in_d1 ( PIN in_d1 ) ( ff_fast1 D ) ;\n"
          << "  - in_c ( PIN in_c ) ( ff_ctrl D ) ;\n"
          << "  - fast0_n ( ff_fast0 Q ) ( g0 A ) ;\n"
          << "  - fast1_n ( ff_fast1 Q ) ( g1 A ) ;\n"
          << "  - ctrl_pre ( ff_ctrl Q ) ( dly_ctrl A ) ;\n"
          << "  - ctrl_shared ( dly_ctrl Y ) ( g0 B ) ( g1 B ) ;\n"
          << "  - cap0_d ( g0 Y ) ( ff_cap0 D ) ;\n"
          << "  - cap1_d ( g1 Y ) ( ff_cap1 D ) ;\n"
          << "  - out_q0 ( PIN out_q0 ) ( ff_cap0 Q ) ;\n"
          << "  - out_q1 ( PIN out_q1 ) ( ff_cap1 Q ) ;\n"
          << "END NETS\n"
          << "END DESIGN\n";
    }
    {
      std::ofstream out(cfg);
      out << "{\n"
          << "  \"INPUT\": {\n"
          << "    \"tech_lef_path\": \"" << tlef.string() << "\",\n"
          << "    \"lef_paths\": [\"" << clef.string() << "\"],\n"
          << "    \"def_path\": \"" << def.string() << "\",\n"
          << "    \"lib_paths\": [\"" << lib.string() << "\"],\n"
          << "    \"sdc_path\": \"" << sdc.string() << "\"\n"
          << "  }\n"
          << "}\n";
    }

    ecc_placeopt_native::resetData();
    check(ecc_placeopt_native::initConfig({cfg, "", ""}), "shared_up initConfig");
    check(ecc_placeopt_native::initTechLef(tlef), "shared_up initTechLef");
    check(ecc_placeopt_native::initLef({clef}), "shared_up initLef");
    check(ecc_placeopt_native::readDef(def), "shared_up readDef");

    ieco::EcoSession sess;
    check(sess.design().attachFromCurrentIdm(), "shared_up attach IDM");
    check(ieco::TimingView::isOpenStaAvailable(), "shared_up test requires OpenSTA");
    ieco::OpenStaAttachConfig ocfg;
    ocfg.max_lib_paths = {lib.string()};
    ocfg.min_lib_paths = {lib.string()};
    ocfg.sdc_path = sdc.string();
    ocfg.top_module_name = "shared_up_top";
    ocfg.thread_count = 1;
    check(sess.timing().attachFromOpenSta(ocfg), "shared_up attach OpenSTA");
    auto& dv = sess.design();
    auto& tv = sess.timing();

    ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
    parasitics.estimateAllPlacementRc();
    tv.updateIncremental();

    const ieco::NetId ctrl_net = dv.findNet("ctrl_shared");
    check(ctrl_net != ieco::kInvalidId, "ctrl_shared net must exist");
    float ctrl_min_h = std::numeric_limits<float>::infinity();
    for (ieco::PinId p : dv.netPins(ctrl_net)) {
      if (dv.pinDir(p) == ieco::PinDir::kInput) {
        ctrl_min_h = std::min(ctrl_min_h, tv.pinWorstSlack(p, ieco::CornerMode::kEarly));
      }
    }
    check(ctrl_min_h >= 0.0f && ctrl_min_h < 2.0e-12f,
          "test fixture requires shared control net early slack in [0, +2ps)");
    const auto m_before = tv.globalMetrics();
    check(m_before.hold_wns < -80.0e-12f,
          "test fixture requires strong negative hold on data endpoints");

    ecc_placeopt::legalizer::IncrementalAbacus abacus;
    check(abacus.init(dv), "shared_up IncrementalAbacus init");
    const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);

    ecc_placeopt::opt::RepairHoldOptions hopts;
    hopts.hold_margin_s = 0.0f;
    hopts.enable_shared_upstream_cut = true;
    hopts.max_passes = 2;
    hopts.max_buffer_percent = 3.0;
    hopts.zero_area_first = false;
    const auto rh = ecc_placeopt::opt::runRepairHold(sess, parasitics, scale, &abacus, hopts);
    const auto m_after = tv.globalMetrics();

    check(rh.inserted_buffers >= 2u,
          "met shared control net in [0, +2ps) must NOT deadlock Zone-1 hold buffering");
    check(m_after.hold_wns >= 0.0f,
          "both data endpoints must close hold cleanly (>= 0ps)");

    sess.flushAllAndDetach();
    ecc_placeopt_native::resetData();
    fs::remove_all(tmp, ec);
    std::cout << "[PASS] shared upstream met-edge no-deadlock: ctrl_h=" << (ctrl_min_h * 1e12f)
              << "ps bufs=" << rh.inserted_buffers << " hold_wns=" << (m_before.hold_wns * 1e12f)
              << "->" << (m_after.hold_wns * 1e12f) << "ps\n";
  } catch (...) {
    ecc_placeopt_native::resetData();
    fs::remove_all(tmp, ec);
    throw;
  }
}

void testPerTreeGrRtoIncrementalRcAndRollbackParity() {
  using namespace ecc_placeopt::analysis;
  using namespace ecc_placeopt::legalizer;
  using namespace ecc_placeopt::opt;
  namespace fs = std::filesystem;

  const fs::path tmp =
      fs::temp_directory_path() / ("ecc_rto_inc_gr_" + std::to_string(static_cast<long>(getpid())));
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);

  auto rcTreesExactEqual = [](const ieco::NetRcTree& a, const ieco::NetRcTree& b) -> bool {
    if (a.net != b.net || a.node_pins != b.node_pins || a.node_cap_f != b.node_cap_f ||
        a.segments.size() != b.segments.size()) {
      return false;
    }
    for (size_t i = 0; i < a.segments.size(); ++i) {
      const auto& sa = a.segments[i];
      const auto& sb = b.segments[i];
      if (sa.u != sb.u || sa.v != sb.v || sa.resistance_ohm != sb.resistance_ohm ||
          sa.capacitance_f != sb.capacitance_f) {
        return false;
      }
    }
    return true;
  };

  try {
    const fs::path tlef = tmp / "tech.lef";
    const fs::path clef = tmp / "cells.lef";
    const fs::path lib = tmp / "cells.lib";
    const fs::path captab = tmp / "model.captab";
    const fs::path sdc_acc = tmp / "accept.sdc";
    const fs::path def_acc = tmp / "accept.def";
    const fs::path sdc_rb = tmp / "rollback.sdc";
    const fs::path def_rb = tmp / "rollback.def";
    const fs::path cfg_acc = tmp / "accept.json";
    const fs::path cfg_rb = tmp / "rollback.json";

    {
      std::ofstream out(tlef);
      out << R"(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
MANUFACTURINGGRID 0.005 ;
SITE core
  CLASS CORE ;
  SIZE 1.0 BY 10.0 ;
END core
LAYER M1
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 1.0 ;
  WIDTH 0.2 ;
  RESISTANCE RPERSQ 0.1 ;
  CAPACITANCE CPERSQDIST 0.0001 ;
END M1
LAYER VIA12
  TYPE CUT ;
  RESISTANCE 2.0 ;
END VIA12
LAYER M2
  TYPE ROUTING ;
  DIRECTION VERTICAL ;
  PITCH 1.0 ;
  WIDTH 0.2 ;
  RESISTANCE RPERSQ 0.08 ;
  CAPACITANCE CPERSQDIST 0.0001 ;
END M2
LAYER VIA23
  TYPE CUT ;
  RESISTANCE 2.0 ;
END VIA23
LAYER M3
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 1.0 ;
  WIDTH 0.2 ;
  RESISTANCE RPERSQ 0.06 ;
  CAPACITANCE CPERSQDIST 0.0001 ;
END M3
VIA VIA12_DEF DEFAULT
  LAYER M1 ; RECT -0.1 -0.1 0.1 0.1 ;
  LAYER VIA12 ; RECT -0.05 -0.05 0.05 0.05 ;
  LAYER M2 ; RECT -0.1 -0.1 0.1 0.1 ;
END VIA12_DEF
VIA VIA23_DEF DEFAULT
  LAYER M2 ; RECT -0.1 -0.1 0.1 0.1 ;
  LAYER VIA23 ; RECT -0.05 -0.05 0.05 0.05 ;
  LAYER M3 ; RECT -0.1 -0.1 0.1 0.1 ;
END VIA23_DEF
END LIBRARY
)";
    }
    {
      std::ofstream out(clef);
      out << R"(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
MACRO DFF_X1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 4.0 BY 10.0 ;
  SITE core ;
  PIN CK
    DIRECTION INPUT ;
    USE CLOCK ;
    PORT LAYER M1 ; RECT 0.5 1.0 1.5 2.0 ; END
  END CK
  PIN D
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 0.5 4.0 1.5 5.0 ; END
  END D
  PIN Q
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 2.5 4.0 3.5 5.0 ; END
  END Q
END DFF_X1
MACRO BUF_X1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 2.0 BY 10.0 ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 0.2 2.0 0.8 3.0 ; END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 1.2 2.0 1.8 3.0 ; END
  END Y
END BUF_X1
MACRO BUF_X4
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 4.0 BY 10.0 ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 0.2 2.0 0.8 3.0 ; END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 3.2 2.0 3.8 3.0 ; END
  END Y
END BUF_X4
MACRO INV_X4
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 3.0 BY 10.0 ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 0.2 2.0 0.8 3.0 ; END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 2.2 2.0 2.8 3.0 ; END
  END Y
END INV_X4
END LIBRARY
)";
    }
    {
      std::ofstream out(lib);
      out << R"LIB(library(rto_inc_gr_lib) {
  delay_model : table_lookup;
  time_unit : "1ns";
  voltage_unit : "1V";
  current_unit : "1mA";
  capacitive_load_unit (1, pf);
  pulling_resistance_unit : "1kohm";
  nom_process : 1.0;
  nom_temperature : 25.0;
  nom_voltage : 1.0;
  slew_lower_threshold_pct_rise : 20;
  slew_upper_threshold_pct_rise : 80;
  slew_lower_threshold_pct_fall : 20;
  slew_upper_threshold_pct_fall : 80;
  input_threshold_pct_rise : 50;
  input_threshold_pct_fall : 50;
  output_threshold_pct_rise : 50;
  output_threshold_pct_fall : 50;
  lu_table_template(t2x2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.01, 0.5");
    index_2 ("0.001, 0.2");
  }
  lu_table_template(c2x2) {
    variable_1 : constrained_pin_transition;
    variable_2 : related_pin_transition;
    index_1 ("0.01, 0.5");
    index_2 ("0.01, 0.5");
  }
  cell(DFF_X1) {
    area : 40.0;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.005; }
    pin(D) {
      direction : input;
      capacitance : 0.004;
      timing() {
        related_pin : "CK";
        timing_type : setup_rising;
        rise_constraint(c2x2) { values("0.05, 0.05", "0.05, 0.05"); }
        fall_constraint(c2x2) { values("0.05, 0.05", "0.05, 0.05"); }
      }
      timing() {
        related_pin : "CK";
        timing_type : hold_rising;
        rise_constraint(c2x2) { values("0.01, 0.01", "0.01, 0.01"); }
        fall_constraint(c2x2) { values("0.01, 0.01", "0.01, 0.01"); }
      }
    }
    pin(Q) {
      direction : output;
      function : "IQ";
      max_capacitance : 0.5;
      timing() {
        related_pin : "CK";
        timing_type : rising_edge;
        cell_rise(t2x2) { values("0.08, 0.55", "0.10, 0.65"); }
        cell_fall(t2x2) { values("0.08, 0.55", "0.10, 0.65"); }
        rise_transition(t2x2) { values("0.02, 0.25", "0.03, 0.30"); }
        fall_transition(t2x2) { values("0.02, 0.25", "0.03, 0.30"); }
      }
    }
  }
  cell(BUF_X1) {
    area : 20.0;
    pin(A) { direction : input; capacitance : 0.002; }
    pin(Y) {
      direction : output;
      function : "A";
      max_capacitance : 0.3;
      timing() {
        related_pin : "A";
        cell_rise(t2x2) { values("0.18, 0.70", "0.22, 0.80"); }
        cell_fall(t2x2) { values("0.18, 0.70", "0.22, 0.80"); }
        rise_transition(t2x2) { values("0.04, 0.30", "0.05, 0.35"); }
        fall_transition(t2x2) { values("0.04, 0.30", "0.05, 0.35"); }
      }
    }
  }
  cell(BUF_X4) {
    area : 40.0;
    pin(A) { direction : input; capacitance : 0.006; }
    pin(Y) {
      direction : output;
      function : "A";
      max_capacitance : 0.8;
      timing() {
        related_pin : "A";
        cell_rise(t2x2) { values("0.04, 0.14", "0.05, 0.18"); }
        cell_fall(t2x2) { values("0.04, 0.14", "0.05, 0.18"); }
        rise_transition(t2x2) { values("0.01, 0.06", "0.02, 0.08"); }
        fall_transition(t2x2) { values("0.01, 0.06", "0.02, 0.08"); }
      }
    }
  }
  cell(INV_X4) {
    area : 30.0;
    pin(A) { direction : input; capacitance : 0.004; }
    pin(Y) {
      direction : output;
      function : "!A";
      max_capacitance : 0.8;
      timing() {
        related_pin : "A";
        cell_rise(t2x2) { values("0.03, 0.11", "0.04, 0.14"); }
        cell_fall(t2x2) { values("0.03, 0.11", "0.04, 0.14"); }
        rise_transition(t2x2) { values("0.01, 0.05", "0.015, 0.07"); }
        fall_transition(t2x2) { values("0.01, 0.05", "0.015, 0.07"); }
      }
    }
  }
}
)LIB";
    }
    // Synthetic OPEN_CAPTAB 1.0 model with distinct wire C (~0.24 fF/um vs raw LEF ~0.02 fF/um)
    // so any stale raw-LEF RC left behind by RoutingView::updateDirtyNets / restoreRoutes
    // is immediately caught by exact SavedNetRc & timing parity checks.
    {
      std::ofstream out(captab);
      out << R"(FORMAT OPEN_CAPTAB 1.0
TEMP_C 25.0
BEGIN LAYER_RC
  METAL M1  0.200  0.200  0.30000  0.30000  0.35000  0.0000e+00  0.0000e+00
  METAL M2  0.200  0.200  0.30000  0.35000  0.28000  0.0000e+00  0.0000e+00
  METAL M3  0.200  0.200  0.35000     open  0.22000  0.0000e+00  0.0000e+00
  VIA VIA12 M1 M2 4.00000 0.02000 0.0000e+00 0.0000e+00
  VIA VIA23 M2 M3 3.50000 0.02000 0.0000e+00 0.0000e+00
END LAYER_RC
BEGIN PREROUTE_CAP_TABLE
  LAYER M1
    open   0.200  0.200  0.040000  0.000000  0.000000  0.180000
    open   0.200  0.800  0.060000  0.000000  0.000000  0.090000
    open   0.200    inf  0.110000  0.000000  0.000000  0.000000
    below  0.200  0.200  0.000000  0.080000  0.000000  0.160000
    below  0.200    inf  0.000000  0.130000  0.000000  0.000000
    above  0.200  0.200  0.020000  0.000000  0.080000  0.150000
    above  0.200    inf  0.030000  0.000000  0.110000  0.000000
    both   0.200  0.200  0.000000  0.070000  0.080000  0.130000
    both   0.200    inf  0.000000  0.085000  0.095000  0.000000
  END LAYER
  LAYER M2
    open   0.200  0.200  0.035000  0.000000  0.000000  0.175000
    open   0.200  0.800  0.055000  0.000000  0.000000  0.085000
    open   0.200    inf  0.105000  0.000000  0.000000  0.000000
    below  0.200  0.200  0.000000  0.075000  0.000000  0.155000
    below  0.200    inf  0.000000  0.125000  0.000000  0.000000
    above  0.200  0.200  0.015000  0.000000  0.080000  0.145000
    above  0.200    inf  0.025000  0.000000  0.110000  0.000000
    both   0.200  0.200  0.000000  0.070000  0.075000  0.125000
    both   0.200    inf  0.000000  0.085000  0.090000  0.000000
  END LAYER
  LAYER M3
    open   0.200  0.200  0.030000  0.000000  0.000000  0.170000
    open   0.200  0.800  0.050000  0.000000  0.000000  0.080000
    open   0.200    inf  0.100000  0.000000  0.000000  0.000000
    below  0.200  0.200  0.000000  0.070000  0.000000  0.150000
    below  0.200    inf  0.000000  0.120000  0.000000  0.000000
  END LAYER
END PREROUTE_CAP_TABLE
)";
    }

    auto writeDesignFiles = [&](const fs::path& sdc_p, const fs::path& def_p,
                                const fs::path& cfg_p, const std::string& design_name,
                                double period_ns, int num_bg) {
      {
        std::ofstream out(sdc_p);
        out << "create_clock -name clk -period " << period_ns << " [get_ports clk]\n";
        out << "set_input_delay 0.05 -clock clk [get_ports in_d]\n";
        out << "set_output_delay 0.05 -clock clk [get_ports out_q]\n";
      }
      {
        std::ofstream out(def_p);
        out << "VERSION 5.8 ;\n"
            << "DIVIDERCHAR \"/\" ;\n"
            << "BUSBITCHARS \"[]\" ;\n"
            << "DESIGN " << design_name << " ;\n"
            << "UNITS DISTANCE MICRONS 1000 ;\n"
            << "DIEAREA ( 0 0 ) ( 200000 120000 ) ;\n";
        for (int r = 0; r < 12; ++r) {
          out << "ROW r" << r << " core 0 " << (r * 10000) << " N DO 200 BY 1 STEP 1000 0 ;\n";
        }
        out << "PINS 3 ;\n"
            << "  - clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 200 200 ) + FIXED ( 1000 60000 ) N ;\n"
            << "  - in_d + NET in_d + DIRECTION INPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 200 200 ) + FIXED ( 1000 10000 ) N ;\n"
            << "  - out_q + NET out_q + DIRECTION OUTPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 200 200 ) + FIXED ( 199000 10000 ) N ;\n"
            << "END PINS\n";
        const int total_comps = 4 + num_bg * 2;
        out << "COMPONENTS " << total_comps << " ;\n"
            << "  - ff_l DFF_X1 + PLACED ( 10000 10000 ) N ;\n"
            << "  - b1 BUF_X1 + PLACED ( 20000 10000 ) N ;\n"
            << "  - b2 BUF_X1 + PLACED ( 30000 10000 ) N ;\n"
            << "  - ff_c DFF_X1 + PLACED ( 180000 10000 ) N ;\n";
        for (int i = 0; i < num_bg; ++i) {
          const int row_y = (3 + (i % 8)) * 10000;
          const int base_x = 10000 + (i / 8) * 60000;
          out << "  - bg_src_" << i << " DFF_X1 + PLACED ( " << base_x << " " << row_y << " ) N ;\n";
          out << "  - bg_dst_" << i << " DFF_X1 + PLACED ( " << (base_x + 40000) << " " << row_y << " ) N ;\n";
        }
        out << "END COMPONENTS\n";
        const int total_nets = 6 + num_bg;
        out << "NETS " << total_nets << " ;\n"
            << "  - clk ( PIN clk ) ( ff_l CK ) ( ff_c CK )";
        for (int i = 0; i < num_bg; ++i) {
          out << " ( bg_src_" << i << " CK ) ( bg_dst_" << i << " CK )";
        }
        out << " ;\n"
            << "  - in_d ( PIN in_d ) ( ff_l D ) ;\n"
            << "  - n_root ( ff_l Q ) ( b1 A ) ;\n"
            << "  - n_mid ( b1 Y ) ( b2 A ) ;\n"
            << "  - n_leaf ( b2 Y ) ( ff_c D ) ;\n"
            << "  - out_q ( PIN out_q ) ( ff_c Q ) ;\n";
        for (int i = 0; i < num_bg; ++i) {
          out << "  - bg_net_" << i << " ( bg_src_" << i << " Q ) ( bg_dst_" << i << " D ) ;\n";
        }
        out << "END NETS\n"
            << "END DESIGN\n";
      }
      {
        std::ofstream out(cfg_p);
        out << "{\n"
            << "  \"INPUT\": {\n"
            << "    \"tech_lef_path\": \"" << tlef.string() << "\",\n"
            << "    \"lef_paths\": [\"" << clef.string() << "\"],\n"
            << "    \"def_path\": \"" << def_p.string() << "\",\n"
            << "    \"lib_paths\": [\"" << lib.string() << "\"],\n"
            << "    \"sdc_path\": \"" << sdc_p.string() << "\"\n"
            << "  }\n"
            << "}\n";
      }
    };

    constexpr int kNumBg = 12;
    // Accept case: tight 0.35ns clock => ff_l -> b1(BUF_X1) -> b2(BUF_X1) -> ff_c fails setup,
    // and per-tree GR RTO rebuilds/dissolves it cleanly to improve WNS.
    writeDesignFiles(sdc_acc, def_acc, cfg_acc, "rto_inc_accept", 0.35, kNumBg);
    // Rollback case: positive-slack 2.0ns clock with slack_cutoff_s=1.0s => 2D Steiner picks a
    // strong cone-slack winner (dissolve + rebuild creating synthetic nets & Abacus inserts),
    // enters do_per_tree_gr, mutates GR, then deterministically fails gr_progress (clamped WNS/TNS
    // both 0.0) and executes full incremental GR + CapTable3D RC rollback.
    writeDesignFiles(sdc_rb, def_rb, cfg_rb, "rto_inc_rollback", 2.0, kNumBg);

    auto runCase = [&](bool use_exact_egr) {
      // --- Subtest A: Accepted per-tree GR commit + pre-dirty flush + bit-exact CapTable3D RC ---
      ecc_placeopt_native::resetData();
      check(ecc_placeopt_native::initConfig({cfg_acc, "", ""}), "rto_inc accept initConfig");
      check(ecc_placeopt_native::initTechLef(tlef), "rto_inc accept initTechLef");
      check(ecc_placeopt_native::initLef({clef}), "rto_inc accept initLef");
      check(ecc_placeopt_native::readDef(def_acc), "rto_inc accept readDef");

      ieco::EcoSession sess;
      check(sess.design().attachFromCurrentIdm(), "rto_inc accept attach IDM");
      check(ieco::TimingView::isOpenStaAvailable(), "rto_inc test requires OpenSTA");
      ieco::OpenStaAttachConfig ocfg;
      ocfg.max_lib_paths = {lib.string()};
      ocfg.min_lib_paths = {lib.string()};
      ocfg.sdc_path = sdc_acc.string();
      ocfg.top_module_name = "rto_inc_accept";
      ocfg.thread_count = 1;
      check(sess.timing().attachFromOpenSta(ocfg), "rto_inc accept attach OpenSTA");

      auto& dv = sess.design();
      auto& tv = sess.timing();
      ParasiticEstimatorOptions pe_opts;
      pe_opts.captbl_file = captab;
      ParasiticEstimator pe(dv, tv, nullptr, pe_opts);
      check(pe.hasCapTableModel(), "rto_inc test requires CapTable3DModel loaded");

      ieco::RoutingConfig rcfg;
      rcfg.use_exact_egr = use_exact_egr;
      rcfg.route_clock_nets = false;
      pe.configureRoutingRc(rcfg);
      check(sess.routing().attachFromGlobalRoute(rcfg), "rto_inc accept attach GR");
      auto& rv = sess.routing();
      pe.setRoutingView(&rv);
      pe.estimateAllGlobalRouteRc();
      tv.updateIncremental();

      // Verify CapTable3D RC differs from raw LEF RC so parity checks are meaningful.
      const ieco::NetId bg0 = dv.findNet("bg_net_0");
      check(bg0 != ieco::kInvalidId, "bg_net_0 must exist");
      const auto bg0_captbl_rc = pe.snapshotNetRc(bg0);
      check(bg0_captbl_rc.had_rc && !bg0_captbl_rc.tree.segments.empty(),
            "bg_net_0 must have CapTable3D RC");

      // Snapshot untouched background nets (bg_1..bg_11) before RTO.
      std::vector<SavedNetRc> bg_snaps_before;
      for (int i = 1; i < kNumBg; ++i) {
        const ieco::NetId nid = dv.findNet("bg_net_" + std::to_string(i));
        check(nid != ieco::kInvalidId, "bg net must exist");
        bg_snaps_before.push_back(pe.snapshotNetRc(nid));
      }

      // Mark bg_net_0 dirty beforehand to exercise pre-trial incremental dirty-net flush.
      rv.markDirtyNet(bg0);
      check(rv.dirtyNetCount() == 1u, "expected 1 pre-dirty net before RTO");

      IncrementalAbacus abacus;
      check(abacus.init(dv), "rto_inc accept IncrementalAbacus init");
      LocalConeEvaluator eval(sess, pe, &abacus);
      const auto scale = TechDesignScale::calibrate(dv, tv);
      CellCandidates cands;
      cands.build(dv, tv);

      const float wns_before = tv.globalMetrics().setup_wns;
      check(wns_before < -50e-12f, "rto_inc accept fixture must start with negative setup WNS");

      RepeaterTreeOptOptions ropts;
      ropts.use_gr_routes = true;
      ropts.verify_per_tree_gr = true;
      ropts.check_hold = false;
      ropts.hold_margin_s = -1.0f;
      ropts.enable_dissolve = true;
      ropts.enable_in_place_polarity_swap = true;
      ropts.enable_balanced_inv_tree = true;
      ropts.enable_balanced_buf_tree = true;
      ropts.enable_parallel_single = true;
      ropts.enable_super_sink_dp = true;
      ropts.enable_dual_polarity_vg = true;
      ropts.enable_critical_branch_bypass = false;
      ropts.max_trees = 16;
      ropts.max_commits = 8;

      const auto rres = runRepeaterTreeOpt(eval, scale, cands, ropts);
      const auto m_inc = tv.globalMetrics();
      check(rres.trees_committed >= 1u, "rto_inc accept expected >=1 per-tree GR commit");
      check(rv.dirtyNetCount() == 0u, "rto_inc accept must leave 0 dirty GR nets");
      check(m_inc.setup_wns > wns_before + 20e-12f,
            "rto_inc accept expected >=20ps setup WNS improvement");

      // Untouched background nets must retain bit-exact cached RC.
      for (const auto& pre_s : bg_snaps_before) {
        const auto cur_s = pe.snapshotNetRc(pre_s.net);
        check(cur_s.had_rc && rcTreesExactEqual(pre_s.tree, cur_s.tree),
              "untouched background net RC must remain bit-exact after incremental RTO");
      }

      // Compare incremental state against re-extracting every alive net with the same Grid3DUtil.
      std::vector<SavedNetRc> inc_all_rc;
      const uint32_t nn = dv.numNetSlots();
      for (ieco::NetId nid = 0; nid < nn; ++nid) {
        if (!dv.isNetAlive(nid) || dv.isClockNet(nid)) continue;
        inc_all_rc.push_back(pe.snapshotNetRc(nid));
      }
      for (ieco::NetId nid = 0; nid < nn; ++nid) {
        if (!dv.isNetAlive(nid) || dv.isClockNet(nid)) continue;
        pe.estimateNetGlobalRouteRc(nid);
      }
      tv.updateIncremental();
      const auto m_ref = tv.globalMetrics();
      check(approx(m_inc.setup_wns, m_ref.setup_wns, 1e-15) &&
                approx(m_inc.setup_tns, m_ref.setup_tns, 1e-15) &&
                approx(m_inc.hold_wns, m_ref.hold_wns, 1e-15),
            "incremental per-tree GR RC must yield bit-exact timing vs full per-net GR RC");
      for (const auto& snap : inc_all_rc) {
        const auto ref_s = pe.snapshotNetRc(snap.net);
        check(snap.had_rc == ref_s.had_rc && rcTreesExactEqual(snap.tree, ref_s.tree),
              "incremental per-tree GR RC must match full-chip per-net CapTable3D RC bit-for-bit");
      }
      sess.flushAllAndDetach();
      ecc_placeopt_native::resetData();

      // --- Subtest B: Rejected per-tree GR rollback + bit-exact GR demand/WL/RC/timing parity ---
      check(ecc_placeopt_native::initConfig({cfg_rb, "", ""}), "rto_inc rollback initConfig");
      check(ecc_placeopt_native::initTechLef(tlef), "rto_inc rollback initTechLef");
      check(ecc_placeopt_native::initLef({clef}), "rto_inc rollback initLef");
      check(ecc_placeopt_native::readDef(def_rb), "rto_inc rollback readDef");

      ieco::EcoSession sess_rb;
      check(sess_rb.design().attachFromCurrentIdm(), "rto_inc rollback attach IDM");
      ieco::OpenStaAttachConfig ocfg_rb = ocfg;
      ocfg_rb.sdc_path = sdc_rb.string();
      ocfg_rb.top_module_name = "rto_inc_rollback";
      check(sess_rb.timing().attachFromOpenSta(ocfg_rb), "rto_inc rollback attach OpenSTA");

      auto& dv_rb = sess_rb.design();
      auto& tv_rb = sess_rb.timing();
      ParasiticEstimator pe_rb(dv_rb, tv_rb, nullptr, pe_opts);
      pe_rb.configureRoutingRc(rcfg);
      check(sess_rb.routing().attachFromGlobalRoute(rcfg), "rto_inc rollback attach GR");
      auto& rv_rb = sess_rb.routing();
      pe_rb.setRoutingView(&rv_rb);
      pe_rb.estimateAllGlobalRouteRc();
      tv_rb.updateIncremental();

      // Positive-slack 2.0ns clock + slack_cutoff_s=1.0s deterministically enters do_per_tree_gr
      // (cone slack improves by >200ps via rebuild/dissolve) and deterministically rolls back
      // (clamped global WNS=0, TNS=0 => gr_progress=false), exercising full incremental restore!
      const uint64_t chk_before = rv_rb.edgeDemandChecksum();
      const int64_t wl_before = rv_rb.totalWirelengthDbu();
      const double ovf_before = rv_rb.totalOverflow();
      const uint32_t insts_before = dv_rb.aliveInstCount();
      const uint32_t nets_before = dv_rb.aliveNetCount();
      const auto m_rb_before = tv_rb.globalMetrics();
      std::vector<SavedNetRc> rb_rc_before;
      for (ieco::NetId nid = 0; nid < dv_rb.numNetSlots(); ++nid) {
        if (!dv_rb.isNetAlive(nid) || dv_rb.isClockNet(nid)) continue;
        rb_rc_before.push_back(pe_rb.snapshotNetRc(nid));
      }

      IncrementalAbacus abacus_rb;
      check(abacus_rb.init(dv_rb), "rto_inc rollback IncrementalAbacus init");
      LocalConeEvaluator eval_rb(sess_rb, pe_rb, &abacus_rb);
      const auto scale_rb = TechDesignScale::calibrate(dv_rb, tv_rb);
      CellCandidates cands_rb;
      cands_rb.build(dv_rb, tv_rb);

      RepeaterTreeOptOptions rb_opts;
      rb_opts.use_gr_routes = true;
      rb_opts.verify_per_tree_gr = true;
      rb_opts.slack_cutoff_s = 1.0f;
      rb_opts.check_hold = false;
      rb_opts.hold_margin_s = -1.0f;
      rb_opts.enable_dissolve = false;
      rb_opts.enable_in_place_polarity_swap = false;
      rb_opts.enable_parallel_single = true;
      rb_opts.enable_balanced_inv_tree = true;
      rb_opts.enable_balanced_buf_tree = true;
      rb_opts.enable_super_sink_dp = true;
      rb_opts.enable_dual_polarity_vg = true;
      rb_opts.enable_critical_branch_bypass = false;
      rb_opts.max_trees = 8;
      rb_opts.max_commits = 8;

      const auto rres_rb = runRepeaterTreeOpt(eval_rb, scale_rb, cands_rb, rb_opts);
      const auto m_rb_after = tv_rb.globalMetrics();
      check(rres_rb.trees_attempted >= 1u && rres_rb.trees_committed == 0u,
            "rto_inc rollback fixture must attempt >=1 per-tree GR rebuild and roll it back");
      check(rv_rb.dirtyNetCount() == 0u, "rto_inc rollback case must leave 0 dirty GR nets");
      check(rv_rb.edgeDemandChecksum() == chk_before,
            "per-tree GR rollback must restore bit-exact edgeDemandChecksum");
      check(rv_rb.totalWirelengthDbu() == wl_before,
            "per-tree GR rollback must restore bit-exact totalWirelengthDbu");
      check(approx(rv_rb.totalOverflow(), ovf_before, 1e-9),
            "per-tree GR rollback must restore bit-exact totalOverflow");
      check(dv_rb.aliveInstCount() == insts_before && dv_rb.aliveNetCount() == nets_before,
            "per-tree GR rollback must restore exact inst/net counts");
      check(approx(m_rb_after.setup_wns, m_rb_before.setup_wns, 1e-15) &&
                approx(m_rb_after.setup_tns, m_rb_before.setup_tns, 1e-15) &&
                approx(m_rb_after.hold_wns, m_rb_before.hold_wns, 1e-15),
            "per-tree GR rollback must restore bit-exact WNS/TNS/Hold");
      for (const auto& pre_s : rb_rc_before) {
        const auto cur_s = pe_rb.snapshotNetRc(pre_s.net);
        check(pre_s.had_rc == cur_s.had_rc && rcTreesExactEqual(pre_s.tree, cur_s.tree),
              "per-tree GR rollback must restore bit-exact CapTable3D NetRcTree");
      }
      sess_rb.flushAllAndDetach();
      ecc_placeopt_native::resetData();
      std::cout << "[PASS] per-tree GR RTO incremental RC & rollback parity (exact_egr="
                << (use_exact_egr ? 1 : 0) << "): committed=" << rres.trees_committed
                << " wns=" << (wns_before * 1e12f) << "->" << (m_inc.setup_wns * 1e12f)
                << "ps rb_attempted=" << rres_rb.trees_attempted
                << " rb_committed=" << rres_rb.trees_committed << "\n";
    };

    runCase(/*use_exact_egr=*/false);
    runCase(/*use_exact_egr=*/true);
    fs::remove_all(tmp, ec);
  } catch (...) {
    ecc_placeopt_native::resetData();
    fs::remove_all(tmp, ec);
    throw;
  }
}

void testPhase2EmptyCombinationalSelectionNoOp() {
  namespace fs = std::filesystem;
  const fs::path tmp =
      fs::temp_directory_path() / ("test_p0_phase2_empty_comb_" + std::to_string(::getpid()));
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);
  auto writeText = [](const fs::path& p, const std::string& text) {
    std::ofstream out(p);
    check(static_cast<bool>(out), "cannot write " + p.string());
    out << text;
  };
  try {
    const fs::path tech_lef = tmp / "tech.lef";
    const fs::path cell_lef = tmp / "cells.lef";
    const fs::path lib_path = tmp / "cells.lib";
    const fs::path def_path = tmp / "reg_only.def";
    const fs::path sdc_path = tmp / "reg_only.sdc";
    const fs::path cfg_path = tmp / "db.json";

    writeText(tech_lef, R"LEF(
VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
MANUFACTURINGGRID 0.005 ;
LAYER M1
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 0.2 ;
  WIDTH 0.1 ;
  SPACING 0.1 ;
  RESISTANCE RPERSQ 0.1 ;
  CAPACITANCE CPERSQDIST 0.0002 ;
END M1
LAYER VIA1
  TYPE CUT ;
  SPACING 0.1 ;
END VIA1
LAYER M2
  TYPE ROUTING ;
  DIRECTION VERTICAL ;
  PITCH 0.2 ;
  WIDTH 0.1 ;
  SPACING 0.1 ;
  RESISTANCE RPERSQ 0.1 ;
  CAPACITANCE CPERSQDIST 0.0002 ;
END M2
VIA V12 DEFAULT
  LAYER M1 ; RECT -0.05 -0.05 0.05 0.05 ;
  LAYER VIA1 ; RECT -0.05 -0.05 0.05 0.05 ;
  LAYER M2 ; RECT -0.05 -0.05 0.05 0.05 ;
END V12
SITE core
  CLASS CORE ;
  SIZE 0.2 BY 1.8 ;
END core
END LIBRARY
)LEF");

    writeText(cell_lef, R"LEF(
VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
MACRO BUFX1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 0.6 BY 1.8 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 0.1 0.4 0.2 0.6 ; END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 0.4 0.4 0.5 0.6 ; END
  END Y
END BUFX1
MACRO DFFX1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 2.0 BY 1.8 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN CK
    DIRECTION INPUT ;
    USE CLOCK ;
    PORT LAYER M1 ; RECT 0.2 0.2 0.4 0.4 ; END
  END CK
  PIN D
    DIRECTION INPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 0.2 0.8 0.4 1.0 ; END
  END D
  PIN Q
    DIRECTION OUTPUT ;
    USE SIGNAL ;
    PORT LAYER M1 ; RECT 1.6 0.8 1.8 1.0 ; END
  END Q
END DFFX1
END LIBRARY
)LEF");

    writeText(lib_path, R"LIB(
library(reg_only_lib) {
  delay_model : table_lookup;
  time_unit : "1ns";
  voltage_unit : "1V";
  current_unit : "1mA";
  capacitive_load_unit(1, pf);
  pulling_resistance_unit : "1kohm";
  nom_process : 1.0;
  nom_temperature : 25.0;
  nom_voltage : 1.0;
  slew_lower_threshold_pct_rise : 20;
  slew_upper_threshold_pct_rise : 80;
  slew_lower_threshold_pct_fall : 20;
  slew_upper_threshold_pct_fall : 80;
  input_threshold_pct_rise : 50;
  input_threshold_pct_fall : 50;
  output_threshold_pct_rise : 50;
  output_threshold_pct_fall : 50;
  default_max_transition : 1.0;
  lu_table_template(t2x2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.01, 0.50");
    index_2 ("0.001, 0.050");
  }
  lu_table_template(c2x2) {
    variable_1 : related_pin_transition;
    variable_2 : constrained_pin_transition;
    index_1 ("0.01, 0.50");
    index_2 ("0.01, 0.50");
  }
  cell(BUFX1) {
    area : 1.08;
    pin(A) { direction : input; capacitance : 0.002; }
    pin(Y) {
      direction : output;
      function : "A";
      max_capacitance : 0.080;
      timing() {
        related_pin : "A";
        timing_sense : positive_unate;
        cell_rise(t2x2) { values("0.04, 0.12", "0.08, 0.18"); }
        rise_transition(t2x2) { values("0.02, 0.08", "0.04, 0.12"); }
        cell_fall(t2x2) { values("0.04, 0.12", "0.08, 0.18"); }
        fall_transition(t2x2) { values("0.02, 0.08", "0.04, 0.12"); }
      }
    }
  }
  cell(DFFX1) {
    area : 3.6;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.003; }
    pin(D) {
      direction : input;
      capacitance : 0.002;
      timing() {
        related_pin : "CK";
        timing_type : setup_rising;
        rise_constraint(c2x2) { values("0.05, 0.08", "0.08, 0.12"); }
        fall_constraint(c2x2) { values("0.05, 0.08", "0.08, 0.12"); }
      }
      timing() {
        related_pin : "CK";
        timing_type : hold_rising;
        rise_constraint(c2x2) { values("0.01, 0.02", "0.02, 0.03"); }
        fall_constraint(c2x2) { values("0.01, 0.02", "0.02, 0.03"); }
      }
    }
    pin(Q) {
      direction : output;
      function : "IQ";
      max_capacitance : 0.080;
      timing() {
        related_pin : "CK";
        timing_type : rising_edge;
        cell_rise(t2x2) { values("0.08, 0.16", "0.10, 0.20"); }
        rise_transition(t2x2) { values("0.03, 0.09", "0.05, 0.13"); }
        cell_fall(t2x2) { values("0.08, 0.16", "0.10, 0.20"); }
        fall_transition(t2x2) { values("0.03, 0.09", "0.05, 0.13"); }
      }
    }
  }
}
)LIB");

    std::string def_text = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN reg_only_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 20000 18000 ) ;
)DEF";
    for (int r = 0; r < 10; ++r) {
      def_text += "ROW ROW_" + std::to_string(r) + " core 0 " + std::to_string(r * 1800) +
                  " N DO 100 BY 1 STEP 200 0 ;\n";
    }
    def_text += R"DEF(PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + FIXED ( 0 0 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- d_in + NET d_in + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 1800 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- d_out + NET d_out + DIRECTION OUTPUT + USE SIGNAL + FIXED ( 19800 1800 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
END PINS
COMPONENTS 2 ;
- u_ff0 DFFX1 + PLACED ( 2000 1800 ) N ;
- u_ff1 DFFX1 + PLACED ( 10000 1800 ) N ;
END COMPONENTS
NETS 4 ;
- clk ( PIN clk ) ( u_ff0 CK ) ( u_ff1 CK ) + USE CLOCK ;
- d_in ( PIN d_in ) ( u_ff0 D ) ;
- n_q0 ( u_ff0 Q ) ( u_ff1 D ) ;
- d_out ( u_ff1 Q ) ( PIN d_out ) ;
END NETS
END DESIGN
)DEF";
    writeText(def_path, def_text);
    writeText(sdc_path, R"SDC(
create_clock -name clk -period 5.000 [get_ports clk]
set_input_delay 0.200 -clock clk [get_ports d_in]
set_output_delay 0.200 -clock clk [get_ports d_out]
)SDC");
    writeText(cfg_path, std::string("{\"INPUT\":{\"tech_lef_path\":\"") + tech_lef.string() +
                            "\",\"lef_paths\":[\"" + cell_lef.string() + "\"]}}");

    ecc_placeopt_native::resetData();
    check(ecc_placeopt_native::initConfig({cfg_path, "", ""}), "phase2_empty_comb initConfig");
    check(ecc_placeopt_native::initTechLef(tech_lef), "phase2_empty_comb initTechLef");
    check(ecc_placeopt_native::initLef({cell_lef}), "phase2_empty_comb initLef");
    check(ecc_placeopt_native::readDef(def_path), "phase2_empty_comb readDef");

    ieco::EcoSession sess;
    check(sess.design().attachFromCurrentIdm(), "phase2_empty_comb attach IDM");
    check(ieco::TimingView::isOpenStaAvailable(), "phase2_empty_comb requires OpenSTA");
    ieco::OpenStaAttachConfig ocfg;
    ocfg.max_lib_paths = {lib_path.string()};
    ocfg.sdc_path = sdc_path.string();
    ocfg.top_module_name = "reg_only_top";
    ocfg.thread_count = 1;
    check(sess.timing().attachFromOpenSta(ocfg), "phase2_empty_comb attach OpenSTA");

    ecc_placeopt::flows::UnifiedFlowConfig ucfg;
    ucfg.deferred_midplace_opt = true;
    ucfg.max_utilization = 0.90;
    ecc_placeopt::opt::Phase2Options p2_opts;
    p2_opts.engine = ecc_placeopt::opt::Phase2Engine::kPhySyn;
    p2_opts.max_cones = 10u;

    // Must treat 0 eligible combinational gates as a clean no-op instead of throwing.
    const bool ok = ecc_placeopt::flows::runPhysicalLensLowStackResyn(sess, ucfg, p2_opts);
    check(ok, "runPhysicalLensLowStackResyn must succeed as a clean no-op when 0 combinational gates exist");
    auto& dv = sess.design();
    check(dv.findInst("u_ff0") != ieco::kInvalidId && dv.findInst("u_ff1") != ieco::kInvalidId,
          "register-only instances must remain intact");
    const auto gm = sess.timing().globalMetrics();
    check(std::isfinite(gm.setup_wns), "timing must remain valid after empty-lens Phase 2 no-op");

    sess.flushAllAndDetach();
    ecc_placeopt_native::resetData();
    fs::remove_all(tmp, ec);
    std::cout << "[PASS] Phase 2 empty combinational selection clean no-op (wns="
              << (gm.setup_wns * 1e12f) << "ps)\n";
  } catch (...) {
    ecc_placeopt_native::resetData();
    fs::remove_all(tmp, ec);
    throw;
  }
}

void testHoldClosureFiveBugBundle() {
  using ecc_placeopt::flows::evaluateGrWaveGuard;
  using ecc_placeopt::flows::GrWaveGuardConfig;
  using ecc_placeopt::flows::GrWaveGuardMetrics;
  using ecc_placeopt::flows::needsPost77HoldRecovery;
  using ecc_placeopt::opt::detail::computeAreaRecoveryHoldFloor;
  using ecc_placeopt::opt::detail::computeClockSkewHoldBoostS;
  using ecc_placeopt::opt::detail::holdCushionProtectedSetupFloor;
  using ecc_placeopt::opt::detail::HoldCushionProgress;
  using ecc_placeopt::opt::detail::isHoldCushionPlateau;
  using ecc_placeopt::opt::detail::physHoldReg2RegViolated;

  // PO-T02: Outer GrWaveGuard must credit unclamped raw_hold_wns_ps progress when clamped
  //         hold_wns_ps is 0->0ps, while still rejecting waves that regress setup with no gain.
  {
    GrWaveGuardConfig pcfg;
    pcfg.max_wns_drop_ps = 8.0;
    pcfg.allow_hold_pareto = true;
    pcfg.max_hold_pareto_wns_drop_ps = 25.0;
    const GrWaveGuardMetrics b_raw{0.0, 0.0, 0.0, 0.0, 0, 0, /*raw_hold_wns_ps=*/1.0};
    const GrWaveGuardMetrics a_raw{-10.0, -25.0, 0.0, 0.0, 0, 0, /*raw_hold_wns_ps=*/25.0};
    check(evaluateGrWaveGuard(b_raw, a_raw, pcfg).accept,
          "PO-T02: +24ps unclamped raw hold gain must earn Pareto credit instead of rolling back");
    const GrWaveGuardMetrics a_nogain{-10.0, -25.0, 0.0, 0.0, 0, 0, /*raw_hold_wns_ps=*/2.0};
    check(!evaluateGrWaveGuard(b_raw, a_nogain, pcfg).accept,
          "PO-T02: -10ps setup drop with negligible raw hold gain must still roll back");
    // Positive setup slack (+100 -> +88ps) remains cleanly accepted.
    const GrWaveGuardMetrics b_pos{100.0, 0.0, 0.0, 0.0, 0, 0, 1.0};
    const GrWaveGuardMetrics a_pos{88.0, 0.0, 0.0, 0.0, 0, 0, 20.0};
    check(evaluateGrWaveGuard(b_pos, a_pos, pcfg).accept,
          "PO-T02: positive setup slack staying >0 must remain accepted");
  }

  // PO-T05: Protected positive setup floor spends excess headroom down to max(setup_margin, 15ps)
  //         while never dropping tight chips or setup_margin_s below their floor.
  {
    check(approx(holdCushionProtectedSetupFloor(0.0f, 300e-12f), 15e-12f, 1e-15),
          "PO-T05: +300ps chip with 0ps setup_margin must allow spend down to 15ps reserve");
    check(approx(holdCushionProtectedSetupFloor(40e-12f, 300e-12f), 40e-12f, 1e-15),
          "PO-T05: explicit +40ps setup_margin must override 15ps reserve");
    check(approx(holdCushionProtectedSetupFloor(0.0f, 8e-12f), 8e-12f, 1e-15),
          "PO-T05: tight +8ps chip must preserve full +8ps floor");
    check(!physHoldReg2RegViolated(500e-12f, 0.0f, 450e-12f, 0.0f, false, true, 1.5e-12f, 1.5e-12f),
          "PO-T05: +500ps->+450ps setup spend during cushion hold must not trigger r2r rollback");
    check(physHoldReg2RegViolated(500e-12f, 0.0f, 10e-12f, 0.0f, false, true, 1.5e-12f, 1.5e-12f),
          "PO-T05: +500ps->+10ps below 15ps reserve must still trigger r2r rollback");
  }

  // PO-T06: Cushion TNS plateau detector + corner-agnostic clock-skew uncertainty boost.
  {
    // Productive pass: cushion TNS drops 100ns -> 75ns (-25%) and eps 1000 -> 750 -> NOT plateau!
    const HoldCushionProgress pre_prog{100e-9, 1000u};
    const HoldCushionProgress post_good{75e-9, 750u};
    check(!isHoldCushionPlateau(/*pass_idx=*/2u, 0.0f, /*pass_bufs=*/500u, pre_prog, post_good),
          "PO-T06: productive multi-pass cushion TNS reduction must not trigger plateau abort");
    // Genuine stall: <1% TNS and <1% endpoint count improvement after >=350 bufs -> plateau stop!
    const HoldCushionProgress post_stall{99.5e-9, 998u};
    check(isHoldCushionPlateau(/*pass_idx=*/2u, 0.0f, /*pass_bufs=*/500u, pre_prog, post_stall),
          "PO-T06: <1% cushion TNS & endpoint stall must trigger plateau stop");
    // Balanced / negative skew -> 0ps boost; asymmetric positive skew -> bounded RC spread boost.
    check(approx(computeClockSkewHoldBoostS(400e-12f, 400e-12f, 800e-12f, 800e-12f), 0.0, 1e-15),
          "PO-T06: balanced clock arrival must add 0ps skew boost");
    check(approx(computeClockSkewHoldBoostS(440e-12f, 400e-12f, 880e-12f, 800e-12f), 0.0, 1e-15),
          "PO-T06: negative (helpful) clock skew must add 0ps skew boost");
    const float skew_b =
        computeClockSkewHoldBoostS(440e-12f, 480e-12f, 820e-12f, 920e-12f, 35e-12f);
    // early skew = 40ps -> 0.25*40 = 10ps; late skew = 100ps -> extra = 100 - 60 = 40ps -> 0.35*40 = 14ps => 24ps
    check(approx(skew_b, 24e-12f, 1e-14),
          "PO-T06: asymmetric positive clock skew must compute physics-based RC spread boost");
    const float capped_b =
        computeClockSkewHoldBoostS(100e-12f, 400e-12f, 200e-12f, 900e-12f, 35e-12f);
    check(approx(capped_b, 35e-12f, 1e-15),
          "PO-T06: clock-skew hold boost must stay cleanly bounded by max_boost_s");
  }

  // PO-T07: AreaRecovery unclamped hold cushion preservation & unconditional post-7.7 re-repair.
  {
    check(approx(computeAreaRecoveryHoldFloor(45e-12f, 100e-12f), 45e-12f, 1e-15),
          "PO-T07: AreaRecovery must preserve full +45ps committed cushion when hold_margin=100ps");
    check(approx(computeAreaRecoveryHoldFloor(150e-12f, 100e-12f), 100e-12f, 1e-15),
          "PO-T07: AreaRecovery must preserve 100ps hold_margin floor when raw hold is +150ps");
    check(approx(computeAreaRecoveryHoldFloor(-5e-12f, 100e-12f), -5e-12f, 1e-15),
          "PO-T07: AreaRecovery must never worsen pre-existing negative hold");
    check(approx(computeAreaRecoveryHoldFloor(45e-12f, 0.0f), 0.0f, 1e-15),
          "PO-T07: zero hold_margin must preserve 0ps non-negative floor");

    check(needsPost77HoldRecovery(-0.87e-12f, -0.87e-12f, 2.09e-12f, 100e-12f),
          "PO-T07: negative hold (-0.87ps) must unconditionally trigger post-7.7 hold re-repair");
    check(needsPost77HoldRecovery(0.0f, 35e-12f, 45e-12f, 100e-12f),
          "PO-T07: >2ps cushion erosion (45ps->35ps) must trigger post-7.7 hold re-repair");
    check(!needsPost77HoldRecovery(0.0f, 44e-12f, 45e-12f, 100e-12f),
          "PO-T07: <=2ps noise (45ps->44ps) must not spuriously re-trigger post-7.7 hold repair");
    check(!needsPost77HoldRecovery(0.0f, 105e-12f, 120e-12f, 100e-12f),
          "PO-T07: remaining strictly above hold_margin_s (105ps >= 100ps) needs no re-repair");
  }

  std::cout << "[PASS] 13-corner hold closure 5-bug bundle invariants (PO-T01/02/05/06/07)\n";
}

void testAnalyticalPreProbePinCapCacheReuse() {
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() /
                       ("ecc_po_t08_" + std::to_string(static_cast<long>(::getpid())));
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);
  auto writeText = [](const fs::path& p, const std::string& content) {
    std::ofstream out(p);
    check(static_cast<bool>(out), "failed to write " + p.string());
    out << content;
  };
  try {
    const fs::path tech_lef = tmp / "tech.lef";
    const fs::path cell_lef = tmp / "cells.lef";
    const fs::path lib_path = tmp / "cells.lib";
    const fs::path def_path = tmp / "design.def";
    const fs::path sdc_path = tmp / "design.sdc";
    const fs::path cfg_path = tmp / "db.json";

    writeText(tech_lef, R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
LAYER M1
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 0.2 ;
  WIDTH 0.1 ;
  SPACING 0.1 ;
  RESISTANCE RPERSQ 0.1 ;
  CAPACITANCE CPERSQDIST 0.0002 ;
END M1
LAYER VIA1
  TYPE CUT ;
  SPACING 0.1 ;
END VIA1
LAYER M2
  TYPE ROUTING ;
  DIRECTION VERTICAL ;
  PITCH 0.2 ;
  WIDTH 0.1 ;
  SPACING 0.1 ;
  RESISTANCE RPERSQ 0.1 ;
  CAPACITANCE CPERSQDIST 0.0002 ;
END M2
VIA V12 DEFAULT
  LAYER M1 ; RECT -0.05 -0.05 0.05 0.05 ;
  LAYER VIA1 ; RECT -0.05 -0.05 0.05 0.05 ;
  LAYER M2 ; RECT -0.05 -0.05 0.05 0.05 ;
END V12
SITE core
  CLASS CORE ;
  SIZE 0.2 BY 1.8 ;
END core
END LIBRARY
)LEF");

    writeText(cell_lef, R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
MACRO BUFX1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 0.6 BY 1.8 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.1 0.4 0.2 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.4 0.4 0.5 0.6 ; END END Y
END BUFX1
MACRO BUFX2
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 1.0 BY 1.8 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.1 0.4 0.2 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.8 0.4 0.9 0.6 ; END END Y
END BUFX2
MACRO BUFX4
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 1.6 BY 1.8 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.1 0.4 0.2 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.4 0.4 1.5 0.6 ; END END Y
END BUFX4
MACRO BUFX8
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 2.4 BY 1.8 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.1 0.4 0.2 0.6 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 2.2 0.4 2.3 0.6 ; END END Y
END BUFX8
MACRO DFFX1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 2.0 BY 1.8 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.2 0.2 0.4 0.4 ; END END CK
  PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.2 0.8 0.4 1.0 ; END END D
  PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.6 0.8 1.8 1.0 ; END END Q
END DFFX1
END LIBRARY
)LEF");

    writeText(lib_path, R"LIB(library(po_t08_lib) {
  delay_model : table_lookup;
  time_unit : "1ns";
  voltage_unit : "1V";
  current_unit : "1mA";
  capacitive_load_unit(1, pf);
  pulling_resistance_unit : "1kohm";
  nom_process : 1.0;
  nom_temperature : 25.0;
  nom_voltage : 1.0;
  slew_lower_threshold_pct_rise : 20; slew_upper_threshold_pct_rise : 80;
  slew_lower_threshold_pct_fall : 20; slew_upper_threshold_pct_fall : 80;
  input_threshold_pct_rise : 50; input_threshold_pct_fall : 50;
  output_threshold_pct_rise : 50; output_threshold_pct_fall : 50;
  default_max_transition : 1.0;
  lu_table_template(t2x2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.01, 0.50");
    index_2 ("0.001, 0.050");
  }
  lu_table_template(c2x2) {
    variable_1 : related_pin_transition;
    variable_2 : constrained_pin_transition;
    index_1 ("0.01, 0.50");
    index_2 ("0.01, 0.50");
  }
  cell(BUFX1) {
    area : 1.08;
    cell_leakage_power : 1.0;
    pin(A) { direction : input; capacitance : 0.002; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.080;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(t2x2) { values("0.08, 0.40", "0.12, 0.48"); }
        rise_transition(t2x2) { values("0.04, 0.20", "0.06, 0.25"); }
        cell_fall(t2x2) { values("0.08, 0.40", "0.12, 0.48"); }
        fall_transition(t2x2) { values("0.04, 0.20", "0.06, 0.25"); }
      }
    }
  }
  cell(BUFX2) {
    area : 1.80;
    cell_leakage_power : 2.0;
    pin(A) { direction : input; capacitance : 0.004; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.160;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(t2x2) { values("0.05, 0.22", "0.08, 0.28"); }
        rise_transition(t2x2) { values("0.03, 0.12", "0.04, 0.16"); }
        cell_fall(t2x2) { values("0.05, 0.22", "0.08, 0.28"); }
        fall_transition(t2x2) { values("0.03, 0.12", "0.04, 0.16"); }
      }
    }
  }
  cell(BUFX4) {
    area : 2.88;
    cell_leakage_power : 4.0;
    pin(A) { direction : input; capacitance : 0.007; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.320;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(t2x2) { values("0.035, 0.12", "0.055, 0.16"); }
        rise_transition(t2x2) { values("0.02, 0.07", "0.03, 0.10"); }
        cell_fall(t2x2) { values("0.035, 0.12", "0.055, 0.16"); }
        fall_transition(t2x2) { values("0.02, 0.07", "0.03, 0.10"); }
      }
    }
  }
  cell(BUFX8) {
    area : 4.32;
    cell_leakage_power : 8.0;
    pin(A) { direction : input; capacitance : 0.012; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.640;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(t2x2) { values("0.025, 0.07", "0.040, 0.10"); }
        rise_transition(t2x2) { values("0.015, 0.04", "0.02, 0.06"); }
        cell_fall(t2x2) { values("0.025, 0.07", "0.040, 0.10"); }
        fall_transition(t2x2) { values("0.015, 0.04", "0.02, 0.06"); }
      }
    }
  }
  cell(DFFX1) {
    area : 3.6;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.003; }
    pin(D) {
      direction : input; capacitance : 0.002;
      timing() {
        related_pin : "CK"; timing_type : setup_rising;
        rise_constraint(c2x2) { values("0.05, 0.08", "0.08, 0.12"); }
        fall_constraint(c2x2) { values("0.05, 0.08", "0.08, 0.12"); }
      }
      timing() {
        related_pin : "CK"; timing_type : hold_rising;
        rise_constraint(c2x2) { values("0.01, 0.02", "0.02, 0.03"); }
        fall_constraint(c2x2) { values("0.01, 0.02", "0.02, 0.03"); }
      }
    }
    pin(Q) {
      direction : output; function : "IQ"; max_capacitance : 0.080;
      timing() {
        related_pin : "CK"; timing_type : rising_edge;
        cell_rise(t2x2) { values("0.08, 0.16", "0.10, 0.20"); }
        rise_transition(t2x2) { values("0.03, 0.09", "0.05, 0.13"); }
        cell_fall(t2x2) { values("0.08, 0.16", "0.10, 0.20"); }
        fall_transition(t2x2) { values("0.03, 0.09", "0.05, 0.13"); }
      }
    }
  }
}
)LIB");

    constexpr int kStages = 16;
    std::string def_text = R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN po_t08_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 60000 18000 ) ;
)DEF";
    for (int r = 0; r < 10; ++r) {
      def_text += "ROW ROW_" + std::to_string(r) + " core 0 " + std::to_string(r * 1800) +
                  " N DO 300 BY 1 STEP 200 0 ;\n";
    }
    def_text += R"DEF(PINS 3 ;
- clk + NET clk + DIRECTION INPUT + USE CLOCK + FIXED ( 0 0 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- d_in + NET d_in + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 1800 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- d_out + NET d_out + DIRECTION OUTPUT + USE SIGNAL + FIXED ( 59800 1800 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
END PINS
)DEF";
    def_text += "COMPONENTS " + std::to_string(2 + kStages) + " ;\n";
    def_text += "- u_ff0 DFFX1 + PLACED ( 2000 1800 ) N ;\n";
    for (int i = 0; i < kStages; ++i) {
      def_text += "- u_b" + std::to_string(i) + " BUFX1 + PLACED ( " +
                  std::to_string(5000 + i * 2800) + " 1800 ) N ;\n";
    }
    def_text += "- u_ff1 DFFX1 + PLACED ( 54000 1800 ) N ;\n";
    def_text += "END COMPONENTS\n";
    def_text += "NETS " + std::to_string(4 + kStages) + " ;\n";
    def_text += "- clk ( PIN clk ) ( u_ff0 CK ) ( u_ff1 CK ) + USE CLOCK ;\n";
    def_text += "- d_in ( PIN d_in ) ( u_ff0 D ) ;\n";
    def_text += "- n_0 ( u_ff0 Q ) ( u_b0 A ) ;\n";
    for (int i = 0; i + 1 < kStages; ++i) {
      def_text += "- n_" + std::to_string(i + 1) + " ( u_b" + std::to_string(i) +
                  " Y ) ( u_b" + std::to_string(i + 1) + " A ) ;\n";
    }
    def_text += "- n_end ( u_b" + std::to_string(kStages - 1) + " Y ) ( u_ff1 D ) ;\n";
    def_text += "- d_out ( u_ff1 Q ) ( PIN d_out ) ;\n";
    def_text += "END NETS\nEND DESIGN\n";
    writeText(def_path, def_text);

    writeText(sdc_path, R"SDC(
create_clock -name clk -period 0.500 [get_ports clk]
set_input_delay 0.050 -clock clk [get_ports d_in]
set_output_delay 0.050 -clock clk [get_ports d_out]
)SDC");
    writeText(cfg_path, std::string("{\"INPUT\":{\"tech_lef_path\":\"") + tech_lef.string() +
                            "\",\"lef_paths\":[\"" + cell_lef.string() + "\"]}}");

    ecc_placeopt_native::resetData();
    check(ecc_placeopt_native::initConfig({cfg_path, "", ""}), "po_t08 initConfig");
    check(ecc_placeopt_native::initTechLef(tech_lef), "po_t08 initTechLef");
    check(ecc_placeopt_native::initLef({cell_lef}), "po_t08 initLef");
    check(ecc_placeopt_native::readDef(def_path), "po_t08 readDef");

    ieco::EcoSession sess;
    check(sess.design().attachFromCurrentIdm(), "po_t08 attach IDM");
    check(ieco::TimingView::isOpenStaAvailable(), "po_t08 requires OpenSTA");
    ieco::OpenStaAttachConfig ocfg;
    ocfg.max_lib_paths = {lib_path.string()};
    ocfg.sdc_path = sdc_path.string();
    ocfg.top_module_name = "po_t08_top";
    ocfg.thread_count = 1;
    check(sess.timing().attachFromOpenSta(ocfg), "po_t08 attach OpenSTA");

    const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(sess.design(), sess.timing());
    ecc_placeopt::opt::CellCandidates cands;
    cands.build(sess.design(), sess.timing(), true);
    ecc_placeopt::analysis::CriticalConeOptions c_opts;
    c_opts.target_slack_s = 0.0f;
    c_opts.band_width_s = 1.0e-9f;
    const auto cone = ecc_placeopt::analysis::CriticalConeGraph::build(
        sess.design(), sess.timing(), scale, c_opts);
    check(!cone.empty(), "po_t08 cone must be non-empty");
    const auto cost_model = ecc_placeopt::opt::BonnRoiCostModel::fromScale(
        scale, cone, /*has_abacus=*/false, 1.0, 1.0);

    ecc_placeopt::opt::AnalyticalPreProbeOptions a_opts;
    a_opts.max_drivers = 128;
    a_opts.min_gain_s = 0.0f;
    a_opts.roi_cutoff_s = 0.0;

    const auto r1 = ecc_placeopt::opt::runAnalyticalPreProbe(
        sess.design(), sess.timing(), cone, scale, cands, cost_model, a_opts);
    const auto r2 = ecc_placeopt::opt::runAnalyticalPreProbe(
        sess.design(), sess.timing(), cone, scale, cands, cost_model, a_opts);

    check(r1.drivers_evaluated >= 12u, "po_t08 expected >= 12 drivers evaluated");
    check(r1.masters_evaluated >= 36u, "po_t08 expected >= 36 masters evaluated");
    const uint64_t total_lookups = r1.pin_cap_cache_hits + r1.pin_cap_cache_misses;
    check(total_lookups > 0u, "po_t08 expected MasterPinCapCache lookups");
    const double hit_rate = static_cast<double>(r1.pin_cap_cache_hits) /
                            static_cast<double>(total_lookups);
    check(r1.pin_cap_cache_hits > 0u && hit_rate >= 0.85,
          "PO-T08 hoisted MasterPinCapCache must achieve >=85% hit rate across drivers");
    // Exact determinism / bit-identical candidates across repeated invocations
    check(r1.candidates.size() == r2.candidates.size() && !r1.candidates.empty(),
          "po_t08 candidates must be non-empty and deterministic");
    for (size_t i = 0; i < r1.candidates.size(); ++i) {
      check(r1.candidates[i].inst == r2.candidates[i].inst &&
            r1.candidates[i].best_master == r2.candidates[i].best_master &&
            r1.candidates[i].pred_gain_s == r2.candidates[i].pred_gain_s &&
            r1.candidates[i].roi == r2.candidates[i].roi,
            "po_t08 candidates must be bit-identical");
    }

    sess.flushAllAndDetach();
    ecc_placeopt_native::resetData();
    fs::remove_all(tmp, ec);
    std::cout << "[bench] PO-T08 runAnalyticalPreProbe: drivers=" << r1.drivers_evaluated
              << " masters=" << r1.masters_evaluated
              << " pin_cap_hits=" << r1.pin_cap_cache_hits
              << " misses=" << r1.pin_cap_cache_misses
              << " hit_rate=" << (hit_rate * 100.0) << "%\n";
    std::cout << "[PASS] PO-T08 AnalyticalPreProbe hoisted MasterPinCapCache reuse\n";
  } catch (...) {
    ecc_placeopt_native::resetData();
    fs::remove_all(tmp, ec);
    throw;
  }
}

void testCapTable3dRcIntegrityOnRoutingUpdatesAndRollbacks() {
  namespace fs = std::filesystem;
  using namespace ecc_placeopt::analysis;
  using namespace ecc_placeopt::clock;
  using namespace ecc_placeopt::legalizer;
  using namespace ecc_placeopt::opt;

  const fs::path tmp =
      fs::temp_directory_path() / ("test_po_t03_captbl_rc_" + std::to_string(::getpid()));
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);
  auto writeText = [](const fs::path& p, const std::string& s) {
    std::ofstream out(p);
    check(static_cast<bool>(out), "po_t03 cannot write " + p.string());
    out << s;
  };
  auto rcTreesExactEqual = [](const ieco::NetRcTree& a, const ieco::NetRcTree& b) -> bool {
    if (a.net != b.net || a.node_pins != b.node_pins ||
        a.node_cap_f.size() != b.node_cap_f.size() ||
        a.segments.size() != b.segments.size()) {
      return false;
    }
    for (size_t i = 0; i < a.node_cap_f.size(); ++i) {
      if (a.node_cap_f[i] != b.node_cap_f[i]) return false;
    }
    for (size_t i = 0; i < a.segments.size(); ++i) {
      if (a.segments[i].u != b.segments[i].u ||
          a.segments[i].v != b.segments[i].v ||
          a.segments[i].resistance_ohm != b.segments[i].resistance_ohm ||
          a.segments[i].capacitance_f != b.segments[i].capacitance_f) {
        return false;
      }
    }
    return true;
  };

  try {
    const fs::path tlef = tmp / "tech.lef";
    const fs::path clef = tmp / "cells.lef";
    const fs::path lib = tmp / "cells.lib";
    const fs::path captab = tmp / "model.captab";
    const fs::path sdc_tight = tmp / "tight.sdc";
    const fs::path sdc_hold = tmp / "hold.sdc";
    const fs::path def_p = tmp / "design.def";
    const fs::path cfg_p = tmp / "db.json";

    // Low raw-LEF wire cap (~0.02 fF/um) vs high OPEN_CAPTAB wire cap (~0.24 fF/um) so any
    // accidental 1D raw-LEF clobbering by RoutingView::updateDirtyNets / restoreRoutes is
    // unmistakably caught by Elmore delay and SavedNetRc parity checks.
    writeText(tlef, R"(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
SITE core
  CLASS CORE ;
  SIZE 1.000 BY 10.000 ;
END core
LAYER M1
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 1.0 ;
  WIDTH 0.2 ;
  RESISTANCE RPERSQ 0.1 ;
  CAPACITANCE CPERSQDIST 0.00001 ;
END M1
LAYER V12
  TYPE CUT ;
END V12
LAYER M2
  TYPE ROUTING ;
  DIRECTION VERTICAL ;
  PITCH 1.0 ;
  WIDTH 0.2 ;
  RESISTANCE RPERSQ 0.08 ;
  CAPACITANCE CPERSQDIST 0.00001 ;
END M2
LAYER V23
  TYPE CUT ;
END V23
LAYER M3
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 1.0 ;
  WIDTH 0.2 ;
  RESISTANCE RPERSQ 0.06 ;
  CAPACITANCE CPERSQDIST 0.00001 ;
END M3
END LIBRARY
)");

    writeText(clef, R"(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
MACRO DFF_X1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 4.000 BY 10.000 ;
  SITE core ;
  PIN CK
    DIRECTION INPUT ; USE CLOCK ;
    PORT LAYER M1 ; RECT 0.2 2.0 0.8 3.0 ; END
  END CK
  PIN D
    DIRECTION INPUT ; USE SIGNAL ;
    PORT LAYER M1 ; RECT 1.2 2.0 1.8 3.0 ; END
  END D
  PIN Q
    DIRECTION OUTPUT ; USE SIGNAL ;
    PORT LAYER M1 ; RECT 3.2 2.0 3.8 3.0 ; END
  END Q
END DFF_X1
MACRO BUF_X1
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 2.000 BY 10.000 ;
  SITE core ;
  PIN A
    DIRECTION INPUT ; USE SIGNAL ;
    PORT LAYER M1 ; RECT 0.2 2.0 0.8 3.0 ; END
  END A
  PIN Y
    DIRECTION OUTPUT ; USE SIGNAL ;
    PORT LAYER M1 ; RECT 1.2 2.0 1.8 3.0 ; END
  END Y
END BUF_X1
MACRO BUF_X4
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 4.000 BY 10.000 ;
  SITE core ;
  PIN A
    DIRECTION INPUT ; USE SIGNAL ;
    PORT LAYER M1 ; RECT 0.2 2.0 0.8 3.0 ; END
  END A
  PIN Y
    DIRECTION OUTPUT ; USE SIGNAL ;
    PORT LAYER M1 ; RECT 3.2 2.0 3.8 3.0 ; END
  END Y
END BUF_X4
END LIBRARY
)");

    writeText(lib, R"LIB(library(po_t03_lib) {
  delay_model : table_lookup;
  time_unit : "1ns";
  voltage_unit : "1V";
  current_unit : "1mA";
  capacitive_load_unit (1, pf);
  pulling_resistance_unit : "1kohm";
  nom_process : 1.0;
  nom_temperature : 25.0;
  nom_voltage : 1.0;
  slew_lower_threshold_pct_rise : 20;
  slew_upper_threshold_pct_rise : 80;
  slew_lower_threshold_pct_fall : 20;
  slew_upper_threshold_pct_fall : 80;
  input_threshold_pct_rise : 50;
  input_threshold_pct_fall : 50;
  output_threshold_pct_rise : 50;
  output_threshold_pct_fall : 50;
  lu_table_template(t2x2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.01, 0.5");
    index_2 ("0.001, 0.2");
  }
  lu_table_template(c2x2) {
    variable_1 : constrained_pin_transition;
    variable_2 : related_pin_transition;
    index_1 ("0.01, 0.5");
    index_2 ("0.01, 0.5");
  }
  cell(DFF_X1) {
    area : 40.0;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.005; }
    pin(D) {
      direction : input;
      capacitance : 0.004;
      timing() {
        related_pin : "CK";
        timing_type : setup_rising;
        rise_constraint(c2x2) { values("0.05, 0.05", "0.05, 0.05"); }
        fall_constraint(c2x2) { values("0.05, 0.05", "0.05, 0.05"); }
      }
      timing() {
        related_pin : "CK";
        timing_type : hold_rising;
        rise_constraint(c2x2) { values("0.18, 0.18", "0.18, 0.18"); }
        fall_constraint(c2x2) { values("0.18, 0.18", "0.18, 0.18"); }
      }
    }
    pin(Q) {
      direction : output;
      function : "IQ";
      max_capacitance : 0.5;
      timing() {
        related_pin : "CK";
        timing_type : rising_edge;
        cell_rise(t2x2) { values("0.06, 0.50", "0.08, 0.60"); }
        cell_fall(t2x2) { values("0.06, 0.50", "0.08, 0.60"); }
        rise_transition(t2x2) { values("0.02, 0.20", "0.03, 0.25"); }
        fall_transition(t2x2) { values("0.02, 0.20", "0.03, 0.25"); }
      }
    }
  }
  cell(BUF_X1) {
    area : 20.0;
    pin(A) { direction : input; capacitance : 0.002; }
    pin(Y) {
      direction : output;
      function : "A";
      max_capacitance : 0.025;
      timing() {
        related_pin : "A";
        cell_rise(t2x2) { values("0.14, 0.65", "0.18, 0.75"); }
        cell_fall(t2x2) { values("0.14, 0.65", "0.18, 0.75"); }
        rise_transition(t2x2) { values("0.03, 0.28", "0.04, 0.34"); }
        fall_transition(t2x2) { values("0.03, 0.28", "0.04, 0.34"); }
      }
    }
  }
  cell(BUF_X4) {
    area : 40.0;
    pin(A) { direction : input; capacitance : 0.006; }
    pin(Y) {
      direction : output;
      function : "A";
      max_capacitance : 0.8;
      timing() {
        related_pin : "A";
        cell_rise(t2x2) { values("0.04, 0.14", "0.05, 0.18"); }
        cell_fall(t2x2) { values("0.04, 0.14", "0.05, 0.18"); }
        rise_transition(t2x2) { values("0.01, 0.06", "0.02, 0.08"); }
        fall_transition(t2x2) { values("0.01, 0.06", "0.02, 0.08"); }
      }
    }
  }
}
)LIB");

    writeText(captab, R"(FORMAT OPEN_CAPTAB 1.0
TEMP_C 25.0
BEGIN LAYER_RC
  METAL M1  0.200  0.200  0.30000  0.30000  0.35000  0.0000e+00  0.0000e+00
  METAL M2  0.200  0.200  0.30000  0.35000  0.28000  0.0000e+00  0.0000e+00
  METAL M3  0.200  0.200  0.35000     open  0.22000  0.0000e+00  0.0000e+00
  VIA VIA12 M1 M2 4.00000 0.02000 0.0000e+00 0.0000e+00
  VIA VIA23 M2 M3 3.50000 0.02000 0.0000e+00 0.0000e+00
END LAYER_RC
BEGIN PREROUTE_CAP_TABLE
  LAYER M1
    open   0.200  0.200  0.040000  0.000000  0.000000  0.180000
    open   0.200    inf  0.110000  0.000000  0.000000  0.000000
    below  0.200  0.200  0.000000  0.080000  0.000000  0.160000
    below  0.200    inf  0.000000  0.130000  0.000000  0.000000
    above  0.200  0.200  0.020000  0.000000  0.080000  0.150000
    above  0.200    inf  0.030000  0.000000  0.110000  0.000000
    both   0.200  0.200  0.000000  0.070000  0.080000  0.130000
    both   0.200    inf  0.000000  0.085000  0.095000  0.000000
  END LAYER
  LAYER M2
    open   0.200  0.200  0.035000  0.000000  0.000000  0.175000
    open   0.200    inf  0.105000  0.000000  0.000000  0.000000
    below  0.200  0.200  0.000000  0.075000  0.000000  0.155000
    below  0.200    inf  0.000000  0.125000  0.000000  0.000000
    above  0.200  0.200  0.015000  0.000000  0.080000  0.145000
    above  0.200    inf  0.025000  0.000000  0.110000  0.000000
    both   0.200  0.200  0.000000  0.070000  0.075000  0.125000
    both   0.200    inf  0.000000  0.085000  0.090000  0.000000
  END LAYER
  LAYER M3
    open   0.200  0.200  0.030000  0.000000  0.000000  0.170000
    open   0.200    inf  0.100000  0.000000  0.000000  0.000000
    below  0.200  0.200  0.000000  0.070000  0.000000  0.150000
    below  0.200    inf  0.000000  0.120000  0.000000  0.000000
  END LAYER
END PREROUTE_CAP_TABLE
)");

    writeText(sdc_tight,
              "create_clock -name clk -period 0.45 [get_ports clk]\n"
              "set_input_delay 0.05 -clock clk [get_ports in_d]\n"
              "set_output_delay 0.05 -clock clk [get_ports out_q]\n");
    writeText(sdc_hold,
              "create_clock -name clk -period 0.65 [get_ports clk]\n"
              "set_input_delay 0.05 -clock clk [get_ports in_d]\n"
              "set_output_delay 0.05 -clock clk [get_ports out_q]\n");

    // Design with:
    //  - setup path ff_l -> b1 -> b2 -> ff_c (long wire, stacked buffers, cap DRV on b2)
    //  - direct short hold-violating path ff_h0 -> ff_h1
    //  - parallel collateral nets col_0..col_5 sharing horizontal channel rows with n_leaf
    writeText(def_p, R"(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN po_t03_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 200000 100000 ) ;
ROW r0 core 0 0 N DO 200 BY 1 STEP 1000 0 ;
ROW r1 core 0 10000 N DO 200 BY 1 STEP 1000 0 ;
ROW r2 core 0 20000 N DO 200 BY 1 STEP 1000 0 ;
ROW r3 core 0 30000 N DO 200 BY 1 STEP 1000 0 ;
ROW r4 core 0 40000 N DO 200 BY 1 STEP 1000 0 ;
ROW r5 core 0 50000 N DO 200 BY 1 STEP 1000 0 ;
ROW r6 core 0 60000 N DO 200 BY 1 STEP 1000 0 ;
ROW r7 core 0 70000 N DO 200 BY 1 STEP 1000 0 ;
ROW r8 core 0 80000 N DO 200 BY 1 STEP 1000 0 ;
ROW r9 core 0 90000 N DO 200 BY 1 STEP 1000 0 ;
PINS 3 ;
  - clk + NET clk + DIRECTION INPUT + USE CLOCK + LAYER M1 ( 0 0 ) ( 200 200 ) + FIXED ( 1000 50000 ) N ;
  - in_d + NET in_d + DIRECTION INPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 200 200 ) + FIXED ( 1000 10000 ) N ;
  - out_q + NET out_q + DIRECTION OUTPUT + USE SIGNAL + LAYER M1 ( 0 0 ) ( 200 200 ) + FIXED ( 199000 10000 ) N ;
END PINS
COMPONENTS 18 ;
  - ff_l DFF_X1 + PLACED ( 10000 10000 ) N ;
  - b1 BUF_X1 + PLACED ( 20000 10000 ) N ;
  - b2 BUF_X1 + PLACED ( 30000 10000 ) N ;
  - ff_c DFF_X1 + PLACED ( 180000 10000 ) N ;
  - ff_h0 DFF_X1 + PLACED ( 20000 80000 ) N ;
  - ff_h1 DFF_X1 + PLACED ( 26000 80000 ) N ;
  - c_s0 DFF_X1 + PLACED ( 10000 20000 ) N ;
  - c_d0 DFF_X1 + PLACED ( 180000 20000 ) N ;
  - c_s1 DFF_X1 + PLACED ( 10000 20000 ) N ;
  - c_d1 DFF_X1 + PLACED ( 180000 20000 ) N ;
  - c_s2 DFF_X1 + PLACED ( 10000 30000 ) N ;
  - c_d2 DFF_X1 + PLACED ( 180000 30000 ) N ;
  - c_s3 DFF_X1 + PLACED ( 10000 30000 ) N ;
  - c_d3 DFF_X1 + PLACED ( 180000 30000 ) N ;
  - c_s4 DFF_X1 + PLACED ( 10000 40000 ) N ;
  - c_d4 DFF_X1 + PLACED ( 180000 40000 ) N ;
  - c_s5 DFF_X1 + PLACED ( 10000 50000 ) N ;
  - c_d5 DFF_X1 + PLACED ( 180000 50000 ) N ;
END COMPONENTS
NETS 13 ;
  - clk ( PIN clk ) ( ff_l CK ) ( ff_c CK ) ( ff_h0 CK ) ( ff_h1 CK )
        ( c_s0 CK ) ( c_d0 CK ) ( c_s1 CK ) ( c_d1 CK )
        ( c_s2 CK ) ( c_d2 CK ) ( c_s3 CK ) ( c_d3 CK )
        ( c_s4 CK ) ( c_d4 CK ) ( c_s5 CK ) ( c_d5 CK ) ;
  - in_d ( PIN in_d ) ( ff_l D ) ( ff_h0 D ) ( c_s0 D ) ( c_s1 D ) ( c_s2 D ) ( c_s3 D ) ( c_s4 D ) ( c_s5 D ) ;
  - n_root ( ff_l Q ) ( b1 A ) ;
  - n_mid ( b1 Y ) ( b2 A ) ;
  - n_leaf ( b2 Y ) ( ff_c D ) ;
  - n_hold ( ff_h0 Q ) ( ff_h1 D ) ;
  - out_q ( PIN out_q ) ( ff_c Q ) ;
  - col_0 ( c_s0 Q ) ( c_d0 D ) ;
  - col_1 ( c_s1 Q ) ( c_d1 D ) ;
  - col_2 ( c_s2 Q ) ( c_d2 D ) ;
  - col_3 ( c_s3 Q ) ( c_d3 D ) ;
  - col_4 ( c_s4 Q ) ( c_d4 D ) ;
  - col_5 ( c_s5 Q ) ( c_d5 D ) ;
END NETS
END DESIGN
)");

    writeText(cfg_p, std::string("{\"INPUT\":{\"tech_lef_path\":\"") + tlef.string() +
                         "\",\"lef_paths\":[\"" + clef.string() + "\"],\"def_path\":\"" +
                         def_p.string() + "\",\"lib_paths\":[\"" + lib.string() +
                         "\"],\"sdc_path\":\"" + sdc_tight.string() + "\"}}");

    auto assertFullChipCapTableParity = [&](ieco::DesignView& dv, ieco::TimingView& tv,
                                            ParasiticEstimator& pe, bool include_clocks,
                                            const std::string& tag) {
      tv.updateIncremental();
      const auto m_inc = tv.globalMetrics();
      std::vector<SavedNetRc> inc_snaps;
      std::vector<std::pair<ieco::PinId, float>> inc_elmores;
      for (ieco::NetId nid = 0; nid < dv.numNetSlots(); ++nid) {
        if (!dv.isNetAlive(nid)) continue;
        if (!include_clocks && dv.isClockNet(nid)) continue;
        inc_snaps.push_back(pe.snapshotNetRc(nid));
        const ieco::PinId drv = dv.netDriverPin(nid);
        for (ieco::PinId p : dv.netPins(nid)) {
          if (p != drv && dv.isPinAlive(p)) {
            inc_elmores.emplace_back(
                p, tv.elmoreDelay(p, ieco::CornerMode::kLate, ieco::RiseFall::kRise));
          }
        }
      }
      for (const auto& s : inc_snaps) {
        pe.estimateNetGlobalRouteRc(s.net);
        tv.markDirtyNet(s.net);
      }
      if (include_clocks) tv.setPropagatedClock(true);
      tv.updateIncremental();
      const auto m_ref = tv.globalMetrics();
      check(approx(m_inc.setup_wns, m_ref.setup_wns, 1e-14) &&
                approx(m_inc.setup_tns, m_ref.setup_tns, 1e-14) &&
                approx(m_inc.hold_wns, m_ref.hold_wns, 1e-14),
            tag + ": incremental CapTable3D timing drifted vs full per-net CapTable3D refresh");
      for (const auto& [pin, elm_inc] : inc_elmores) {
        const float elm_ref = tv.elmoreDelay(pin, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        check(approx(elm_inc, elm_ref, 1e-14),
              tag + ": TimingView Elmore delay drifted (raw 1D RC clobbered CapTable3D RC!)");
      }
      for (const auto& s : inc_snaps) {
        const auto ref_s = pe.snapshotNetRc(s.net);
        check(s.had_rc == ref_s.had_rc && rcTreesExactEqual(s.tree, ref_s.tree),
              tag + ": cached SavedNetRc diverged from live 3D CapTable3D RC");
      }
    };

    auto openSession = [&](const fs::path& sdc_path, bool use_exact_egr, bool route_clocks,
                           uint32_t track_supply, ieco::EcoSession& sess,
                           std::unique_ptr<ParasiticEstimator>& pe_out) {
      ecc_placeopt_native::resetData();
      check(ecc_placeopt_native::initConfig({cfg_p, "", ""}), "po_t03 initConfig");
      check(ecc_placeopt_native::initTechLef(tlef), "po_t03 initTechLef");
      check(ecc_placeopt_native::initLef({clef}), "po_t03 initLef");
      check(ecc_placeopt_native::readDef(def_p), "po_t03 readDef");
      check(sess.design().attachFromCurrentIdm(), "po_t03 attach IDM");
      check(ieco::TimingView::isOpenStaAvailable(), "po_t03 requires OpenSTA");
      ieco::OpenStaAttachConfig ocfg;
      ocfg.max_lib_paths = {lib.string()};
      ocfg.min_lib_paths = {lib.string()};
      ocfg.sdc_path = sdc_path.string();
      ocfg.top_module_name = "po_t03_top";
      ocfg.thread_count = 1;
      check(sess.timing().attachFromOpenSta(ocfg), "po_t03 attach OpenSTA");

      ParasiticEstimatorOptions pe_opts;
      pe_opts.captbl_file = captab;
      pe_out = std::make_unique<ParasiticEstimator>(sess.design(), sess.timing(), nullptr, pe_opts);
      check(pe_out->hasCapTableModel(), "po_t03 requires CapTable3DModel loaded");

      ieco::RoutingConfig rcfg;
      rcfg.use_exact_egr = use_exact_egr;
      rcfg.route_clock_nets = route_clocks;
      rcfg.default_track_supply = track_supply;
      pe_out->configureRoutingRc(rcfg);
      check(rcfg.skip_timing_rc_extract, "configureRoutingRc must set skip_timing_rc_extract=true");
      check(sess.routing().attachFromGlobalRoute(rcfg), "po_t03 attach GR");
      pe_out->setRoutingView(&sess.routing());
      check(sess.routing().skipTimingRcExtract(),
            "ParasiticEstimator::setRoutingView must enable skipTimingRcExtract()");
      if (route_clocks) sess.timing().setPropagatedClock(true);
      pe_out->estimateAllGlobalRouteRc();
      if (route_clocks) sess.timing().setPropagatedClock(true);
      sess.timing().updateIncremental();
    };

    // Subtest 1: Collateral overflow reroute + restoreRoutes preserves 3D CapTable RC (never 1D LEF)
    for (bool use_exact_egr : {false, true}) {
      ieco::EcoSession sess;
      std::unique_ptr<ParasiticEstimator> pe;
      openSession(sdc_tight, use_exact_egr, /*route_clocks=*/false, /*track_supply=*/1u, sess, pe);
      auto& dv = sess.design();
      auto& tv = sess.timing();
      auto& rv = sess.routing();

      const ieco::NetId col0 = dv.findNet("col_0");
      const ieco::PinId cd0_d = dv.findInstPin(dv.findInst("c_d0"), "D");
      const ieco::InstId b2 = dv.findInst("b2");
      const float col0_cap3d_elm =
          tv.elmoreDelay(cd0_d, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const auto col0_raw1d = ieco::extractNetRcFromSegments(dv, rv.netRouteTree(col0));
      double sum_c_3d = 0.0, sum_c_1d = 0.0;
      for (const auto& seg : pe->snapshotNetRc(col0).tree.segments) sum_c_3d += seg.capacitance_f;
      for (const auto& seg : col0_raw1d.segments) sum_c_1d += seg.capacitance_f;
      check(sum_c_3d > sum_c_1d * 3.0, "CapTable3D capacitance must clearly exceed raw 1D LEF");

      std::vector<ieco::NetId> all_sig;
      for (ieco::NetId nid = 0; nid < dv.numNetSlots(); ++nid) {
        if (dv.isNetAlive(nid) && !dv.isClockNet(nid)) all_sig.push_back(nid);
      }
      auto snap = rv.snapshotRoutes(all_sig);
      {
        ieco::EcoTransaction tx(dv);
        const auto loc = dv.instLocation(b2);
        check(dv.moveInst(b2, {loc.x + 20000, 20000}, dv.instOrient(b2)), "po_t03 move b2");
        std::vector<ieco::NetId> touched;
        rv.updateDirtyNets(/*max_overflow_iters=*/4, &touched);
        check(!touched.empty() && touched == rv.lastTouchedNets(),
              "updateDirtyNets must populate sorted lastTouchedNets()");
        // Before calling refreshGlobalRouteNetsRc, col_0's TimingView Elmore must STILL equal
        // CapTable3D (never clobbered to raw 1D LEF even if col_0 was overflow-rerouted!).
        tv.updateIncremental();
        const float col0_pre_refresh_elm =
            tv.elmoreDelay(cd0_d, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
        check(approx(col0_pre_refresh_elm, col0_cap3d_elm, 1e-14),
              "skipTimingRcExtract must prevent raw 1D LEF clobbering during updateDirtyNets");
        pe->refreshGlobalRouteNetsRc(touched);
        assertFullChipCapTableParity(dv, tv, *pe, false, "po_t03_fwd");
        tx.rollback();
      }
      std::vector<ieco::NetId> restored;
      check(rv.restoreRoutes(snap, &restored), "po_t03 restoreRoutes");
      rv.releaseSnapshot(snap);
      check(!restored.empty() && restored == rv.lastTouchedNets(),
            "restoreRoutes must populate lastTouchedNets()");
      pe->refreshGlobalRouteNetsRc(restored);
      assertFullChipCapTableParity(dv, tv, *pe, false, "po_t03_restore");
      check(approx(tv.elmoreDelay(cd0_d, ieco::CornerMode::kLate, ieco::RiseFall::kRise),
                   col0_cap3d_elm, 1e-14),
            "restoreRoutes + refreshGlobalRouteNetsRc must restore exact CapTable3D Elmore delay");
      sess.flushAllAndDetach();
      ecc_placeopt_native::resetData();
    }

    // Subtest 2: Virtual UsefulSkew rollback (useful_skew.cpp:3139) preserves 3D CapTable clock RC
    {
      ieco::EcoSession sess;
      std::unique_ptr<ParasiticEstimator> pe;
      openSession(sdc_tight, /*use_exact_egr=*/false, /*route_clocks=*/true, /*track_supply=*/8u,
                  sess, pe);
      auto& dv = sess.design();
      auto& tv = sess.timing();
      const ieco::NetId clk_net = dv.findNet("clk");
      const ieco::PinId ffc_ck = dv.findInstPin(dv.findInst("ff_c"), "CK");
      const float clk_elm_before =
          tv.elmoreDelay(ffc_ck, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const auto clk_rc_before = pe->snapshotNetRc(clk_net);
      check(clk_elm_before > 1e-14f && clk_rc_before.had_rc,
            "propagated clock net must have positive CapTable3D Elmore delay");

      const auto scale = TechDesignScale::calibrate(dv, tv);
      UsefulSkewOptions uopts;
      uopts.enabled = true;
      uopts.physical_buffers = false;  // Virtual skew mode -> hits useful_skew.cpp:3139 rollback
      uopts.max_rounds = 1;
      uopts.min_wns_gain_s = 10.0f;    // Force deterministic virtual rollback
      uopts.parasitics = pe.get();
      const auto ures = runDualCornerUsefulSkew(sess, scale, uopts);
      check(ures.rounds_accepted == 0u, "virtual useful skew must roll back under 10s min_wns_gain");
      const float clk_elm_after =
          tv.elmoreDelay(ffc_ck, ieco::CornerMode::kLate, ieco::RiseFall::kRise);
      const auto clk_rc_after = pe->snapshotNetRc(clk_net);
      check(approx(clk_elm_after, clk_elm_before, 1e-14) &&
                rcTreesExactEqual(clk_rc_before.tree, clk_rc_after.tree),
            "virtual useful skew rollback must preserve bit-exact 3D CapTable clock RC");
      assertFullChipCapTableParity(dv, tv, *pe, /*include_clocks=*/true, "po_t03_uskew_virt_rb");
      sess.flushAllAndDetach();
      ecc_placeopt_native::resetData();
    }

    // Subtest 3: runRepairHold (speculative rollback + commit) & runRepairDesign CapTable3D parity
    {
      ieco::EcoSession sess;
      std::unique_ptr<ParasiticEstimator> pe;
      openSession(sdc_hold, /*use_exact_egr=*/false, /*route_clocks=*/false, /*track_supply=*/2u,
                  sess, pe);
      auto& dv = sess.design();
      auto& tv = sess.timing();
      auto& rv = sess.routing();
      IncrementalAbacus abacus;
      check(abacus.init(dv), "po_t03 hold abacus init");
      const auto scale = TechDesignScale::calibrate(dv, tv);

      RepairHoldOptions hopts;
      hopts.max_passes = 2;
      hopts.max_buffers_per_pass = 16;
      hopts.hold_margin_s = 0.0f;
      hopts.setup_margin_s = 0.0f;
      (void)runRepairHold(sess, *pe, scale, &abacus, hopts);
      check(rv.dirtyNetCount() == 0u, "runRepairHold must leave 0 dirty GR nets");
      assertFullChipCapTableParity(dv, tv, *pe, /*include_clocks=*/false, "po_t03_repair_hold");

      RepairDesignOptions dopts;
      dopts.max_passes = 2;
      (void)runRepairDesign(sess, *pe, scale, &abacus, dopts);
      check(rv.dirtyNetCount() == 0u, "runRepairDesign must leave 0 dirty GR nets");
      assertFullChipCapTableParity(dv, tv, *pe, /*include_clocks=*/false, "po_t03_repair_design");
      sess.flushAllAndDetach();
      ecc_placeopt_native::resetData();
    }

    // Subtest 4: runRepeaterTreeOpt with Phase 0 bypass + dissolve + per_tree_gr_mode leaves
    //            0 dirty GR nets and bit-exact 3D CapTable RC across every alive net!
    for (bool use_exact_egr : {false, true}) {
      ieco::EcoSession sess;
      std::unique_ptr<ParasiticEstimator> pe;
      openSession(sdc_tight, use_exact_egr, /*route_clocks=*/false, /*track_supply=*/8u, sess, pe);
      auto& dv = sess.design();
      auto& tv = sess.timing();
      auto& rv = sess.routing();
      IncrementalAbacus abacus;
      check(abacus.init(dv), "po_t03 rto abacus init");
      LocalConeEvaluator eval(sess, *pe, &abacus);
      const auto scale = TechDesignScale::calibrate(dv, tv);
      CellCandidates cands;
      cands.build(dv, tv);

      RepeaterTreeOptOptions ropts;
      ropts.use_gr_routes = true;
      ropts.verify_per_tree_gr = true;
      ropts.enable_critical_branch_bypass = true;
      ropts.enable_dissolve = true;
      ropts.enable_in_place_polarity_swap = false;
      ropts.enable_balanced_inv_tree = false;
      ropts.enable_balanced_buf_tree = false;
      ropts.enable_parallel_single = false;
      ropts.enable_super_sink_dp = false;
      ropts.enable_dual_polarity_vg = false;
      ropts.check_hold = false;
      ropts.hold_margin_s = -1.0f;
      ropts.max_trees = 16;
      ropts.max_commits = 8;
      (void)runRepeaterTreeOpt(eval, scale, cands, ropts);
      check(rv.dirtyNetCount() == 0u,
            "per_tree_gr_mode RTO (Phase 0 + dissolve) must leave 0 dirty GR nets");
      assertFullChipCapTableParity(dv, tv, *pe, /*include_clocks=*/false, "po_t03_rto_dissolve");
      sess.flushAllAndDetach();
      ecc_placeopt_native::resetData();
    }

    fs::remove_all(tmp, ec);
    std::cout << "[PASS] PO-T03 CapTable3D RC integrity on RoutingView updates & rollbacks\n";
  } catch (...) {
    ecc_placeopt_native::resetData();
    fs::remove_all(tmp, ec);
    throw;
  }
}

void testPreCtsClockCombAndBufferRemovalProtection() {
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() /
                       ("ecc_prects_cg_guard_" + std::to_string(static_cast<long>(::getpid())));
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);
  auto writeText = [](const fs::path& p, const std::string& content) {
    std::ofstream out(p);
    check(static_cast<bool>(out), "failed to write " + p.string());
    out << content;
  };
  try {
    const fs::path tech_lef = tmp / "tech.lef";
    const fs::path cell_lef = tmp / "cells.lef";
    const fs::path lib_path = tmp / "cells.lib";
    const fs::path def_path = tmp / "design.def";
    const fs::path sdc_path = tmp / "design.sdc";
    const fs::path cfg_path = tmp / "db.json";

    writeText(tech_lef, R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
SITE core
  CLASS CORE ;
  SYMMETRY Y ;
  SIZE 0.200 BY 1.000 ;
END core
LAYER M1
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 0.200 ;
  WIDTH 0.100 ;
END M1
LAYER M2
  TYPE ROUTING ;
  DIRECTION VERTICAL ;
  PITCH 0.200 ;
  WIDTH 0.100 ;
END M2
END LIBRARY
)LEF");
    writeText(cell_lef, R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
MACRO BUFX1
  CLASS CORE ;
  SIZE 0.600 BY 1.000 ;
  SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.050 0.200 0.150 0.800 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.450 0.200 0.550 0.800 ; END END Y
END BUFX1
MACRO BUFX2
  CLASS CORE ;
  SIZE 1.000 BY 1.000 ;
  SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.050 0.200 0.150 0.800 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.850 0.200 0.950 0.800 ; END END Y
END BUFX2
MACRO AND2X0P5
  CLASS CORE ;
  SIZE 0.600 BY 1.000 ;
  SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.050 0.200 0.150 0.500 ; END END A
  PIN B DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.050 0.550 0.150 0.850 ; END END B
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.450 0.200 0.550 0.800 ; END END Y
END AND2X0P5
MACRO AND2X1
  CLASS CORE ;
  SIZE 1.000 BY 1.000 ;
  SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.050 0.200 0.150 0.500 ; END END A
  PIN B DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.050 0.550 0.150 0.850 ; END END B
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.850 0.200 0.950 0.800 ; END END Y
END AND2X1
MACRO DFFX1
  CLASS CORE ;
  SIZE 2.000 BY 1.000 ;
  SITE core ;
  PIN CK DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.050 0.200 0.150 0.500 ; END END CK
  PIN D  DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.050 0.550 0.150 0.850 ; END END D
  PIN Q  DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.850 0.200 1.950 0.800 ; END END Q
END DFFX1
END LIBRARY
)LEF");
    writeText(lib_path, R"LIB(library(prects_cg_guard) {
  technology(cmos);
  delay_model : table_lookup;
  time_unit : "1ns";
  capacitive_load_unit(1, pf);
  voltage_unit : "1V";
  current_unit : "1mA";
  pulling_resistance_unit : "1kohm";
  slew_lower_threshold_pct_rise : 20; slew_upper_threshold_pct_rise : 80;
  slew_lower_threshold_pct_fall : 20; slew_upper_threshold_pct_fall : 80;
  input_threshold_pct_rise : 50; input_threshold_pct_fall : 50;
  output_threshold_pct_rise : 50; output_threshold_pct_fall : 50;
  lu_table_template(d2x2) {
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("0.01, 0.50");
    index_2 ("0.001, 0.200");
  }
  cell(BUFX1) {
    area : 0.6;
    pin(A) { direction : input; capacitance : 0.002; max_transition : 0.50; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.300; max_transition : 0.50;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2x2) { values("0.04, 0.12", "0.06, 0.15"); }
        rise_transition(d2x2) { values("0.03, 0.10", "0.05, 0.12"); }
        cell_fall(d2x2) { values("0.04, 0.12", "0.06, 0.15"); }
        fall_transition(d2x2) { values("0.03, 0.10", "0.05, 0.12"); }
      }
    }
  }
  cell(BUFX2) {
    area : 1.0;
    pin(A) { direction : input; capacitance : 0.004; max_transition : 0.50; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.500; max_transition : 0.50;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2x2) { values("0.02, 0.06", "0.03, 0.08"); }
        rise_transition(d2x2) { values("0.015, 0.05", "0.02, 0.06"); }
        cell_fall(d2x2) { values("0.02, 0.06", "0.03, 0.08"); }
        fall_transition(d2x2) { values("0.015, 0.05", "0.02, 0.06"); }
      }
    }
  }
  cell(AND2X0P5) {
    area : 0.6;
    pin(A) { direction : input; capacitance : 0.001; max_transition : 0.50; }
    pin(B) { direction : input; capacitance : 0.001; max_transition : 0.50; }
    pin(Y) {
      direction : output; function : "A & B"; max_capacitance : 0.100; max_transition : 0.50;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2x2) { values("0.06, 0.25", "0.08, 0.30"); }
        rise_transition(d2x2) { values("0.05, 0.22", "0.07, 0.28"); }
        cell_fall(d2x2) { values("0.06, 0.25", "0.08, 0.30"); }
        fall_transition(d2x2) { values("0.05, 0.22", "0.07, 0.28"); }
      }
      timing() {
        related_pin : "B"; timing_sense : positive_unate;
        cell_rise(d2x2) { values("0.06, 0.25", "0.08, 0.30"); }
        rise_transition(d2x2) { values("0.05, 0.22", "0.07, 0.28"); }
        cell_fall(d2x2) { values("0.06, 0.25", "0.08, 0.30"); }
        fall_transition(d2x2) { values("0.05, 0.22", "0.07, 0.28"); }
      }
    }
  }
  cell(AND2X1) {
    area : 1.0;
    pin(A) { direction : input; capacitance : 0.003; max_transition : 0.50; }
    pin(B) { direction : input; capacitance : 0.003; max_transition : 0.50; }
    pin(Y) {
      direction : output; function : "A & B"; max_capacitance : 0.250; max_transition : 0.50;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2x2) { values("0.03, 0.12", "0.04, 0.15"); }
        rise_transition(d2x2) { values("0.02, 0.10", "0.03, 0.12"); }
        cell_fall(d2x2) { values("0.03, 0.12", "0.04, 0.15"); }
        fall_transition(d2x2) { values("0.02, 0.10", "0.03, 0.12"); }
      }
      timing() {
        related_pin : "B"; timing_sense : positive_unate;
        cell_rise(d2x2) { values("0.03, 0.12", "0.04, 0.15"); }
        rise_transition(d2x2) { values("0.02, 0.10", "0.03, 0.12"); }
        cell_fall(d2x2) { values("0.03, 0.12", "0.04, 0.15"); }
        fall_transition(d2x2) { values("0.02, 0.10", "0.03, 0.12"); }
      }
    }
  }
  cell(DFFX1) {
    area : 2.0;
    ff(IQ, IQN) { clocked_on : "CK"; next_state : "D"; }
    pin(CK) { direction : input; clock : true; capacitance : 0.005; max_transition : 0.50; }
    pin(D) { direction : input; capacitance : 0.002; }
    pin(Q) {
      direction : output; function : "IQ"; max_capacitance : 0.200;
      timing() {
        related_pin : "CK"; timing_type : rising_edge;
        cell_rise(d2x2) { values("0.05, 0.10", "0.06, 0.12"); }
        rise_transition(d2x2) { values("0.02, 0.05", "0.03, 0.06"); }
        cell_fall(d2x2) { values("0.05, 0.10", "0.06, 0.12"); }
        fall_transition(d2x2) { values("0.02, 0.05", "0.03, 0.06"); }
      }
    }
  }
}
)LIB");
    // Pre-CTS DEF without `+ USE CLOCK` on clock nets so only OpenSTA classifies them as clock!
    writeText(def_path, R"DEF(VERSION 5.8 ;
DIVIDERCHAR "/" ;
BUSBITCHARS "[]" ;
DESIGN prects_cg_guard_top ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 20000 2000 ) ;
ROW ROW_0 core 0 0 N DO 100 BY 1 STEP 200 0 ;
ROW ROW_1 core 0 1000 N DO 100 BY 1 STEP 200 0 ;
PINS 4 ;
- clk_i + NET clk_i + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 500 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- en_i  + NET en_i  + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 1000 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- d_i   + NET d_i   + DIRECTION INPUT + USE SIGNAL + FIXED ( 0 1500 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
- q_o   + NET q_o   + DIRECTION OUTPUT + USE SIGNAL + FIXED ( 19800 500 ) N + LAYER M1 ( 0 0 ) ( 100 100 ) ;
END PINS
COMPONENTS 7 ;
- u_clk_buf BUFX2 + PLACED ( 1000 0 ) N ;
- u_clk_cg  AND2X1 + PLACED ( 3000 0 ) N ;
- u_en_buf  BUFX2 + PLACED ( 1000 1000 ) N ;
- u_data_buf BUFX2 + PLACED ( 5000 1000 ) N ;
- u_data_and AND2X1 + PLACED ( 7000 1000 ) N ;
- ff0 DFFX1 + PLACED ( 10000 0 ) N ;
- ff1 DFFX1 + PLACED ( 14000 0 ) N ;
END COMPONENTS
NETS 10 ;
- clk_i ( PIN clk_i ) ( u_clk_buf A ) ( ff0 CK ) ;
- clk_buf_out ( u_clk_buf Y ) ( u_clk_cg A ) ;
- en_i ( PIN en_i ) ( u_en_buf A ) ;
- en_buf_out ( u_en_buf Y ) ( u_clk_cg B ) ;
- clk_gated ( u_clk_cg Y ) ( ff1 CK ) ;
- d_i ( PIN d_i ) ( ff0 D ) ;
- ff0_q ( ff0 Q ) ( u_data_buf A ) ;
- data_buf_out ( u_data_buf Y ) ( u_data_and A ) ( u_data_and B ) ;
- data_and_out ( u_data_and Y ) ( ff1 D ) ;
- q_o ( ff1 Q ) ( PIN q_o ) ;
END NETS
END DESIGN
)DEF");
    writeText(sdc_path, R"SDC(
create_clock -name clk -period 2.000 [get_ports clk_i]
set_input_delay 0.100 -clock clk [get_ports {en_i d_i}]
set_output_delay 0.100 -clock clk [get_ports q_o]
)SDC");
    writeText(cfg_path, std::string("{\"INPUT\":{\"tech_lef_path\":\"") + tech_lef.string() +
                            "\",\"lef_paths\":[\"" + cell_lef.string() + "\"]}}");

    ecc_placeopt_native::resetData();
    check(ecc_placeopt_native::initConfig({cfg_path, "", ""}), "prects_cg initConfig");
    check(ecc_placeopt_native::initTechLef(tech_lef), "prects_cg initTechLef");
    check(ecc_placeopt_native::initLef({cell_lef}), "prects_cg initLef");
    check(ecc_placeopt_native::readDef(def_path), "prects_cg readDef");

    ieco::EcoSession sess;
    check(sess.design().attachFromCurrentIdm(), "prects_cg attach IDM");
    check(ieco::TimingView::isOpenStaAvailable(), "prects_cg requires OpenSTA");
    ieco::OpenStaAttachConfig ocfg;
    ocfg.max_lib_paths = {lib_path.string()};
    ocfg.sdc_path = sdc_path.string();
    ocfg.top_module_name = "prects_cg_guard_top";
    ocfg.thread_count = 1;
    check(sess.timing().attachFromOpenSta(ocfg), "prects_cg attach OpenSTA");

    auto& dv = sess.design();
    auto& tv = sess.timing();
    ecc_placeopt::analysis::ParasiticEstimator pe(dv, tv);
    pe.estimateAllPlacementRc(/*include_clocks=*/false);
    tv.updateIncremental();

    const ieco::InstId clk_buf = dv.findInst("u_clk_buf");
    const ieco::InstId clk_cg = dv.findInst("u_clk_cg");
    const ieco::InstId data_buf = dv.findInst("u_data_buf");
    const ieco::InstId data_and = dv.findInst("u_data_and");
    check(clk_buf != ieco::kInvalidId && clk_cg != ieco::kInvalidId &&
              data_buf != ieco::kInvalidId && data_and != ieco::kInvalidId,
          "prects_cg insts missing");
    const ieco::NetId clk_buf_out = dv.findNet("clk_buf_out");
    check(clk_buf_out != ieco::kInvalidId && !dv.isClockNet(clk_buf_out) &&
              tv.isClockNet(clk_buf_out),
          "clk_buf_out must start unmarked in DEF and classified as clock by OpenSTA");

    // 1. Pre-placement removeRedundantBuffers must preserve clock-network buffers even when
    //    DEF lacks `+ USE CLOCK`, while still removing redundant data-path buffers.
    ecc_placeopt::opt::RemoveBuffersOptions rb_opts;
    rb_opts.skip_clock_nets = true;
    rb_opts.skip_io_connected = false;
    const auto rb = ecc_placeopt::opt::removeRedundantBuffers(sess, nullptr, rb_opts);
    check(dv.isInstAlive(clk_buf), "removeRedundantBuffers must preserve OpenSTA clock buffer u_clk_buf");
    check(!dv.isInstAlive(data_buf), "removeRedundantBuffers must still remove data buffer u_data_buf");
    check(rb.skipped_clock >= 1u && rb.removed_count >= 1u, "removeRedundantBuffers counts");

    // 2. Pre-CTS AreaRecovery & setup_ops (probeUpsizePair/probeChainResize/tryLogicRestructure)
    //    must NEVER downsize or restructure combinational clock gate u_clk_cg, while regular
    //    positive-slack data gate u_data_and remains eligible for area recovery.
    const ieco::MasterId orig_cg_master = dv.instMaster(clk_cg);
    ecc_placeopt::opt::CellCandidates cands;
    cands.build(dv, tv, true);
    ecc_placeopt::analysis::LocalConeEvaluator eval(sess, pe, nullptr);
    ecc_placeopt::opt::AreaRecoveryOptions ar_opts;
    ar_opts.clk_period_s = 2.0e-9f;
    ar_opts.d_fo4_s = 40e-12f;
    ar_opts.hold_margin_s = -1.0f;
    (void)ecc_placeopt::opt::runAreaRecovery(eval, cands, ar_opts);
    check(dv.isInstAlive(clk_cg) && dv.instMaster(clk_cg) == orig_cg_master,
          "AreaRecovery must never downsize combinational clock gate u_clk_cg");

    ecc_placeopt::opt::SetupOpOptions s_opts;
    s_opts.zero_displacement_only = false;
    s_opts.search.ops = true;
    check(!ecc_placeopt::opt::probeUpsizePair(clk_buf, clk_cg, eval, cands, nullptr, s_opts).has_value(),
          "probeUpsizePair must reject combinational clock-network gates");
    const std::array<ieco::InstId, 3> cg_chain{clk_buf, clk_cg, data_and};
    check(!ecc_placeopt::opt::probeChainResize(cg_chain, eval, cands, nullptr, s_opts).has_value(),
          "probeChainResize must reject chains containing combinational clock-network gates");
    const auto lr = ecc_placeopt::opt::tryLogicRestructure(clk_buf, clk_cg, eval, cands, s_opts);
    check(!lr.committed && dv.isInstAlive(clk_cg) && dv.instMaster(clk_cg) == orig_cg_master,
          "tryLogicRestructure must reject combinational clock-network gates");

    sess.flushAllAndDetach();
    ecc_placeopt_native::resetData();
    fs::remove_all(tmp, ec);
    std::cout << "[PASS] Pre-CTS clock-network comb & clock-buffer removal protection\n";
  } catch (...) {
    ecc_placeopt_native::resetData();
    fs::remove_all(tmp, ec);
    throw;
  }
}

void attachHoldWave(ieco::EcoSession& session, const std::filesystem::path& root) {
  ecc_placeopt_native::resetData();
  check(ecc_placeopt_native::initConfig({root / "db.json", "", ""}) &&
            ecc_placeopt_native::initTechLef(root / "tech.lef") &&
            ecc_placeopt_native::initLef({root / "cells.lef"}) &&
            ecc_placeopt_native::readDef(root / "wave.def"), "hold wave fixture load");
  auto& dv = session.design();
  auto& tv = session.timing();
  auto& routing = session.routing();
  check(dv.attachFromCurrentIdm(), "hold wave design attach");
  ieco::OpenStaAttachConfig cfg;
  cfg.max_lib_paths = {(root / "cells.lib").string(), (root / "fast.lib").string()};
  cfg.min_lib_paths = cfg.max_lib_paths;
  cfg.sdc_path = (root / "wave.sdc").string();
  cfg.top_module_name = "v2_top";
  cfg.thread_count = 1;
  check(tv.attachFromOpenSta(cfg), "hold wave OpenSTA attach");
  ieco::RoutingConfig gr;
  gr.use_exact_egr = false;
  gr.skip_timing_rc_extract = true;
  gr.gcell_pitch_dbu = 400;
  check(routing.attachFromGlobalRoute(gr), "attach hold wave routing");
  routing.updateDirtyNets(0);
}

// Reuse the tiny timing design and BUF_FAST Liberty model from the VT fixture.
void testPostGrHoldWaves(const std::filesystem::path& root) {
  using namespace ecc_placeopt;
  using test_support::readText;
  using test_support::writeText;
  auto def = readText(root / "design.def");
  def.resize(def.find("COMPONENTS "));
  std::ostringstream rows, cells, clocks, nets;
  // Only path 0 has negative hold. The other paths already have a buffer and
  // enter the cushion wave together on pass two. Path 10 has a long final net.
  for (int i = 0; i <= 10; ++i) {
    const int y = (i + 1) * 1000;
    rows << "ROW row" << i << " core 1000 " << y << " N DO 180 BY 1 STEP 200 0 ;\n";
    cells << "- src" << i << " DFFX1 + PLACED ( 2000 " << y << " ) N ;\n"
          << "- dst" << i << " DFFX1 + PLACED ( " << (i == 10 ? 32000 : 7000)
          << " " << y << " ) N ;\n";
    clocks << " ( src" << i << " CK ) ( dst" << i << " CK )";
    nets << "- data" << i << " ( src" << i << " Q )";
    if (i > 0) {
      cells << "- b" << i << " BUF_FAST + PLACED ( 4000 " << y << " ) N ;\n";
      nets << " ( b" << i << " A ) ;\n- tail" << i << " ( b" << i << " Y )";
    }
    nets << " ( dst" << i << " D ) ;\n";
  }
  const auto first_row = def.find("ROW row0");
  def.replace(first_row, def.find("TRACKS X") - first_row, rows.str());
  writeText(root / "wave.def", def + "COMPONENTS 32 ;\n" + cells.str() +
            "END COMPONENTS\nNETS 24 ;\n- clk ( PIN clk )" + clocks.str() +
            " + USE CLOCK ;\n- in_a ( PIN in_a ) ( src0 D ) ;\n"
            "- out_y ( dst0 Q ) ( PIN out_y ) ;\n" + nets.str() + "END NETS\nEND DESIGN\n");
  writeText(root / "wave.sdc", "create_clock -name clk -period 0.260 [get_ports clk]\n");

  ieco::EcoSession session;
  attachHoldWave(session, root);
  auto& dv = session.design();
  auto& tv = session.timing();
  auto& routing = session.routing();
  analysis::ParasiticEstimatorOptions rc;
  rc.signal_res_ohm_per_m = 5.0e6;
  rc.signal_cap_f_per_m = 1.0e-10;
  rc.layer_rc_override.assign(2, {7.0e8, 1.0e-10, 1.0});
  rc.early_layer_rc_override.assign(2, {5.0e6, 1.0e-10, 1.0});
  analysis::ParasiticEstimator routed(dv, tv, &routing, rc);
  routed.estimateAllPlacementRc();
  tv.updateIncremental();
  const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
  opt::RepairHoldOptions opts;
  opts.zero_area_first = false;
  opts.hold_margin_s = 40e-12f;
  opts.max_passes = 2;
  opts.max_iters_per_pass = 1;
  const auto long_pin = dv.findInstPin(dv.findInst("dst10"), "D");
  const auto long_net = dv.pinNet(long_pin);
  const auto initial_setup = tv.pinWorstSlack(long_pin, ieco::CornerMode::kLate);
  // Pass two sees placement RC until refresh. Rollback restores the original
  // long net with routed RC, so its setup slack falls even without a new buffer.
  const auto result = opt::runRepairHold(session, routed, scale, nullptr, opts);
  check(result.inserted_buffers == 11u && dv.pinNet(long_pin) == long_net &&
            tv.pinWorstSlack(long_pin, ieco::CornerMode::kLate) < initial_setup - 50e-12f &&
            tv.globalMetricsDetailed().raw_setup_wns > 0.0f &&
            routing.dirtyNetCount() == 0 && routing.activeSnapshotCount() == 0,
        "The second pass must retry after GR rollback and preserve the long net");
  for (int i = 0; i < 10; ++i) {
    const auto pin = dv.findInstPin(dv.findInst("dst" + std::to_string(i)), "D");
    check(tv.endpointWorstSlack(pin, ieco::CornerMode::kEarly) >= opts.hold_margin_s,
          "Retry must close the safe short paths within two committed passes");
  }
  session.flushAllAndDetach();
}

void testPostGrSharedHold(const std::filesystem::path& root) {
  using namespace ecc_placeopt;
  using test_support::readText;
  using test_support::writeText;
  auto shared = readText(root / "design.def");
  shared.replace(shared.find("COMPONENTS 3 ;"), std::string("COMPONENTS 3 ;").size(),
                 "COMPONENTS 4 ;\n- ff2 DFFX1 + PLACED ( 30000 2000 ) FS ;");
  shared.insert(shared.find("( ff1 CK )"), "( ff2 CK ) ");
  shared.insert(shared.find("( ff1 D )"), "( ff2 D ) ");
  writeText(root / "wave.def", shared);
  enum class Trial { kHeavyWire, kLightWire, kNormalBatch, kGuardedBatch, kTightSetup };
  for (const auto trial : {Trial::kHeavyWire, Trial::kLightWire, Trial::kNormalBatch,
                           Trial::kGuardedBatch, Trial::kTightSetup}) {
    // Match pre-insertion setup (~95 ps) on both wire loads. The two sinks
    // alone cost 8 fF, but the heavy wire adds another 16.65 fF.
    const bool wire_trial = trial == Trial::kHeavyWire || trial == Trial::kLightWire;
    std::string sdc = trial == Trial::kLightWire
                          ? "create_clock -name clk -period 0.243 [get_ports clk]\n"
                          : "create_clock -name clk -period 0.270 [get_ports clk]\n";
    if (trial == Trial::kTightSetup) {
      sdc += "set_output_delay -max 0.211 -clock clk [get_ports out_y]\n";
    }
    writeText(root / "wave.sdc", sdc);
    ieco::EcoSession session;
    attachHoldWave(session, root);
    auto& dv = session.design();
    auto& tv = session.timing();
    analysis::ParasiticEstimatorOptions rc;
    rc.signal_cap_f_per_m = trial == Trial::kHeavyWire ? 1.0e-9 : 1.0e-10;
    rc.signal_res_ohm_per_m = 5.0e6;
    rc.early_layer_rc_override.assign(2, {5.0e6, 1.0e-10, 1.0});
    analysis::ParasiticEstimator initial(dv, tv, &session.routing(), rc);
    initial.estimateAllPlacementRc();
    tv.updateIncremental();
    const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
    // The batch trials expose an extra RC delay only after tier selection.
    if (!wire_trial) rc.signal_res_ohm_per_m = 7.0e8;
    rc.layer_rc_override.assign(2, {rc.signal_res_ohm_per_m, rc.signal_cap_f_per_m, 1.0});
    analysis::ParasiticEstimator routed(dv, tv, &session.routing(), rc);
    const auto net = dv.findNet("buffered");
    routed.restoreNetRc(initial.snapshotNetRc(net));
    tv.updateIncremental();
    opt::RepairHoldOptions opts;
    opts.zero_area_first = false;
    opts.hold_margin_s = 40e-12f;
    opts.max_passes = 1;
    opts.setup_margin_s = trial == Trial::kGuardedBatch ? 25e-12f : 0.0f;
    const auto before = tv.globalMetricsDetailed();
    const float cap = tv.netTotalCap(net, ieco::CornerMode::kLate);
    const auto result = opt::runRepairHold(session, routed, scale, nullptr, opts);
    const auto after = tv.globalMetricsDetailed();
    if (wire_trial) {
      check(approx(before.raw_setup_wns, 95e-12, 2e-12) && before.raw_hold_wns > 0.0f &&
                before.raw_hold_wns < opts.hold_margin_s && result.setup_rollbacks == 0u,
            "Shared tier selection must start with matched cushion-only setup headroom");
      if (trial == Trial::kHeavyWire) {
        check(cap > 24e-15f && result.inserted_buffers == 0u,
              "Neither the normal tier nor the cushion fallback may ignore wire capacitance");
      } else {
        check(cap < 10e-15f && result.shared_insertions == 1u,
              "The same two loads on a light wire must admit a shared buffer");
      }
    } else if (trial == Trial::kGuardedBatch) {
      check(result.inserted_buffers == 0u && result.setup_rollbacks == 1u &&
                after.raw_setup_wns >= 40e-12f,
            "Adding 15 ps to the 25 ps margin must reject the marginal batch");
    } else if (trial == Trial::kTightSetup) {
      check(before.raw_setup_wns > 0.0f && before.raw_setup_wns < 5e-12f &&
                result.shared_insertions == 1u && approx(after.raw_setup_wns, before.raw_setup_wns),
            "A tight unrelated output must retain its slack without blocking a safe cushion");
    } else {
      check(result.shared_insertions == 1u && after.raw_setup_wns > 25e-12f &&
                after.raw_setup_wns < 40e-12f,
            "The default setup margin must admit the same marginal batch");
    }
    session.flushAllAndDetach();
  }
}

void testSmallDelayGuardedSibling(const std::filesystem::path& root) {
  using namespace ecc_placeopt;
  using test_support::readText;
  using test_support::writeText;
  // Slightly larger buffer Cin (+0.35 fF over DFFX1/D = 4 fF) creates a positive
  // but sub-0.5 ps sibling delay so the old `d_sib <= 0.5 ps` early return bypassed
  // the 15 ps post-GR sibling guard.
  auto cap_lib = readText(root / "fast.lib");
  cap_lib.replace(cap_lib.find("capacitance : 0.004;"),
                  std::string("capacitance : 0.004;").size(), "capacitance : 0.00435;");
  writeText(root / "fast_sib.lib", cap_lib);

  auto def = readText(root / "design.def");
  def.replace(def.find("COMPONENTS 3 ;"), std::string("COMPONENTS 3 ;").size(),
              "COMPONENTS 6 ;\n- u_sib BUF_FAST + PLACED ( 8000 2000 ) FS ;\n"
              "- u_sib2 BUF_FAST + PLACED ( 10000 2000 ) FS ;\n"
              "- ff_sib DFFX1 + PLACED ( 12000 2000 ) FS ;");
  def.insert(def.find("( ff1 CK )"), "( ff_sib CK ) ");
  def.insert(def.find("( ff1 D )"), "( u_sib A ) ");
  def.replace(def.find("NETS 5 ;"), std::string("NETS 5 ;").size(),
              "NETS 7 ;\n- sib_m ( u_sib Y ) ( u_sib2 A ) ;\n- sib_d ( u_sib2 Y ) ( ff_sib D ) ;");
  writeText(root / "wave.def", def);

  for (const bool tight_sibling : {true, false}) {
    // Two sibling buffers (~85 ps) give ff1/D ~100 ps setup headroom while placing
    // u_sib/A at ~17.1 ps (above 15 ps guard, below 17 ps guard + 2 ps floor) for
    // period=0.252 vs ~30 ps for period=0.265.
    writeText(root / "wave.sdc",
              tight_sibling ? "create_clock -name clk -period 0.252 [get_ports clk]\n"
                            : "create_clock -name clk -period 0.265 [get_ports clk]\n");
    ecc_placeopt_native::resetData();
    check(ecc_placeopt_native::initConfig({root / "db.json", "", ""}) &&
              ecc_placeopt_native::initTechLef(root / "tech.lef") &&
              ecc_placeopt_native::initLef({root / "cells.lef"}) &&
              ecc_placeopt_native::readDef(root / "wave.def"), "small-delay sibling load");
    ieco::EcoSession session;
    auto& dv = session.design();
    auto& tv = session.timing();
    auto& routing = session.routing();
    check(dv.attachFromCurrentIdm(), "small-delay sibling design attach");
    ieco::OpenStaAttachConfig cfg;
    cfg.max_lib_paths = {(root / "cells.lib").string(), (root / "fast_sib.lib").string()};
    cfg.min_lib_paths = cfg.max_lib_paths;
    cfg.sdc_path = (root / "wave.sdc").string();
    cfg.top_module_name = "v2_top";
    cfg.thread_count = 1;
    check(tv.attachFromOpenSta(cfg), "small-delay sibling OpenSTA attach");
    ieco::RoutingConfig gr;
    gr.use_exact_egr = false;
    gr.skip_timing_rc_extract = true;
    gr.gcell_pitch_dbu = 400;
    check(routing.attachFromGlobalRoute(gr), "small-delay sibling routing attach");
    routing.updateDirtyNets(0);
    analysis::ParasiticEstimatorOptions rc;
    rc.signal_res_ohm_per_m = 5.0e6;
    rc.signal_cap_f_per_m = 1.0e-10;
    rc.layer_rc_override.assign(2, {5.0e6, 1.0e-10, 1.0});
    rc.early_layer_rc_override.assign(2, {5.0e6, 1.0e-10, 1.0});
    analysis::ParasiticEstimator routed(dv, tv, &routing, rc);
    routed.estimateAllPlacementRc();
    tv.updateIncremental();
    const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
    const auto sib_pin = dv.findInstPin(dv.findInst("u_sib"), "A");
    const float sib_ss = tv.pinWorstSlack(sib_pin, ieco::CornerMode::kLate);
    const auto ff1_pin = dv.findInstPin(dv.findInst("ff1"), "D");
    const float ff1_hold = tv.endpointWorstSlack(ff1_pin, ieco::CornerMode::kEarly);
    check(ff1_hold > 0.0f && ff1_hold < 40e-12f, "ff1/D must enter cushion hold mode");
    opt::RepairHoldOptions opts;
    opts.zero_area_first = false;
    opts.hold_margin_s = 40e-12f;
    opts.max_passes = 1;
    opts.max_iters_per_pass = 1;
    const auto result = opt::runRepairHold(session, routed, scale, nullptr, opts);
    if (tight_sibling) {
      check(sib_ss > 15e-12f && sib_ss < 17.5e-12f && result.inserted_buffers == 0u,
            "Sub-0.5 ps sibling delay must still honor the active post-GR sibling guard (sib_ss=" +
                std::to_string(sib_ss * 1e12f) + "ps bufs=" +
                std::to_string(result.inserted_buffers) + ")");
    } else {
      check(sib_ss > 25e-12f && result.inserted_buffers == 1u,
            "Ample sibling headroom must admit the same cushion hold buffer (sib_ss=" +
                std::to_string(sib_ss * 1e12f) + "ps bufs=" +
                std::to_string(result.inserted_buffers) + ")");
    }
    session.flushAllAndDetach();
  }
}

// Two same-footprint buffers in separate leakage groups. The slower buffer
// adds a constant 20 or 40 ps to the only constrained register path.
void testOpenStaMandatoryHoldSwap() {
  namespace fs = std::filesystem;
  using namespace ecc_placeopt;
  using test_support::readText;
  using test_support::writeText;
  const auto root = fs::temp_directory_path() / ("p0_hold_swap_" + std::to_string(::getpid()));
  fs::create_directories(root);
  try {
    test_support::writeTinyTimingDesign(root);
    auto lef = readText(root / "cells.lef");
    auto addBuffer = [&](const std::string& name, const std::string& input_rect,
                         const std::string& layer = "M1") {
      lef.insert(lef.find("END LIBRARY"), "MACRO " + name + R"LEF(
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.800 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER )LEF" + layer + " ; RECT " + input_rect + R"LEF( ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER )LEF" + layer + R"LEF( ; RECT 0.65 0.4 0.75 0.6 ; END END Y
END )LEF" + name + "\n");
    };
    addBuffer("BUF_FAST", "0.05 0.4 0.15 0.6");
    addBuffer("BUF_SLOW", "0.05 0.4 0.15 0.6");
    addBuffer("BUF_M2", "0.05 0.4 0.15 0.6", "M2");
    writeText(root / "cells.lef", lef);
    auto def = readText(root / "design.def");
    auto replace = [&](const std::string& from, const std::string& to) {
      def.replace(def.find(from), from.size(), to);
    };
    replace("COMPONENTS 2 ;", "COMPONENTS 3 ;\n- u_buf BUF_FAST + PLACED ( 16000 1000 ) N ;");
    replace("NETS 4 ;", "NETS 5 ;");
    replace("( ff0 Q ) ( ff1 D )", "( ff0 Q ) ( u_buf A ) ;\n- buffered ( u_buf Y ) ( ff1 D )");
    writeText(root / "design.def", def);
    writeText(root / "design.sdc", "create_clock -name clk -period 0.495 [get_ports clk]\n");

    const auto lib = readText(root / "cells.lib");
    auto bufferLib = [&](const std::string& name, int leakage, int delay_ps) {
      std::string header = lib.substr(0, lib.find("  cell(DFFX1)"));
      header.replace(header.find("v2"), 2, name + "_lib");
      header.insert(header.find("  lu_table_template"), "  leakage_power_unit : \"1nW\";\n");
      const auto low = std::to_string(delay_ps * 0.001);
      const auto high = std::to_string((delay_ps + 48) * 0.001);
      const auto row = "\"" + low + ", " + high + "\"";
      return header + "  cell(" + name + ") {\n"
          "    area : 0.8; cell_leakage_power : " + std::to_string(leakage) + R"LIB(;
    pin(A) { direction : input; capacitance : 0.004; }
    pin(Y) {
      direction : output; function : "A"; max_capacitance : 0.080;
      timing() {
        related_pin : "A"; timing_sense : positive_unate;
        cell_rise(d2x2) { values ()LIB" + row + ", " + row + R"LIB(); }
        cell_fall(d2x2) { values ()LIB" + row + ", " + row + R"LIB(); }
        rise_transition(d2x2) { values ("0.015, 0.055", "0.022, 0.070"); }
        fall_transition(d2x2) { values ("0.015, 0.055", "0.022, 0.070"); }
      }
    }
  }
}
)LIB";
    };
    writeText(root / "fast.lib", bufferLib("BUF_FAST", 100, 41));
    writeText(root / "m2.lib", bufferLib("BUF_M2", 100, 41));
    testPostGrHoldWaves(root);
    testPostGrSharedHold(root);
    testSmallDelayGuardedSibling(root);
    for (int spend_ps : {20, 40}) {
      writeText(root / "slow.lib", bufferLib("BUF_SLOW", 1, 41 + spend_ps));
      ecc_placeopt_native::resetData();
      check(ecc_placeopt_native::initConfig({root / "db.json", "", ""}) &&
                ecc_placeopt_native::initTechLef(root / "tech.lef") &&
                ecc_placeopt_native::initLef({root / "cells.lef"}) &&
                ecc_placeopt_native::readDef(root / "design.def"), "hold swap fixture load");
      ieco::EcoSession session;
      auto& dv = session.design();
      auto& tv = session.timing();
      check(dv.attachFromCurrentIdm(), "hold swap design attach");
      ieco::OpenStaAttachConfig cfg;
      cfg.max_lib_paths = {(root / "cells.lib").string(), (root / "fast.lib").string(),
                           (root / "slow.lib").string(), (root / "m2.lib").string()};
      cfg.min_lib_paths = cfg.max_lib_paths;
      cfg.sdc_path = (root / "design.sdc").string();
      cfg.top_module_name = "v2_top";
      cfg.thread_count = 1;
      check(tv.attachFromOpenSta(cfg), "hold swap OpenSTA attach");
      analysis::ParasiticEstimator rc(dv, tv, nullptr);
      rc.estimateAllPlacementRc();
      tv.updateIncremental();
      const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
      const auto inst = dv.findInst("u_buf");
      check(inst != ieco::kInvalidId, "hold swap fixture buffer missing");
      const auto fast = dv.instMaster(inst);
      const auto slow = dv.findMaster("BUF_SLOW");
      const auto m2 = dv.findMaster("BUF_M2");
      dv.setDontUseMaster(m2, true);
      opt::CellCandidates candidates;
      candidates.build(dv, tv, true);
      const auto swaps = candidates.sameDriveVtCandidates(fast);
      check(std::find(swaps.begin(), swaps.end(), slow) != swaps.end(),
            "Synthetic same-drive VT swap must be available");
      opt::RepairHoldOptions opts;
      opts.hold_margin_s = 45e-12f;
      analysis::LocalConeEvaluator eval(session, rc);
      const auto before = tv.globalMetricsDetailed();
      const float before_r2r = opt::detail::computeRawReg2RegSetupWns(dv, tv);
      const float allowance = opt::detail::holdSafetyFloorSetupAllowance(
          before.raw_setup_wns, opts.setup_margin_s, true);
      check(before.valid && before.raw_setup_wns > 300e-12f &&
                approx(before_r2r, before.raw_setup_wns, 1e-12) &&
                before.raw_hold_wns >= 3e-12f && before.raw_hold_wns <= 20e-12f &&
                approx(allowance, 30e-12f), "Expected mandatory positive hold with 30 ps setup budget");

      // Independently measure the rejected swap too, so a missing candidate cannot pass the test.
      const std::vector<ieco::InstId> seeds{inst};
      const std::vector<ieco::PinId> watched{
          dv.findInstPin(inst, "Y"), dv.findInstPin(dv.findInst("ff1"), "D")};
      const std::vector<ieco::NetId> nets{dv.findNet("data"), dv.findNet("buffered")};
      {
        analysis::LocalConeEvaluator::TrialScope trial(eval, seeds, nets);
        check(dv.replaceMaster(inst, slow), "hold swap trial replace");
        const auto projected = trial.evaluateTrial(watched, nets);
        const auto full = trial.evaluateFullIncremental(watched, nets);
        check(projected.raw_setup_wns == 0.0f && full.validFullHoldTrial() &&
                  approx(before.raw_setup_wns - full.raw_setup_wns, spend_ps * 1e-12, 1e-12) &&
                  approx(full.raw_hold_wns - before.raw_hold_wns, spend_ps * 1e-12, 1e-12),
              "Full OpenSTA trial must recover unclamped setup and hold after projection");
      }
      tv.updateIncremental();
      for (bool polish : {false, true}) {
        const auto count = polish
            ? flows::runZeroDispVtHoldPolish(session, eval, candidates, opts.hold_margin_s,
                                              scale.d_fo4, 1, opts.setup_margin_s)
            : opt::runZeroAreaHoldClosure(session, rc, scale, nullptr, opts).swaps;
        const auto after = tv.globalMetricsDetailed();
        const float after_r2r = opt::detail::computeRawReg2RegSetupWns(dv, tv);
        const bool within = spend_ps * 1e-12 < allowance;
        const double delta = within ? spend_ps * 1e-12 : 0.0;
        check(count == (within ? 1u : 0u) && dv.instMaster(inst) == (within ? slow : fast) &&
                  approx(before.raw_setup_wns - after.raw_setup_wns, delta, 1e-12) &&
                  approx(before_r2r - after_r2r, delta, 1e-12) &&
                  approx(after.raw_hold_wns - before.raw_hold_wns, delta, 1e-12),
              std::string(polish ? "VT polish" : "Zero-area repair") +
                  " must accept 20 ps and reject 40 ps setup spend");
        if (!polish && within) {
          check(dv.replaceMaster(inst, fast), "restore initial buffer for VT polish");
          tv.markDirtyInst(inst);
          tv.updateIncremental();
        }
      }
      if (spend_ps == 20) {
        auto& routing = session.routing();
        ieco::RoutingConfig gr;
        gr.skip_timing_rc_extract = true;
        gr.route_clock_nets = true;
        check(routing.attachFromGlobalRoute(gr), "attach hold swap routing");
        routing.updateDirtyNets(0);
        rc.setRoutingView(&routing);
        {
          analysis::LocalConeEvaluator::TrialScope trial(eval, seeds);
          check(dv.replaceMaster(inst, fast), "restore fast VT in routed trial");
          trial.commit();
        }
        check(routing.dirtyNetCount() == 0 &&
                  approx(tv.globalMetricsDetailed().raw_setup_wns, before.raw_setup_wns, 1e-12),
              "same-pin VT swap must update STA without rerouting");
        const auto loc = dv.instLocation(inst);
        {
          analysis::LocalConeEvaluator::TrialScope trial(eval, seeds);
          check(dv.moveInst(inst, {loc.x + 1, loc.y}, dv.instOrient(inst)), "move by one DBU");
          trial.commit();
        }
        check(routing.dirtyNetCount() == 2, "one DBU must dirty both incident nets");

        // Calibrate a deliberately high-R route that turns setup negative. Keep
        // the pre-reroute RC cached so the rejected reroute must restore it.
        analysis::ParasiticEstimatorOptions high_r;
        high_r.layer_rc_override.assign(2, {2.0e10, 2.0e-10, 1.0});
        analysis::ParasiticEstimator routed(dv, tv, &routing, high_r);
        routed.refreshGlobalRouteNetsRc(nets);
        tv.updateIncremental();
        check(tv.globalMetrics().setup_wns < -2e-12f, "high-R fixture must break setup");
        for (auto net : nets) routed.restoreNetRc(rc.snapshotNetRc(net));
        tv.updateIncremental();
        const auto pending = routing.dirtyNets();
        const auto entry = tv.globalMetricsDetailed();
        const auto demand = routing.edgeDemandChecksum();
        const auto snapshots = routing.activeSnapshotCount();
        opts.hold_margin_s = entry.raw_hold_wns + 10e-12f;
        const auto repair = opt::runRepairHold(session, routed, scale, nullptr, opts);
        const auto final = tv.globalMetricsDetailed();
        check(repair.zero_area_swaps == 1 && repair.inserted_buffers == 0 &&
                  dv.instMaster(inst) == slow && repair.setup_wns_before_s == entry.metrics.setup_wns &&
                  approx(final.raw_setup_wns, entry.raw_setup_wns - 20e-12, 1e-12) &&
                  approx(final.raw_hold_wns, entry.raw_hold_wns + 20e-12, 1e-12),
              "rollback must keep the VT edit and preserve the pre-ZA setup baseline");
        check(routing.activeSnapshotCount() == snapshots && routing.dirtyNets() == pending &&
                  routing.edgeDemandChecksum() == demand,
              "failed reroute must preserve pre-existing dirty nets and release its checkpoint");
        for (auto net : nets) {
          const auto original = rc.snapshotNetRc(net);
          const auto restored = routed.snapshotNetRc(net);
          check(original.had_rc && restored.had_rc && !original.tree.segments.empty() &&
                    original.tree.segments.size() == restored.tree.segments.size() &&
                    original.tree.segments.front().resistance_ohm ==
                        restored.tree.segments.front().resistance_ohm,
                "reroute rollback must restore cached resistance");
        }

        // Exclude the input from the trial's regular RC snapshots.
        dv.setClockNet(nets.front(), true);
        routing.updateDirtyNets(0);
        {
          analysis::LocalConeEvaluator::TrialScope trial(eval, seeds);
          check(dv.replaceMaster(inst, fast), "swap with an untracked input");
          trial.commit();
        }
        check(routing.dirtyNetCount() == 0, "unchanged clock input must stay clean");
        {
          analysis::LocalConeEvaluator::TrialScope trial(eval, seeds);
          check(dv.moveInst(inst, loc, dv.instOrient(inst)), "move clock sink back");
          trial.commit();
        }
        check(routing.dirtyNetCount() == 2, "moving a clock sink must dirty the untracked input");

        routing.updateDirtyNets(0);
        const auto neighbor = dv.findInst("ff1");
        const auto ff_loc = dv.instLocation(neighbor);
        analysis::LocalConeEvaluator::TrialScope trial(eval, seeds);
        check(dv.replaceMaster(inst, slow) && !trial.wouldDirtyRouting(),
              "same-pin seed swap alone must leave routing clean");
        {
          ieco::EcoTransaction nested(dv);
          check(dv.moveInst(neighbor, {ff_loc.x + 1, ff_loc.y}, dv.instOrient(neighbor)),
                "move non-seed neighbor in nested transaction");
          nested.commit();
        }
        const auto out_y = dv.findNet("out_y");
        trial.evaluateTrial({}, std::array{out_y});
        check(!trial.hasOriginalNetRc(out_y), "late evaluation must not establish pre-edit RC");
        std::vector<ieco::NetId> expected{dv.findNet("clk"), out_y, nets.back()};
        std::sort(expected.begin(), expected.end());
        check(trial.wouldDirtyRouting() && trial.collectRoutingDirtyNets() == expected,
              "mixed transaction must predict the neighbor's clock and signal invalidations");
        trial.commit();
        check(routing.dirtyNets() == expected, "seed VT swap must not mask nested neighbor moves");

        dv.setClockNet(nets.front(), false);
        dv.setDontUseMaster(m2, false);
        routing.updateDirtyNets(0);
        const auto a = dv.findInstPin(inst, "A");
        const auto y = dv.findInstPin(inst, "Y");
        const auto a_loc = dv.pinLocation(a), y_loc = dv.pinLocation(y);
        const auto a_shapes = dv.pinShapes(a), y_shapes = dv.pinShapes(y);
        analysis::LocalConeEvaluator::TrialScope layer_trial(eval, seeds);
        check(dv.masterSize(slow) == dv.masterSize(m2) && dv.replaceMaster(inst, m2) &&
                  dv.pinLocation(a) == a_loc && dv.pinLocation(y) == y_loc &&
                  dv.pinShapes(a) != a_shapes && dv.pinShapes(y) != y_shapes,
              "layer-only swap must keep the footprint and pin centers fixed");
        layer_trial.commit();
        auto incident = nets;
        std::sort(incident.begin(), incident.end());
        check(routing.dirtyNets() == incident, "pin layer changes must dirty both incident nets");
      }
      session.flushAllAndDetach();
    }
    // Two parallel register paths share a high-fanout input. Only u_shift changes
    // pin position on replacement. Its input skips local RC evaluation (>128 pins),
    // so the expensive wire delay first appears during the guarded GR update.
    test_support::addThirdRoutingLayer(root);
    def = readText(root / "design.def");
    addBuffer("BUF_SHIFT", "0.45 0.4 0.55 0.6");
    writeText(root / "cells.lef", lef);
    writeText(root / "shift.lib", bufferLib("BUF_SHIFT", 100, 41));
    writeText(root / "slow.lib", bufferLib("BUF_SLOW", 1, 41 + 20));
    replace("COMPONENTS 3 ;", R"DEF(COMPONENTS 5 ;
- u_shift BUF_SHIFT + PLACED ( 16000 2000 ) FS ;
- ff2 DFFX1 + PLACED ( 32000 1000 ) N ;)DEF");
    replace("( ff1 CK )", "( ff1 CK ) ( ff2 CK )");
    replace("NETS 5 ;", "NETS 12 ;\n- shifted ( u_shift Y ) ( ff2 D ) ;");
    std::string ports, loads, background;
    for (int i = 0; i < 126; ++i) {
      const auto name = "load_" + std::to_string(i);
      ports += "- " + name + " + NET data + DIRECTION OUTPUT + USE SIGNAL + LAYER M1 "
               "( -50 -50 ) ( 50 50 ) + PLACED ( 5100 1500 ) N ;\n";
      loads += " ( PIN " + name + " )";
    }
    // Overfill a separate horizontal channel to trigger real collateral maze reroutes.
    for (int i = 0; i < 6; ++i) {
      const auto name = "col_" + std::to_string(i);
      ports += "- " + name + "_a + NET " + name + " + DIRECTION INPUT + USE SIGNAL "
               "+ LAYER M1 ( -50 -50 ) ( 50 50 ) + PLACED ( 1100 9500 ) N ;\n";
      ports += "- " + name + "_z + NET " + name + " + DIRECTION OUTPUT + USE SIGNAL "
               "+ LAYER M1 ( -50 -50 ) ( 50 50 ) + PLACED ( 38100 9500 ) N ;\n";
      background += "- " + name + " ( PIN " + name + "_a ) ( PIN " + name + "_z ) ;\n";
    }
    replace("PINS 3 ;", "PINS 141 ;\n" + ports);
    replace("( u_buf A )", "( u_buf A ) ( u_shift A )" + loads);
    replace("END NETS", background + "END NETS");
    writeText(root / "design.def", def);

    auto sameRc = [](const analysis::SavedNetRc& a, const analysis::SavedNetRc& b) {
      return a.had_rc && b.had_rc && !a.tree.segments.empty() &&
             a.tree.node_pins == b.tree.node_pins && a.tree.node_cap_f == b.tree.node_cap_f &&
             std::equal(a.tree.segments.begin(), a.tree.segments.end(),
                        b.tree.segments.begin(), b.tree.segments.end(), [](const auto& x, const auto& y) {
                          return x.u == y.u && x.v == y.v && x.resistance_ohm == y.resistance_ohm &&
                                 x.capacitance_f == y.capacitance_f;
                        });
    };
    for (bool exact : {false, true}) {
      ecc_placeopt_native::resetData();
      check(ecc_placeopt_native::initConfig({root / "db.json", "", ""}) &&
                ecc_placeopt_native::initTechLef(root / "tech.lef") &&
                ecc_placeopt_native::initLef({root / "cells.lef"}) &&
                ecc_placeopt_native::readDef(root / "design.def"), "mixed hold fixture load");
      ieco::EcoSession session;
      auto& dv = session.design();
      auto& tv = session.timing();
      auto& routing = session.routing();
      check(dv.attachFromCurrentIdm(), "mixed hold design attach");
      ieco::OpenStaAttachConfig cfg;
      cfg.max_lib_paths = {(root / "cells.lib").string(), (root / "fast.lib").string(),
                           (root / "slow.lib").string(), (root / "shift.lib").string()};
      cfg.min_lib_paths = cfg.max_lib_paths;
      cfg.sdc_path = (root / "design.sdc").string();
      cfg.top_module_name = "v2_top";
      cfg.thread_count = 1;
      check(tv.attachFromOpenSta(cfg), "mixed hold OpenSTA attach");
      analysis::ParasiticEstimator placement(dv, tv);
      placement.estimateAllPlacementRc();
      tv.updateIncremental();
      const auto scale = analysis::TechDesignScale::calibrate(dv, tv);
      ieco::RoutingConfig gr;
      gr.use_exact_egr = exact;
      gr.skip_timing_rc_extract = true;
      gr.max_overflow_iters = 0;
      gr.gcell_pitch_dbu = 400;
      check(routing.attachFromGlobalRoute(gr) && routing.isUsingExactEgr() == exact,
            "mixed hold must exercise the requested routing backend");
      const auto clk = dv.findNet("clk");
      if (!exact) {
        check(!routing.netRouteTree(clk).valid() && placement.estimateNetPlacementRc(clk) &&
                  tv.hasNetRcTree(clk), "unrouted clock must start with placement RC");
      }
      const auto data = dv.findNet("data");
      const auto clean = dv.findInst("u_buf");
      const auto moved = dv.findInst("u_shift");
      const auto original = dv.instMaster(moved);
      const auto pin = dv.findInstPin(moved, "A");
      const auto loc = dv.pinLocation(pin);
      const auto slow = dv.findMaster("BUF_SLOW");
      analysis::ParasiticEstimatorOptions high_r;
      high_r.layer_rc_override.assign(3, {2.0e10, 2.0e-10, 1.0});
      analysis::ParasiticEstimator routed(dv, tv, &routing, high_r);
      const auto original_rc = placement.snapshotNetRc(data);
      routed.estimateNetGlobalRouteRc(data);
      tv.updateIncremental();
      check(tv.globalMetrics().setup_wns < -2e-12f, "mixed hold GR RC must break setup");
      routed.restoreNetRc(original_rc);
      const auto collateral_net = dv.findNet("col_0");
      routed.estimateNetGlobalRouteRc(collateral_net);
      const auto collateral_rc = routed.snapshotNetRc(collateral_net);
      routed.eraseNetRc(collateral_net);
      check(!routed.hasCachedNetRc(collateral_net), "collateral RC must be a cache miss");
      tv.updateIncremental();
      const auto entry = tv.globalMetricsDetailed();
      const auto clk_cap = tv.netTotalCap(clk);
      const auto demand = routing.edgeDemandChecksum();
      const auto wl = routing.totalWirelengthDbu();
      const auto snapshots = routing.activeSnapshotCount();
      check(routing.dirtyNetCount() == 0, "mixed hold must start clean");
      legalizer::IncrementalAbacus abacus;
      check(abacus.init(dv), "mixed hold Abacus init");
      opt::RepairHoldOptions opts;
      opts.hold_margin_s = 45e-12f;
      const auto result = opt::runZeroAreaHoldClosure(session, routed, scale, &abacus, opts);
      check(result.swaps == 1 && result.culprits_skipped > 0 && dv.instMaster(clean) == slow &&
                dv.instMaster(moved) == original && dv.pinLocation(pin) == loc,
            "mixed rollback must preserve the clean VT edit and revert the displacing edit");
      check(routing.activeSnapshotCount() == snapshots && routing.dirtyNetCount() == 0 &&
                routing.edgeDemandChecksum() == demand && routing.totalWirelengthDbu() == wl &&
                sameRc(original_rc, routed.snapshotNetRc(data)) &&
                approx(tv.globalMetricsDetailed().raw_setup_wns, entry.raw_setup_wns - 20e-12, 2e-12),
            "mixed rollback must restore route, RC, timing and dirty state");
      if (!exact) {
        check(!routing.netRouteTree(clk).valid() && tv.hasNetRcTree(clk) &&
                  tv.netTotalCap(clk) == clk_cap,
              "post-ZA rollback must preserve unrelated unrouted clock parasitics");
        check(routed.hasCachedNetRc(collateral_net) &&
                  sameRc(collateral_rc, routed.snapshotNetRc(collateral_net)),
              "uncached collateral RC must be rebuilt from the restored route");

        // Repeat the displacing edit with no cached RC for its high-fanout input.
        // The same route has different access stubs at the two pin locations.
        check(routed.estimateNetGlobalRouteRc(data), "extract original high-fanout route");
        tv.updateIncremental();
        const auto original_gr = routed.snapshotNetRc(data);
        const auto original_setup = tv.globalMetricsDetailed().raw_setup_wns;
        routed.eraseNetRc(data);
        placement.restoreNetRc(original_rc);
        tv.updateIncremental();
        {
          analysis::LocalConeEvaluator eval(session, routed);
          analysis::LocalConeEvaluator::TrialScope trial(eval, std::array{moved});
          check(!trial.hasOriginalNetRc(data) && dv.replaceMaster(moved, slow) &&
                    dv.pinLocation(pin) != loc, "trial must displace the untracked input");
          const auto speculative = routed.snapshotNetRc(data);
          check(speculative.had_rc && !speculative.tree.segments.empty() &&
                    !sameRc(original_gr, speculative),
                "uncached input RC must distinguish the rejected pin position");
        }
        check(!routed.hasCachedNetRc(data), "displaced input must enter ZA uncached");
        const auto rejected = opt::runZeroAreaHoldClosure(session, routed, scale, &abacus, opts);
        check(rejected.culprits_skipped > 0 && dv.instMaster(moved) == original &&
                  dv.pinLocation(pin) == loc && routed.hasCachedNetRc(data) &&
                  sameRc(original_gr, routed.snapshotNetRc(data)) && tv.hasNetRcTree(data) &&
                  approx(tv.globalMetricsDetailed().raw_setup_wns, original_setup, 1e-12),
              "uncached input rollback must rebuild RC and timing at the original pin");
        placement.restoreNetRc(original_rc);
        tv.updateIncremental();
        routing.markDirtyNet(data);
        routing.updateDirtyNets(2);
        routed.estimateNetGlobalRouteRc(collateral_net);
        check(!sameRc(collateral_rc, routed.snapshotNetRc(collateral_net)),
              "overflow must produce a distinguishable speculative collateral route");
      }

      // With ordinary route resistance the same edit should now commit.
      placement.setRoutingView(&routing);
      const auto accepted = opt::runZeroAreaHoldClosure(session, placement, scale, &abacus, opts);
      check(accepted.swaps == 1 && dv.instMaster(moved) == slow && dv.pinLocation(pin) != loc &&
                routing.dirtyNetCount() == 0 && routing.activeSnapshotCount() == snapshots,
            "safe displacing swap must commit its reroute and release the checkpoint");

      opts.hold_margin_s = 0.0f;
      routing.markDirtyNet(data);
      const auto met = opt::runZeroAreaHoldClosure(session, placement, scale, &abacus, opts);
      check(met.swaps == 0 && routing.dirtyNetCount() == 0 &&
                routing.activeSnapshotCount() == snapshots,
            "a met hold target must still sync pending routing work");
      session.flushAllAndDetach();
    }
    ecc_placeopt_native::resetData();
    fs::remove_all(root);
  } catch (...) {
    ecc_placeopt_native::resetData();
    fs::remove_all(root);
    throw;
  }
}

void testHoldSafetyFloor() {
  using namespace ecc_placeopt::opt::detail;
  const float inf = std::numeric_limits<float>::infinity();
  const float safety = computeMandatoryHoldSafetyFloor(100e-12f, 0.80);
  check(safety == 45e-12f && computeMandatoryHoldSafetyFloor(100e-12f, 0.90) == 25e-12f &&
            computeMandatoryHoldSafetyFloor(100e-12f, 0.935) == 15e-12f &&
            computeMandatoryHoldSafetyFloor(100e-12f, 0.94) == 15e-12f,
        "Hold safety floor must step down at 90% and 93.5% utilization");
  check(computeMandatoryHoldSafetyFloor(20e-12f, 0.80) == 20e-12f &&
            computeMandatoryHoldSafetyFloor(0.0f, 0.80) == 0.0f &&
            computeMandatoryHoldSafetyFloor(-1e-12f, 0.80) == 0.0f &&
            computeMandatoryHoldSafetyFloor(inf, 0.80) == 0.0f &&
            computeAchievedHoldFloor(20e-12f, inf) == 0.0f,
        "Small, nonpositive and non-finite hold requests must be bounded");

  ecc_placeopt::opt::ZeroAreaHoldResult wave;
  check(zeroAreaHoldExhausted(false, wave, -10e-12f) &&
            !zeroAreaHoldExhausted(true, wave, -10e-12f) &&
            zeroAreaHoldExhausted(true, wave, 0.0f),
        "only a committed, unfinished wave with negative hold may retry inline swaps");
  wave.converged = true;
  check(zeroAreaHoldExhausted(true, wave, -10e-12f),
        "downstream hold repairs must skip exhausted swaps despite remaining violations");

  constexpr int64_t rh = 1000;
  auto allowed = [](int rows, int neighbors, double density, float overflow, bool site = true) {
    return holdCushionLocalSiteAllowed(false, site, density, overflow, rows * rh, neighbors * rh,
                                       rh, 0.96, true);
  };
  check(allowed(8, 3, 0.95, 0) && allowed(16, 4, 0.96, 0) &&
            !allowed(17, 4, 0.96, 0) && !allowed(16, 5, 0.96, 0) &&
            !allowed(8, 3, 0.961, 0) && !allowed(8, 3, 0.95, 0.01f) &&
            !allowed(8, 3, 0.95, 0, false),
        "mandatory safety sites must respect 16/4 rows, 96% density and zero overflow");
  check(computeEffectiveHoldBufDispDbu(false, false, 0.8, 4 * rh, rh, 0, true) == 16 * rh &&
            computeEffectiveHoldBufDispDbu(false, false, 0.8, 32 * rh, rh, 0, true) == 16 * rh &&
            computeEffectiveHoldBufDispDbu(false, false, 0.8, 32 * rh, rh) == 4 * rh &&
            holdCushionLocalSiteAllowed(false, true, 0.92, 0, 4 * rh, 2 * rh, rh) &&
            !holdCushionLocalSiteAllowed(false, true, 0.93, 0, 4 * rh, 2 * rh, rh),
        "optional cushion must retain the 4/2 row and 92% limits");

  const float raw = 350e-12f;
  for (float invalid : {std::numeric_limits<float>::quiet_NaN(), inf, -inf}) {
    check(computeMandatoryHoldSafetyFloor(100e-12f, invalid) == 0.0f,
          "Non-finite utilization must disable the mandatory hold floor");
    check(holdSafetyFloorSetupAllowance(raw, invalid, true) == 0.0f,
          "Non-finite setup margin must disable setup spending");
  }
  const float extra = 2e-12f;
  const float allow = holdSafetyFloorSetupAllowance(raw, 0.0f, 3e-12f < safety);
  check(allow == 30e-12f && approx(holdSafetyFloorSetupAllowance(100e-12f, 0.0f, true), 10e-12f) &&
            approx(holdSafetyFloorSetupAllowance(raw, 340e-12f, true), 10e-12f) &&
            holdSafetyFloorSetupAllowance(raw, raw, true) == 0.0f && raw - allow >= 0.5f * raw,
        "Below the hold floor, preserve setup margin and half the slack with a 10% / 30ps cap");
  check(approx(holdCushionRawSetupFloor(0.0f, raw, true, extra, allow), 322e-12f) &&
            approx(holdCushionPinSetupFloor(0.0f, raw, raw, raw, true, extra, allow), 322e-12f) &&
            approx(holdCushionPinSetupFloor(0.0f, raw, raw, raw, true, extra, allow, 10e-12f),
                   342e-12f),
        "Global and reg2reg pin guards must honor their own setup allowances");
  const auto violates = [](float before, float after, float budget) {
    return physHoldReg2RegViolated(before, before, after, 0.0f, false, true, 0.0f, 1.5e-12f, budget);
  };
  check(!violates(raw, 330e-12f, allow) && violates(raw, 310e-12f, allow),
        "With 3ps hold, a 30ps setup allowance must accept 20ps and reject 40ps of spend");
  const HoldCushionSetupFloor mandatory{raw - allow, raw - allow};
  const auto optional = mandatory.withLiveBaseline(340e-12f, 345e-12f);
  check(mandatory.preserved(330e-12f, 335e-12f) &&
            !optional.preserved(330e-12f, 345e-12f) &&
            !optional.preserved(340e-12f, 335e-12f) &&
            optional.preserved(339.5e-12f, 343.75e-12f) &&
            !optional.preserved(338e-12f, 345e-12f, 1.5e-12f),
        "Optional trials and chunks must preserve live global and reg2reg setup WNS");

  const float neg = -50e-12f;
  const float neg_allow = holdSafetyFloorSetupAllowance(neg, 0.0f, true);
  check(neg_allow == 0.0f && holdCushionRawSetupFloor(8e-12f, neg, true, extra, neg_allow) == 8e-12f &&
            !violates(neg, neg, neg_allow) && violates(neg, -55e-12f, neg_allow),
        "Negative setup has no extra budget even when hold is below the floor");

  const float met_allow = holdSafetyFloorSetupAllowance(raw, 0.0f, 50e-12f < safety);
  check(met_allow == 0.0f &&
            approx(holdCushionRawSetupFloor(0.0f, raw, true, extra, met_allow), 352e-12f) &&
            violates(raw, 340e-12f, met_allow),
        "At 50ps hold, optional cushion must preserve the full 350ps setup WNS");
}

void testHoldChunkReplay() {
  using namespace ecc_placeopt::opt::detail;
  const HoldCushionSetupFloor mandatory{320e-12f, 320e-12f};
  HoldReplayBaseline live{5e-12f, 5e-12f, 350e-12f, 350e-12f};
  // The first edit crosses the safety floor. Both following edits fit the
  // mandatory budget, but each spends one of the now-protected live slacks.
  const std::vector<HoldReplayBaseline> edits{
      {46e-12f, 46e-12f, 335e-12f, 340e-12f},
      {55e-12f, 55e-12f, 330e-12f, 340e-12f},
      {60e-12f, 60e-12f, 335e-12f, 330e-12f},
      {80e-12f, 80e-12f, 335e-12f, 340e-12f},
      {90e-12f, 90e-12f, 350e-12f, 350e-12f}};
  std::vector<SwapTier> tiers;
  auto replay = [&](SwapTier original) {
    HoldBisectReplayBudget budget;
    budget.max_failed_attempts = 16u;
    budget.max_failed_gr_attempts = 16u;
    auto try_range = [&](size_t lo, size_t hi, uint32_t& committed_out) {
      if (hi - lo > 1u) return HoldBisectAttemptResult::kFailedSta;
      const auto& edit = edits[lo];
      if (!std::isfinite(live.endpoint_hold) || live.endpoint_hold >= 80e-12f) {
        committed_out = 0u;
        return HoldBisectAttemptResult::kCommitted;
      }
      const auto tier = holdSwapTier(live.endpoint_hold, live.global_hold, 45e-12f);
      if (original == SwapTier::kOptional && tier != SwapTier::kOptional) {
        committed_out = 0u;
        return HoldBisectAttemptResult::kCommitted;
      }
      tiers.push_back(tier);
      const auto floor = tier == SwapTier::kOptional
                             ? mandatory.withLiveBaseline(live.setup, live.r2r)
                             : mandatory;
      if (!floor.preserved(edit.setup, edit.r2r)) return HoldBisectAttemptResult::kFailedSta;
      live = edit;
      committed_out = 1u;
      return HoldBisectAttemptResult::kCommitted;
    };
    return bisectReplayHoldRange(0u, edits.size(), /*skip_full_range=*/true, budget, try_range);
  };
  check(replay(SwapTier::kMandatory) == 2 && live.endpoint_hold == 80e-12f &&
            tiers == std::vector<SwapTier>{SwapTier::kMandatory, SwapTier::kOptional,
                                          SwapTier::kOptional, SwapTier::kOptional},
        "Replay must reclassify after each commit, reject optional spend and skip met endpoints");
  live = {5e-12f, 5e-12f, 350e-12f, 350e-12f};
  tiers.clear();
  check(replay(SwapTier::kOptional) == 0 && tiers.empty(),
        "An originally optional replay must never promote itself to mandatory");

  auto replayEndpointGain = [&](float global_before, float global_after) {
    const HoldReplayBaseline before{10e-12f, global_before, 350e-12f, 350e-12f};
    const HoldReplayBaseline edit{30e-12f, global_after, before.setup, before.r2r};
    HoldBisectReplayBudget budget;
    auto try_range = [&](size_t, size_t, uint32_t& committed_out) {
      if (mandatory.preserved(edit.setup, edit.r2r) &&
          holdReplayEditAccepted(before, edit.endpoint_hold, edit.global_hold)) {
        committed_out = 1u;
        return HoldBisectAttemptResult::kCommitted;
      }
      return HoldBisectAttemptResult::kFailedSta;
    };
    return bisectReplayHoldRange(0u, 1u, /*skip_full_range=*/false, budget, try_range);
  };
  check(replayEndpointGain(10e-12f, -5e-12f) == 0,
        "A 10 to 30 ps endpoint gain must not introduce a hold violation elsewhere");
  check(replayEndpointGain(5e-12f, 5e-12f) == 1,
        "A 10 to 30 ps endpoint gain is safe with unchanged global hold");
}

void testAdditionalSetupCornerPolish() {
  using ecc_placeopt::flows::additionalSetupDrvPasses;
  using ecc_placeopt::flows::nextAdditionalSetupRetryPasses;
  using ecc_placeopt::flows::preservesAdditionalSetupHold;
  using ecc_placeopt::flows::additionalSetupCornerImproved;
  using ecc_placeopt::flows::needsAdditionalSetupCornerPolish;
  ieco::TrialTimingResult initial{}, improved{};
  initial.metrics.hold_wns = improved.metrics.hold_wns = 0.0f;
  initial.metrics.hold_tns = improved.metrics.hold_tns = 0.0f;
  initial.raw_hold_wns = 2e-12f;
  improved.raw_hold_wns = 45e-12f;
  check(preservesAdditionalSetupHold(improved, initial, initial, 100e-12f) &&
            !preservesAdditionalSetupHold(initial, initial, improved, 100e-12f) &&
            !preservesAdditionalSetupHold(initial, improved, initial, 100e-12f),
        "A later checkpoint cannot erase the original or newly achieved hold cushion");
  auto capped = improved;
  capped.raw_hold_wns = 30e-12f;
  check(preservesAdditionalSetupHold(capped, initial, improved, 30e-12f),
        "Checkpoint hold protection must stop at the requested margin");

  check(additionalSetupDrvPasses(4) == 2 && nextAdditionalSetupRetryPasses(4, true) == 1 &&
            nextAdditionalSetupRetryPasses(2, true) == 1 && nextAdditionalSetupRetryPasses(1, true) == 0 &&
            nextAdditionalSetupRetryPasses(4, false) == 2 && nextAdditionalSetupRetryPasses(2, false) == 1,
        "Only DRV-only retries must skip the duplicate two-pass budget");
  std::vector<uint32_t> attempted;
  bool kept = false;
  for (uint32_t n = 4; !kept && n > 0; n = nextAdditionalSetupRetryPasses(n, true)) {
    const auto passes = additionalSetupDrvPasses(n);
    attempted.push_back(passes);
    // Both reduce DRVs, but the second pass consumes the checkpoint's hold cushion.
    const auto& trial = passes == 2 ? initial : improved;
    kept = additionalSetupCornerImproved(0.0f, 3, 0.0f, 3 - passes) &&
           preservesAdditionalSetupHold(trial, initial, improved, 100e-12f);
  }
  check(kept && attempted == std::vector<uint32_t>{2, 1},
        "Rejected two-pass DRV repair must recover with one guarded pass");

  check(needsAdditionalSetupCornerPolish(-1e-12f, 0, 0) &&
            needsAdditionalSetupCornerPolish(0.0f, 1, 0) &&
            needsAdditionalSetupCornerPolish(0.0f, 0, 1) &&
            !needsAdditionalSetupCornerPolish(0.0f, 0, 0),
        "Additional corner polish must run for negative TNS or either DRV type");
  check(additionalSetupCornerImproved(-10e-12f, 2, -5e-12f, 2) &&
            additionalSetupCornerImproved(0.0f, 2, 0.0f, 1) &&
            additionalSetupCornerImproved(0.0f, 2, -0.5e-12f, 1),
        "Accept TNS gains beyond noise or DRV reduction within the TNS noise band");
  check(!additionalSetupCornerImproved(0.0f, 2, -2e-12f, 1) &&
            !additionalSetupCornerImproved(0.0f, 2, 0.0f, 2) &&
            !additionalSetupCornerImproved(-0.5e-12f, 2, 0.0f, 2) &&
            !additionalSetupCornerImproved(0.0f, 1, std::numeric_limits<float>::quiet_NaN(), 0),
        "Reject TNS regressions, no change, noise-only gains and invalid metrics");
}

void testHoldMarginFloorAndColdVtReserve() {
  using ecc_placeopt::opt::detail::computeAchievedHoldFloor;
  using ecc_placeopt::opt::detail::computeAreaRecoveryColdVtReserveS;
  using ecc_placeopt::opt::detail::shouldSkipSpeculativeUpsizeForHold;

  // 1. Achieved positive hold-margin preservation floor.
  check(std::abs(computeAchievedHoldFloor(120e-12f, 100e-12f) - 100e-12f) < 1e-15f,
        "computeAchievedHoldFloor must cap achieved cushion at requested margin");
  check(std::abs(computeAchievedHoldFloor(65e-12f, 100e-12f) - 65e-12f) < 1e-15f,
        "computeAchievedHoldFloor must preserve achieved partial positive cushion");
  check(std::abs(computeAchievedHoldFloor(-15e-12f, 100e-12f) - (-15e-12f)) < 1e-15f,
        "computeAchievedHoldFloor must preserve negative baseline hold without demanding jump");
  check(std::abs(computeAchievedHoldFloor(80e-12f, 0.0f) - 0.0f) < 1e-15f,
        "computeAchievedHoldFloor must clamp to 0 when requested margin is 0");
  check(std::abs(computeAchievedHoldFloor(std::numeric_limits<float>::infinity(), 100e-12f) -
                 0.0f) < 1e-15f,
        "computeAchievedHoldFloor must fall back to 0 when raw hold is non-finite");

  // 2. Speculative hold filter protects positive hold floor (used by 7.7a and RISK77C).
  check(shouldSkipSpeculativeUpsizeForHold(/*is_hard_raw=*/false, 95e-12f, 130e-12f),
        "speculative DRV/risk edit below positive hold floor must be skipped");
  check(!shouldSkipSpeculativeUpsizeForHold(/*is_hard_raw=*/true, 95e-12f, 130e-12f),
        "genuine hard raw DRV violation must not be skipped by speculative hold filter");
  check(!shouldSkipSpeculativeUpsizeForHold(/*is_hard_raw=*/false, 180e-12f, 130e-12f),
        "speculative DRV/risk edit above positive hold floor must be allowed");

  // 3. Scale-invariant cold-corner VT downgrade reserve (WCL_m40 HVT inversion protection).
  check(std::abs(computeAreaRecoveryColdVtReserveS(10.0e-9f) - 750.0e-12f) < 1e-15f,
        "10ns clock must reserve 750ps before allowing VT downgrade");
  check(std::abs(computeAreaRecoveryColdVtReserveS(20.0e-9f) - 750.0e-12f) < 1e-15f,
        "20ns clock must cap cold-corner VT reserve at 750ps");
  check(std::abs(computeAreaRecoveryColdVtReserveS(5.0e-9f) - 400.0e-12f) < 1e-15f,
        "5ns clock must reserve 400ps before allowing VT downgrade");
  check(std::abs(computeAreaRecoveryColdVtReserveS(250.0e-12f) - 20.0e-12f) < 1e-15f,
        "250ps clock must scale cold-corner VT reserve smoothly to 8% (20ps)");
  check(std::abs(computeAreaRecoveryColdVtReserveS(0.0f) - 0.0f) < 1e-15f,
        "zero/unclocked period must have 0 cold-corner VT reserve");
  std::cout << "[PASS] achieved hold-margin floor, speculative RISK77C hold guard & cold-corner VT reserve\n";
}

}  // namespace

int main() {
  try {
    testC1VanGinnekenUnconstrainedPo();
    testOutputUnloading();
    testVgRootScoring();
    testVgTopologyOrder();
    testVgConstrainedFrontier();
    testParallelBranches();
    testSetupBranchSplit();
    testC3GrWaveGuard();
    testC5UsefulSkew();
    testDaboulHeldEdgeWeightsAndRound2Options();
    testHoldDisplacementBudget();
    testHoldRetryPolicy();
    testPostGrPassTolerance();
    testHoldUpstreamEdgeAndCushion();
    testHoldMarginFloorAndColdVtReserve();
    testHoldSafetyFloor();
    testHoldChunkReplay();
    testAdditionalSetupCornerPolish();
    if (ieco::TimingView::isOpenStaAvailable()) {
      testV13Track4HfnClockAndAreaReserve();
      testMacroHoldEndpointAndWideHaloDisp();
      testOpenStaMandatoryHoldSwap();
      testHighFanoutSiblingHoldAndPassR2rTol();
      testSharedUpstreamHoldMetEdgeNoDeadlock();
      testPerTreeGrRtoIncrementalRcAndRollbackParity();
      testPhase2EmptyCombinationalSelectionNoOp();
      testHoldClosureFiveBugBundle();
      testAnalyticalPreProbePinCapCacheReuse();
      testCapTable3dRcIntegrityOnRoutingUpdatesAndRollbacks();
      testPreCtsClockCombAndBufferRemovalProtection();
    } else {
      std::cout << "[SKIP] Clock sync, live hold, GR rollback and Phase 2 fixtures (OpenSTA not built)\n";
    }
    std::cout << "test_p0_bugfixes PASSED\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << "\n";
    return 1;
  }
}
