// SPDX-License-Identifier: MIT
// Scaling & Functional Regression Suite for Mega-Fanout HFN / Resyn / Buffer Insertion:
//   Test 1 (PO-PHYSYN-07 Route-B):
//     1a. 265,000-sink single mega-fanout Steiner net + excluded clock/dont_touch/INOUT nets:
//         verifies O(F) build_segment_count_topology & build_segment_count_commit_request.
//     1b. 50,000-net chip with 200 active segments:
//         verifies O(N_nets + E) topology build & commit projection (no O(N_seg*N_net) or O(S*E)).
//   Test 2 (PO-PHYSYN-07 Route-A):
//     2a. Normal <=128-sink net preserves eager downstream_pin_ids identically.
//     2b. 20,000-sink deep spine Steiner tree (worst-case quadratic memory trap):
//         verifies O(F) build_candidate_set without quadratic RAM, deferred downstream_pin_ids,
//         and exact lazy downstream sink recovery in build_buffer_commit_request.
//   Test 3 (PO-PHYSYN-06 + phase2_lens + ObstacleProjector):
//     Live OpenSTA + IncrementalAbacus design containing:
//       - 10,000-sink live broadcast net (driver on critical path)
//       - 2,000 FIXED obstacle cells across the core
//       - Normal FO=4 skewed critical cone (1 critical branch + 3 heavy non-critical loads)
//     Verifies NetProtectionCache exact equivalence & O(F) scan speed, sub-second
//     captureLowStackPhysicalLens, sub-second runBatchedLowStackDecomposer that skips
//     mega-fanout receiver isolation while still isolating the normal FO=4 cone cleanly
//     with WNS improvement and legal placement.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_set>
#include <vector>

#include "PlaceDBTiming.h"
#include "PlaceoptSession.h"
#include "ecc_placeopt/analysis/local_cone_evaluator.hpp"
#include "ecc_placeopt/analysis/parasitic_estimator.hpp"
#include "ecc_placeopt/analysis/tech_design_scale.hpp"
#include "ecc_placeopt/db/abc_bridge/cone_extractor.hpp"
#include "ecc_placeopt/legalizer/incremental_abacus.hpp"
#include "ecc_placeopt/legalizer/placement_checker.hpp"
#include "ecc_placeopt/ops/buffer_insertion/buffer_commit.h"
#include "ecc_placeopt/ops/buffer_insertion/candidate_set.h"
#include "ecc_placeopt/ops/buffer_insertion/segment_count_commit.h"
#include "ecc_placeopt/ops/buffer_insertion/segment_count_topology.h"
#include "ecc_placeopt/opt/candidates/cell_candidates.hpp"
#include "ecc_placeopt/opt/resyn/and_or_path_restructurer.hpp"
#include "ecc_placeopt/opt/resyn/local_window_resyn.hpp"
#include "ecc_placeopt/opt/resyn/lowstack_cone_resyn.hpp"
#include "ieco/eco_session.hpp"

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("test_physyn_hfn_scale failed: " + msg);
}

double elapsedMs(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void writeText(const fs::path& p, const std::string& content) {
  std::ofstream out(p);
  check(static_cast<bool>(out), "failed to write " + p.string());
  out << content;
}

python_interface::TimingLut makeSimpleLut(std::initializer_list<double> values) {
  python_interface::TimingLut lut;
  lut.values.assign(values);
  lut.axis1 = {0.0, 1.0};
  lut.axis2 = {0.0, 1.0};
  lut.dim = {2, 2};
  return lut;
}

python_interface::PlaceDBTiming makeSimpleBufTiming() {
  python_interface::PlaceDBTiming timing;
  timing.flat_libcell_names = {"BUF_X1"};
  timing.cell_id_2_libpin_id_start = {0, 1};
  timing.flat_lib_pin_cap = {0.4};
  timing.cell_id_2_arc_id_start = {0, 1};
  timing.f_delay_luts = {makeSimpleLut({1.0, 2.0, 3.0, 4.0})};
  timing.r_delay_luts = {makeSimpleLut({2.0, 3.0, 4.0, 5.0})};
  timing.f_trans_luts = {makeSimpleLut({0.5, 1.5, 2.5, 3.5})};
  timing.r_trans_luts = {makeSimpleLut({1.0, 2.0, 3.0, 4.0})};
  return timing;
}

// =============================================================================
// Test 1a: Route-B 265,000-sink mega-fanout net + clock/dont_touch/INOUT filters
// =============================================================================
void testRouteBMegaFanout265k() {
  using namespace ecc_placeopt::ops;

  constexpr int64_t kSinks = 265000;
  // Net 0: mega-fanout data net (1 driver + 265,000 sinks, star rooted at 1 Steiner hub)
  // Net 1: clock net (2 pins)
  // Net 2: dont_touch net (2 pins)
  // Net 3: INOUT net (2 pins)
  const int64_t num_pins = (1 + kSinks) + 6;
  const int64_t hub_node = num_pins;  // 1 Steiner node for net 0
  const int64_t num_nodes = num_pins + 1;

  std::vector<int32_t> flat_net2pin;
  flat_net2pin.reserve(static_cast<size_t>(num_pins));
  for (int64_t i = 0; i < num_pins; ++i) flat_net2pin.push_back(static_cast<int32_t>(i));

  const int32_t n0_end = static_cast<int32_t>(1 + kSinks);
  std::vector<int32_t> flat_net2pin_start{0, n0_end, n0_end + 2, n0_end + 4, n0_end + 6};
  std::vector<int32_t> net2driver{0, n0_end, n0_end + 2, n0_end + 4};

  std::vector<int32_t> pin2node(static_cast<size_t>(num_pins));
  std::iota(pin2node.begin(), pin2node.end(), 0);

  std::vector<int32_t> pin2net(static_cast<size_t>(num_pins), 0);
  pin2net[n0_end] = 1;
  pin2net[n0_end + 1] = 1;
  pin2net[n0_end + 2] = 2;
  pin2net[n0_end + 3] = 2;
  pin2net[n0_end + 4] = 3;
  pin2net[n0_end + 5] = 3;

  std::vector<std::string> net_names{"mega_data", "clk", "dt_net", "io_net"};
  std::vector<std::string> pin_names(static_cast<size_t>(num_pins));
  pin_names[0] = "mega_drv";
  for (int64_t s = 1; s <= kSinks; ++s) pin_names[s] = "ms" + std::to_string(s);
  pin_names[n0_end] = "clk_d";
  pin_names[n0_end + 1] = "clk_s";
  pin_names[n0_end + 2] = "dt_d";
  pin_names[n0_end + 3] = "dt_s";
  pin_names[n0_end + 4] = "io_d";
  pin_names[n0_end + 5] = "io_s";

  std::vector<std::string> pin_direct(static_cast<size_t>(num_pins), "INPUT");
  pin_direct[0] = "OUTPUT";
  pin_direct[n0_end] = "OUTPUT";
  pin_direct[n0_end + 2] = "OUTPUT";
  pin_direct[n0_end + 4] = "INOUT";

  std::vector<std::string> clock_net_names{"clk"};
  std::vector<int32_t> clock_pins{n0_end};
  std::vector<std::string> dont_touch_net_names{"dt_net"};

  // Live topology: net 0 has driver 0 -> hub_node -> sinks 1..kSinks.
  std::vector<int64_t> topo_vec;
  topo_vec.reserve(static_cast<size_t>(num_nodes));
  topo_vec.push_back(0);
  topo_vec.push_back(hub_node);
  for (int64_t s = 1; s <= kSinks; ++s) topo_vec.push_back(s);
  const int64_t t0_end = static_cast<int64_t>(topo_vec.size());
  for (int64_t p = n0_end; p < num_pins; ++p) topo_vec.push_back(p);

  std::vector<int64_t> topo_start_vec{0, t0_end, t0_end + 2, t0_end + 4, t0_end + 6};
  std::vector<int64_t> pin_fa_vec(static_cast<size_t>(num_nodes), -1);
  pin_fa_vec[hub_node] = 0;
  for (int64_t s = 1; s <= kSinks; ++s) pin_fa_vec[s] = hub_node;
  pin_fa_vec[n0_end + 1] = n0_end;
  pin_fa_vec[n0_end + 3] = n0_end + 2;
  pin_fa_vec[n0_end + 5] = n0_end + 4;

  std::vector<double> xs(static_cast<size_t>(num_nodes), 0.0);
  std::vector<double> ys(static_cast<size_t>(num_nodes), 0.0);
  xs[0] = 0.0;
  ys[0] = 0.0;
  xs[hub_node] = 100.0;
  ys[hub_node] = 0.0;
  for (int64_t s = 1; s <= kSinks; ++s) {
    xs[s] = 100.0 + static_cast<double>(1 + (s % 500));
    ys[s] = static_cast<double>((s / 500) % 500);
  }
  xs[n0_end + 1] = 50.0;
  xs[n0_end + 3] = 50.0;
  xs[n0_end + 5] = 50.0;

  auto topo = torch::tensor(topo_vec, torch::kLong);
  auto topo_start = torch::tensor(topo_start_vec, torch::kLong);
  auto pin_fa = torch::tensor(pin_fa_vec, torch::kLong);
  auto node_x = torch::tensor(xs, torch::kDouble);
  auto node_y = torch::tensor(ys, torch::kDouble);
  auto node_x_dbu = node_x.clone();
  auto node_y_dbu = node_y.clone();
  auto pin_cap = torch::full({num_nodes}, 0.01, torch::kDouble);
  pin_cap[0] = 0.0;
  pin_cap[hub_node] = 0.0;
  auto arrival = torch::zeros({num_nodes}, torch::kDouble);
  arrival[0] = 1.25;
  auto slew = torch::full({num_nodes}, 0.1, torch::kDouble);

  CandidateSetInputs in;
  in.flat_net2pin = &flat_net2pin;
  in.flat_net2pin_start = &flat_net2pin_start;
  in.net2driver = &net2driver;
  in.pin2node = &pin2node;
  in.pin2net = &pin2net;
  in.net_names = &net_names;
  in.pin_names = &pin_names;
  in.pin_direct = &pin_direct;
  in.clock_net_names = &clock_net_names;
  in.clock_pins = &clock_pins;
  in.dont_touch_net_names = &dont_touch_net_names;
  in.num_movable_nodes = num_pins;
  in.num_terminals = 0;
  in.net_flat_topo_sort = topo;
  in.net_flat_topo_sort_start = topo_start;
  in.pin_fa = pin_fa;
  in.node_x = node_x;
  in.node_y = node_y;
  in.node_x_dbu = node_x_dbu;
  in.node_y_dbu = node_y_dbu;
  in.pin_capacitance = pin_cap;
  in.dbu = 1.0;
  in.scale_factor = 1.0;
  in.r_unit = 1.0;
  in.c_unit = 0.1;

  const auto t_topo = Clock::now();
  const auto topology = build_segment_count_topology(in, 2, arrival, slew);
  const double topo_ms = elapsedMs(t_topo);

  check(topology.net_ids.numel() == 1 && topology.net_ids.item<int64_t>() == 0,
        "265k Route-B topology must exclude clock/dont_touch/INOUT nets and keep net 0");
  // Edges: (0 -> hub_node) + kSinks edges (hub_node -> s). All have length > 0.
  check(topology.segment_ids.numel() == kSinks + 1,
        "265k Route-B segment count mismatch: got " + std::to_string(topology.segment_ids.numel()));
  check(topo_ms < 5000.0, "265k Route-B build_segment_count_topology regressed to non-linear time: " +
                              std::to_string(topo_ms) + " ms");

  // Activate 3 segments (the trunk segment 0->hub_node and 2 leaf segments) and project commit.
  const auto timing = makeSimpleBufTiming();
  const auto device = build_fixed_buffer_device_values(timing, "BUF_X1");
  auto state = build_fixed_segment_count_state(topology, 2, device, 0.0, torch::kFloat64);
  {
    torch::NoGradGuard guard;
    state.z.index_put_({0}, 1.2);
    state.z.index_put_({1}, 1.1);
    state.z.index_put_({kSinks}, 1.1);
  }
  SegmentCountCommitContext ctx;
  ctx.topology = &topology;
  ctx.state = &state;
  ctx.net_names = net_names;
  ctx.pin_names = pin_names;
  ctx.fixed_buffer_master = "BUF_X1";
  ctx.min_z_to_insert = 0.5;

  const auto t_commit = Clock::now();
  const auto req = build_segment_count_commit_request(ctx, 1, "mega_265k_bench", true);
  const double commit_ms = elapsedMs(t_commit);

  check(req.actions.size() == 3u, "265k Route-B expected 3 actions");
  // Trunk action must cover all 265,000 sinks, leaf actions 1 sink each.
  check(req.actions[0].load_pin_names.size() == static_cast<size_t>(kSinks),
        "265k Route-B trunk action downstream count mismatch: " +
            std::to_string(req.actions[0].load_pin_names.size()));
  check(req.actions[1].load_pin_names.size() == 1u && req.actions[2].load_pin_names.size() == 1u,
        "265k Route-B leaf action downstream count mismatch");
  check(commit_ms < 5000.0, "265k Route-B build_segment_count_commit_request too slow: " +
                                std::to_string(commit_ms) + " ms");

  std::cout << "[PASS] Test 1a (Route-B 265,000-sink mega-HFN): topo=" << topo_ms
            << " ms, commit=" << commit_ms << " ms, segments=" << topology.segment_ids.numel()
            << "\n";
}

// =============================================================================
// Test 1b: Route-B 50,000-net chip scaling (O(N_nets + E) vs old O(N_seg*N_net))
// =============================================================================
void testRouteB50kNets() {
  using namespace ecc_placeopt::ops;

  constexpr int64_t kNets = 50000;
  const int64_t num_pins = kNets * 2;

  std::vector<int32_t> flat_net2pin(static_cast<size_t>(num_pins));
  std::iota(flat_net2pin.begin(), flat_net2pin.end(), 0);
  std::vector<int32_t> flat_net2pin_start(static_cast<size_t>(kNets + 1));
  std::vector<int32_t> net2driver(static_cast<size_t>(kNets));
  std::vector<int32_t> pin2node(static_cast<size_t>(num_pins));
  std::iota(pin2node.begin(), pin2node.end(), 0);
  std::vector<int32_t> pin2net(static_cast<size_t>(num_pins));
  std::vector<std::string> net_names(static_cast<size_t>(kNets));
  std::vector<std::string> pin_names(static_cast<size_t>(num_pins));
  std::vector<int64_t> topo_vec(static_cast<size_t>(num_pins));
  std::vector<int64_t> topo_start_vec(static_cast<size_t>(kNets + 1));
  std::vector<int64_t> pin_fa_vec(static_cast<size_t>(num_pins), -1);
  std::vector<double> xs(static_cast<size_t>(num_pins), 0.0);
  std::vector<double> ys(static_cast<size_t>(num_pins), 0.0);

  for (int64_t n = 0; n < kNets; ++n) {
    const int64_t d = 2 * n;
    const int64_t s = 2 * n + 1;
    flat_net2pin_start[n] = static_cast<int32_t>(d);
    net2driver[n] = static_cast<int32_t>(d);
    pin2net[d] = static_cast<int32_t>(n);
    pin2net[s] = static_cast<int32_t>(n);
    net_names[n] = "n" + std::to_string(n);
    pin_names[d] = "d" + std::to_string(n);
    pin_names[s] = "s" + std::to_string(n);
    topo_vec[d] = d;
    topo_vec[s] = s;
    topo_start_vec[n] = d;
    pin_fa_vec[s] = d;
    xs[d] = 0.0;
    xs[s] = 20.0;
  }
  flat_net2pin_start[kNets] = static_cast<int32_t>(num_pins);
  topo_start_vec[kNets] = num_pins;

  auto topo = torch::tensor(topo_vec, torch::kLong);
  auto topo_start = torch::tensor(topo_start_vec, torch::kLong);
  auto pin_fa = torch::tensor(pin_fa_vec, torch::kLong);
  auto node_x = torch::tensor(xs, torch::kDouble);
  auto node_y = torch::tensor(ys, torch::kDouble);
  auto node_x_dbu = node_x.clone();
  auto node_y_dbu = node_y.clone();
  auto pin_cap = torch::full({num_pins}, 0.05, torch::kDouble);
  auto arrival = torch::zeros({num_pins}, torch::kDouble);
  auto slew = torch::full({num_pins}, 0.1, torch::kDouble);

  CandidateSetInputs in;
  in.flat_net2pin = &flat_net2pin;
  in.flat_net2pin_start = &flat_net2pin_start;
  in.net2driver = &net2driver;
  in.pin2node = &pin2node;
  in.pin2net = &pin2net;
  in.net_names = &net_names;
  in.pin_names = &pin_names;
  in.num_movable_nodes = num_pins;
  in.num_terminals = 0;
  in.net_flat_topo_sort = topo;
  in.net_flat_topo_sort_start = topo_start;
  in.pin_fa = pin_fa;
  in.node_x = node_x;
  in.node_y = node_y;
  in.node_x_dbu = node_x_dbu;
  in.node_y_dbu = node_y_dbu;
  in.pin_capacitance = pin_cap;
  in.dbu = 1.0;
  in.scale_factor = 1.0;
  in.r_unit = 1.0;
  in.c_unit = 0.1;

  const auto t_topo = Clock::now();
  const auto topology = build_segment_count_topology(in, 2, arrival, slew);
  const double topo_ms = elapsedMs(t_topo);

  check(topology.net_ids.numel() == kNets && topology.segment_ids.numel() == kNets,
        "50k-net Route-B count mismatch");
  check(topo_ms < 5000.0, "50k-net Route-B build_segment_count_topology too slow: " +
                              std::to_string(topo_ms) + " ms");

  const auto timing = makeSimpleBufTiming();
  const auto device = build_fixed_buffer_device_values(timing, "BUF_X1");
  auto state = build_fixed_segment_count_state(topology, 2, device, 0.0, torch::kFloat64);
  constexpr int64_t kActive = 200;
  {
    torch::NoGradGuard guard;
    for (int64_t i = 0; i < kActive; ++i) {
      state.z.index_put_({i * (kNets / kActive)}, 1.2);
    }
  }
  SegmentCountCommitContext ctx;
  ctx.topology = &topology;
  ctx.state = &state;
  ctx.net_names = net_names;
  ctx.pin_names = pin_names;
  ctx.fixed_buffer_master = "BUF_X1";
  ctx.min_z_to_insert = 0.5;

  const auto t_commit = Clock::now();
  const auto req = build_segment_count_commit_request(ctx, 2, "chip_50k_bench", true);
  const double commit_ms = elapsedMs(t_commit);

  check(req.actions.size() == static_cast<size_t>(kActive), "50k-net expected 200 active actions");
  check(req.actions[0].x && *req.actions[0].x == 10 && req.actions[0].load_pin_names.size() == 1u,
        "50k-net action payload mismatch");
  check(commit_ms < 3000.0, "50k-net Route-B build_segment_count_commit_request too slow: " +
                                std::to_string(commit_ms) + " ms");

  std::cout << "[PASS] Test 1b (Route-B 50,000-net chip): topo=" << topo_ms
            << " ms, commit(200 active)=" << commit_ms << " ms\n";
}

// =============================================================================
// Test 2: Route-A Normal (<=128) eager parity + 20,000-sink deep spine lazy commit
// =============================================================================
void testRouteASpine20kAndNormalParity() {
  using namespace ecc_placeopt::ops;

  auto runSpine = [](int64_t kSinks, bool expect_eager) {
    // Spine tree: drv(0) -> st(0) -> st(1) -> ... -> st(kSinks-1),
    // and each st(i) also drives leaf sink (1 + i).
    // Worst-case depth = kSinks: eager materialization takes O(kSinks^2) = ~1.6-4.8 GB for 20k!
    const int64_t num_pins = 1 + kSinks;
    const int64_t num_nodes = num_pins + kSinks;

    std::vector<int32_t> flat_net2pin(static_cast<size_t>(num_pins));
    std::iota(flat_net2pin.begin(), flat_net2pin.end(), 0);
    std::vector<int32_t> flat_net2pin_start{0, static_cast<int32_t>(num_pins)};
    std::vector<int32_t> net2driver{0};
    std::vector<int32_t> pin2node(static_cast<size_t>(num_pins));
    std::iota(pin2node.begin(), pin2node.end(), 0);
    std::vector<int32_t> pin2net(static_cast<size_t>(num_pins), 0);
    std::vector<std::string> net_names{"spine_net"};
    std::vector<std::string> pin_names(static_cast<size_t>(num_pins));
    pin_names[0] = "drv";
    for (int64_t i = 0; i < kSinks; ++i) pin_names[1 + i] = "sk_" + std::to_string(1 + i);

    std::vector<int64_t> topo_vec;
    topo_vec.reserve(static_cast<size_t>(num_nodes));
    std::vector<int64_t> pin_fa_vec(static_cast<size_t>(num_nodes), -1);
    std::vector<double> xs(static_cast<size_t>(num_nodes), 0.0);
    std::vector<double> ys(static_cast<size_t>(num_nodes), 0.0);

    topo_vec.push_back(0);
    for (int64_t i = 0; i < kSinks; ++i) {
      const int64_t st = num_pins + i;
      const int64_t leaf = 1 + i;
      pin_fa_vec[st] = (i == 0) ? 0 : (num_pins + i - 1);
      pin_fa_vec[leaf] = st;
      topo_vec.push_back(st);
      topo_vec.push_back(leaf);
      xs[st] = static_cast<double>((i + 1) * 10);
      ys[st] = 0.0;
      xs[leaf] = static_cast<double>((i + 1) * 10);
      ys[leaf] = 10.0;
    }

    auto topo = torch::tensor(topo_vec, torch::kLong);
    auto topo_start = torch::tensor({int64_t{0}, num_nodes}, torch::kLong);
    auto pin_fa = torch::tensor(pin_fa_vec, torch::kLong);
    auto node_x = torch::tensor(xs, torch::kDouble);
    auto node_y = torch::tensor(ys, torch::kDouble);
    auto node_x_dbu = node_x.clone();
    auto node_y_dbu = node_y.clone();
    auto pin_cap = torch::full({num_nodes}, 0.02, torch::kDouble);
    pin_cap[0] = 0.0;
    for (int64_t i = 0; i < kSinks; ++i) pin_cap[num_pins + i] = 0.0;

    CandidateSetInputs in;
    in.flat_net2pin = &flat_net2pin;
    in.flat_net2pin_start = &flat_net2pin_start;
    in.net2driver = &net2driver;
    in.pin2node = &pin2node;
    in.pin2net = &pin2net;
    in.net_names = &net_names;
    in.pin_names = &pin_names;
    in.num_movable_nodes = num_pins;
    in.num_terminals = 0;
    in.net_flat_topo_sort = topo;
    in.net_flat_topo_sort_start = topo_start;
    in.pin_fa = pin_fa;
    in.node_x = node_x;
    in.node_y = node_y;
    in.node_x_dbu = node_x_dbu;
    in.node_y_dbu = node_y_dbu;
    in.pin_capacitance = pin_cap;
    in.dbu = 1.0;
    in.scale_factor = 1.0;
    in.r_unit = 1.0;
    in.c_unit = 0.1;
    in.max_candidates_per_segment = 1;

    const auto t_build = Clock::now();
    const auto cset = build_candidate_set(in);
    const double build_ms = elapsedMs(t_build);

    check(cset.nets.size() == 1u && cset.candidates.size() == static_cast<size_t>(2 * kSinks),
          "Route-A spine candidate count mismatch");

    // Find 3 probe candidates: trunk (0 -> st0), mid-spine (st(mid-1) -> st(mid)), tail (st(n-2) -> st(n-1))
    const int64_t mid = kSinks / 2;
    int64_t cid_trunk = -1, cid_mid = -1, cid_tail = -1;
    for (const auto& c : cset.candidates) {
      if (expect_eager) {
        check(!c.downstream_pin_ids.empty(), "normal <=128 net must retain eager downstream_pin_ids");
      } else {
        check(c.downstream_pin_ids.empty(), "mega-fanout >128 net must defer downstream_pin_ids");
      }
      if (c.parent_node_id == 0 && c.child_node_id == num_pins) cid_trunk = c.candidate_id;
      if (c.parent_node_id == num_pins + mid - 1 && c.child_node_id == num_pins + mid) cid_mid = c.candidate_id;
      if (c.parent_node_id == num_pins + kSinks - 2 && c.child_node_id == num_pins + kSinks - 1) {
        cid_tail = c.candidate_id;
      }
    }
    check(cid_trunk >= 0 && cid_mid >= 0 && cid_tail >= 0, "probe spine candidates not found");

    if (expect_eager) {
      check(cset.candidates[cid_trunk].downstream_pin_ids.size() == static_cast<size_t>(kSinks),
            "eager trunk downstream size mismatch");
      check(cset.candidates[cid_mid].downstream_pin_ids.size() == static_cast<size_t>(kSinks - mid),
            "eager mid downstream size mismatch");
      check(cset.candidates[cid_tail].downstream_pin_ids == std::vector<int64_t>{kSinks},
            "eager tail downstream mismatch");
    }

    // Activate those 3 candidates and verify build_buffer_commit_request recovers EXACT loads.
    BufferDriveLibrary lib;
    BufferDrive drv;
    drv.drive_type_id = 0;
    drv.master_name = "BUF_X1";
    lib.drives.push_back(drv);

    BufferState state;
    state.activation = torch::zeros({static_cast<int64_t>(cset.candidates.size()), 1}, torch::kDouble);
    state.activation.index_put_({cid_trunk, 0}, 1.0);
    state.activation.index_put_({cid_mid, 0}, 1.0);
    state.activation.index_put_({cid_tail, 0}, 1.0);
    auto cand_ids = torch::arange(static_cast<int64_t>(cset.candidates.size()), torch::kLong);

    const auto t_commit = Clock::now();
    const auto req =
        build_buffer_commit_request(cset, state, lib, cand_ids, pin_names, 3, "spine_test", true);
    const double commit_ms = elapsedMs(t_commit);

    check(req.actions.size() == 3u, "Route-A spine expected 3 commit actions");
    // Actions are sorted shallowest depth first: trunk, mid, tail.
    check(req.actions[0].load_pin_names.size() == static_cast<size_t>(kSinks),
          "Route-A trunk resolved load count mismatch");
    check(req.actions[1].load_pin_names.size() == static_cast<size_t>(kSinks - mid),
          "Route-A mid resolved load count mismatch");
    check(req.actions[2].load_pin_names == std::vector<std::string>{"sk_" + std::to_string(kSinks)},
          "Route-A tail resolved load pin mismatch");
    // Spot-check sorted ordering endpoints on trunk and mid.
    check(req.actions[0].load_pin_names.front() == "sk_1" &&
              req.actions[0].load_pin_names.back() == "sk_" + std::to_string(kSinks),
          "Route-A trunk endpoints mismatch");
    check(req.actions[1].load_pin_names.front() == "sk_" + std::to_string(mid + 1) &&
              req.actions[1].load_pin_names.back() == "sk_" + std::to_string(kSinks),
          "Route-A mid endpoints mismatch");

    return std::make_pair(build_ms, commit_ms);
  };

  const auto [small_build_ms, small_commit_ms] = runSpine(64, /*expect_eager=*/true);
  const auto [mega_build_ms, mega_commit_ms] = runSpine(20000, /*expect_eager=*/false);

  check(mega_build_ms < 5000.0 && mega_commit_ms < 2000.0,
        "Route-A 20k spine too slow: build=" + std::to_string(mega_build_ms) +
            " ms, commit=" + std::to_string(mega_commit_ms) + " ms");

  std::cout << "[PASS] Test 2 (Route-A 64-sink eager + 20,000-sink spine lazy): "
            << "64-sink=" << small_build_ms << "/" << small_commit_ms << " ms, "
            << "20k-spine build=" << mega_build_ms << " ms, lazy-commit=" << mega_commit_ms
            << " ms\n";
}

// =============================================================================
// Test 3: Live OpenSTA PO-PHYSYN-06 + phase2_lens + ObstacleProjector Scale Test
// =============================================================================
const char* kScaleTechLef = R"LEF(VERSION 5.8 ;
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
)LEF";

const char* kScaleCellLef = R"LEF(VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;

MACRO BUFX0P5
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END END Y
END BUFX0P5

MACRO BUFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END END Y
END BUFX1

MACRO BUFX4
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.000 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.85 0.2 0.95 0.4 ; END END Y
END BUFX4

MACRO INVX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END END Y
END INVX1

MACRO AOI21CAPX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.000 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN B DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.30 0.2 0.40 0.4 ; END END B
  PIN C DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.55 0.2 0.65 0.4 ; END END C
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.80 0.2 0.90 0.4 ; END END Y
END AOI21CAPX1

MACRO BIGLOAD
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.200 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.10 0.2 0.30 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.80 0.2 1.00 0.4 ; END END Y
END BIGLOAD

MACRO SINKLOAD
  CLASS CORE ; ORIGIN 0 0 ; SIZE 0.400 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN A DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END END A
  PIN Y DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.25 0.2 0.35 0.4 ; END END Y
END SINKLOAD

MACRO DFFX1
  CLASS CORE ; ORIGIN 0 0 ; SIZE 1.600 BY 1.000 ; SYMMETRY X Y ; SITE core ;
  PIN D DIRECTION INPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 0.05 0.4 0.15 0.6 ; END END D
  PIN CK DIRECTION INPUT ; USE CLOCK ; PORT LAYER M1 ; RECT 0.40 0.4 0.50 0.6 ; END END CK
  PIN Q DIRECTION OUTPUT ; USE SIGNAL ; PORT LAYER M1 ; RECT 1.40 0.4 1.50 0.6 ; END END Q
END DFFX1

END LIBRARY
)LEF";

std::string makeCombCellLib(const std::string& name, const std::vector<std::string>& inputs,
                            const std::string& func, const std::string& sense, double area,
                            double d0, double slope, double pin_cap, double max_cap) {
  auto d = [](double v) { return std::to_string(v); };
  const double d_lo = d0 + slope * 0.001;
  const double d_hi = d0 + slope * 0.050;
  std::string out = "  cell (" + name + ") {\n    area : " + d(area) +
                    "; cell_leakage_power : 10.0;\n";
  for (const auto& ip : inputs) {
    out += "    pin (" + ip + ") { direction : input; capacitance : " + d(pin_cap) +
           "; max_transition : 300.0; }\n";
  }
  out += "    pin (Y) { direction : output; function : \"" + func +
         "\"; max_capacitance : " + d(max_cap) + "; max_transition : 300.0;\n";
  for (const auto& ip : inputs) {
    out += "      timing () { related_pin : \"" + ip + "\"; timing_sense : " + sense +
           "; timing_type : combinational;\n"
           "        cell_rise (lut_2x2) { values (\"" + d(d_lo) + ", " + d(d_hi) + "\", \"" +
           d(d_lo * 1.15) + ", " + d(d_hi * 1.15) + "\"); }\n"
           "        cell_fall (lut_2x2) { values (\"" + d(d_lo * 0.96) + ", " + d(d_hi * 0.96) +
           "\", \"" + d(d_lo * 1.12) + ", " + d(d_hi * 1.12) + "\"); }\n"
           "        rise_transition (lut_2x2) { values (\"14.0, 48.0\", \"22.0, 65.0\"); }\n"
           "        fall_transition (lut_2x2) { values (\"13.0, 45.0\", \"20.0, 60.0\"); }\n"
           "      }\n";
  }
  out += "    }\n  }\n";
  return out;
}

std::string makeScaleLiberty(const std::string& lib_name, double ratio) {
  std::string s = "library (" + lib_name + ") {\n"
      "  delay_model : table_lookup;\n"
      "  time_unit : \"1ps\";\n"
      "  voltage_unit : \"1V\";\n"
      "  current_unit : \"1mA\";\n"
      "  pulling_resistance_unit : \"1kohm\";\n"
      "  capacitive_load_unit (1, pf);\n"
      "  leakage_power_unit : \"1nW\";\n"
      "  nom_process : 1.0;\n"
      "  nom_temperature : 25.0;\n"
      "  nom_voltage : 1.0;\n"
      "  slew_lower_threshold_pct_rise : 20.0;\n"
      "  slew_upper_threshold_pct_rise : 80.0;\n"
      "  slew_lower_threshold_pct_fall : 20.0;\n"
      "  slew_upper_threshold_pct_fall : 80.0;\n"
      "  input_threshold_pct_rise : 50.0;\n"
      "  input_threshold_pct_fall : 50.0;\n"
      "  output_threshold_pct_rise : 50.0;\n"
      "  output_threshold_pct_fall : 50.0;\n"
      "  lu_table_template (lut_2x2) {\n"
      "    variable_1 : input_net_transition;\n"
      "    variable_2 : total_output_net_capacitance;\n"
      "    index_1 (\"10.0, 100.0\");\n"
      "    index_2 (\"0.001, 0.050\");\n"
      "  }\n"
      "  lu_table_template (chk_2x2) {\n"
      "    variable_1 : related_pin_transition;\n"
      "    variable_2 : constrained_pin_transition;\n"
      "    index_1 (\"10.0, 100.0\");\n"
      "    index_2 (\"10.0, 100.0\");\n"
      "  }\n";
  s += makeCombCellLib("BUFX0P5", {"A"}, "A", "positive_unate", 0.4, 24.0 * ratio, 2200.0 * ratio,
                       0.002, 0.12);
  s += makeCombCellLib("BUFX1", {"A"}, "A", "positive_unate", 0.4, 30.0 * ratio, 600.0 * ratio,
                       0.003, 0.20);
  s += makeCombCellLib("BUFX4", {"A"}, "A", "positive_unate", 1.0, 18.0 * ratio, 180.0 * ratio,
                       0.006, 0.40);
  s += makeCombCellLib("INVX1", {"A"}, "!A", "negative_unate", 0.4, 22.0 * ratio, 500.0 * ratio,
                       0.003, 0.20);
  s += makeCombCellLib("AOI21CAPX1", {"A", "B", "C"}, "!((A & B) | C)", "negative_unate", 1.0,
                       42.0 * ratio, 650.0 * ratio, 0.012, 0.25);
  s += makeCombCellLib("BIGLOAD", {"A"}, "A", "positive_unate", 1.2, 20.0 * ratio, 120.0 * ratio,
                       0.025, 0.25);
  s += makeCombCellLib("SINKLOAD", {"A"}, "A", "positive_unate", 0.4, 25.0 * ratio, 120.0 * ratio,
                       0.000005, 0.25);
  s += "  cell (DFFX1) {\n"
       "    area : 1.60; cell_leakage_power : 40.0;\n"
       "    ff (IQ, IQN) { clocked_on : \"CK\"; next_state : \"D\"; }\n"
       "    pin (CK) { direction : input; clock : true; capacitance : 0.006; max_transition : 300.0; }\n"
       "    pin (D) { direction : input; capacitance : 0.004; max_transition : 300.0;\n"
       "      timing () { related_pin : \"CK\"; timing_type : setup_rising;\n"
       "        rise_constraint (chk_2x2) { values (\"25.0, 30.0\", \"30.0, 35.0\"); }\n"
       "        fall_constraint (chk_2x2) { values (\"25.0, 30.0\", \"30.0, 35.0\"); }\n"
       "      }\n"
       "      timing () { related_pin : \"CK\"; timing_type : hold_rising;\n"
       "        rise_constraint (chk_2x2) { values (\"5.0, 8.0\", \"8.0, 10.0\"); }\n"
       "        fall_constraint (chk_2x2) { values (\"5.0, 8.0\", \"8.0, 10.0\"); }\n"
       "      }\n"
       "    }\n"
       "    pin (Q) { direction : output; function : \"IQ\"; max_capacitance : 0.200; max_transition : 300.0;\n"
       "      timing () { related_pin : \"CK\"; timing_type : rising_edge;\n"
       "        cell_rise (lut_2x2) { values (\"45.0, 95.0\", \"55.0, 110.0\"); }\n"
       "        cell_fall (lut_2x2) { values (\"42.0, 90.0\", \"52.0, 105.0\"); }\n"
       "        rise_transition (lut_2x2) { values (\"18.0, 65.0\", \"26.0, 80.0\"); }\n"
       "        fall_transition (lut_2x2) { values (\"16.0, 60.0\", \"24.0, 75.0\"); }\n"
       "      }\n"
       "    }\n"
       "  }\n"
       "}\n";
  return s;
}

void testLiveMegaHfnPhase2LensAndDecomposer() {
  using namespace ecc_placeopt::opt;
  using namespace ecc_placeopt::abc_bridge;

  constexpr int kMegaSinks = 10000;
  constexpr int kFixedObstacles = 2000;

  const fs::path tmp =
      fs::temp_directory_path() / ("ecc_physyn_hfn_scale_" + std::to_string(::getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);
  writeText(tmp / "tech.lef", kScaleTechLef);
  writeText(tmp / "cell.lef", kScaleCellLef);
  writeText(tmp / "max.lib", makeScaleLiberty("max_lib", 1.0));
  writeText(tmp / "min.lib", makeScaleLiberty("min_lib", 0.55));

  // Build DEF with 120 rows x 1000 sites = 200um x 120um core area.
  // Contains:
  //   1) Normal FO=4 skewed critical AOI21CAPX1 cone (same structure as receiver isolation test)
  //   2) 10,000-sink live broadcast net `n_mega_hfn` driven by `u_mega_drv` (with 1 critical sink)
  //   3) 2,000 FIXED obstacle cells scattered across rows 20..119
  const int kCoreComps = 16;  // normal cone + mega driver + capture FF
  const int total_comps = kCoreComps + kMegaSinks + kFixedObstacles;

  std::string def;
  def.reserve(static_cast<size_t>(total_comps) * 80u);
  def += "VERSION 5.8 ;\nDIVIDERCHAR \"/\" ;\nBUSBITCHARS \"[]\" ;\n"
         "DESIGN mega_hfn_scale ;\nUNITS DISTANCE MICRONS 1000 ;\n"
         "DIEAREA ( 0 0 ) ( 240000 140000 ) ;\n";
  for (int r = 0; r < 120; ++r) {
    def += "ROW ROW_" + std::to_string(r) + " core 2000 " + std::to_string(2000 + r * 1000) +
           " N DO 1100 BY 1 STEP 200 0 ;\n";
  }
  def += "COMPONENTS " + std::to_string(total_comps) + " ;\n";
  // Normal FO=4 skewed cone (rows 2..8, left side, plenty of room to legalize isolation buffer)
  def += "  - ff_a DFFX1 + PLACED ( 4000 4000 ) N ;\n"
         "  - ff_b DFFX1 + PLACED ( 4000 5000 ) N ;\n"
         "  - ff_c DFFX1 + PLACED ( 4000 6000 ) N ;\n"
         "  - u_wk BUFX0P5 + PLACED ( 8000 4000 ) N ;\n"
         "  - u_aoi21 AOI21CAPX1 + PLACED ( 12000 5000 ) N ;\n"
         "  - u_cd1 BUFX1 + PLACED ( 16000 5000 ) N ;\n"
         "  - u_cd2 BUFX1 + PLACED ( 20000 5000 ) N ;\n"
         "  - u_cd3 BUFX1 + PLACED ( 24000 5000 ) N ;\n"
         "  - ff_crit_ao DFFX1 + PLACED ( 28000 5000 ) N ;\n"
         "  - u_bl1 BIGLOAD + PLACED ( 40000 3000 ) N ;\n"
         "  - u_bl2 BIGLOAD + PLACED ( 42000 4000 ) N ;\n"
         "  - u_bl3 BIGLOAD + PLACED ( 44000 5000 ) N ;\n"
         "  - ff_nc_ao DFFX1 + PLACED ( 48000 4000 ) N ;\n";
  // Mega-HFN launch FF -> u_mega_drv -> 10,000 sink BUFX1s (sink 0 -> ff_mega_cap)
  def += "  - ff_mega_src DFFX1 + PLACED ( 4000 12000 ) N ;\n"
         "  - u_mega_drv BUFX1 + PLACED ( 10000 12000 ) N ;\n"
         "  - ff_mega_cap DFFX1 + PLACED ( 16000 12000 ) N ;\n";

  // Place 10,000 mega-HFN sinks neatly on rows 16..95 (125 per row, x step 1400 dbu)
  for (int i = 0; i < kMegaSinks; ++i) {
    const int row = 16 + (i / 125);
    const int col = i % 125;
    const int x = 4000 + col * 1400;
    const int y = 2000 + row * 1000;
    def += "  - u_ms_" + std::to_string(i) + " SINKLOAD + PLACED ( " + std::to_string(x) + " " +
           std::to_string(y) + " ) N ;\n";
  }
  // Place 2,000 FIXED obstacles on rows 96..115 (100 per row, x step 2000 dbu)
  for (int i = 0; i < kFixedObstacles; ++i) {
    const int row = 96 + (i / 100);
    const int col = i % 100;
    const int x = 4000 + col * 2000;
    const int y = 2000 + row * 1000;
    def += "  - u_fix_" + std::to_string(i) + " BUFX1 + FIXED ( " + std::to_string(x) + " " +
           std::to_string(y) + " ) N ;\n";
  }
  def += "END COMPONENTS\nPINS 1 ;\n"
         "  - clk + NET clk + DIRECTION INPUT + LAYER M1 ( 0 0 ) ( 100 100 ) + FIXED ( 0 2000 ) N ;\n"
         "END PINS\n";

  // Nets: 13 core nets + 1 mega-HFN net + 1 sink0->cap net
  def += "NETS 15 ;\n"
         "  - clk ( PIN clk ) ( ff_a CK ) ( ff_b CK ) ( ff_c CK ) ( ff_crit_ao CK ) "
         "( ff_nc_ao CK ) ( ff_mega_src CK ) ( ff_mega_cap CK ) + USE CLOCK ;\n"
         "  - qa ( ff_a Q ) ( u_wk A ) ;\n"
         "  - qwk ( u_wk Y ) ( u_aoi21 A ) ;\n"
         "  - qb ( ff_b Q ) ( u_aoi21 B ) ;\n"
         "  - qc ( ff_c Q ) ( u_aoi21 C ) ;\n"
         "  - n_aoi ( u_aoi21 Y ) ( u_cd1 A ) ( u_bl1 A ) ( u_bl2 A ) ( u_bl3 A ) ;\n"
         "  - nc1 ( u_cd1 Y ) ( u_cd2 A ) ;\n"
         "  - nc2 ( u_cd2 Y ) ( u_cd3 A ) ;\n"
         "  - nc3 ( u_cd3 Y ) ( ff_crit_ao D ) ;\n"
         "  - nb1 ( u_bl1 Y ) ( ff_nc_ao D ) ;\n"
         "  - nb2 ( u_bl2 Y ) ;\n"
         "  - nb3 ( u_bl3 Y ) ;\n"
         "  - q_mega ( ff_mega_src Q ) ( u_mega_drv A ) ;\n"
         "  - n_mega_out0 ( u_ms_0 Y ) ( ff_mega_cap D ) ;\n"
         "  - n_mega_hfn ( u_mega_drv Y )";
  for (int i = 0; i < kMegaSinks; ++i) {
    def += " ( u_ms_" + std::to_string(i) + " A )";
  }
  def += " ;\nEND NETS\nEND DESIGN\n";

  writeText(tmp / "mega.def", def);
  // Keep `ff_crit_ao` (~-128ps) and `ff_mega_cap` (10k-sink wireload, multicycle-adjusted to ~-63ps)
  // BOTH negative-slack inside the same critical band so the decomposer actively scans BOTH the
  // 10k-sink mega-HFN driver AND the normal FO=4 skewed cone in the same wave!
  writeText(tmp / "mega.sdc",
            "create_clock -name clk -period 180 [get_ports clk]\n"
            "set_multicycle_path -setup 5 -to [get_cells ff_mega_cap]\n");

  check(ecc_placeopt_native::initConfig({{}, tmp / "out", tmp / "feat"}), "initConfig failed");
  check(ecc_placeopt_native::initTechLef(tmp / "tech.lef"), "initTechLef failed");
  check(ecc_placeopt_native::initLef({tmp / "cell.lef"}), "initLef failed");
  check(ecc_placeopt_native::readDef(tmp / "mega.def"), "readDef failed");

  ieco::EcoSession sess;
  check(sess.design().attachFromCurrentIdm(), "DesignView attach failed");
  ieco::OpenStaAttachConfig ocfg;
  ocfg.max_lib_paths = {(tmp / "max.lib").string()};
  ocfg.min_lib_paths = {(tmp / "min.lib").string()};
  ocfg.sdc_path = (tmp / "mega.sdc").string();
  ocfg.thread_count = 1;
  check(sess.timing().attachFromOpenSta(ocfg), "OpenSTA attach failed");

  auto& dv = sess.design();
  auto& tv = sess.timing();
  ecc_placeopt::analysis::ParasiticEstimator parasitics(dv, tv, nullptr);
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  ecc_placeopt::legalizer::IncrementalAbacus abacus;
  check(abacus.init(dv), "abacus.init failed");
  abacus.applyPendingToDb();
  parasitics.estimateAllPlacementRc();
  tv.updateIncremental();

  // 3a) NetProtectionCache exact equivalence + O(F) speed across all 10,000 sink gates!
  {
    NetProtectionCache flat_cache(dv.numNetSlots());
    NetProtectionCache sparse_cache;
    for (ieco::NetId nid = 0; nid < dv.numNetSlots(); ++nid) {
      if (!dv.isNetAlive(nid)) continue;
      const bool ref_prot = isProtectedOrClockOrTristateNet(dv, tv, nid);
      const bool ref_sdrv = (countNetDrivers(dv, nid) == 1u);
      check(flat_cache.isProtected(dv, tv, nid) == ref_prot, "flat_cache isProtected mismatch");
      check(flat_cache.hasSingleDriver(dv, tv, nid) == ref_sdrv, "flat_cache hasSingleDriver mismatch");
      check(sparse_cache.isProtected(dv, tv, nid) == ref_prot, "sparse_cache isProtected mismatch");
      check(sparse_cache.hasSingleDriver(dv, tv, nid) == ref_sdrv, "sparse_cache hasSingleDriver mismatch");
    }
    const auto t_gate_scan = Clock::now();
    uint32_t eligible_cnt = 0;
    for (ieco::InstId iid = 0; iid < dv.numInstSlots(); ++iid) {
      if (!dv.isInstAlive(iid)) continue;
      if (isLowStackWindowGate(dv, tv, iid, 24u, false, &flat_cache)) ++eligible_cnt;
    }
    const double gate_scan_ms = elapsedMs(t_gate_scan);
    check(eligible_cnt > 0u, "expected eligible gates in live mega-HFN design");
    check(gate_scan_ms < 500.0,
          "NetProtectionCache gate scan across 10k-sink mega-HFN regressed: " +
              std::to_string(gate_scan_ms) + " ms");
    std::cout << "  [3a NetProtectionCache] 12k-inst scan over 10k-sink net: " << gate_scan_ms
              << " ms (eligible=" << eligible_cnt << ")\n";
  }

  // 3b) captureLowStackPhysicalLens (`phase2_lens`) across all combinational instances + 10k-sink net
  {
    std::unordered_set<ieco::InstId> orig_comb;
    std::unordered_set<ieco::NetId> orig_nets;
    for (ieco::InstId iid = 0; iid < dv.numInstSlots(); ++iid) {
      if (!dv.isInstAlive(iid)) continue;
      if (!dv.isInstFixed(iid) && !tv.isMasterSequential(dv.instMaster(iid))) orig_comb.insert(iid);
    }
    for (ieco::NetId nid = 0; nid < dv.numNetSlots(); ++nid) {
      if (dv.isNetAlive(nid) && !dv.isClockNet(nid)) orig_nets.insert(nid);
    }
    const auto t_lens = Clock::now();
    const auto lens = captureLowStackPhysicalLens(sess, orig_comb, orig_nets, "top30", true, true);
    const double lens_ms = elapsedMs(t_lens);
    check(lens.valid && !lens.selected_insts.empty(), "captureLowStackPhysicalLens returned invalid");
    check(lens_ms < 2000.0,
          "captureLowStackPhysicalLens (phase2_lens) too slow on 10k-sink net: " +
              std::to_string(lens_ms) + " ms");
    std::cout << "  [3b phase2_lens] captureLowStackPhysicalLens: " << lens_ms
              << " ms (selected=" << lens.selected_insts.size() << ")\n";
  }

  // 3c) runBatchedLowStackDecomposer on design with BOTH 10,000-sink critical net + 2,000 FIXED
  //     obstacles AND normal FO=4 skewed AOI21CAPX1 cone!
  {
    const auto scale = ecc_placeopt::analysis::TechDesignScale::calibrate(dv, tv);
    CellCandidates candidates;
    candidates.build(dv, tv, /*respect_dont_use=*/true);
    ecc_placeopt::analysis::LocalConeEvaluator eval(sess, parasitics, &abacus);

    const ieco::NetId mega_net = dv.findNet("n_mega_hfn");
    check(mega_net != ieco::kInvalidId, "n_mega_hfn missing");
    const size_t mega_pins_before = dv.netPins(mega_net).size();
    const ieco::InstId ff_crit_ao = dv.findInst("ff_crit_ao");
    ieco::PinId crit_d = ieco::kInvalidId;
    for (ieco::PinId p : dv.instPins(ff_crit_ao)) {
      if (dv.pinName(p) == "D") crit_d = p;
    }
    check(crit_d != ieco::kInvalidId, "ff_crit_ao/D missing");
    const ieco::InstId ff_mega_cap = dv.findInst("ff_mega_cap");
    ieco::PinId mega_d = ieco::kInvalidId;
    for (ieco::PinId p : dv.instPins(ff_mega_cap)) {
      if (dv.pinName(p) == "D") mega_d = p;
    }
    check(mega_d != ieco::kInvalidId, "ff_mega_cap/D missing");
    const float ao_slk_before = tv.pinWorstSlack(crit_d, ieco::CornerMode::kLate);
    const float mega_slk_before = tv.pinWorstSlack(mega_d, ieco::CornerMode::kLate);

    BatchedLowStackOptions bopts;
    bopts.max_waves = 2;
    bopts.max_gates_per_wave = 16;
    bopts.enable_receiver_isolation = true;
    bopts.enable_fanout_cloning = true;
    bopts.enable_multigate_physyn = false;
    bopts.check_hold = true;

    const auto t_dec = Clock::now();
    const auto res = runBatchedLowStackDecomposer(eval, scale, candidates, bopts);
    const double dec_ms = elapsedMs(t_dec);

    const float ao_slk_after = tv.pinWorstSlack(crit_d, ieco::CornerMode::kLate);
    const size_t mega_pins_after = dv.netPins(mega_net).size();

    std::cout << "  [3c Decomposer] time=" << dec_ms << " ms, scan=" << res.candidates_scanned
              << " iso=" << res.isolate_commits << " clone=" << res.clone_commits
              << " mega_slk=" << (mega_slk_before * 1e12) << "ps"
              << " ao_slk: " << (ao_slk_before * 1e12) << "ps -> " << (ao_slk_after * 1e12)
              << "ps, mega_pins=" << mega_pins_before << "->" << mega_pins_after << "\n";

    check(mega_slk_before < -40e-12f && ao_slk_before < -80e-12f,
          "expected both mega-HFN and normal FO=4 paths to be setup-critical");
    check(dec_ms < 5000.0,
          "runBatchedLowStackDecomposer hung/slow on 10k-sink mega-HFN + 2k FIXED obstacles: " +
              std::to_string(dec_ms) + " ms");
    // Mega-HFN net (>128 sinks) must NOT be cloned/receiver-isolated by lowstack decomposer.
    check(mega_pins_after == mega_pins_before,
          "mega-HFN net (>128 sinks) was unexpectedly mutated by receiver isolation");
    // Normal FO=4 critical AOI21CAPX1 cone MUST still be isolated/partitioned and improve slack!
    check(res.isolate_commits + res.clone_commits >= 1u,
          "normal FO=4 critical cone was NOT isolated alongside 10k-sink mega-HFN");
    check(ao_slk_after > ao_slk_before + 15e-12f,
          "normal FO=4 critical cone slack did not improve after isolation");
    check(abacus.verifyLegal() && ecc_placeopt::legalizer::checkPlacement(dv).legal(),
          "illegal placement after mega-HFN + normal cone decomposer");
  }

  sess.flushAllAndDetach();
  fs::remove_all(tmp);
  std::cout << "[PASS] Test 3 (Live OpenSTA 10k-sink mega-HFN + 2k FIXED obstacles + normal FO=4)\n";
}

}  // namespace

int main() {
  try {
    testRouteBMegaFanout265k();
    testRouteB50kNets();
    testRouteASpine20kAndNormalParity();
    testLiveMegaHfnPhase2LensAndDecomposer();
    std::cout << "ALL test_physyn_hfn_scale CHECKS PASSED\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAIL: " << ex.what() << "\n";
    return 1;
  }
}
