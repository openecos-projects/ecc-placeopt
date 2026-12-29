#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/star_tdp/coalesced_steiner.h>
#include <ecc_placeopt/ops/star_tdp/lcb_ff_clock.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>

#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

namespace {
using namespace ecc_placeopt;
using namespace ecc_placeopt::ops;

void near(double got, double want, double tol = 1e-7) {
  TORCH_CHECK(std::abs(got - want) <= tol, "expected ", want, ", got ", got, " (diff=", std::abs(got - want), ")");
}

struct SyntheticSteinerCircuit {
  StarPinPair star;
  torch::Tensor topo_sort, topo_start, pin_fa, pin_rx, pin_ry, pnet_start;
  int64_t num_pins = 0;
  int64_t num_nodes = 0;
  int64_t num_movable = 0;
  torch::Tensor pin_to_node;
};

// Build a synthetic multi-net circuit with:
//  - Net 0 (deg=2): pin 0 (drv) -> pin 1 (snk)
//  - Net 1 (deg=3): pin 2 (drv) -> steiner 10 -> pins 3, 4
//  - Net 2 (deg=4): pin 5 (drv) -> steiner 11 -> (pin 6, steiner 12 -> (pin 7, pin 8))
//    with a near-collinear Steiner vertex to exercise 2*gamma coordinate coalescing
//  - Net 3 (deg=2, uncovered if max_degree=1 or covered normally): pin 9 -> pin 13? Wait:
//    keep physical pins contiguous [0..9] and Steiner vertices [10..12]!
SyntheticSteinerCircuit make_synthetic_circuit(const torch::Device& device) {
  // 10 physical pins (0..9), 3 Steiner vertices (10, 11, 12) => 13 vertices total.
  // Net 0 (deg=2): pins [0, 1], drv=0, edge 0->1
  // Net 1 (deg=3): pins [2, 3, 4], drv=2, Steiner 10: 2->10, 10->3, 10->4
  // Net 2 (deg=5): pins [5, 6, 7, 8, 9], drv=5, Steiner 11, 12:
  //   5->11, 11->6, 11->12, 12->7, 12->8, 12->9
  // Note: intentionally give FLUTE tree rooted at pin 3 for Net 1 to test BFS re-rooting to driver pin 2!
  auto arcs = torch::tensor({
      {0, 1},
      {2, 3}, {2, 4},
      {5, 6}, {5, 7}, {5, 8}, {5, 9},
  }, torch::kLong);
  auto t_starts = torch::tensor({0, 1, 3, 7}, torch::kLong);
  auto t_drivers = torch::tensor({0, 2, 5}, torch::kLong);
  auto pin2net = torch::tensor({0, 0, 1, 1, 1, 2, 2, 2, 2, 2}, torch::kLong);
  auto pnet_start = torch::tensor({0, 2, 5, 10}, torch::kLong);

  StarPinPair star(arcs, t_starts, t_drivers, pin2net, pnet_start, 100, 1.2, 0.08, 2.0);
  star.to(device);

  // FLUTE arrays (13 vertices: 0..9 physical, 10..12 Steiner)
  // Net 0 verts: [0, 1], fa[0]=-1, fa[1]=0
  // Net 1 verts: [3, 10, 2, 4] (rooted at sink 3 to test BFS re-rooting to driver 2!):
  //   fa[3]=-1, fa[10]=3, fa[2]=10, fa[4]=10
  // Net 2 verts: [5, 11, 6, 12, 7, 8, 9]:
  //   fa[5]=-1, fa[11]=5, fa[6]=11, fa[12]=11, fa[7]=12, fa[8]=12, fa[9]=12
  auto topo_sort = torch::tensor({0, 1, 3, 10, 2, 4, 5, 11, 6, 12, 7, 8, 9}, torch::kInt32);
  auto topo_start = torch::tensor({0, 2, 6, 13}, torch::kInt32);
  auto pin_fa = torch::tensor({
      -1, 0,          // 0, 1
      10, -1, 10,     // 2, 3, 4 (net 1 rooted at 3)
      -1, 11, 12, 12, 12,  // 5, 6, 7, 8, 9
      3,              // 10 (Steiner on net 1)
      5, 11           // 11, 12 (Steiners on net 2)
  }, torch::kInt32);
  // Hanan relate indices (physical pin IDs for x and y of every vertex):
  // Physical pins map to themselves; Steiner 10 -> (x=3, y=2), Steiner 11 -> (x=6, y=5), Steiner 12 -> (x=7, y=8)
  auto pin_rx = torch::tensor({0, 1, 2, 3, 4, 5, 6, 7, 8, 9,  3, 6, 7}, torch::kInt32);
  auto pin_ry = torch::tensor({0, 1, 2, 3, 4, 5, 6, 7, 8, 9,  2, 5, 8}, torch::kInt32);

  // 7 nodes (0..4 movable, 5..6 fixed)
  auto pin_to_node = torch::tensor({0, 1, 0, 2, 5, 1, 2, 3, 4, 6}, torch::kLong).to(device);
  return {std::move(star), topo_sort, topo_start, pin_fa, pin_rx, pin_ry, pnet_start, 10, 7, 5, pin_to_node};
}

void check_finite_diff_and_majorizer(const torch::Device& device) {
  auto c = make_synthetic_circuit(device);
  const auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(device);
  // Place pins so that vertex 11 (x=pin6, y=pin5) is very close to vertex 12 (x=pin7, y=pin8)
  // on x (|x6 - x7| = 0.5 < 2*gamma) to exercise active coordinate coalescing!
  auto pin_pos = torch::tensor({
      // x[0..9]
      1.0, 9.0,
      2.0, 7.5, 12.0,
      0.0, 5.0, 5.4, 11.0, 14.5,
      // y[0..9]
      0.5, 4.2,
      3.0, 8.5, 1.2,
      2.0, 2.3, 9.0, 6.0, 10.5
  }, opts);
  auto caps = torch::tensor({0.0, 0.12, 0.0, 0.15, 0.08, 0.0, 0.10, 0.14, 0.09, 0.11}, opts);
  auto delay_w = torch::tensor({1.3, 0.9, 1.7, 0.6, 1.1, 0.8, 1.4}, opts);
  auto star_load_w = torch::tensor({0.2, 0.1, 0.3, 0.15, 0.25, 0.05, 0.2}, opts);
  auto group_env_w = torch::tensor({0.4, 0.7, 1.2}, opts);
  const double gamma = 0.8;

  for (double coalesce_tau : {0.0, 2.0 * gamma}) {
    auto cs = CoalescedSteiner::build_from_tensors(
        c.star, c.topo_sort, c.topo_start, c.pin_fa, c.pin_rx, c.pin_ry, c.pnet_start,
        pin_pos, caps, 100, coalesce_tau);
    TORCH_CHECK(cs.num_edges() == 10, "expected 1+3+6=10 Steiner edges, got ", cs.num_edges());
    if (coalesce_tau > 0.0) {
      TORCH_CHECK(cs.coalesced_axis_merges() > 0, "expected 2*gamma coordinate coalescing merges");
    }

    for (auto dist : {StarDistance::WeightedAverage, StarDistance::LogSumExp}) {
      for (auto lgeom : {StarLoadGeometry::Pair, StarLoadGeometry::NetLogSumExp, StarLoadGeometry::CoalescedSteinerLse}) {
        auto eval = [&](const torch::Tensor& p) {
          return cs.objective(c.star, p, caps, delay_w, star_load_w, group_env_w, dist, lgeom, gamma);
        };
        auto p = pin_pos.clone().requires_grad_(true);
        auto obj = eval(p);
        auto g = torch::autograd::grad({obj}, {p})[0];

        // 1. Translation invariance on x and y
        near(g.narrow(0, 0, c.num_pins).sum().item<double>(), 0.0, 1e-8);
        near(g.narrow(0, c.num_pins, c.num_pins).sum().item<double>(), 0.0, 1e-8);

        // 2. Finite difference check for every coordinate
        const double eps = 1e-5;
        for (int64_t i = 0; i < p.numel(); ++i) {
          auto d = torch::zeros_like(pin_pos);
          d[i] = eps;
          const double fd = ((eval(pin_pos + d) - eval(pin_pos - d)) / (2.0 * eps)).item<double>();
          near(g[i].item<double>(), fd, 2e-6);
        }

        // 3. Exact Gershgorin / Loewner majorizer verification for convex LSE distance:
        //    Verify D - H >= 0 and D + H >= 0 on movable node coordinates!
        if (dist == StarDistance::LogSumExp) {
          // Build node-level objective via pin_pos(node_pos) = gather(node_pos, pin_to_node)
          auto node_pos_init = torch::rand({2 * c.num_nodes}, opts) * 10.0;
          auto node_eval = [&](const torch::Tensor& np) {
            auto nx = np.narrow(0, 0, c.num_nodes);
            auto ny = np.narrow(0, c.num_nodes, c.num_nodes);
            auto pp = torch::cat({nx.index_select(0, c.pin_to_node), ny.index_select(0, c.pin_to_node)}, 0);
            return cs.objective(c.star, pp, caps, delay_w, star_load_w, group_env_w, dist, lgeom, gamma);
          };
          auto nx0 = node_pos_init.narrow(0, 0, c.num_nodes);
          auto ny0 = node_pos_init.narrow(0, c.num_nodes, c.num_nodes);
          auto pp0 = torch::cat({nx0.index_select(0, c.pin_to_node), ny0.index_select(0, c.pin_to_node)}, 0);
          auto cs_node = CoalescedSteiner::build_from_tensors(
              c.star, c.topo_sort, c.topo_start, c.pin_fa, c.pin_rx, c.pin_ry, c.pnet_start,
              pp0, caps, 100, coalesce_tau);
          auto diag_full = cs_node.rowsum(c.star, pp0, caps, delay_w, star_load_w, group_env_w,
                                          c.pin_to_node, c.num_nodes, c.num_movable, dist, lgeom, gamma, 2, true);
          // Fixed nodes must have 0 curvature
          for (int64_t n = c.num_movable; n < c.num_nodes; ++n) {
            near(diag_full[n].item<double>(), 0.0, 1e-12);
            near(diag_full[c.num_nodes + n].item<double>(), 0.0, 1e-12);
          }
          // Compute exact numerical Hessian over movable coordinates [0..M-1] U [N..N+M-1]
          std::vector<int64_t> mov_idx;
          for (int64_t n = 0; n < c.num_movable; ++n) mov_idx.push_back(n);
          for (int64_t n = 0; n < c.num_movable; ++n) mov_idx.push_back(c.num_nodes + n);
          const int64_t K = static_cast<int64_t>(mov_idx.size());
          auto H = torch::zeros({K, K}, torch::kFloat64);
          auto eval_grad = [&](const torch::Tensor& np) {
            auto np_g = np.clone().requires_grad_(true);
            auto nx = np_g.narrow(0, 0, c.num_nodes);
            auto ny = np_g.narrow(0, c.num_nodes, c.num_nodes);
            auto pp = torch::cat({nx.index_select(0, c.pin_to_node), ny.index_select(0, c.pin_to_node)}, 0);
            auto o = cs_node.objective(c.star, pp, caps, delay_w, star_load_w, group_env_w, dist, lgeom, gamma);
            return torch::autograd::grad({o}, {np_g})[0].cpu();
          };
          const double h_eps = 1e-5;
          for (int64_t j = 0; j < K; ++j) {
            auto dp = torch::zeros_like(node_pos_init);
            dp[mov_idx[static_cast<size_t>(j)]] = h_eps;
            auto gp = eval_grad(node_pos_init + dp);
            auto gm = eval_grad(node_pos_init - dp);
            for (int64_t i = 0; i < K; ++i) {
              H[i][j] = (gp[mov_idx[static_cast<size_t>(i)]] - gm[mov_idx[static_cast<size_t>(i)]]) / (2.0 * h_eps);
            }
          }
          H = 0.5 * (H + H.t());
          auto D_vec = torch::zeros({K}, torch::kFloat64);
          auto diag_cpu = diag_full.cpu();
          for (int64_t i = 0; i < K; ++i) D_vec[i] = diag_cpu[mov_idx[static_cast<size_t>(i)]];
          auto D = torch::diag(D_vec);
          const double min_eig_pos = std::get<0>(torch::linalg_eigh(D - H)).min().item<double>();
          const double min_eig_neg = std::get<0>(torch::linalg_eigh(D + H)).min().item<double>();
          TORCH_CHECK(min_eig_pos >= -1e-5, "Gershgorin majorizer D - H not PSD: min_eig=", min_eig_pos);
          TORCH_CHECK(min_eig_neg >= -1e-5, "Gershgorin majorizer D + H not PSD: min_eig=", min_eig_neg);
        }
      }
    }
  }
}

void check_cuda_vs_cpu_parity() {
  auto c_cpu = make_synthetic_circuit(torch::kCPU);
  auto c_gpu = make_synthetic_circuit(torch::kCUDA);

  torch::manual_seed(123);
  auto pos_f64 = torch::rand({2 * c_cpu.num_pins}, torch::kFloat64) * 15.0;
  auto caps_f64 = torch::rand({c_cpu.num_pins}, torch::kFloat64) * 0.2;
  auto dw_f64 = torch::rand({c_cpu.star.pair_count()}, torch::kFloat64) * 2.5;
  auto slw_f64 = torch::rand({c_cpu.star.pair_count()}, torch::kFloat64) * 0.8;
  auto gew_f64 = torch::rand({c_cpu.star.num_groups()}, torch::kFloat64) * 1.5;

  const double gamma = 1.25;
  for (auto dtype : {torch::kFloat64, torch::kFloat32}) {
    const double tol = (dtype == torch::kFloat64) ? 1e-9 : 1e-4;
    auto pos_c = pos_f64.to(dtype);
    auto caps_c = caps_f64.to(dtype);
    auto dw_c = dw_f64.to(dtype);
    auto slw_c = slw_f64.to(dtype);
    auto gew_c = gew_f64.to(dtype);

    auto pos_g = pos_c.to(torch::kCUDA);
    auto caps_g = caps_c.to(torch::kCUDA);
    auto dw_g = dw_c.to(torch::kCUDA);
    auto slw_g = slw_c.to(torch::kCUDA);
    auto gew_g = gew_c.to(torch::kCUDA);

    auto cs_cpu = CoalescedSteiner::build_from_tensors(
        c_cpu.star, c_cpu.topo_sort, c_cpu.topo_start, c_cpu.pin_fa, c_cpu.pin_rx, c_cpu.pin_ry,
        c_cpu.pnet_start, pos_c, caps_c, 100, 2.0 * gamma);
    auto cs_gpu = CoalescedSteiner::build_from_tensors(
        c_gpu.star, c_gpu.topo_sort, c_gpu.topo_start, c_gpu.pin_fa, c_gpu.pin_rx, c_gpu.pin_ry,
        c_gpu.pnet_start, pos_g, caps_g, 100, 2.0 * gamma);
    TORCH_CHECK(cs_cpu.num_edges() == cs_gpu.num_edges(), "edge count mismatch");

    for (auto dist : {StarDistance::L1, StarDistance::WeightedAverage, StarDistance::LogSumExp}) {
      for (auto lgeom : {StarLoadGeometry::Pair, StarLoadGeometry::NetLogSumExp, StarLoadGeometry::CoalescedSteinerLse}) {
        auto pc = pos_c.clone().requires_grad_(true);
        auto pg = pos_g.clone().requires_grad_(true);
        auto oc = cs_cpu.objective(c_cpu.star, pc, caps_c, dw_c, slw_c, gew_c, dist, lgeom, gamma);
        auto og = cs_gpu.objective(c_gpu.star, pg, caps_g, dw_g, slw_g, gew_g, dist, lgeom, gamma);
        auto gc = torch::autograd::grad({oc}, {pc})[0];
        auto gg = torch::autograd::grad({og}, {pg})[0].cpu();
        const double obj_rel = std::abs(oc.item<double>() - og.item<double>())
            / std::max(1.0, std::abs(oc.item<double>()));
        TORCH_CHECK(obj_rel <= tol, "CoalescedSteiner CUDA-vs-CPU obj mismatch: ", obj_rel);
        const double grad_rel = (gc - gg).abs().max().item<double>() / std::max(1.0, gc.abs().max().item<double>());
        TORCH_CHECK(grad_rel <= tol, "CoalescedSteiner CUDA-vs-CPU grad mismatch: ", grad_rel);

        auto rc = cs_cpu.rowsum(c_cpu.star, pos_c, caps_c, dw_c, slw_c, gew_c, c_cpu.pin_to_node,
                                c_cpu.num_nodes, c_cpu.num_movable, dist, lgeom, gamma, 2, true);
        auto rg = cs_gpu.rowsum(c_gpu.star, pos_g, caps_g, dw_g, slw_g, gew_g, c_gpu.pin_to_node,
                                c_gpu.num_nodes, c_gpu.num_movable, dist, lgeom, gamma, 2, true).cpu();
        const double rs_rel = (rc - rg).abs().max().item<double>() / std::max(1.0, rc.abs().max().item<double>());
        TORCH_CHECK(rs_rel <= tol, "CoalescedSteiner CUDA-vs-CPU rowsum mismatch: ", rs_rel);
      }

      auto [sc, lc] = cs_cpu.edge_delay_slopes(pos_c, dw_c, dist, gamma);
      auto [sg, lg] = cs_gpu.edge_delay_slopes(pos_g, dw_g, dist, gamma);
      const double s_rel = (sc - sg.cpu()).abs().max().item<double>() / std::max(1.0, sc.abs().max().item<double>());
      const double l_rel = (lc - lg.cpu()).abs().max().item<double>() / std::max(1.0, lc.abs().max().item<double>());
      TORCH_CHECK(s_rel <= tol && l_rel <= tol, "edge_delay_slopes CUDA-vs-CPU mismatch: ", s_rel, ", ", l_rel);
    }
  }
}

void check_lcb_ff_clock_autoguard_and_scalar_override() {
  // Build a minimal MacroPlaceDB with:
  //  - Node 0 (movable LCB), Node 1 (movable FF1), Node 2 (movable FF2), Node 3 (fixed IO/CTS root)
  //  - Net 0 (root clock): driven by fixed Node 3 (pin 0) -> Node 0 input (pin 1)
  //  - Net 1 (leaf clock): driven by movable Node 0 OUTPUT (pin 2) -> FF1.CK (pin 3), FF2.CK (pin 4)
  MacroPlaceDB db;
  db.num_physical_nodes = 4;
  db.num_terminals = 1;  // node 3 is fixed; movable = [0, 1, 2]
  db.num_terminal_NIs = 0;
  db.pin2node_map = {3, 0, 0, 1, 2};
  db.pin2net_map = {0, 0, 1, 1, 1};
  db.flat_net2pin_map = {0, 1, 2, 3, 4};
  db.flat_net2pin_start_map = {0, 2, 5};
  db.pin_direct = {"OUTPUT", "INPUT", "OUTPUT", "INPUT", "INPUT"};
  db.timing.emplace();
  db.timing->clock_pins.data = {1, 3, 4};  // LCB.I on root net 0, FF1.CK & FF2.CK on leaf net 1
  db.timing->inst_main_id.data = {0, 1, 1, -1};
  db.timing->inst_libcell_offset.data = {0, 0, 0, 0};
  db.timing->main_id_2_cell_id_start.data = {0, 1, 2};
  db.timing->cell_id_2_arc_id_start.data = {0, 1, 2};

  // Root clock net IDs must include net 0 and exclude movable-LCB leaf net 1!
  const auto root_ids = LcbFfClock::root_clock_net_ids(db, 100);
  TORCH_CHECK(root_ids == std::vector<int32_t>{0}, "root_clock_net_ids must exclude movable-LCB leaf clock net");

  auto clk = LcbFfClock::build(db, 100, 1.0, 0.1, 1.0);
  TORCH_CHECK(clk.has_leaf_clocks() && clk.leaf_pair_count() == 2 && clk.leaf_net_ids() == std::vector<int32_t>{1},
              "movable LCB clock net must be classified as leaf clock");

  // Strict auto-guard test: if the LCB node becomes fixed (Post-CTS), has_leaf_clocks() MUST become false!
  MacroPlaceDB fixed_db = db;
  fixed_db.num_terminals = 4;  // all 4 nodes fixed -> 0 movable nodes
  const auto fixed_roots = LcbFfClock::root_clock_net_ids(fixed_db, 100);
  TORCH_CHECK(fixed_roots.size() == 2, "Post-CTS fixed clock nets must all remain root/ignored");
  auto fixed_clk = LcbFfClock::build(fixed_db, 100, 1.0, 0.1, 1.0);
  TORCH_CHECK(!fixed_clk.has_leaf_clocks(), "Post-CTS fixed clock tree must auto-guard to no-op");

  // ScalarTimingRuntime StarClockOverride launch & capture arrival gradient sign verification
  TimingPropagation tp;
  tp.num_pins = 4;  // pin 0: launch Q, pin 1: capture D, pin 2: launch CK, pin 3: capture CK
  tp.dtype = torch::kFloat64;
  tp.production_fast_loop = true;
  tp.timing_aggregation_mode = "hard";
  tp.pin_net = torch::tensor({0, 0, 1, 1}, torch::kLong);
  // Level-0 clk2q arc: clock row 0 -> Q pin 0
  tp.flat_inst_arcs_by_level = torch::tensor({{0, 0, 0, 0, 1, 1}}, torch::kLong);
  tp.flat_inst_arcs_by_level_start = torch::tensor({0, 1}, torch::kLong);
  tp.endpoints_timing_check_arcs = torch::empty({0, 7}, torch::kLong);
  tp.endpoint_max_valid_by_pin = torch::ones({4, 2}, torch::kBool);
  auto lut = LutsInfo(torch::tensor({{2.0, 2.0, 2.0, 2.0}}, torch::kFloat64),
                      torch::tensor({{0.0, 10.0}}, torch::kFloat64),
                      torch::tensor({{0.0, 10.0}}, torch::kFloat64),
                      torch::tensor({{2, 2}}, torch::kLong));
  tp.arcs_info = {lut, lut, lut, lut, lut, lut};

  ScalarTimingData sd;
  sd.start_points = torch::tensor({0}, torch::kLong);
  sd.end_points = torch::tensor({1}, torch::kLong);
  sd.clock_pins = torch::tensor({2, 3}, torch::kLong);
  sd.input_delays = {torch::tensor({-1e6}, torch::kFloat64), torch::tensor({-1e6}, torch::kFloat64)};
  sd.input_slew = {torch::zeros({1}, torch::kFloat64), torch::zeros({1}, torch::kFloat64)};
  sd.clock_slew = {torch::ones({2}, torch::kFloat64), torch::ones({2}, torch::kFloat64)};
  sd.endpoint_required = {torch::tensor({5.0}, torch::kFloat64), torch::tensor({5.0}, torch::kFloat64)};
  sd.backend_endpoint_slew = {torch::ones({1}, torch::kFloat64), torch::ones({1}, torch::kFloat64)};
  sd.net_arcs = torch::tensor({{0, 1}}, torch::kLong);
  sd.net_arcs_start = torch::tensor({0, 1, 1}, torch::kLong);
  sd.net_driver = torch::tensor({0, -1}, torch::kLong);
  // Capture setup constraint: clock row 1 -> endpoint D pin 1
  sd.constraints = torch::tensor({{1, 1, 0, 0, 1, 1}}, torch::kLong);
  sd.constraint_valid = torch::ones({1, 2}, torch::kBool);

  ScalarTimingRuntime runtime(tp, sd);
  StarClockOverride ov;
  ov.clk_pins = sd.clock_pins;
  ov.leaf_row_mask = torch::tensor({true, true}, torch::kBool);
  ov.clk_r_aat = torch::tensor({1.0, 1.0}, torch::kFloat64).requires_grad_(true);
  ov.clk_f_aat = torch::tensor({1.0, 1.0}, torch::kFloat64).requires_grad_(true);
  ov.base_r_aat = torch::zeros({2}, torch::kFloat64);
  ov.base_f_aat = torch::zeros({2}, torch::kFloat64);
  ov.clk_r_slew = torch::ones({2}, torch::kFloat64);
  ov.clk_f_slew = torch::ones({2}, torch::kFloat64);
  tp.star_clock_override = &ov;

  auto net_d = torch::tensor({0.0, 4.0, 0.0, 0.0}, torch::kFloat64);
  auto net_i = torch::zeros({4}, torch::kFloat64);
  auto net_c = torch::ones({4}, torch::kFloat64);
  auto metrics = runtime.forward({net_d, net_d}, {net_i, net_i}, {net_c, net_c});
  // Launch AT at Q = 1 + 2 = 3, at D = 3 + 4 = 7; Capture RAT at D = 5 + 1 - 2 = 4 => slack = -3 < 0!
  near(metrics.tns.item<double>(), -3.0, 1e-6);
  auto grads = torch::autograd::grad({-metrics.tns}, {ov.clk_r_aat, ov.clk_f_aat}, {}, false, false, true);
  // Launch clock row 0 has positive gradient (+1), capture clock row 1 has negative gradient (-1)
  const auto g_sum = grads[0] + grads[1];
  TORCH_CHECK(g_sum[0].item<double>() > 0.5, "launch clock gradient must be positive, got ", g_sum[0].item<double>());
  TORCH_CHECK(g_sum[1].item<double>() < -0.5, "capture clock gradient must be negative, got ", g_sum[1].item<double>());
}

void check_calibrated_segment_rc_grad_and_hessian(const torch::Device& device) {
  auto c = make_synthetic_circuit(device);
  torch::manual_seed(2026);
  const auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(device);
  auto pos = torch::rand({2 * c.num_pins}, opts) * 12.0 + 1.0;
  auto caps = torch::rand({c.num_pins}, opts) * 0.25 + 0.05;
  auto dw = torch::rand({c.star.pair_count()}, opts) * 2.0 + 0.2;
  auto slw = torch::rand({c.star.pair_count()}, opts) * 0.6 + 0.1;
  auto gew = torch::rand({c.star.num_groups()}, opts) * 1.2 + 0.2;

  // Build heterogeneous per-net / per-segment 3D calibration (different H/V layer RC + detour inflation)
  SteinerSegmentRcCalibration cal;
  const int64_t nn = 3;
  cal.num_placement_nets = nn;
  cal.dbu_per_um = 1000.0;
  cal.coord_unscale = 1000.0;
  cal.gcell_pitch_dbu = 3000;
  cal.min_r_bound = 0.05;
  cal.max_r_bound = 5.0;
  cal.min_c_bound = 0.005;
  cal.max_c_bound = 1.0;
  cal.net_valid = {1, 1, 1};
  cal.net_r_x = {0.40, 0.90, 0.25};
  cal.net_c_x = {0.06, 0.18, 0.05};
  cal.net_r_y = {0.85, 0.35, 0.70};
  cal.net_c_y = {0.15, 0.08, 0.14};
  cal.net_gr_len_x_um = {18.0, 26.0, 14.0};
  cal.net_gr_len_y_um = {22.0, 15.0, 19.0};
  // Also supply a few local routed 3D segments on net 0 & net 2 with distinct layer RC
  cal.net_seg_start = {0, 2, 2, 4};
  cal.segs = {
      {1000, 1000, 10000, 1000, 1, 0.30f, 0.07f},
      {10000, 1000, 10000, 10000, 0, 1.10f, 0.19f},
      {1000, 1000, 12000, 1000, 1, 1.20f, 0.22f},
      {12000, 1000, 12000, 12000, 0, 0.28f, 0.06f},
  };

  const double gamma = 1.1;
  auto cs = CoalescedSteiner::build_from_tensors(
      c.star, c.topo_sort, c.topo_start, c.pin_fa, c.pin_rx, c.pin_ry,
      c.pnet_start, pos, caps, 100, 2.0 * gamma, 1, nullptr, -1, &cal);
  TORCH_CHECK(cs.has_segment_rc_calibration() && cs.calibrated_edge_count() == cs.num_edges(),
              "All covered Steiner edges must receive calibrated (edge_r, edge_c)");

  // Verify heterogeneous segment coefficients actually differ from uniform defaults
  bool any_diff_r = false, any_diff_c = false;
  for (int64_t e = 0; e < cs.num_edges(); ++e) {
    if (std::abs(cs.edge_r_cpu()[static_cast<size_t>(e)] - cs.r_unit) > 1e-6) any_diff_r = true;
    if (std::abs(cs.edge_c_cpu()[static_cast<size_t>(e)] - cs.c_unit) > 1e-6) any_diff_c = true;
  }
  TORCH_CHECK(any_diff_r && any_diff_c, "Calibrated segment coefficients must vary per segment");

  // Finite-difference gradcheck + exact Gershgorin Hessian majorizer check across smooth distances
  const double eps = 1e-5;
  for (auto dist : {StarDistance::WeightedAverage, StarDistance::LogSumExp}) {
    for (auto lgeom : {StarLoadGeometry::Pair, StarLoadGeometry::NetLogSumExp, StarLoadGeometry::CoalescedSteinerLse}) {
      auto p_var = pos.clone().requires_grad_(true);
      auto obj = cs.objective(c.star, p_var, caps, dw, slw, gew, dist, lgeom, gamma);
      auto grad = torch::autograd::grad({obj}, {p_var})[0].cpu();

      auto pos_cpu = pos.cpu();
      double max_rel_err = 0.0;
      for (int64_t i = 0; i < pos_cpu.numel(); ++i) {
        auto pp = pos_cpu.clone();
        auto pm = pos_cpu.clone();
        pp[i] += eps;
        pm[i] -= eps;
        const double fp = cs.objective(c.star, pp.to(device), caps, dw, slw, gew, dist, lgeom, gamma).item<double>();
        const double fm = cs.objective(c.star, pm.to(device), caps, dw, slw, gew, dist, lgeom, gamma).item<double>();
        const double fd = (fp - fm) / (2.0 * eps);
        const double an = grad[i].item<double>();
        const double rel = std::abs(an - fd) / std::max(1.0, std::abs(fd));
        max_rel_err = std::max(max_rel_err, rel);
      }
      TORCH_CHECK(max_rel_err < 1e-6, "Calibrated CoalescedSteiner gradcheck failed: ", max_rel_err);

      // Verify Gershgorin rowsum majorizes true diagonal Hessian on every movable coordinate
      auto rs = cs.rowsum(c.star, pos, caps, dw, slw, gew, c.pin_to_node,
                          c.num_nodes, c.num_movable, dist, lgeom, gamma, 2, true).cpu();
      const auto p2n_cpu = c.pin_to_node.cpu();
      const auto* p2n = p2n_cpu.data_ptr<int64_t>();
      for (int64_t nd = 0; nd < c.num_movable; ++nd) {
        for (int axis = 0; axis < 2; ++axis) {
          auto pp = pos_cpu.clone();
          auto pm = pos_cpu.clone();
          for (int64_t pi = 0; pi < c.num_pins; ++pi) {
            if (p2n[pi] == nd) {
              pp[axis * c.num_pins + pi] += eps;
              pm[axis * c.num_pins + pi] -= eps;
            }
          }
          const double f0 = obj.item<double>();
          const double fp = cs.objective(c.star, pp.to(device), caps, dw, slw, gew, dist, lgeom, gamma).item<double>();
          const double fm = cs.objective(c.star, pm.to(device), caps, dw, slw, gew, dist, lgeom, gamma).item<double>();
          const double h_diag = (fp - 2.0 * f0 + fm) / (eps * eps);
          const double r_val = rs[axis * c.num_nodes + nd].item<double>();
          TORCH_CHECK(r_val + 1e-5 >= h_diag,
                      "Calibrated CoalescedSteiner rowsum must majorize diagonal Hessian: rowsum=",
                      r_val, " < h_diag=", h_diag);
        }
      }
    }
  }
}

void check_offpath_sibling_and_impulse_exact_fd(const torch::Device& device) {
  // 1. Four-receiver rooted Y-tree fixture:
  //    Driver pin 0 at (0, 0) -> Steiner vertex 5 at (10, 0) [trunk len = 10 um]
  //    Steiner 5 -> crit sink 1 at (18, 0) [branch = 8 um, C_pin = 2]
  //    Steiner 5 -> moving off-path sibling 2 at (10, 12) [branch = 12 um, C_pin = 6, c_y = 0.3]
  //    Steiner 5 -> off-path sibling 3 at (10, -5) [branch = 5 um, C_pin = 1]
  //    Steiner 5 -> off-path sibling 4 at (3, 0)  [branch = 7 um, C_pin = 1]
  //    r_unit = 0.002, c_unit = 0.2 (sibling 2 vertical branch calibrated to c_y = 0.3),
  //    beta_d = 0.4 -> group_env_load = c_unit * beta_d = 0.08, delay_w = {1, 0, 0, 0}.
  const auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(device);
  auto arcs = torch::tensor({{0, 1}, {0, 2}, {0, 3}, {0, 4}}, torch::kLong);
  auto t_starts = torch::tensor({0, 4}, torch::kLong);
  auto t_drivers = torch::tensor({0}, torch::kLong);
  auto pin2net = torch::tensor({0, 0, 0, 0, 0}, torch::kLong);
  auto pnet_start = torch::tensor({0, 5}, torch::kLong);
  StarPinPair star(arcs, t_starts, t_drivers, pin2net, pnet_start, 100, /*r=*/0.002, /*c=*/0.2, /*u=*/1.0);
  star.to(device);

  auto topo_sort = torch::tensor({0, 5, 1, 2, 3, 4}, torch::kInt32);
  auto topo_start = torch::tensor({0, 6}, torch::kInt32);
  auto pin_fa = torch::tensor({-1, 5, 5, 5, 5, 0}, torch::kInt32);
  // Steiner 5 sits at (x=pin2=10, y=pin0=0)
  auto pin_rx = torch::tensor({0, 1, 2, 3, 4, 2}, torch::kInt32);
  auto pin_ry = torch::tensor({0, 1, 2, 3, 4, 0}, torch::kInt32);
  auto pin_pos = torch::tensor({
      // x[0..4]
      0.0, 18.0, 10.0, 10.0, 3.0,
      // y[0..4]
      0.0,  0.0, 12.0, -5.0, 0.0
  }, opts);
  auto caps = torch::tensor({0.0, 2.0, 6.0, 1.0, 1.0}, opts);
  auto delay_w = torch::tensor({1.0, 0.0, 0.0, 0.0}, opts);
  auto star_load_w = torch::zeros({4}, opts);
  auto group_env_w = torch::tensor({0.2 * 0.4}, opts);  // c_unit * beta_d

  // Calibrate vertical branch (moving sibling 2) to c_y = 0.3 while horizontal branches keep c_x = 0.2
  SteinerSegmentRcCalibration cal;
  cal.num_placement_nets = 1;
  cal.net_valid = {1};
  cal.net_r_x = {0.002};
  cal.net_r_y = {0.002};
  cal.net_c_x = {0.2};
  cal.net_c_y = {0.3};
  cal.net_gr_len_x_um = {0.0};
  cal.net_gr_len_y_um = {0.0};
  cal.min_r_bound = 1e-6;
  cal.max_r_bound = 10.0;
  cal.min_c_bound = 1e-6;
  cal.max_c_bound = 10.0;

  auto cs = CoalescedSteiner::build_from_tensors(
      star, topo_sort, topo_start, pin_fa, pin_rx, pin_ry, pnet_start,
      pin_pos, caps, 100, /*coalesce_tau=*/0.0, 0, nullptr, -1, &cal);

  // (a) Exact load + Elmore sibling derivative: g_f = 0.3 * (0.4 + 0.002 * 10) = 0.126
  {
    auto p = pin_pos.clone().requires_grad_(true);
    auto o = cs.objective(star, p, caps, delay_w, star_load_w, group_env_w,
                          StarDistance::L1, StarLoadGeometry::CoalescedSteinerLse, 0.5);
    auto g = torch::autograd::grad({o}, {p})[0].cpu();
    const double gy_sib2 = g[5 + 2].item<double>();
    near(gy_sib2, 0.126, 1e-9);
    // Central finite difference check on y[2]
    const double eps = 1e-4;
    auto dp = torch::zeros_like(pin_pos);
    dp[5 + 2] = eps;
    const double fp = cs.objective(star, pin_pos + dp, caps, delay_w, star_load_w, group_env_w,
                                   StarDistance::L1, StarLoadGeometry::CoalescedSteinerLse, 0.5).item<double>();
    const double fm = cs.objective(star, pin_pos - dp, caps, delay_w, star_load_w, group_env_w,
                                   StarDistance::L1, StarLoadGeometry::CoalescedSteinerLse, 0.5).item<double>();
    near(gy_sib2, (fp - fm) / (2.0 * eps), 1e-9);
  }

  // (b) Exact load + Elmore + second-moment impulse (eta = 0.5 on crit sink 1):
  //     Must match central finite difference across ALL coordinates to < 1e-7!
  {
    auto imp_w = torch::tensor({0.5, 0.0, 0.0, 0.0}, opts);
    auto p = pin_pos.clone().requires_grad_(true);
    auto o = cs.objective(star, p, caps, delay_w, star_load_w, group_env_w,
                          StarDistance::LogSumExp, StarLoadGeometry::CoalescedSteinerLse, 0.2, imp_w);
    auto g = torch::autograd::grad({o}, {p})[0].cpu();
    const double eps = 1e-5;
    for (int64_t i = 0; i < p.numel(); ++i) {
      auto dp = torch::zeros_like(pin_pos);
      dp[i] = eps;
      const double fp = cs.objective(star, pin_pos + dp, caps, delay_w, star_load_w, group_env_w,
                                     StarDistance::LogSumExp, StarLoadGeometry::CoalescedSteinerLse, 0.2, imp_w).item<double>();
      const double fm = cs.objective(star, pin_pos - dp, caps, delay_w, star_load_w, group_env_w,
                                     StarDistance::LogSumExp, StarLoadGeometry::CoalescedSteinerLse, 0.2, imp_w).item<double>();
      const double fd = (fp - fm) / (2.0 * eps);
      near(g[i].item<double>(), fd, 1e-6);
    }
    // Verify L1 exact analytical impulse + load + Elmore sibling gradient > load + Elmore alone
    auto p_l1 = pin_pos.clone().requires_grad_(true);
    auto o_l1 = cs.objective(star, p_l1, caps, delay_w, star_load_w, group_env_w,
                             StarDistance::L1, StarLoadGeometry::CoalescedSteinerLse, 0.5, imp_w);
    auto g_l1 = torch::autograd::grad({o_l1}, {p_l1})[0].cpu();
    const double gy_imp = g_l1[5 + 2].item<double>();
    auto dp = torch::zeros_like(pin_pos);
    dp[5 + 2] = 1e-4;
    const double fp_l1 = cs.objective(star, pin_pos + dp, caps, delay_w, star_load_w, group_env_w,
                                      StarDistance::L1, StarLoadGeometry::CoalescedSteinerLse, 0.5, imp_w).item<double>();
    const double fm_l1 = cs.objective(star, pin_pos - dp, caps, delay_w, star_load_w, group_env_w,
                                      StarDistance::L1, StarLoadGeometry::CoalescedSteinerLse, 0.5, imp_w).item<double>();
    near(gy_imp, (fp_l1 - fm_l1) / (2.0e-4), 1e-8);
    TORCH_CHECK(gy_imp > 0.126 + 1e-4, "impulse pathway must add positive resistive-slew sibling pull, got ", gy_imp);
  }

  // (c) Multi-net synthetic circuit (deg=2, 3, 5) full-coordinate impulse FD check
  {
    auto c = make_synthetic_circuit(device);
    auto p0 = torch::tensor({
        1.0, 9.0, 2.0, 7.5, 12.0, 0.0, 5.0, 5.4, 11.0, 14.5,
        0.5, 4.2, 3.0, 8.5, 1.2, 2.0, 2.3, 9.0, 6.0, 10.5
    }, opts);
    auto mcaps = torch::tensor({0.0, 0.12, 0.0, 0.15, 0.08, 0.0, 0.10, 0.14, 0.09, 0.11}, opts);
    auto mdw = torch::tensor({1.3, 0.9, 1.7, 0.6, 1.1, 0.8, 1.4}, opts);
    auto mslw = torch::tensor({0.2, 0.1, 0.3, 0.15, 0.25, 0.05, 0.2}, opts);
    auto mgew = torch::tensor({0.4, 0.7, 1.2}, opts);
    auto mimp = torch::tensor({0.3, 0.25, 0.4, 0.15, 0.2, 0.35, 0.1}, opts);
    auto mcs = CoalescedSteiner::build_from_tensors(
        c.star, c.topo_sort, c.topo_start, c.pin_fa, c.pin_rx, c.pin_ry, c.pnet_start,
        p0, mcaps, 100, 1.6);
    auto p = p0.clone().requires_grad_(true);
    auto o = mcs.objective(c.star, p, mcaps, mdw, mslw, mgew,
                           StarDistance::LogSumExp, StarLoadGeometry::CoalescedSteinerLse, 0.8, mimp);
    auto g = torch::autograd::grad({o}, {p})[0].cpu();
    near(g.narrow(0, 0, c.num_pins).sum().item<double>(), 0.0, 1e-8);
    near(g.narrow(0, c.num_pins, c.num_pins).sum().item<double>(), 0.0, 1e-8);
    const double eps = 1e-5;
    for (int64_t i = 0; i < p.numel(); ++i) {
      auto dp = torch::zeros_like(p0);
      dp[i] = eps;
      const double fp = mcs.objective(c.star, p0 + dp, mcaps, mdw, mslw, mgew,
                                      StarDistance::LogSumExp, StarLoadGeometry::CoalescedSteinerLse, 0.8, mimp).item<double>();
      const double fm = mcs.objective(c.star, p0 - dp, mcaps, mdw, mslw, mgew,
                                      StarDistance::LogSumExp, StarLoadGeometry::CoalescedSteinerLse, 0.8, mimp).item<double>();
      near(g[i].item<double>(), (fp - fm) / (2.0 * eps), 2e-6);
    }
  }
}

void check_large_k_segment_rc_calibration_perf_and_64bit_dbu(const torch::Device& device) {
  // Net 0: small 3-pin net (2 segments <= 128) at >4mm raw-DBU coordinates -> exact local bbox matching.
  // Net 1: 1024-pin HFN (1023 edges, 2048 segments > 128) -> O(1) per-edge net-level directional RC, no O(K^2).
  constexpr int64_t kSmallDeg = 3;
  constexpr int64_t kBigDeg = 1024;
  constexpr int64_t kPins = kSmallDeg + kBigDeg;
  const int64_t kPairs = (kSmallDeg - 1) + (kBigDeg - 1);

  std::vector<int64_t> arcs_vec;
  arcs_vec.reserve(static_cast<size_t>(2 * kPairs));
  arcs_vec.push_back(0); arcs_vec.push_back(1);
  arcs_vec.push_back(0); arcs_vec.push_back(2);
  for (int64_t i = 1; i < kBigDeg; ++i) {
    arcs_vec.push_back(kSmallDeg);
    arcs_vec.push_back(kSmallDeg + i);
  }
  auto arcs = torch::tensor(arcs_vec, torch::kLong).reshape({kPairs, 2});
  auto t_starts = torch::tensor({int64_t{0}, kSmallDeg - 1, kPairs}, torch::kLong);
  auto t_drivers = torch::tensor({int64_t{0}, kSmallDeg}, torch::kLong);
  std::vector<int64_t> pin2net_vec(static_cast<size_t>(kPins), 1);
  for (int64_t i = 0; i < kSmallDeg; ++i) pin2net_vec[static_cast<size_t>(i)] = 0;
  auto pin2net = torch::tensor(pin2net_vec, torch::kLong);
  auto pnet_start = torch::tensor({int64_t{0}, kSmallDeg, kPins}, torch::kLong);

  StarPinPair star(arcs, t_starts, t_drivers, pin2net, pnet_start, 2048, 0.5, 0.1, 1.0);
  star.to(device);

  // Build simple rooted trees:
  // Net 0: 0 -> 1 -> 2; Net 1: binary tree on kSmallDeg .. kPins-1
  std::vector<int32_t> topo_vec(static_cast<size_t>(kPins));
  std::vector<int32_t> fa_vec(static_cast<size_t>(kPins), -1);
  std::vector<int32_t> rx_vec(static_cast<size_t>(kPins));
  std::vector<int32_t> ry_vec(static_cast<size_t>(kPins));
  for (int64_t i = 0; i < kPins; ++i) {
    topo_vec[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    rx_vec[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    ry_vec[static_cast<size_t>(i)] = static_cast<int32_t>(i);
  }
  fa_vec[0] = -1; fa_vec[1] = 0; fa_vec[2] = 1;
  fa_vec[kSmallDeg] = -1;
  for (int64_t i = 1; i < kBigDeg; ++i) {
    fa_vec[static_cast<size_t>(kSmallDeg + i)] = static_cast<int32_t>(kSmallDeg + (i - 1) / 2);
  }
  auto topo_sort = torch::tensor(topo_vec, torch::kInt32);
  auto topo_start = torch::tensor(
      {int32_t{0}, static_cast<int32_t>(kSmallDeg), static_cast<int32_t>(kPins)}, torch::kInt32);
  auto pin_fa = torch::tensor(fa_vec, torch::kInt32);
  auto pin_rx = torch::tensor(rx_vec, torch::kInt32);
  auto pin_ry = torch::tensor(ry_vec, torch::kInt32);

  const auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(device);
  std::vector<double> px_v(static_cast<size_t>(kPins), 0.0);
  std::vector<double> py_v(static_cast<size_t>(kPins), 0.0);
  // Net 0 at >4 mm DBU (coord_unscale = 1000 => x in [4000, 4050] um => 4e6..4.05e6 DBU)
  px_v[0] = 4000.0; py_v[0] = 4000.0;
  px_v[1] = 4020.0; py_v[1] = 4000.0;
  px_v[2] = 4020.0; py_v[2] = 4030.0;
  for (int64_t i = 0; i < kBigDeg; ++i) {
    px_v[static_cast<size_t>(kSmallDeg + i)] = static_cast<double>((i % 32) * 10);
    py_v[static_cast<size_t>(kSmallDeg + i)] = static_cast<double>((i / 32) * 10);
  }
  std::vector<double> pos_v;
  pos_v.reserve(static_cast<size_t>(2 * kPins));
  pos_v.insert(pos_v.end(), px_v.begin(), px_v.end());
  pos_v.insert(pos_v.end(), py_v.begin(), py_v.end());
  auto pin_pos = torch::tensor(pos_v, opts);
  auto caps = torch::full({kPins}, 0.05, opts);

  SteinerSegmentRcCalibration cal;
  cal.num_placement_nets = 2;
  cal.dbu_per_um = 1000.0;
  cal.coord_unscale = 1000.0;
  cal.gcell_pitch_dbu = 2000;
  cal.min_r_bound = 0.05;
  cal.max_r_bound = 5.0;
  cal.min_c_bound = 0.005;
  cal.max_c_bound = 1.0;
  cal.net_valid = {1, 1};
  cal.net_r_x = {0.50, 0.35};
  cal.net_c_x = {0.10, 0.07};
  cal.net_r_y = {0.60, 0.80};
  cal.net_c_y = {0.12, 0.16};
  cal.net_gr_len_x_um = {20.0, 1000.0};
  cal.net_gr_len_y_um = {30.0, 1000.0};
  // Net 0: 2 local segments with distinct RC (0.25 H, 1.25 V) at 4,000,000+ DBU.
  // Net 1: 2048 routed segments (> kMaxLinearSegMatch = 128).
  cal.net_seg_start = {0, 2, 2 + 2048};
  cal.segs.reserve(2 + 2048);
  cal.segs.push_back({4000000, 4000000, 4020000, 4000000, 1, 0.25f, 0.05f});
  cal.segs.push_back({4020000, 4000000, 4020000, 4030000, 0, 1.25f, 0.22f});
  for (int i = 0; i < 2048; ++i) {
    cal.segs.push_back({(i % 64) * 5000, (i / 64) * 5000,
                        (i % 64) * 5000 + 5000, (i / 64) * 5000,
                        static_cast<uint8_t>(i & 1), 0.45f, 0.09f});
  }

  const auto t0 = std::chrono::steady_clock::now();
  auto cs = CoalescedSteiner::build_from_tensors(
      star, topo_sort, topo_start, pin_fa, pin_rx, pin_ry,
      pnet_start, pin_pos, caps, 2048, 0.0, 1, nullptr, -1, &cal);
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();

  TORCH_CHECK(cs.has_segment_rc_calibration() && cs.calibrated_edge_count() == kPairs,
              "All edges including large-K HFN must receive segment RC calibration");
  // Small net 0 edges (edge 0 is pure H, edge 1 is pure V) must pick up exact local segment RC!
  near(cs.edge_r_cpu()[0], 0.25, 1e-4);
  near(cs.edge_c_cpu()[0], 0.05, 1e-4);
  near(cs.edge_r_cpu()[1], 1.25, 1e-4);
  near(cs.edge_c_cpu()[1], 0.22, 1e-4);
  // Large net 1 edges must all have finite calibrated RC within bounds.
  for (int64_t e = 2; e < cs.num_edges(); ++e) {
    const double re = cs.edge_r_cpu()[static_cast<size_t>(e)];
    const double ce = cs.edge_c_cpu()[static_cast<size_t>(e)];
    TORCH_CHECK(std::isfinite(re) && re >= cal.min_r_bound - 1e-9 && re <= cal.max_r_bound + 1e-9);
    TORCH_CHECK(std::isfinite(ce) && ce >= cal.min_c_bound - 1e-9 && ce <= cal.max_c_bound + 1e-9);
  }
  if (device.is_cpu()) {
    std::cout << "[bench] PO-GP-06 CoalescedSteiner 1024-edge x 2048-seg calibration: " << ms << " ms\n";
  }
}

}  // namespace

int main(int argc, char**) {
  try {
    if (argc > 1 && !torch::cuda::is_available()) return 77;
    torch::set_num_threads(2);
    const auto device = argc > 1 ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
    check_finite_diff_and_majorizer(device);
    check_calibrated_segment_rc_grad_and_hessian(device);
    check_large_k_segment_rc_calibration_perf_and_64bit_dbu(device);
    check_offpath_sibling_and_impulse_exact_fd(device);
    check_lcb_ff_clock_autoguard_and_scalar_override();
    if (argc > 1) {
      check_cuda_vs_cpu_parity();
      std::cout << "CUDA_COALESCED_STEINER_PASSED\n";
    } else {
      std::cout << "CPU_COALESCED_STEINER_PASSED\n";
    }
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
