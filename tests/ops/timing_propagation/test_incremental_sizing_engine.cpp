// Ported from tests/ops/timing_propagation/test_incremental_sizing_engine.py.

#include "incremental_sizing_engine.h"

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

using Engine = dreamplace::IncrementalSizingEngine;

void expect_close(double actual, double expected, double tol = 1e-10) {
  TORCH_CHECK(std::abs(actual - expected) <= tol, actual, " != ", expected);
}

Engine::LutConfig make_lut(
    int rows,
    int val_stride,
    int trans_stride,
    int cap_stride,
    std::vector<double> values,
    std::vector<double> trans,
    std::vector<double> caps,
    std::vector<int64_t> trans_dims,
    std::vector<int64_t> cap_dims) {
  Engine::LutConfig lut;
  lut.rows = rows;
  lut.value_stride = val_stride;
  lut.transition_stride = trans_stride;
  lut.capacitance_stride = cap_stride;
  lut.values = std::move(values);
  lut.transitions = std::move(trans);
  lut.capacitances = std::move(caps);
  lut.transition_dims = std::move(trans_dims);
  lut.capacitance_dims = std::move(cap_dims);
  return lut;
}

std::pair<Engine::Config, Engine::EvalPolicy> build_coupling_fixture(
    bool sparse_mode, const std::string& aggregation_mode = "hard") {
  Engine::Config cfg;
  cfg.num_pins = 7;
  cfg.num_nets = 4;
  cfg.num_instances = 3;
  cfg.num_cells = 5;
  cfg.aggregation_mode = aggregation_mode;
  cfg.aggregation_tau_ps = 2.0;
  cfg.pairwise_smooth = false;
  cfg.pairwise_alpha = 20.0;
  cfg.slew_epsilon = 1.0e-8;

  cfg.pin2node_map = {-1, 0, 0, 1, 1, 2, 2};
  cfg.pin2net_map = {0, 0, 1, 1, 2, 1, 3};
  cfg.pin_2_libpin_offset = {-1, 0, 1, 0, 1, 0, 1};
  cfg.inst_cell_id = {0, 1, 1};
  cfg.cell_id_2_arc_id_start = {0, 1, 2, 3, 4, 5};
  cfg.cell_id_2_libpin_id_start = {0, 2, 4, 6, 8, 10};
  cfg.flat_libarc_info = {
      {0, 1, 0, 0, 1, 0},
      {0, 1, 1, 0, 1, 0},
      {0, 1, 2, 0, 1, 0},
      {0, 1, 3, 0, 1, 0},
      {0, 1, 4, 0, 1, 0},
  };

  cfg.flat_lib_pin_cap = {0.001, 0.0, 0.002, 0.0, 0.004, 0.0, 0.004, 0.0, 0.002, 0.0};
  cfg.flat_lib_pin_rcap = cfg.flat_lib_pin_cap;
  cfg.flat_lib_pin_fcap = cfg.flat_lib_pin_cap;
  cfg.flat_lib_pin_slew_limit.assign(10, 10.0);
  cfg.flat_lib_pin_cap_limit.assign(10, 0.05);

  cfg.pin_cap_base = {0.0, 0.001, 0.0, 0.002, 0.0, 0.002, 0.0};
  cfg.pin_rcap_base = cfg.pin_cap_base;
  cfg.pin_fcap_base = cfg.pin_cap_base;
  cfg.pin_slew_limit.assign(7, 10.0);
  cfg.pin_cap_limit.assign(7, 0.05);

  std::vector<double> delay_trans;
  std::vector<double> delay_caps;
  for (int r = 0; r < 5; ++r) {
    delay_trans.insert(delay_trans.end(), {0.0, 1.0, 2.0});
    delay_caps.insert(delay_caps.end(), {0.0, 0.006, 0.012});
  }
  const auto delay_lut = make_lut(
      5, 3, 3, 3,
      {
          10.0, 13.0, 31.0,
          20.0, 20.0, 20.0,
          14.0, 14.0, 14.0,
          15.0, 15.0, 15.0,
          17.0, 17.0, 17.0,
      },
      delay_trans,
      delay_caps,
      {1, 1, 1, 1, 1},
      {3, 3, 3, 3, 3});
  const auto slew_lut = make_lut(
      5, 1, 1, 1,
      {0.2, 0.3, 0.25, 0.25, 0.25},
      {0.0, 0.0, 0.0, 0.0, 0.0},
      {0.0, 0.0, 0.0, 0.0, 0.0},
      {1, 1, 1, 1, 1},
      {1, 1, 1, 1, 1});
  const auto check_lut = make_lut(1, 1, 1, 1, {1.0}, {0.0}, {0.0}, {1}, {1});
  cfg.luts = {delay_lut, delay_lut, slew_lut, slew_lut, check_lut, check_lut};

  cfg.cell_arcs = {
      {1, 2, 0, 0, 1, 0, 0, 0},
      {3, 4, 1, 1, 1, 0, 0, 0},
      {5, 6, 1, 1, 1, 0, 0, 0},
  };
  cfg.cell_level_start = {0, 0, 1, 3};

  cfg.rc_forest.wire_cap.assign(7, 0.0);
  cfg.rc_forest.incoming_resistance.assign(7, 0.0);
  cfg.rc_forest.parent = {-1, 0, -1, 2, -1, 2, -1};
  cfg.rc_forest.child_start = {0, 1, 1, 3, 3, 3, 3, 3};
  cfg.rc_forest.children = {1, 3, 5};
  cfg.rc_forest.topo = {0, 1, 2, 3, 5, 4, 6};
  cfg.rc_forest.topo_start = {0, 2, 5, 6, 7};
  cfg.rc_forest.tree_by_net = {0, 1, 2, 3};
  cfg.rc_forest.pin_to_vertex = {0, 1, 2, 3, 4, 5, 6};

  cfg.sparse_mode = sparse_mode;
  if (sparse_mode) {
    cfg.sparse.state_pin = {0, 1, 2, 3, 4, 5, 6};
    cfg.sparse.state_slew_group = {0, 1, 2, 3, 4, 5, 6};
    cfg.sparse.state_level = {0, 1, 2, 3, 4, 3, 4};
    cfg.sparse.state_valid.assign(7, {1, 1});
    cfg.sparse.state_seed = {{1, 1}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}};
    cfg.sparse.state_reference.assign(7, {-2e8, -2e8, 0.0, 0.0});
    cfg.sparse.state_reference[0] = {0.0, 0.0, 0.1, 0.1};
    cfg.sparse.net_edges = {{0, 0, 1}, {1, 2, 3}, {1, 2, 5}};
    cfg.sparse.net_transition_mask = {9, 9, 9};
    cfg.sparse.net_threshold_adjustments.assign(3, {0.0, 0.0, 1.0, 1.0});
    cfg.sparse.cell_edges = {{0, 1, 2}, {1, 3, 4}, {2, 5, 6}};
    cfg.sparse.cell_transition_mask = {9, 9, 9};
    cfg.sparse.check_index = {
        {4, 0, -1, 0, -1, 0, 1},
        {6, 0, -1, 0, -1, 0, 1},
    };
    cfg.sparse.check_values = {{25.0, 0.0, 0.0}, {25.0, 0.0, 0.0}};
    cfg.sparse.legal_checks = {1, 1};
  } else {
    cfg.start_pins = {0};
    cfg.start_rAAT = {0.0};
    cfg.start_fAAT = {0.0};
    cfg.start_rtran = {0.1};
    cfg.start_ftran = {0.1};
    cfg.net_arcs = {{0, 1}, {2, 3}, {2, 5}};
    cfg.endpoint_pins = {4, 6};
    cfg.endpoint_rRAT = {25.0, 25.0};
    cfg.endpoint_fRAT = {25.0, 25.0};
    cfg.endpoint_valid.assign(7, {1, 0});
    cfg.metric_scope = "setup_plus_recovery";
    cfg.recovery_uses_live_slew = true;
    cfg.recovery_rat_is_capture_deadline = false;
  }

  Engine::EvalPolicy pol;
  pol.wns_coeff = 0.01;
  pol.tns_coeff = 1.0;
  pol.timing_weight = 1.0;
  pol.slew_weight = 1.0;
  pol.cap_weight = 1.0;
  pol.leakage_weight = 0.0;
  pol.loss_tolerance = 0.0;
  pol.slew_pin_mask = {0, 1, 1, 1, 1, 1, 1};
  pol.cap_pin_mask = {0, 0, 1, 0, 1, 0, 1};
  pol.cell_width = {1.0, 1.0, 4.0, 2.0, 1.0};
  pol.cell_height.assign(5, 1.0);
  pol.cell_leakage.assign(5, 0.0);
  pol.padding_x = 0.0;
  pol.num_movable_nodes = 3;
  pol.virtual_area = 0.0;
  pol.capacity = 20.0;
  pol.inflated_mask.assign(3, 0);
  pol.inflated_width.assign(3, 0.0);
  pol.inflated_height.assign(3, 0.0);
  return {cfg, pol};
}

void check_sequential_coupling_and_rollback(bool sparse_mode) {
  auto [cfg, pol] = build_coupling_fixture(sparse_mode);
  Engine engine(cfg);
  const auto m0 = engine.currentMetrics();
  expect_close(m0.wns_ps, -7.0);
  expect_close(m0.tns_ps, -14.0);
  TORCH_CHECK(m0.endpoint_count == 2);

  const auto rep = engine.evaluateRankedCandidates({1, 2}, {2, 3}, pol);
  TORCH_CHECK(rep.status == "ok");
  TORCH_CHECK(rep.accepted_instance_ids == std::vector<int>({1}));
  TORCH_CHECK(rep.accepted_cell_ids == std::vector<int>({2}));
  TORCH_CHECK(rep.evaluated_count == 2 && rep.accepted_count == 1);
  TORCH_CHECK(rep.rejected_loss_count == 1 && rep.rejected_area_count == 0);
  expect_close(rep.initial_loss, 14.07);
  expect_close(rep.final_loss, 10.08);
  expect_close(rep.final_wns_ps, -8.0);
  expect_close(rep.final_tns_ps, -10.0);

  auto [fresh_cfg, _] = build_coupling_fixture(sparse_mode);
  fresh_cfg.inst_cell_id = {0, 2, 1};
  fresh_cfg.cell_arcs[1][2] = 2;
  fresh_cfg.cell_arcs[1][3] = 2;
  fresh_cfg.pin_cap_base[3] = 0.004;
  fresh_cfg.pin_rcap_base[3] = 0.004;
  fresh_cfg.pin_fcap_base[3] = 0.004;
  Engine fresh_engine(fresh_cfg);
  const auto m1 = engine.currentMetrics();
  const auto mf = fresh_engine.currentMetrics();
  expect_close(m1.wns_ps, mf.wns_ps);
  expect_close(m1.tns_ps, mf.tns_ps);
  TORCH_CHECK(m1.endpoint_count == mf.endpoint_count);
}

void check_capacity_gate_and_sync_state() {
  {
    auto [cfg, pol] = build_coupling_fixture(true);
    pol.capacity = 4.0;
    pol.inflated_mask = {1, 0, 0};
    pol.inflated_width = {2.0, 0.0, 0.0};
    pol.inflated_height = {1.0, 0.0, 0.0};

    Engine engine(cfg);
    const auto rep = engine.evaluateRankedCandidates({1, 2}, {2, 4}, pol);
    TORCH_CHECK(rep.accepted_instance_ids == std::vector<int>({2}));
    TORCH_CHECK(rep.accepted_cell_ids == std::vector<int>({4}));
    TORCH_CHECK(rep.rejected_area_count == 1 && rep.evaluated_count == 1 && rep.accepted_count == 1);
    expect_close(rep.final_area, 4.0);
    expect_close(rep.final_wns_ps, -7.0);
    expect_close(rep.final_tns_ps, -11.0);
    expect_close(rep.final_loss, 11.07);
  }

  {
    auto [cfg, pol] = build_coupling_fixture(true, "smooth");
    cfg.pin_cap_limit[2] = 0.005;
    cfg.flat_lib_pin_cap_limit[1] = 0.005;
    pol.cap_weight = 2.0;

    Engine engine(cfg);
    engine.syncState({0, 2, 1});

    auto [fresh_cfg, _] = build_coupling_fixture(true, "smooth");
    fresh_cfg.inst_cell_id = {0, 2, 1};
    fresh_cfg.cell_arcs[1][2] = 2;
    fresh_cfg.cell_arcs[1][3] = 2;
    fresh_cfg.pin_cap_base[3] = 0.004;
    fresh_cfg.pin_rcap_base[3] = 0.004;
    fresh_cfg.pin_fcap_base[3] = 0.004;
    fresh_cfg.pin_cap_limit[2] = 0.005;
    fresh_cfg.flat_lib_pin_cap_limit[1] = 0.005;
    Engine fresh_engine(fresh_cfg);

    const auto ms = engine.currentMetrics();
    const auto mf = fresh_engine.currentMetrics();
    expect_close(ms.wns_ps, mf.wns_ps, 1e-12);
    expect_close(ms.tns_ps, mf.tns_ps, 1e-12);

    const auto rep_s = engine.evaluateRankedCandidates({}, {}, pol);
    const auto rep_f = fresh_engine.evaluateRankedCandidates({}, {}, pol);
    expect_close(rep_s.initial_cap_violation_pf, 0.001, 1e-12);
    expect_close(rep_s.initial_loss, rep_f.initial_loss, 1e-12);
  }
}

void check_early_slew_update_with_unchanged_group_max() {
  auto [cfg, policy] = build_coupling_fixture(true);

  // Pin 2 also carries a later label with larger slew. The two net consumers
  // precede that label and use only the earlier state's slew.
  cfg.sparse.state_pin.push_back(2);
  cfg.sparse.state_slew_group.push_back(2);
  cfg.sparse.state_level.push_back(4);
  cfg.sparse.state_valid.push_back({1, 1});
  cfg.sparse.state_seed.push_back({1, 1});
  cfg.sparse.state_reference.push_back({100.0, 100.0, 0.8, 0.8});

  // Resize node 0 without changing its input capacitance or propagation delay.
  for (auto* caps : {&cfg.flat_lib_pin_cap, &cfg.flat_lib_pin_rcap, &cfg.flat_lib_pin_fcap}) {
    (*caps)[4] = (*caps)[0];
  }
  for (int lane = 0; lane < 2; ++lane) {
    auto& delay = cfg.luts[lane];
    std::copy_n(delay.values.begin(), 3, delay.values.begin() + 6);
    delay.transition_dims[1] = 2;
    delay.capacitance_dims[1] = 1;
    delay.values[3] = 20.0;
    delay.values[4] = 30.0;
    cfg.luts[lane + 2].values[2] = 0.1;
  }

  Engine incremental(cfg);
  expect_close(incremental.currentMetrics().tns_ps, -18.0);
  const auto report = incremental.evaluateRankedCandidates({0}, {2}, policy);

  cfg.inst_cell_id[0] = 2;
  cfg.cell_arcs[0][2] = 2;
  cfg.cell_arcs[0][3] = 2;
  const auto full = Engine(cfg).currentMetrics();
  expect_close(full.tns_ps, -16.0);
  TORCH_CHECK(report.accepted_count == 1, "earlier slew changed with an unchanged group max");
  expect_close(report.final_wns_ps, full.wns_ps);
  expect_close(report.final_tns_ps, full.tns_ps);
}

void check_many_endpoints_incremental_wns_tns_parity() {
  // Build 512 parallel 2-stage chains (1024 movable instances, 512 endpoints)
  // exercising WNS tie breaking, sole-WNS improvement, second-WNS promotion,
  // positive-slack untouched/touched endpoints, and >32 sequential accepts.
  const int num_chains = 512;
  const int num_inst = 2 * num_chains;
  const int num_pins = 5 * num_chains;
  const int num_nets = 3 * num_chains;

  Engine::Config cfg;
  cfg.num_pins = num_pins;
  cfg.num_nets = num_nets;
  cfg.num_instances = num_inst;
  cfg.num_cells = 3;  // 0: slow, 1: fast, 2: slow+high-cap
  cfg.aggregation_mode = "hard";
  cfg.pairwise_smooth = false;
  cfg.slew_epsilon = 1.0e-8;

  cfg.pin2node_map.resize(num_pins, -1);
  cfg.pin2net_map.resize(num_pins, -1);
  cfg.pin_2_libpin_offset.resize(num_pins, -1);
  cfg.inst_cell_id.assign(num_inst, 0);
  cfg.cell_id_2_arc_id_start = {0, 1, 2, 3};
  cfg.cell_id_2_libpin_id_start = {0, 2, 4, 6};
  cfg.flat_libarc_info = {{0, 1, 0, 0, 1, 0}, {0, 1, 1, 0, 1, 0}, {0, 1, 2, 0, 1, 0}};
  cfg.flat_lib_pin_cap = {0.002, 0.0, 0.003, 0.0, 0.008, 0.0};
  cfg.flat_lib_pin_rcap = cfg.flat_lib_pin_cap;
  cfg.flat_lib_pin_fcap = cfg.flat_lib_pin_cap;
  cfg.flat_lib_pin_slew_limit.assign(6, 50.0);
  cfg.flat_lib_pin_cap_limit.assign(6, 0.1);

  cfg.pin_cap_base.assign(num_pins, 0.0);
  cfg.pin_slew_limit.assign(num_pins, 50.0);
  cfg.pin_cap_limit.assign(num_pins, 0.1);

  const auto delay_lut = make_lut(
      3, 2, 2, 2,
      {20.0, 40.0,   // cell 0: slow
       10.0, 18.0,   // cell 1: fast
       25.0, 50.0},  // cell 2: slower (rejected)
      {0.0, 10.0, 0.0, 10.0, 0.0, 10.0},
      {0.0, 0.02, 0.0, 0.02, 0.0, 0.02},
      {1, 1, 1},
      {2, 2, 2});
  const auto slew_lut = make_lut(
      3, 1, 1, 1, {0.5, 0.3, 0.8}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {1, 1, 1}, {1, 1, 1});
  const auto check_lut = make_lut(1, 1, 1, 1, {0.0}, {0.0}, {0.0}, {1}, {1});
  cfg.luts = {delay_lut, delay_lut, slew_lut, slew_lut, check_lut, check_lut};

  cfg.rc_forest.wire_cap.assign(num_pins, 0.001);
  cfg.rc_forest.incoming_resistance.assign(num_pins, 1.0);
  cfg.rc_forest.parent.assign(num_pins, -1);
  cfg.rc_forest.child_start.assign(num_pins + 1, 0);
  cfg.rc_forest.topo_start.push_back(0);
  cfg.rc_forest.tree_by_net.resize(num_nets);
  cfg.rc_forest.pin_to_vertex.resize(num_pins);
  for (int p = 0; p < num_pins; ++p) cfg.rc_forest.pin_to_vertex[p] = p;

  cfg.sparse_mode = true;
  cfg.sparse.state_pin.resize(num_pins);
  cfg.sparse.state_slew_group.resize(num_pins);
  cfg.sparse.state_level.resize(num_pins);
  cfg.sparse.state_valid.assign(num_pins, {1, 1});
  cfg.sparse.state_seed.assign(num_pins, {0, 0});
  cfg.sparse.state_reference.assign(num_pins, {-2e8, -2e8, 0.0, 0.0});

  std::vector<std::vector<int>> adj(num_pins);
  std::vector<Engine::ArcRow> lvl1_arcs, lvl2_arcs;
  for (int c = 0; c < num_chains; ++c) {
    const int p0 = 5 * c;
    const int n0 = 2 * c, n1 = 2 * c + 1;
    const int net0 = 3 * c, net1 = 3 * c + 1, net2 = 3 * c + 2;
    cfg.pin2node_map[p0 + 1] = n0; cfg.pin2node_map[p0 + 2] = n0;
    cfg.pin2node_map[p0 + 3] = n1; cfg.pin2node_map[p0 + 4] = n1;
    cfg.pin_2_libpin_offset[p0 + 1] = 0; cfg.pin_2_libpin_offset[p0 + 2] = 1;
    cfg.pin_2_libpin_offset[p0 + 3] = 0; cfg.pin_2_libpin_offset[p0 + 4] = 1;
    cfg.pin2net_map[p0 + 0] = net0; cfg.pin2net_map[p0 + 1] = net0;
    cfg.pin2net_map[p0 + 2] = net1; cfg.pin2net_map[p0 + 3] = net1;
    cfg.pin2net_map[p0 + 4] = net2;
    cfg.pin_cap_base[p0 + 1] = 0.002;
    cfg.pin_cap_base[p0 + 3] = 0.002;

    cfg.rc_forest.parent[p0 + 1] = p0 + 0; adj[p0 + 0].push_back(p0 + 1);
    cfg.rc_forest.parent[p0 + 3] = p0 + 2; adj[p0 + 2].push_back(p0 + 3);
    cfg.rc_forest.incoming_resistance[p0 + 0] = 0.0;
    cfg.rc_forest.incoming_resistance[p0 + 2] = 0.0;
    cfg.rc_forest.incoming_resistance[p0 + 4] = 0.0;
    cfg.rc_forest.topo.insert(cfg.rc_forest.topo.end(), {p0 + 0, p0 + 1});
    cfg.rc_forest.topo_start.push_back(static_cast<int>(cfg.rc_forest.topo.size()));
    cfg.rc_forest.topo.insert(cfg.rc_forest.topo.end(), {p0 + 2, p0 + 3});
    cfg.rc_forest.topo_start.push_back(static_cast<int>(cfg.rc_forest.topo.size()));
    cfg.rc_forest.topo.push_back(p0 + 4);
    cfg.rc_forest.topo_start.push_back(static_cast<int>(cfg.rc_forest.topo.size()));
    cfg.rc_forest.tree_by_net[net0] = net0;
    cfg.rc_forest.tree_by_net[net1] = net1;
    cfg.rc_forest.tree_by_net[net2] = net2;

    for (int k = 0; k < 5; ++k) {
      cfg.sparse.state_pin[p0 + k] = p0 + k;
      cfg.sparse.state_slew_group[p0 + k] = p0 + k;
      cfg.sparse.state_level[p0 + k] = k;
    }
    cfg.sparse.state_seed[p0] = {1, 1};
    cfg.sparse.state_reference[p0] = {0.0, 0.0, 0.2, 0.2};
    cfg.sparse.net_edges.push_back({net0, p0 + 0, p0 + 1});
    cfg.sparse.net_edges.push_back({net1, p0 + 2, p0 + 3});
    lvl1_arcs.push_back({p0 + 1, p0 + 2, 0, 0, 1, 0, 0, n0});
    lvl2_arcs.push_back({p0 + 3, p0 + 4, 0, 0, 1, 0, 0, n1});

    // Stagger RATs: chains 0..1 share worst WNS, chains 2..3 share second WNS, tail chains positive.
    const double rat = (c < 2) ? 25.0 : ((c < 4) ? 28.0 : (30.0 + 0.25 * c));
    cfg.sparse.check_index.push_back({p0 + 4, 0, -1, 0, -1, 0, 1});
    cfg.sparse.check_values.push_back({rat, 0.0, 0.0});
    cfg.sparse.legal_checks.push_back(1);
  }
  for (int v = 0; v < num_pins; ++v) {
    cfg.rc_forest.child_start[v] = static_cast<int>(cfg.rc_forest.children.size());
    cfg.rc_forest.children.insert(cfg.rc_forest.children.end(), adj[v].begin(), adj[v].end());
  }
  cfg.rc_forest.child_start[num_pins] = static_cast<int>(cfg.rc_forest.children.size());
  cfg.pin_rcap_base = cfg.pin_cap_base;
  cfg.pin_fcap_base = cfg.pin_cap_base;
  cfg.cell_arcs = lvl1_arcs;
  cfg.cell_arcs.insert(cfg.cell_arcs.end(), lvl2_arcs.begin(), lvl2_arcs.end());
  cfg.cell_level_start = {0, 0, num_chains, 2 * num_chains};
  for (int c = 0; c < num_chains; ++c) {
    const int p0 = 5 * c;
    cfg.sparse.cell_edges.push_back({c, p0 + 1, p0 + 2});
    cfg.sparse.cell_edges.push_back({num_chains + c, p0 + 3, p0 + 4});
  }
  cfg.sparse.net_transition_mask.assign(cfg.sparse.net_edges.size(), 9);
  cfg.sparse.net_threshold_adjustments.assign(cfg.sparse.net_edges.size(), {0.0, 0.0, 1.0, 1.0});
  cfg.sparse.cell_transition_mask.assign(cfg.sparse.cell_edges.size(), 9);

  Engine::EvalPolicy pol;
  pol.wns_coeff = 2.0;
  pol.tns_coeff = 1.0;
  pol.timing_weight = 1.0;
  pol.slew_weight = 0.5;
  pol.cap_weight = 0.5;
  pol.leakage_weight = 0.0;
  pol.loss_tolerance = 0.0;
  pol.slew_pin_mask.assign(num_pins, 1);
  pol.cap_pin_mask.assign(num_pins, 1);
  pol.cell_width = {1.0, 2.0, 2.0};
  pol.cell_height = {1.0, 1.0, 1.0};
  pol.cell_leakage = {0.0, 0.0, 0.0};
  pol.num_movable_nodes = num_inst;
  pol.capacity = 1e9;
  pol.inflated_mask.assign(num_inst, 0);
  pol.inflated_width.assign(num_inst, 0.0);
  pol.inflated_height.assign(num_inst, 0.0);

  // Mix beneficial (cell 1) and degrading (cell 2) proposals across all 1024 instances.
  std::vector<int> cand_insts, cand_cells;
  for (int i = 0; i < num_inst; ++i) {
    cand_insts.push_back(i);
    cand_cells.push_back((i % 3 == 1) ? 2 : 1);
  }

  Engine engine(cfg);
  pol.num_threads = 1;
  const auto rep_seq = engine.evaluateRankedCandidates(cand_insts, cand_cells, pol);
  TORCH_CHECK(rep_seq.accepted_count > 64, "expected >64 accepts to exercise periodic sync & WNS promotion");

  // Verify OpenMP parallel speculative wave evaluation (8 threads) matches 1-thread bit-exactly.
  Engine engine_par(cfg);
  Engine::EvalPolicy pol_par = pol;
  pol_par.num_threads = 8;
  const auto rep = engine_par.evaluateRankedCandidates(cand_insts, cand_cells, pol_par);
  TORCH_CHECK(rep.accepted_instance_ids == rep_seq.accepted_instance_ids,
              "parallel sizing accepted_instance_ids diverged from sequential");
  TORCH_CHECK(rep.accepted_cell_ids == rep_seq.accepted_cell_ids,
              "parallel sizing accepted_cell_ids diverged from sequential");
  TORCH_CHECK(rep.rejected_loss_instance_ids == rep_seq.rejected_loss_instance_ids,
              "parallel sizing rejected_loss_instance_ids diverged from sequential");
  TORCH_CHECK(rep.evaluated_count == rep_seq.evaluated_count
              && rep.accepted_count == rep_seq.accepted_count
              && rep.rejected_loss_count == rep_seq.rejected_loss_count
              && rep.rejected_area_count == rep_seq.rejected_area_count,
              "parallel sizing counts diverged from sequential");
  expect_close(rep.final_wns_ps, rep_seq.final_wns_ps, 1e-12);
  expect_close(rep.final_tns_ps, rep_seq.final_tns_ps, 1e-11);
  expect_close(rep.final_loss, rep_seq.final_loss, 1e-11);
  TORCH_CHECK(!rep.affected_instance_ids.empty(), "expected non-empty affected_instance_ids");

  // Build fresh engine with all accepted cell swaps applied and verify exact WNS/TNS/loss parity.
  Engine::Config verify_cfg = cfg;
  for (std::size_t k = 0; k < rep.accepted_instance_ids.size(); ++k) {
    const int inst = rep.accepted_instance_ids[k];
    const int cell = rep.accepted_cell_ids[k];
    verify_cfg.inst_cell_id[inst] = cell;
    const int chain = inst / 2;
    const int stage = inst % 2;
    const int arc_idx = stage == 0 ? chain : (num_chains + chain);
    verify_cfg.cell_arcs[arc_idx][2] = cell;
    verify_cfg.cell_arcs[arc_idx][3] = cell;
    const int in_pin = 5 * chain + (stage == 0 ? 1 : 3);
    verify_cfg.pin_cap_base[in_pin] = verify_cfg.flat_lib_pin_cap[cell * 2];
  }
  verify_cfg.pin_rcap_base = verify_cfg.pin_cap_base;
  verify_cfg.pin_fcap_base = verify_cfg.pin_cap_base;
  Engine verify_engine(verify_cfg);
  const auto vm = verify_engine.currentMetrics();
  expect_close(rep.final_wns_ps, vm.wns_ps, 1e-11);
  expect_close(rep.final_tns_ps, vm.tns_ps, 1e-10);
  const auto noop_rep = verify_engine.evaluateRankedCandidates({}, {}, pol);
  expect_close(rep.final_loss, noop_rep.initial_loss, 1e-10);
}

void check_setup_margin_pushes_positive_slack() {
  auto [cfg, pol] = build_coupling_fixture(true, "hard");
  // Raise RAT so raw endpoint slacks are positive (~+5ps), leaving zero deficit at margin=0.
  cfg.sparse.check_values = {{40.0, 0.0, 0.0}, {40.0, 0.0, 0.0}};
  pol.wns_coeff = 2.0;
  pol.tns_coeff = 1.0;
  pol.timing_weight = 1.0;
  pol.slew_weight = 0.0;
  pol.cap_weight = 0.0;
  pol.leakage_weight = 0.0;
  pol.loss_tolerance = 0.0;

  // Without setup margin, raw slack is positive -> zero timing loss -> speeding up cell 1 is not accepted.
  {
    Engine eng0(cfg);
    const auto raw0 = eng0.currentMetrics();
    expect_close(raw0.wns_ps, 0.0, 1e-12);
    expect_close(raw0.tns_ps, 0.0, 1e-12);
    Engine::EvalPolicy p0 = pol;
    p0.setup_margin_ps = 0.0;
    p0.num_threads = 1;
    const auto r0 = eng0.evaluateRankedCandidates({1}, {2}, p0);
    TORCH_CHECK(r0.accepted_count == 0, "positive slack with zero setup_margin_ps must have zero deficit");
  }

  // With setup_margin_ps = 20.0, positive raw slack (~+7ps) has negative deficit (~-13ps),
  // so speeding up cell 1 (20ns -> 14ns) reduces deficit and is accepted identically in 1T and 8T.
  std::vector<int> insts(24, 1);
  std::vector<int> cells(24, 2);
  Engine eng1(cfg), eng8(cfg);
  Engine::EvalPolicy p1 = pol, p8 = pol;
  p1.setup_margin_ps = 20.0;
  p1.num_threads = 1;
  p8.setup_margin_ps = 20.0;
  p8.num_threads = 8;
  const auto r1 = eng1.evaluateRankedCandidates(insts, cells, p1);
  const auto r8 = eng8.evaluateRankedCandidates(insts, cells, p8);
  TORCH_CHECK(r1.initial_wns_ps < 0.0 && r1.initial_tns_ps < 0.0,
              "positive raw slack below setup_margin_ps must yield negative initial deficit");
  TORCH_CHECK(r1.accepted_count == 1, "setup_margin_ps must accept speedup on positive-slack path");
  TORCH_CHECK(r1.final_tns_ps > r1.initial_tns_ps, "setup_margin_ps accept must improve margined TNS");
  TORCH_CHECK(r1.accepted_instance_ids == r8.accepted_instance_ids
              && r1.accepted_cell_ids == r8.accepted_cell_ids,
              "1T vs 8T setup_margin_ps mismatch");
  expect_close(r1.final_wns_ps, r8.final_wns_ps, 1e-12);
  expect_close(r1.final_tns_ps, r8.final_tns_ps, 1e-11);
  // Raw currentMetrics() remains unshifted (>= 0).
  const auto raw_after = eng1.currentMetrics();
  expect_close(raw_after.wns_ps, 0.0, 1e-12);
  expect_close(raw_after.tns_ps, 0.0, 1e-12);
}

}  // namespace

int main() {
  try {
    check_sequential_coupling_and_rollback(true);
    check_sequential_coupling_and_rollback(false);
    check_capacity_gate_and_sync_state();
    check_early_slew_update_with_unchanged_group_max();
    check_many_endpoints_incremental_wns_tns_parity();
    check_setup_margin_pushes_positive_slack();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
