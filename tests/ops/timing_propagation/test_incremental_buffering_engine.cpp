// Ported from tests/ops/timing_propagation/test_incremental_buffering_engine.py.

#include "incremental_sizing_engine.h"

#include <ecc_placeopt/resource_paths.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using Engine = dreamplace::IncrementalSizingEngine;

void expect_close(double actual, double expected, double tol = 1e-10) {
  TORCH_CHECK(std::abs(actual - expected) <= tol, actual, " != ", expected);
}

std::vector<double> linear_table(double base, double k_slew, double k_cap) {
  const std::vector<double> trans_grid = {0.0, 10.0};
  const std::vector<double> cap_grid = {0.0, 0.1};
  std::vector<double> out;
  for (double s : trans_grid) {
    for (double c : cap_grid) {
      out.push_back(base + k_slew * s + k_cap * c);
    }
  }
  return out;
}

Engine::RcForestConfig pack_rc_forest(
    int num_pins,
    int total_vertices,
    const std::vector<std::pair<int, std::vector<std::tuple<int, int, double, double>>>>& net_trees) {
  Engine::RcForestConfig rc;
  rc.parent.assign(total_vertices, -1);
  rc.incoming_resistance.assign(total_vertices, 0.0);
  rc.incoming_wire_cap.assign(total_vertices, 0.0);
  rc.wire_cap.assign(total_vertices, 0.0);
  std::vector<std::vector<int>> adj(total_vertices);
  rc.topo_start.push_back(0);

  for (const auto& [root_v, edges] : net_trees) {
    for (const auto& [u, v, r_val, c_val] : edges) {
      rc.parent[v] = u;
      rc.incoming_resistance[v] = r_val;
      rc.incoming_wire_cap[v] = c_val;
      rc.wire_cap[u] += 0.5 * c_val;
      rc.wire_cap[v] += 0.5 * c_val;
      adj[u].push_back(v);
    }
    std::vector<int> q{root_v};
    for (std::size_t idx = 0; idx < q.size(); ++idx) {
      for (int ch : adj[q[idx]]) q.push_back(ch);
    }
    rc.topo.insert(rc.topo.end(), q.begin(), q.end());
    rc.topo_start.push_back(static_cast<int>(rc.topo.size()));
  }

  rc.child_start.assign(total_vertices + 1, 0);
  for (int v = 0; v < total_vertices; ++v) {
    rc.child_start[v] = static_cast<int>(rc.children.size());
    rc.children.insert(rc.children.end(), adj[v].begin(), adj[v].end());
  }
  rc.child_start[total_vertices] = static_cast<int>(rc.children.size());
  rc.tree_by_net.resize(net_trees.size());
  for (std::size_t i = 0; i < net_trees.size(); ++i) rc.tree_by_net[i] = static_cast<int>(i);
  rc.pin_to_vertex.resize(num_pins);
  for (int i = 0; i < num_pins; ++i) rc.pin_to_vertex[i] = i;
  return rc;
}

std::pair<Engine::Config, Engine::EvalPolicy> build_chain_netlist(
    const std::vector<int>& inst_cells,
    const std::vector<int>& net1_chain_cells = {},
    const std::vector<double>& net1_split_ratios = {},
    double total_r = 2.0,
    double total_c = 0.020,
    bool sparse_mode = true) {
  TORCH_CHECK(net1_chain_cells.size() == net1_split_ratios.size());
  const int k_buf = static_cast<int>(net1_chain_cells.size());
  std::vector<int> all_cells = inst_cells;
  all_cells.insert(all_cells.end(), net1_chain_cells.begin(), net1_chain_cells.end());
  const int num_inst = static_cast<int>(all_cells.size());
  const int num_pins = 5 + 2 * k_buf;
  const int num_nets = 3 + k_buf;

  Engine::Config cfg;
  cfg.num_pins = num_pins;
  cfg.num_nets = num_nets;
  cfg.num_instances = num_inst;
  cfg.num_cells = 4;
  cfg.aggregation_mode = "hard";
  cfg.aggregation_tau_ps = 2.0;
  cfg.pairwise_smooth = false;
  cfg.pairwise_alpha = 20.0;
  cfg.slew_epsilon = 1.0e-8;

  cfg.pin2node_map = {-1, 0, 0, 1, 1};
  cfg.pin_2_libpin_offset = {-1, 0, 1, 0, 1};
  for (int j = 0; j < k_buf; ++j) {
    cfg.pin2node_map.push_back(2 + j);
    cfg.pin2node_map.push_back(2 + j);
    cfg.pin_2_libpin_offset.push_back(0);
    cfg.pin_2_libpin_offset.push_back(1);
  }

  std::vector<double> pts = {0.0};
  pts.insert(pts.end(), net1_split_ratios.begin(), net1_split_ratios.end());
  pts.push_back(1.0);
  std::vector<double> seg_fracs;
  for (std::size_t i = 0; i + 1 < pts.size(); ++i) seg_fracs.push_back(pts[i + 1] - pts[i]);

  cfg.pin2net_map = {0, 0, 1, k_buf == 0 ? 1 : (2 + k_buf), 2};
  for (int j = 0; j < k_buf; ++j) {
    cfg.pin2net_map.push_back(j == 0 ? 1 : (2 + j));
    cfg.pin2net_map.push_back(3 + j);
  }
  cfg.net_driver_pin = {0, 2, 4};
  for (int j = 0; j < k_buf; ++j) cfg.net_driver_pin.push_back(6 + 2 * j);

  std::vector<std::pair<int, std::vector<std::tuple<int, int, double, double>>>> net_trees;
  net_trees.push_back({0, {{0, 1, 0.0, 0.0}}});
  if (k_buf == 0) {
    net_trees.push_back({2, {{2, 3, total_r, total_c}}});
  } else {
    net_trees.push_back({2, {{2, 5, total_r * seg_fracs[0], total_c * seg_fracs[0]}}});
  }
  net_trees.push_back({4, {}});
  for (int j = 0; j < k_buf; ++j) {
    const int drv_p = 6 + 2 * j;
    const int snk_p = (j == k_buf - 1) ? 3 : (7 + 2 * j);
    const double frac = seg_fracs[j + 1];
    net_trees.push_back({drv_p, {{drv_p, snk_p, total_r * frac, total_c * frac}}});
  }
  cfg.rc_forest = pack_rc_forest(num_pins, num_pins, net_trees);

  cfg.inst_cell_id = all_cells;
  cfg.cell_id_2_arc_id_start = {0, 1, 2, 3, 4};
  cfg.cell_id_2_libpin_id_start = {0, 2, 4, 6, 8};
  cfg.flat_libarc_info = {
      {0, 1, 0, 0, 1, 0},
      {0, 1, 1, 0, 1, 0},
      {0, 1, 2, 0, 1, 0},
      {0, 1, 3, 0, 1, 0},
  };
  cfg.lib_arc_pin_offsets = {{0, 1}, {0, 1}, {0, 1}, {0, 1}};
  cfg.flat_lib_pin_cap = {0.002, 0.0, 0.008, 0.0, 0.002, 0.0, 0.006, 0.0};
  cfg.flat_lib_pin_rcap = cfg.flat_lib_pin_cap;
  cfg.flat_lib_pin_fcap = cfg.flat_lib_pin_cap;
  cfg.flat_lib_pin_slew_limit.assign(8, 5.0);
  cfg.flat_lib_pin_cap_limit = {1.0, 0.015, 1.0, 0.05, 1.0, 0.05, 1.0, 0.05};

  cfg.pin_cap_base.assign(num_pins, 0.0);
  cfg.pin_slew_limit.assign(num_pins, 5.0);
  cfg.pin_cap_limit.assign(num_pins, 1.0);
  for (int p = 0; p < num_pins; ++p) {
    const int nid = cfg.pin2node_map[p];
    if (nid >= 0) {
      const int lp = all_cells[nid] * 2 + cfg.pin_2_libpin_offset[p];
      cfg.pin_cap_base[p] = cfg.flat_lib_pin_cap[lp];
      cfg.pin_slew_limit[p] = cfg.flat_lib_pin_slew_limit[lp];
      cfg.pin_cap_limit[p] = cfg.flat_lib_pin_cap_limit[lp];
    }
  }
  cfg.pin_rcap_base = cfg.pin_cap_base;
  cfg.pin_fcap_base = cfg.pin_cap_base;

  auto build_4row_lut = [](const std::vector<std::vector<double>>& rows) {
    Engine::LutConfig lut;
    lut.rows = 4;
    lut.value_stride = 4;
    lut.transition_stride = 2;
    lut.capacitance_stride = 2;
    for (const auto& r : rows) lut.values.insert(lut.values.end(), r.begin(), r.end());
    for (int i = 0; i < 4; ++i) {
      lut.transitions.insert(lut.transitions.end(), {0.0, 10.0});
      lut.capacitances.insert(lut.capacitances.end(), {0.0, 0.1});
    }
    lut.transition_dims = {2, 2, 2, 2};
    lut.capacitance_dims = {2, 2, 2, 2};
    return lut;
  };
  const auto delay_lut = build_4row_lut({
      linear_table(10.0, 2.0, 2000.0),
      linear_table(15.0, 1.0, 0.0),
      linear_table(4.0, 0.5, 400.0),
      linear_table(40.0, 1.0, 800.0),
  });
  const auto slew_lut = build_4row_lut({
      linear_table(0.2, 0.0, 500.0),
      linear_table(0.2, 0.0, 0.0),
      linear_table(0.1, 0.0, 100.0),
      linear_table(0.4, 0.0, 200.0),
  });
  Engine::LutConfig check_lut;
  check_lut.rows = 1;
  check_lut.value_stride = 1;
  check_lut.transition_stride = 1;
  check_lut.capacitance_stride = 1;
  check_lut.values = {0.0};
  check_lut.transitions = {0.0};
  check_lut.capacitances = {0.0};
  check_lut.transition_dims = {1};
  check_lut.capacitance_dims = {1};
  cfg.luts = {delay_lut, delay_lut, slew_lut, slew_lut, check_lut, check_lut};

  cfg.cell_arcs.push_back({1, 2, all_cells[0], all_cells[0], 1, 0, 0, 0});
  for (int j = 0; j < k_buf; ++j) {
    const int cid = all_cells[2 + j];
    cfg.cell_arcs.push_back({5 + 2 * j, 6 + 2 * j, cid, cid, 1, 0, 0, 0});
  }
  cfg.cell_arcs.push_back({3, 4, all_cells[1], all_cells[1], 1, 0, 0, 0});
  cfg.cell_level_start = {0, 0};
  for (int k = 1; k <= num_inst; ++k) cfg.cell_level_start.push_back(k);

  std::vector<std::pair<int, int>> net_pairs = {{0, 1}};
  if (k_buf == 0) {
    net_pairs.push_back({2, 3});
  } else {
    net_pairs.push_back({2, 5});
    for (int j = 0; j < k_buf; ++j) {
      net_pairs.push_back({6 + 2 * j, (j == k_buf - 1) ? 3 : (7 + 2 * j)});
    }
  }

  cfg.sparse_mode = sparse_mode;
  if (sparse_mode) {
    std::vector<int> pin_levels(num_pins, 0);
    pin_levels[0] = 0;
    pin_levels[1] = 1;
    pin_levels[2] = 2;
    for (int j = 0; j < k_buf; ++j) {
      pin_levels[5 + 2 * j] = 3 + 2 * j;
      pin_levels[6 + 2 * j] = 4 + 2 * j;
    }
    pin_levels[3] = 3 + 2 * k_buf;
    pin_levels[4] = 4 + 2 * k_buf;

    const int num_states = 2 * num_pins;
    cfg.sparse.state_pin.resize(num_states);
    cfg.sparse.state_slew_group.resize(num_states);
    cfg.sparse.state_level.resize(num_states);
    for (int s = 0; s < num_states; ++s) {
      cfg.sparse.state_pin[s] = s / 2;
      cfg.sparse.state_slew_group[s] = s / 2;
      cfg.sparse.state_level[s] = pin_levels[s / 2];
    }
    cfg.sparse.state_source_type.assign(num_states, 1);
    cfg.sparse.state_role.assign(num_states, 0);
    cfg.sparse.state_valid.assign(num_states, {1, 1});
    cfg.sparse.state_seed.assign(num_states, {0, 0});
    cfg.sparse.state_seed[0] = {1, 1};
    cfg.sparse.state_seed[1] = {1, 1};
    cfg.sparse.state_reference.assign(num_states, {-2e8, -2e8, 0.0, 0.0});
    cfg.sparse.state_reference[0] = {0.0, 0.0, 0.1, 0.1};
    cfg.sparse.state_reference[1] = {5.0, 5.0, 0.1, 0.1};

    for (const auto& [u, v] : net_pairs) {
      const int net_id = cfg.pin2net_map[u];
      cfg.sparse.net_edges.push_back({net_id, 2 * u, 2 * v});
      cfg.sparse.net_edges.push_back({net_id, 2 * u + 1, 2 * v + 1});
    }
    cfg.sparse.net_transition_mask.assign(cfg.sparse.net_edges.size(), 9);
    cfg.sparse.net_threshold_adjustments.assign(cfg.sparse.net_edges.size(), {0.0, 0.0, 1.0, 1.0});

    for (std::size_t arc_idx = 0; arc_idx < cfg.cell_arcs.size(); ++arc_idx) {
      const int64_t u = cfg.cell_arcs[arc_idx][0];
      const int64_t v = cfg.cell_arcs[arc_idx][1];
      cfg.sparse.cell_edges.push_back({static_cast<int64_t>(arc_idx), 2 * u, 2 * v});
      cfg.sparse.cell_edges.push_back({static_cast<int64_t>(arc_idx), 2 * u + 1, 2 * v + 1});
    }
    cfg.sparse.cell_transition_mask.assign(cfg.sparse.cell_edges.size(), 9);
    cfg.sparse.check_index = {
        {2 * 4, 0, -1, 0, -1, 0, 1},
        {2 * 4 + 1, 0, -1, 0, -1, 0, 1},
    };
    cfg.sparse.check_values = {{45.0, 0.0, 0.0}, {52.0, 0.0, 0.0}};
    cfg.sparse.legal_checks = {1, 1};
  } else {
    cfg.start_pins = {0};
    cfg.start_rAAT = {0.0};
    cfg.start_fAAT = {0.0};
    cfg.start_rtran = {0.1};
    cfg.start_ftran = {0.1};
    for (const auto& [u, v] : net_pairs) cfg.net_arcs.push_back({u, v});
    cfg.endpoint_pins = {4};
    cfg.endpoint_rRAT = {45.0};
    cfg.endpoint_fRAT = {45.0};
    cfg.endpoint_valid.assign(num_pins, {1, 0});
    cfg.metric_scope = "setup_plus_recovery";
    cfg.recovery_uses_live_slew = true;
    cfg.recovery_rat_is_capture_deadline = false;
  }

  Engine::EvalPolicy pol;
  pol.wns_coeff = 0.5;
  pol.tns_coeff = 1.0;
  pol.timing_weight = 1.0;
  pol.slew_weight = 2.0;
  pol.cap_weight = 1.0;
  pol.leakage_weight = 0.0;
  pol.loss_tolerance = 0.0;
  pol.slew_pin_mask.assign(num_pins, 1);
  pol.slew_pin_mask[0] = 0;
  pol.cap_pin_mask.assign(num_pins, 0);
  pol.cap_pin_mask[2] = 1;
  pol.cap_pin_mask[4] = 1;
  for (int j = 0; j < k_buf; ++j) pol.cap_pin_mask[6 + 2 * j] = 1;
  pol.cell_width = {2.0, 2.0, 1.0, 6.0};
  pol.cell_height = {1.0, 1.0, 1.0, 1.0};
  pol.cell_leakage = {0.0, 0.0, 0.0, 0.0};
  pol.padding_x = 0.0;
  pol.num_movable_nodes = num_inst;
  pol.virtual_area = 0.0;
  pol.capacity = 20.0;
  pol.inflated_mask.assign(num_inst, 0);
  pol.inflated_width.assign(num_inst, 0.0);
  pol.inflated_height.assign(num_inst, 0.0);
  return {cfg, pol};
}

void check_single_edge_buffer_parity(bool sparse_mode) {
  auto [base_cfg, base_pol] = build_chain_netlist({0, 1}, {}, {}, 2.0, 0.020, sparse_mode);
  Engine engine(base_cfg);

  Engine::BufferActionSpec fast_spec;
  fast_spec.net_id = 1;
  fast_spec.parent_vertex = 2;
  fast_spec.child_vertices = {3};
  fast_spec.split_ratio = 0.5;
  fast_spec.target_cell_id = 2;

  Engine::BufferActionSpec slow_wide_spec = fast_spec;
  slow_wide_spec.split_ratio = 0.75;
  slow_wide_spec.target_cell_id = 3;

  // Capacity = 5.5 allows BUF_FAST (+1.0 -> 5.0) and rejects BUF_SLOW_WIDE (+6.0 -> 11.0 > 5.5).
  base_pol.capacity = 5.5;
  const auto rep = engine.evaluateRankedBufferCandidates({fast_spec, slow_wide_spec}, base_pol);
  TORCH_CHECK(rep.accepted_indices == std::vector<int>({0}));
  TORCH_CHECK(rep.rejected_area_indices == std::vector<int>({1}));
  TORCH_CHECK(rep.accepted_actions.size() == 1);

  auto [fresh_cfg, fresh_pol] = build_chain_netlist({0, 1}, {2}, {0.5}, 2.0, 0.020, sparse_mode);
  fresh_pol.capacity = 5.5;
  Engine fresh_engine(fresh_cfg);

  expect_close(engine.currentMetrics().wns_ps, fresh_engine.currentMetrics().wns_ps, 1e-10);
  expect_close(engine.currentMetrics().tns_ps, fresh_engine.currentMetrics().tns_ps, 1e-10);

  const auto fresh_noop = fresh_engine.evaluateRankedBufferCandidates(
      std::vector<Engine::BufferActionSpec>{}, fresh_pol);
  expect_close(rep.final_loss, fresh_noop.initial_loss, 1e-10);
}

void check_dirty_subnet_flute_refresh() {
  auto [cfg, pol] = build_chain_netlist({0, 1}, {}, {}, 600.0, 0.240, true);
  pol.cap_weight = 10.0;
  cfg.rc_forest.vertex_x_dbu = {0.0, 1000.0, 1000.0, 601000.0, 601000.0};
  cfg.rc_forest.vertex_y_dbu = {0.0, 0.0, 0.0, 0.0, 0.0};
  cfg.rc_forest.dbu = 1000.0;
  cfg.rc_forest.r_unit = 1.0;
  cfg.rc_forest.c_unit = 0.0004;
  const auto lut_dir = ecc_placeopt::flute_lut_dir();
  cfg.rc_forest.flute_powv_file = (lut_dir / "POWV9.dat").string();
  cfg.rc_forest.flute_post_file = (lut_dir / "POST9.dat").string();

  Engine engine(cfg);
  Engine::BufferActionSpec spec;
  spec.net_id = 1;
  spec.parent_vertex = 2;
  spec.child_vertices = {3};
  spec.split_ratio = 0.5;
  spec.target_cell_id = 2;
  spec.has_xy_dbu = true;
  spec.x_dbu = 301000.0;
  spec.y_dbu = 0.0;

  const auto rep = engine.evaluateRankedBufferCandidates({spec}, pol);
  TORCH_CHECK(rep.accepted_indices == std::vector<int>({0}));
  TORCH_CHECK(rep.dirty_nets.size() == 2);

  const auto rebuilt = engine.refreshDirtySubnetSteinerTrees(rep.dirty_nets);
  TORCH_CHECK(rebuilt.size() == 2);
  for (const auto& tree : rebuilt) {
    TORCH_CHECK(tree.sink_pin_ids.size() == 1);
    TORCH_CHECK(tree.topo.size() == 2);
    expect_close(tree.edge_r[1], 300.0, 1e-9);
    expect_close(tree.edge_c[1], 0.120, 1e-9);
  }

  auto [fresh_cfg, _] = build_chain_netlist({0, 1}, {2}, {0.5}, 600.0, 0.240, true);
  Engine fresh_engine(fresh_cfg);
  expect_close(engine.currentMetrics().wns_ps, fresh_engine.currentMetrics().wns_ps, 1e-9);
  expect_close(engine.currentMetrics().tns_ps, fresh_engine.currentMetrics().tns_ps, 1e-9);
}

void check_rejected_level_push_rollback_parity() {
  // Force ensureStrictDownstreamLevels by using raw adjacent levels (gap < 4 when unscaled
  // or inserting multiple chained buffers in one bundle that exhaust the gap), then reject
  // on loss and verify subsequent accepted buffer matches fresh engine bit-exactly.
  auto [cfg, pol] = build_chain_netlist({0, 1}, {}, {}, 2.0, 0.020, true);
  Engine engine(cfg);

  // Bundle of 20 chained splits on net 1 with slow wide cell 3 -> forces level push > 65536 gap and rejects on loss.
  std::vector<Engine::BufferActionSpec> heavy_bundle;
  for (int i = 1; i <= 20; ++i) {
    Engine::BufferActionSpec s;
    s.net_id = 1;
    s.parent_vertex = 2;
    s.child_vertices = {3};
    s.split_ratio = static_cast<double>(i) / 21.0;
    s.target_cell_id = 3;
    heavy_bundle.push_back(s);
  }
  Engine::BufferActionSpec good_spec;
  good_spec.net_id = 1;
  good_spec.parent_vertex = 2;
  good_spec.child_vertices = {3};
  good_spec.split_ratio = 0.5;
  good_spec.target_cell_id = 2;

  pol.capacity = 1000.0;
  const auto rep = engine.evaluateRankedBufferCandidates({heavy_bundle, {good_spec}}, pol);
  TORCH_CHECK(rep.rejected_loss_count == 1 && rep.accepted_indices == std::vector<int>({1}));

  auto [fresh_cfg, fresh_pol] = build_chain_netlist({0, 1}, {2}, {0.5}, 2.0, 0.020, true);
  fresh_pol.capacity = 1000.0;
  Engine fresh_engine(fresh_cfg);
  expect_close(engine.currentMetrics().wns_ps, fresh_engine.currentMetrics().wns_ps, 1e-10);
  expect_close(engine.currentMetrics().tns_ps, fresh_engine.currentMetrics().tns_ps, 1e-10);
}

void check_parallel_buffering_speculative_parity() {
  // Build 48 independent long-wire chains so parallel wave evaluation exercises
  // mixed beneficial/degrading splits, same-net repeated splits, and WNS changes.
  constexpr int kChains = 48;
  const int num_pins = 5 * kChains;
  const int num_nets = 3 * kChains;
  const int num_inst = 2 * kChains;

  auto [base_cfg, base_pol] = build_chain_netlist({0, 1}, {}, {}, 2.0, 0.020, true);
  Engine::Config cfg = base_cfg;
  cfg.num_pins = num_pins;
  cfg.num_nets = num_nets;
  cfg.num_instances = num_inst;
  cfg.pin2node_map.clear();
  cfg.pin2net_map.clear();
  cfg.pin_2_libpin_offset.clear();
  cfg.net_driver_pin.clear();
  cfg.inst_cell_id.clear();
  cfg.pin_cap_base.clear();
  cfg.pin_slew_limit.clear();
  cfg.pin_cap_limit.clear();
  cfg.cell_arcs.clear();
  cfg.sparse = Engine::SparseScheduleConfig{};

  std::vector<std::pair<int, std::vector<std::tuple<int, int, double, double>>>> net_trees;
  for (int c = 0; c < kChains; ++c) {
    const int p0 = 5 * c;
    const int n0 = 3 * c;
    const int i0 = 2 * c;
    cfg.pin2node_map.insert(cfg.pin2node_map.end(), {-1, i0, i0, i0 + 1, i0 + 1});
    cfg.pin_2_libpin_offset.insert(cfg.pin_2_libpin_offset.end(), {-1, 0, 1, 0, 1});
    cfg.pin2net_map.insert(cfg.pin2net_map.end(), {n0, n0, n0 + 1, n0 + 1, n0 + 2});
    cfg.net_driver_pin.insert(cfg.net_driver_pin.end(), {p0, p0 + 2, p0 + 4});
    cfg.inst_cell_id.push_back(0);
    cfg.inst_cell_id.push_back(1);
    const double r_wire = 1.5 + 0.05 * (c % 11);
    const double c_wire = 0.015 + 0.001 * (c % 9);
    net_trees.push_back({p0, {{p0, p0 + 1, 0.0, 0.0}}});
    net_trees.push_back({p0 + 2, {{p0 + 2, p0 + 3, r_wire, c_wire}}});
    net_trees.push_back({p0 + 4, {}});
    cfg.cell_arcs.push_back({p0 + 1, p0 + 2, 0, 0, 1, 0, 0, 0});
    cfg.cell_arcs.push_back({p0 + 3, p0 + 4, 1, 1, 1, 0, 0, 0});
  }
  cfg.cell_level_start = {0, 0, static_cast<int64_t>(cfg.cell_arcs.size())};
  cfg.rc_forest = pack_rc_forest(num_pins, num_pins, net_trees);
  cfg.pin_cap_base.assign(num_pins, 0.0);
  cfg.pin_slew_limit.assign(num_pins, 5.0);
  cfg.pin_cap_limit.assign(num_pins, 1.0);
  for (int p = 0; p < num_pins; ++p) {
    const int nid = cfg.pin2node_map[p];
    if (nid >= 0) {
      const int lp = cfg.inst_cell_id[nid] * 2 + cfg.pin_2_libpin_offset[p];
      cfg.pin_cap_base[p] = cfg.flat_lib_pin_cap[lp];
      cfg.pin_slew_limit[p] = cfg.flat_lib_pin_slew_limit[lp];
      cfg.pin_cap_limit[p] = cfg.flat_lib_pin_cap_limit[lp];
    }
  }
  cfg.pin_rcap_base = cfg.pin_cap_base;
  cfg.pin_fcap_base = cfg.pin_cap_base;

  const int num_states = 2 * num_pins;
  cfg.sparse.state_pin.resize(num_states);
  cfg.sparse.state_slew_group.resize(num_states);
  cfg.sparse.state_level.resize(num_states);
  cfg.sparse.state_source_type.assign(num_states, 1);
  cfg.sparse.state_role.assign(num_states, 0);
  cfg.sparse.state_valid.assign(num_states, {1, 1});
  cfg.sparse.state_seed.assign(num_states, {0, 0});
  cfg.sparse.state_reference.assign(num_states, {-2e8, -2e8, 0.0, 0.0});
  for (int c = 0; c < kChains; ++c) {
    const int p0 = 5 * c;
    const int n0 = 3 * c;
    const int lvls[5] = {0, 1, 2, 3, 4};
    for (int k = 0; k < 5; ++k) {
      const int p = p0 + k;
      cfg.sparse.state_pin[2 * p] = p;
      cfg.sparse.state_pin[2 * p + 1] = p;
      cfg.sparse.state_slew_group[2 * p] = p;
      cfg.sparse.state_slew_group[2 * p + 1] = p;
      cfg.sparse.state_level[2 * p] = lvls[k];
      cfg.sparse.state_level[2 * p + 1] = lvls[k];
    }
    cfg.sparse.state_seed[2 * p0] = {1, 1};
    cfg.sparse.state_seed[2 * p0 + 1] = {1, 1};
    cfg.sparse.state_reference[2 * p0] = {0.0, 0.0, 0.1, 0.1};
    cfg.sparse.state_reference[2 * p0 + 1] = {5.0, 5.0, 0.1, 0.1};
    cfg.sparse.net_edges.push_back({n0, 2 * p0, 2 * (p0 + 1)});
    cfg.sparse.net_edges.push_back({n0, 2 * p0 + 1, 2 * (p0 + 1) + 1});
    cfg.sparse.net_edges.push_back({n0 + 1, 2 * (p0 + 2), 2 * (p0 + 3)});
    cfg.sparse.net_edges.push_back({n0 + 1, 2 * (p0 + 2) + 1, 2 * (p0 + 3) + 1});
    const int a0 = 2 * c;
    cfg.sparse.cell_edges.push_back({a0, 2 * (p0 + 1), 2 * (p0 + 2)});
    cfg.sparse.cell_edges.push_back({a0, 2 * (p0 + 1) + 1, 2 * (p0 + 2) + 1});
    cfg.sparse.cell_edges.push_back({a0 + 1, 2 * (p0 + 3), 2 * (p0 + 4)});
    cfg.sparse.cell_edges.push_back({a0 + 1, 2 * (p0 + 3) + 1, 2 * (p0 + 4) + 1});
    cfg.sparse.check_index.push_back({2 * (p0 + 4), c, -1, 0, -1, 0, 1});
    cfg.sparse.check_index.push_back({2 * (p0 + 4) + 1, c, -1, 0, -1, 0, 1});
    cfg.sparse.check_values.push_back({45.0, 0.0, 0.0});
    cfg.sparse.check_values.push_back({52.0, 0.0, 0.0});
    cfg.sparse.legal_checks.push_back(1);
    cfg.sparse.legal_checks.push_back(1);
  }
  cfg.sparse.net_transition_mask.assign(cfg.sparse.net_edges.size(), 9);
  cfg.sparse.net_threshold_adjustments.assign(cfg.sparse.net_edges.size(), {0.0, 0.0, 1.0, 1.0});
  cfg.sparse.cell_transition_mask.assign(cfg.sparse.cell_edges.size(), 9);

  Engine::EvalPolicy pol = base_pol;
  pol.slew_pin_mask.assign(num_pins, 1);
  pol.cap_pin_mask.assign(num_pins, 1);
  pol.num_movable_nodes = num_inst;
  pol.inflated_mask.assign(num_inst, 0);
  pol.inflated_width.assign(num_inst, 0.0);
  pol.inflated_height.assign(num_inst, 0.0);
  pol.capacity = 1e6;

  // Build 144 proposals: mix of bad slow cell (3), good fast cell (2), and repeated splits on same net.
  std::vector<Engine::BufferActionSpec> specs;
  for (int c = 0; c < kChains; ++c) {
    const int p0 = 5 * c;
    const int n1 = 3 * c + 1;
    Engine::BufferActionSpec s_bad;
    s_bad.net_id = n1; s_bad.parent_vertex = p0 + 2; s_bad.child_vertices = {p0 + 3};
    s_bad.split_ratio = 0.25; s_bad.target_cell_id = 3;
    specs.push_back(s_bad);

    Engine::BufferActionSpec s_good;
    s_good.net_id = n1; s_good.parent_vertex = p0 + 2; s_good.child_vertices = {p0 + 3};
    s_good.split_ratio = 0.5; s_good.target_cell_id = (c % 4 == 0) ? 3 : 2;
    specs.push_back(s_good);

    Engine::BufferActionSpec s_second;
    s_second.net_id = n1; s_second.parent_vertex = p0 + 2; s_second.child_vertices = {p0 + 3};
    s_second.split_ratio = 0.75; s_second.target_cell_id = 2;
    specs.push_back(s_second);
  }

  Engine eng_seq(cfg);
  pol.num_threads = 1;
  const auto rep_seq = eng_seq.evaluateRankedBufferCandidates(specs, pol);

  Engine eng_par(cfg);
  Engine::EvalPolicy pol_par = pol;
  pol_par.num_threads = 8;
  const auto rep_par = eng_par.evaluateRankedBufferCandidates(specs, pol_par);

  TORCH_CHECK(rep_seq.accepted_count > 10 && rep_seq.rejected_loss_count > 20,
              "expected both accepts and rejects in parallel buffering test");
  TORCH_CHECK(rep_par.accepted_indices == rep_seq.accepted_indices,
              "parallel buffering accepted_indices diverged from sequential");
  TORCH_CHECK(rep_par.evaluated_count == rep_seq.evaluated_count
              && rep_par.accepted_count == rep_seq.accepted_count
              && rep_par.rejected_loss_count == rep_seq.rejected_loss_count
              && rep_par.rejected_area_count == rep_seq.rejected_area_count,
              "parallel buffering counts diverged from sequential");
  expect_close(rep_par.final_wns_ps, rep_seq.final_wns_ps, 1e-11);
  expect_close(rep_par.final_tns_ps, rep_seq.final_tns_ps, 1e-10);
  expect_close(rep_par.final_loss, rep_seq.final_loss, 1e-10);
}

}  // namespace

int main() {
  try {
    check_single_edge_buffer_parity(true);
    check_single_edge_buffer_parity(false);
    check_dirty_subnet_flute_refresh();
    check_rejected_level_push_rollback_parity();
    check_parallel_buffering_speculative_parity();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
