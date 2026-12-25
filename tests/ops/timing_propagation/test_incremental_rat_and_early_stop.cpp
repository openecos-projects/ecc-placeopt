#include "incremental_sizing_engine.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

using dreamplace::IncrementalSizingEngine;

namespace {

void check(bool cond, const char* msg, int line)
{
  if (!cond) {
    std::cerr << "[FAIL] line " << line << ": " << msg << "\n";
    std::exit(1);
  }
}
#define CHECK(cond) check((cond), #cond, __LINE__)

// Build a 2x2 NLDM LUT table where row r has:
//   val(slew, cap) = base[r] + k_slew[r] * slew + k_cap[r] * cap
IncrementalSizingEngine::LutConfig makeLinearLut(
    const std::vector<double>& base,
    const std::vector<double>& k_slew,
    const std::vector<double>& k_cap)
{
  const int rows = static_cast<int>(base.size());
  IncrementalSizingEngine::LutConfig lut;
  lut.rows = rows;
  lut.value_stride = 4;
  lut.transition_stride = 2;
  lut.capacitance_stride = 2;
  lut.transition_dims.assign(rows, 2);
  lut.capacitance_dims.assign(rows, 2);
  lut.transitions.resize(rows * 2);
  lut.capacitances.resize(rows * 2);
  lut.values.resize(rows * 4);
  const double s_axis[2] = {0.0, 200.0};
  const double c_axis[2] = {0.0, 0.2};
  for (int r = 0; r < rows; ++r) {
    lut.transitions[r * 2 + 0] = s_axis[0];
    lut.transitions[r * 2 + 1] = s_axis[1];
    lut.capacitances[r * 2 + 0] = c_axis[0];
    lut.capacitances[r * 2 + 1] = c_axis[1];
    for (int i = 0; i < 2; ++i) {
      for (int j = 0; j < 2; ++j) {
        lut.values[r * 4 + i * 2 + j] =
            base[r] + k_slew[r] * s_axis[i] + k_cap[r] * c_axis[j];
      }
    }
  }
  return lut;
}

// Reconvergent diamond testbench with positive-unate, negative-unate, and non-unate cells:
//
//   PI (pin 0, net 0)
//     -> G0 (inst 0: BUF, in=pin 1, out=pin 2, net 1)  [positive unate]
//          -> Branch A: G1 (inst 1: INV, in=pin 3, out=pin 4, net 2)  [negative unate]
//          -> Branch B: G2 (inst 2: INV, in=pin 5, out=pin 6, net 3)  [negative unate]
//     -> Merge: G3 (inst 3: XOR2, inA=pin 7 (net 2), inB=pin 8 (net 3), out=pin 9, net 4) [non-unate]
//     -> Tail:  G4 (inst 4: BUF, in=pin 10 (net 4), out=pin 11, net 5) [positive unate]
//     -> EP0:   FF0.D (inst 5, pin 12 on net 5)
//     -> Side branch from net 1 -> G5 (inst 6: BUF, in=pin 13, out=pin 14, net 6) -> EP1 (inst 7, pin 15 on net 6)
//
// Cell library (6 cells = 3 families x 2 drive strengths):
//   Cell 0: BUF_X1 (slow, low cap)   Cell 1: BUF_X4 (fast, high cap)
//   Cell 2: INV_X1 (slow, low cap)   Cell 3: INV_X4 (fast, high cap)
//   Cell 4: XOR_X1 (slow, low cap)   Cell 5: XOR_X4 (fast, high cap)
//   Cell 6: FF_D   (1 data pin, 1 check arc)
IncrementalSizingEngine::Config buildDiamondConfig(bool sparse_mode)
{
  IncrementalSizingEngine::Config cfg;
  cfg.num_pins = 16;
  cfg.num_nets = 7;
  cfg.num_instances = 8;
  cfg.num_cells = 7;
  cfg.aggregation_mode = "hard";
  cfg.sparse_mode = sparse_mode;
  // Exact mode initially for bit-exact parity testing.
  cfg.early_stop = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, true, true};

  // Pin owners: PI pin 0 owned by inst 0? No, let's give PI owner -1 (or inst 0 owns pins 1,2).
  cfg.pin2node_map = {
      -1,  // 0: PI
      0, 0,  // 1, 2: G0 (BUF)
      1, 1,  // 3, 4: G1 (INV)
      2, 2,  // 5, 6: G2 (INV)
      3, 3, 3,  // 7, 8, 9: G3 (XOR2)
      4, 4,  // 10, 11: G4 (BUF)
      5,     // 12: EP0 (FF0.D)
      6, 6,  // 13, 14: G5 (BUF)
      7      // 15: EP1 (FF1.D)
  };
  cfg.pin2net_map = {
      0,        // 0: PI -> net 0
      0, 1,     // 1 (net 0), 2 (net 1)
      1, 2,     // 3 (net 1), 4 (net 2)
      1, 3,     // 5 (net 1), 6 (net 3)
      2, 3, 4,  // 7 (net 2), 8 (net 3), 9 (net 4)
      4, 5,     // 10 (net 4), 11 (net 5)
      5,        // 12 (net 5)
      1, 6,     // 13 (net 1), 14 (net 6)
      6         // 15 (net 6)
  };
  cfg.pin_2_libpin_offset = {
      0,        // 0
      0, 1,     // G0: in=0, out=1
      0, 1,     // G1: in=0, out=1
      0, 1,     // G2: in=0, out=1
      0, 1, 2,  // G3: inA=0, inB=1, out=2
      0, 1,     // G4: in=0, out=1
      0,        // EP0: D=0
      0, 1,     // G5: in=0, out=1
      0         // EP1: D=0
  };
  // Initial cells: G0=BUF_X1(0), G1=INV_X1(2), G2=INV_X4(3), G3=XOR_X1(4), G4=BUF_X1(0), FF0=6, G5=BUF_X1(0), FF1=6
  cfg.inst_cell_id = {0, 2, 3, 4, 0, 6, 0, 6};

  // Lib pins per cell:
  // cell 0 (BUF_X1): [in, out] (2)
  // cell 1 (BUF_X4): [in, out] (2)
  // cell 2 (INV_X1): [in, out] (2)
  // cell 3 (INV_X4): [in, out] (2)
  // cell 4 (XOR_X1): [inA, inB, out] (3)
  // cell 5 (XOR_X4): [inA, inB, out] (3)
  // cell 6 (FF_D):   [D] (1)
  cfg.cell_id_2_libpin_id_start = {0, 2, 4, 6, 8, 11, 14, 15};
  cfg.flat_lib_pin_cap = {
      0.004, 0.0,   // BUF_X1
      0.014, 0.0,   // BUF_X4
      0.003, 0.0,   // INV_X1
      0.012, 0.0,   // INV_X4
      0.005, 0.005, 0.0,  // XOR_X1
      0.016, 0.016, 0.0,  // XOR_X4
      0.004         // FF_D
  };
  cfg.flat_lib_pin_rcap = cfg.flat_lib_pin_cap;
  cfg.flat_lib_pin_fcap = cfg.flat_lib_pin_cap;
  cfg.flat_lib_pin_slew_limit.assign(15, 500.0);
  cfg.flat_lib_pin_cap_limit.assign(15, 1.0);

  cfg.pin_cap_base.assign(16, 0.0);
  cfg.pin_rcap_base.assign(16, 0.0);
  cfg.pin_fcap_base.assign(16, 0.0);
  cfg.pin_slew_limit.assign(16, 500.0);
  cfg.pin_cap_limit.assign(16, 1.0);
  for (int p = 1; p < 16; ++p) {
    const int c = cfg.inst_cell_id[cfg.pin2node_map[p]];
    const int lp = static_cast<int>(cfg.cell_id_2_libpin_id_start[c]) + cfg.pin_2_libpin_offset[p];
    cfg.pin_cap_base[p] = cfg.flat_lib_pin_cap[lp];
    cfg.pin_rcap_base[p] = cfg.flat_lib_pin_rcap[lp];
    cfg.pin_fcap_base[p] = cfg.flat_lib_pin_fcap[lp];
  }

  // Lib arcs:
  // 0: BUF_X1 (0->1, sense=+1)
  // 1: BUF_X4 (0->1, sense=+1)
  // 2: INV_X1 (0->1, sense=-1)
  // 3: INV_X4 (0->1, sense=-1)
  // 4: XOR_X1 (0->2, sense=0)
  // 5: XOR_X1 (1->2, sense=0)
  // 6: XOR_X4 (0->2, sense=0)
  // 7: XOR_X4 (1->2, sense=0)
  // 8: FF_D check arc (setup)
  cfg.cell_id_2_arc_id_start = {0, 1, 2, 3, 4, 6, 8, 9};
  // flat_libarc_info: [src_sig, dst_sig, sense, trigger, _, _]
  cfg.flat_libarc_info = {
      {10, 20,  1, 0, 0, 0},  // 0: BUF_X1
      {10, 20,  1, 0, 0, 0},  // 1: BUF_X4
      {10, 20, -1, 0, 0, 0},  // 2: INV_X1
      {10, 20, -1, 0, 0, 0},  // 3: INV_X4
      {10, 20,  0, 0, 0, 0},  // 4: XOR_X1 inA->out
      {11, 20,  0, 0, 0, 0},  // 5: XOR_X1 inB->out
      {10, 20,  0, 0, 0, 0},  // 6: XOR_X4 inA->out
      {11, 20,  0, 0, 0, 0},  // 7: XOR_X4 inB->out
      {30, 31,  0, 1, 0, 0},  // 8: FF_D check
  };
  cfg.flat_libarc_check_types = {0, 0, 0, 0, 0, 0, 0, 0, 1};
  cfg.lib_arc_pin_offsets = {
      {0, 1}, {0, 1}, {0, 1}, {0, 1},
      {0, 2}, {1, 2}, {0, 2}, {1, 2},
      {0, 0}
  };

  // LUTs: rise delay, fall delay, rise tran, fall tran, rise check, fall check.
  // Deliberately distinct rise/fall delays & slopes so unate/non-unate bugs stand out immediately!
  cfg.luts[0] = makeLinearLut(
      {30.0, 16.0, 38.0, 20.0, 42.0, 46.0, 24.0, 26.0, 0.0},
      {0.18, 0.12, 0.20, 0.13, 0.22, 0.21, 0.14, 0.15, 0.0},
      {600.0, 200.0, 650.0, 220.0, 700.0, 720.0, 240.0, 250.0, 0.0});
  cfg.luts[1] = makeLinearLut(
      {27.0, 14.0, 35.0, 18.0, 39.0, 44.0, 22.0, 25.0, 0.0},
      {0.16, 0.11, 0.19, 0.12, 0.20, 0.19, 0.13, 0.14, 0.0},
      {550.0, 180.0, 620.0, 210.0, 680.0, 700.0, 230.0, 240.0, 0.0});
  cfg.luts[2] = makeLinearLut(
      {12.0, 8.0, 14.0, 9.0, 15.0, 16.0, 10.0, 10.5, 0.0},
      {0.25, 0.18, 0.26, 0.19, 0.28, 0.27, 0.20, 0.20, 0.0},
      {900.0, 300.0, 950.0, 320.0, 1000.0, 1020.0, 350.0, 360.0, 0.0});
  cfg.luts[3] = makeLinearLut(
      {11.0, 7.5, 13.0, 8.5, 14.0, 15.0, 9.5, 10.0, 0.0},
      {0.23, 0.17, 0.24, 0.18, 0.26, 0.25, 0.19, 0.19, 0.0},
      {850.0, 280.0, 900.0, 300.0, 950.0, 980.0, 330.0, 340.0, 0.0});
  // Check LUTs (setup time = 15 + 0.05 * clk_slew + 0.10 * data_slew; note LutConfig axes are [0..200] & [0..0.2]
  // Wait: in sparse check query, arg1=clock_slew, arg2=data_slew -> let's use [0..200] x [0..200] for check LUTs!)
  auto makeCheckLut = [](double base, double k_clk, double k_data) {
    IncrementalSizingEngine::LutConfig lut;
    lut.rows = 9;
    lut.value_stride = 4;
    lut.transition_stride = 2;
    lut.capacitance_stride = 2;
    lut.transition_dims.assign(9, 2);
    lut.capacitance_dims.assign(9, 2);
    lut.transitions.resize(18);
    lut.capacitances.resize(18);
    lut.values.resize(36);
    const double ax[2] = {0.0, 200.0};
    for (int r = 0; r < 9; ++r) {
      lut.transitions[r * 2 + 0] = ax[0];
      lut.transitions[r * 2 + 1] = ax[1];
      lut.capacitances[r * 2 + 0] = ax[0];
      lut.capacitances[r * 2 + 1] = ax[1];
      for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
          lut.values[r * 4 + i * 2 + j] = base + k_clk * ax[i] + k_data * ax[j];
        }
      }
    }
    return lut;
  };
  cfg.luts[4] = makeCheckLut(15.0, 0.05, 0.08);
  cfg.luts[5] = makeCheckLut(17.0, 0.04, 0.09);

  // Runtime cell_arcs: [in_pin, out_pin, cell_id, lut_row, sense, trigger, local_offset, inst_id]
  cfg.cell_arcs = {
      {1,  2,  0, 0,  1, 0, 0, 0},  // 0: G0 BUF_X1
      {3,  4,  2, 2, -1, 0, 0, 1},  // 1: G1 INV_X1
      {5,  6,  3, 3, -1, 0, 0, 2},  // 2: G2 INV_X4
      {7,  9,  4, 4,  0, 0, 0, 3},  // 3: G3 XOR_X1 inA->out
      {8,  9,  4, 5,  0, 0, 1, 3},  // 4: G3 XOR_X1 inB->out
      {10, 11, 0, 0,  1, 0, 0, 4},  // 5: G4 BUF_X1
      {13, 14, 0, 0,  1, 0, 0, 6},  // 6: G5 BUF_X1
  };
  cfg.cell_level_start = {0, 0, 7};
  cfg.check_arcs = {
      {12, 12, 6, 8, 0, 1, 1, 0},  // 0: EP0 check
      {15, 15, 6, 8, 0, 1, 1, 0},  // 1: EP1 check
  };

  // Static RC forest: 1 vertex per pin (16 vertices), simple star trees per net.
  auto& rc = cfg.rc_forest;
  rc.wire_cap.assign(16, 0.002);
  rc.incoming_resistance.assign(16, 0.0);
  rc.incoming_wire_cap.assign(16, 0.002);
  rc.parent.assign(16, -1);
  rc.pin_to_vertex.resize(16);
  for (int p = 0; p < 16; ++p) rc.pin_to_vertex[p] = p;
  rc.tree_by_net = {0, 1, 2, 3, 4, 5, 6};
  cfg.net_driver_pin = {0, 2, 4, 6, 9, 11, 14};

  // Net trees:
  // net 0: 0 -> 1
  // net 1: 2 -> {3, 5, 13}
  // net 2: 4 -> 7
  // net 3: 6 -> 8
  // net 4: 9 -> 10
  // net 5: 11 -> 12
  // net 6: 14 -> 15
  std::vector<std::vector<int>> net_topos = {
      {0, 1},
      {2, 3, 5, 13},
      {4, 7},
      {6, 8},
      {9, 10},
      {11, 12},
      {14, 15},
  };
  std::vector<std::vector<int>> adj_ch(16);
  for (const auto& t : net_topos) {
    const int root = t[0];
    rc.parent[root] = root;
    for (std::size_t i = 1; i < t.size(); ++i) {
      const int v = t[i];
      rc.parent[v] = root;
      rc.incoming_resistance[v] = 50.0 + 10.0 * static_cast<double>(i);  // distinct R per branch!
      adj_ch[root].push_back(v);
    }
  }
  rc.child_start.assign(17, 0);
  for (int v = 0; v < 16; ++v) {
    rc.child_start[v] = static_cast<int>(rc.children.size());
    for (int ch : adj_ch[v]) rc.children.push_back(ch);
  }
  rc.child_start[16] = static_cast<int>(rc.children.size());
  rc.topo_start.resize(8, 0);
  for (int n = 0; n < 7; ++n) {
    rc.topo_start[n] = static_cast<int>(rc.topo.size());
    for (int v : net_topos[n]) rc.topo.push_back(v);
  }
  rc.topo_start[7] = static_cast<int>(rc.topo.size());

  if (sparse_mode) {
    auto& sp = cfg.sparse;
    sp.state_pin.resize(16);
    sp.state_slew_group.resize(16);
    for (int p = 0; p < 16; ++p) {
      sp.state_pin[p] = p;
      sp.state_slew_group[p] = p;
    }
    sp.state_level = {
        0,     // 0: PI
        1, 2,  // 1, 2: G0
        3, 4,  // 3, 4: G1
        3, 4,  // 5, 6: G2
        5, 5, 6,  // 7, 8, 9: G3
        7, 8,  // 10, 11: G4
        9,     // 12: EP0
        3, 4,  // 13, 14: G5
        5      // 15: EP1
    };
    sp.state_source_type.assign(16, 1);
    sp.state_role.assign(16, 0);
    sp.state_valid.assign(16, {1, 1});
    sp.state_seed.assign(16, {0, 0});
    sp.state_seed[0] = {1, 1};
    sp.state_reference.assign(16, {-2e8, -2e8, 0.0, 0.0});
    sp.state_reference[0] = {10.0, 12.0, 18.0, 20.0};

    // Cell edges: [arc_id, src_state, dst_state]
    sp.cell_edges = {
        {0, 1, 2},
        {1, 3, 4},
        {2, 5, 6},
        {3, 7, 9},
        {4, 8, 9},
        {5, 10, 11},
        {6, 13, 14},
    };
    // Exact legal masks: BUF=9(rr|ff), INV=6(rf|fr), XOR=15(all 4)
    sp.cell_transition_mask = {9, 6, 6, 15, 15, 9, 9};

    // Net edges: [net_id, src_state, dst_state]
    sp.net_edges = {
        {0, 0, 1},
        {1, 2, 3},
        {1, 2, 5},
        {1, 2, 13},
        {2, 4, 7},
        {3, 6, 8},
        {4, 9, 10},
        {5, 11, 12},
        {6, 14, 15},
    };
    sp.net_transition_mask.assign(sp.net_edges.size(), 9);
    // Include non-zero threshold adjustment on net 1 -> pin 3 to test slew-dependent net delay RAT!
    sp.net_threshold_adjustments.assign(sp.net_edges.size(), {0.0, 0.0, 1.0, 1.0});
    sp.net_threshold_adjustments[1] = {0.05, 0.04, 1.0, 1.0};

    // Checks for EP0 (state 12, rise & fall) and EP1 (state 15, rise & fall)
    // check_index: [state, _, check_arc_row, transition, _, _, _]
    // check_values: [rule_offset, rule_sign, clock_slew]
    sp.check_index = {
        {12, 0, 0, 0, 0, 0, 0},
        {12, 0, 0, 1, 0, 0, 0},
        {15, 0, 1, 0, 0, 0, 0},
        {15, 0, 1, 1, 0, 0, 0},
    };
    sp.check_values = {
        {200.0, -1.0, 15.0},  // EP0 rise: req = 200 - setup_r
        {200.0, -1.0, 15.0},  // EP0 fall: req = 200 - setup_f
        {160.0, -1.0, 15.0},  // EP1 rise: req = 160 - setup_r
        {160.0, -1.0, 15.0},  // EP1 fall: req = 160 - setup_f
    };
    sp.legal_checks = {1, 1, 1, 1};
  } else {
    cfg.start_pins = {0};
    cfg.start_rAAT = {10.0};
    cfg.start_fAAT = {12.0};
    cfg.start_rtran = {18.0};
    cfg.start_ftran = {20.0};
    cfg.net_arcs = {
        {0, 1}, {2, 3}, {2, 5}, {2, 13},
        {4, 7}, {6, 8}, {9, 10}, {11, 12}, {14, 15}
    };
    cfg.endpoint_pins = {12, 15};
    cfg.endpoint_rRAT = {185.0, 145.0};
    cfg.endpoint_fRAT = {183.0, 143.0};
    cfg.endpoint_valid.assign(16, {1, 1});
    cfg.check_valid.assign(2, {0, 0});
  }
  return cfg;
}

IncrementalSizingEngine::EvalPolicy buildPolicy(int num_threads)
{
  IncrementalSizingEngine::EvalPolicy pol;
  pol.wns_coeff = 1.0;
  pol.tns_coeff = 0.5;
  pol.timing_weight = 1.0;
  pol.slew_weight = 0.0;
  pol.cap_weight = 0.0;
  pol.leakage_weight = 0.0;
  pol.loss_tolerance = 0.0;
  pol.cell_width = {1.0, 3.0, 1.0, 3.0, 2.0, 5.0, 4.0};
  pol.cell_height = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  pol.cell_leakage = {0.1, 0.3, 0.1, 0.3, 0.2, 0.5, 0.4};
  pol.num_movable_nodes = 8;
  pol.capacity = 1000.0;
  pol.inflated_mask.assign(8, 0);
  pol.inflated_width.assign(8, 0.0);
  pol.inflated_height.assign(8, 0.0);
  pol.slew_pin_mask.assign(16, 1);
  pol.cap_pin_mask.assign(16, 1);
  pol.num_threads = num_threads;
  return pol;
}

void assertExactRatParity(IncrementalSizingEngine& eng, const char* stage, double max_tol = 1e-11)
{
  const auto ver = eng.verifyRequiredsAgainstFull();
  if (ver.max_state_arr_abs_err_ps > max_tol
      || ver.max_pin_slew_abs_err_ps > max_tol
      || ver.max_state_rr_abs_err_ps > max_tol
      || ver.max_state_fr_abs_err_ps > max_tol
      || ver.max_pin_slack_abs_err_ps > max_tol
      || ver.max_endpoint_slack_mismatch_ps > max_tol) {
    std::cerr << "[FAIL] End-to-end parity mismatch at " << stage
              << ": arr_err=" << ver.max_state_arr_abs_err_ps
              << " slew_err=" << ver.max_pin_slew_abs_err_ps
              << " rr_err=" << ver.max_state_rr_abs_err_ps
              << " fr_err=" << ver.max_state_fr_abs_err_ps
              << " pin_slack_err=" << ver.max_pin_slack_abs_err_ps
              << " ep_mismatch=" << ver.max_endpoint_slack_mismatch_ps
              << " worst_state=" << ver.worst_state_id
              << " worst_pin=" << ver.worst_pin_id << "\n";
    std::exit(1);
  }
}

void testMode(bool sparse_mode)
{
  const char* label = sparse_mode ? "Schema3-Sparse" : "Schema2-Flat";
  std::cout << "=== Testing " << label << " ===\n";

  auto cfg = buildDiamondConfig(sparse_mode);
  IncrementalSizingEngine eng(cfg);

  // 1. Initial full RAT + critical path slack invariants.
  assertExactRatParity(eng, "initial");
  const auto m0 = eng.currentMetrics();
  std::cout << "  Initial WNS=" << m0.wns_ps << " ps, TNS=" << m0.tns_ps << " ps\n";

  // Check endpoint pin slack equals endpointSlacks()!
  const auto& ep_pins = eng.endpointPins();
  const auto& ep_slacks = eng.endpointSlacks();
  for (std::size_t e = 0; e < ep_pins.size(); ++e) {
    const double ps = eng.pinSlack(ep_pins[e]);
    CHECK(std::abs(ps - ep_slacks[e]) < 1e-11);
  }

  // On our diamond, Branch A (G1=INV_X1, slow) is slower than Branch B (G2=INV_X4, fast).
  // So Branch A pins (3, 4, 7) MUST have strictly worse (smaller) slack than Branch B pins (5, 6, 8),
  // AND pins along the critical path (0 -> 1 -> 2 -> 3 -> 4 -> 7 -> 9 -> 10 -> 11 -> 12) must share
  // slack == EP0 slack (since EP0 is much tighter than EP1).
  const double slk_ep0 = eng.pinSlack(12);
  const double slk_ep1 = eng.pinSlack(15);
  const double slk_branchA = eng.pinSlack(4);
  const double slk_branchB = eng.pinSlack(6);
  std::cout << "  EP0=" << slk_ep0 << " EP1=" << slk_ep1
            << " BranchA(p4)=" << slk_branchA << " BranchB(p6)=" << slk_branchB << "\n";
  CHECK(slk_ep0 < slk_ep1);
  CHECK(std::abs(slk_branchA - slk_ep0) < 1e-10);
  CHECK(slk_branchB > slk_branchA + 1.0);
  CHECK(std::abs(eng.pinSlack(0) - slk_ep0) < 1e-10);
  CHECK(std::abs(eng.pinSlack(9) - slk_ep0) < 1e-10);
  CHECK(std::abs(eng.instanceSlack(1) - slk_branchA) < 1e-10);
  CHECK(std::abs(eng.instanceSlack(2) - slk_branchB) < 1e-10);

  // 2. Test syncState: speed up Branch A (G1: INV_X1 -> INV_X4) and slow down Branch B (G2: INV_X4 -> INV_X1).
  //    This FLIPS the critical branch from Branch A to Branch B!
  std::vector<int64_t> cells = {0, 3, 2, 4, 0, 6, 0, 6};
  eng.syncState(cells);
  const auto st_before = eng.propagationStats();
  std::vector<int> changed_rat_states;
  const int n_chg = eng.updateRequiredsIncremental(&changed_rat_states);
  const auto st_after = eng.propagationStats();
  CHECK(st_after.rat_incremental_passes == st_before.rat_incremental_passes + 1);
  CHECK(n_chg > 0);
  assertExactRatParity(eng, "after_branch_flip_syncState");

  const double slk_ep0_flip = eng.pinSlack(12);
  const double slk_A_flip = eng.pinSlack(4);
  const double slk_B_flip = eng.pinSlack(6);
  std::cout << "  After branch flip: EP0=" << slk_ep0_flip
            << " BranchA(p4)=" << slk_A_flip << " BranchB(p6)=" << slk_B_flip
            << " (inc updated " << n_chg << " RAT states)\n";
  CHECK(std::abs(slk_B_flip - slk_ep0_flip) < 1e-10);
  CHECK(slk_A_flip > slk_B_flip + 1.0);

  // 3. Test syncState with wire RC change on net 6 (EP1 only — should NOT touch Branch A/B RAT!).
  auto wire_cap = cfg.rc_forest.wire_cap;
  auto in_res = cfg.rc_forest.incoming_resistance;
  in_res[15] += 200.0;
  wire_cap[15] += 0.01;
  eng.syncState(cells, &wire_cap, &in_res);
  std::vector<int> ep1_rat_changed;
  eng.updateRequiredsIncremental(&ep1_rat_changed);
  assertExactRatParity(eng, "after_ep1_rc_change");
  // EP1 slack dropped, while Branch A/B should not have been recomputed unless EP1 became worse than EP0 at net 1.
  std::cout << "  After EP1 RC change: EP1=" << eng.pinSlack(15)
            << " (inc updated " << ep1_rat_changed.size() << " RAT states)\n";

  // 4. Test evaluateRankedCandidates (sequential num_threads=1) with mix of accepts & rejects.
  {
    auto pol = buildPolicy(1);
    std::vector<int> cand_inst = {2, 3, 4, 0, 1, 6};
    std::vector<int> cand_cell = {3, 5, 1, 1, 2, 1};
    auto rep = eng.evaluateRankedCandidates(cand_inst, cand_cell, pol);
    CHECK(rep.accepted_count > 0);
    assertExactRatParity(eng, "after_seq_evalRanked");
    std::cout << "  Seq evaluateRankedCandidates: acc=" << rep.accepted_count
              << " rej=" << rep.rejected_loss_count
              << " final_wns=" << rep.final_wns_ps << "\n";
  }

  // 5. Reset cells via syncState and test seq (1 thread) vs parallel (4 threads) exact equivalence + tail_rejected!
  eng.syncState(cells, &cfg.rc_forest.wire_cap, &cfg.rc_forest.incoming_resistance);
  assertExactRatParity(eng, "after_reset_before_parallel");
  {
    std::vector<int> cand_inst;
    std::vector<int> cand_cell;
    // Pad with 16+ candidates (mix of upsizes and trailing rejected downsizes).
    for (int r = 0; r < 3; ++r) {
      cand_inst.insert(cand_inst.end(), {1, 2, 3, 4, 0, 6});
      cand_cell.insert(cand_cell.end(), {2, 3, 5, 1, 1, 1});
    }
    // Append trailing rejected downsizes so tail_rejected_loss_instance_ids is non-empty!
    cand_inst.push_back(2); cand_cell.push_back(2);
    cand_inst.push_back(3); cand_cell.push_back(4);

    // Clone via fresh engine synced to same state for num_threads=1 vs num_threads=4 comparison.
    IncrementalSizingEngine eng_seq(cfg);
    eng_seq.syncState(cells, &cfg.rc_forest.wire_cap, &cfg.rc_forest.incoming_resistance);
    auto pol_seq = buildPolicy(1);
    auto pol_par = buildPolicy(4);
    auto rep_seq = eng_seq.evaluateRankedCandidates(cand_inst, cand_cell, pol_seq);
    auto rep_par = eng.evaluateRankedCandidates(cand_inst, cand_cell, pol_par);
    CHECK(rep_par.accepted_count > 0);
    CHECK(rep_seq.accepted_instance_ids == rep_par.accepted_instance_ids);
    CHECK(rep_seq.accepted_cell_ids == rep_par.accepted_cell_ids);
    CHECK(rep_seq.tail_rejected_loss_instance_ids == rep_par.tail_rejected_loss_instance_ids);
    CHECK(!rep_par.tail_rejected_loss_instance_ids.empty());
    CHECK(std::abs(rep_seq.final_wns_ps - rep_par.final_wns_ps) < 1e-11);
    CHECK(std::abs(rep_seq.final_tns_ps - rep_par.final_tns_ps) < 1e-11);
    assertExactRatParity(eng_seq, "after_seq_eq_check");
    assertExactRatParity(eng, "after_parallel_evalRanked");
    std::cout << "  Seq==Par evaluateRankedCandidates: acc=" << rep_par.accepted_count
              << " rej=" << rep_par.rejected_loss_count
              << " tail_rej=" << rep_par.tail_rejected_loss_instance_ids.size()
              << " final_wns=" << rep_par.final_wns_ps << "\n";
  }

  // 5b. Adversarial test: downstream slew backfire trap on reconvergent failing branch!
  //     Construct a diamond where Branch A (G1 -> G3) is shadowed by Branch B (G2 -> G3) so delta_loss == 0,
  //     and G1 has a trap target cell whose input cap is tiny (so G1 output arrives EARLIER by ~5 ps),
  //     but output slew is huge (so downstream G3 edge delay increases by ~30 ps -> net slack WORSENS!).
  //     Both seq and parallel tie-breakers MUST reject the trap!
  {
    auto trap_cfg = buildDiamondConfig(sparse_mode);
    // Add cell 7 = INV_TRAP (same pin layout as INV_X1=cell 2 / INV_X4=cell 3):
    //   input pin cap = 0.0005 (tiny -> net1 RC & G0 delay drop -> G1 out arrives earlier!),
    //   delay = same as INV_X4 (fast cell delay -> G1 out arrives earlier!),
    //   slew = 200.0 ps (huge output slew -> G3's input slew jumps -> G3 delay worsens by +25 ps!).
    const int trap_cell = trap_cfg.num_cells;  // 7
    trap_cfg.num_cells += 1;
    // Append 1 libarc (copy of INV_X4 arc=cell 3) with new LUT row at end of luts[0..3].
    const int new_lut_row = trap_cfg.luts[0].rows;
    auto append_lut_row = [&](IncrementalSizingEngine::LutConfig& lut, double v00, double v01, double v10, double v11) {
      lut.rows += 1;
      lut.values.insert(lut.values.end(), {v00, v01, v10, v11});
      lut.transitions.insert(lut.transitions.end(), {10.0, 200.0});
      lut.capacitances.insert(lut.capacitances.end(), {0.001, 0.1});
      lut.transition_dims.push_back(2);
      lut.capacitance_dims.push_back(2);
    };
    // Delay LUTs for INV_TRAP: ~5 ps faster than INV_X4 (cell 3 has base 20/18 ps) -> G1 output arrives ~5 ps earlier!
    append_lut_row(trap_cfg.luts[0], 15.0, 17.0, 20.0, 22.0);
    append_lut_row(trap_cfg.luts[1], 13.0, 15.0, 18.0, 20.0);
    // Slew LUTs: terrible output slew (200.0 ps) to poison downstream G3's inA->out delay!
    append_lut_row(trap_cfg.luts[2], 200.0, 200.0, 200.0, 200.0);
    append_lut_row(trap_cfg.luts[3], 200.0, 200.0, 200.0, 200.0);
    // Make G3's inA->out arc (arc 4) delay jump by +12 ps at high slew (strictly > G1's ~5 ps arrival speedup
    // so true post-move slack degrades by ~7 ps, yet strictly < Branch B's ~28 ps shadow so delta_loss == 0.0!),
    // and flatten G3's inA->out output slew so G4 is completely unaffected.
    {
      const int64_t a_inA = trap_cfg.cell_id_2_arc_id_start[4];  // arc 4 = XOR_X1 inA->out
      for (int t = 0; t < 2; ++t) {
        trap_cfg.luts[t].values[a_inA * 4 + 2] = trap_cfg.luts[t].values[a_inA * 4 + 0] + 20.0;
        trap_cfg.luts[t].values[a_inA * 4 + 3] = trap_cfg.luts[t].values[a_inA * 4 + 1] + 20.0;
      }
      for (int t = 2; t < 4; ++t) {
        trap_cfg.luts[t].values[a_inA * 4 + 2] = trap_cfg.luts[t].values[a_inA * 4 + 0];
        trap_cfg.luts[t].values[a_inA * 4 + 3] = trap_cfg.luts[t].values[a_inA * 4 + 1];
      }
    }
    // Tighten EP0 RAT by -15 ps so BOTH Branch B (-43 ps) AND shadowed Branch A (-14 ps) are failing!
    if (sparse_mode) {
      for (std::size_t r = 0; r < trap_cfg.sparse.check_index.size(); ++r) {
        if (trap_cfg.sparse.check_index[r][0] == 12) trap_cfg.sparse.check_values[r][0] -= 15.0;
      }
    } else {
      trap_cfg.endpoint_rRAT[0] -= 15.0;
      trap_cfg.endpoint_fRAT[0] -= 15.0;
    }
    // Append cell 7's arc metadata (exact copy of INV_X1 signature; LUT row = arc index 9!).
    const int64_t inv_arc = trap_cfg.cell_id_2_arc_id_start[2];
    auto arc_info = trap_cfg.flat_libarc_info[inv_arc];
    trap_cfg.flat_libarc_info.push_back(arc_info);
    if (!trap_cfg.flat_libarc_check_types.empty()) {
      trap_cfg.flat_libarc_check_types.push_back(trap_cfg.flat_libarc_check_types[inv_arc]);
    }
    if (!trap_cfg.lib_arc_pin_offsets.empty()) {
      trap_cfg.lib_arc_pin_offsets.push_back(trap_cfg.lib_arc_pin_offsets[inv_arc]);
    }
    trap_cfg.cell_id_2_arc_id_start.push_back(static_cast<int64_t>(trap_cfg.flat_libarc_info.size()));
    // Same input cap as INV_X4 (0.012) so net 1 & Branch B are 100% invariant (delta_loss == 0.0 exactly!).
    trap_cfg.flat_lib_pin_cap.insert(trap_cfg.flat_lib_pin_cap.end(), {0.012, 0.0});
    trap_cfg.flat_lib_pin_rcap.insert(trap_cfg.flat_lib_pin_rcap.end(), {0.012, 0.0});
    trap_cfg.flat_lib_pin_fcap.insert(trap_cfg.flat_lib_pin_fcap.end(), {0.012, 0.0});
    trap_cfg.flat_lib_pin_slew_limit.insert(trap_cfg.flat_lib_pin_slew_limit.end(), {1000.0, 1000.0});
    trap_cfg.flat_lib_pin_cap_limit.insert(trap_cfg.flat_lib_pin_cap_limit.end(), {10.0, 10.0});
    trap_cfg.cell_id_2_libpin_id_start.push_back(static_cast<int64_t>(trap_cfg.flat_lib_pin_cap.size()));
    // Also pad check LUTs to match rows=10 just in case.
    append_lut_row(trap_cfg.luts[4], 0.0, 0.0, 0.0, 0.0);
    append_lut_row(trap_cfg.luts[5], 0.0, 0.0, 0.0, 0.0);

    // Sync to G1=INV_X4 (cell 3, faster), G2=INV_X1 (cell 2, slower -> Branch B dominates G3!).
    IncrementalSizingEngine trap_eng_seq(trap_cfg);
    trap_eng_seq.syncState({0, 3, 2, 4, 0, 6, 0, 6});
    IncrementalSizingEngine trap_eng_par(trap_cfg);
    trap_eng_par.syncState({0, 3, 2, 4, 0, 6, 0, 6});
    // Verify G1 output pin (pin 4) is indeed failing BEFORE the move!
    CHECK(trap_eng_seq.pinSlack(4) < -1.0);

    auto make_trap_pol = [&](int nt) {
      auto p = buildPolicy(nt);
      p.cell_width.push_back(1.0);
      p.cell_height.push_back(1.0);
      p.cell_leakage.push_back(0.0);
      p.slew_weight = 0.0;  // isolate timing tie-breaker from DRV slew penalty
      return p;
    };
    std::vector<int> trap_insts(16, 1);
    std::vector<int> trap_cells(16, trap_cell);
    // Confirm via probeSingleCandidates that delta_loss is strictly 0.0 (fully shadowed by Branch B!)
    // AND G1 is failing -> ONLY our 2-hop post-move RAT check rejects this downstream slew-backfire trap!
    auto probes = trap_eng_seq.probeSingleCandidates({1}, {trap_cell}, make_trap_pol(1));
    CHECK(probes.size() == 1 && probes[0].valid && std::abs(probes[0].delta_loss) < 1e-12 && !probes[0].accepted);
    auto r_seq = trap_eng_seq.evaluateRankedCandidates({1}, {trap_cell}, make_trap_pol(1));
    auto r_par = trap_eng_par.evaluateRankedCandidates(trap_insts, trap_cells, make_trap_pol(4));
    std::cout << "  Downstream slew-backfire trap test: probe_dloss=" << probes[0].delta_loss
              << " seq_acc=" << r_seq.accepted_count
              << " par_acc=" << r_par.accepted_count << " (expected 0/0)\n";
    CHECK(r_seq.accepted_count == 0);
    CHECK(r_par.accepted_count == 0);
  }

  // 5c. Parallel buffering ReadOnly workspace test (verifies total_edges_ capacity fix!).
  {
    IncrementalSizingEngine buf_eng(cfg);
    auto pol_buf = buildPolicy(4);
    std::vector<IncrementalSizingEngine::BufferActionSpec> bspecs;
    // Build 16 buffer candidates on net 1 (fanout net) to exercise parallel ReadOnly buffer wave.
    for (int i = 0; i < 16; ++i) {
      IncrementalSizingEngine::BufferActionSpec sp;
      sp.net_id = 1;
      sp.parent_vertex = 2;
      sp.child_vertices = {3};
      sp.split_ratio = 0.5;
      sp.target_cell_id = (i % 2 == 0) ? 1 : 0;  // BUF_X4 or BUF_X1
      bspecs.push_back(sp);
    }
    auto brep = buf_eng.evaluateRankedBufferCandidates(bspecs, pol_buf);
    assertExactRatParity(buf_eng, "after_parallel_buffering");
    std::cout << "  Parallel buffering test: eval=" << brep.evaluated_count
              << " acc=" << brep.accepted_count << " rej=" << brep.rejected_loss_count << "\n";
  }

  // 6. Test partial-level RAT propagation (findRequireds(min_level)) + OpenSTA-aligned tolerances + decoupled dcalc stats!
  {
    IncrementalSizingEngine::EarlyStopConfig tol_cfg;
    tol_cfg.relative_arc_delay_tolerance = 1.0e-4;
    tol_cfg.absolute_arc_delay_eps_ps = 1.0e-4;
    tol_cfg.relative_slew_tolerance = 1.0e-4;
    tol_cfg.absolute_slew_eps_ps = 1.0e-3;
    tol_cfg.relative_arrival_tolerance = 1.0e-6;
    tol_cfg.absolute_arrival_eps_ps = 1.0e-4;
    tol_cfg.enable_rat_slack_pruning = true;
    tol_cfg.accept_zero_loss_failing_pin_speedup = true;
    eng.setEarlyStopConfig(tol_cfg);
    eng.resetPropagationStats();

    auto wc_pert = cfg.rc_forest.wire_cap;
    auto ir_pert = cfg.rc_forest.incoming_resistance;
    ir_pert[1] += 20.0;
    eng.syncState(cells, &wc_pert, &ir_pert);

    // Partial-level RAT update stopping at level 4 first, then draining to level 0.
    std::vector<int> hi_chg, lo_chg;
    eng.updateRequiredsIncremental(&hi_chg, /*min_level_unit=*/4);
    eng.updateRequiredsIncremental(&lo_chg, /*min_level_unit=*/0);
    const auto ver_tol = eng.verifyRequiredsAgainstFull();
    const auto ps_tol = eng.propagationStats();
    std::cout << "  OpenSTA-aligned test: dcalc=" << ps_tol.dcalc_state_recomputes
              << " arr_only=" << ps_tol.arr_only_state_recomputes
              << " max_arr_err=" << ver_tol.max_state_arr_abs_err_ps
              << " max_slew_err=" << ver_tol.max_pin_slew_abs_err_ps
              << " max_rr_err=" << ver_tol.max_state_rr_abs_err_ps
              << " max_pin_slack_err=" << ver_tol.max_pin_slack_abs_err_ps << " ps\n";
    CHECK(ver_tol.max_state_arr_abs_err_ps < 0.01);
    CHECK(ver_tol.max_pin_slew_abs_err_ps < 0.01);
    CHECK(ver_tol.max_state_rr_abs_err_ps < 0.01);
    CHECK(ver_tol.max_pin_slack_abs_err_ps < 0.01);
  }
}

}  // namespace

int main()
{
  // Clear any env overrides so test controls exact vs tol explicitly.
  unsetenv("ECC_PLACEOPT_INC_EXACT");
  unsetenv("ECC_PLACEOPT_INC_REL_TOL");
  unsetenv("ECC_PLACEOPT_INC_ARR_ABS_PS");
  unsetenv("ECC_PLACEOPT_INC_SLEW_REL_TOL");
  unsetenv("ECC_PLACEOPT_INC_SLEW_ABS_PS");
  unsetenv("ECC_PLACEOPT_INC_RC_REL_TOL");

  testMode(/*sparse_mode=*/true);
  testMode(/*sparse_mode=*/false);
  std::cout << "\nALL INCREMENTAL RAT & EARLY-STOP PARITY TESTS PASSED!\n";
  return 0;
}
