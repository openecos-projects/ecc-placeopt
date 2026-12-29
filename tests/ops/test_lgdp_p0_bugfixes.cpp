#include <ecc_placeopt/basic_place.h>
#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/legalizer.h>
#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/detailed_place/detailed_place_op.h>
#include <ecc_placeopt/ops/greedy_legalize/greedy_legalize.h>
#include <ecc_placeopt/ops/legality_check/legality_check.h>

#include "PlaceDB.h"
#include "PlaceoptSession.h"

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace ecc_placeopt;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("test_lgdp_p0_bugfixes FAIL: " + msg);
  }
}

void write_text(const fs::path& path, const std::string& content) {
  std::ofstream out(path);
  check(static_cast<bool>(out), "cannot write " + path.string());
  out << content;
}

bool boxes_overlap(double axl, double ayl, double axh, double ayh,
                   double bxl, double byl, double bxh, double byh,
                   double eps = 1e-4) {
  return (axl < bxh - eps) && (axh > bxl + eps) && (ayl < byh - eps) && (ayh > byl + eps);
}

ops::DetailedPlaceArgs make_dp_args(
    int64_t num_movable_nodes,
    int64_t num_fixed_nodes,
    const std::vector<float>& node_size_x,
    const std::vector<float>& node_size_y,
    const std::vector<std::vector<int32_t>>& nets,
    const std::vector<int32_t>& pin2node,
    const std::vector<float>& pin_offset_x,
    const std::vector<float>& pin_offset_y,
    double xl, double yl, double xh, double yh,
    double site_width, double row_height,
    int64_t num_bins_x, int64_t num_bins_y) {
  const int64_t num_nodes = num_movable_nodes + num_fixed_nodes;
  const int64_t num_pins = static_cast<int64_t>(pin2node.size());
  const int64_t num_nets = static_cast<int64_t>(nets.size());

  std::vector<int32_t> flat_net2pin;
  std::vector<int32_t> flat_net2pin_start = {0};
  std::vector<int32_t> pin2net(num_pins, 0);
  for (int32_t nid = 0; nid < num_nets; ++nid) {
    for (int32_t pid : nets[nid]) {
      flat_net2pin.push_back(pid);
      pin2net[pid] = nid;
    }
    flat_net2pin_start.push_back(static_cast<int32_t>(flat_net2pin.size()));
  }

  std::vector<std::vector<int32_t>> node_pins(num_nodes);
  for (int32_t pid = 0; pid < num_pins; ++pid) {
    node_pins[pin2node[pid]].push_back(pid);
  }
  std::vector<int32_t> flat_node2pin;
  std::vector<int32_t> flat_node2pin_start = {0};
  for (int32_t u = 0; u < num_nodes; ++u) {
    for (int32_t pid : node_pins[u]) flat_node2pin.push_back(pid);
    flat_node2pin_start.push_back(static_cast<int32_t>(flat_node2pin.size()));
  }

  std::vector<uint8_t> net_mask(num_nets, 1);

  ops::DetailedPlaceArgs args;
  args.node_size_x = torch::tensor(node_size_x, torch::kFloat32);
  args.node_size_y = torch::tensor(node_size_y, torch::kFloat32);
  args.flat_region_boxes = torch::empty({0}, torch::kFloat32);
  args.flat_region_boxes_start = torch::tensor({0}, torch::kInt32);
  args.node2fence_region_map = torch::full({num_nodes}, std::numeric_limits<int32_t>::max(), torch::kInt32);
  args.flat_net2pin_map = torch::tensor(flat_net2pin, torch::kInt32);
  args.flat_net2pin_start_map = torch::tensor(flat_net2pin_start, torch::kInt32);
  args.pin2net_map = torch::tensor(pin2net, torch::kInt32);
  args.flat_node2pin_map = torch::tensor(flat_node2pin, torch::kInt32);
  args.flat_node2pin_start_map = torch::tensor(flat_node2pin_start, torch::kInt32);
  args.pin2node_map = torch::tensor(pin2node, torch::kInt32);
  args.pin_offset_x = torch::tensor(pin_offset_x, torch::kFloat32);
  args.pin_offset_y = torch::tensor(pin_offset_y, torch::kFloat32);
  args.net_mask = torch::tensor(net_mask, torch::kUInt8);
  args.xl = xl;
  args.yl = yl;
  args.xh = xh;
  args.yh = yh;
  args.site_width = site_width;
  args.row_height = row_height;
  args.num_bins_x = num_bins_x;
  args.num_bins_y = num_bins_y;
  args.num_movable_nodes = num_movable_nodes;
  args.num_terminal_NIs = 0;
  args.num_filler_nodes = 0;
  return args;
}

double compute_hpwl(const torch::Tensor& pos,
                    int64_t num_nodes,
                    const std::vector<std::vector<int32_t>>& nets,
                    const std::vector<int32_t>& pin2node,
                    const std::vector<float>& pin_offset_x,
                    const std::vector<float>& pin_offset_y) {
  auto cpu_pos = pos.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  const double* p = cpu_pos.data_ptr<double>();
  double total = 0.0;
  for (const auto& net : nets) {
    if (net.size() < 2) continue;
    double min_x = 1e30, max_x = -1e30, min_y = 1e30, max_y = -1e30;
    for (int32_t pid : net) {
      const int32_t u = pin2node[pid];
      const double px = p[u] + pin_offset_x[pid];
      const double py = p[num_nodes + u] + pin_offset_y[pid];
      min_x = std::min(min_x, px);
      max_x = std::max(max_x, px);
      min_y = std::min(min_y, py);
      max_y = std::max(max_y, py);
    }
    total += (max_x - min_x) + (max_y - min_y);
  }
  return total;
}

// ============================================================================
// P0-1: GreedyLegalize infinite loop + OOM on sub-site obstacle sliver
// ============================================================================
void test_p0_1_greedy_legalize_subsite_sliver() {
  std::cout << "[P0-1] Running GreedyLegalize sub-site obstacle sliver regression...\n";
  // Domain [0, 20] x [0, 4], site_width = 1, row_height = 2 (2 rows).
  // 4 movable cells (ids 0..3) and 5 fixed obstacles (ids 4..8):
  //   4: [5.2, 5.7] x [0, 2]  -> interior sub-site sliver inside site 5 (previously hung/OOMed!)
  //   5: [0.2, 0.7] x [0, 2]  -> left-edge sub-site sliver inside site 0
  //   6: [19.2, 19.7] x [0, 2] -> right-edge sub-site sliver inside site 19
  //   7: [9.0, 10.0] x [0, 2] and 8: [11.0, 12.0] x [0, 2] flanking sliver 9: [10.2, 10.7] x [0, 2]
  //      (1-site blank split where BOTH left and right halves are empty -> must erase cleanly).
  const int64_t nm = 4;
  const int64_t nf = 6;
  const int64_t nn = nm + nf;

  std::vector<float> x = {
      5.0f, 0.0f, 10.0f, 18.0f,                    // movable targets right on top of slivers
      5.2f, 0.2f, 19.2f, 9.0f, 11.0f, 10.2f        // fixed obstacles / slivers
  };
  std::vector<float> y = {
      0.0f, 0.0f, 0.0f, 0.0f,
      0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
  };
  std::vector<float> w = {
      2.0f, 2.0f, 2.0f, 2.0f,
      0.5f, 0.5f, 0.5f, 1.0f, 1.0f, 0.5f
  };
  std::vector<float> h(nn, 2.0f);

  std::vector<float> pos_vec;
  pos_vec.insert(pos_vec.end(), x.begin(), x.end());
  pos_vec.insert(pos_vec.end(), y.begin(), y.end());
  torch::Tensor init_pos = torch::tensor(pos_vec, torch::kFloat32);
  torch::Tensor pos = init_pos.clone();

  ops::GreedyLegalize gl(
      torch::tensor(w, torch::kFloat32),
      torch::tensor(h, torch::kFloat32),
      torch::ones({nn}, torch::kFloat32),
      torch::empty({0}, torch::kFloat32),
      torch::tensor({0}, torch::kInt32),
      torch::full({nn}, std::numeric_limits<int32_t>::max(), torch::kInt32),
      /*xl=*/0.0, /*yl=*/0.0, /*xh=*/20.0, /*yh=*/4.0,
      /*site_width=*/1.0, /*row_height=*/2.0,
      /*num_bins_x=*/1, /*num_bins_y=*/1,
      /*num_movable_nodes=*/nm, /*num_terminal_NIs=*/0, /*num_filler_nodes=*/0);

  torch::Tensor out = gl(init_pos, pos);
  auto out_cpu = out.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  const double* p = out_cpu.data_ptr<double>();

  // Verify every movable cell is site/row aligned, in-bounds, and overlaps zero fixed/movable cells.
  for (int64_t i = 0; i < nm; ++i) {
    const double xi = p[i];
    const double yi = p[nn + i];
    check(xi >= -1e-4 && xi + w[i] <= 20.0 + 1e-4, "P0-1 cell out of x bounds");
    check(yi >= -1e-4 && yi + h[i] <= 4.0 + 1e-4, "P0-1 cell out of y bounds");
    check(std::abs(xi - std::round(xi)) < 1e-3, "P0-1 cell not site-aligned");
    check(std::abs(yi / 2.0 - std::round(yi / 2.0)) < 1e-3, "P0-1 cell not row-aligned");
    for (int64_t j = 0; j < nn; ++j) {
      if (i == j) continue;
      check(!boxes_overlap(xi, yi, xi + w[i], yi + h[i],
                           p[j], p[nn + j], p[j] + w[j], p[nn + j] + h[j]),
            "P0-1 movable cell " + std::to_string(i) + " overlaps node " + std::to_string(j));
    }
  }

  FloorplanInfo fp;
  fp.xl = 0.0;
  fp.yl = 0.0;
  fp.xh = 20.0;
  fp.yh = 4.0;
  fp.site_width = 1.0;
  fp.row_height = 2.0;
  fp.scale_factor = 1.0;
  ops::LegalityCheck lc(
      torch::tensor(w, torch::kFloat32),
      torch::tensor(h, torch::kFloat32),
      torch::empty({0}, torch::kFloat32),
      torch::tensor({0}, torch::kInt32),
      torch::full({nn}, std::numeric_limits<int32_t>::max(), torch::kInt32),
      fp, /*num_terminals=*/nf, /*num_movable_nodes=*/nm);
  check(lc(out), "P0-1 LegalityCheck must pass after GreedyLegalize on sub-site slivers");
  std::cout << "[P0-1] PASS\n";
}

// ============================================================================
// P0-2: ISM SIGFPE on 0/1 valid independent sets + off-by-one dropped set
// ============================================================================
void test_p0_2_ism_zero_and_single_set() {
  std::cout << "[P0-2] Running ISM 0-set, small-set, and 1-set regression...\n";

  // Subcase A: 0 movable nodes (0 independent sets -> previously SIGFPE).
  {
    auto args = make_dp_args(
        /*nm=*/0, /*nf=*/1,
        /*w=*/{2.0f}, /*h=*/{2.0f},
        /*nets=*/{}, /*pin2node=*/{}, /*pox=*/{}, /*poy=*/{},
        /*xl=*/0.0, /*yl=*/0.0, /*xh=*/20.0, /*yh=*/4.0,
        /*sw=*/1.0, /*rh=*/2.0, /*bx=*/2, /*by=*/2);
    torch::Tensor pos = torch::tensor({4.0f, 0.0f}, torch::kFloat32);
    ops::IndependentSetMatching ism(args, /*batch_size=*/4, /*set_size=*/4, /*max_iters=*/2, "concurrent");
    torch::Tensor out = ism(pos);
    check(out.numel() == 2, "P0-2A 0-movable ISM returned cleanly");
  }

  // Subcase B: 2 movable cells (< 3 -> 0 surviving sets after filtering -> previously stale count / SIGFPE).
  {
    // 2 movable cells (ids 0, 1), 2 fixed anchors (ids 2, 3).
    std::vector<float> w = {2.0f, 2.0f, 1.0f, 1.0f};
    std::vector<float> h = {2.0f, 2.0f, 2.0f, 2.0f};
    std::vector<int32_t> pin2node = {0, 2, 1, 3};
    std::vector<float> pox = {1.0f, 0.5f, 1.0f, 0.5f};
    std::vector<float> poy = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<std::vector<int32_t>> nets = {{0, 1}, {2, 3}};
    auto args = make_dp_args(
        /*nm=*/2, /*nf=*/2, w, h, nets, pin2node, pox, poy,
        /*xl=*/0.0, /*yl=*/0.0, /*xh=*/20.0, /*yh=*/4.0,
        /*sw=*/1.0, /*rh=*/2.0, /*bx=*/2, /*by=*/2);
    torch::Tensor pos = torch::tensor(
        {2.0f, 14.0f, 0.0f, 19.0f,
         0.0f,  0.0f, 2.0f,  2.0f},
        torch::kFloat32);
    ops::IndependentSetMatching ism(args, /*batch_size=*/4, /*set_size=*/4, /*max_iters=*/2, "concurrent");
    torch::Tensor out = ism(pos);
    check(out.numel() == 8, "P0-2B 2-movable (0 valid sets) ISM returned cleanly");
  }

  // Subcase C & D: EXACTLY 1 valid independent set of 3 cells (M == 1), tested at both
  // small bin count (1x1) and normal bin count (16x16).
  // Previously: num_independent_sets = i = 0 -> SIGFPE AND the sole set was dropped!
  // After fix: num_independent_sets = 1 -> no SIGFPE, AND ISM swaps u0 <-> u2 to cut HPWL!
  for (int64_t nbins : {int64_t{1}, int64_t{16}}) {
    // Place all 3 movable cells inside bin (0,0) even for 16x16 bins:
    // Domain [0, 320] x [0, 32] -> bin size 20 x 2, so Row 0 [0, 20] lies inside bin (0, 0).
    // Movable u0, u1, u2 (ids 0, 1, 2) on row 0 at x = 16, 8, 0 (width 2, height 2).
    // Fixed anchors f0, f1, f2 (ids 3, 4, 5) on row 1 at x = 0, 8, 16 (width 2, height 2).
    // Nets: (u0, f0), (u1, f1), (u2, f2). No shared nets -> all 3 movable cells are mutually independent!
    std::vector<float> w = {2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f};
    std::vector<float> h = {2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f};
    std::vector<int32_t> pin2node = {0, 3, 1, 4, 2, 5};
    std::vector<float> pox(6, 1.0f);
    std::vector<float> poy(6, 1.0f);
    std::vector<std::vector<int32_t>> nets = {{0, 1}, {2, 3}, {4, 5}};
    auto args = make_dp_args(
        /*nm=*/3, /*nf=*/3, w, h, nets, pin2node, pox, poy,
        /*xl=*/0.0, /*yl=*/0.0, /*xh=*/320.0, /*yh=*/32.0,
        /*sw=*/1.0, /*rh=*/2.0, /*bx=*/nbins, /*by=*/nbins);
    torch::Tensor pos = torch::tensor(
        {16.0f, 8.0f,  0.0f, 0.0f, 8.0f, 16.0f,
          0.0f, 0.0f,  0.0f, 2.0f, 2.0f,  2.0f},
        torch::kFloat32);
    const double hpwl_before = compute_hpwl(pos, 6, nets, pin2node, pox, poy);
    ops::IndependentSetMatching ism(args, /*batch_size=*/4, /*set_size=*/4, /*max_iters=*/2, "concurrent");
    torch::Tensor out = ism(pos);
    const double hpwl_after = compute_hpwl(out, 6, nets, pin2node, pox, poy);
    check(hpwl_after < hpwl_before - 10.0,
          "P0-2C/D (nbins=" + std::to_string(nbins)
          + ") single valid set (M==1) must be solved and reduce HPWL (before="
          + std::to_string(hpwl_before) + ", after=" + std::to_string(hpwl_after) + ")");
  }

  std::cout << "[P0-2] PASS\n";
}

// ============================================================================
// P0-3: Nested/overlapping fixed macros in LegalityCheck & DP row2node maps
// ============================================================================
void test_p0_3_nested_fixed_macros_dp_and_legality() {
  std::cout << "[P0-3] Running nested/overlapping fixed-macro LegalityCheck & DP regression...\n";

  // Row 0: [0, 100] x [0, 2], Row 1: [0, 100] x [2, 4].
  // Fixed cells on Row 0 (ordered specifically to trigger BOTH bugs):
  //   F_same_xl (lower id!): [20, 26]  (same left edge as F_macro, narrower, lower node_id!)
  //   F_macro   (higher id): [20, 70]  (giant fixed macro)
  //   F_nest1:               [24, 30]  (nested inside F_macro)
  //   F_nest2:               [45, 50]  (2nd nested inside F_macro -> previously survived and hid [50, 70]!)
  //   F_partial:             [60, 80]  (partially overlaps F_macro, extends blocked union to [20, 80])
  //   F_pull:                [54, 56] on Row 1 (attracts movable cells toward x=55 inside the old false gap!)
  const double blocked_xl = 20.0;
  const double blocked_xh = 80.0;

  // Part 3a: LegalityCheck must catch overlaps inside [20, 80] in every nested configuration.
  {
    FloorplanInfo fp;
    fp.xl = 0.0;
    fp.yl = 0.0;
    fp.xh = 100.0;
    fp.yh = 4.0;
    fp.site_width = 1.0;
    fp.row_height = 2.0;
    fp.scale_factor = 1.0;

    // 2 movable cells (0, 1) + 5 fixed cells on Row 0 (2..6).
    const int64_t nm = 2;
    const int64_t nf = 5;
    const int64_t nn = nm + nf;
    std::vector<float> w = {2.0f, 2.0f, 6.0f, 50.0f, 6.0f, 5.0f, 20.0f};
    std::vector<float> h(nn, 2.0f);
    ops::LegalityCheck lc(
        torch::tensor(w, torch::kFloat32),
        torch::tensor(h, torch::kFloat32),
        torch::empty({0}, torch::kFloat32),
        torch::tensor({0}, torch::kInt32),
        torch::full({nn}, std::numeric_limits<int32_t>::max(), torch::kInt32),
        fp, /*num_terminals=*/nf, /*num_movable_nodes=*/nm);

    auto run_lc = [&](float m0_x, float m1_x) -> bool {
      torch::Tensor pos = torch::tensor(
          {m0_x, m1_x, 20.0f, 20.0f, 24.0f, 45.0f, 60.0f,
           0.0f, 0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f},
          torch::kFloat32);
      return lc(pos);
    };

    // Case 1: m1 sits at [52, 54] (inside F_macro [20,70], past F_nest2 [45,50]).
    check(!run_lc(4.0f, 52.0f), "P0-3a LegalityCheck must reject movable cell inside F_macro after nested F_nest2");
    // Case 2: m1 sits at [72, 74] (inside F_partial [60,80], past F_macro [20,70]).
    check(!run_lc(4.0f, 72.0f), "P0-3a LegalityCheck must reject movable cell inside partially overlapping F_partial");
    // Case 3: Both movable cells straddle nested boxes inside F_macro ([22,24] and [52,54]).
    check(!run_lc(22.0f, 52.0f), "P0-3a LegalityCheck must reject interleaved movable cells inside F_macro");
    // Case 4: Both movable cells strictly outside [20, 80] -> legal!
    check(run_lc(4.0f, 84.0f), "P0-3a LegalityCheck must accept movable cells outside [20, 80]");
  }

  // Part 3b: GlobalSwap, KReorder, and IndependentSetMatching must NOT move cells into [20, 80].
  {
    // 6 movable cells (ids 0..5): 3 on left [4, 10, 14], 3 on right [84, 90, 94] on Row 0.
    // 6 fixed cells (ids 6..11): F_same_xl [20,26], F_macro [20,70], F_nest1 [24,30],
    //                             F_nest2 [45,50], F_partial [60,80], F_pull [54,56] on Row 1.
    const int64_t nm = 6;
    const int64_t nf = 6;
    const int64_t nn = nm + nf;
    std::vector<float> w = {
        2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f,
        6.0f, 50.0f, 6.0f, 5.0f, 20.0f, 2.0f
    };
    std::vector<float> h(nn, 2.0f);

    // Every movable cell has a 2-pin net pulling strongly toward F_pull at x=54 on Row 1!
    std::vector<int32_t> pin2node;
    std::vector<float> pox;
    std::vector<float> poy;
    std::vector<std::vector<int32_t>> nets;
    for (int32_t u = 0; u < nm; ++u) {
      int32_t p_u = static_cast<int32_t>(pin2node.size());
      pin2node.push_back(u);
      pox.push_back(1.0f);
      poy.push_back(1.0f);
      int32_t p_f = static_cast<int32_t>(pin2node.size());
      pin2node.push_back(11);  // F_pull at x=54, y=2
      pox.push_back(1.0f);
      poy.push_back(1.0f);
      nets.push_back({p_u, p_f});
    }

    auto args = make_dp_args(
        nm, nf, w, h, nets, pin2node, pox, poy,
        /*xl=*/0.0, /*yl=*/0.0, /*xh=*/100.0, /*yh=*/4.0,
        /*sw=*/1.0, /*rh=*/2.0, /*bx=*/4, /*by=*/2);

    FloorplanInfo fp;
    fp.xl = 0.0;
    fp.yl = 0.0;
    fp.xh = 100.0;
    fp.yh = 4.0;
    fp.site_width = 1.0;
    fp.row_height = 2.0;
    fp.scale_factor = 1.0;
    ops::LegalityCheck lc(
        args.node_size_x, args.node_size_y, args.flat_region_boxes,
        args.flat_region_boxes_start, args.node2fence_region_map, fp, nf, nm);

    torch::Tensor pos = torch::tensor(
        {4.0f, 10.0f, 14.0f, 84.0f, 90.0f, 94.0f, 20.0f, 20.0f, 24.0f, 45.0f, 60.0f, 54.0f,
         0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  2.0f},
        torch::kFloat32);

    auto verify_no_macro_intrusion = [&](const torch::Tensor& cur, const char* op_name) {
      check(lc(cur), std::string("P0-3b LegalityCheck failed after ") + op_name);
      auto c = cur.detach().to(torch::kCPU, torch::kFloat64).contiguous();
      const double* p = c.data_ptr<double>();
      for (int64_t u = 0; u < nm; ++u) {
        const double ux = p[u];
        const double uy = p[nn + u];
        if (uy < 2.0 - 1e-4) {
          check(!boxes_overlap(ux, uy, ux + w[u], uy + h[u], blocked_xl, 0.0, blocked_xh, 2.0),
                std::string("P0-3b ") + op_name + " placed movable cell " + std::to_string(u)
                    + " at x=" + std::to_string(ux) + " inside blocked macro union [20, 80]");
        }
      }
    };

    verify_no_macro_intrusion(pos, "initial");

    ops::GlobalSwap gs(args, /*batch_size=*/64, /*max_iters=*/4, "concurrent");
    pos = gs(pos);
    verify_no_macro_intrusion(pos, "GlobalSwap");

    ops::KReorder kr(args, /*K=*/4, /*max_iters=*/4);
    pos = kr(pos);
    verify_no_macro_intrusion(pos, "KReorder");

    ops::IndependentSetMatching ism(args, /*batch_size=*/16, /*set_size=*/6, /*max_iters=*/4, "concurrent");
    pos = ism(pos);
    verify_no_macro_intrusion(pos, "IndependentSetMatching");
  }

  std::cout << "[P0-3] PASS\n";
}

// ============================================================================
// P0-4: Large-die (> 2^24 DBU) lossless double writeback & N/FS row parity
// ============================================================================
void test_p0_4_large_die_double_writeback_and_row_orient() {
  std::cout << "[P0-4] Running large-die (> 25M / > 34M DBU) double writeback & N/FS parity regression...\n";

  const fs::path tmp = fs::temp_directory_path() / ("test_lgdp_p0_4_" + std::to_string(::getpid()));
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp, ec);

  struct Cleanup {
    fs::path dir;
    ~Cleanup() {
      ecc_placeopt_native::resetData();
      std::error_code e;
      fs::remove_all(dir, e);
    }
  } cleanup{tmp};

  const fs::path tech_lef = tmp / "tech.lef";
  const fs::path cell_lef = tmp / "cells.lef";
  const fs::path def_path = tmp / "large_die.def";
  const fs::path out_def = tmp / "large_die_out.def";
  const fs::path db_json = tmp / "db.json";

  // Non-power-of-2 site_width (190 DBU) and row_height (1400 DBU):
  // 1400 / 190 = 7.368421... (repeating binary fraction) so float32 rounding would drift!
  write_text(tech_lef, R"(VERSION 5.8 ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
LAYER M1
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 0.19 ;
  WIDTH 0.09 ;
END M1
SITE core
  CLASS CORE ;
  SIZE 0.19 BY 1.4 ;
END core
END LIBRARY
)");

  write_text(cell_lef, R"(VERSION 5.8 ;
MACRO BUF_X1
  CLASS CORE ;
  SIZE 0.38 BY 1.4 ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    PORT LAYER M1 ; RECT 0.05 0.2 0.15 0.4 ; END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    PORT LAYER M1 ; RECT 0.25 1.0 0.35 1.2 ; END
  END Y
END BUF_X1
END LIBRARY
)");

  // Odd coordinates > 34,000,000 DBU (> 2^25, where float32 ULP == 4 DBU!).
  // 34321511 and 34450255 cannot be represented in float32 (round to 34321512 and 34450256).
  // In float32 writeback, 34450256 > 34450255 caused iDB lower_bound to jump to ROW_1 (FS) -> rail short!
  constexpr int64_t kOriginX = 34321511;
  constexpr int64_t kOriginY = 34450255;
  constexpr int64_t kSiteW = 190;
  constexpr int64_t kRowH = 1400;
  constexpr int64_t kNumSites = 200;
  constexpr int64_t kNumRows = 6;

  {
    std::ofstream d(def_path);
    d << "VERSION 5.8 ;\n"
      << "DESIGN large_die_p0_4 ;\n"
      << "UNITS DISTANCE MICRONS 1000 ;\n"
      << "DIEAREA ( " << kOriginX << " " << kOriginY << " ) ( "
      << (kOriginX + kNumSites * kSiteW) << " " << (kOriginY + kNumRows * kRowH) << " ) ;\n";
    for (int64_t r = 0; r < kNumRows; ++r) {
      d << "ROW ROW_" << r << " core " << kOriginX << " " << (kOriginY + r * kRowH)
        << " " << ((r % 2 == 0) ? "N" : "FS") << " DO " << kNumSites << " BY 1 STEP " << kSiteW << " 0 ;\n";
    }
    d << "COMPONENTS 7 ;\n";
    // Place 6 movable cells (initially slightly overlapping or off-row so Legalizer places them on all 6 rows)
    for (int64_t r = 0; r < kNumRows; ++r) {
      const int64_t cx = kOriginX + (10 + r * 7) * kSiteW;
      const int64_t cy = kOriginY + r * kRowH;
      d << "  - u_c" << r << " BUF_X1 + PLACED ( " << cx << " " << cy << " ) "
        << ((r % 2 == 0) ? "N" : "FS") << " ;\n";
    }
    d << "  - u_fix BUF_X1 + FIXED ( " << (kOriginX + 180 * kSiteW) << " " << kOriginY << " ) N ;\n"
      << "END COMPONENTS\n"
      << "PINS 0 ;\nEND PINS\n"
      << "NETS 0 ;\nEND NETS\n"
      << "END DESIGN\n";
  }

  write_text(db_json, "{\"INPUT\":{\"tech_lef_path\":\"" + tech_lef.string()
                          + "\",\"lef_paths\":[\"" + cell_lef.string() + "\"],\"def_path\":\""
                          + def_path.string() + "\"}}");

  check(ecc_placeopt_native::initConfig({db_json, "", ""}), "P0-4 initConfig failed");
  check(ecc_placeopt_native::initTechLef(tech_lef), "P0-4 initTechLef failed");
  check(ecc_placeopt_native::initLef({cell_lef}), "P0-4 initLef failed");
  check(ecc_placeopt_native::readDef(def_path), "P0-4 readDef failed");

  python_interface::PlaceDB rawdb = ecc_placeopt_native::buildPlaceDB({});

  PlaceOptConfig cfg = parse_placeopt_config_json(
      {{"place_io_engine", "ecc"},
       {"dtype", "float32"},
       {"with_sta", 0},
       {"global_place_flag", 0},
       {"legalize_flag", 1},
       {"detailed_place_flag", 0},
       {"enable_fillers", 0},
       {"skip_legalize_if_legal_flag", 0},
       {"num_bins_x", 16},
       {"num_bins_y", 16},
       {"target_density", 0.9}});

  MacroPlaceDB placedb;
  placedb.init_db(cfg, rawdb, nullptr);

  // Verify initial scaling preserved exact coordinates (0.0 site drift from odd >34M origin!).
  const int32_t nm = placedb.num_movable_nodes();
  check(nm == kNumRows, "P0-4 expected 6 movable cells");
  for (int32_t i = 0; i < nm; ++i) {
    const double expected_sx = static_cast<double>(rawdb.node_x[i] - kOriginX) / static_cast<double>(kSiteW);
    const double expected_sy = static_cast<double>(rawdb.node_y[i] - kOriginY) / static_cast<double>(kSiteW);
    check(std::abs(static_cast<double>(placedb.node_x[i]) - expected_sx) < 1e-4,
          "P0-4 MacroPlaceDB::scale lost precision on large-die X");
    check(std::abs(static_cast<double>(placedb.node_y[i]) - expected_sy) < 1e-4,
          "P0-4 MacroPlaceDB::scale lost precision on large-die Y");
  }

  // Run PlacementLegalizer with apply_to_placedb=true -> invokes MacroPlaceDB::apply -> double writeback!
  PlacementLegalizer leg(cfg, placedb);
  auto res = leg.run(cfg, placedb, /*apply_to_placedb=*/true);
  check(res.legal, "P0-4 PlacementLegalizer must produce legal placement on >34M DBU die");

  // Re-export from iDB and verify EXACT 0-DBU site/row alignment and EXACT N/FS orientation.
  python_interface::PlaceDB reexported = ecc_placeopt_native::buildPlaceDB({});
  const auto post_pos = leg.pos.detach().to(torch::kCPU, torch::kFloat64).contiguous();
  const double* p = post_pos.data_ptr<double>();
  const int64_t nn = placedb.num_nodes();

  for (int32_t i = 0; i < nm; ++i) {
    const int64_t rx = reexported.node_x[i];
    const int64_t ry = reexported.node_y[i];
    const int64_t dx = rx - kOriginX;
    const int64_t dy = ry - kOriginY;
    check(dx >= 0 && (dx % kSiteW) == 0,
          "P0-4 cell " + reexported.node_names[i] + " x=" + std::to_string(rx) + " is off-site (dx=" + std::to_string(dx) + ")");
    check(dy >= 0 && (dy % kRowH) == 0,
          "P0-4 cell " + reexported.node_names[i] + " y=" + std::to_string(ry) + " is off-row (dy=" + std::to_string(dy) + ")");
    const int64_t row_idx = dy / kRowH;
    check(row_idx >= 0 && row_idx < kNumRows, "P0-4 row_idx out of range");

    // Verify 0-DBU match against exact unscaled legalizer position.
    const int64_t expected_x = kOriginX + static_cast<int64_t>(std::llround(p[i])) * kSiteW;
    const int64_t expected_y = kOriginY + static_cast<int64_t>(std::llround(p[nn + i] * kSiteW / kRowH)) * kRowH;
    check(rx == expected_x,
          "P0-4 cell " + reexported.node_names[i] + " X writeback drift: got " + std::to_string(rx)
              + " expected " + std::to_string(expected_x));
    check(ry == expected_y,
          "P0-4 cell " + reexported.node_names[i] + " Y writeback drift: got " + std::to_string(ry)
              + " expected " + std::to_string(expected_y));

    // Verify exact N/FS orientation (zero VDD/VSS rail inversion!).
    const bool expect_fs = (row_idx % 2) != 0;
    const bool got_fs = MacroPlaceDB::is_vertical_flip_orient(reexported.node_orient[i]);
    check(got_fs == expect_fs,
          "P0-4 cell " + reexported.node_names[i] + " on row " + std::to_string(row_idx)
              + " has inverted orientation " + reexported.node_orient[i]);
  }

  // Also test zero-origin large die (> 34M X and > 134M Y where BOTH X and Y are unrepresentable in float32!).
  //   kHighX      = 180641 * 190 =  34,321,790 (float32 ULP=4, rounds to 34,321,792 -> +2 DBU off-site!)
  //   kHighY_odd  =  96001 * 1400 = 134,401,400 (float32 ULP=16, rounds to 134,401,408 -> +8 DBU, jumps to next N row!)
  {
    ecc_placeopt_native::resetData();
    const fs::path def2 = tmp / "large_die_zero_origin.def";
    constexpr int64_t kHighX = 34321790;
    constexpr int64_t kHighY0 = 134400000;  // even row -> N
    constexpr int64_t kHighY1 = 134401400;  // odd row  -> FS (unrepresentable in float32: rounds +8 -> ROW_HI_2 N!)
    constexpr int64_t kHighY2 = 134402800;  // even row -> N
    {
      std::ofstream d(def2);
      d << "VERSION 5.8 ;\n"
        << "DESIGN large_die_zero_origin ;\n"
        << "UNITS DISTANCE MICRONS 1000 ;\n"
        << "DIEAREA ( 0 0 ) ( 34359790 134404200 ) ;\n"
        << "ROW ROW_0 core 0 0 N DO 180841 BY 1 STEP 190 0 ;\n"
        << "ROW ROW_HI_0 core 0 " << kHighY0 << " N DO 180841 BY 1 STEP 190 0 ;\n"
        << "ROW ROW_HI_1 core 0 " << kHighY1 << " FS DO 180841 BY 1 STEP 190 0 ;\n"
        << "ROW ROW_HI_2 core 0 " << kHighY2 << " N DO 180841 BY 1 STEP 190 0 ;\n"
        << "COMPONENTS 2 ;\n"
        << "  - u_hi_even BUF_X1 + PLACED ( " << kHighX << " " << kHighY0 << " ) N ;\n"
        << "  - u_hi_odd BUF_X1 + PLACED ( " << (kHighX + kSiteW) << " " << kHighY1 << " ) FS ;\n"
        << "END COMPONENTS\n"
        << "PINS 0 ;\nEND PINS\n"
        << "NETS 0 ;\nEND NETS\n"
        << "END DESIGN\n";
    }
    const fs::path db2_json = tmp / "db2.json";
    write_text(db2_json, "{\"INPUT\":{\"tech_lef_path\":\"" + tech_lef.string()
                             + "\",\"lef_paths\":[\"" + cell_lef.string() + "\"],\"def_path\":\""
                             + def2.string() + "\"}}");
    check(ecc_placeopt_native::initConfig({db2_json, "", ""}), "P0-4B initConfig failed");
    check(ecc_placeopt_native::initTechLef(tech_lef), "P0-4B initTechLef failed");
    check(ecc_placeopt_native::initLef({cell_lef}), "P0-4B initLef failed");
    check(ecc_placeopt_native::readDef(def2), "P0-4B readDef failed");

    python_interface::PlaceDB rawdb2 = ecc_placeopt_native::buildPlaceDB({});
    PlaceOptConfig cfg2 = parse_placeopt_config_json(
        {{"place_io_engine", "ecc"},
         {"dtype", "float32"},
         {"with_sta", 0},
         {"global_place_flag", 0},
         {"legalize_flag", 1},
         {"detailed_place_flag", 0},
         {"enable_fillers", 0},
         {"num_bins_x", 16},
         {"num_bins_y", 16},
         {"target_density", 0.9}});

    MacroPlaceDB pdb2;
    pdb2.init_db(cfg2, rawdb2, nullptr);
    // Write back scaled positions directly through MacroPlaceDB::apply (round-trip at > 34M X / > 134M Y!).
    pdb2.apply(cfg2, std::vector<float>(pdb2.node_x.begin(), pdb2.node_x.begin() + 2),
               std::vector<float>(pdb2.node_y.begin(), pdb2.node_y.begin() + 2));

    python_interface::PlaceDB re2 = ecc_placeopt_native::buildPlaceDB({});
    int idx_even = (re2.node_names[0] == "u_hi_even") ? 0 : 1;
    int idx_odd = 1 - idx_even;
    check(re2.node_x[idx_even] == kHighX,
          "P0-4B u_hi_even X drift: got " + std::to_string(re2.node_x[idx_even]) + " expected " + std::to_string(kHighX));
    check(re2.node_y[idx_even] == kHighY0,
          "P0-4B u_hi_even Y drift: got " + std::to_string(re2.node_y[idx_even]) + " expected " + std::to_string(kHighY0));
    check(!MacroPlaceDB::is_vertical_flip_orient(re2.node_orient[idx_even]),
          "P0-4B u_hi_even must keep N orientation, got " + re2.node_orient[idx_even]);

    check(re2.node_x[idx_odd] == kHighX + kSiteW,
          "P0-4B u_hi_odd X drift: got " + std::to_string(re2.node_x[idx_odd]) + " expected " + std::to_string(kHighX + kSiteW));
    check(re2.node_y[idx_odd] == kHighY1,
          "P0-4B u_hi_odd Y drift: got " + std::to_string(re2.node_y[idx_odd]) + " expected " + std::to_string(kHighY1));
    check(MacroPlaceDB::is_vertical_flip_orient(re2.node_orient[idx_odd]),
          "P0-4B u_hi_odd must keep FS orientation, got " + re2.node_orient[idx_odd]);
  }

  check(ecc_placeopt_native::saveDef(out_def), "P0-4 saveDef failed");
  std::cout << "[P0-4] PASS\n";
}

}  // namespace

int main() {
  test_p0_1_greedy_legalize_subsite_sliver();
  test_p0_2_ism_zero_and_single_set();
  test_p0_3_nested_fixed_macros_dp_and_legality();
  test_p0_4_large_die_double_writeback_and_row_orient();
  std::cout << "test_lgdp_p0_bugfixes: ALL 4 P0 REGRESSION TESTS PASSED\n";
  return 0;
}
