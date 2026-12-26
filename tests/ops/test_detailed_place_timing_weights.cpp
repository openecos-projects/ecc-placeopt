#include <ecc_placeopt/flows/detailed_place_timing.h>
#include <ecc_placeopt/ops/detailed_place/detailed_place_op.h>

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ecc_placeopt;

void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("FAIL: " + msg);
}

void check_near(double a, double b, double tol, const std::string& msg) {
  if (std::abs(a - b) > tol) {
    throw std::runtime_error("FAIL: " + msg + " (got " + std::to_string(a) + ", expected " + std::to_string(b) + ")");
  }
}

ops::DetailedPlaceArgs make_toy_dp_args(
    int64_t num_movable_nodes,
    int64_t num_fixed_nodes,
    const std::vector<float>& node_size_x,
    const std::vector<float>& node_size_y,
    const std::vector<std::vector<int32_t>>& nets,
    const std::vector<int32_t>& pin2node,
    double xl, double yl, double xh, double yh,
    double site_width, double row_height) {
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
  args.pin_offset_x = torch::zeros({num_pins}, torch::kFloat32);
  args.pin_offset_y = torch::zeros({num_pins}, torch::kFloat32);
  args.net_mask = torch::ones({num_nets}, torch::kUInt8);
  args.xl = xl;
  args.yl = yl;
  args.xh = xh;
  args.yh = yh;
  args.site_width = site_width;
  args.row_height = row_height;
  args.num_bins_x = 32;
  args.num_bins_y = 32;
  args.num_movable_nodes = num_movable_nodes;
  args.num_terminal_NIs = num_fixed_nodes;
  args.num_filler_nodes = 0;
  return args;
}

void test_net_weight_mapping() {
  // 4 nets:
  // net 0: pins 0,1 (min slack = -10.0 == WNS -> max_weight = 4.0)
  // net 1: pins 2,3 (min slack = -5.0 -> mid weight)
  // net 2: pins 4,5 (min slack = +5.0 -> weight = 1.0)
  // net 3: pins 6,7,8,9 (high degree, ignored when ignore_net_degree=4; also tested as clock net)
  auto pin_slack = torch::tensor({-10.0, 2.0, -5.0, 0.0, 5.0, 8.0, -10.0, -10.0, -10.0, -10.0}, torch::kFloat64);
  auto flat_net2pin = torch::tensor({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, torch::kInt32);
  auto flat_net2pin_start = torch::tensor({0, 2, 4, 6, 10}, torch::kInt32);

  std::vector<int32_t> clk_nets = {3};
  auto [weights, summary] = flows::compute_detailed_place_net_weights(
      pin_slack,
      flat_net2pin,
      flat_net2pin_start,
      /*wns=*/std::nullopt,
      /*max_weight=*/4.0,
      /*exponent=*/2.0,
      /*slack_margin_ratio=*/0.05,
      /*ignore_net_degree=*/4,
      /*clock_net_ids=*/&clk_nets,
      /*zero_clock_net_weight=*/true);

  check(summary.status == "active", "summary status active");
  check(summary.num_nets == 4, "num_nets == 4");
  check(summary.num_negative_nets == 2, "num_negative_nets == 2 (net 3 ignored by degree)");
  check_near(summary.wns, -10.0, 1e-6, "wns == -10.0");

  auto w = weights.accessor<float, 1>();
  check_near(w[0], 4.0, 1e-5, "worst net hits max_weight");
  // margin = 0.5, denom = -10.5, crit = (-5.0 - 0.5)/(-10.5) = 5.5/10.5
  const double crit1 = 5.5 / 10.5;
  check_near(w[1], 1.0 + 3.0 * crit1 * crit1, 1e-5, "mid net weight matches formula");
  check_near(w[2], 1.0, 1e-5, "positive slack net stays 1.0");
  check_near(w[3], 0.0, 1e-5, "clock net weight zeroed");

  // All-positive slacks produce unit weights
  auto pos_slack = torch::tensor({1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0}, torch::kFloat64);
  auto [unit_w, unit_summary] = flows::compute_detailed_place_net_weights(
      pos_slack, flat_net2pin, flat_net2pin_start);
  check(unit_summary.status == "unit", "all positive slack -> unit");
  check((unit_w - 1.0f).abs().max().item<float>() < 1e-6f, "all weights == 1.0");
}

void test_clock_tree_and_disp_bounds() {
  // 4 movable nodes:
  // node 0: CTS buffer (pin 0 on clk net 0, pin 1 on clk net 1 -> touches 2 clock nets)
  // node 1: CTS leaf inverter (pin 2 on clk net 1, pin 3 on clk net 2 -> driver of net 2)
  // node 2: Sequential FF (pin 4 on clk net 2, pin 5 on data net 3)
  // node 3: Combinational cell (pin 6 on data net 3, pin 7 on data net 4)
  auto flat_node2pin = torch::tensor({0, 1, 2, 3, 4, 5, 6, 7}, torch::kInt32);
  auto flat_node2pin_start = torch::tensor({0, 2, 4, 6, 8}, torch::kInt32);
  auto pin2net = torch::tensor({0, 1, 1, 2, 2, 3, 3, 4}, torch::kInt32);
  auto pin2node = torch::tensor({0, 0, 1, 1, 2, 2, 3, 3}, torch::kInt32);
  auto net2driver = torch::tensor({-1, 1, 3, 5, 7}, torch::kInt32);
  std::vector<int32_t> clk_nets = {0, 1, 2};

  auto cts_nodes = flows::find_movable_clock_tree_nodes(
      clk_nets, net2driver, pin2node, flat_node2pin, flat_node2pin_start, pin2net, /*num_movable_nodes=*/4);
  check(cts_nodes == std::vector<int64_t>({0, 1}), "CTS nodes should be {0, 1}");

  auto seq_nodes = flows::find_movable_clock_sink_nodes(
      clk_nets, flat_node2pin, flat_node2pin_start, pin2net, /*num_movable_nodes=*/4, &cts_nodes);
  check(seq_nodes == std::vector<int64_t>({2}), "Sequential sink nodes should be {2}");

  // net 3 is critical (weight > 1.0), net 4 is non-critical
  auto net_weights = torch::tensor({0.0f, 0.0f, 0.0f, 3.0f, 1.0f}, torch::kFloat32);
  auto [max_disp, n_limited] = flows::compute_detailed_place_node_max_disp(
      net_weights,
      flat_node2pin,
      flat_node2pin_start,
      pin2net,
      /*num_movable_nodes=*/4,
      /*row_height=*/2.0,
      /*critical_max_disp_rows=*/5.0,
      &seq_nodes,
      /*sequential_max_disp_rows=*/3.0,
      &cts_nodes);

  check(n_limited == 4, "all 4 nodes limited (2 locked + 1 seq + 1 critical)");
  auto d = max_disp.accessor<float, 1>();
  check_near(d[0], 0.0, 1e-6, "CTS node 0 locked to 0");
  check_near(d[1], 0.0, 1e-6, "CTS node 1 locked to 0");
  // node 2 is both critical (5*2=10) and sequential (3*2=6) -> min = 6.0
  check_near(d[2], 6.0, 1e-6, "node 2 clamped to min(critical=10, seq=6)");
  check_near(d[3], 10.0, 1e-6, "node 3 critical disp = 10");
}

void test_dp_ops_honor_weights_and_max_disp() {
  // 7 movable unit cells (cluster A: {0, 1, 2, 3} at x=48..51, y=0;
  // cluster B: {4, 5, 6} at x=10..12, y=16 so ISM's size>=3 & >=2-sets filter
  // always puts cluster A in independent_sets[0]), plus 2 fixed terminal NIs
  // at x=0 (node 7) and x=100 (node 8):
  //   net 0: cell 0 <-> x=100 (weight 5.0)
  //   net 1: cell 1 <-> x=0   (weight 5.0)
  //   net 2: cell 0 <-> x=0   (weight 1.0)
  //   net 3: cell 1 <-> x=100 (weight 1.0)
  //   net 4..13: neutral balanced nets on cells 2..6 (weight 1.0)
  // Swapping cell 0 (x=48) right of cell 1 (x=49) strictly lowers weighted HPWL
  // while unweighted HPWL is completely invariant to their x positions in [0, 100].
  auto args = make_toy_dp_args(
      /*num_movable=*/7,
      /*num_fixed=*/2,
      /*size_x=*/{1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f},
      /*size_y=*/{2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 0.0f, 0.0f},
      /*nets=*/{
          {0, 1}, {2, 3}, {4, 5}, {6, 7},
          {8, 9}, {10, 11}, {12, 13}, {14, 15},
          {16, 17}, {18, 19}, {20, 21}, {22, 23}, {24, 25}, {26, 27}},
      /*pin2node=*/{
          0, 8, 1, 7, 0, 7, 1, 8,
          2, 7, 2, 8, 3, 7, 3, 8,
          4, 7, 4, 8, 5, 7, 5, 8, 6, 7, 6, 8},
      /*xl=*/0.0, /*yl=*/0.0, /*xh=*/100.0, /*yh=*/20.0,
      /*site_width=*/1.0, /*row_height=*/2.0);

  auto init_pos = torch::tensor(
      {48.0f, 49.0f, 50.0f, 51.0f, 10.0f, 11.0f, 12.0f, 0.0f, 100.0f,
       0.0f,  0.0f,  0.0f,  0.0f,  16.0f, 16.0f, 16.0f, 0.0f, 0.0f},
      torch::kFloat32);

  ops::DetailedPlaceGuidance weighted_guidance;
  weighted_guidance.net_weights = torch::tensor(
      {5.0f, 5.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
      torch::kFloat32);

  ops::DetailedPlaceGuidance locked_guidance;
  locked_guidance.net_weights = weighted_guidance.net_weights;
  locked_guidance.node_max_disp = torch::zeros({7}, torch::kFloat32);

  // 1) KReorder moves node 0 right and node 1 left when weighted, stays locked when max_disp == 0
  {
    ops::KReorder kr(args, /*K=*/4, /*max_iters=*/2);
    auto pos_w = kr(init_pos.clone(), 1.0, &weighted_guidance);
    check(pos_w[0].item<float>() > pos_w[1].item<float>(), "KReorder weighted swaps cell 0 right of cell 1");

    auto pos_lock = kr(init_pos.clone(), 1.0, &locked_guidance);
    check_near(pos_lock[0].item<float>(), 48.0, 1e-5, "KReorder locked cell 0 unchanged");
    check_near(pos_lock[1].item<float>(), 49.0, 1e-5, "KReorder locked cell 1 unchanged");
  }

  // 2) IndependentSetMatching honors net_weights and node_max_disp lock
  {
    ops::IndependentSetMatching ism(args, /*batch_size=*/16, /*set_size=*/4, /*max_iters=*/4, "concurrent");
    auto pos_w = ism(init_pos.clone(), 1.0, &weighted_guidance);
    check(pos_w[0].item<float>() > pos_w[1].item<float>(), "ISM weighted swaps cell 0 right of cell 1");

    auto pos_lock = ism(init_pos.clone(), 1.0, &locked_guidance);
    check_near(pos_lock[0].item<float>(), 48.0, 1e-5, "ISM locked cell 0 unchanged");
    check_near(pos_lock[1].item<float>(), 49.0, 1e-5, "ISM locked cell 1 unchanged");
  }

  // 3) GlobalSwap honors net_weights and node_max_disp lock
  {
    ops::GlobalSwap gs(args, /*batch_size=*/16, /*max_iters=*/4, "concurrent");
    auto pos_w = gs(init_pos.clone(), 1.0, &weighted_guidance);
    check(pos_w[0].item<float>() > pos_w[1].item<float>(), "GlobalSwap weighted moves cell 0 right of cell 1");

    auto pos_lock = gs(init_pos.clone(), 1.0, &locked_guidance);
    check_near(pos_lock[0].item<float>(), 48.0, 1e-5, "GlobalSwap locked cell 0 unchanged");
    check_near(pos_lock[1].item<float>(), 49.0, 1e-5, "GlobalSwap locked cell 1 unchanged");
  }
}

}  // namespace

int main() {
  test_net_weight_mapping();
  test_clock_tree_and_disp_bounds();
  test_dp_ops_honor_weights_and_max_disp();
  std::cout << "test_detailed_place_timing_weights PASSED\n";
  return 0;
}
