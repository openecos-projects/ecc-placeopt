#include <ecc_placeopt/flows/detailed_place_timing.h>
#include <ecc_placeopt/ops/detailed_place/detailed_place_op.h>

#include <torch/torch.h>

#include <cmath>
#include <iostream>
#include <limits>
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

void test_star_tdp_guidance_builder() {
  // 3 nets, 6 pins, 3 movable nodes:
  // net 0 (critical): driver pin 0 (node 0), sink pin 1 (node 1)
  // net 1 (non-critical): driver pin 2 (node 1), sink pin 3 (node 2)
  // net 2 (clock net): driver pin 4 (node 0), sink pin 5 (node 2)
  auto flat_net2pin = torch::tensor({0, 1, 2, 3, 4, 5}, torch::kInt32);
  auto flat_net2pin_start = torch::tensor({0, 2, 4, 6}, torch::kInt32);
  auto net2driver = torch::tensor({0, 2, 4}, torch::kInt32);
  auto pin2node = torch::tensor({0, 1, 1, 2, 0, 2}, torch::kInt32);
  auto pin_caps = torch::tensor({0.0, 2.0, 0.0, 1.0, 0.0, 1.0}, torch::kFloat64);

  auto grad_delay_pin = torch::tensor({0.0, 10.0, 0.0, 0.0, 0.0, 5.0}, torch::kFloat64);
  auto grad_load_pin = torch::tensor({5.0, 0.0, 0.0, 0.0, 2.0, 0.0}, torch::kFloat64);
  std::vector<int32_t> clk_nets = {2};

  auto [net_weights, star_pairs, summary] = flows::compute_detailed_place_star_tdp_guidance(
      grad_delay_pin,
      grad_load_pin,
      flat_net2pin,
      flat_net2pin_start,
      net2driver,
      pin2node,
      /*num_movable_nodes=*/3,
      pin_caps,
      /*grad_delay_cap_pin=*/{},
      /*r_unit=*/0.5,
      /*c_unit=*/0.4,
      /*coordinate_to_um=*/1.0,
      /*row_height=*/2.0,
      /*wns=*/-1.0,
      /*max_weight=*/4.0,
      /*quantile=*/0.95,
      /*ignore_net_degree=*/std::nullopt,
      &clk_nets,
      /*zero_clock_net_weight=*/true);

  check(summary.status == "active", "star_tdp guidance active");
  check(summary.mode == "star_tdp", "star_tdp mode");
  check(summary.num_star_pairs == 1, "exactly 1 non-clock active star pair (net 0)");
  check(summary.max_star_pair_a > 0.0, "positive 1st-order coeff a");
  check(summary.max_star_pair_b > 0.0, "positive 2nd-order coeff b");
  check(star_pairs.has_value() && star_pairs->defined(), "star_pairs CSR built");

  auto w = net_weights.accessor<float, 1>();
  check(w[0] > 1.0f, "critical net 0 weight boosted");
  check_near(w[1], 1.0, 1e-5, "non-critical net 1 weight == 1.0");
  check_near(w[2], 0.0, 1e-5, "clock net 2 weight zeroed");

  // Node 0 and Node 1 each own 1 directed entry in CSR; Node 2 owns 0 (clock net excluded).
  auto starts = star_pairs->node_start.accessor<int32_t, 1>();
  check(starts[0] == 0 && starts[1] == 1 && starts[2] == 2 && starts[3] == 2,
        "CSR node_start matches driver/sink movable owners");

  // scale_star_pairs scales coeff_b by scale_factor while keeping coeff_a unchanged
  auto scaled = ops::scale_star_pairs(star_pairs, 2.5);
  check(scaled.has_value() && scaled->defined(), "scaled star_pairs defined");
  check_near(scaled->coeff_a[0].item<float>(), star_pairs->coeff_a[0].item<float>(), 1e-6,
             "scale_star_pairs preserves coeff_a");
  check_near(scaled->coeff_b[0].item<float>(), star_pairs->coeff_b[0].item<float>() * 2.5, 1e-5,
             "scale_star_pairs multiplies coeff_b by scale_factor");

  // unpack_star_pairs_for_cpp works on CPU
  auto cpu_pos = torch::zeros({6}, torch::kFloat32);
  auto unpacked = ops::unpack_star_pairs_for_cpp(cpu_pos, star_pairs);
  check(unpacked[0].numel() == 4 && unpacked[1].numel() == 2, "unpack_star_pairs_for_cpp returns 5 valid CPU tensors");
}

void test_star_pairs_drive_all_dp_ops() {
  // 7 movable cells (cluster A: {0, 1, 2, 3} at x=48..51, y=0;
  // cluster B: {4, 5, 6} at x=10..12, y=16 for ISM's size>=3 & >=2-sets filter),
  // plus 2 fixed terminal NIs: node 7 at x=0, node 8 at x=100.
  // All 14 nets have weight 1.0 and balance left/right pulls symmetrically,
  // so unweighted HPWL is completely invariant to cell positions in [0, 100].
  // Adding a StarPairCSR term on (pin 0 [cell 0], pin 1 [fixed x=100]) with
  // coeff_a=4.0, coeff_b=0.5 pulls cell 0 rightward across KReorder, ISM, and GlobalSwap!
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

  ops::StarPairCSR csr;
  csr.node_start = torch::tensor({0, 1, 1, 1, 1, 1, 1, 1}, torch::kInt32);  // only node 0 has 1 pair
  csr.self_pin = torch::tensor({0}, torch::kInt32);
  csr.other_pin = torch::tensor({1}, torch::kInt32);
  csr.coeff_a = torch::tensor({4.0f}, torch::kFloat32);
  csr.coeff_b = torch::tensor({0.5f}, torch::kFloat32);

  ops::DetailedPlaceGuidance guidance;
  guidance.net_weights = torch::ones({14}, torch::kFloat32);
  guidance.star_pairs = csr;

  auto init_pos = torch::tensor(
      {48.0f, 49.0f, 50.0f, 51.0f, 10.0f, 11.0f, 12.0f, 0.0f, 100.0f,
       0.0f,  0.0f,  0.0f,  0.0f,  16.0f, 16.0f, 16.0f, 0.0f, 0.0f},
      torch::kFloat32);

  // KReorder
  {
    ops::KReorder kr(args, /*K=*/4, /*max_iters=*/2);
    auto pos = kr(init_pos.clone(), 1.0, &guidance);
    check(pos[0].item<float>() > 48.0f, "KReorder pulls star-pair node 0 toward x=100");
  }

  // ISM
  {
    ops::IndependentSetMatching ism(args, /*batch_size=*/16, /*set_size=*/4, /*max_iters=*/4, "concurrent");
    auto pos = ism(init_pos.clone(), 1.0, &guidance);
    check(pos[0].item<float>() > 48.0f, "ISM pulls star-pair node 0 toward x=100");
  }

  // GlobalSwap
  {
    ops::GlobalSwap gs(args, /*batch_size=*/16, /*max_iters=*/4, "concurrent");
    auto pos = gs(init_pos.clone(), 1.0, &guidance);
    check(pos[0].item<float>() > 48.0f, "GlobalSwap pulls star-pair node 0 toward x=100");
  }
}

void test_ism_critical_pair_dependency() {
  // Verify 00095184 strict dependency: two movable cells (node 0, node 1) coupled by a
  // StarPairCSR edge (even if on no shared net in net_mask) must NOT both move in
  // opposite directions simultaneously under ISM.
  // Place node 0 at x=1 and node 1 at x=8 on row [0, 10] x [0, 2]; couple them with
  // a strong StarPairCSR edge between pin 0 (node 0) and pin 1 (node 1).
  // Total pair distance starts at 7; ISM must monotonically decrease or preserve distance
  // (never oscillate/swap them to remain at distance 7 or worse).
  auto args = make_toy_dp_args(
      /*num_movable=*/2,
      /*num_fixed=*/0,
      /*size_x=*/{1.0f, 1.0f},
      /*size_y=*/{2.0f, 2.0f},
      /*nets=*/{{0, 1}},
      /*pin2node=*/{0, 1},
      /*xl=*/0.0, /*yl=*/0.0, /*xh=*/10.0, /*yh=*/2.0,
      /*site_width=*/1.0, /*row_height=*/2.0);
  // Mask out net 0 so ONLY StarPairCSR couples node 0 and node 1!
  args.net_mask = torch::zeros({1}, torch::kUInt8);

  ops::StarPairCSR csr;
  csr.node_start = torch::tensor({0, 1, 2}, torch::kInt32);
  csr.self_pin = torch::tensor({0, 1}, torch::kInt32);
  csr.other_pin = torch::tensor({1, 0}, torch::kInt32);
  csr.coeff_a = torch::tensor({5.0f, 5.0f}, torch::kFloat32);
  csr.coeff_b = torch::tensor({1.0f, 1.0f}, torch::kFloat32);

  ops::DetailedPlaceGuidance guidance;
  guidance.net_weights = torch::ones({1}, torch::kFloat32);
  guidance.star_pairs = csr;

  auto pos = torch::tensor({1.0f, 8.0f, 0.0f, 0.0f}, torch::kFloat32);
  ops::IndependentSetMatching ism(args, /*batch_size=*/16, /*set_size=*/16, /*max_iters=*/4, "concurrent");
  pos = ism(pos, 1.0, &guidance);
  const float final_dist = std::abs(pos[0].item<float>() - pos[1].item<float>());
  check(final_dist <= 7.0f + 1e-5f, "ISM respects StarPairCSR dependency and never worsens pair distance");
}

}  // namespace

int main() {
  test_star_tdp_guidance_builder();
  test_star_pairs_drive_all_dp_ops();
  test_ism_critical_pair_dependency();
  std::cout << "test_detailed_place_star_tdp PASSED\n";
  return 0;
}
