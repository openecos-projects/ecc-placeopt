#include <torch/torch.h>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "utility/src/namespace.h"

DREAMPLACE_BEGIN_NAMESPACE
at::Tensor independent_set_matching_forward(
    at::Tensor init_pos, at::Tensor node_size_x, at::Tensor node_size_y,
    at::Tensor flat_region_boxes, at::Tensor flat_region_boxes_start,
    at::Tensor node2fence_region_map, at::Tensor flat_net2pin_map,
    at::Tensor flat_net2pin_start_map, at::Tensor pin2net_map,
    at::Tensor flat_node2pin_map, at::Tensor flat_node2pin_start_map,
    at::Tensor pin2node_map, at::Tensor pin_offset_x, at::Tensor pin_offset_y,
    at::Tensor net_mask, double xl, double yl, double xh, double yh,
    double site_width, double row_height, int num_bins_x, int num_bins_y,
    int num_movable_nodes, int num_terminal_NIs, int num_filler_nodes,
    int batch_size, int set_size, int max_iters, at::Tensor net_weights,
    at::Tensor node_max_disp, at::Tensor flat_node2star_pair_start,
    at::Tensor star_pair_self_pin, at::Tensor star_pair_other_pin,
    at::Tensor star_pair_a, at::Tensor star_pair_b,
    at::Tensor row_is_fs, at::Tensor node_is_fs);
DREAMPLACE_END_NAMESPACE

namespace {

void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("FAIL: " + msg);
}

void check_near(double a, double b, double tol, const std::string& msg) {
  if (std::abs(a - b) > tol) {
    throw std::runtime_error("FAIL: " + msg + " (got " + std::to_string(a) + ", expected " + std::to_string(b) + ")");
  }
}

void run_case(float node0_poy, float anchor_y, bool expect_swap,
              const std::vector<uint8_t>& row_fs_vec,
              const std::vector<uint8_t>& node_fs_vec,
              const std::string& label) {
  // 2 movable cells (2x10) on Row 0 (y=0, N) and Row 1 (y=10, FS), 3 fixed anchors.
  // Layout [0,400]x[0,400] with 32x32 bins (bin_size=12.5 >= rh=10) puts Row 0 and Row 1
  // in adjacent bins inside the diamond search window.
  auto init_pos = torch::tensor(
      {100.0f, 100.0f, 100.0f, 0.0f, 400.0f,
       0.0f,   10.0f,  anchor_y, 5.0f, 355.0f},
      torch::kFloat32);
  auto node_size_x = torch::tensor({2.0f, 2.0f, 0.0f, 0.0f, 0.0f}, torch::kFloat32);
  auto node_size_y = torch::tensor({10.0f, 10.0f, 0.0f, 0.0f, 0.0f}, torch::kFloat32);
  auto flat_region_boxes = torch::empty({0}, torch::kFloat32);
  auto flat_region_boxes_start = torch::tensor({0}, torch::kInt32);
  auto node2fence = torch::full({5}, std::numeric_limits<int32_t>::max(), torch::kInt32);
  auto flat_net2pin = torch::tensor({0, 1, 2, 3, 4, 5}, torch::kInt32);
  auto flat_net2pin_start = torch::tensor({0, 2, 4, 6}, torch::kInt32);
  auto pin2net = torch::tensor({0, 0, 1, 1, 2, 2}, torch::kInt32);
  auto flat_node2pin = torch::tensor({0, 2, 4, 1, 3, 5}, torch::kInt32);
  auto flat_node2pin_start = torch::tensor({0, 1, 3, 4, 5, 6}, torch::kInt32);
  auto pin2node = torch::tensor({0, 2, 1, 3, 1, 4}, torch::kInt32);
  auto pin_offset_x = torch::zeros({6}, torch::kFloat32);
  auto pin_offset_y = torch::tensor({node0_poy, 0.0f, 5.0f, 0.0f, 5.0f, 0.0f}, torch::kFloat32);
  auto net_mask = torch::ones({3}, torch::kUInt8);
  auto empty_f = torch::empty({0}, torch::kFloat32);
  auto empty_i = torch::empty({0}, torch::kInt32);
  auto row_fs = row_fs_vec.empty()
                    ? torch::empty({0}, torch::kUInt8)
                    : torch::from_blob(const_cast<uint8_t*>(row_fs_vec.data()),
                                       {static_cast<int64_t>(row_fs_vec.size())}, torch::kUInt8).clone();
  auto node_fs = node_fs_vec.empty()
                     ? torch::empty({0}, torch::kUInt8)
                     : torch::from_blob(const_cast<uint8_t*>(node_fs_vec.data()),
                                        {static_cast<int64_t>(node_fs_vec.size())}, torch::kUInt8).clone();

  auto out = DREAMPLACE_NAMESPACE::independent_set_matching_forward(
      init_pos, node_size_x, node_size_y, flat_region_boxes, flat_region_boxes_start,
      node2fence, flat_net2pin, flat_net2pin_start, pin2net, flat_node2pin,
      flat_node2pin_start, pin2node, pin_offset_x, pin_offset_y, net_mask,
      0.0, 0.0, 400.0, 400.0, 1.0, 10.0, 32, 32, 2, 3, 0,
      /*batch_size=*/1, /*set_size=*/4, /*max_iters=*/4,
      empty_f, empty_f, empty_i, empty_i, empty_i, empty_f, empty_f,
      row_fs, node_fs);

  if (expect_swap) {
    check_near(out[5].item<float>(), 10.0, 1e-4, label + ": node 0 moved to Row 1");
    check_near(out[6].item<float>(), 0.0, 1e-4, label + ": node 1 moved to Row 0");
    if (!row_fs_vec.empty()) {
      check_near(pin_offset_y[0].item<float>(), 10.0 - node0_poy, 1e-4, label + ": pin_offset_y flipped");
      check(node_fs[0].item<uint8_t>() == 1, label + ": node_fs[0] -> 1");
      check(node_fs[1].item<uint8_t>() == 0, label + ": node_fs[1] -> 0");
    }
  } else {
    check_near(out[5].item<float>(), 0.0, 1e-4, label + ": node 0 stayed on Row 0");
    check_near(pin_offset_y[0].item<float>(), node0_poy, 1e-4, label + ": pin_offset_y unchanged");
    if (!row_fs_vec.empty()) {
      check(node_fs[0].item<uint8_t>() == 0, label + ": node_fs[0] stays 0");
    }
  }
}

}  // namespace

int main() {
  std::vector<uint8_t> alt_rows(40, 0);
  for (size_t r = 0; r < alt_rows.size(); ++r) alt_rows[r] = static_cast<uint8_t>(r % 2);
  // Case A: bogus unflipped gain -> rejected with parity, accepted without parity.
  run_case(1.0f, 9.0f, /*expect_swap=*/false, alt_rows, {0, 1}, "SeqISM Case A (parity)");
  run_case(1.0f, 9.0f, /*expect_swap=*/true, {}, {}, "SeqISM Case A (legacy)");
  // Case B: true FS gain that looks worse unflipped -> accepted with parity, rejected without parity.
  run_case(9.0f, 11.0f, /*expect_swap=*/true, alt_rows, {0, 1}, "SeqISM Case B (parity)");
  run_case(9.0f, 11.0f, /*expect_swap=*/false, {}, {}, "SeqISM Case B (legacy)");
  std::cout << "test_ism_sequential_parity PASSED\n";
  return 0;
}
