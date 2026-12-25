// Port of dreamplace:tests/ops/pin_pos_unittest.py (CPU): PinPos against
// index_select on the same three-node case.

#include <ecc_placeopt/ops/pin_pos/pin_pos.h>

#include <cstdio>

int main() {
  // pos x = [1, 10, 2], y = [20, 3, 30]: the test reshapes [[1, 10], [2, 20], [3, 30]].
  auto pos = torch::tensor({1.0f, 10.0f, 2.0f, 20.0f, 3.0f, 30.0f}).requires_grad_(true);
  // node 0 = pins {0, 4}, node 1 = pins {1, 2, 3}
  auto pin2node_map = torch::tensor({0, 1, 1, 1, 0}, torch::kInt);
  auto flat_node2pin_map = torch::tensor({0, 4, 1, 2, 3}, torch::kInt);
  auto flat_node2pin_start_map = torch::tensor({0, 2, 5}, torch::kInt);
  auto pin_offset_x = torch::tensor({0.1f, 0.2f, 0.3f, 0.4f, 0.5f});
  auto pin_offset_y = torch::tensor({0.01f, 0.02f, 0.03f, 0.04f, 0.05f});
  const int64_t num_physical_nodes = 2;
  const int64_t num_nodes = pos.numel() / 2;

  auto golden_pos = pos.detach().clone().requires_grad_(true);
  auto index = pin2node_map.to(torch::kLong);
  auto golden = torch::cat({pin_offset_x + golden_pos.slice(0, 0, num_physical_nodes).index_select(0, index),
                            pin_offset_y + golden_pos.slice(0, num_nodes, num_nodes + num_physical_nodes)
                                               .index_select(0, index)});
  golden.sum().backward();

  ecc_placeopt::ops::PinPos op(pin_offset_x, pin_offset_y, pin2node_map, flat_node2pin_map, flat_node2pin_start_map,
                               num_physical_nodes);
  auto result = op(pos);
  result.sum().backward();

  if (!torch::allclose(result, golden.detach(), 0, 1e-6) || !torch::allclose(pos.grad(), golden_pos.grad(), 0, 1e-6)) {
    std::fprintf(stderr, "pin_pos mismatch\n");
    return 1;
  }
  return 0;
}
