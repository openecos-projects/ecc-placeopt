#include <ecc_placeopt/ops/buffer_insertion/segment_count_scheduler.h>

#include <iostream>

using namespace ecc_placeopt::ops;

int main() {
  try {
    auto net_index = torch::tensor({0, 0, 1, 1, 2}, torch::kLong);
    auto net_ids = torch::tensor({10, 20, 30}, torch::kLong);
    auto segment_ids = torch::tensor({5, 2, 4, 1, 9}, torch::kLong);
    auto counts = torch::tensor({0., 1., 0., 0., 1.}, torch::kFloat64);
    auto raw_grad = torch::tensor({-.5, -1., .2, -.1, -.8}, torch::kFloat64);
    auto transition = schedule_segment_count_gradient_actions(
        net_index, net_ids, segment_ids, counts, raw_grad, 2, .5);
    TORCH_CHECK(transition.accepted_count() == 2, "wrong accepted prefix");
    TORCH_CHECK(transition.selected_segment_ids.equal(torch::tensor({2, 9}, torch::kLong)),
                "wrong stable Route-B ranking");
    TORCH_CHECK(transition.next_counts.equal(torch::tensor({0., 2., 0., 0., 2.}, torch::kFloat64)),
                "next count state mismatch");
    TORCH_CHECK(transition.eligible_net_count == 3 && transition.prefix_size == 2
                    && transition.positive_prefix_count == 2,
                "Route-B transition metadata mismatch");
    auto transition_float = schedule_segment_count_gradient_actions(
        net_index, net_ids, segment_ids, counts.to(torch::kFloat32), raw_grad.to(torch::kFloat32), 2, .5);
    TORCH_CHECK(transition_float.selected_segment_ids.equal(torch::tensor({2, 9}, torch::kLong)),
                "float32 Route-B ranking mismatch");

    auto prefix = take_segment_count_transition_prefix(transition, counts, 1);
    TORCH_CHECK(prefix.next_counts.equal(torch::tensor({0., 2., 0., 0., 1.}, torch::kFloat64)),
                "transition prefix did not restore counts");
    const auto sizes = segment_count_transition_backtracking_sizes(5);
    TORCH_CHECK(sizes == std::vector<int64_t>({5, 3, 2, 1}), "backtracking sizes mismatch");
    bool rejected = false;
    try {
      auto bad = counts.clone(); bad.index_put_({0}, 0.25);
      (void)schedule_segment_count_gradient_actions(net_index, net_ids, segment_ids, bad, raw_grad, 2, .5);
    } catch (const std::exception&) { rejected = true; }
    TORCH_CHECK(rejected, "fractional counts were not rejected");
    std::cout << "segment count scheduler: ok\n";
  } catch (const std::exception& error) {
    std::cerr << "segment count scheduler: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
