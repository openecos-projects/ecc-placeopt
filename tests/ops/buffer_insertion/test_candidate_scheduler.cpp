#include <ecc_placeopt/ops/buffer_insertion/candidate_scheduler.h>

#include <iostream>

using namespace ecc_placeopt::ops;

int main() {
  try {
    auto candidate_net_index = torch::tensor({0, 0, 1, 1, 2}, torch::kLong);
    auto net_ids = torch::tensor({30, 10, 20}, torch::kLong);
    auto candidate_ids = torch::tensor({9, 2, 8, 1, 7}, torch::kLong);
    auto activations = torch::zeros({5, 2}, torch::kFloat64);
    activations.index_put_({4, 0}, 1.);  // the only candidate in net 2 is already active
    auto raw_grad = torch::tensor({{-1., -2.}, {-1., -1.}, {-2., -2.}, {-1., -1.}, {-9., -9.}}, torch::kFloat64);

    auto transition = schedule_typed_candidate_gradient_actions(
        candidate_net_index, net_ids, candidate_ids, activations, raw_grad, .5);
    TORCH_CHECK(transition.accepted_count() == 2 && transition.prefix_size == 2,
                "unexpected scheduler prefix/accepted count");
    // Net id 10 has candidate id 8/type 0 with improvement 2; net id 30 has
    // candidate id 9/type 1 with the same improvement.  Drive type breaks the
    // tie before candidate id and compact net id.
    TORCH_CHECK(torch::equal(transition.selected_candidate_indices, torch::tensor({2, 0}, torch::kLong)),
                "candidate action order differs");
    TORCH_CHECK(torch::equal(transition.selected_drive_type_ids, torch::tensor({0, 1}, torch::kLong)),
                "drive type selection differs");
    TORCH_CHECK(transition.next_activations[2][0].item<double>() == 1. &&
                    transition.next_activations[0][1].item<double>() == 1. &&
                    transition.next_activations[4][0].item<double>() == 1.,
                "next activation state differs");
    for (const auto dtype : {torch::kFloat32, torch::kFloat64}) {
      // Cover strided inputs and both pointer element types without changing
      // the tie order or allowing an action on an already active row.
      const auto strided_grad = raw_grad.to(dtype).transpose(0, 1).contiguous().transpose(0, 1);
      const auto strided_activation = activations.to(dtype).transpose(0, 1).contiguous().transpose(0, 1);
      const auto typed = schedule_typed_candidate_gradient_actions(
          candidate_net_index, net_ids, candidate_ids, strided_activation, strided_grad, .5);
      TORCH_CHECK(torch::equal(typed.selected_candidate_indices, transition.selected_candidate_indices)
                      && torch::equal(typed.selected_drive_type_ids, transition.selected_drive_type_ids),
                  "strided typed scheduler changed action/tie order");
      const auto scalar = schedule_candidate_gradient_actions(
          candidate_net_index, net_ids, candidate_ids, strided_activation.select(1, 0),
          strided_grad.select(1, 0), .5);
      TORCH_CHECK(torch::equal(scalar.selected_candidate_indices, torch::tensor({2, 1}, torch::kLong)),
                  "single-drive scheduler changed action/tie order");
    }
    std::cout << "candidate scheduler: ok\n";
  } catch (const std::exception& error) {
    std::cerr << "candidate scheduler: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
