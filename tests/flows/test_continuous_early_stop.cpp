#include <ecc_placeopt/flows/continuous_early_stop.h>

#include <torch/optim/adam.h>

#include <iostream>
#include <limits>

using namespace ecc_placeopt::flows;

void check_adam_evaluated_state(torch::ScalarType dtype) {
  auto options = torch::TensorOptions().dtype(dtype);
  auto size = torch::tensor({7., 3.}, options.requires_grad(true));
  auto vt = torch::zeros({2, 2}, options.requires_grad(true));
  auto initial = size.detach().clone();
  ContinuousSizingState live{size, vt, initial};
  const auto alias = size;
  ContinuousBestState best(true, 0.);
  torch::optim::Adam optimizer({size, vt}, torch::optim::AdamOptions(.1));
  torch::Tensor expected_size, expected_vt;
  for (int64_t iteration = 0; iteration < 5; ++iteration) {
    optimizer.zero_grad();
    auto loss = size.sum() + vt.sum();
    loss.backward();
    auto evaluated = live.snapshot();
    best.observe(loss.detach().item<double>(), iteration, std::move(evaluated));
    if (iteration == 4) {
      expected_size = size.detach().clone();
      expected_vt = vt.detach().clone();
    }
    optimizer.step();
  }
  TORCH_CHECK(!torch::equal(size, expected_size), "fixture must distinguish evaluated and updated states");
  TORCH_CHECK(best.restore(live) && best.best_iteration() == 4,
              "budget exhaustion must restore best even without patience stopping");
  TORCH_CHECK(torch::equal(size, expected_size) && torch::equal(vt, expected_vt));
  TORCH_CHECK(torch::equal(alias, expected_size), "restore must preserve optimizer parameter aliases");
  TORCH_CHECK(!size.grad().requires_grad() && size.requires_grad());
}

void check_selection(torch::ScalarType dtype) {
  ContinuousSizingState live{torch::tensor({1.}, dtype), {}, torch::tensor({9.}, dtype)};
  ContinuousBestState best(true, .5);
  TORCH_CHECK(!best.restore(live), "missing finite evaluation must not restore");
  best.observe(std::nullopt, 0, live.snapshot());
  best.observe(std::numeric_limits<double>::infinity(), 0, live.snapshot());
  best.observe(std::numeric_limits<double>::quiet_NaN(), 0, live.snapshot());
  TORCH_CHECK(!best.best_loss());
  best.observe(5., 1, live.snapshot());
  live.size_parameter.fill_(2.);
  live.effective_initial_size.fill_(10.);
  best.observe(4.75, 2, live.snapshot());
  best.observe(4.5, 3, live.snapshot());  // equality at min_delta is not improvement
  TORCH_CHECK(best.restore(live) && live.size_parameter.item<double>() == 1.);
  TORCH_CHECK(live.effective_initial_size.item<double>() == 9. && best.best_iteration() == 1);
  live.size_parameter.fill_(3.);
  best.observe(4., 4, live.snapshot());
  live.size_parameter.fill_(4.);
  best.observe(6., 5, live.snapshot());
  TORCH_CHECK(best.restore(live) && live.size_parameter.item<double>() == 3. && best.best_iteration() == 4);
  ContinuousBestState disabled(false, 0.);
  disabled.observe(1., 0, live.snapshot());
  TORCH_CHECK(!disabled.restore(live) && !disabled.best_iteration());
}

int main() {
  try {
    for (auto dtype : {torch::kFloat32, torch::kFloat64}) {
      check_adam_evaluated_state(dtype);
      check_selection(dtype);
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
