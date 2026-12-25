#include <ecc_placeopt/ops/size_interpolated_pin/size_interpolated_pin.h>

#include <iostream>

namespace test_candidate_weights {
int run() {
  try {
    auto sizes = torch::tensor({1., 2.}, torch::TensorOptions().requires_grad(true));
    auto vt = torch::tensor({{.8, .2}, {.1, .9}}, torch::TensorOptions().requires_grad(true));
    auto candidate_sizes = torch::tensor({1., 2., 1.5});
    auto candidate_vts = torch::tensor({0, 1, 0}, torch::kLong);
    auto weights = ecc_placeopt::ops::sizing_pin_candidate_weights(sizes, vt, candidate_sizes, candidate_vts);
    auto expected = torch::tensor({{.8773, .0040, .1187}, {.0020, .9832, .0148}});
    TORCH_CHECK(torch::allclose(weights, expected, 1e-4, 1e-4), weights);
    TORCH_CHECK(torch::allclose(weights.sum(1), torch::ones({2}), 1e-7, 1e-7));
    auto gradients = torch::autograd::grad({weights.sum()}, {sizes, vt}, {}, false, false, true);
    TORCH_CHECK(gradients[0].defined() && gradients[1].defined());
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
}  // namespace test_candidate_weights

namespace test_sizing_limit_utils {
int run() {
  try {
    // Two VT classes, two legal sizes per class, one pin offset.
    auto cells = torch::tensor({{0., 0., 1., 0.}, {1., 0., 2., 0.},
                                {2., 0., 1., 1.}, {3., 0., 2., 1.}});
    auto main_starts = torch::tensor({0, 4}, torch::kLong);
    auto libpin_starts = torch::tensor({0, 1, 2, 3}, torch::kLong);
    auto values = torch::tensor({{10., 20., 30., 40.}});
    auto size = torch::tensor(1.5);
    auto vt = torch::tensor({.25, .75});
    auto result = ecc_placeopt::ops::pin_property_at_size(values, cells, main_starts, libpin_starts, 0, 0, size, vt);
    TORCH_CHECK(torch::allclose(result, torch::tensor({30.}), 1e-6, 1e-6), result);

    // Out-of-range size is clamped independently in each VT row.
    result = ecc_placeopt::ops::pin_property_at_size(values, cells, main_starts, libpin_starts, 0, 0,
        torch::tensor(.25), vt);
    TORCH_CHECK(torch::allclose(result, torch::tensor({25.}), 1e-6, 1e-6), result);

    auto batch_values = std::vector<torch::Tensor>{values.squeeze(0)};
    auto batch = ecc_placeopt::ops::compute_size_interpolated_pin_properties(
        batch_values, torch::tensor({0, 1, 2}, torch::kLong), torch::tensor({0, 0, -1}, torch::kLong),
        torch::zeros({3}, torch::kLong), torch::tensor({true, true, false}), torch::zeros({3}, torch::kLong),
        main_starts, libpin_starts, cells, torch::tensor({1.5, .25, 1.}),
        torch::tensor({{.25, .75}, {.25, .75}, {.25, .75}}));
    TORCH_CHECK(batch.size() == 1 && torch::allclose(batch[0], torch::tensor({30., 25., 0.}), 1e-6, 1e-6), batch[0]);

    // The reusable native payload is built once and can serve multiple
    // properties and masked calls without rebuilding the main/VT groups.
    ecc_placeopt::ops::SizingLimitCache cache(
        torch::tensor({0, 1, 2}, torch::kLong), torch::tensor({0, 0, -1}, torch::kLong),
        torch::zeros({3}, torch::kLong), torch::tensor({true, true, false}),
        torch::zeros({3}, torch::kLong), main_starts, libpin_starts, cells, true);
    cache.warmup();
    auto cached = cache.compute({values.squeeze(0), values.squeeze(0) + 1.},
        torch::tensor({1.5, .25, 1.}),
        torch::tensor({{.25, .75}, {.25, .75}, {.25, .75}}));
    TORCH_CHECK(cached.size() == 2, "cached property count mismatch");
    TORCH_CHECK(torch::allclose(cached[0], torch::tensor({30., 25., 0.}), 1e-6, 1e-6), cached[0]);
    TORCH_CHECK(torch::allclose(cached[1], torch::tensor({31., 26., 0.}), 1e-6, 1e-6), cached[1]);
    auto masked = cache.compute({values.squeeze(0)}, torch::tensor({1.5, .25, 1.}),
        torch::tensor({{.25, .75}, {.25, .75}, {.25, .75}}), torch::tensor({true, false, false}));
    TORCH_CHECK(torch::allclose(masked[0], torch::tensor({30., 10., 0.}), 1e-6, 1e-6), masked[0]);
    const auto profile = cache.profile();
    TORCH_CHECK(profile["enabled"] && profile["calls"] == 2 && profile["properties"] == 3,
        "unexpected sizing-limit profile: ", profile.dump());
    TORCH_CHECK(profile["cache_builds"] == 1 && profile["payload_builds"] == 1,
        "sizing-limit payload was rebuilt: ", profile.dump());

    // A mapped but non-sizeable instance keeps its current master property;
    // only the sizeable mask enters interpolation.
    ecc_placeopt::ops::SizingLimitCache fixed_cache(
        torch::tensor({0, 1, 2}, torch::kLong), torch::tensor({0, 0, -1}, torch::kLong),
        torch::zeros({3}, torch::kLong), torch::tensor({true, false, false}),
        torch::zeros({3}, torch::kLong), main_starts, libpin_starts, cells);
    auto fixed = fixed_cache.compute({values.squeeze(0)}, torch::tensor({1.5, .25, 1.}),
        torch::tensor({{.25, .75}, {.25, .75}, {.25, .75}}));
    TORCH_CHECK(torch::allclose(fixed[0], torch::tensor({30., 10., 0.}), 1e-6, 1e-6), fixed[0]);

    // Candidate-weight properties use one softmax across all legal cells,
    // matching PlaceObj's sizing-driven pin-cap owner rather than the
    // per-VT interpolation used by sizing limits.
    auto weighted_values = torch::tensor({10., 20., 100., 200.});
    auto weighted = cache.compute_candidate_properties(
        {weighted_values}, torch::tensor({1.5, .25, 1.}),
        torch::tensor({{.25, .75}, {.25, .75}, {.25, .75}}));
    auto candidate_sizes = torch::tensor({1., 2., 1., 2.});
    auto candidate_vts = torch::tensor({0, 0, 1, 1}, torch::kLong);
    auto candidate_weights = ecc_placeopt::ops::sizing_pin_candidate_weights(
        torch::tensor({1.5, .25}), torch::tensor({{.25, .75}, {.25, .75}}),
        candidate_sizes, candidate_vts);
    auto expected_weighted = torch::stack({
        (candidate_weights[0] * weighted_values).sum(),
        (candidate_weights[1] * weighted_values).sum(),
        torch::tensor(0.)});
    TORCH_CHECK(torch::allclose(weighted[0], expected_weighted, 1e-6, 1e-6), weighted[0], expected_weighted);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
}  // namespace test_sizing_limit_utils

int main() {
  if (int status = test_candidate_weights::run()) return status;
  if (int status = test_sizing_limit_utils::run()) return status;
  return 0;
}
