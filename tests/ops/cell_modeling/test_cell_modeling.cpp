#include <ecc_placeopt/ops/cell_modeling/cell_modeling.h>
#include <ecc_placeopt/ops/cell_modeling/cell_modeling_op.h>
#include <ecc_placeopt/ops/size_interpolated_pin/size_interpolated_pin.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>

// Analytical coordinate adjoints and the original frozen-input contract.
namespace test_cell_modeling_op {
namespace {
using namespace ecc_placeopt::ops;
void check(torch::ScalarType dtype) {
  auto options = torch::TensorOptions().dtype(dtype);
  auto coeff = torch::tensor({2., 3., 4., 0., 5., 0., 0., 0., 0., 0., 0., 6.}, options).reshape({1, 1, 12}).requires_grad_(true);
  auto indices = torch::tensor({-10, 100}, torch::kInt32);
  auto vt = torch::full({2}, .5, options.requires_grad(true));
  auto size = torch::full({2}, 2., options.requires_grad(true));
  auto slew = torch::full({2}, .25, options.requires_grad(true));
  auto cap = torch::full({2}, .5, options.requires_grad(true));
  auto result = poly12_forward(coeff, indices, indices, vt, size, slew, cap);
  TORCH_CHECK(torch::allclose(result, torch::full({2}, 12.5, options), 1e-7, 1e-8));
  auto gradients = torch::autograd::grad({result * 2}, {coeff, vt, size, slew, cap}, {torch::ones_like(result)}, false, false, true);
  TORCH_CHECK(!gradients[0].defined());
  const std::array<double, 4> expected{10., -2., 4., 6.};
  for (int i = 0; i < 4; ++i) TORCH_CHECK(torch::allclose(gradients[i+1], torch::full({2}, expected[i], options), 1e-7, 1e-8));

  auto sizes = torch::tensor({{1., 2.}}, options);
  auto arcs = torch::tensor({{0, 1}}, torch::kInt32), counts = torch::tensor({2}, torch::kInt32);
  auto axes = torch::tensor({{0., 1.}, {0., 1.}}, options);
  auto values = torch::tensor({{10., 13., 12., 15.}, {30., 33., 32., 35.}}, options).requires_grad_(true);
  auto dims = torch::tensor({2, 2}, torch::kInt32);
  size = torch::full({1}, 1.5, options.requires_grad(true));
  slew = torch::full({1}, .25, options.requires_grad(true)); cap = torch::full({1}, .5, options.requires_grad(true));
  reset_piecewise_size_backend_profile();
  result = piecewise_size_forward(sizes, arcs, counts, axes, axes, values, dims, dims, size, slew, cap);
  TORCH_CHECK(result.item<double>() == 22.);
  gradients = torch::autograd::grad({result * 2}, {size, slew, cap, values}, {torch::ones_like(result)});
  TORCH_CHECK(gradients[0].item<double>() == 40. && gradients[1].item<double>() == 4. && gradients[2].item<double>() == 6.);
  TORCH_CHECK(torch::equal(gradients[3], torch::tensor({{.375, .375, .125, .125}, {.375, .375, .125, .125}}, options)));
  slew = torch::full({1}, 1.5, options.requires_grad(true)); cap = torch::full({1}, -.5, options.requires_grad(true));
  result = piecewise_size_forward(sizes, arcs, counts, axes, axes, values, dims, dims, size, slew, cap, "clamp");
  TORCH_CHECK(result.item<double>() == 22.);
  gradients = torch::autograd::grad({result}, {size, slew, cap}, {torch::ones_like(result)});
  // The original native backward keeps the boundary LUT slopes outside
  // the clamped domain, rather than differentiating the clamp itself.
  TORCH_CHECK(gradients[0].item<double>() == 20. && gradients[1].item<double>() == 2. && gradients[2].item<double>() == 3.);
  auto profile = get_piecewise_size_backend_profile();
  TORCH_CHECK(profile.at("piecewise_size_forward_calls") == 2 && profile.at("piecewise_size_backward_calls") == 2);

  auto local_size = torch::tensor({1.5, .5}, options).requires_grad_(true);
  auto probabilities = torch::tensor({{.25, .75}, {0., 0.}}, options).requires_grad_(true);
  auto candidate_sizes = torch::tensor({{{1., 2.}, {1., 2.}}, {{1., 2.}, {1., 2.}}}, options).requires_grad_(true);
  auto candidate_ids = torch::tensor({{{0, 1}, {2, 3}}, {{0, 1}, {2, 3}}}, torch::kInt32);
  auto actual_dims = torch::full({2, 2}, 2, torch::kLong);
  auto pin_values = torch::tensor({{10., 20., 30., 50.}}, options).requires_grad_(true);
  auto current = torch::tensor({{9., 7.}}, options).requires_grad_(true);
  result = size_interpolated_pin(local_size, probabilities, candidate_sizes, candidate_ids, actual_dims, pin_values, current);
  TORCH_CHECK(torch::equal(result, torch::tensor({{33.75, 7.}}, options)));
  gradients = torch::autograd::grad({result}, {local_size, probabilities, candidate_sizes, pin_values, current}, {torch::ones_like(result)}, false, false, true);
  TORCH_CHECK(torch::equal(gradients[0], torch::tensor({17.5, 0.}, options)));
  TORCH_CHECK(torch::equal(gradients[1], torch::tensor({{-18.75, 6.25}, {0., 0.}}, options)));
  TORCH_CHECK(!gradients[2].defined() && !gradients[3].defined() && !gradients[4].defined());

  // Public owner: four masters, mixed sizing/timing precision and batched VT
  // interpolation.  All datasets encode 10+20*(size-1)+6*vt+2*slew+3*cap.
  auto cells = torch::tensor({{0., 0., 1., 0.}, {1., 0., 2., 0.}, {2., 0., 1., 1.}, {3., 0., 2., 1.}});
  auto libarcs = torch::tensor({{0, 1, 0, 0}, {0, 1, 1, 0}, {0, 1, 2, 0}, {0, 1, 3, 0}}, torch::kLong);
  ecc_placeopt::LutTensors tables;
  tables.flat_luts_values = torch::tensor({{10., 13., 12., 15.}, {30., 33., 32., 35.}, {16., 19., 18., 21.}, {36., 39., 38., 41.}}, options);
  tables.flat_luts_trans_table = torch::tensor({{0., 1.}, {0., 1.}, {0., 1.}, {0., 1.}}, options);
  tables.flat_luts_cap_table = tables.flat_luts_trans_table;
  tables.flat_luts_dim = torch::full({4, 2}, 2, torch::kLong);
  ecc_placeopt::PlaceOptConfig cfg;
  cfg.cell_model.surrogate_cache_root.clear();
  cfg.cell_model.cell_model_forward_profile = "false";
  ecc_placeopt::ArcLutBank luts{tables, tables, tables, tables};
  CellModeling model(cells, libarcs, luts, cfg);
  size = torch::full({2}, 1.5, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
  vt = torch::full({2}, .5, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
  slew = torch::full({2}, .25, options.requires_grad(true)); cap = torch::full({2}, .5, options.requires_grad(true));
  indices = torch::zeros({2}, torch::kLong);
  auto all = model.forward(indices, indices, vt, size, slew, cap);
  auto loss = torch::zeros({}, options);
  for (const auto& value : {all.cell_fall, all.cell_rise, all.fall_transition, all.rise_transition}) {
    TORCH_CHECK(torch::equal(value, torch::full({2}, 25., options)));
    loss = loss + value.sum();
  }
  gradients = torch::autograd::grad({loss}, {size, vt, slew, cap});
  const std::array<double, 4> slopes{80., 24., 8., 12.};
  for (int i = 0; i < 4; ++i) TORCH_CHECK(torch::equal(gradients[i], torch::full({2}, slopes[i], gradients[i].options())));
  auto selected = model.forward(indices, indices, vt, size, slew, cap, torch::tensor({0, 3}, torch::kLong));
  TORCH_CHECK(torch::equal(selected, torch::full({2}, 25., options)));
}
}  // namespace

int run() {
  try { torch::set_num_threads(2); check(torch::kFloat32); check(torch::kFloat64); }
  catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
  return 0;
}
}  // namespace test_cell_modeling_op

namespace test_cell_modeling_cache {
namespace {
using ecc_placeopt::LutTensors;
using ecc_placeopt::Params;
using ecc_placeopt::PlaceOptConfig;
using ecc_placeopt::ArcLutBank;
using ecc_placeopt::ops::CellDatasetId;
using ecc_placeopt::ops::CellModeling;

ArcLutBank tables() {
  LutTensors value;
  value.flat_luts_values = torch::tensor({{10., 13., 12., 15.}, {30., 33., 32., 35.},
                                           {16., 19., 18., 21.}, {36., 39., 38., 41.}});
  value.flat_luts_trans_table = torch::tensor({{0., 1.}, {0., 1.}, {0., 1.}, {0., 1.}});
  value.flat_luts_cap_table = value.flat_luts_trans_table;
  value.flat_luts_dim = torch::full({4, 2}, 2, torch::kLong);
  return ArcLutBank{value, value, value, value};
}

PlaceOptConfig make_cfg(const std::filesystem::path& root, const std::string& schema) {
  PlaceOptConfig cfg;
  cfg.cell_model.surrogate_cache_root = root.string();
  cfg.cell_model.cell_model_schema = schema;
  cfg.cell_model.piecewise_gradient_mode = "native_piecewise";
  cfg.cell_model.cell_model_lut_boundary_mode = "clamp";
  return cfg;
}

void check_events(const Params::Json& summary, const std::string& event, const std::string& reason = {}) {
  TORCH_CHECK(summary.at("cache_event") == event, summary.dump());
  const auto& history = summary.at("cache_history");
  TORCH_CHECK(!history.empty(), summary.dump());
  TORCH_CHECK(history.back().at("event") == event, summary.dump());
  if (!reason.empty()) TORCH_CHECK(history.back().at("reason") == reason, summary.dump());
}

void check_model(const std::filesystem::path& root, const std::string& schema,
    const torch::Tensor& cells, const torch::Tensor& arcs) {
  auto first = CellModeling(cells, arcs, tables(), make_cfg(root, schema));
  check_events(first.cache_summary(), "write");
  auto main = torch::zeros({2}, torch::kLong), offset = torch::zeros({2}, torch::kLong);
  auto vt = torch::full({2}, .5), size = torch::full({2}, 1.5);
  auto slew = torch::full({2}, .25), cap = torch::full({2}, .5);
  auto expected = first.forward(main, offset, vt, size, slew, cap);
  auto second = CellModeling(cells, arcs, tables(), make_cfg(root, schema));
  check_events(second.cache_summary(), "hit");
  auto actual = second.forward(main, offset, vt, size, slew, cap);
  TORCH_CHECK(torch::equal(expected.cell_fall, actual.cell_fall), "cell_fall");
  TORCH_CHECK(torch::equal(expected.cell_rise, actual.cell_rise), "cell_rise");
  TORCH_CHECK(torch::equal(expected.fall_transition, actual.fall_transition), "fall_transition");
  TORCH_CHECK(torch::equal(expected.rise_transition, actual.rise_transition), "rise_transition");
}
}  // namespace

int run() {
  try {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = std::filesystem::temp_directory_path() / ("ecc-placeopt-cell-modeling-cache-" + std::to_string(stamp));
    const auto cells = torch::tensor({{0., 0., 1., 0.}, {1., 0., 2., 0.}, {2., 0., 1., 1.}, {3., 0., 2., 1.}});
    const auto arcs = torch::tensor({{0, 1, 0, 0}, {0, 1, 1, 0}, {0, 1, 2, 0}, {0, 1, 3, 0}}, torch::kLong);
    check_model(root / "piecewise", "main_id_arc_offset_piecewise_linear", cells, arcs);
    check_model(root / "linear6", "main_id_arc_offset_linear6", cells, arcs);

    PlaceOptConfig no_cache;
    auto additional = CellModeling(cells, arcs, tables(), no_cache);
    auto additional_tables = tables().f_delay;
    additional.register_piecewise_lut_dataset(
        CellDatasetId::kRMinCheck, std::move(additional_tables), torch::tensor({3, 2, 1, 0}, torch::kLong),
        cells.index({torch::indexing::Slice(), 1}).to(torch::kLong), arcs.index({torch::indexing::Slice(), 3}).to(torch::kLong),
        cells.index({torch::indexing::Slice(), 2}), cells.index({torch::indexing::Slice(), 3}),
        1, 1, {0, 1});
    const auto& extra_state = additional.piecewise_state[static_cast<size_t>(CellDatasetId::kRMinCheck)].value();
    TORCH_CHECK(torch::equal(extra_state.arc_index_table.flatten(), torch::tensor({3, 2, 1, 0}, torch::kLong)),
        extra_state.arc_index_table);
    const auto extra_value = additional.forward_dataset(
        CellDatasetId::kRMinCheck, torch::zeros({2}, torch::kLong), torch::zeros({2}, torch::kLong),
        torch::full({2}, .5), torch::full({2}, 1.5), torch::full({2}, .25), torch::full({2}, .5));
    TORCH_CHECK(torch::isfinite(extra_value).all().item<bool>(), extra_value);

    auto manifest_path = root / "piecewise";
    for (const auto& entry : std::filesystem::recursive_directory_iterator(manifest_path)) {
      if (entry.path().filename() == "manifest.json") {
        std::ifstream input(entry.path());
        Params::Json manifest; input >> manifest;
        manifest["model_version"] = "invalid";
        std::ofstream output(entry.path()); output << manifest.dump(2) << '\n';
        break;
      }
    }
    auto mismatch = CellModeling(cells, arcs, tables(), make_cfg(root / "piecewise", "main_id_arc_offset_piecewise_linear"));
    auto summary = mismatch.cache_summary();
    check_events(summary, "write");
    const auto& history = summary.at("cache_history");
    TORCH_CHECK(history.size() == 2 && history[0].at("reason") == "manifest_mismatch:model_version", summary.dump());
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
}  // namespace test_cell_modeling_cache

int main() {
  if (int status = test_cell_modeling_op::run()) return status;
  if (int status = test_cell_modeling_cache::run()) return status;
  return 0;
}
