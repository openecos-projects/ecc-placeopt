#include <ecc_placeopt/config/runtime_env.h>
#include <ecc_placeopt/tensor_identity.h>
#include <ecc_placeopt/ops/timing_propagation/timing_native.h>
#include <ecc_placeopt/ops/timing_propagation/timing_propagation.h>

#include <cstdlib>
#include <iostream>
#include <limits>

// Independent reduction/net formula checks and autograd lifetime contracts.
namespace test_primitives {
namespace {
using namespace ecc_placeopt::ops;
using torch::indexing::Slice;

void check_groups() {
  auto arcs = torch::tensor({{2, 1}, {0, 1}, {2, 0}}, torch::kLong);
  auto first = scatter_groups(arcs.select(1, 0), 4);
  auto same = scatter_groups(arcs.select(1, 0), 4);
  auto outputs = scatter_groups(arcs.select(1, 1), 4);
  TORCH_CHECK(first.order.is_same(same.order) && first.offsets.is_same(same.offsets));
  TORCH_CHECK(!first.order.is_same(outputs.order));
  TORCH_CHECK(torch::equal(first.order, torch::tensor({1, 0, 2}, torch::kLong)));
  TORCH_CHECK(torch::equal(first.offsets, torch::tensor({0, 1, 1, 3, 3}, torch::kLong)));
  arcs.index_put_({0, 0}, 1);
  auto updated = scatter_groups(arcs.select(1, 0), 4);
  TORCH_CHECK(!updated.order.is_same(first.order));
  TORCH_CHECK(torch::equal(updated.offsets, torch::tensor({0, 1, 2, 3, 3}, torch::kLong)));
  TORCH_CHECK(!scatter_groups(arcs.select(1, 1), 4).order.is_same(outputs.order));
  auto index = torch::tensor({1, 0, 1, 0}, torch::kLong);
  auto whole = scatter_groups(index, 2);
  TORCH_CHECK(torch::equal(scatter_groups(index.slice(0, 0, 2), 2).order, torch::tensor({1, 0}, torch::kLong)));
  TORCH_CHECK(torch::equal(scatter_groups(index.slice(0, 0, 4, 2), 2).offsets, torch::tensor({0, 0, 2}, torch::kLong)));
  TORCH_CHECK(!scatter_groups(index, 3).order.is_same(whole.order));
  {
    auto slice_id = ecc_placeopt::TensorIdentity::capture(index.slice(0, 0, 2));
    TORCH_CHECK(slice_id.matches(index.slice(0, 0, 2)), "TensorIdentity expired on temporary view");
    TORCH_CHECK(slice_id == ecc_placeopt::TensorIdentity::capture(index.slice(0, 0, 2)));
    TORCH_CHECK(!slice_id.matches(index.slice(0, 1, 3)), "TensorIdentity ignored view offset");
    index.index_put_({0}, 0);
    TORCH_CHECK(!slice_id.matches(index.slice(0, 0, 2)), "TensorIdentity missed base version bump");
    index.index_put_({0}, 1);
  }
  {
    c10::InferenceMode inference;
    auto input = torch::tensor({1, 0, 1}, torch::kLong);
    auto before = scatter_groups(input, 2);
    input.index_put_({0}, 0);
    auto after = scatter_groups(input, 2);
    TORCH_CHECK(torch::equal(before.offsets, torch::tensor({0, 1, 3}, torch::kLong)));
    TORCH_CHECK(torch::equal(after.offsets, torch::tensor({0, 2, 3}, torch::kLong)));
  }
}

void check_reductions(torch::ScalarType dtype) {
  auto options = torch::TensorOptions().dtype(dtype);
  auto index = torch::tensor({0, 0, 1}, torch::kLong);
  auto dest = torch::tensor({1., 2., 7.}, options).requires_grad_(true);
  auto src = torch::tensor({3., 3., 1.}, options).requires_grad_(true);
  auto maximum = scatter_slew_max(dest, index, src);
  auto grad = torch::autograd::grad({maximum.sum()}, {dest, src});
  TORCH_CHECK(torch::equal(maximum, torch::tensor({3., 2., 7.}, options)));
  TORCH_CHECK(torch::equal(torch::stack(grad), torch::tensor({{0., 1., 1.}, {0.5, 0.5, 0.}}, options)));
  auto smooth = scatter_timing_max(dest, index, src, false, "smooth", 2.);
  auto expected = torch::stack({torch::logsumexp(src.slice(0, 0, 2) / 2., {0}) * 2., src[2], dest[2]});
  auto actual_grad = torch::autograd::grad({smooth.sum()}, {dest, src});
  auto expected_grad = torch::autograd::grad({expected.sum()}, {dest, src});
  TORCH_CHECK(torch::allclose(smooth, expected));
  TORCH_CHECK(torch::allclose(torch::stack(actual_grad), torch::stack(expected_grad)));
  auto average = scatter_timing_max(dest, index, src, true, "avesmooth", 2.);
  auto average_grad = torch::autograd::grad({average.sum()}, {dest, src});
  TORCH_CHECK(torch::equal(average, maximum));
  TORCH_CHECK(torch::allclose(torch::stack(average_grad),
      torch::tensor({{1./3., 0.5, 1.}, {1./3., 1./3., 0.5}}, options)));
}

void check_lanes(torch::ScalarType dtype, bool smooth, int selected, bool empty) {
  const auto index = empty ? torch::empty({0}, torch::kLong) : torch::tensor({0, 3, 1, 3, 0, 3}, torch::kLong);
  auto dest = torch::arange(40, torch::TensorOptions().dtype(dtype)).reshape({5, 8}) / 9.;
  auto src = torch::arange(index.numel() * 8, dest.options()).reshape({index.numel(), 8}) / 7.;
  std::vector<torch::Tensor> expected_output, actual_output, actual_grad, expected_grad;
  for (bool native : {false, true}) {
    auto d = dest.clone(), s = src.clone();
    TimingLanes destinations, sources;
    std::vector<torch::Tensor> inputs;
    for (int lane = 0; lane < 4; ++lane) destinations[lane] = d.select(1, lane).requires_grad_(true);
    for (int lane = 0; lane < 4; ++lane) sources[lane] = s.select(1, lane).requires_grad_(true);
    inputs.insert(inputs.end(), destinations.begin(), destinations.end());
    inputs.insert(inputs.end(), sources.begin(), sources.end());
    TimingLanes output;
    if (native) output = timing_lanes_native(index, destinations, sources, smooth, 2.);
    else for (int lane = 0; lane < 4; ++lane) {
      output[lane] = scatter_timing_max(destinations[lane], index, sources[lane], true,
                                         smooth && lane < 2 ? "smooth" : "hard", 2.);
    }
    std::vector<torch::Tensor> losses;
    for (int lane = 0; lane < 4; ++lane) if (selected == -1 || lane == selected) losses.push_back(output[lane].sum());
    auto gradients = torch::autograd::grad({torch::stack(losses).sum()}, inputs, {}, false, false, true);
    if (native) { actual_output = {output.begin(), output.end()}; actual_grad = gradients; }
    else { expected_output = {output.begin(), output.end()}; expected_grad = gradients; }
  }
  for (int lane = 0; lane < 4; ++lane) TORCH_CHECK(torch::allclose(actual_output[lane], expected_output[lane], 2e-6, 2e-6));
  for (int lane = 0; lane < 8; ++lane) {
    TORCH_CHECK(actual_grad[lane].defined() == expected_grad[lane].defined());
    if (actual_grad[lane].defined()) TORCH_CHECK(torch::allclose(actual_grad[lane], expected_grad[lane], 2e-6, 2e-6));
  }
}

void check_net(torch::ScalarType dtype, int selected) {
  auto arcs = torch::tensor({{0, 2}, {1, 3}, {1, 2}}, torch::kLong);
  auto source = arcs.select(1, 0), sink = arcs.select(1, 1);
  auto values = torch::arange(32, torch::TensorOptions().dtype(dtype)).reshape({4, 8}) / 5. + 0.1;
  std::vector<torch::Tensor> expected_output, actual_output, actual_grad, expected_grad;
  for (bool native : {false, true}) {
    auto data = values.clone();
    std::array<torch::Tensor, 8> inputs;
    for (int i = 0; i < 8; ++i) inputs[i] = data.select(1, i).requires_grad_(true);
    TimingLanes output;
    if (native) output = net_aat_native(arcs, inputs, 1e-8);
    else {
      output = {inputs[0].index({source}) + inputs[4].index({sink}),
                inputs[1].index({source}) + inputs[5].index({sink}),
                (inputs[2].index({source}).square() + inputs[6].index({sink})).clamp_min(1e-8).sqrt(),
                (inputs[3].index({source}).square() + inputs[7].index({sink})).clamp_min(1e-8).sqrt()};
    }
    std::vector<torch::Tensor> losses;
    for (int lane = 0; lane < 4; ++lane) if (selected == -1 || lane == selected) losses.push_back(output[lane].sum());
    auto gradients = torch::autograd::grad({torch::stack(losses).sum()}, {inputs.begin(), inputs.end()}, {}, false, false, true);
    if (native) { actual_output = {output.begin(), output.end()}; actual_grad = gradients; }
    else { expected_output = {output.begin(), output.end()}; expected_grad = gradients; }
  }
  TORCH_CHECK(torch::allclose(torch::stack(actual_output), torch::stack(expected_output), 2e-6, 2e-6));
  for (int i = 0; i < 8; ++i) {
    auto expected = expected_grad[i].defined() ? expected_grad[i] : torch::zeros({4}, values.options());
    TORCH_CHECK(torch::allclose(actual_grad[i], expected, 2e-6, 2e-6));
  }
}

void check_mutation() {
  for (int mutation = 0; mutation < 4; ++mutation) {
    auto index = torch::tensor({0, 1, 1}, torch::kInt32);
    TimingLanes dest, src;
    for (int i = 0; i < 4; ++i) {
      dest[i] = torch::ones({3}, torch::requires_grad());
      src[i] = torch::ones({3}, torch::requires_grad());
    }
    auto output = timing_lanes_native(index, dest, src, true, 2.);
    {
      torch::NoGradGuard guard;
      auto target = mutation == 0 ? index : mutation == 1 ? dest[0] : mutation == 2 ? src[0] : output[0];
      target.index_put_({0}, target[0] + 1);
    }
    bool rejected = false;
    try { output[0].sum().backward(); }
    catch (const c10::Error& e) { rejected = std::string(e.what()).find("modified by an inplace operation") != std::string::npos; }
    TORCH_CHECK(rejected, "timing lane saved-input mutation was not rejected");
  }
}

void check_nonfinite_lanes(torch::ScalarType dtype) {
  const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
  auto index = torch::tensor({0, 0, 1}, torch::kLong);
  for (bool smooth : {false, true}) for (double value : {0., -inf, inf, nan}) {
    for (int selected : {0, 2}) for (double upstream : {0., 3., inf}) {
      std::vector<torch::Tensor> expected_output, expected_grad;
      for (bool native : {false, true}) {
        TimingLanes dest, src;
        std::vector<torch::Tensor> variables;
        for (int lane = 0; lane < 4; ++lane) dest[lane] = torch::tensor({value, value, -inf}, dtype).requires_grad_(true);
        for (int lane = 0; lane < 4; ++lane) src[lane] = torch::full({3}, value, torch::TensorOptions().dtype(dtype)).requires_grad_(true);
        variables.insert(variables.end(), dest.begin(), dest.end());
        variables.insert(variables.end(), src.begin(), src.end());
        TimingLanes outputs;
        if (native) outputs = timing_lanes_native(index, dest, src, smooth, 2.);
        else for (int lane = 0; lane < 4; ++lane) outputs[lane] = scatter_timing_max(dest[lane], index, src[lane], true,
                                                                                    smooth && lane < 2 ? "smooth" : "hard", 2.);
        auto gradients = torch::autograd::grad({outputs[selected]}, variables, {torch::full_like(outputs[selected], upstream)}, false, false, true);
        if (!native) { expected_output = {outputs.begin(), outputs.end()}; expected_grad = gradients; }
        else {
          const double tolerance = dtype == torch::kFloat32 ? 2e-6 : 1e-12;
          for (int lane = 0; lane < 4; ++lane) TORCH_CHECK(torch::allclose(outputs[lane], expected_output[lane], tolerance, tolerance, true));
          for (int lane = 0; lane < 8; ++lane) {
            TORCH_CHECK(gradients[lane].defined() == expected_grad[lane].defined());
            if (gradients[lane].defined()) TORCH_CHECK(torch::allclose(gradients[lane], expected_grad[lane], tolerance, tolerance, true));
          }
        }
      }
    }
  }
}

void check_cell_saved_tensors() {
  for (int mutation = 0; mutation < 4; ++mutation) {
    auto arcs = torch::tensor({{0, 2, 0, 0, 1}, {1, 3, 0, 0, -1}}, torch::kLong);
    std::array<torch::Tensor, 6> pins;
    for (auto& pin : pins) pin = torch::ones({4}, torch::TensorOptions().dtype(torch::kFloat64)).requires_grad_(true);
    std::vector<torch::Tensor> tables;
    for (int family = 0; family < 4; ++family) {
      tables.push_back(torch::tensor({{1., 2., 3., 4.}}, torch::kFloat64));
      tables.push_back(torch::tensor({{0., 1.}}, torch::kFloat64));
      tables.push_back(torch::tensor({{0., 1.}}, torch::kFloat64));
      tables.push_back(torch::tensor({2}, torch::kLong)); tables.push_back(torch::tensor({2}, torch::kLong));
    }
    auto output = cell_aat_native(arcs, pins, tables, true, 20.);
    {
      torch::NoGradGuard guard;
      auto target = mutation == 0 ? arcs : mutation == 1 ? pins[0] : mutation == 2 ? pins[4] : tables[0];
      target.add_(1);
    }
    bool rejected = false;
    try { output.sum().backward(); }
    catch (const c10::Error& e) { rejected = std::string(e.what()).find("modified by an inplace operation") != std::string::npos; }
    TORCH_CHECK(rejected, "cell saved-input mutation was not rejected");
  }
}

void check_trigger_mask() {
  // Verify arc[5] (trigger polarity) masks inactive output slews & arrivals
  // on both unate and non-unate arcs while keeping active lanes finite.
  // Columns: [in, out, cell, row, sense, trigger, _, _, mask]
  auto arcs = torch::tensor({
      {0, 1, 0, 0,  1,  1, 0, 0, 15},  // positive unate, rising trigger -> fall output masked
      {0, 1, 0, 0,  0,  1, 0, 0, 15},  // non-unate, rising trigger -> uses rs only, not fs
  }, torch::kLong);
  std::array<torch::Tensor, 6> pins;
  pins[0] = torch::tensor({10., 0.}, torch::kFloat64);  // ra
  pins[1] = torch::tensor({50., 0.}, torch::kFloat64);  // fa (inactive on rising trigger)
  pins[2] = torch::tensor({0.2, 0.}, torch::kFloat64);  // rs
  pins[3] = torch::tensor({0.9, 0.}, torch::kFloat64);  // fs (inactive on rising trigger)
  pins[4] = torch::tensor({0., 0.5}, torch::kFloat64);  // rc
  pins[5] = torch::tensor({0., 0.5}, torch::kFloat64);  // fc
  std::vector<torch::Tensor> tables;
  for (int family = 0; family < 4; ++family) {
    tables.push_back(torch::tensor({{1., 1., 100., 100.}}, torch::kFloat64));
    tables.push_back(torch::tensor({{0., 1.}}, torch::kFloat64));
    tables.push_back(torch::tensor({{0., 1.}}, torch::kFloat64));
    tables.push_back(torch::tensor({2}, torch::kLong));
    tables.push_back(torch::tensor({2}, torch::kLong));
  }
  auto out = cell_aat_native(arcs, pins, tables, false, 20.);
  TORCH_CHECK(out[0][0].item<double>() > 0.0 && out[0][2].item<double>() > 0.0, "active rising lane must stay valid");
  TORCH_CHECK(out[0][1].item<double>() < -1e8 && out[0][3].item<double>() < -1e8, "inactive falling arrival/slew must be masked");
  TORCH_CHECK(std::abs(out[1][2].item<double>() - 20.8) < 1e-6 && std::abs(out[1][3].item<double>() - 20.8) < 1e-6,
              "non-unate rising trigger must ignore inactive falling input slew");
}
}  // namespace

int run() {
  try {
    torch::set_num_threads(2);
    at::globalContext().setDeterministicAlgorithms(true, false);
    check_groups();
    for (auto dtype : {torch::kFloat32, torch::kFloat64}) {
      check_reductions(dtype);
      check_nonfinite_lanes(dtype);
      for (int selected : {-1, 0, 2}) {
        check_net(dtype, selected);
        for (bool smooth : {false, true}) for (bool empty : {false, true}) check_lanes(dtype, smooth, selected, empty);
      }
    }
    check_mutation();
    check_cell_saved_tensors();
    check_trigger_mask();
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  return 0;
}
}  // namespace test_primitives

// Mixed 0D/1D/2D, extrapolation, degenerate axes and native LUT-table gradients.
namespace test_lut {
namespace {

void check_mixed(torch::ScalarType dtype, const std::string& mode) {
  auto axes = torch::tensor({{0., 1., 2.}}, dtype).repeat({8, 1});
  auto trans_axes = axes.clone(), cap_axes = axes.clone();
  trans_axes.index_put_({5, torch::indexing::Slice(0, 2)}, 0);
  cap_axes.index_put_({6, torch::indexing::Slice(0, 2)}, 0);
  trans_axes.index_put_({7, torch::indexing::Slice(0, 2)}, 0);
  cap_axes.index_put_({7, torch::indexing::Slice(0, 2)}, 0);
  auto values = torch::tensor({{9., 0., 0., 0., 0., 0., 0., 0., 0.},
                               {7., 0., 0., 0., 0., 0., 0., 0., 0.},
                               {1., 2., 4., 0., 0., 0., 0., 0., 0.},
                               {1., 3., 6., 0., 0., 0., 0., 0., 0.},
                               {1., 2., 3., 7., 0., 0., 0., 0., 0.},
                               {1., 2., 3., 7., 0., 0., 0., 0., 0.},
                               {1., 2., 3., 7., 0., 0., 0., 0., 0.},
                               {1., 2., 3., 7., 0., 0., 0., 0., 0.}}, dtype);
  auto dims = torch::tensor({{0, 0}, {1, 1}, {3, 0}, {0, 3}, {2, 2}, {2, 2}, {2, 2}, {2, 2}}, torch::kLong);
  ecc_placeopt::ops::LutsInfo info(values, trans_axes, cap_axes, dims);
  ecc_placeopt::ops::TimingPropagation model;
  model.timing_lut_2d_native_op = mode;
  auto t = torch::full({9}, 0.4, torch::TensorOptions().dtype(dtype)).requires_grad_(true);
  auto c = torch::full({9}, 0.6, torch::TensorOptions().dtype(dtype)).requires_grad_(true);
  auto index = torch::tensor({4, 2, 3, 1, 0, 5, 6, 7, -4}, torch::kLong);
  auto output = model.lut_entry_vectorized(index, t, c, index, info);
  auto gradients = torch::autograd::grad({output.sum()}, {t, c});
  auto golden = torch::tensor({3.12, 1.4, 2.2, 7., 0., 1.6, 1.8, 1., 3.12}, dtype);
  auto golden_gradient = torch::tensor({{3.8, 1., 0., 0., 0., 0., 2., 0., 3.8},
                                         {2.2, 0., 2., 0., 0., 1., 0., 0., 2.2}}, dtype);
  TORCH_CHECK(torch::allclose(output, golden, 1e-6, 1e-6));
  TORCH_CHECK(torch::allclose(torch::stack(gradients), golden_gradient, 1e-6, 1e-6));
}

void check_extrapolation(torch::ScalarType dtype, bool coefficients) {
  auto t = torch::tensor({-0.25, 0.25, 1.25}, dtype).requires_grad_(true);
  auto c = torch::tensor({-0.5, 0.5, 1.5}, dtype).requires_grad_(true);
  auto axes = torch::tensor({{0., 1.}}, dtype).repeat({3, 1});
  auto values = torch::tensor({{1., 4., 3., 10.}}, dtype).repeat({3, 1}).requires_grad_(true);
  auto dims = torch::full({3}, 2, torch::kLong);
  torch::Tensor result;
  if (coefficients) {
    auto table = ecc_placeopt::ops::build_2d_coefficients(axes, axes, values.detach(), dims, dims);
    result = ecc_placeopt::ops::lut_entry_2d_coeff(t, c, axes, axes, table, dims, dims);
  } else {
    result = ecc_placeopt::ops::lut_entry_2d(t, c, axes, axes, values, dims, dims);
  }
  auto golden = 1 + 2 * t + 3 * c + 4 * t * c;
  TORCH_CHECK(torch::allclose(result, golden, 1e-6, 1e-6));
  auto gradients = torch::autograd::grad({result.sum()}, {t, c}, {}, true);
  TORCH_CHECK(torch::allclose(torch::stack(gradients), torch::stack({2 + 4 * c, 3 + 4 * t}), 1e-6, 1e-6));
  if (!coefficients) {
    auto table_gradient = torch::autograd::grad({result.sum()}, {values})[0];
    auto expected = torch::stack({(1 - t) * (1 - c), (1 - t) * c, t * (1 - c), t * c}, 1);
    TORCH_CHECK(torch::allclose(table_gradient, expected, 1e-6, 1e-6));
  }
}

void check_lut_dim_validation() {
  auto axes = torch::tensor({{0.0f, 1.0f}}, torch::kFloat32).repeat({2, 1});
  auto values = torch::tensor({{1.0f, 2.0f, 3.0f, 4.0f}}, torch::kFloat32).repeat({2, 1});
  auto t = torch::tensor({0.25f, 0.75f}, torch::kFloat32);
  auto c = torch::tensor({0.5f, 0.5f}, torch::kFloat32);
  auto idx = torch::tensor({0, 1}, torch::kLong);

  auto make_info = [&](const torch::Tensor& ta, const torch::Tensor& ca,
                       const torch::Tensor& vals, const torch::Tensor& nt,
                       const torch::Tensor& nc) {
    ecc_placeopt::ops::LutsInfo info;
    info.flat_luts_trans_table = ta;
    info.flat_luts_cap_table = ca;
    info.flat_luts_values = vals;
    info.trans_dims_actual = nt;
    info.cap_dims_actual = nc;
    return info;
  };

  auto expect_throw = [](const auto& fn, const char* label) {
    bool threw = false;
    try {
      fn();
    } catch (const c10::Error&) {
      threw = true;
    }
    TORCH_CHECK(threw, label);
  };

  auto good = torch::tensor({2, 2}, torch::kLong);

  // S1-01: Non-contiguous nt/nc must be rejected cleanly by checkCpuLutTableDims.
  auto strided = torch::tensor({2, 2, 2, 2}, torch::kLong).slice(0, 0, 4, 2);
  expect_throw([&] {
    (void)ecc_placeopt::ops::lut_entry_indexed(t, c, idx, make_info(axes, axes, values, strided, good));
  }, "non-contiguous nt must fail TORCH_CHECK");
  expect_throw([&] {
    (void)ecc_placeopt::ops::lut_entry_indexed(t, c, idx, make_info(axes, axes, values, good, strided));
  }, "non-contiguous nc must fail TORCH_CHECK");

  // S1-01: Too-short nt/nc (< rows) must be rejected cleanly.
  auto short_dims = torch::tensor({2}, torch::kLong);
  expect_throw([&] {
    (void)ecc_placeopt::ops::lut_entry_indexed(t, c, idx, make_info(axes, axes, values, short_dims, good));
  }, "short nt (< rows) must fail TORCH_CHECK");
  expect_throw([&] {
    (void)ecc_placeopt::ops::lut_entry_indexed(t, c, idx, make_info(axes, axes, values, good, short_dims));
  }, "short nc (< rows) must fail TORCH_CHECK");

  // S1-01: Axis tables with fewer rows than values must be rejected cleanly.
  auto short_axes = torch::tensor({{0.0f, 1.0f}}, torch::kFloat32);
  expect_throw([&] {
    (void)ecc_placeopt::ops::lut_entry_indexed(t, c, idx, make_info(short_axes, axes, values, good, good));
  }, "short trans_axes row count must fail TORCH_CHECK");
  expect_throw([&] {
    (void)ecc_placeopt::ops::lut_entry_indexed(t, c, idx, make_info(axes, short_axes, values, good, good));
  }, "short cap_axes row count must fail TORCH_CHECK");

  // S1-01: Weak owner check must prevent ABA reuse after freeing a validated tensor,
  // and inference-mode in-place mutation must never bypass validation via a stale cache entry.
  for (int iter = 0; iter < 16; ++iter) {
    auto tmp_nt = torch::tensor({2, 2}, torch::kLong);
    auto tmp_nc = torch::tensor({2, 2}, torch::kLong);
    (void)ecc_placeopt::ops::lut_entry_indexed(t, c, idx, make_info(axes, axes, values, tmp_nt, tmp_nc));
  }
  {
    auto bad_nt = torch::tensor({9, 2}, torch::kLong);
    auto ok_nc = torch::tensor({2, 2}, torch::kLong);
    expect_throw([&] {
      (void)ecc_placeopt::ops::lut_entry_indexed(t, c, idx, make_info(axes, axes, values, bad_nt, ok_nc));
    }, "reallocated out-of-range nt must never hit stale ValidatedLutKey cache");
  }
  {
    c10::InferenceMode inference;
    auto inf_nt = torch::tensor({2, 2}, torch::kLong);
    auto inf_nc = torch::tensor({2, 2}, torch::kLong);
    (void)ecc_placeopt::ops::lut_entry_indexed(t, c, idx, make_info(axes, axes, values, inf_nt, inf_nc));
    inf_nt.index_put_({0}, 9);
    expect_throw([&] {
      (void)ecc_placeopt::ops::lut_entry_indexed(t, c, idx, make_info(axes, axes, values, inf_nt, inf_nc));
    }, "in-place mutated inference nt must not bypass LUT validation");
  }
  {
    int64_t raw_nt[2] = {2, 2};
    int64_t raw_nc[2] = {2, 2};
    auto blob_nt = torch::from_blob(raw_nt, {2}, torch::kLong);
    auto blob_nc = torch::from_blob(raw_nc, {2}, torch::kLong);
    (void)ecc_placeopt::ops::lut_entry_indexed(t, c, idx, make_info(axes, axes, values, blob_nt, blob_nc));
    raw_nt[0] = 9;
    expect_throw([&] {
      (void)ecc_placeopt::ops::lut_entry_indexed(t, c, idx, make_info(axes, axes, values, blob_nt, blob_nc));
    }, "unversioned from_blob mutation must not hit cached LUT validation");
  }
}

}  // namespace

int run() {
  try {
    unsetenv("AIMP_USE_LUT_2D_COEFF_CACHE");
    unsetenv("AIMP_USE_LUT_2D_COEFF_OP");
    ecc_placeopt::refresh_runtime_env();
    torch::set_num_threads(2);
    for (auto dtype : {torch::kFloat32, torch::kFloat64}) {
      for (const std::string mode : {"off", "on"}) check_mixed(dtype, mode);
      for (bool coeff : {false, true}) check_extrapolation(dtype, coeff);
    }
    check_lut_dim_validation();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
}  // namespace test_lut

int main() {
  if (int status = test_primitives::run()) return status;
  if (int status = test_lut::run()) return status;
  return 0;
}
